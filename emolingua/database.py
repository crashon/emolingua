"""
Database module for emotion logging.
Handles storing and retrieving emotion data using SQLite with advanced analytics capabilities.
"""
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from sqlalchemy import (
    create_engine, Column, Integer, Float, String, DateTime, JSON,
    func, and_, or_, desc, text
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import SQLAlchemyError

Base = declarative_base()

class EmotionLog(Base):
    """
    Emotion log database model.
    Stores detailed emotion recognition results.
    """
    __tablename__ = 'emotion_logs'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    speech_emotion = Column(String)
    facial_emotion = Column(String)
    fused_emotion = Column(String, index=True)
    confidence = Column(Float)
    speech_details = Column(JSON)  # Detailed speech emotion probabilities
    facial_details = Column(JSON)  # Detailed facial emotion probabilities
    fused_details = Column(JSON)   # Detailed fused emotion probabilities
    metadata = Column(JSON)        # Additional context (e.g., environment info)

class EmotionStatistics(Base):
    """
    Aggregated emotion statistics.
    Stores pre-calculated statistics for faster retrieval.
    """
    __tablename__ = 'emotion_statistics'
    
    id = Column(Integer, primary_key=True)
    date = Column(DateTime, index=True)
    emotion = Column(String, index=True)
    count = Column(Integer)
    avg_confidence = Column(Float)
    peak_hours = Column(JSON)  # Hours with highest occurrence
    context = Column(JSON)     # Additional statistical context

class EmotionLogger:
    def __init__(self, db_path="emotions.db"):
        """
        Initialize the emotion logger with SQLite database.
        
        Args:
            db_path (str): Path to SQLite database file
        """
        self.db_path = db_path
        self.engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False}
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        
    def log_emotion(
        self,
        speech_emotion: str,
        facial_emotion: str,
        fused_emotion: str,
        confidence: float,
        speech_details: Optional[Dict] = None,
        facial_details: Optional[Dict] = None,
        fused_details: Optional[Dict] = None,
        metadata: Optional[Dict] = None
    ) -> bool:
        """
        Log emotion data to database with detailed information.
        
        Args:
            speech_emotion (str): Dominant emotion from speech
            facial_emotion (str): Dominant emotion from facial expression
            fused_emotion (str): Combined dominant emotion
            confidence (float): Confidence score
            speech_details (dict, optional): Detailed speech emotion probabilities
            facial_details (dict, optional): Detailed facial emotion probabilities
            fused_details (dict, optional): Detailed fused emotion probabilities
            metadata (dict, optional): Additional context information
            
        Returns:
            bool: True if logging successful, False otherwise
        """
        session = self.Session()
        try:
            log = EmotionLog(
                speech_emotion=speech_emotion,
                facial_emotion=facial_emotion,
                fused_emotion=fused_emotion,
                confidence=confidence,
                speech_details=speech_details,
                facial_details=facial_details,
                fused_details=fused_details,
                metadata=metadata
            )
            session.add(log)
            session.commit()
            
            # Update statistics
            self._update_statistics(session, log)
            
            return True
        except SQLAlchemyError as e:
            session.rollback()
            print(f"Error logging emotion: {str(e)}")
            return False
        finally:
            session.close()
            
    def get_emotion_history(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        emotions: Optional[List[str]] = None,
        min_confidence: float = 0.0,
        limit: int = 1000,
        with_details: bool = False
    ) -> List[EmotionLog]:
        """
        Retrieve emotion history with filtering options.
        
        Args:
            start_date (datetime, optional): Start of date range
            end_date (datetime, optional): End of date range
            emotions (list, optional): List of emotions to filter by
            min_confidence (float): Minimum confidence threshold
            limit (int): Maximum number of records to return
            with_details (bool): Include detailed probability data
            
        Returns:
            list: List of EmotionLog objects
        """
        session = self.Session()
        try:
            query = session.query(EmotionLog)
            
            # Apply filters
            if start_date:
                query = query.filter(EmotionLog.timestamp >= start_date)
            if end_date:
                query = query.filter(EmotionLog.timestamp <= end_date)
            if emotions:
                query = query.filter(EmotionLog.fused_emotion.in_(emotions))
            if min_confidence > 0:
                query = query.filter(EmotionLog.confidence >= min_confidence)
                
            # Order by timestamp and limit results
            query = query.order_by(desc(EmotionLog.timestamp)).limit(limit)
            
            results = query.all()
            
            # Remove detailed data if not requested
            if not with_details:
                for result in results:
                    result.speech_details = None
                    result.facial_details = None
                    result.fused_details = None
                    result.metadata = None
                    
            return results
            
        finally:
            session.close()
            
    def get_emotion_statistics(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        emotions: Optional[List[str]] = None
    ) -> Dict:
        """
        Get aggregated emotion statistics.
        
        Args:
            start_date (datetime, optional): Start of date range
            end_date (datetime, optional): End of date range
            emotions (list, optional): List of emotions to analyze
            
        Returns:
            dict: Statistical analysis of emotions
        """
        session = self.Session()
        try:
            # Use pre-calculated statistics if available
            stats = self._get_cached_statistics(session, start_date, end_date, emotions)
            if stats:
                return stats
                
            # Calculate statistics from raw data
            query = session.query(EmotionLog)
            if start_date:
                query = query.filter(EmotionLog.timestamp >= start_date)
            if end_date:
                query = query.filter(EmotionLog.timestamp <= end_date)
            if emotions:
                query = query.filter(EmotionLog.fused_emotion.in_(emotions))
                
            # Basic statistics
            basic_stats = query.with_entities(
                EmotionLog.fused_emotion,
                func.count(EmotionLog.id).label('count'),
                func.avg(EmotionLog.confidence).label('avg_confidence')
            ).group_by(EmotionLog.fused_emotion).all()
            
            # Time-based analysis
            hour_stats = query.with_entities(
                EmotionLog.fused_emotion,
                func.strftime('%H', EmotionLog.timestamp).label('hour'),
                func.count(EmotionLog.id).label('count')
            ).group_by(
                EmotionLog.fused_emotion,
                func.strftime('%H', EmotionLog.timestamp)
            ).all()
            
            # Organize results
            results = {}
            for emotion, count, avg_conf in basic_stats:
                results[emotion] = {
                    'count': count,
                    'average_confidence': float(avg_conf),
                    'hourly_distribution': {}
                }
                
            for emotion, hour, count in hour_stats:
                if emotion in results:
                    results[emotion]['hourly_distribution'][hour] = count
                    
            return results
            
        finally:
            session.close()
            
    def get_emotion_trends(
        self,
        timeframe: str = 'day',
        emotion: Optional[str] = None,
        days: int = 7
    ) -> Dict:
        """
        Get emotion trends over time.
        
        Args:
            timeframe (str): Aggregation period ('hour', 'day', 'week')
            emotion (str, optional): Specific emotion to analyze
            days (int): Number of days to analyze
            
        Returns:
            dict: Trend analysis data
        """
        session = self.Session()
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            # Build time-based query
            if timeframe == 'hour':
                time_format = '%Y-%m-%d %H:00:00'
            elif timeframe == 'day':
                time_format = '%Y-%m-%d'
            else:  # week
                time_format = '%Y-%W'
                
            query = session.query(
                func.strftime(time_format, EmotionLog.timestamp).label('period'),
                EmotionLog.fused_emotion,
                func.count(EmotionLog.id).label('count'),
                func.avg(EmotionLog.confidence).label('avg_confidence')
            ).filter(
                EmotionLog.timestamp.between(start_date, end_date)
            )
            
            if emotion:
                query = query.filter(EmotionLog.fused_emotion == emotion)
                
            query = query.group_by('period', EmotionLog.fused_emotion)
            
            # Organize results
            results = {}
            for period, emotion, count, avg_conf in query.all():
                if period not in results:
                    results[period] = {}
                results[period][emotion] = {
                    'count': count,
                    'confidence': float(avg_conf)
                }
                
            return results
            
        finally:
            session.close()
            
    def _update_statistics(self, session: Session, log: EmotionLog) -> None:
        """Update aggregated statistics with new emotion data."""
        try:
            # Get or create statistics record for today
            today = log.timestamp.date()
            stat = session.query(EmotionStatistics).filter(
                and_(
                    EmotionStatistics.date == today,
                    EmotionStatistics.emotion == log.fused_emotion
                )
            ).first()
            
            if not stat:
                stat = EmotionStatistics(
                    date=today,
                    emotion=log.fused_emotion,
                    count=0,
                    avg_confidence=0.0,
                    peak_hours={},
                    context={}
                )
                session.add(stat)
                
            # Update statistics
            stat.count += 1
            stat.avg_confidence = (
                (stat.avg_confidence * (stat.count - 1) + log.confidence) / stat.count
            )
            
            # Update peak hours
            hour = str(log.timestamp.hour)
            peak_hours = stat.peak_hours or {}
            peak_hours[hour] = peak_hours.get(hour, 0) + 1
            stat.peak_hours = peak_hours
            
            session.commit()
            
        except SQLAlchemyError as e:
            session.rollback()
            print(f"Error updating statistics: {str(e)}")
            
    def _get_cached_statistics(
        self,
        session: Session,
        start_date: Optional[datetime],
        end_date: Optional[datetime],
        emotions: Optional[List[str]]
    ) -> Optional[Dict]:
        """Retrieve pre-calculated statistics if available."""
        try:
            query = session.query(EmotionStatistics)
            if start_date:
                query = query.filter(EmotionStatistics.date >= start_date.date())
            if end_date:
                query = query.filter(EmotionStatistics.date <= end_date.date())
            if emotions:
                query = query.filter(EmotionStatistics.emotion.in_(emotions))
                
            stats = query.all()
            if not stats:
                return None
                
            # Organize cached statistics
            results = {}
            for stat in stats:
                if stat.emotion not in results:
                    results[stat.emotion] = {
                        'count': 0,
                        'average_confidence': 0.0,
                        'peak_hours': {},
                        'context': {}
                    }
                    
                curr = results[stat.emotion]
                curr['count'] += stat.count
                curr['average_confidence'] = (
                    (curr['average_confidence'] * curr['count'] + 
                     stat.avg_confidence * stat.count) /
                    (curr['count'] + stat.count)
                )
                
                # Merge peak hours
                for hour, count in (stat.peak_hours or {}).items():
                    curr['peak_hours'][hour] = curr['peak_hours'].get(hour, 0) + count
                    
                # Merge context
                if stat.context:
                    curr['context'].update(stat.context)
                    
            return results
            
        except SQLAlchemyError as e:
            print(f"Error retrieving cached statistics: {str(e)}")
            return None