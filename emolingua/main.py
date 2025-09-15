"""
Main module for the EmoLingua application.
Initializes and coordinates all components.
"""
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .audio import SpeechEmotionRecognition
from .facial import FacialEmotionRecognition
from .fusion import EmotionFusionEngine
from .database import EmotionLogger

# Pydantic models for request/response validation
class EmotionResponse(BaseModel):
    emotions: Dict[str, float]
    confidence: float
    timestamp: datetime
    dominant_emotion: str
    
class EmotionHistoryResponse(BaseModel):
    start_time: datetime
    end_time: datetime
    emotions: List[EmotionResponse]
    trends: Optional[Dict[str, Dict[str, float]]]
    
class StreamControl(BaseModel):
    enabled: bool
    
# FastAPI app initialization
app = FastAPI(
    title="EmoLingua API",
    description="Real-time emotion recognition API using speech and facial expression",
    version="0.1.0"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
speech_recognizer = SpeechEmotionRecognition()
facial_recognizer = FacialEmotionRecognition()
fusion_engine = EmotionFusionEngine()
emotion_logger = EmotionLogger()

# Track active WebSocket connections
active_connections: List[WebSocket] = []

@app.on_event("startup")
async def startup_event():
    """Initialize components on startup."""
    pass

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up resources on shutdown."""
    speech_recognizer.stop_stream()
    facial_recognizer.stop_stream()
    
@app.get("/")
async def root():
    """Root endpoint for API status check."""
    return {
        "message": "EmoLingua API is running",
        "version": "0.1.0",
        "status": "healthy"
    }

@app.post("/stream/control")
async def control_stream(control: StreamControl):
    """Control the emotion recognition stream."""
    try:
        if control.enabled:
            speech_recognizer.start_stream()
            facial_recognizer.start_stream()
            return {"status": "started"}
        else:
            speech_recognizer.stop_stream()
            facial_recognizer.stop_stream()
            return {"status": "stopped"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/emotions/current", response_model=EmotionResponse)
async def get_current_emotions():
    """Get current emotion analysis."""
    try:
        # Get current emotions from both modalities
        speech_emotions = speech_recognizer.get_current_emotion()
        facial_emotions = facial_recognizer.get_current_emotion()
        
        # Fuse emotions
        fusion_result = fusion_engine.fuse_emotions(speech_emotions, facial_emotions)
        
        # Get dominant emotion
        dominant_emotion, prob, confidence = fusion_engine.get_dominant_emotion(fusion_result)
        
        # Log emotion
        emotion_logger.log_emotion(
            speech_emotion=dominant_emotion,
            facial_emotion=dominant_emotion,
            fused_emotion=dominant_emotion,
            confidence=confidence
        )
        
        return EmotionResponse(
            emotions=fusion_result['emotions'],
            confidence=fusion_result['confidence'],
            timestamp=datetime.now(),
            dominant_emotion=dominant_emotion
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/emotions/history", response_model=EmotionHistoryResponse)
async def get_emotion_history(
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None
):
    """Get emotion history for a time range."""
    if not start_time:
        start_time = datetime.now() - timedelta(hours=1)
    if not end_time:
        end_time = datetime.now()
        
    try:
        # Get history from database
        history = emotion_logger.get_emotion_history(start_time, end_time)
        
        # Get emotion trends
        trends = fusion_engine.get_emotion_trend(end_time - start_time)
        
        # Convert to response format
        emotions = []
        for entry in history:
            emotions.append(EmotionResponse(
                emotions={entry.fused_emotion: 1.0},
                confidence=entry.confidence,
                timestamp=entry.timestamp,
                dominant_emotion=entry.fused_emotion
            ))
            
        return EmotionHistoryResponse(
            start_time=start_time,
            end_time=end_time,
            emotions=emotions,
            trends=trends
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.websocket("/ws/emotions")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time emotion updates."""
    await websocket.accept()
    active_connections.append(websocket)
    
    try:
        while True:
            # Get current emotions
            speech_emotions = speech_recognizer.get_current_emotion()
            facial_emotions = facial_recognizer.get_current_emotion()
            
            # Fuse emotions
            fusion_result = fusion_engine.fuse_emotions(speech_emotions, facial_emotions)
            
            # Get dominant emotion
            dominant_emotion, prob, confidence = fusion_engine.get_dominant_emotion(fusion_result)
            
            # Send update to client
            await websocket.send_json({
                "emotions": fusion_result['emotions'],
                "confidence": fusion_result['confidence'],
                "timestamp": datetime.now().isoformat(),
                "dominant_emotion": dominant_emotion
            })
            
            # Log emotion
            emotion_logger.log_emotion(
                speech_emotion=dominant_emotion,
                facial_emotion=dominant_emotion,
                fused_emotion=dominant_emotion,
                confidence=confidence
            )
            
    except Exception as e:
        print(f"WebSocket error: {str(e)}")
    finally:
        active_connections.remove(websocket)