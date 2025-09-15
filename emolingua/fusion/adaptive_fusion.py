"""
Enhanced Emotion Fusion Engine with adaptive weighting and context awareness.
"""
import numpy as np
from collections import deque
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import json

class AdaptiveEmotionFusion:
    def __init__(
        self,
        history_window: int = 10,
        context_window: timedelta = timedelta(minutes=5)
    ):
        """
        Initialize adaptive emotion fusion engine.
        
        Args:
            history_window (int): Number of recent predictions to keep
            context_window (timedelta): Time window for context analysis
        """
        self.emotions = ["happy", "sad", "angry", "anxious", "surprised", "neutral"]
        
        # Emotion history tracking
        self.history_window = history_window
        self.context_window = context_window
        self.emotion_history = deque(maxlen=history_window)
        
        # Adaptive weights
        self.base_weights = {
            'speech': 0.4,
            'facial': 0.6
        }
        self.adaptive_weights = self.base_weights.copy()
        
        # Context tracking
        self.context_history = deque(maxlen=1000)  # Keep last 1000 predictions
        self.context_features = {
            'emotion_stability': 0.0,
            'modality_agreement': 0.0,
            'confidence_trends': {},
            'dominant_emotions': []
        }
        
        # Initialize state transition matrix
        self.transition_matrix = self._initialize_transition_matrix()
        
        # Confidence thresholds
        self.high_confidence = 0.7
        self.low_confidence = 0.3
        
    def _initialize_transition_matrix(self) -> np.ndarray:
        """
        Initialize emotion transition probability matrix with prior knowledge.
        """
        num_emotions = len(self.emotions)
        matrix = np.zeros((num_emotions, num_emotions))
        
        # Define likely transitions between emotions
        transitions = {
            'happy': {'neutral': 0.3, 'surprised': 0.2},
            'sad': {'neutral': 0.3, 'anxious': 0.2},
            'angry': {'neutral': 0.2, 'anxious': 0.2},
            'anxious': {'neutral': 0.3, 'sad': 0.2},
            'surprised': {'happy': 0.2, 'neutral': 0.3},
            'neutral': {'happy': 0.15, 'sad': 0.15, 'anxious': 0.15}
        }
        
        # Fill matrix with transition probabilities
        for i, emotion in enumerate(self.emotions):
            # High probability to stay in same state
            matrix[i, i] = 0.5
            
            # Add defined transitions
            for target, prob in transitions[emotion].items():
                j = self.emotions.index(target)
                matrix[i, j] = prob
                
        # Normalize rows
        row_sums = matrix.sum(axis=1)
        matrix = matrix / row_sums[:, np.newaxis]
        
        return matrix
        
    def _update_context(
        self,
        speech_emotions: Dict[str, float],
        facial_emotions: Dict[str, float],
        fused_result: Dict
    ) -> None:
        """
        Update context information based on new predictions.
        
        Args:
            speech_emotions: Speech emotion predictions
            facial_emotions: Facial emotion predictions
            fused_result: Previous fusion result
        """
        current_time = datetime.now()
        
        # Add to context history
        context_entry = {
            'timestamp': current_time,
            'speech_emotions': speech_emotions,
            'facial_emotions': facial_emotions,
            'fused_emotions': fused_result['emotions'],
            'confidence': fused_result['confidence']
        }
        self.context_history.append(context_entry)
        
        # Calculate emotion stability
        if len(self.context_history) >= 2:
            prev = self.context_history[-2]['fused_emotions']
            curr = fused_result['emotions']
            stability = self._calculate_emotion_stability(prev, curr)
            self.context_features['emotion_stability'] = stability
        
        # Calculate modality agreement
        agreement = self._calculate_modality_agreement(
            speech_emotions, facial_emotions
        )
        self.context_features['modality_agreement'] = agreement
        
        # Update confidence trends
        self._update_confidence_trends(fused_result['confidence'])
        
        # Update dominant emotions
        dominant = max(fused_result['emotions'].items(), key=lambda x: x[1])[0]
        self.context_features['dominant_emotions'].append(dominant)
        if len(self.context_features['dominant_emotions']) > self.history_window:
            self.context_features['dominant_emotions'].pop(0)
            
    def _calculate_emotion_stability(
        self,
        prev_emotions: Dict[str, float],
        curr_emotions: Dict[str, float]
    ) -> float:
        """
        Calculate stability between consecutive emotion predictions.
        
        Args:
            prev_emotions: Previous emotion probabilities
            curr_emotions: Current emotion probabilities
            
        Returns:
            float: Stability score between 0 and 1
        """
        # Calculate cosine similarity between emotion vectors
        prev_vec = np.array([prev_emotions[e] for e in self.emotions])
        curr_vec = np.array([curr_emotions[e] for e in self.emotions])
        
        similarity = np.dot(prev_vec, curr_vec) / (
            np.linalg.norm(prev_vec) * np.linalg.norm(curr_vec)
        )
        
        return float(similarity)
        
    def _calculate_modality_agreement(
        self,
        speech_emotions: Dict[str, float],
        facial_emotions: Dict[str, float]
    ) -> float:
        """
        Calculate agreement between speech and facial predictions.
        
        Args:
            speech_emotions: Speech emotion probabilities
            facial_emotions: Facial emotion probabilities
            
        Returns:
            float: Agreement score between 0 and 1
        """
        speech_vec = np.array([speech_emotions[e] for e in self.emotions])
        facial_vec = np.array([facial_emotions[e] for e in self.emotions])
        
        # Calculate cosine similarity
        agreement = np.dot(speech_vec, facial_vec) / (
            np.linalg.norm(speech_vec) * np.linalg.norm(facial_vec)
        )
        
        return float(agreement)
        
    def _update_confidence_trends(self, current_confidence: float) -> None:
        """Update confidence trend tracking."""
        window = timedelta(minutes=1)
        current_time = datetime.now()
        recent_entries = [
            entry for entry in self.context_history
            if current_time - entry['timestamp'] <= window
        ]
        
        if recent_entries:
            confidences = [entry['confidence'] for entry in recent_entries]
            self.context_features['confidence_trends'] = {
                'mean': np.mean(confidences),
                'std': np.std(confidences),
                'trend': np.polyfit(range(len(confidences)), confidences, 1)[0]
            }
            
    def _adjust_weights(
        self,
        speech_confidence: float,
        facial_confidence: float
    ) -> Dict[str, float]:
        """
        Adjust modality weights based on confidence and context.
        
        Args:
            speech_confidence: Confidence in speech predictions
            facial_confidence: Confidence in facial predictions
            
        Returns:
            dict: Adjusted weights for each modality
        """
        # Start with base weights
        weights = self.base_weights.copy()
        
        # Adjust based on individual confidences
        total_confidence = speech_confidence + facial_confidence
        if total_confidence > 0:
            weights['speech'] = speech_confidence / total_confidence
            weights['facial'] = facial_confidence / total_confidence
            
        # Adjust based on modality agreement
        if self.context_features['modality_agreement'] < 0.5:
            # When modalities disagree, trust the more confident one more
            if speech_confidence > facial_confidence:
                weights['speech'] *= 1.2
                weights['facial'] *= 0.8
            else:
                weights['facial'] *= 1.2
                weights['speech'] *= 0.8
                
        # Adjust based on emotion stability
        if self.context_features['emotion_stability'] < 0.3:
            # During rapid changes, trust facial expressions more
            weights['facial'] *= 1.2
            weights['speech'] *= 0.8
            
        # Normalize weights
        total = sum(weights.values())
        weights = {k: v/total for k, v in weights.items()}
        
        return weights
        
    def fuse_emotions(
        self,
        speech_emotions: Dict[str, float],
        facial_emotions: Dict[str, float],
        speech_confidence: float,
        facial_confidence: float
    ) -> Dict:
        """
        Combine speech and facial emotion predictions with adaptive weighting.
        
        Args:
            speech_emotions: Speech emotion probabilities
            facial_emotions: Facial emotion probabilities
            speech_confidence: Confidence in speech predictions
            facial_confidence: Confidence in facial predictions
            
        Returns:
            dict: Fusion results including emotions and metadata
        """
        # Adjust weights based on confidence and context
        weights = self._adjust_weights(speech_confidence, facial_confidence)
        
        # Combine predictions with adjusted weights
        fused_emotions = {}
        for emotion in self.emotions:
            fused_emotions[emotion] = (
                weights['speech'] * speech_emotions[emotion] +
                weights['facial'] * facial_emotions[emotion]
            )
            
        # Apply temporal smoothing using transition matrix
        if self.emotion_history:
            last_emotions = self.emotion_history[-1]['emotions']
            smoothed_emotions = self._apply_temporal_smoothing(
                fused_emotions, last_emotions
            )
        else:
            smoothed_emotions = fused_emotions
            
        # Calculate overall confidence
        confidence = self._calculate_confidence(
            speech_emotions, facial_emotions,
            smoothed_emotions, weights
        )
        
        # Prepare result
        result = {
            'emotions': smoothed_emotions,
            'confidence': confidence,
            'weights': weights,
            'context': {
                'stability': self.context_features['emotion_stability'],
                'agreement': self.context_features['modality_agreement'],
                'confidence_trends': self.context_features['confidence_trends']
            }
        }
        
        # Update context and history
        self._update_context(speech_emotions, facial_emotions, result)
        self.emotion_history.append(result)
        
        return result
        
    def _apply_temporal_smoothing(
        self,
        current_emotions: Dict[str, float],
        last_emotions: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Apply temporal smoothing using transition matrix.
        
        Args:
            current_emotions: Current emotion probabilities
            last_emotions: Previous emotion probabilities
            
        Returns:
            dict: Smoothed emotion probabilities
        """
        # Convert to vectors
        current_vec = np.array([current_emotions[e] for e in self.emotions])
        last_vec = np.array([last_emotions[e] for e in self.emotions])
        
        # Get transition probabilities for last dominant emotion
        last_max_idx = np.argmax(last_vec)
        transition_probs = self.transition_matrix[last_max_idx]
        
        # Apply smoothing
        smoothed_vec = 0.7 * current_vec + 0.3 * (last_vec * transition_probs)
        
        # Normalize
        smoothed_vec = smoothed_vec / smoothed_vec.sum()
        
        # Convert back to dictionary
        return {
            emotion: float(prob)
            for emotion, prob in zip(self.emotions, smoothed_vec)
        }
        
    def _calculate_confidence(
        self,
        speech_emotions: Dict[str, float],
        facial_emotions: Dict[str, float],
        fused_emotions: Dict[str, float],
        weights: Dict[str, float]
    ) -> float:
        """
        Calculate overall confidence in fusion result.
        
        Args:
            speech_emotions: Speech emotion probabilities
            facial_emotions: Facial emotion probabilities
            fused_emotions: Fused emotion probabilities
            weights: Current modality weights
            
        Returns:
            float: Confidence score between 0 and 1
        """
        # Get dominant emotions for each modality
        speech_dom = max(speech_emotions.items(), key=lambda x: x[1])
        facial_dom = max(facial_emotions.items(), key=lambda x: x[1])
        fused_dom = max(fused_emotions.items(), key=lambda x: x[1])
        
        factors = []
        
        # Factor 1: Modality agreement
        agreement = self.context_features['modality_agreement']
        factors.append(agreement * 0.3)
        
        # Factor 2: Emotion stability
        stability = self.context_features['emotion_stability']
        factors.append(stability * 0.2)
        
        # Factor 3: Strength of dominant emotion
        dom_strength = fused_dom[1]
        factors.append(dom_strength * 0.2)
        
        # Factor 4: Historical consistency
        if self.context_features['dominant_emotions']:
            recent_dominants = self.context_features['dominant_emotions'][-3:]
            consistency = recent_dominants.count(fused_dom[0]) / len(recent_dominants)
            factors.append(consistency * 0.2)
        else:
            factors.append(0.2)  # Default value
            
        # Factor 5: Confidence trends
        if 'mean' in self.context_features['confidence_trends']:
            trend_confidence = self.context_features['confidence_trends']['mean']
            factors.append(trend_confidence * 0.1)
        else:
            factors.append(0.1)  # Default value
            
        return sum(factors)
        
    def get_emotion_trends(
        self,
        window: timedelta = timedelta(minutes=5)
    ) -> Dict:
        """
        Analyze emotion trends over time window.
        
        Args:
            window: Time window for analysis
            
        Returns:
            dict: Trend analysis results
        """
        current_time = datetime.now()
        cutoff_time = current_time - window
        
        # Get relevant history
        relevant_history = [
            entry for entry in self.context_history
            if entry['timestamp'] >= cutoff_time
        ]
        
        if not relevant_history:
            return {}
            
        # Analyze trends
        trends = {
            'emotions': {},
            'confidence': {
                'mean': np.mean([e['confidence'] for e in relevant_history]),
                'trend': self.context_features['confidence_trends'].get('trend', 0)
            },
            'stability': self.context_features['emotion_stability'],
            'modality_agreement': self.context_features['modality_agreement']
        }
        
        # Calculate emotion-specific trends
        for emotion in self.emotions:
            values = [entry['fused_emotions'][emotion] for entry in relevant_history]
            trends['emotions'][emotion] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'trend': np.polyfit(range(len(values)), values, 1)[0]
            }
            
        return trends
        
    def save_context(self, filepath: str) -> None:
        """Save context to file for later analysis."""
        data = {
            'context_features': self.context_features,
            'transition_matrix': self.transition_matrix.tolist(),
            'history': [
                {
                    'timestamp': entry['timestamp'].isoformat(),
                    'emotions': entry['fused_emotions'],
                    'confidence': entry['confidence']
                }
                for entry in self.context_history
            ]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
            
    def load_context(self, filepath: str) -> None:
        """Load context from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        self.context_features = data['context_features']
        self.transition_matrix = np.array(data['transition_matrix'])
        
        # Convert loaded history to proper format
        self.context_history.clear()
        for entry in data['history']:
            entry['timestamp'] = datetime.fromisoformat(entry['timestamp'])
            self.context_history.append(entry)