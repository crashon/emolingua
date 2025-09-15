"""
Emotion Fusion Engine module.
Combines results from speech and facial emotion recognition.
"""
import numpy as np
from collections import deque
from datetime import datetime, timedelta

class EmotionFusionEngine:
    def __init__(self, speech_weight=0.4, facial_weight=0.6, history_window=5):
        self.speech_weight = speech_weight
        self.facial_weight = facial_weight
        self.emotions = ["happy", "sad", "angry", "anxious", "surprised", "neutral"]
        
        # Emotion history for smoothing
        self.history_window = history_window
        self.emotion_history = deque(maxlen=history_window)
        self.last_update = datetime.now()
        
        # Confidence thresholds
        self.high_confidence = 0.7
        self.low_confidence = 0.3
        
        # State transition matrix (for temporal smoothing)
        self.transition_matrix = self._initialize_transition_matrix()
        
    def _initialize_transition_matrix(self):
        """
        Initialize emotion transition probability matrix.
        Higher values indicate more likely transitions.
        """
        num_emotions = len(self.emotions)
        matrix = np.zeros((num_emotions, num_emotions))
        
        # Default low probability for all transitions
        matrix.fill(0.1)
        
        # Set higher probabilities for likely transitions
        for i, emotion in enumerate(self.emotions):
            # Higher probability to stay in same state
            matrix[i, i] = 0.6
            
            # Define likely transitions
            transitions = {
                'happy': ['neutral', 'surprised'],
                'sad': ['neutral', 'anxious'],
                'angry': ['neutral', 'anxious'],
                'anxious': ['neutral', 'sad'],
                'surprised': ['happy', 'neutral'],
                'neutral': ['happy', 'sad', 'anxious']
            }
            
            # Set higher probabilities for likely transitions
            for target in transitions[emotion]:
                target_idx = self.emotions.index(target)
                matrix[i, target_idx] = 0.3
                
        # Normalize rows
        row_sums = matrix.sum(axis=1)
        matrix = matrix / row_sums[:, np.newaxis]
        
        return matrix
        
    def fuse_emotions(self, speech_emotions, facial_emotions):
        """
        Combine speech and facial emotion predictions using weighted average
        and temporal smoothing.
        
        Args:
            speech_emotions (dict): Emotion probabilities from speech
            facial_emotions (dict): Emotion probabilities from facial expression
            
        Returns:
            dict: Combined emotion probabilities and confidence score
        """
        # Simple weighted average
        fused_emotions = {}
        for emotion in self.emotions:
            speech_prob = speech_emotions.get(emotion, 0.0)
            facial_prob = facial_emotions.get(emotion, 0.0)
            
            # Apply modality-specific weights
            fused_prob = (
                self.speech_weight * speech_prob +
                self.facial_weight * facial_prob
            )
            
            fused_emotions[emotion] = round(fused_prob, 3)
            
        # Apply temporal smoothing
        smoothed_emotions = self._apply_temporal_smoothing(fused_emotions)
        
        # Calculate confidence score
        confidence = self._calculate_confidence(speech_emotions, facial_emotions, smoothed_emotions)
        
        # Update history
        self.emotion_history.append({
            'emotions': smoothed_emotions,
            'confidence': confidence,
            'timestamp': datetime.now()
        })
        
        return {
            'emotions': smoothed_emotions,
            'confidence': confidence
        }
        
    def _apply_temporal_smoothing(self, current_emotions):
        """
        Apply temporal smoothing using emotion history and transition matrix.
        
        Args:
            current_emotions (dict): Current emotion probabilities
            
        Returns:
            dict: Smoothed emotion probabilities
        """
        if not self.emotion_history:
            return current_emotions
            
        # Convert current emotions to vector
        current_vector = np.array([current_emotions[e] for e in self.emotions])
        
        # Get last predicted emotions
        last_emotions = self.emotion_history[-1]['emotions']
        last_vector = np.array([last_emotions[e] for e in self.emotions])
        
        # Get transition probabilities for last emotion
        last_max_idx = np.argmax(last_vector)
        transition_probs = self.transition_matrix[last_max_idx]
        
        # Apply transition probabilities
        smoothed_vector = 0.7 * current_vector + 0.3 * (last_vector * transition_probs)
        
        # Normalize
        smoothed_vector = smoothed_vector / smoothed_vector.sum()
        
        # Convert back to dictionary
        return {
            emotion: round(prob, 3)
            for emotion, prob in zip(self.emotions, smoothed_vector)
        }
        
    def _calculate_confidence(self, speech_emotions, facial_emotions, fused_emotions):
        """
        Calculate confidence score based on:
        1. Agreement between modalities
        2. Strength of dominant emotion
        3. Temporal consistency
        
        Returns:
            float: Confidence score between 0 and 1
        """
        # Get dominant emotions for each modality
        speech_dominant = max(speech_emotions.items(), key=lambda x: x[1])
        facial_dominant = max(facial_emotions.items(), key=lambda x: x[1])
        fused_dominant = max(fused_emotions.items(), key=lambda x: x[1])
        
        # Check modality agreement
        modality_agreement = speech_dominant[0] == facial_dominant[0]
        
        # Calculate average strength of dominant emotion
        strength = (speech_dominant[1] + facial_dominant[1]) / 2
        
        # Check temporal consistency
        temporal_consistency = 1.0
        if len(self.emotion_history) > 1:
            last_dominant = max(self.emotion_history[-1]['emotions'].items(), key=lambda x: x[1])[0]
            temporal_consistency = 0.7 if last_dominant == fused_dominant[0] else 0.3
            
        # Combine factors
        confidence = (
            (0.4 * (1.0 if modality_agreement else 0.5)) +
            (0.4 * strength) +
            (0.2 * temporal_consistency)
        )
        
        return round(confidence, 3)
        
    def get_dominant_emotion(self, fusion_result):
        """
        Get the emotion with highest probability and its confidence.
        
        Args:
            fusion_result (dict): Result from fuse_emotions
            
        Returns:
            tuple: (emotion, probability, confidence)
        """
        emotions = fusion_result['emotions']
        dominant = max(emotions.items(), key=lambda x: x[1])
        return (dominant[0], dominant[1], fusion_result['confidence'])
        
    def get_emotion_trend(self, time_window=timedelta(seconds=30)):
        """
        Analyze emotion trends over time window.
        
        Args:
            time_window (timedelta): Time window to analyze
            
        Returns:
            dict: Emotion trends and statistics
        """
        if not self.emotion_history:
            return None
            
        cutoff_time = datetime.now() - time_window
        recent_emotions = [
            entry for entry in self.emotion_history
            if entry['timestamp'] > cutoff_time
        ]
        
        if not recent_emotions:
            return None
            
        # Calculate trends
        trends = {emotion: [] for emotion in self.emotions}
        for entry in recent_emotions:
            for emotion, prob in entry['emotions'].items():
                trends[emotion].append(prob)
                
        # Calculate statistics
        stats = {}
        for emotion, values in trends.items():
            stats[emotion] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'trend': np.polyfit(range(len(values)), values, 1)[0]
            }
            
        return stats