"""
Facial Emotion Recognition module.
Handles webcam capture and emotion analysis from facial expressions.
"""
import cv2
import mediapipe as mp
from deepface import DeepFace
import numpy as np
from threading import Thread, Lock
from queue import Queue
import time
from typing import Dict, Optional, Tuple

from .models.facial_analysis import FacialLandmarkAnalyzer

class FacialEmotionRecognition:
    def __init__(self, visualization_enabled: bool = True):
        """
        Initialize facial emotion recognition system.
        
        Args:
            visualization_enabled: Whether to enable visualization features
        """
        # Initialize MediaPipe face mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize facial landmark analyzer
        self.landmark_analyzer = FacialLandmarkAnalyzer()
        
        # Initialize emotion detection
        self.emotions = ["happy", "sad", "angry", "anxious", "surprised", "neutral"]
        self.frame_queue = Queue(maxsize=10)
        self.result_queue = Queue(maxsize=10)
        self.visualization_queue = Queue(maxsize=5) if visualization_enabled else None
        self.is_running = False
        self.lock = Lock()
        
        # Cache for emotion predictions
        self.last_emotion = None
        self.last_emotion_time = 0
        self.emotion_cache_duration = 0.1  # seconds
        
        # Emotion smoothing
        self.emotion_history = Queue(maxsize=5)
        self.smoothing_weights = np.array([0.4, 0.25, 0.15, 0.1, 0.1])  # Most recent first
        
        # Performance monitoring
        self.fps_history = []
        self.last_frame_time = time.time()
        self.processing_times = []
        
    def start_stream(self):
        """Initialize webcam stream and processing threads."""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam")
            
        # Set video capture properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.is_running = True
        
        # Start processing threads
        self.capture_thread = Thread(target=self._capture_frames)
        self.process_thread = Thread(target=self._process_frames)
        
        self.capture_thread.start()
        self.process_thread.start()
            
    def stop_stream(self):
        """Stop and release webcam stream."""
        self.is_running = False
        
        if hasattr(self, 'capture_thread'):
            self.capture_thread.join()
        if hasattr(self, 'process_thread'):
            self.process_thread.join()
        if hasattr(self, 'cap'):
            self.cap.release()
            
    def _capture_frames(self):
        """Continuously capture frames from webcam."""
        while self.is_running:
            current_time = time.time()
            ret, frame = self.cap.read()
            
            if ret:
                # Calculate FPS
                fps = 1.0 / (current_time - self.last_frame_time)
                self.fps_history.append(fps)
                if len(self.fps_history) > 30:  # Keep last 30 frames
                    self.fps_history.pop(0)
                self.last_frame_time = current_time
                
                if not self.frame_queue.full():
                    self.frame_queue.put((frame, current_time))
                    
    def _process_frames(self):
        """Continuously process frames from queue."""
        while self.is_running:
            if not self.frame_queue.empty():
                frame, timestamp = self.frame_queue.get()
                start_time = time.time()
                
                # Process frame
                emotion_result = self.process_frame(frame)
                
                # Update processing time statistics
                processing_time = time.time() - start_time
                self.processing_times.append(processing_time)
                if len(self.processing_times) > 30:
                    self.processing_times.pop(0)
                
                # Add to result queue
                if not self.result_queue.full():
                    self.result_queue.put({
                        'emotions': emotion_result['emotions'],
                        'features': emotion_result['features'],
                        'timestamp': timestamp,
                        'processing_time': processing_time
                    })
                
                # Update visualization if enabled
                if (self.visualization_queue is not None and 
                    not self.visualization_queue.full()):
                    self.visualization_queue.put({
                        'frame': emotion_result['annotated_frame'],
                        'emotions': emotion_result['emotions'],
                        'features': emotion_result['features'],
                        'fps': np.mean(self.fps_history)
                    })
                    
    def get_current_emotion(self):
        """Get the most recent emotion prediction."""
        current_time = time.time()
        
        with self.lock:
            # Return cached emotion if it's recent enough
            if (self.last_emotion is not None and 
                current_time - self.last_emotion_time < self.emotion_cache_duration):
                return self.last_emotion
                
            # Get new emotion from queue
            if not self.result_queue.empty():
                self.last_emotion = self.result_queue.get()
                self.last_emotion_time = current_time
                return self.last_emotion
                
            # Return last known emotion if queue is empty
            return self.last_emotion if self.last_emotion else self._get_neutral_emotion()
            
    def process_frame(self, frame):
        """
        Process video frame and predict emotion.
        
        Args:
            frame (numpy.ndarray): Input video frame
            
        Returns:
            dict: Emotion probabilities
        """
        try:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect face landmarks
            results = self.face_mesh.process(frame_rgb)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                
                # Extract facial features
                features = self._extract_facial_features(landmarks)
                
                # Use DeepFace for emotion analysis
                analysis = DeepFace.analyze(
                    frame_rgb,
                    actions=['emotion'],
                    enforce_detection=False,
                    silent=True
                )
                
                # Combine landmark-based features with DeepFace
                emotions = self._combine_predictions(analysis[0]['emotion'], features)
                return emotions
            
        except Exception as e:
            print(f"Error processing frame: {str(e)}")
            
        return self._get_neutral_emotion()
        
    def _extract_facial_features(self, landmarks):
        """
        Extract geometric features from facial landmarks.
        
        Args:
            landmarks: MediaPipe face landmarks
            
        Returns:
            dict: Extracted features
        """
        # Example features (can be expanded):
        # - Eye aspect ratio (for blink detection)
        # - Mouth aspect ratio (for speech/expression)
        # - Eyebrow position (for expressions)
        features = {}
        
        # Convert landmarks to numpy array
        points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
        
        # Calculate eye aspect ratio
        left_eye = [33, 160, 158, 133, 153, 144]  # MediaPipe face mesh indices
        right_eye = [362, 385, 387, 263, 373, 380]
        features['left_eye_ratio'] = self._calculate_eye_ratio(points[left_eye])
        features['right_eye_ratio'] = self._calculate_eye_ratio(points[right_eye])
        
        # Calculate mouth aspect ratio
        mouth = [61, 291, 39, 181, 0, 17]  # Outer mouth landmarks
        features['mouth_ratio'] = self._calculate_mouth_ratio(points[mouth])
        
        return features
        
    def _calculate_eye_ratio(self, eye_points):
        """Calculate eye aspect ratio."""
        # Vertical distances
        v1 = np.linalg.norm(eye_points[1] - eye_points[5])
        v2 = np.linalg.norm(eye_points[2] - eye_points[4])
        # Horizontal distance
        h = np.linalg.norm(eye_points[0] - eye_points[3])
        return (v1 + v2) / (2.0 * h)
        
    def _calculate_mouth_ratio(self, mouth_points):
        """Calculate mouth aspect ratio."""
        # Vertical distances
        v = np.linalg.norm(mouth_points[2] - mouth_points[3])
        # Horizontal distance
        h = np.linalg.norm(mouth_points[0] - mouth_points[1])
        return v / h
        
    def _combine_predictions(self, deepface_emotions, geometric_features):
        """
        Combine DeepFace predictions with geometric features.
        
        Args:
            deepface_emotions (dict): Emotions from DeepFace
            geometric_features (dict): Extracted geometric features
            
        Returns:
            dict: Combined emotion probabilities
        """
        # Convert DeepFace emotions to our emotion set
        emotions = {e: 0.0 for e in self.emotions}
        
        # Map DeepFace emotions to our emotions
        mapping = {
            'happy': 'happy',
            'sad': 'sad',
            'angry': 'angry',
            'fear': 'anxious',
            'surprise': 'surprised',
            'neutral': 'neutral'
        }
        
        # Transfer probabilities using mapping
        for df_emotion, our_emotion in mapping.items():
            if df_emotion in deepface_emotions and our_emotion in emotions:
                emotions[our_emotion] = deepface_emotions[df_emotion] / 100.0
                
        # Adjust probabilities based on geometric features
        if geometric_features['mouth_ratio'] > 0.7:  # Wide open mouth
            emotions['surprised'] = max(emotions['surprised'], 0.6)
        elif geometric_features['mouth_ratio'] > 0.5:  # Smile
            emotions['happy'] = max(emotions['happy'], 0.5)
            
        # Normalize probabilities
        total = sum(emotions.values())
        if total > 0:
            emotions = {k: v/total for k, v in emotions.items()}
            
        return emotions
        
    def _get_neutral_emotion(self):
        """Return neutral emotion state."""
        return {emotion: 1.0 if emotion == "neutral" else 0.0 
                for emotion in self.emotions}