"""
Facial landmark analysis module.
Implements advanced facial feature extraction and expression analysis.
"""
import numpy as np
import mediapipe as mp
from typing import Dict, List, Optional, Tuple

class FacialLandmarkAnalyzer:
    def __init__(self):
        """Initialize MediaPipe face mesh and landmark indices."""
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.drawing_spec = self.mp_drawing.DrawingSpec(thickness=1, circle_radius=1)
        
        # Initialize landmark indices for different facial features
        self.face_oval = [
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
        ]
        
        self.lips = [
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
            308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 185,
            40, 39, 37, 0, 267, 269, 270, 409, 415, 310, 311, 312,
            13, 82, 81, 42, 183, 78
        ]
        
        self.left_eye = [
            263, 249, 390, 373, 374, 380, 381, 382, 362,
            398, 384, 385, 386, 387, 388, 466, 263
        ]
        
        self.right_eye = [
            33, 7, 163, 144, 145, 153, 154, 155, 133,
            173, 157, 158, 159, 160, 161, 246, 33
        ]
        
        self.left_eyebrow = [276, 283, 282, 295, 285]
        self.right_eyebrow = [46, 53, 52, 65, 55]
        
        # Landmark indices for emotion-specific features
        self.emotion_landmarks = {
            'smile': [61, 291, 0, 17],  # Mouth corners and center
            'surprise': [13, 14, 78, 308],  # Upper and lower lip
            'eyebrow_raise': [65, 295, 55, 285],  # Eyebrow points
            'frown': [9, 336, 285, 55]  # Forehead and eyebrow points
        }
        
    def analyze_landmarks(
        self,
        landmarks: mp.framework.formats.landmark_pb2.NormalizedLandmarkList
    ) -> Dict[str, float]:
        """
        Analyze facial landmarks to extract geometric features.
        
        Args:
            landmarks: MediaPipe face mesh landmarks
            
        Returns:
            dict: Extracted geometric features
        """
        if not landmarks:
            return {}
            
        # Convert landmarks to numpy array
        points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
        
        features = {}
        
        # Calculate eye aspect ratios
        features['left_eye_ratio'] = self._calculate_eye_ratio(
            points[self.left_eye]
        )
        features['right_eye_ratio'] = self._calculate_eye_ratio(
            points[self.right_eye]
        )
        
        # Calculate mouth aspect ratio
        features['mouth_ratio'] = self._calculate_mouth_ratio(
            points[self.lips]
        )
        
        # Calculate eyebrow positions
        features['left_eyebrow_height'] = self._calculate_eyebrow_height(
            points[self.left_eyebrow]
        )
        features['right_eyebrow_height'] = self._calculate_eyebrow_height(
            points[self.right_eyebrow]
        )
        
        # Calculate smile-related features
        features['smile_ratio'] = self._calculate_smile_ratio(
            points[self.emotion_landmarks['smile']]
        )
        
        # Calculate surprise-related features
        features['mouth_openness'] = self._calculate_mouth_openness(
            points[self.emotion_landmarks['surprise']]
        )
        
        # Calculate eyebrow movement
        features['eyebrow_raise'] = self._calculate_eyebrow_raise(
            points[self.emotion_landmarks['eyebrow_raise']]
        )
        
        # Calculate frown intensity
        features['frown_intensity'] = self._calculate_frown_intensity(
            points[self.emotion_landmarks['frown']]
        )
        
        return features
        
    def _calculate_eye_ratio(self, eye_points: np.ndarray) -> float:
        """Calculate eye aspect ratio."""
        # Vertical distances
        v1 = np.linalg.norm(eye_points[1] - eye_points[5])
        v2 = np.linalg.norm(eye_points[2] - eye_points[4])
        # Horizontal distance
        h = np.linalg.norm(eye_points[0] - eye_points[3])
        return (v1 + v2) / (2.0 * h) if h > 0 else 0.0
        
    def _calculate_mouth_ratio(self, mouth_points: np.ndarray) -> float:
        """Calculate mouth aspect ratio."""
        # Vertical distance
        v = np.linalg.norm(mouth_points[2] - mouth_points[6])
        # Horizontal distance
        h = np.linalg.norm(mouth_points[0] - mouth_points[4])
        return v / h if h > 0 else 0.0
        
    def _calculate_eyebrow_height(self, eyebrow_points: np.ndarray) -> float:
        """Calculate relative eyebrow height."""
        return np.mean(eyebrow_points[:, 1])
        
    def _calculate_smile_ratio(self, smile_points: np.ndarray) -> float:
        """Calculate smile ratio based on mouth corner positions."""
        mouth_width = np.linalg.norm(smile_points[0] - smile_points[1])
        mouth_height = np.linalg.norm(smile_points[2] - smile_points[3])
        return mouth_width / mouth_height if mouth_height > 0 else 0.0
        
    def _calculate_mouth_openness(self, mouth_points: np.ndarray) -> float:
        """Calculate mouth openness for surprise detection."""
        return np.linalg.norm(mouth_points[0] - mouth_points[1])
        
    def _calculate_eyebrow_raise(self, eyebrow_points: np.ndarray) -> float:
        """Calculate eyebrow raise intensity."""
        left = np.mean(eyebrow_points[:2], axis=0)
        right = np.mean(eyebrow_points[2:], axis=0)
        return np.linalg.norm(left - right)
        
    def _calculate_frown_intensity(self, frown_points: np.ndarray) -> float:
        """Calculate frown intensity based on eyebrow and forehead points."""
        forehead_dist = np.linalg.norm(frown_points[0] - frown_points[1])
        eyebrow_dist = np.linalg.norm(frown_points[2] - frown_points[3])
        return forehead_dist / eyebrow_dist if eyebrow_dist > 0 else 0.0
        
    def estimate_emotion(self, features: Dict[str, float]) -> Dict[str, float]:
        """
        Estimate emotion probabilities from geometric features.
        
        Args:
            features: Dictionary of geometric features
            
        Returns:
            dict: Emotion probabilities
        """
        emotions = {
            'happy': 0.0,
            'sad': 0.0,
            'angry': 0.0,
            'anxious': 0.0,
            'surprised': 0.0,
            'neutral': 0.0
        }
        
        # Happiness detection
        if features['smile_ratio'] > 1.5:
            emotions['happy'] += 0.6
            emotions['sad'] -= 0.2
            emotions['angry'] -= 0.2
            
        # Sadness detection
        if (features['mouth_ratio'] < 0.5 and 
            features['left_eyebrow_height'] < 0.3 and 
            features['right_eyebrow_height'] < 0.3):
            emotions['sad'] += 0.5
            emotions['happy'] -= 0.2
            
        # Anger detection
        if features['frown_intensity'] > 1.2:
            emotions['angry'] += 0.5
            emotions['happy'] -= 0.3
            
        # Surprise detection
        if (features['mouth_openness'] > 0.4 and 
            features['eyebrow_raise'] > 0.6):
            emotions['surprised'] += 0.7
            emotions['neutral'] -= 0.3
            
        # Anxiety detection
        if (features['left_eye_ratio'] > 0.35 and 
            features['right_eye_ratio'] > 0.35):
            emotions['anxious'] += 0.4
            emotions['neutral'] -= 0.2
            
        # Normalize values to range [0, 1]
        for emotion in emotions:
            emotions[emotion] = max(0.0, min(1.0, emotions[emotion] + 0.5))
            
        # Ensure probabilities sum to 1
        total = sum(emotions.values())
        if total > 0:
            emotions = {k: v/total for k, v in emotions.items()}
            
        return emotions
        
    def draw_landmarks(
        self,
        image: np.ndarray,
        landmarks: mp.framework.formats.landmark_pb2.NormalizedLandmarkList,
        features: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        """
        Draw facial landmarks and feature information on the image.
        
        Args:
            image: Input image
            landmarks: MediaPipe face mesh landmarks
            features: Optional dictionary of computed features
            
        Returns:
            numpy.ndarray: Annotated image
        """
        if not landmarks:
            return image
            
        img_h, img_w = image.shape[:2]
        annotated_image = image.copy()
        
        # Draw face mesh
        self.mp_drawing.draw_landmarks(
            image=annotated_image,
            landmark_list=landmarks,
            connections=self.mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.mp_drawing.DrawingSpec(
                color=(0, 255, 0), thickness=1, circle_radius=1
            )
        )
        
        # Draw feature points
        points = np.array([[int(lm.x * img_w), int(lm.y * img_h)]
                          for lm in landmarks.landmark])
        
        # Draw emotion-specific features
        if features:
            # Draw mouth state
            mouth_color = (0, 255, 0) if features.get('smile_ratio', 0) > 1.5 else (0, 0, 255)
            cv2.polylines(annotated_image, [points[self.lips]], True, mouth_color, 2)
            
            # Draw eyes state
            eye_color = (0, 255, 0) if features.get('left_eye_ratio', 0) < 0.3 else (0, 0, 255)
            cv2.polylines(annotated_image, [points[self.left_eye]], True, eye_color, 2)
            cv2.polylines(annotated_image, [points[self.right_eye]], True, eye_color, 2)
            
            # Draw eyebrows
            eyebrow_color = (0, 255, 0) if features.get('eyebrow_raise', 0) > 0.6 else (0, 0, 255)
            cv2.polylines(annotated_image, [points[self.left_eyebrow]], True, eyebrow_color, 2)
            cv2.polylines(annotated_image, [points[self.right_eyebrow]], True, eyebrow_color, 2)
            
        return annotated_image