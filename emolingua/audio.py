"""
Speech Emotion Recognition module.
Handles audio capture and emotion analysis from voice.
"""
import numpy as np
import librosa
import pyaudio
import queue
import threading
from .models.emotion_recognition import EmotionModelManager
from .models.emotion_model import EmotionModel

class SpeechEmotionRecognition:
    def __init__(self, model_path=None):
        self.emotions = ["happy", "sad", "angry", "anxious", "surprised", "neutral"]
        self.feature_extractor = EmotionModel()
        self.emotion_model = EmotionModelManager(model_path)
        
        self.audio_config = {
            "format": pyaudio.paFloat32,
            "channels": 1,
            "rate": 16000,
            "chunk": 1024
        }
        self.audio_buffer = queue.Queue()
        self.is_recording = False
        self.buffer_seconds = 3  # Amount of audio to analyze at once
        
        # Store attention maps for visualization
        self.last_attention = None
    
    def start_stream(self):
        """Initialize and start audio stream."""
        self.audio = pyaudio.PyAudio()
        self.stream = self.audio.open(
            format=self.audio_config["format"],
            channels=self.audio_config["channels"],
            rate=self.audio_config["rate"],
            input=True,
            frames_per_buffer=self.audio_config["chunk"],
            stream_callback=self._audio_callback
        )
        self.is_recording = True
        self.processing_thread = threading.Thread(target=self._process_audio_buffer)
        self.processing_thread.start()
        
    def stop_stream(self):
        """Stop and clean up audio stream."""
        self.is_recording = False
        if hasattr(self, 'stream'):
            self.stream.stop_stream()
            self.stream.close()
        if hasattr(self, 'audio'):
            self.audio.terminate()
        if hasattr(self, 'processing_thread'):
            self.processing_thread.join()
            
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Callback function for audio stream."""
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        self.audio_buffer.put(audio_data)
        return (in_data, pyaudio.paContinue)
    
    def _process_audio_buffer(self):
        """Process audio data from buffer continuously."""
        buffer_size = int(self.audio_config["rate"] * self.buffer_seconds)
        audio_buffer = np.array([])
        
        while self.is_recording:
            try:
                # Get data from buffer
                data = self.audio_buffer.get(timeout=1)
                audio_buffer = np.append(audio_buffer, data)
                
                # Process when we have enough data
                if len(audio_buffer) >= buffer_size:
                    self.process_audio(audio_buffer[:buffer_size])
                    # Keep the overflow
                    audio_buffer = audio_buffer[buffer_size:]
                    
            except queue.Empty:
                continue
            
    def process_audio(self, audio_data):
        """
        Process audio data and predict emotion using deep learning model.
        
        Args:
            audio_data (numpy.ndarray): Raw audio signal
            
        Returns:
            dict: Emotion probabilities
        """
        try:
            # Extract features
            features = self.feature_extractor.extract_features(audio_data)
            if features is None:
                return self._get_neutral_emotions()
            
            # Get model predictions and attention map
            emotions, attention = self.emotion_model.predict_emotion(features)
            self.last_attention = attention
            
            return emotions
            
        except Exception as e:
            print(f"Error processing audio: {str(e)}")
            return self._get_neutral_emotions()
            
    def _get_neutral_emotions(self):
        """Return neutral emotion state."""
        return {emotion: 1.0 if emotion == "neutral" else 0.0 
                for emotion in self.emotions}