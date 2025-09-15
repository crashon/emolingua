"""
Speech Emotion Recognition model utilities.
Handles feature extraction and model inference.
"""
import numpy as np
import librosa
import os

class EmotionModel:
    def __init__(self):
        self.sampling_rate = 16000
        self.duration = 3  # seconds
        self.n_mfcc = 40
        self.n_mels = 128
        self.hop_length = 512
        
    def extract_features(self, audio_data):
        """
        Extract audio features (MFCC, MEL spectrogram) from raw audio data.
        
        Args:
            audio_data (numpy.ndarray): Raw audio signal
            
        Returns:
            dict: Dictionary containing extracted features
        """
        try:
            # Ensure correct length
            target_length = self.sampling_rate * self.duration
            if len(audio_data) > target_length:
                audio_data = audio_data[:target_length]
            else:
                audio_data = np.pad(audio_data, (0, max(0, target_length - len(audio_data))))

            # Extract MFCC features
            mfcc = librosa.feature.mfcc(
                y=audio_data,
                sr=self.sampling_rate,
                n_mfcc=self.n_mfcc,
                hop_length=self.hop_length
            )
            
            # Extract MEL spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio_data,
                sr=self.sampling_rate,
                n_mels=self.n_mels,
                hop_length=self.hop_length
            )
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Extract additional features
            zcr = librosa.feature.zero_crossing_rate(audio_data)
            rmse = librosa.feature.rms(y=audio_data)
            spectral_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=self.sampling_rate)
            
            return {
                'mfcc': mfcc,
                'mel_spec_db': mel_spec_db,
                'zcr': zcr,
                'rmse': rmse,
                'spectral_centroid': spectral_centroid
            }
            
        except Exception as e:
            print(f"Error extracting features: {str(e)}")
            return None