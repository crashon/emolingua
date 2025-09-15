"""
Deep learning model for speech emotion recognition.
Implements a CNN-LSTM architecture trained on the RAVDESS dataset.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

class EmotionCNNLSTM(nn.Module):
    def __init__(
        self,
        num_emotions: int = 6,
        num_channels: int = 1,
        seq_length: int = 128,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.5
    ):
        """
        CNN-LSTM model for speech emotion recognition.
        
        Args:
            num_emotions (int): Number of emotion classes
            num_channels (int): Number of input channels
            seq_length (int): Length of input sequence
            lstm_hidden (int): LSTM hidden dimension
            lstm_layers (int): Number of LSTM layers
            dropout (float): Dropout probability
        """
        super().__init__()
        
        # CNN layers
        self.conv1 = nn.Conv2d(num_channels, 16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        
        # Calculate CNN output size
        self.cnn_output_height = seq_length // 8  # After 3 pooling layers
        self.cnn_output_width = 64  # Number of filters in last conv layer
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=self.cnn_output_width,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 1),
            nn.Tanh()
        )
        
        # Output layers
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(lstm_hidden * 2, lstm_hidden)
        self.fc2 = nn.Linear(lstm_hidden, num_emotions)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the model.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch, channels, time, freq)
            
        Returns:
            tuple: (emotion logits, attention weights)
        """
        # CNN feature extraction
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        # Reshape for LSTM
        batch_size = x.size(0)
        x = x.permute(0, 2, 1, 3)  # (batch, time, channels, freq)
        x = x.reshape(batch_size, -1, self.cnn_output_width)
        
        # LSTM processing
        lstm_out, _ = self.lstm(x)  # (batch, time, hidden*2)
        
        # Attention mechanism
        attention_weights = self.attention(lstm_out)  # (batch, time, 1)
        attention_weights = F.softmax(attention_weights, dim=1)
        attended = torch.bmm(
            lstm_out.transpose(1, 2),
            attention_weights
        ).squeeze(2)  # (batch, hidden*2)
        
        # Final classification
        x = self.dropout(attended)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x, attention_weights
        
class EmotionModelManager:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Manager for the emotion recognition model.
        
        Args:
            model_path (str, optional): Path to pre-trained model weights
            device (str): Device to run model on ('cuda' or 'cpu')
        """
        self.device = device
        self.model = EmotionCNNLSTM().to(device)
        
        # Load pre-trained weights if available
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
            
        self.emotions = ["happy", "sad", "angry", "anxious", "surprised", "neutral"]
        
    def load_model(self, model_path: str) -> None:
        """Load pre-trained model weights."""
        try:
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print(f"Loaded model from {model_path}")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            
    def save_model(self, model_path: str) -> None:
        """Save model weights."""
        try:
            torch.save(self.model.state_dict(), model_path)
            print(f"Saved model to {model_path}")
        except Exception as e:
            print(f"Error saving model: {str(e)}")
            
    def preprocess_features(
        self,
        features: Dict[str, np.ndarray]
    ) -> torch.Tensor:
        """
        Preprocess extracted features for model input.
        
        Args:
            features (dict): Dictionary of extracted features
            
        Returns:
            torch.Tensor: Preprocessed features
        """
        # Stack relevant features
        feature_list = [
            features['mfcc'],
            features['mel_spec_db'],
            np.expand_dims(features['zcr'], 0),
            np.expand_dims(features['rmse'], 0),
            np.expand_dims(features['spectral_centroid'], 0)
        ]
        
        # Normalize features
        normalized_features = [(f - f.mean()) / (f.std() + 1e-8)
                             for f in feature_list]
        
        # Stack and convert to tensor
        x = np.stack(normalized_features, axis=0)
        x = torch.FloatTensor(x).unsqueeze(0)  # Add batch dimension
        return x.to(self.device)
        
    def predict_emotion(
        self,
        features: Dict[str, np.ndarray]
    ) -> Tuple[Dict[str, float], float]:
        """
        Predict emotion probabilities from audio features.
        
        Args:
            features (dict): Dictionary of extracted features
            
        Returns:
            tuple: (emotion probabilities, attention map)
        """
        self.model.eval()
        
        with torch.no_grad():
            # Preprocess features
            x = self.preprocess_features(features)
            
            # Get model predictions
            logits, attention = self.model(x)
            probs = F.softmax(logits, dim=1).squeeze()
            
            # Convert to dictionary
            emotion_probs = {
                emotion: float(prob)
                for emotion, prob in zip(self.emotions, probs)
            }
            
            return emotion_probs, attention.squeeze().cpu().numpy()