"""
Training script for the speech emotion recognition model.
Supports training on RAVDESS and custom datasets.
"""
import os
import argparse
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from ..models.emotion_recognition import EmotionCNNLSTM
from ..models.emotion_model import EmotionModel

class EmotionDataset(Dataset):
    def __init__(
        self,
        audio_paths: List[str],
        labels: List[int],
        feature_extractor: EmotionModel,
        augment: bool = False
    ):
        self.audio_paths = audio_paths
        self.labels = labels
        self.feature_extractor = feature_extractor
        self.augment = augment
        
    def __len__(self):
        return len(self.audio_paths)
        
    def __getitem__(self, idx):
        # Load and process audio file
        audio_path = self.audio_paths[idx]
        try:
            # Load audio using librosa
            audio, _ = self.feature_extractor.load_audio(audio_path)
            
            # Apply augmentation if enabled
            if self.augment:
                audio = self._augment_audio(audio)
                
            # Extract features
            features = self.feature_extractor.extract_features(audio)
            if features is None:
                raise ValueError(f"Failed to extract features from {audio_path}")
                
            # Stack features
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
            x = torch.FloatTensor(x)
            
            # Get label
            y = torch.LongTensor([self.labels[idx]])
            
            return x, y
            
        except Exception as e:
            print(f"Error processing {audio_path}: {str(e)}")
            return None
            
    def _augment_audio(self, audio: np.ndarray) -> np.ndarray:
        """Apply random augmentations to audio."""
        # Time stretching
        stretch_factor = np.random.uniform(0.8, 1.2)
        audio = self.feature_extractor.time_stretch(audio, stretch_factor)
        
        # Pitch shifting
        n_steps = np.random.randint(-2, 3)
        audio = self.feature_extractor.pitch_shift(audio, n_steps)
        
        # Add noise
        noise_factor = np.random.uniform(0, 0.02)
        noise = np.random.randn(len(audio))
        audio = audio + noise_factor * noise
        
        return audio

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int,
    device: str,
    learning_rate: float = 0.001,
    save_dir: str = "checkpoints",
    early_stopping_patience: int = 5
) -> Dict:
    """
    Train the emotion recognition model.
    
    Args:
        model: The model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of epochs to train
        device: Device to train on
        learning_rate: Learning rate
        save_dir: Directory to save checkpoints
        early_stopping_patience: Number of epochs to wait for improvement
        
    Returns:
        dict: Training history
    """
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialize optimizer and loss function
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
    }
    
    # Early stopping variables
    best_val_loss = float('inf')
    patience_counter = 0
    
    # Training loop
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (features, labels) in enumerate(tqdm(train_loader)):
            features = features.to(device)
            labels = labels.squeeze().to(device)
            
            # Forward pass
            outputs, _ = model(features)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
        train_loss = train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(device)
                labels = labels.squeeze().to(device)
                
                outputs, _ = model(features)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        # Update history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save checkpoint if validation loss improved
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            checkpoint_path = os.path.join(
                save_dir,
                f"model_epoch{epoch+1}_valloss{val_loss:.4f}.pth"
            )
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")
        else:
            patience_counter += 1
            
        # Early stopping
        if patience_counter >= early_stopping_patience:
            print("\nEarly stopping triggered!")
            break
            
    return history

def main():
    parser = argparse.ArgumentParser(description="Train emotion recognition model")
    parser.add_argument("--data_dir", type=str, required=True,
                       help="Directory containing audio files")
    parser.add_argument("--save_dir", type=str, default="checkpoints",
                       help="Directory to save model checkpoints")
    parser.add_argument("--epochs", type=int, default=50,
                       help="Number of epochs to train")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=0.001,
                       help="Learning rate")
    parser.add_argument("--gpu", action="store_true",
                       help="Use GPU for training if available")
    
    args = parser.parse_args()
    
    # Set device
    device = "cuda" if args.gpu and torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Initialize feature extractor
    feature_extractor = EmotionModel()
    
    # Load dataset
    # TODO: Implement dataset loading logic based on your data structure
    audio_paths = []  # List of audio file paths
    labels = []      # List of corresponding emotion labels
    
    # Split dataset
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        audio_paths, labels, test_size=0.2, random_state=42
    )
    
    # Create data loaders
    train_dataset = EmotionDataset(
        train_paths, train_labels,
        feature_extractor, augment=True
    )
    val_dataset = EmotionDataset(
        val_paths, val_labels,
        feature_extractor, augment=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4
    )
    
    # Initialize model
    model = EmotionCNNLSTM().to(device)
    
    # Train model
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        device=device,
        learning_rate=args.learning_rate,
        save_dir=args.save_dir
    )
    
    # Save training history
    history_path = os.path.join(args.save_dir, "training_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"Saved training history to {history_path}")

if __name__ == "__main__":
    main()