"""
Utilities for evaluating and visualizing emotion recognition model performance.
"""
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import torch
import torch.nn.functional as F
from tqdm import tqdm

def evaluate_model(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: str,
    class_names: List[str]
) -> Tuple[Dict[str, float], np.ndarray, Dict[str, Dict[str, float]]]:
    """
    Evaluate model performance on test set.
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to run evaluation on
        class_names: List of emotion class names
        
    Returns:
        tuple: (metrics, confusion matrix, detailed report)
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for features, labels in tqdm(test_loader, desc="Evaluating"):
            features = features.to(device)
            labels = labels.squeeze().to(device)
            
            outputs, _ = model(features)
            probs = F.softmax(outputs, dim=1)
            
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    # Calculate metrics
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        output_dict=True
    )
    
    # Calculate additional metrics
    all_probs = np.array(all_probs)
    entropy = -np.sum(all_probs * np.log2(all_probs + 1e-8), axis=1)
    confidence = np.max(all_probs, axis=1)
    
    metrics = {
        'accuracy': report['accuracy'],
        'macro_f1': report['macro avg']['f1-score'],
        'mean_confidence': float(np.mean(confidence)),
        'mean_entropy': float(np.mean(entropy))
    }
    
    return metrics, cm, report

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> None:
    """
    Plot confusion matrix.
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        save_path: Path to save plot
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 4)
) -> None:
    """
    Plot training history.
    
    Args:
        history: Training history dictionary
        save_path: Path to save plot
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Validation')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train')
    plt.plot(history['val_acc'], label='Validation')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_attention_map(
    attention: np.ndarray,
    audio_features: np.ndarray,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 4)
) -> None:
    """
    Plot attention weights over audio features.
    
    Args:
        attention: Attention weights
        audio_features: Audio features
        save_path: Path to save plot
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    # Plot spectrogram
    plt.subplot(2, 1, 1)
    plt.imshow(audio_features.T, aspect='auto', origin='lower')
    plt.title('Audio Features')
    plt.ylabel('Frequency')
    
    # Plot attention weights
    plt.subplot(2, 1, 2)
    plt.plot(attention)
    plt.title('Attention Weights')
    plt.xlabel('Time')
    plt.ylabel('Weight')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def analyze_model_errors(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: str,
    class_names: List[str],
    save_dir: Optional[str] = None
) -> Dict:
    """
    Analyze model prediction errors.
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to run analysis on
        class_names: List of class names
        save_dir: Directory to save error analysis plots
        
    Returns:
        dict: Error analysis results
    """
    model.eval()
    errors = {
        'misclassified_samples': [],
        'confidence_distribution': [],
        'error_types': {}
    }
    
    with torch.no_grad():
        for features, labels in tqdm(test_loader, desc="Analyzing errors"):
            features = features.to(device)
            labels = labels.squeeze().to(device)
            
            outputs, attention = model(features)
            probs = F.softmax(outputs, dim=1)
            confidence, predicted = probs.max(1)
            
            # Find errors
            errors_mask = predicted != labels
            for i in range(len(labels)):
                if errors_mask[i]:
                    true_label = class_names[labels[i]]
                    pred_label = class_names[predicted[i]]
                    conf = float(confidence[i])
                    
                    # Store error details
                    error_key = f"{true_label}->{pred_label}"
                    if error_key not in errors['error_types']:
                        errors['error_types'][error_key] = []
                    errors['error_types'][error_key].append(conf)
                    
                    errors['misclassified_samples'].append({
                        'true_label': true_label,
                        'predicted_label': pred_label,
                        'confidence': conf,
                        'probabilities': probs[i].cpu().numpy().tolist()
                    })
                    
            errors['confidence_distribution'].extend(confidence.cpu().numpy())
            
    # Calculate error statistics
    error_stats = {
        'total_errors': len(errors['misclassified_samples']),
        'mean_error_confidence': np.mean(
            [e['confidence'] for e in errors['misclassified_samples']]
        ),
        'common_error_types': {
            k: len(v) for k, v in sorted(
                errors['error_types'].items(),
                key=lambda x: len(x[1]),
                reverse=True
            )
        }
    }
    
    # Plot error analysis if save_dir provided
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        
        # Plot confidence distribution
        plt.figure(figsize=(8, 6))
        plt.hist(errors['confidence_distribution'], bins=50)
        plt.title('Confidence Distribution')
        plt.xlabel('Confidence')
        plt.ylabel('Count')
        plt.savefig(os.path.join(save_dir, 'confidence_dist.png'))
        plt.close()
        
        # Plot common error types
        plt.figure(figsize=(12, 6))
        error_types = list(error_stats['common_error_types'].keys())
        error_counts = list(error_stats['common_error_types'].values())
        plt.bar(range(len(error_types)), error_counts)
        plt.xticks(range(len(error_types)), error_types, rotation=45, ha='right')
        plt.title('Common Error Types')
        plt.xlabel('Error Type')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'error_types.png'))
        plt.close()
        
    return {**errors, **error_stats}