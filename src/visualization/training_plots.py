"""
Training visualization - generate Figures 11 and 13.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os


def plot_training_history(history, save_path=None, title="Training History"):
    """
    Plot training and validation accuracy/loss curves.
    
    Args:
        history: Training history object or dict
        save_path (str, optional): Path to save figure
        title (str): Plot title
    """
    # Extract history dict
    if hasattr(history, 'history'):
        history = history.history
    
    # Create figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy
    axes[0].plot(history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Plot loss
    axes[1].plot(history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history['val_loss'], label='Validation Loss', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    return fig


def generate_figure_11(history_path, save_path='outputs/plots/figure_11.png'):
    """
    Generate Figure 11: 4-class model training curves.
    
    Args:
        history_path (str): Path to training history CSV
        save_path (str): Path to save figure
    """
    # Load history
    history_df = pd.read_csv(history_path)
    history = history_df.to_dict('list')
    
    # Plot
    fig = plot_training_history(
        history,
        save_path=save_path,
        title="Figure 11: DiagCovidPNA 4-Class Model Training"
    )
    
    plt.close(fig)
    return fig


def generate_figure_13(
    history_3class_path,
    history_2class_path,
    save_path='outputs/plots/figure_13.png'
):
    """
    Generate Figure 13: Hybrid models training curves.
    
    Args:
        history_3class_path (str): Path to 3-class training history
        history_2class_path (str): Path to 2-class training history
        save_path (str): Path to save figure
    """
    # Load histories
    history_3class = pd.read_csv(history_3class_path).to_dict('list')
    history_2class = pd.read_csv(history_2class_path).to_dict('list')
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 3-class model - Accuracy
    axes[0, 0].plot(history_3class['accuracy'], label='Train', linewidth=2)
    axes[0, 0].plot(history_3class['val_accuracy'], label='Validation', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=10)
    axes[0, 0].set_ylabel('Accuracy', fontsize=10)
    axes[0, 0].set_title('3-Class Model Accuracy', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 3-class model - Loss
    axes[0, 1].plot(history_3class['loss'], label='Train', linewidth=2)
    axes[0, 1].plot(history_3class['val_loss'], label='Validation', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=10)
    axes[0, 1].set_ylabel('Loss', fontsize=10)
    axes[0, 1].set_title('3-Class Model Loss', fontsize=12, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 2-class model - Accuracy
    axes[1, 0].plot(history_2class['accuracy'], label='Train', linewidth=2)
    axes[1, 0].plot(history_2class['val_accuracy'], label='Validation', linewidth=2)
    axes[1, 0].set_xlabel('Epoch', fontsize=10)
    axes[1, 0].set_ylabel('Accuracy', fontsize=10)
    axes[1, 0].set_title('2-Class Model Accuracy', fontsize=12, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 2-class model - Loss
    axes[1, 1].plot(history_2class['loss'], label='Train', linewidth=2)
    axes[1, 1].plot(history_2class['val_loss'], label='Validation', linewidth=2)
    axes[1, 1].set_xlabel('Epoch', fontsize=10)
    axes[1, 1].set_ylabel('Loss', fontsize=10)
    axes[1, 1].set_title('2-Class Model Loss', fontsize=12, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Figure 13: Hybrid DiagCovidPNA Models Training', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure 13 saved to: {save_path}")
    
    plt.close(fig)
    return fig


if __name__ == '__main__':
    print("Training plots module loaded successfully!")
    print("Use this to generate Figures 11 and 13.")
