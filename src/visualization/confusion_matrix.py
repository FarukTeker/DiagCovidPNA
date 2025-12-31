"""
Confusion matrix visualization for Figure 12.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os


def plot_confusion_matrix(cm, class_names, save_path=None, title="Confusion Matrix"):
    """
    Plot confusion matrix as heatmap (like Figure 12).
    
    Args:
        cm (np.array): Confusion matrix
        class_names (list): Class names
        save_path (str): Path to save figure
        title (str): Plot title
    
    Returns:
        fig: Matplotlib figure
    """
    # Normalize to percentages
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create heatmap
    sns.heatmap(cm_percent, annot=True, fmt='.2f', cmap='YlOrBr',
                xticklabels=class_names, yticklabels=class_names,
                cbar=True, square=True, linewidths=0.5)
    
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
    
    return fig


def generate_figure_12(cm_2class, cm_3class, cm_4class, 
                       save_path='outputs/plots/Figure_12_Confusion_Matrices.png'):
    """
    Generate Figure 12: All three confusion matrices for Hybrid DiagCovidPNA.
    
    Args:
        cm_2class (np.array): 2×2 confusion matrix (Model 8 - Bacterial vs Viral)
        cm_3class (np.array): 3×3 confusion matrix (Model 9 - Normal/COVID/Pneumonia)
        cm_4class (np.array): 4×4 confusion matrix (Model 10 - Full hybrid)
        save_path (str): Path to save combined figure
    
    Returns:
        fig: Matplotlib figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Model 8 (2-class): Bacterial vs Viral
    cm_2_percent = cm_2class.astype('float') / cm_2class.sum(axis=1)[:, np.newaxis] * 100
    sns.heatmap(cm_2_percent, annot=True, fmt='.2f', cmap='YlOrBr',
                xticklabels=['Bacterial PNA', 'Viral PNA'],
                yticklabels=['Bacterial PNA', 'Viral PNA'],
                ax=axes[0], square=True, cbar=False, linewidths=0.5)
    axes[0].set_title('(a) Model 8', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('True Label', fontsize=10)
    axes[0].set_xlabel('Predicted Label', fontsize=10)
    
    # Model 9 (3-class): Normal, COVID-19, Pneumonia
    cm_3_percent = cm_3class.astype('float') / cm_3class.sum(axis=1)[:, np.newaxis] * 100
    sns.heatmap(cm_3_percent, annot=True, fmt='.2f', cmap='YlOrBr',
                xticklabels=['Normal', 'COVID-19', 'Pneumonia'],
                yticklabels=['Normal', 'COVID-19', 'Pneumonia'],
                ax=axes[1], square=True, cbar=False, linewidths=0.5)
    axes[1].set_title('(b) Model 9', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('True Label', fontsize=10)
    axes[1].set_xlabel('Predicted Label', fontsize=10)
    
    # Model 10 (4-class): Full hybrid result
    cm_4_percent = cm_4class.astype('float') / cm_4class.sum(axis=1)[:, np.newaxis] * 100
    sns.heatmap(cm_4_percent, annot=True, fmt='.2f', cmap='YlOrBr',
                xticklabels=['Normal', 'COVID-19', 'Bacterial PNA', 'Viral PNA'],
                yticklabels=['Normal', 'COVID-19', 'Bacterial PNA', 'Viral PNA'],
                ax=axes[2], square=True, cbar=False, linewidths=0.5)
    axes[2].set_title('(c) Model 10', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('True Label', fontsize=10)
    axes[2].set_xlabel('Predicted Label', fontsize=10)
    
    plt.suptitle('Figure 12: Confusion matrices of Hybrid DiagCovidPNA method', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure 12 saved to: {save_path}")
    
    plt.close()
    return fig
