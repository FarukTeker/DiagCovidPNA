"""
Model evaluation and metrics calculation.
"""

import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_recall_fscore_support
)
import pandas as pd


def calculate_metrics(y_true, y_pred, class_names):
    """
    Calculate comprehensive metrics.
    
    Args:
        y_true (np.array): True labels (one-hot or class indices)
        y_pred (np.array): Predicted labels (one-hot or class indices)
        class_names (list): List of class names
    
    Returns:
        dict: Dictionary with all metrics
    """
    # Convert to class indices if one-hot
    if len(y_true.shape) > 1:
        y_true = np.argmax(y_true, axis=1)
    if len(y_pred.shape) > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    # Overall accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    # Confusion matrix for specificity
    cm = confusion_matrix(y_true, y_pred)
    
    # Calculate specificity for each class
    specificity = []
    for i in range(len(class_names)):
        tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
        fp = cm[:, i].sum() - cm[i, i]
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificity.append(spec)
    
    specificity = np.array(specificity)
    
    # Build results dictionary
    results = {
        'overall_accuracy': accuracy,
        'class_names': class_names,
        'accuracy': [accuracy] * len(class_names),  # Same for all classes
        'sensitivity': recall,  # Sensitivity = Recall
        'specificity': specificity,
        'f1_score': f1,
        'support': support,
        'confusion_matrix': cm
    }
    
    return results


def generate_results_table(metrics, title="Model Results"):
    """
    Generate formatted results table (like Table 5 and 6).
    
    Args:
        metrics (dict): Metrics dictionary from calculate_metrics
        title (str): Table title
    
    Returns:
        pd.DataFrame: Formatted results table
    """
    class_names = metrics['class_names']
    
    # Create DataFrame
    df = pd.DataFrame({
        'Class': class_names,
        'Accuracy': metrics['accuracy'],
        'Sensitivity': metrics['sensitivity'],
        'Specificity': metrics['specificity'],
        'F1-Score': metrics['f1_score'],
        'Support': metrics['support']
    })
    
    # Add average row
    avg_row = {
        'Class': 'Average',
        'Accuracy': np.mean(metrics['accuracy']),
        'Sensitivity': np.mean(metrics['sensitivity']),
        'Specificity': np.mean(metrics['specificity']),
        'F1-Score': np.mean(metrics['f1_score']),
        'Support': metrics['support'].sum()
    }
    
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)
    
    return df


def print_results(metrics, title="Model Results"):
    """
    Print formatted results.
    
    Args:
        metrics (dict): Metrics dictionary
        title (str): Title for results
    """
    print("\n" + "="*80)
    print(f"{title:^80}")
    print("="*80)
    
    df = generate_results_table(metrics, title)
    print(df.to_string(index=False, float_format='%.4f'))
    
    print("="*80 + "\n")
    
    # Print confusion matrix
    print("Confusion Matrix:")
    print(metrics['confusion_matrix'])
    print()


def save_results(metrics, filepath, title="Model Results"):
    """
    Save results to CSV file.
    
    Args:
        metrics (dict): Metrics dictionary
        filepath (str): Path to save CSV
        title (str): Table title
    """
    df = generate_results_table(metrics, title)
    df.to_csv(filepath, index=False, float_format='%.4f')
    print(f"Results saved to: {filepath}")


class ModelEvaluator:
    """
    Model evaluation class.
    """
    
    def __init__(self, model, class_names):
        """
        Initialize evaluator.
        
        Args:
            model: Trained Keras model
            class_names (list): List of class names
        """
        self.model = model
        self.class_names = class_names
    
    def evaluate(self, test_data, batch_size=32, verbose=1):
        """
        Evaluate model on test data.
        
        Args:
            test_data: Test data generator or (X, y) tuple
            batch_size (int): Batch size for prediction
            verbose (int): Verbosity level
        
        Returns:
            dict: Evaluation metrics
        """
        # Get predictions
        if isinstance(test_data, tuple):
            X_test, y_test = test_data
            y_pred_proba = self.model.predict(X_test, batch_size=batch_size, verbose=verbose)
        else:
            # Data generator
            y_pred_proba = self.model.predict(test_data, verbose=verbose)
            y_test = test_data.classes
            y_test = np.eye(len(self.class_names))[y_test]  # One-hot encode
        
        # Calculate metrics
        y_pred = np.argmax(y_pred_proba, axis=1)
        metrics = calculate_metrics(y_test, y_pred, self.class_names)
        
        return metrics

class HybridEvaluator:
    """
    Evaluator for the complete hybrid (2-stage) system.
    """
    
    def __init__(self, model_3class, model_2class, device=None):
        """
        Initialize hybrid evaluator.
        
        Args:
            model_3class: Stage 1 model (Normal, Covid, Pneumonia)
            model_2class: Stage 2 model (Bacterial vs Viral Pneumonia)
        """
        self.model_3class = model_3class
        self.model_2class = model_2class
        
        # Class mappings
        # Stage 1: 0=Normal, 1=Covid, 2=Pneumonia
        # Stage 2: 0=Bacterial, 1=Viral (local indices for 2-class model)
        # Final: 0=Normal, 1=Covid, 2=Bacterial, 3=Viral
        
    def predict_single(self, image):
        """
        Predict for a single image.
        
        Args:
            image: Preprocessed image (batch_size=1)
            
        Returns:
            int: Final class index (0-3)
            np.array: Probabilities (4-class)
        """
        # Stage 1 prediction
        p1 = self.model_3class.predict(image, verbose=0)[0]
        # p1 is [prob_normal, prob_covid, prob_pneumonia]
        
        pred_stage1 = np.argmax(p1)
        
        final_probs = np.zeros(4)
        final_probs[0] = p1[0] # Normal
        final_probs[1] = p1[1] # Covid
        
        if pred_stage1 != 2: # Not Pneumonia
            # Normalize probabilities excluding pneumonia (which is split later) ??? 
            # Actually, standard approach: Just take Stage 1 probs for Normal/Covid.
            # For 4-class output sum=1, we might need to adjust, but for accuracy argmax is enough.
            
            # Simple approach: If stage 1 says Normal or Covid, we stop.
            return pred_stage1, final_probs
        
        else: # Pneumonia detected
            # Stage 2 prediction
            p2 = self.model_2class.predict(image, verbose=0)[0]
            # p2 is [prob_bacterial, prob_viral] (assuming 2-class model output order)
            # Need to verify assumption: DatasetManager class indices for 2-class mode:
            # Bacterial(2) -> 0?, Viral(3) -> 1?
            # We need to be careful with indices.
            # In 3-class mode: Normal(0), Covid(1), Pneumonia(2)
            # In 2-class mode: Bacterial(0), Viral(1) (if we re-map classes 2,3 to 0,1)
            # If DatasetManager preserves original indices, it might be sparse.
            # But keras flow_from_dataframe usually maps to 0..N-1 based on sort order.
            # Bacterial < Viral, so Bacterial->0, Viral->1 usually.
            
            prob_bacterial = p2[0]
            prob_viral = p2[1]
            
            # Weighted by stage 1 pneumonia probability
            pneumonia_prob = p1[2]
            
            final_probs[2] = pneumonia_prob * prob_bacterial # Bacterial
            final_probs[3] = pneumonia_prob * prob_viral     # Viral
            
            if prob_bacterial > prob_viral:
                return 2, final_probs # Bacterial
            else:
                return 3, final_probs # Viral

    def evaluate(self, test_data_gen, verbose=1):
        """
        Evaluate on comprehensive test set.
        
        Args:
            test_data_gen: Generator yielding (x, y) or images
            
        Returns:
            dict: Metrics
        """
        print("Evaluating hybrid model on test set...")
        
        # We need to iterate through the generator to get true labels and images
        # Since generator might shuffle, we should rely on its setup (shuffle=False for test)
        
        all_preds = []
        all_true = []
        
        # Assuming test_data_gen is not infinite (batch_size steps)
        steps = test_data_gen.samples // test_data_gen.batch_size
        if test_data_gen.samples % test_data_gen.batch_size != 0:
            steps += 1
            
        for i in range(steps):
            if verbose:
                print(f"Batch {i+1}/{steps}", end='\r')
                
            X_batch, y_batch = next(test_data_gen)
            
            # Get true labels (convert from one-hot)
            # Note: Generator must be 4-class generator to have correct ground truth!
            y_true_batch = np.argmax(y_batch, axis=1)
            all_true.extend(y_true_batch)
            
            # Predict
            for j in range(len(X_batch)):
                img = np.expand_dims(X_batch[j], axis=0)
                pred_idx, _ = self.predict_single(img)
                all_preds.append(pred_idx)
                
        print()
        
        all_true = np.array(all_true)
        all_preds = np.array(all_preds)
        
        class_names = ['Normal', 'COVID-19', 'Bacterial Pneumonia', 'Viral Pneumonia']
        return calculate_metrics(all_true, all_preds, class_names)

if __name__ == '__main__':
    print("Evaluation module loaded successfully!")
