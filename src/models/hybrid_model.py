"""
Hybrid DiagCovidPNA Model - 2-Stage Hierarchical Classification

Stage 1 (3-class): Normal vs COVID-19 vs Pneumonia
Stage 2 (2-class): Bacterial vs Viral (only if Stage 1 = Pneumonia)
"""

import numpy as np
from tensorflow.keras.models import load_model


class HybridDiagCovidPNA:
    """
    Hybrid 2-stage classification pipeline.
    
    Pipeline:
    1. Stage 1: Classify as Normal(0), COVID-19(1), or Pneumonia(2)
    2. If Pneumonia → Stage 2: Classify as Bacterial(0) or Viral(1)
    3. Map results back to 4-class format
    """
    
    # Final 4-class mapping
    CLASS_NAMES_4CLASS = ['Normal', 'COVID-19', 'Bacterial Pneumonia', 'Viral Pneumonia']
    
    # Stage 1 (3-class) mapping
    STAGE1_CLASSES = ['Normal', 'COVID-19', 'Pneumonia']
    STAGE1_NORMAL = 0
    STAGE1_COVID = 1
    STAGE1_PNEUMONIA = 2
    
    # Stage 2 (2-class) mapping
    STAGE2_CLASSES = ['Bacterial', 'Viral']
    STAGE2_BACTERIAL = 0
    STAGE2_VIRAL = 1
    
    # Mapping from hybrid output to 4-class
    HYBRID_TO_4CLASS = {
        (STAGE1_NORMAL, None): 0,              # Normal → 0
        (STAGE1_COVID, None): 1,               # COVID-19 → 1
        (STAGE1_PNEUMONIA, STAGE2_BACTERIAL): 2,  # Pneumonia + Bacterial → 2
        (STAGE1_PNEUMONIA, STAGE2_VIRAL): 3      # Pneumonia + Viral → 3
    }
    
    def __init__(self, model_stage1, model_stage2):
        """
        Initialize hybrid model.
        
        Args:
            model_stage1: Trained 3-class model (or path to .h5 file)
            model_stage2: Trained 2-class model (or path to .h5 file)
        """
        # Load models if paths are provided
        if isinstance(model_stage1, str):
            self.model_stage1 = load_model(model_stage1)
        else:
            self.model_stage1 = model_stage1
        
        if isinstance(model_stage2, str):
            self.model_stage2 = load_model(model_stage2)
        else:
            self.model_stage2 = model_stage2
    
    def predict_single(self, image, return_proba=False):
        """
        Predict for a single image.
        
        Args:
            image (np.array): Preprocessed image (299x299x3)
            return_proba (bool): Whether to return probabilities
        
        Returns:
            int or tuple: Predicted class (0-3) or (class, stage1_proba, stage2_proba)
        """
        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Stage 1: Classify as Normal/COVID/Pneumonia
        stage1_proba = self.model_stage1.predict(image, verbose=0)[0]
        stage1_pred = np.argmax(stage1_proba)
        
        # Check if pneumonia
        if stage1_pred == self.STAGE1_PNEUMONIA:
            # Stage 2: Classify as Bacterial/Viral
            stage2_proba = self.model_stage2.predict(image, verbose=0)[0]
            stage2_pred = np.argmax(stage2_proba)
            
            # Map to 4-class
            final_class = self.HYBRID_TO_4CLASS[(stage1_pred, stage2_pred)]
            
            if return_proba:
                return final_class, stage1_proba, stage2_proba
            else:
                return final_class
        else:
            # Normal or COVID-19
            final_class = self.HYBRID_TO_4CLASS[(stage1_pred, None)]
            
            if return_proba:
                return final_class, stage1_proba, None
            else:
                return final_class
    
    def predict(self, images, batch_size=32, verbose=1):
        """
        Predict for multiple images.
        
        Args:
            images (np.array): Array of preprocessed images
            batch_size (int): Batch size for prediction
            verbose (int): Verbosity level
        
        Returns:
            np.array: Array of predicted classes (0-3)
        """
        n_samples = len(images)
        predictions = np.zeros(n_samples, dtype=np.int32)
        
        # Stage 1: Predict all images
        if verbose:
            print("Stage 1: Classifying as Normal/COVID/Pneumonia...")
        
        stage1_proba = self.model_stage1.predict(images, batch_size=batch_size, verbose=verbose)
        stage1_preds = np.argmax(stage1_proba, axis=1)
        
        # Find pneumonia cases
        pneumonia_mask = (stage1_preds == self.STAGE1_PNEUMONIA)
        pneumonia_indices = np.where(pneumonia_mask)[0]
        
        if verbose:
            print(f"  Normal: {np.sum(stage1_preds == 0)}")
            print(f"  COVID-19: {np.sum(stage1_preds == 1)}")
            print(f"  Pneumonia: {len(pneumonia_indices)}")
        
        # Stage 2: Predict only pneumonia cases
        if len(pneumonia_indices) > 0:
            if verbose:
                print(f"\nStage 2: Classifying {len(pneumonia_indices)} pneumonia cases...")
            
            pneumonia_images = images[pneumonia_indices]
            stage2_proba = self.model_stage2.predict(
                pneumonia_images,
                batch_size=batch_size,
                verbose=verbose
            )
            stage2_preds = np.argmax(stage2_proba, axis=1)
            
            if verbose:
                print(f"  Bacterial: {np.sum(stage2_preds == 0)}")
                print(f"  Viral: {np.sum(stage2_preds == 1)}")
        
        # Map to final 4-class predictions
        for i in range(n_samples):
            stage1_pred = stage1_preds[i]
            
            if stage1_pred == self.STAGE1_PNEUMONIA:
                # Find index in pneumonia subset
                idx_in_pneumonia = np.where(pneumonia_indices == i)[0][0]
                stage2_pred = stage2_preds[idx_in_pneumonia]
                predictions[i] = self.HYBRID_TO_4CLASS[(stage1_pred, stage2_pred)]
            else:
                predictions[i] = self.HYBRID_TO_4CLASS[(stage1_pred, None)]
        
        return predictions
    
    def predict_proba(self, images, batch_size=32, verbose=1):
        """
        Predict probabilities for all 4 classes.
        This is an approximation based on the 2-stage predictions.
        
        Args:
            images (np.array): Array of preprocessed images
            batch_size (int): Batch size
            verbose (int): Verbosity level
        
        Returns:
            np.array: Probability matrix (n_samples, 4)
        """
        n_samples = len(images)
        proba_4class = np.zeros((n_samples, 4))
        
        # Stage 1 predictions
        stage1_proba = self.model_stage1.predict(images, batch_size=batch_size, verbose=verbose)
        stage1_preds = np.argmax(stage1_proba, axis=1)
        
        pneumonia_mask = (stage1_preds == self.STAGE1_PNEUMONIA)
        pneumonia_indices = np.where(pneumonia_mask)[0]
        
        # Stage 2 predictions for pneumonia cases
        if len(pneumonia_indices) > 0:
            pneumonia_images = images[pneumonia_indices]
            stage2_proba = self.model_stage2.predict(
                pneumonia_images,
                batch_size=batch_size,
                verbose=verbose
            )
        
        # Construct 4-class probabilities
        for i in range(n_samples):
            if stage1_preds[i] == self.STAGE1_NORMAL:
                # Normal
                proba_4class[i, 0] = stage1_proba[i, 0]
            elif stage1_preds[i] == self.STAGE1_COVID:
                # COVID-19
                proba_4class[i, 1] = stage1_proba[i, 1]
            else:
                # Pneumonia - split between bacterial and viral
                idx_in_pneumonia = np.where(pneumonia_indices == i)[0][0]
                pneumonia_prob = stage1_proba[i, 2]
                bacterial_prob = stage2_proba[idx_in_pneumonia, 0]
                viral_prob = stage2_proba[idx_in_pneumonia, 1]
                
                proba_4class[i, 2] = pneumonia_prob * bacterial_prob  # Bacterial
                proba_4class[i, 3] = pneumonia_prob * viral_prob      # Viral
        
        return proba_4class


if __name__ == '__main__':
    # Test hybrid model structure
    print("Testing Hybrid DiagCovidPNA Model...")
    
    print("\nClass mappings:")
    print(f"  4-class: {HybridDiagCovidPNA.CLASS_NAMES_4CLASS}")
    print(f"  Stage 1 (3-class): {HybridDiagCovidPNA.STAGE1_CLASSES}")
    print(f"  Stage 2 (2-class): {HybridDiagCovidPNA.STAGE2_CLASSES}")
    
    print("\nHybrid to 4-class mapping:")
    for key, value in HybridDiagCovidPNA.HYBRID_TO_4CLASS.items():
        print(f"  {key} → {value} ({HybridDiagCovidPNA.CLASS_NAMES_4CLASS[value]})")
    
    print("\nTest complete!")
