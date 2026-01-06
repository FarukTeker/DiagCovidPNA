"""
Dataset loader for COVID-19 and Pneumonia classification.
Handles loading images from directory structure and creating data generators.
"""

import os
import numpy as np
import cv2
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import pandas as pd


class CovidPneumoniaDataset:
    """
    Dataset class for loading COVID-19 and Pneumonia X-ray images.
    """
    
    # Class mapping
    CLASS_NAMES = ['Normal', 'COVID-19', 'Bacterial Pneumonia', 'Viral Pneumonia']
    CLASS_TO_IDX = {
        'Normal': 0,
        'Covid-19': 1,
        'Bacterial Pneumonia': 2,
        'Viral Pneumonia': 3
    }
    
    def __init__(self, dataset_root, image_size=(150, 150)):
        """
        Initialize dataset.
        
        Args:
            dataset_root (str): Path to Dataset directory
            image_size (tuple): Target image size (height, width)
        """
        self.dataset_root = Path(dataset_root)
        self.image_size = image_size
        
        # Paths to splits
        self.train_dir = self.dataset_root / 'Train'
        self.valid_dir = self.dataset_root / 'Valid'
        self.test_dir = self.dataset_root / 'Test'
        
        # Data containers
        self.data = {
            'train': {'images': [], 'labels': [], 'paths': []},
            'valid': {'images': [], 'labels': [], 'paths': []},
            'test': {'images': [], 'labels': [], 'paths': []}
        }
    
    def load_images_from_directory(self, directory, split_name):
        """
        Load all images from a directory organized by class folders.
        
        Args:
            directory (Path): Directory containing class subdirectories
            split_name (str): Name of split ('train', 'valid', 'test')
        """
        print(f"\nLoading {split_name} data from: {directory}")
        
        for class_name, class_idx in self.CLASS_TO_IDX.items():
            class_dir = directory / class_name
            
            if not class_dir.exists():
                print(f"Warning: {class_dir} does not exist. Skipping.")
                continue
            
            # Get all image files
            image_files = list(class_dir.glob('*.png')) + \
                         list(class_dir.glob('*.jpg')) + \
                         list(class_dir.glob('*.jpeg'))
            
            print(f"  {class_name}: {len(image_files)} images")
            
            for img_path in image_files:
                self.data[split_name]['paths'].append(str(img_path))
                self.data[split_name]['labels'].append(class_idx)
    
    def load_all_splits(self):
        """Load all data splits (train, valid, test)."""
        self.load_images_from_directory(self.train_dir, 'train')
        self.load_images_from_directory(self.valid_dir, 'valid')
        self.load_images_from_directory(self.test_dir, 'test')
        
        # Convert labels to numpy arrays
        for split in ['train', 'valid', 'test']:
            self.data[split]['labels'] = np.array(self.data[split]['labels'])
        
        self._print_statistics()
    
    def _print_statistics(self):
        """Print dataset statistics."""
        print("\n" + "="*60)
        print("DATASET STATISTICS")
        print("="*60)
        
        for split in ['train', 'valid', 'test']:
            n_samples = len(self.data[split]['paths'])
            labels = self.data[split]['labels']
            
            print(f"\n{split.upper()} SET: {n_samples} images")
            for class_idx, class_name in enumerate(self.CLASS_NAMES):
                count = np.sum(labels == class_idx)
                percentage = (count / n_samples * 100) if n_samples > 0 else 0
                print(f"  {class_name:20s}: {count:5d} ({percentage:5.2f}%)")
        
        print("="*60 + "\n")
    
    def get_class_weights(self, split='train'):
        """
        Calculate class weights for imbalanced dataset.
        
        Args:
            split (str): Which split to calculate weights for
        
        Returns:
            dict: Class weights
        """
        labels = self.data[split]['labels']
        n_samples = len(labels)
        n_classes = len(self.CLASS_NAMES)
        
        class_weights = {}
        for class_idx in range(n_classes):
            count = np.sum(labels == class_idx)
            weight = n_samples / (n_classes * count) if count > 0 else 1.0
            class_weights[class_idx] = weight
        
        return class_weights


class DatasetManager:
    """
    Manages data loading and provides data generators for training.
    Supports 4-class, 3-class (Hybrid Stage 1), and 2-class (Hybrid Stage 2) modes.
    """
    
    def __init__(self, dataset_root, image_size=(150, 150), batch_size=32, seed=42, mode='4class'):
        """
        Initialize DatasetManager.
        
        Args:
            dataset_root (str): Path to Dataset directory
            image_size (tuple): Target image size
            batch_size (int): Batch size for generators
            seed (int): Random seed
            mode (str): One of '4class', '3class', '2class'
        """
        self.dataset_root = dataset_root
        self.image_size = image_size
        self.batch_size = batch_size
        self.seed = seed
        self.mode = mode
        
        if mode not in ['4class', '3class', '2class']:
            raise ValueError("mode must be one of: '4class', '3class', '2class'")
            
        print(f"Initializing DatasetManager in {mode} mode")
        
        # Initialize dataset loader
        self.dataset = CovidPneumoniaDataset(dataset_root, image_size)
        self.dataset.load_all_splits()
        
    def _prepare_dataframe(self, split):
        """
        Prepare DataFrame for a split based on the current mode.
        """
        paths = self.dataset.data[split]['paths']
        labels = self.dataset.data[split]['labels']
        
        df = pd.DataFrame({
            'filename': paths,
            'class_idx': labels
        })
        
        # Map class indices to names for flow_from_dataframe
        # Default 4-class mapping
        idx_to_name = {v: k for k, v in self.dataset.CLASS_TO_IDX.items()}
        
        if self.mode == '4class':
            # Use original classes
            df['class'] = df['class_idx'].map(idx_to_name)
            
        elif self.mode == '3class':
            # Merge Bacterial (2) and Viral (3) into Pneumonia
            # Normal(0), Covid(1), Pneumonia(2)
            def map_3class(idx):
                if idx in [2, 3]: return 'Pneumonia'
                return idx_to_name[idx]
                
            df['class'] = df['class_idx'].apply(map_3class)
            
        elif self.mode == '2class':
            # Filter for only Bacterial(2) and Viral(3)
            df = df[df['class_idx'].isin([2, 3])].copy()
            # Map to specific names
            df['class'] = df['class_idx'].map(idx_to_name)
            
        return df

    def get_data_generator(self, split='train', augmentation=True, shuffle=True):
        """
        Create data generator using flow_from_dataframe.
        """
        df = self._prepare_dataframe(split)
        
        if len(df) == 0:
            print(f"Warning: No samples found for split {split} in mode {self.mode}")
            return None

        # Augmentation - PAPER COMPLIANT (Section 3.2.2 & 3.3)
        # Min-Max normalization [0, 1] as specified in paper
        if augmentation and split == 'train':
            datagen = ImageDataGenerator(
                rescale=1./255,  # Min-Max normalization to [0, 1]
                rotation_range=0,  # NOT in paper
                width_shift_range=0.10,  # PAPER: ±10% translation
                height_shift_range=0.10,  # PAPER: ±10% translation
                shear_range=0,  # NOT in paper
                zoom_range=0.15,  # PAPER: 0-15% zoom
                horizontal_flip=True,
                brightness_range=(0.1, 1.5),  # PAPER: 0.1-1.5x contrast
                fill_mode='constant',
                cval=0
            )
        else:
            datagen = ImageDataGenerator(rescale=1./255)  # Min-Max normalization

        # Create generator
        generator = datagen.flow_from_dataframe(
            dataframe=df,
            x_col='filename',
            y_col='class',
            target_size=self.image_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=shuffle,
            seed=self.seed,
            validate_filenames=False  # Faster, we assume paths exist
        )
        
        return generator
    
    def get_class_weights(self):
        """Calculate class weights based on the current mode's data distribution."""
        # Get training dataframe to calculate weights
        df = self._prepare_dataframe('train')
        
        # Count classes
        class_counts = df['class'].value_counts().to_dict()
        n_samples = len(df)
        n_classes = len(class_counts)
        
        # Generator class indices map
        # We need the generator's mapping to ensure correct weight assignment
        # So we create a temporary generator to get the mapping
        temp_gen = self.get_data_generator('train', augmentation=False, shuffle=False)
        class_indices = temp_gen.class_indices
        
        weights = {}
        for class_name, idx in class_indices.items():
            count = class_counts.get(class_name, 0)
            if count > 0:
                weights[idx] = n_samples / (n_classes * count)
            else:
                weights[idx] = 1.0
                
        return weights
    
    def get_num_samples(self, split='train'):
        df = self._prepare_dataframe(split)
        return len(df)
    
    @property
    def num_classes(self):
        if self.mode == '4class': return 4
        if self.mode == '3class': return 3
        if self.mode == '2class': return 2
        return 4
    
    @property
    def class_names(self):
        """Return class names based on current mode."""
        if self.mode == '4class':
            return ['Normal', 'COVID-19', 'Bacterial Pneumonia', 'Viral Pneumonia']
        elif self.mode == '3class':
            return ['Normal', 'COVID-19', 'Pneumonia']
        elif self.mode == '2class':
            return ['Bacterial Pneumonia', 'Viral Pneumonia']
        return ['Normal', 'COVID-19', 'Bacterial Pneumonia', 'Viral Pneumonia']


if __name__ == '__main__':
    # Test the dataset loader
    dataset_root = '../Dataset'
    if not os.path.exists(dataset_root):
        dataset_root = 'Dataset' # try local
    
    print("Testing DatasetManager...")
    
    modes = ['4class', '3class', '2class']
    
    for mode in modes:
        print(f"\n{'='*20}\nTesting mode: {mode}\n{'='*20}")
        try:
            dm = DatasetManager(dataset_root, image_size=(100, 100), batch_size=32, mode=mode)
            
            train_gen = dm.get_data_generator('train', augmentation=False)
            if train_gen:
                print(f"Classes: {train_gen.class_indices}")
                print(f"Samples: {train_gen.samples}")
                
                weights = dm.get_class_weights()
                print("Class weights:", weights)
                
                # Test fetching a batch
                X, y = next(train_gen)
                print(f"Batch shape: {X.shape}, {y.shape}")
        except Exception as e:
            print(f"Error testing {mode}: {e}")

