"""
Training configuration and hyperparameters management.
"""

from dataclasses import dataclass, asdict
import json


@dataclass
class TrainingConfig:
    """
    Configuration for model training.
    """
    
    # Model settings
    model_name: str = 'diagcovidpna_4class'
    base_architecture: str = 'xception'
    num_classes: int = 4
    input_size: tuple = (150, 150, 3)  # Paper specification: 150×150
    
    # Training hyperparameters
    batch_size: int = 16  # Paper specification
    fine_tune_batch_size: int = 16  # Paper specification
    epochs: int = 100
    initial_learning_rate: float = 0.00003  # Paper specification: 3e-5
    fine_tune_learning_rate: float = 0.00003
    optimizer: str = 'adam'
    loss: str = 'categorical_crossentropy'
    
    # Fine-tuning strategy
    use_fine_tuning: bool = True
    freeze_epochs: int = 100  # Epochs to train with frozen base
    fine_tune_epochs: int = 150  # Epochs for fine-tuning
    fine_tune_layers: int = 20  # Number of layers to unfreeze
    
    # Data augmentation
    use_augmentation: bool = True
    rotation_range: int = 15
    width_shift_range: float = 0.1
    height_shift_range: float = 0.1
    zoom_range: float = 0.1
    horizontal_flip: bool = True
    brightness_range: tuple = (0.8, 1.2)
    
    # Callbacks
    early_stopping_patience: int = 15
    reduce_lr_patience: int = 10
    reduce_lr_factor: float = 0.5
    reduce_lr_min_lr: float = 1e-7
    
    # Paths
    checkpoint_dir: str = 'outputs/models'
    log_dir: str = 'experiments'
    
    # Reproducibility
    seed: int = 42
    
    def to_dict(self):
        """Convert config to dictionary."""
        return asdict(self)
    
    def save(self, filepath):
        """
        Save config to JSON file.
        
        Args:
            filepath (str): Path to save config
        """
        import os
        dirname = os.path.dirname(filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=4)
        
        print(f"Config saved to: {filepath}")
    
    @classmethod
    def load(cls, filepath):
        """
        Load config from JSON file.
        
        Args:
            filepath (str): Path to config file
        
        Returns:
            TrainingConfig: Loaded configuration
        """
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        return cls(**config_dict)
    
    def __str__(self):
        """String representation."""
        lines = ["Training Configuration:"]
        lines.append("=" * 50)
        
        for key, value in self.to_dict().items():
            lines.append(f"  {key:30s}: {value}")
        
        lines.append("=" * 50)
        return "\n".join(lines)


# Predefined configurations

def get_4class_config():
    """Get configuration for 4-class model."""
    return TrainingConfig(
        model_name='diagcovidpna_4class',
        num_classes=4
    )


def get_3class_config():
    """Get configuration for 3-class model (Stage 1)."""
    return TrainingConfig(
        model_name='diagcovidpna_3class',
        num_classes=3
    )


def get_2class_config():
    """Get configuration for 2-class model (Stage 2)."""
    return TrainingConfig(
        model_name='diagcovidpna_2class',
        num_classes=2
    )


if __name__ == '__main__':
    # Test configuration
    print("Testing TrainingConfig...")
    
    config = get_4class_config()
    print(config)
    
    # Test save/load
    config.save('test_config.json')
    loaded_config = TrainingConfig.load('test_config.json')
    
    print("\nLoaded config matches:", config.to_dict() == loaded_config.to_dict())
    
    import os
    os.remove('test_config.json')
    print("\nTest complete!")
