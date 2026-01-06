"""
2-Class model for Stage 2 of Hybrid DiagCovidPNA:
- Bacterial Pneumonia
- Viral Pneumonia

Only activated when Stage 1 predicts "Pneumonia".
"""

from .base_model import BaseTransferModel, create_model


class DiagCovidPNA2Class:
    """
    2-class model for pneumonia subtype classification (Stage 2 of hybrid approach).
    """
    
    # Class mapping for Stage 2
    CLASS_NAMES = ['Bacterial Pneumonia', 'Viral Pneumonia']
    
    def __init__(
        self,
        base_architecture='xception',
        input_shape=(150, 150, 3),
        learning_rate=0.0003
    ):
        """
        Initialize 2-class model.
        
        Args:
            base_architecture (str): 'xception' or 'inception_v3'
            input_shape (tuple): Input image shape
            learning_rate (float): Initial learning rate
        """
        self.base_architecture = base_architecture
        self.input_shape = input_shape
        self.learning_rate = learning_rate
        self.num_classes = 2
        
        self.model_builder = None
        self.model = None
    
    def build(self, trainable_base=False):
        """
        Build the 2-class model.
        
        Args:
            trainable_base (bool): Whether to make base model trainable
        
        Returns:
            Model: Compiled Keras model
        """
        self.model, self.model_builder = create_model(
            architecture=self.base_architecture,
            num_classes=self.num_classes,
            input_shape=self.input_shape,
            trainable_base=trainable_base,
            learning_rate=self.learning_rate
        )
        
        return self.model
    
    def get_model(self):
        """Get the Keras model."""
        return self.model
    
    def get_builder(self):
        """Get the model builder for fine-tuning control."""
        return self.model_builder


def create_2class_model(architecture='xception', learning_rate=0.0003, input_shape=(150, 150, 3)):
    """
    Factory function to create 2-class model.
    
    Args:
        architecture (str): Model architecture
        learning_rate (float): Learning rate
        input_shape (tuple): Input image shape
    
    Returns:
        tuple: (model, model_builder)
    """
    diagcovid_2class = DiagCovidPNA2Class(
        base_architecture=architecture,
        input_shape=input_shape,
        learning_rate=learning_rate
    )
    model = diagcovid_2class.build(trainable_base=False)
    
    return model, diagcovid_2class.get_builder()


if __name__ == '__main__':
    # Test 2-class model
    print("Testing DiagCovidPNA 2-Class Model (Stage 2)...")
    
    model, builder = create_2class_model()
    
    print("\nModel architecture:")
    print(f"  Base: {builder.base_architecture}")
    print(f"  Classes: {builder.num_classes} - {DiagCovidPNA2Class.CLASS_NAMES}")
    print(f"  Input shape: {builder.input_shape}")
    
    params = builder.count_params()
    print(f"\nParameters:")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Non-trainable: {params['non_trainable']:,}")
    print(f"  Total: {params['total']:,}")
    
    print("\nTest complete!")
