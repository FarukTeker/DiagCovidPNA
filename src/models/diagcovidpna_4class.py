"""
4-Class DiagCovidPNA model for direct classification into all 4 classes:
- Normal
- COVID-19
- Bacterial Pneumonia
- Viral Pneumonia
"""

from .base_model import BaseTransferModel, create_model


class DiagCovidPNA4Class:
    """
    4-class COVID-19 and Pneumonia classification model.
    """
    
    def __init__(
        self,
        base_architecture='xception',
        input_shape=(299, 299, 3),
        learning_rate=0.0001
    ):
        """
        Initialize 4-class model.
        
        Args:
            base_architecture (str): 'xception' or 'inception_v3'
            input_shape (tuple): Input image shape
            learning_rate (float): Initial learning rate
        """
        self.base_architecture = base_architecture
        self.input_shape = input_shape
        self.learning_rate = learning_rate
        self.num_classes = 4
        
        self.model_builder = None
        self.model = None
    
    def build(self, trainable_base=False):
        """
        Build the 4-class model.
        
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


def create_4class_model(architecture='xception', learning_rate=0.0001, input_shape=(150, 150, 3)):
    """
    Factory function to create 4-class model.
    
    Args:
        architecture (str): Model architecture
        learning_rate (float): Learning rate
        input_shape (tuple): Input image shape
    
    Returns:
        tuple: (model, model_builder)
    """
    diagcovid = DiagCovidPNA4Class(
        base_architecture=architecture,
        input_shape=input_shape,
        learning_rate=learning_rate
    )
    model = diagcovid.build(trainable_base=False)
    
    return model, diagcovid.get_builder()


if __name__ == '__main__':
    # Test 4-class model
    print("Testing DiagCovidPNA 4-Class Model...")
    
    model, builder = create_4class_model()
    
    print("\nModel architecture:")
    print(f"  Base: {builder.base_architecture}")
    print(f"  Classes: {builder.num_classes}")
    print(f"  Input shape: {builder.input_shape}")
    
    params = builder.count_params()
    print(f"\nParameters:")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Non-trainable: {params['non_trainable']:,}")
    print(f"  Total: {params['total']:,}")
    
    print("\nTest complete!")
