"""
Base transfer learning model for COVID-19 and Pneumonia classification.
Supports Xception and Inception-v3 architectures.
"""

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, Input, BatchNormalization
)
from tensorflow.keras.applications import Xception, InceptionV3
from tensorflow.keras.optimizers import Adam


class BaseTransferModel:
    """
    Base class for transfer learning models.
    """
    
    def __init__(
        self,
        base_architecture='xception',
        num_classes=4,
        input_shape=(299, 299, 3),
        trainable_base=False,
        dense_units=512,
        dropout_rate=0.5
    ):
        """
        Initialize base transfer learning model.
        
        Args:
            base_architecture (str): 'xception' or 'inception_v3'
            num_classes (int): Number of output classes
            input_shape (tuple): Input image shape
            trainable_base (bool): Whether to make base model trainable
            dense_units (int): Number of units in dense layer
            dropout_rate (float): Dropout rate
        """
        self.base_architecture = base_architecture.lower()
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.trainable_base = trainable_base
        self.dense_units = dense_units
        self.dropout_rate = dropout_rate
        
        self.model = None
        self.base_model = None
    
    def build(self):
        """Build the model architecture."""
        # Input layer
        inputs = Input(shape=self.input_shape)
        
        # Load base model
        if self.base_architecture == 'xception':
            self.base_model = Xception(
                include_top=False,
                weights='imagenet',
                input_tensor=inputs,
                pooling=None
            )
        elif self.base_architecture == 'inception_v3':
            self.base_model = InceptionV3(
                include_top=False,
                weights='imagenet',
                input_tensor=inputs,
                pooling=None
            )
        else:
            raise ValueError(f"Unknown architecture: {self.base_architecture}")
        
        # Freeze or unfreeze base model
        self.base_model.trainable = self.trainable_base
        
        # Add custom classification head (Deep stack as per paper Table 2)
        x = self.base_model.output
        x = GlobalAveragePooling2D(name='global_avg_pool')(x)
        
        # Batch Normalization 1 (after GAP, before first Dense)
        x = BatchNormalization(name='bn_1')(x)  # 8192 params for 2048 features
        x = Dropout(self.dropout_rate, name='dropout_1')(x)
        
        # Dense Block 2
        x = Dense(1024, activation='relu', name='fc_1024')(x)  # 2,098,176 params
        x = BatchNormalization(name='bn_2')(x)  # 4096 params
        x = Dropout(self.dropout_rate, name='dropout_2')(x)
        
        # Dense Block 3
        x = Dense(512, activation='relu', name='fc_512')(x)  # 524,800 params
        x = BatchNormalization(name='bn_3')(x)  # 2048 params
        x = Dropout(self.dropout_rate, name='dropout_3')(x)
        
        # Dense Block 4
        x = Dense(256, activation='relu', name='fc_256')(x)  # 131,328 params
        x = BatchNormalization(name='bn_4')(x)  # 1024 params
        x = Dropout(self.dropout_rate, name='dropout_4')(x)
        
        # Output Layer
        outputs = Dense(self.num_classes, activation='softmax', name='predictions')(x)
        
        # Create model
        self.model = Model(inputs=inputs, outputs=outputs)
        
        return self.model
    
    def freeze_base(self):
        """Freeze base model layers."""
        if self.base_model:
            self.base_model.trainable = False
            print(f"Base model frozen. Trainable layers: {len(self.model.trainable_weights)}")
    
    def unfreeze_base(self, num_layers=None):
        """
        Unfreeze base model layers for fine-tuning.
        
        Args:
            num_layers (int, optional): Number of layers to unfreeze from the end.
                                       If None, unfreeze all layers.
        """
        if self.base_model:
            if num_layers is None:
                # Unfreeze all layers
                self.base_model.trainable = True
                print(f"All base model layers unfrozen.")
            else:
                # Unfreeze last num_layers
                self.base_model.trainable = True
                total_layers = len(self.base_model.layers)
                freeze_until = total_layers - num_layers
                
                for layer in self.base_model.layers[:freeze_until]:
                    layer.trainable = False
                
                print(f"Unfroze last {num_layers} layers of base model.")
            
            print(f"Trainable layers: {len(self.model.trainable_weights)}")
    
    def compile_model(
        self,
        learning_rate=0.0003,
        loss='categorical_crossentropy',
        metrics=None
    ):
        """
        Compile the model.
        
        Args:
            learning_rate (float): Learning rate for optimizer
            loss (str): Loss function
            metrics (list): List of metrics to track
        """
        if metrics is None:
            metrics = ['accuracy']
        
        optimizer = Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        print(f"Model compiled with lr={learning_rate}, loss={loss}")
    
    def get_model(self):
        """Get the Keras model."""
        return self.model
    
    def summary(self):
        """Print model summary."""
        if self.model:
            self.model.summary()
        else:
            print("Model not built yet. Call build() first.")
    
    def count_params(self):
        """
        Count model parameters.
        
        Returns:
            dict: Dictionary with parameter counts
        """
        if self.model:
            trainable = sum([tf.size(w).numpy() for w in self.model.trainable_weights])
            non_trainable = sum([tf.size(w).numpy() for w in self.model.non_trainable_weights])
            
            return {
                'trainable': int(trainable),
                'non_trainable': int(non_trainable),
                'total': int(trainable + non_trainable)
            }
        else:
            return None


def create_model(
    architecture='xception',
    num_classes=4,
    input_shape=(299, 299, 3),
    trainable_base=False,
    learning_rate=0.0001
):
    """
    Factory function to create and compile a model.
    
    Args:
        architecture (str): Model architecture
        num_classes (int): Number of output classes
        input_shape (tuple): Input shape
        trainable_base (bool): Whether base model is trainable
        learning_rate (float): Learning rate
    
    Returns:
        Model: Compiled Keras model
    """
    model_builder = BaseTransferModel(
        base_architecture=architecture,
        num_classes=num_classes,
        input_shape=input_shape,
        trainable_base=trainable_base
    )
    
    model = model_builder.build()
    model_builder.compile_model(learning_rate=learning_rate)
    
    return model, model_builder


if __name__ == '__main__':
    # Test model creation
    print("Testing BaseTransferModel...")
    
    print("\n1. Creating Xception-based 4-class model:")
    model_builder = BaseTransferModel(
        base_architecture='xception',
        num_classes=4,
        trainable_base=False
    )
    model = model_builder.build()
    model_builder.compile_model()
    
    params = model_builder.count_params()
    print(f"\nParameters:")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Non-trainable: {params['non_trainable']:,}")
    print(f"  Total: {params['total']:,}")
    
    print("\n2. Testing fine-tuning:")
    model_builder.unfreeze_base(num_layers=20)
    
    print("\nTest complete!")
