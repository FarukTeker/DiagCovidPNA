"""
Model trainer with support for transfer learning and fine-tuning.
"""

import os
import numpy as np
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    CSVLogger, TensorBoard
)
from ..utils.helpers import setup_logger


class ModelTrainer:
    """
    Unified training pipeline for all models.
    """
    
    def __init__(self, model, config, experiment_name=None):
        """
        Initialize trainer.
        
        Args:
            model: Keras model to train
            config (TrainingConfig): Training configuration
            experiment_name (str, optional): Name for this experiment
        """
        self.model = model
        self.config = config
        self.experiment_name = experiment_name or config.model_name
        
        # Setup paths
        self.checkpoint_path = os.path.join(
            config.checkpoint_dir,
            f'{self.experiment_name}_best.h5'
        )
        self.log_dir = os.path.join(config.log_dir, self.experiment_name)
        
        # Create directories
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Setup logger
        log_file = os.path.join(self.log_dir, 'training.log')
        self.logger = setup_logger(f'Trainer.{self.experiment_name}', log_file)
        
        self.history = None
    
    def _create_callbacks(self):
        """Create training callbacks."""
        callbacks = []
        
        # Model checkpoint - save best model
        checkpoint = ModelCheckpoint(
            self.checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        callbacks.append(checkpoint)
        
        # Early stopping
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=self.config.early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stop)
        
        # Reduce learning rate on plateau
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=self.config.reduce_lr_factor,
            patience=self.config.reduce_lr_patience,
            min_lr=self.config.reduce_lr_min_lr,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # CSV logger
        csv_path = os.path.join(self.log_dir, 'training_history.csv')
        csv_logger = CSVLogger(csv_path, append=True)
        callbacks.append(csv_logger)
        
        # TensorBoard
        tensorboard = TensorBoard(
            log_dir=self.log_dir,
            histogram_freq=0,
            write_graph=True
        )
        callbacks.append(tensorboard)
        
        return callbacks
    
    def train(
        self,
        train_generator,
        validation_generator,
        class_weights=None
    ):
        """
        Train the model.
        
        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            class_weights (dict, optional): Class weights for imbalanced data
        
        Returns:
            History: Training history
        """
        self.logger.info("="*60)
        self.logger.info(f"Starting training: {self.experiment_name}")
        self.logger.info("="*60)
        self.logger.info(f"\n{self.config}")
        
        # Create callbacks
        callbacks = self._create_callbacks()
        
        # Calculate steps
        steps_per_epoch = train_generator.samples // self.config.batch_size
        validation_steps = validation_generator.samples // self.config.batch_size
        
        self.logger.info(f"\nTraining details:")
        self.logger.info(f"  Steps per epoch: {steps_per_epoch}")
        self.logger.info(f"  Validation steps: {validation_steps}")
        self.logger.info(f"  Total epochs: {self.config.epochs}")
        
        # Train
        self.logger.info("\n" + "="*60)
        self.logger.info("TRAINING")
        self.logger.info("="*60 + "\n")
        
        self.history = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=self.config.epochs,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )
        
        self.logger.info("\n" + "="*60)
        self.logger.info("TRAINING COMPLETE")
        self.logger.info("="*60)
        self.logger.info(f"Best model saved to: {self.checkpoint_path}")
        
        return self.history
    
    def train_with_fine_tuning(
        self,
        train_generator,
        validation_generator,
        model_builder,
        class_weights=None,
        dataset_manager=None
    ):
        """
        Train with 2-phase strategy: frozen base + fine-tuning.
        
        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            model_builder: Model builder object (to control freezing)
            class_weights (dict, optional): Class weights
            dataset_manager (DatasetManager, optional): Manager to recreate generators for phase 2
        
        Returns:
            tuple: (phase1_history, phase2_history)
        """
        self.logger.info("="*60)
        self.logger.info("TWO-PHASE TRAINING WITH FINE-TUNING")
        self.logger.info("="*60)
        
        # Phase 1: Train with frozen base
        self.logger.info("\n" + "#"*60)
        self.logger.info("PHASE 1: TRAINING WITH FROZEN BASE")
        self.logger.info(f"Batch Size: {train_generator.batch_size}")
        self.logger.info("#"*60 + "\n")
        
        model_builder.freeze_base()
        model_builder.compile_model(learning_rate=self.config.initial_learning_rate)
        
        # Temporary config for phase 1  
        phase1_epochs = self.config.freeze_epochs
        original_epochs = self.config.epochs
        self.config.epochs = phase1_epochs
        
        phase1_history = self.train(
            train_generator,
            validation_generator,
            class_weights
        )
        
        # Phase 2: Fine-tune
        self.logger.info("\n" + "#"*60)
        self.logger.info("PHASE 2: FINE-TUNING")
        self.logger.info("#"*60 + "\n")
        
        # Handle batch size change for fine-tuning
        if dataset_manager and self.config.fine_tune_batch_size != self.config.batch_size:
            self.logger.info(f"Switching batch size from {self.config.batch_size} to {self.config.fine_tune_batch_size}")
            
            # Recreate generators with new batch size
            # Note: We need to know which split/mode was used.
            # Assuming standard 'train'/'valid' splits and current config settings.
            
            # Update batch size in generator config (if DatasetManager is stateful regarding batch size)
            # DatasetManager usage is: get_data_generator(..., batch_size=...) implies we can just call it.
            # But the 'dataset_manager' instance was initialized with a default batch_size.
            # Let's check `get_data_generator` implementation (from memory/context it usually uses self.batch_size).
            # We will force a new batch size if the method allows, or update the instance.
            
            # Looking at previous context of main.py:
            # dm = DatasetManager(..., batch_size=config.batch_size, ...)
            # We should create new generators.
            
            # Update the dataset manager's batch size
            dataset_manager.batch_size = self.config.fine_tune_batch_size
            
            # Recreate generators
            current_mode = getattr(dataset_manager, 'mode', '4class') # infer or default
            
            # Re-fetch generators. 
            # CAUTION: This assumes standard 'train'/'valid' names.
            train_generator = dataset_manager.get_data_generator('train', augmentation=self.config.use_augmentation)
            validation_generator = dataset_manager.get_data_generator('valid', augmentation=False)
            
            self.logger.info(f"New Batch Size: {train_generator.batch_size}")
        
        model_builder.unfreeze_base(num_layers=self.config.fine_tune_layers)
        model_builder.compile_model(learning_rate=self.config.fine_tune_learning_rate)
        
        self.config.epochs = self.config.fine_tune_epochs
        
        phase2_history = self.train(
            train_generator,
            validation_generator,
            class_weights
        )
        
        # Restore original config
        self.config.epochs = original_epochs
        
        self.logger.info("\n" + "="*60)
        self.logger.info("TWO-PHASE TRAINING COMPLETE")
        self.logger.info("="*60)
        
        return phase1_history, phase2_history


if __name__ == '__main__':
    print("ModelTrainer module loaded successfully!")
    print("Use this module to train your models.")
