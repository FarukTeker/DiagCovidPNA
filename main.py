"""
Main entry point for DiagCovidPNA project.

Usage:
    python main.py --mode train_4class
    python main.py --mode train_hybrid
    python main.py --mode evaluate
    python main.py --mode all
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils.helpers import set_seed, setup_logger
from src.data.dataset_loader import DatasetManager
from src.models.diagcovidpna_4class import create_4class_model
from src.models.diagcovidpna_3class import create_3class_model
from src.models.diagcovidpna_2class import create_2class_model
from src.training.config import get_4class_config, get_3class_config, get_2class_config
from src.training.trainer import ModelTrainer


# Constants
DATASET_ROOT = 'Dataset'
OUTPUT_DIR = 'outputs'
EXPERIMENTS_DIR = 'experiments'


def setup_environment(seed=42):
    """Setup environment and logging."""
    set_seed(seed)
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(f'{OUTPUT_DIR}/models', exist_ok=True)
    os.makedirs(f'{OUTPUT_DIR}/plots', exist_ok=True)
    os.makedirs(f'{OUTPUT_DIR}/tables', exist_ok=True)
    os.makedirs(f'{OUTPUT_DIR}/gradcam', exist_ok=True)
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    
    # Setup main logger
    logger = setup_logger('DiagCovidPNA', f'{EXPERIMENTS_DIR}/main.log')
    
    # Log GPU info
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    logger.info(f"TensorFlow Version: {tf.__version__}")
    logger.info(f"Available GPUs: {len(gpus)}")
    for gpu in gpus:
        logger.info(f"  Device: {gpu}")
        
    return logger


def train_4class(args):
    """Train 4-class model."""
    logger = setup_environment(args.seed)
    logger.info("="*70)
    logger.info("TRAINING 4-CLASS MODEL")
    logger.info("="*70)
    
    # Load config
    config = get_4class_config()
    config.batch_size = args.batch_size
    config.epochs = args.epochs
    config.seed = args.seed
    
    # Save config
    config.save(f'{EXPERIMENTS_DIR}/{config.model_name}/config.json')
    
    # Load dataset
    logger.info("\nLoading dataset...")
    dm = DatasetManager(
        DATASET_ROOT,
        image_size=config.input_size[:2],
        batch_size=config.batch_size,
        seed=config.seed
    )
    
    # Create data generators
    train_gen = dm.get_data_generator('train', augmentation=config.use_augmentation)
    valid_gen = dm.get_data_generator('valid', augmentation=False)
    
    # Get class weights
    class_weights = dm.get_class_weights() if args.use_class_weights else None
    
    # Build model
    logger.info("\nBuilding 4-class model...")
    model, model_builder = create_4class_model(
        architecture=args.architecture,
        learning_rate=config.initial_learning_rate,
        input_shape=config.input_size
    )
    
    # Display model info
    params = model_builder.count_params()
    logger.info(f"Model parameters:")
    logger.info(f"  Trainable: {params['trainable']:,}")
    logger.info(f"  Non-trainable: {params['non_trainable']:,}")
    logger.info(f"  Total: {params['total']:,}")
    
    # Train
    trainer = ModelTrainer(model, config, experiment_name=config.model_name)
    
    if config.use_fine_tuning:
        history = trainer.train_with_fine_tuning(
            train_gen,
            valid_gen,
            model_builder,
            class_weights,
            dataset_manager=dm
        )
    else:
        history = trainer.train(train_gen, valid_gen, class_weights)
    
    logger.info("\n4-class model training complete!")
    logger.info(f"Model saved to: {trainer.checkpoint_path}")


def train_hybrid(args):
    """Train hybrid models (3-class + 2-class)."""
    logger = setup_environment(args.seed)
    logger.info("="*70)
    logger.info("TRAINING HYBRID MODELS")
    logger.info("="*70)
    
    # Train 3-class model (Stage 1)
    logger.info("\n" + "#"*70)
    logger.info("STAGE 1: TRAINING 3-CLASS MODEL")
    logger.info("#"*70)
    
    config_3class = get_3class_config()
    config_3class.batch_size = args.batch_size
    config_3class.epochs = args.epochs
    config_3class.seed = args.seed
    config_3class.save(f'{EXPERIMENTS_DIR}/{config_3class.model_name}/config.json')
    
    # Load dataset for 3-class (merges Bacterial and Viral)
    logger.info("\nLoading dataset for 3-class model...")
    dm_3class = DatasetManager(
        DATASET_ROOT,
        image_size=config_3class.input_size[:2],
        batch_size=config_3class.batch_size,
        seed=config_3class.seed,
        mode='3class'
    )
    
    # Create data generators
    train_gen_3class = dm_3class.get_data_generator('train', augmentation=config_3class.use_augmentation)
    valid_gen_3class = dm_3class.get_data_generator('valid', augmentation=False)
    
    # Get class weights
    class_weights_3class = dm_3class.get_class_weights() if args.use_class_weights else None
    
    # Build 3-class model
    logger.info("\nBuilding 3-class model...")
    model_3class, builder_3class = create_3class_model(
        architecture=args.architecture,
        learning_rate=config_3class.initial_learning_rate,
        input_shape=config_3class.input_size
    )
    
    # Train 3-class model
    trainer_3class = ModelTrainer(model_3class, config_3class, experiment_name=config_3class.model_name)
    
    if config_3class.use_fine_tuning:
        trainer_3class.train_with_fine_tuning(
            train_gen_3class,
            valid_gen_3class,
            builder_3class,
            class_weights_3class,
            dataset_manager=dm_3class
        )
    else:
        trainer_3class.train(train_gen_3class, valid_gen_3class, class_weights_3class)
        
    logger.info("\nStage 1 (3-class) complete!")
    
    # Train 2-class model (Stage 2)
    logger.info("\n" + "#"*70)
    logger.info("STAGE 2: TRAINING 2-CLASS MODEL")
    logger.info("#"*70)
    
    config_2class = get_2class_config()
    config_2class.batch_size = args.batch_size
    config_2class.epochs = args.epochs
    config_2class.seed = args.seed
    config_2class.save(f'{EXPERIMENTS_DIR}/{config_2class.model_name}/config.json')
    
    # Load dataset for 2-class (filters for Bacterial and Viral only)
    logger.info("\nLoading dataset for 2-class model...")
    dm_2class = DatasetManager(
        DATASET_ROOT,
        image_size=config_2class.input_size[:2],
        batch_size=config_2class.batch_size,
        seed=config_2class.seed,
        mode='2class'
    )
    
    # Create data generators
    train_gen_2class = dm_2class.get_data_generator('train', augmentation=config_2class.use_augmentation)
    valid_gen_2class = dm_2class.get_data_generator('valid', augmentation=False)
    
    # Get class weights
    class_weights_2class = dm_2class.get_class_weights() if args.use_class_weights else None
    
    # Build 2-class model
    logger.info("\nBuilding 2-class model...")
    model_2class, builder_2class = create_2class_model(
        architecture=args.architecture,
        learning_rate=config_2class.initial_learning_rate,
        input_shape=config_2class.input_size
    )
    
    # Train 2-class model
    trainer_2class = ModelTrainer(model_2class, config_2class, experiment_name=config_2class.model_name)
    
    if config_2class.use_fine_tuning:
        trainer_2class.train_with_fine_tuning(
            train_gen_2class,
            valid_gen_2class,
            builder_2class,
            class_weights_2class,
            dataset_manager=dm_2class
        )
    else:
        trainer_2class.train(train_gen_2class, valid_gen_2class, class_weights_2class)
        
    logger.info("\nStage 2 (2-class) complete!")
    logger.info("\nHybrid models training setup complete!")


def evaluate_models(args):
    """Evaluate all trained models."""
    logger = setup_environment(args.seed)
    logger.info("="*70)
    logger.info("EVALUATING MODELS")
    logger.info("="*70)
    
    from tensorflow.keras.models import load_model
    from src.evaluation.evaluator import ModelEvaluator, HybridEvaluator, print_results, save_results
    
    # Load test data for 4-class (150x150) - Confirmed best model is 150x150
    logger.info("\nLoading test dataset for 4-class model...")
    dm_4class = DatasetManager(DATASET_ROOT, image_size=(150, 150), batch_size=args.batch_size, seed=args.seed)
    test_gen_4class = dm_4class.get_data_generator('test', augmentation=False, shuffle=False)
    
    # Load test data for Hybrid (150x150) - PAPER COMPLIANT
    logger.info("\nLoading test dataset for Hybrid model...")
    dm_hybrid = DatasetManager(DATASET_ROOT, image_size=(150, 150), batch_size=args.batch_size, seed=args.seed)
    test_gen_hybrid = dm_hybrid.get_data_generator('test', augmentation=False, shuffle=False)
    
    if test_gen_4class is None or test_gen_hybrid is None:
        logger.error("Test generator could not be created. Check dataset path.")
        return

    # --- Evaluate 4-class model ---
    model_4class_path = f'{OUTPUT_DIR}/models/diagcovidpna_4class_best.h5'
    if os.path.exists(model_4class_path):
        logger.info(f"\nEvaluating 4-class model from: {model_4class_path}")
        try:
            model_4class = load_model(model_4class_path)
            evaluator_4class = ModelEvaluator(model_4class, dm_4class.class_names)
            
            metrics_4class = evaluator_4class.evaluate(test_gen_4class)
            
            print_results(metrics_4class, "4-Class Model Results (Table 5)")
            save_results(metrics_4class, f'{OUTPUT_DIR}/tables/table5_4class_results.csv', "4-Class Model Results")
            
        except Exception as e:
            logger.error(f"Error evaluating 4-class model: {e}")
    else:
        logger.warning(f"4-class model not found at: {model_4class_path}")
    
    # --- Evaluate hybrid model ---
    model_3class_path = f'{OUTPUT_DIR}/models/diagcovidpna_3class_best.h5'
    model_2class_path = f'{OUTPUT_DIR}/models/diagcovidpna_2class_best.h5'
    
    if os.path.exists(model_3class_path) and os.path.exists(model_2class_path):
        logger.info(f"\nEvaluating Hybrid model...")
        logger.info(f"Stage 1 model: {model_3class_path}")
        logger.info(f"Stage 2 model: {model_2class_path}")
        
        try:
            model_3class = load_model(model_3class_path)
            model_2class = load_model(model_2class_path)
            
            # Hybrid evaluator needs to know the class structure mapping
            # which is handled inside HybridEvaluator class
            hybrid_evaluator = HybridEvaluator(model_3class, model_2class)
            
            metrics_hybrid = hybrid_evaluator.evaluate(test_gen_hybrid)
            
            print_results(metrics_hybrid, "Hybrid Model Results (Table 6)")
            save_results(metrics_hybrid, f'{OUTPUT_DIR}/tables/table6_hybrid_results.csv', "Hybrid Model Results")
            
        except Exception as e:
            logger.error(f"Error evaluating hybrid model: {e}")
            import traceback
            traceback.print_exc()
    else:
        logger.warning("Hybrid models not found (need both 3-class and 2-class models).")
    
    logger.info("\nEvaluation complete!")


def generate_visualizations(args):
    """Generate all visualizations (Figures 11, 13, 14)."""
    logger = setup_environment(args.seed)
    logger.info("="*70)
    logger.info("GENERATING VISUALIZATIONS")
    logger.info("="*70)
    
    try:
        from src.visualization.training_plots import generate_figure_11, generate_figure_13
        from src.visualization.gradcam import GradCAM
        from tensorflow.keras.models import load_model
    except ImportError as e:
        logger.error(f"Failed to import visualization modules: {e}")
        return

    # 1. Figure 11: 4-class training curves
    logger.info("\nGenerating Figure 11...")
    history_file_4class = f'{EXPERIMENTS_DIR}/diagcovidpna_4class/training_history.csv'
    
    if os.path.exists(history_file_4class):
        try:
            generate_figure_11(
                history_path=history_file_4class,
                save_path=f'{OUTPUT_DIR}/plots/Figure_11_Training_Curves_4Class.png'
            )
            logger.info("Figure 11 generated successfully.")
        except Exception as e:
            logger.error(f"Error generating Figure 11: {e}")
    else:
        logger.warning(f"History file not found: {history_file_4class}")
    
    # 2. Figure 13: Hybrid training curves
    logger.info("\nGenerating Figure 13...")
    history_file_3class = f'{EXPERIMENTS_DIR}/diagcovidpna_3class/training_history.csv'
    history_file_2class = f'{EXPERIMENTS_DIR}/diagcovidpna_2class/training_history.csv'
    
    if os.path.exists(history_file_3class) and os.path.exists(history_file_2class):
        try:
            generate_figure_13(
                history_3class_path=history_file_3class,
                history_2class_path=history_file_2class,
                save_path=f'{OUTPUT_DIR}/plots/Figure_13_Training_Curves_Hybrid.png'
            )
            logger.info("Figure 13 generated successfully.")
        except Exception as e:
            logger.error(f"Error generating Figure 13: {e}")
    else:
        logger.warning("History files for hybrid model not found.")
    
    # 3. Figure 14: Grad-CAM
    logger.info("\nGenerating Figure 14 (Grad-CAM)...")
    model_4class_path = f'{OUTPUT_DIR}/models/diagcovidpna_4class_best.h5'
    
    if os.path.exists(model_4class_path):
        try:
            logger.info("Loading model for Grad-CAM...")
            model = load_model(model_4class_path)
            gradcam = GradCAM(model)
            
            # Load sample images from test set (one for each class)
            dm = DatasetManager(DATASET_ROOT, batch_size=1, seed=args.seed)
            # We need to manually pick images, or just take first from each class in test set
            # For simplicity, we'll iterate test generator until we find one of each
            
            test_gen = dm.get_data_generator('test', augmentation=False, shuffle=False)
            if test_gen:
                found_classes = set()
                images_to_plot = {}
                
                # Iterate through generator
                # Note: this is a bit slow but effective
                steps = test_gen.samples
                for i in range(steps):
                    if len(found_classes) == 4:
                        break
                        
                    x, y = next(test_gen)
                    class_idx = np.argmax(y[0])
                    
                    if class_idx not in found_classes:
                        images_to_plot[class_idx] = x[0]
                        found_classes.add(class_idx)
                
                # Generate heatmap for each class
                import cv2
                import matplotlib.pyplot as plt
                
                fig, axes = plt.subplots(2, 4, figsize=(16, 8))
                class_names = dm.class_names
                
                for idx in range(4):
                    if idx in images_to_plot:
                        img = images_to_plot[idx]
                        
                        # Calculate heatmap
                        heatmap = gradcam.compute_heatmap(img, class_idx=idx)
                        
                        # Overlay
                        overlaid = gradcam.overlay_heatmap(heatmap, img)
                        
                        # Plot original
                        axes[0, idx].imshow(img)
                        axes[0, idx].set_title(f"Original: {class_names[idx]}")
                        axes[0, idx].axis('off')
                        
                        # Plot Grad-CAM
                        axes[1, idx].imshow(overlaid)
                        axes[1, idx].set_title(f"Grad-CAM: {class_names[idx]}")
                        axes[1, idx].axis('off')
                
                plt.tight_layout()
                save_path = f'{OUTPUT_DIR}/plots/Figure_14_GradCAM.png'
                plt.savefig(save_path, dpi=300)
                logger.info(f"Figure 14 generated successfully: {save_path}")
                
        except Exception as e:
            logger.error(f"Error generating Figure 14: {e}")
    else:
        logger.warning(f"Model not found for Grad-CAM: {model_4class_path}")
    
    logger.info("\nVisualization generation complete!")


def run_all(args):
    """Run complete pipeline."""
    logger = setup_environment(args.seed)
    logger.info("="*70)
    logger.info("RUNNING COMPLETE PIPELINE")
    logger.info("="*70)
    
    # 1. Train 4-class model
    logger.info("\n\nSTEP 1/4: Training 4-class model")
    train_4class(args)
    
    # 2. Train hybrid models
    logger.info("\n\nSTEP 2/4: Training hybrid models")
    train_hybrid(args)
    
    # 3. Evaluate models
    logger.info("\n\nSTEP 3/4: Evaluating models")
    evaluate_models(args)
    
    # 4. Generate visualizations
    logger.info("\n\nSTEP 4/4: Generating visualizations")
    generate_visualizations(args)
    
    logger.info("\n" + "="*70)
    logger.info("PIPELINE COMPLETE!")
    logger.info("="*70)
    logger.info(f"\nResults saved to: {OUTPUT_DIR}/")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='DiagCovidPNA: COVID-19 and Pneumonia Diagnosis'
    )
    
    # Mode selection
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['train_4class', 'train_hybrid', 'evaluate', 'visualize', 'all'],
        help='Execution mode'
    )
    
    # Model settings
    parser.add_argument(
        '--architecture',
        type=str,
        default='xception',
        choices=['xception', 'inception_v3'],
        help='Base model architecture'
    )
    
    # Training settings
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--use_class_weights',
        action='store_true',
        help='Use class weights for imbalanced data'
    )
    
    # General settings
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    # Route to appropriate function
    if args.mode == 'train_4class':
        train_4class(args)
    elif args.mode == 'train_hybrid':
        train_hybrid(args)
    elif args.mode == 'evaluate':
        evaluate_models(args)
    elif args.mode == 'visualize':
        generate_visualizations(args)
    elif args.mode == 'all':
        run_all(args)


if __name__ == '__main__':
    main()
