# DiagCovidPNA - Modular Architecture Design

## 🏗️ Project Structure

```
Final Project/
├── Dataset/
│   ├── Train/
│   ├── Valid/
│   └── Test/
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset_loader.py      # Load and manage datasets
│   │   ├── preprocessor.py        # Image preprocessing
│   │   └── augmentation.py        # Data augmentation
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base_model.py          # Base transfer learning model
│   │   ├── diagcovidpna_4class.py # 4-class model
│   │   ├── diagcovidpna_3class.py # 3-class model (COVID/Normal/PNA)
│   │   ├── diagcovidpna_2class.py # 2-class model (Bacterial/Viral)
│   │   └── hybrid_model.py        # Hybrid pipeline orchestrator
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py             # Training loop and callbacks
│   │   ├── metrics.py             # Custom metrics
│   │   └── config.py              # Training configurations
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluator.py           # Model evaluation
│   │   ├── metrics_calculator.py  # Sensitivity, Specificity, F1
│   │   └── table_generator.py     # Generate Tables 5 & 6
│   ├── visualization/
│   │   ├── __init__.py
│   │   ├── training_plots.py      # Figures 11 & 13
│   │   ├── gradcam.py             # Grad-CAM implementation
│   │   └── heatmap_generator.py   # Figure 14 generation
│   └── utils/
│       ├── __init__.py
│       ├── logger.py              # Logging utilities
│       └── helpers.py             # Helper functions
├── experiments/
│   ├── model_4class/              # 4-class model experiments
│   ├── model_3class/              # 3-class model experiments
│   ├── model_2class/              # 2-class model experiments
│   └── hybrid/                    # Hybrid model experiments
├── outputs/
│   ├── models/                    # Saved model weights
│   ├── plots/                     # Generated figures
│   ├── tables/                    # Generated tables
│   └── gradcam/                   # Grad-CAM visualizations
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_evaluation.ipynb
├── main.py                        # Main entry point
├── requirements.txt               # Dependencies
├── README.md                      # Project documentation
└── architecture.md                # This file
```

## 📦 Module Descriptions

### 1. Data Module (`src/data/`)

#### `dataset_loader.py`
**Purpose:** Load and organize dataset from Train/Valid/Test folders
**Key Classes:**
- `CovidPneumoniaDataset`: Main dataset class
- `DatasetManager`: Manage all dataset splits

**Responsibilities:**
- Load images from directory structure
- Create train/validation/test splits
- Provide data loaders for training

#### `preprocessor.py`
**Purpose:** Image preprocessing pipeline
**Key Functions:**
- `resize_image()`: Resize to model input size (299x299 for Inception/Xception)
- `normalize_image()`: Normalize pixel values
- `preprocess_pipeline()`: Complete preprocessing chain

#### `augmentation.py`
**Purpose:** Data augmentation for training
**Key Functions:**
- `create_augmentation_pipeline()`: Define augmentation transformations
- Augmentations: rotation, flip, brightness, contrast, zoom

---

### 2. Models Module (`src/models/`)

#### `base_model.py`
**Purpose:** Base transfer learning model
**Key Classes:**
- `BaseTransferModel`: Abstract base for all models

**Features:**
- Load pretrained Xception or Inception-v3
- Freeze/unfreeze layers
- Add custom classification head

#### `diagcovidpna_4class.py`
**Purpose:** 4-class classification model
**Architecture:**
- Base: Xception or Inception-v3
- Output: 4 classes (Normal, COVID-19, Bacterial PNA, Viral PNA)
- Custom head with dropout and dense layers

#### `diagcovidpna_3class.py`
**Purpose:** 3-class classification (Stage 1 of Hybrid)
**Architecture:**
- Base: Xception or Inception-v3
- Output: 3 classes (Normal, COVID-19, Pneumonia)

#### `diagcovidpna_2class.py`
**Purpose:** 2-class classification (Stage 2 of Hybrid)
**Architecture:**
- Base: Xception or Inception-v3
- Output: 2 classes (Bacterial PNA, Viral PNA)
- Only activated if Stage 1 predicts Pneumonia

#### `hybrid_model.py`
**Purpose:** Orchestrate hybrid 2-stage pipeline
**Key Classes:**
- `HybridDiagCovidPNA`: Manage 3-class + 2-class cascade

**Logic:**
1. Input → 3-class model
2. If output = Pneumonia → 2-class model
3. Else → Return Normal or COVID-19

---

### 3. Training Module (`src/training/`)

#### `trainer.py`
**Purpose:** Unified training pipeline
**Key Classes:**
- `ModelTrainer`: Handle model training

**Features:**
- Train any model architecture
- Save checkpoints
- Early stopping
- Learning rate scheduling
- Track training history

#### `metrics.py`
**Purpose:** Custom training metrics
**Functions:**
- `sensitivity()`: True Positive Rate
- `specificity()`: True Negative Rate
- `f1_score()`: F1 metric
- `MulticlassMetrics`: Wrapper for multi-class metrics

#### `config.py`
**Purpose:** Training configuration management
**Classes:**
- `TrainingConfig`: Dataclass for hyperparameters
  - Learning rate
  - Batch size
  - Epochs
  - Optimizer settings
  - Data augmentation params

---

### 4. Evaluation Module (`src/evaluation/`)

#### `evaluator.py`
**Purpose:** Evaluate trained models
**Key Classes:**
- `ModelEvaluator`: Comprehensive model evaluation

**Methods:**
- `evaluate()`: Run evaluation on test set
- `get_predictions()`: Get model predictions
- `calculate_confusion_matrix()`: Generate confusion matrix

#### `metrics_calculator.py`
**Purpose:** Calculate all required metrics
**Functions:**
- `calculate_accuracy()`
- `calculate_sensitivity()`: Per-class and average
- `calculate_specificity()`: Per-class and average
- `calculate_f1_score()`
- `calculate_all_metrics()`: Return complete metrics dict

#### `table_generator.py`
**Purpose:** Generate Tables 5 and 6 from paper
**Key Classes:**
- `ResultsTableGenerator`: Create formatted results tables

**Outputs:**
- Table 5: 4-class model results
- Table 6: Hybrid model (Model 8 & 9) results
- Format: Accuracy, Sensitivity, Specificity, F1 per class

---

### 5. Visualization Module (`src/visualization/`)

#### `training_plots.py`
**Purpose:** Generate training visualization plots
**Functions:**
- `plot_training_history()`: Plot accuracy/loss curves
- `plot_figure_11()`: 4-class model training curves
- `plot_figure_13()`: Hybrid models training curves
- `save_plot()`: Save plots to outputs/plots/

#### `gradcam.py`
**Purpose:** Grad-CAM implementation
**Key Classes:**
- `GradCAM`: Generate gradient-weighted class activation maps

**Algorithm:**
1. Forward pass
2. Get gradients of predicted class w.r.t. last conv layer
3. Weight feature maps by gradients
4. Create heatmap

#### `heatmap_generator.py`
**Purpose:** Generate Grad-CAM heatmaps (Figure 14)
**Functions:**
- `generate_gradcam_heatmap()`: Create single heatmap
- `overlay_heatmap()`: Overlay heatmap on original image
- `generate_figure_14()`: Batch generate for multiple samples
- `save_heatmaps()`: Save to outputs/gradcam/

---

### 6. Utils Module (`src/utils/`)

#### `logger.py`
**Purpose:** Logging utilities
**Features:**
- Console and file logging
- Training progress tracking
- Error logging

#### `helpers.py`
**Purpose:** General helper functions
**Functions:**
- `set_seed()`: Set random seed for reproducibility
- `create_directories()`: Create output directories
- `save_config()`: Save experiment configuration

---

## 🔄 Data Flow

### 4-Class Model Flow
```
Raw Images → DatasetLoader → Preprocessor → Augmentation
                                                ↓
                                        4-Class Model
                                                ↓
                                    Training/Evaluation
                                                ↓
                            Metrics → Table 5 → Plots (Figure 11)
```

### Hybrid Model Flow
```
Raw Images → DatasetLoader → Preprocessor → Augmentation
                                                ↓
                                        3-Class Model (Stage 1)
                                                ↓
                                    ┌───────────┴───────────┐
                                    ↓                       ↓
                            Normal/COVID-19         Pneumonia
                                    ↓                       ↓
                                Return              2-Class Model (Stage 2)
                                                            ↓
                                                Bacterial/Viral PNA
                                                            ↓
                                            Metrics → Table 6 → Plots (Figure 13)
```

### Grad-CAM Flow
```
Trained Model + Test Image → GradCAM → Heatmap → Overlay → Figure 14
```

---

## 🎯 Design Principles

### 1. **Modularity**
- Each module has a single responsibility
- Easy to test and maintain
- Reusable components

### 2. **Configurability**
- All hyperparameters in config files
- Easy to run different experiments
- Reproducible results

### 3. **Scalability**
- Support for different model architectures
- Easy to add new models
- Extensible evaluation metrics

### 4. **Maintainability**
- Clear code structure
- Comprehensive documentation
- Type hints and docstrings

### 5. **Reproducibility**
- Seed setting for random operations
- Config saving for each experiment
- Model checkpointing

---

## 🔧 Technology Stack

### Core Libraries
- **Deep Learning:** TensorFlow 2.x / Keras
- **Image Processing:** OpenCV, PIL
- **Data Science:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Utilities:** scikit-learn

### Model Architectures
- **Xception** (primary)
- **Inception-v3** (alternative)
- Both pretrained on ImageNet

### Metrics
- Accuracy
- Sensitivity (Recall)
- Specificity
- F1-Score
- Confusion Matrix

---

## 📊 Expected Outputs

### Models
- `model_4class_best.h5`: Best 4-class model
- `model_3class_best.h5`: Best 3-class model
- `model_2class_best.h5`: Best 2-class model

### Tables
- `table_5_results.csv`: 4-class model metrics
- `table_6_results.csv`: Hybrid model metrics

### Figures
- `figure_11.png`: 4-class training curves
- `figure_13.png`: Hybrid model training curves
- `figure_14_gradcam.png`: Grad-CAM visualizations

### Logs
- `training_log.txt`: Training progress
- `evaluation_log.txt`: Evaluation results
- `experiment_config.json`: Experiment configuration

---

## 🚀 Execution Strategy

### Step 1: Data Preparation
1. Verify dataset structure
2. Implement data loader
3. Test preprocessing pipeline
4. Validate augmentation

### Step 2: 4-Class Model
1. Build model architecture
2. Train with optimal hyperparameters
3. Evaluate on test set
4. Generate Table 5 and Figure 11

### Step 3: Hybrid Model
1. Build 3-class model (Stage 1)
2. Build 2-class model (Stage 2)
3. Train both models
4. Implement cascade logic
5. Evaluate hybrid pipeline
6. Generate Table 6 and Figure 13

### Step 4: Grad-CAM
1. Implement Grad-CAM algorithm
2. Select representative samples
3. Generate heatmaps
4. Create Figure 14

### Step 5: Validation
1. Compare results with paper
2. Verify all tables and figures
3. Document findings
4. Prepare presentation

---

## 📝 Notes

- All paths are relative to project root
- Use `main.py` as entry point for all operations
- Configurations stored in `experiments/` folder
- Results automatically saved to `outputs/` folder
- Use notebooks for exploration and experimentation
- Production code in `src/` modules
