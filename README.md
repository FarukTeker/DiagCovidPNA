# DiagCovidPNA: COVID-19 and Pneumonia Diagnosis from Chest X-rays

A deep learning system to diagnose COVID-19, Bacterial Pneumonia, and Viral Pneumonia from chest X-ray images using transfer learning with Xception and hierarchical classification.

**Course:** CENG 391 - Image Processing  
**Project:** Final Project - Option 2  
**Deadline:** January 7, 2025

---

> [!IMPORTANT]
> **Proje Hakkında / About Project**
> 
> Bu proje, akademik bir çalışma (Final Projesi) kapsamında **DiagCovidPNA** makalesindeki yöntemlerin *reprodüksiyonu (tekrar uygulaması)* olarak geliştirilmiştir. Kodlar tarafımca yazılmış olsa da, temel metodoloji ve mimari ilgili makaleye aittir.
>
> **Veri Seti Uyarısı / Dataset Warning**:
> Proje içerisinde kullanılan veri setleri (COVID-19, Pnömoni vb.) lisans ve boyut kısıtlamaları nedeniyle bu depoya (repository) **DAHİL EDİLMEMİŞTİR**. Kodları çalıştırmak için kendi veri setinizi `Dataset/` klasörüne eklemeniz gerekmektedir.
>
> This project is an academic reproduction of the methods described in the **DiagCovidPNA** paper. The dataset is excluded due to privacy/license reasons.

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Models](#models)
- [Results](#results)
- [Deliverables](#deliverables)
- [References](#references)

---

## 🎯 Overview

This project implements the **DiagCovidPNA** paper methodology for automated diagnosis of lung diseases from chest X-ray images. The system uses two approaches:

1. **4-Class Direct Model:** Single model that directly classifies X-rays into 4 categories
2. **Hybrid 2-Stage Model:** Hierarchical approach with two cascaded models

### Classes
- **Normal** - Healthy lungs
- **COVID-19** - COVID-19 infection
- **Bacterial Pneumonia** - Bacterial lung infection
- **Viral Pneumonia** - Viral lung infection (non-COVID)

### Key Features
- Transfer learning with **Xception** architecture
- Data augmentation for improved generalization
- Comprehensive evaluation metrics (Accuracy, Sensitivity, Specificity, F1-Score)
- **Grad-CAM** visualizations for model interpretability
- Reproduction of paper results (Tables 5-6, Figures 11, 13-14)

---

## 📊 Dataset

### Structure
```
Dataset/
├── Train/
│   ├── Normal/
│   ├── Covid-19/
│   ├── Bacterial Pneumonia/
│   └── Viral Pneumonia/
├── Valid/
│   └── [same structure]
└── Test/
    └── [same structure]
```

### Dataset Statistics
The dataset will be analyzed during implementation to provide:
- Total number of images per class
- Train/Validation/Test split ratios
- Image dimensions and format

---

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended) or Google Colab
- 8GB+ RAM

### Setup

1. **Clone or navigate to the project directory:**
   ```bash
   cd "/Users/omerfarukteker/Desktop/3.Sınıf 1.Dönem/391 Image/Final Project"
   ```

2. **Create a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Mac/Linux
   # OR
   venv\Scripts\activate  # On Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Verify installation:**
   ```bash
   python -c "import tensorflow as tf; print(f'TensorFlow version: {tf.__version__}')"
   python -c "import tensorflow as tf; print(f'GPU Available: {tf.config.list_physical_devices(\"GPU\")}')"
   ```

---

## 📁 Project Structure

```
Final Project/
├── Dataset/                       # Dataset directory
├── src/                           # Source code
│   ├── data/                      # Data loading and preprocessing
│   │   ├── dataset_loader.py      
│   │   ├── preprocessor.py        
│   │   └── augmentation.py        
│   ├── models/                    # Model architectures
│   │   ├── base_model.py          
│   │   ├── diagcovidpna_4class.py 
│   │   ├── diagcovidpna_3class.py 
│   │   ├── diagcovidpna_2class.py 
│   │   └── hybrid_model.py        
│   ├── training/                  # Training pipeline
│   │   ├── trainer.py             
│   │   ├── metrics.py             
│   │   └── config.py              
│   ├── evaluation/                # Evaluation and metrics
│   │   ├── evaluator.py           
│   │   ├── metrics_calculator.py  
│   │   └── table_generator.py     
│   ├── visualization/             # Plotting and Grad-CAM
│   │   ├── training_plots.py      
│   │   ├── gradcam.py             
│   │   └── heatmap_generator.py   
│   └── utils/                     # Utilities
│       ├── logger.py              
│       └── helpers.py             
├── experiments/                   # Experiment configs and logs
├── outputs/                       # Generated outputs
│   ├── models/                    # Trained model weights
│   ├── plots/                     # Generated figures
│   ├── tables/                    # Result tables
│   └── gradcam/                   # Grad-CAM visualizations
├── notebooks/                     # Jupyter notebooks
├── main.py                        # Main entry point
├── requirements.txt               # Dependencies
├── README.md                      # This file
└── architecture.md                # Detailed architecture
```

See [`architecture.md`](architecture.md) for detailed module descriptions.

---

## 🚀 Usage

### Quick Start - Run Complete Pipeline

```bash
# Run the entire pipeline (training + evaluation + visualization)
python main.py --mode all
```

This will:
1. Train 4-class model
2. Train 3-class and 2-class models (hybrid approach)
3. Evaluate all models on test set
4. Generate Tables 5 and 6
5. Generate Figures 11, 13, and 14
6. Save all outputs to `outputs/` directory

### Step-by-Step Usage

#### 1. Train 4-Class Model

```bash
python main.py --mode train_4class
```

**What it does:**
- Loads and preprocesses dataset
- Trains Xception-based 4-class model
- Saves best model to `outputs/models/model_4class_best.h5`
- Logs training history to `experiments/model_4class/`

**Expected time:** 2-4 hours (with GPU)

#### 2. Train Hybrid Models

```bash
python main.py --mode train_hybrid
```

**What it does:**
- Trains 3-class model (Stage 1: Normal/COVID/Pneumonia)
- Trains 2-class model (Stage 2: Bacterial/Viral)
- Saves both models to `outputs/models/`

**Expected time:** 3-5 hours total (with GPU)

#### 3. Evaluate Models

```bash
python main.py --mode evaluate
```

**What it does:**
- Evaluates all trained models on test set
- Calculates metrics (Accuracy, Sensitivity, Specificity, F1)
- Generates **Table 5** (4-class results)
- Generates **Table 6** (Hybrid results)
- Saves tables to `outputs/tables/`

**Output:**
```
outputs/tables/
├── table_5_4class_results.csv
└── table_6_hybrid_results.csv
```

#### 4. Generate Grad-CAM Visualizations

```bash
python main.py --mode gradcam
```

**What it does:**
- Loads trained 4-class model
- Selects representative test images
- Generates Grad-CAM heatmaps
- Creates **Figure 14** visualization
- Saves to `outputs/gradcam/`

**Output:**
```
outputs/gradcam/
├── figure_14_gradcam.png
└── individual_gradcam_samples/
```

### Advanced Options

```bash
# Custom training configuration
python main.py --mode train_4class \
    --epochs 100 \
    --batch_size 32 \
    --learning_rate 0.0001 \
    --base_architecture xception

# Evaluate specific model
python main.py --mode evaluate \
    --model_path outputs/models/model_4class_best.h5

# Generate Grad-CAM for specific samples
python main.py --mode gradcam \
    --num_samples 10 \
    --classes normal covid bacterial viral
```

---

## 🧠 Models

### 1. DiagCovidPNA 4-Class Model

**Architecture:**
- **Base:** Xception (pretrained on ImageNet)
- **Input:** 299×299×3 RGB images
- **Output:** 4 classes (softmax)
- **Custom head:**
  - GlobalAveragePooling2D
  - Dense(512, relu)
  - Dropout(0.5)
  - Dense(4, softmax)

**Training Strategy:**
1. Freeze Xception base, train head (10 epochs)
2. Fine-tune last 20 layers of Xception (40 epochs)

### 2. Hybrid Model (2-Stage)

#### Stage 1: 3-Class Model
- **Output:** Normal (0), COVID-19 (1), or Pneumonia (2)
- **Purpose:** Initial triage classification

#### Stage 2: 2-Class Model
- **Output:** Bacterial (0) or Viral (1) Pneumonia
- **Purpose:** Pneumonia subtype classification
- **Activation:** Only if Stage 1 predicts Pneumonia

**Pipeline Logic:**
```python
def predict_hybrid(image):
    stage1_prediction = model_3class.predict(image)
    
    if stage1_prediction == "Pneumonia":
        stage2_prediction = model_2class.predict(image)
        return stage2_prediction  # Bacterial or Viral
    else:
        return stage1_prediction  # Normal or COVID-19
```

---

## 📈 Results

### Expected Outputs

After running the complete pipeline, you will have:

#### 1. Trained Models
- `outputs/models/model_4class_best.h5`
- `outputs/models/model_3class_best.h5`
- `outputs/models/model_2class_best.h5`

#### 2. Performance Tables

**Table 5: 4-Class Model Results**
```
| Class            | Accuracy | Sensitivity | Specificity | F1-Score |
|------------------|----------|-------------|-------------|----------|
| Normal           | 0.XX     | 0.XX        | 0.XX        | 0.XX     |
| COVID-19         | 0.XX     | 0.XX        | 0.XX        | 0.XX     |
| Bacterial PNA    | 0.XX     | 0.XX        | 0.XX        | 0.XX     |
| Viral PNA        | 0.XX     | 0.XX        | 0.XX        | 0.XX     |
| Average          | 0.XX     | 0.XX        | 0.XX        | 0.XX     |
```

**Table 6: Hybrid Model Results**  
Similar format for Model 8 (3-class) and Model 9 (2-class)

#### 3. Visualizations

**Figure 11:** 4-class model training curves  
- Training vs Validation Accuracy
- Training vs Validation Loss

**Figure 13:** Hybrid models training curves  
- 3-class model curves
- 2-class model curves

**Figure 14:** Grad-CAM heatmaps  
- Visual explanation of model predictions
- Shows which lung regions influenced the decision
- One example per class

---

## 📦 Deliverables

### Required Outputs (for submission on Jan 7, 2025)

✅ **Tables:**
- [ ] Table 5 (4-class results)
- [ ] Table 6 (Hybrid results)

✅ **Figures:**
- [ ] Figure 11 (4-class training curves)
- [ ] Figure 13 (Hybrid training curves)
- [ ] Figure 14 (Grad-CAM visualizations)

✅ **Code:**
- [ ] Complete modular implementation
- [ ] Well-documented and commented
- [ ] Runnable pipeline

✅ **Presentation:**
- [ ] Understanding of methodology
- [ ] Ability to explain results
- [ ] Live code demonstration

---

## 🔧 Development Workflow

### Phase 1: Setup (Day 1)
```bash
# Create project structure
mkdir -p src/{data,models,training,evaluation,visualization,utils}
mkdir -p outputs/{models,plots,tables,gradcam}
mkdir -p experiments notebooks

# Install dependencies
pip install -r requirements.txt

# Verify dataset
python -c "from src.data.dataset_loader import DatasetManager; dm = DatasetManager()"
```

### Phase 2: Development (Days 2-7)

**Day 2-3:** Data pipeline
```bash
# Implement and test data loading
python -m pytest tests/test_data.py -v
```

**Day 4-5:** Model training
```bash
# Train 4-class model
python main.py --mode train_4class --epochs 50

# Train hybrid models
python main.py --mode train_hybrid --epochs 50
```

**Day 6:** Evaluation
```bash
# Generate tables
python main.py --mode evaluate
```

**Day 7:** Visualization
```bash
# Generate all figures
python main.py --mode gradcam
```

### Phase 3: Validation (Day 8-9)

```bash
# Run complete pipeline
python main.py --mode all

# Compare results with paper
# Verify all outputs generated
# Check for any errors or warnings
```

### Phase 4: Presentation Prep (Day 10)

- Review all code
- Prepare to explain methodology
- Test live demo
- Prepare for Q&A

---

## 📚 References

### Paper
- **Title:** DiagCovidPNA: COVID-19 and Pneumonia Diagnosis from Chest X-ray
- **PDF:** `Option 2) DiagCovidPNA.pdf`

### Key Technologies
- **TensorFlow/Keras:** Deep learning framework
- **Xception:** Base architecture for transfer learning
- **Grad-CAM:** Gradient-weighted Class Activation Mapping
- **OpenCV:** Image processing

### Documentation
- [TensorFlow Transfer Learning Guide](https://www.tensorflow.org/tutorials/images/transfer_learning)
- [Keras Xception](https://keras.io/api/applications/xception/)
- [Grad-CAM Paper](https://arxiv.org/abs/1610.02391)

---

## 🤝 Contributing

This is an academic project for CENG 391. 

---

## 📝 License

Academic project for educational purposes.

---

## 👤 Author

**Ömer Faruk Teker**  
CENG 391 - Image Processing  
3rd Year, 1st Semester

---

## 🆘 Troubleshooting

### Common Issues

**Issue:** `ModuleNotFoundError: No module named 'tensorflow'`  
**Solution:** Activate virtual environment and reinstall requirements
```bash
source venv/bin/activate
pip install -r requirements.txt
```

**Issue:** Training is too slow  
**Solution:** Use Google Colab with GPU
```python
# In Colab notebook
!git clone <your-repo>
%cd "Final Project"
!pip install -r requirements.txt
!python main.py --mode all
```

**Issue:** Out of memory error  
**Solution:** Reduce batch size
```bash
python main.py --mode train_4class --batch_size 16
```

**Issue:** Results don't match paper  
**Solution:** 
- Check hyperparameters match paper
- Ensure data preprocessing is correct
- Try different random seeds
- Increase training epochs

---

## 📞 Contact

For questions or issues, please refer to:
- Course materials and lecture notes
- DiagCovidPNA paper (Option 2) PDF
- TensorFlow/Keras documentation

---

**Last Updated:** December 30, 2024  
**Project Status:** In Development  
**Target Completion:** January 6, 2025
