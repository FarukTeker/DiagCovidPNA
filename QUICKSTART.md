# DiagCovidPNA - Quick Start Guide

## 1. Setup Environment

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

## 🔬 2. Train 4-Class Model

```bash
# Train with default settings (50 epochs)
python main.py --mode train_4class

# Train with custom settings
python main.py --mode train_4class --epochs 100 --batch_size 32 --use_class_weights
```

**Output:** `outputs/models/diagcovidpna_4class_best.h5`

## 🔄 3. Train Hybrid Models

```bash
# Train both 3-class (Stage 1) and 2-class (Stage 2) models
python main.py --mode train_hybrid
```

**Output:**

- `outputs/models/diagcovidpna_3class_best.h5`
- `outputs/models/diagcovidpna_2class_best.h5`

## 📊 4. Evaluate Models

```bash
# Evaluate all trained models and generate Tables 5 & 6
python main.py --mode evaluate
```

**Output:**

- `outputs/tables/table_5_4class_results.csv`
- `outputs/tables/table_6_hybrid_results.csv`

## 📈 5. Generate Visualizations

```bash
# Generate Figures 11, 13, and 14
python main.py --mode visualize
```

**Output:**

- `outputs/plots/figure_11.png` - 4-class training curves
- `outputs/plots/figure_13.png` - Hybrid models training curves
- `outputs/gradcam/figure_14.png` - Grad-CAM heatmaps

## 🚀 6. Run Complete Pipeline

```bash
# Run everything: train → evaluate → visualize
python main.py --mode all
```

## 📝 Project Status

### ✅ Completed Modules

- [X] Data pipeline with augmentation
- [X] All model architectures (base, 4-class, 3-class, 2-class, hybrid)
- [X] Training pipeline with callbacks
- [X] Evaluation metrics
- [X] Grad-CAM implementation
- [X] Main CLI interface

### ⚠️ To Complete

- [ ] Test data loading
- [ ] Run first training
- [ ] Generate actual tables and figures
- [ ] Compare results with paper

## 💡 Next Steps

1. **Test Dataset Loading:**

   ```bash
   python -c "from src.data.dataset_loader import DatasetManager; dm = DatasetManager('Dataset'); print('Success!')"
   ```
2. **Start Training (recommended for quick test):**

   ```bash
   python main.py --mode train_4class --epochs 5
   ```
3. **Monitor Training:**

   - Check `experiments/diagcovidpna_4class/training.log`
   - Use TensorBoard: `tensorboard --logdir experiments/`

## 🎯 Project Goal Checklist

- [ ] Table 5: 4-class model results
- [ ] Table 6: Hybrid model results
- [ ] Figure 11: 4-class training curves
- [ ] Figure 13: Hybrid training curves
- [ ] Figure 14: Grad-CAM visualizations

## 📅 Timeline

- **Day 1-2:** Test and debug data pipeline ✅
- **Day 3-5:** Train 4-class model
- **Day 6-7:** Train hybrid models
- **Day 8:** Generate tables and figures
- **Day 9:** Compare with paper, adjustments
- **Day 10:** Final prep for presentation

**Deadline:** January 7, 2025
