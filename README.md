# Glaucoma Classification using EfficientNetV2-M (HYGD Dataset)

## Overview

This project implements a binary image classifier to detect glaucoma from fundus photographs. Glaucoma is a leading cause of irreversible blindness, and automated screening from retinal images could support early detection. The model is trained on the Hillel Yaffe Glaucoma Dataset (HYGD) using a transfer-learning approach with EfficientNetV2-M.

## Dataset

- **Name:** Hillel Yaffe Glaucoma Dataset (HYGD)
- **Source:** [Kaggle – HYGD Images](https://www.kaggle.com/datasets/nilesh2042/hillel-yaffe-glaucoma-dataset-hygd-images)
- **Task:** Binary classification
  - **GON-** (label 0): Healthy
  - **GON+** (label 1): Glaucoma
- **Samples:** 747 usable fundus images after cleaning
- **Class distribution:** Imbalanced (548 glaucoma, 199 healthy)

The dataset is downloaded automatically in the notebook via `kagglehub`. A Kaggle account and API credentials are required (see How to Run).

Sample dataset

![Sample input](sample_dataset.png)

## Approach

| Component | Details |
|-----------|---------|
| Model | EfficientNetV2-M with ImageNet pretrained weights |
| Input size | 224 x 224 pixels |
| Augmentation | Random horizontal flip, color jitter (training only) |
| Split | Stratified 80% train / 20% test, then 80% train / 20% val from the training portion |
| Split sizes | Train: 477, Validation: 120, Test: 150 |
| Class imbalance | Inverse-frequency class weights in cross-entropy loss |
| Optimizer | AdamW (lr=1e-4, weight decay=1e-4) |
| Scheduler | Cosine annealing over 10 epochs |
| Training | Mixed precision on GPU, early stopping on validation AUC (patience=4) |
| Best checkpoint | Saved when validation AUC improves |

## Results (held-out test set)

| Metric | Value |
|--------|-------|
| Accuracy | 97.33% |
| AUC | 0.9952 |
| Sensitivity (glaucoma recall) | 0.9727 |
| Specificity (healthy recall) | 0.9750 |

**Confusion matrix** (rows = true, columns = predicted):

```
              Predicted
              Healthy  Glaucoma
True Healthy     39        1
True Glaucoma     3      107
```

Results are from a single training run with random seed 42. Performance may vary slightly between runs.

Training and validation loss 

![Training and validation loss](output.png)


Sample outputs: predicted labels,predicted probability of glaucoma.

![Sample predictions](sample_prediction.png)

## Requirements

- Python 3.9 or newer
- PyTorch and torchvision (CUDA optional but recommended for training)
- See `requirements.txt` for Python package dependencies

## How to Run

1. **Clone the repository**

   ```bash
   git clone https://github.com/ghadigaad/Glaucoma-Detection-EfficientNetV2M.git
   cd HYGD-Glaucoma-Classification
   ```

2. **Create a virtual environment (recommended)**

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux / macOS
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Kaggle credentials**

   - Create a Kaggle account at [kaggle.com](https://www.kaggle.com)
   - Go to Account settings and create an API token (`kaggle.json`)
   - Place `kaggle.json` in:
     - Windows: `C:\Users\<username>\.kaggle\kaggle.json`
     - Linux / macOS: `~/.kaggle/kaggle.json`

5. **Run the notebook**

   - Open `Glaucoma-Detection-EfficientNetV2M.ipynb` in Jupyter Lab, Jupyter Notebook, or VS Code
   - Run all cells from top to bottom
   - The notebook downloads the dataset, trains the model, and evaluates on the test set
   - The best model weights are saved as `best_efficientnetv2_m_glaucoma.pth` (not tracked in git)

## Project Structure

```
HYGD-Glaucoma-Classification/
├── Glaucoma-Detection-EfficientNetV2M.ipynb   # Main notebook (data, training, evaluation)
├── README.md                                   # Project documentation
├── requirements.txt                            # Python dependencies
└── .gitignore                                  # Ignored files (data, checkpoints, caches)
```

## Limitations

- The HYGD dataset is relatively small; results may not generalize to other populations or imaging devices.
- This is an academic / learning project, not a clinical tool. Do not use it for medical diagnosis.
- Training was performed on a single split with one random seed.
- Class imbalance is handled with loss weighting but not with advanced resampling techniques.

## References

- Hillel Yaffe Glaucoma Dataset (HYGD): [Kaggle dataset page](https://www.kaggle.com/datasets/nilesh2042/hillel-yaffe-glaucoma-dataset-hygd-images)
- Tan, M., & Le, Q. (2021). EfficientNetV2: Smaller Models and Faster Training. *ICML 2021*.
