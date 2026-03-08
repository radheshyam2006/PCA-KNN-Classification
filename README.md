# PCA and KNN Classification on Handwritten Digits

A from-scratch implementation of **Principal Component Analysis (PCA)** for dimensionality reduction, combined with **K-Nearest Neighbors (KNN)** for digit classification on the sklearn digits dataset.

## Overview

This project demonstrates:
1. **Custom PCA implementation** — Eigen decomposition-based dimensionality reduction from scratch (no sklearn PCA)
2. **Systematic evaluation** of PCA dimensions (2 to 64) combined with KNN (k = 5, 25, 50, 100)
3. **Analysis** of the accuracy vs. dimensionality trade-off

## Results

### Classification Accuracy: PCA Components × K Neighbors

| PCA Components | k=5 | k=25 | k=50 | k=100 |
|:-:|:-:|:-:|:-:|:-:|
| 2 | 0.6111 | 0.6333 | 0.6361 | 0.6250 |
| 5 | 0.9278 | 0.9194 | 0.8861 | 0.8361 |
| 10 | 0.9583 | 0.9417 | 0.9167 | 0.8972 |
| **20** | **0.9861** | **0.9611** | 0.9333 | 0.9111 |
| 30 | 0.9806 | 0.9611 | 0.9306 | 0.9056 |
| 40 | 0.9833 | 0.9583 | 0.9333 | 0.9111 |
| 50 | 0.9833 | 0.9611 | 0.9333 | 0.9083 |
| 64 | 0.9833 | 0.9611 | 0.9333 | 0.9083 |

### Key Findings

- **Best accuracy**: **98.61%** with PCA=20 components, k=5 neighbors
- Accuracy improves sharply from 2 → 10 components, then plateaus beyond 20–30
- Smaller k generally yields higher accuracy
- **20–30 PCA components with k=5** provides the optimal balance between dimensionality reduction and performance

## PCA Implementation

Custom implementation from scratch using numpy:

```python
class CustomPCA:
    def fit(self, X):
        # 1. Mean centering
        # 2. Covariance matrix computation
        # 3. Eigen decomposition (np.linalg.eigh)
        # 4. Sort eigenvalues/vectors in decreasing order
        # 5. Select top n_components

    def transform(self, X):     # Project to lower dimension
    def inverse_transform(self, X_proj):  # Reconstruct from projection
```

## Project Structure

```
├── PCA_KNN_Classification.ipynb  # Complete implementation & analysis
└── README.md
```

## Quick Start

### 1. Clone
```bash
git clone https://github.com/radheshyam2006/PCA-KNN-Classification.git
cd PCA-KNN-Classification
```

### 2. Install Dependencies
```bash
pip install numpy scikit-learn matplotlib
```

### 3. Run
Open `PCA_KNN_Classification.ipynb` in Jupyter or Google Colab and run all cells.

## Dataset

**sklearn digits dataset** — 1,797 handwritten digit images (8×8 pixels), 10 classes (0–9). Split 80/20 with stratification.

## Technical Details

### PCA Steps
1. **Mean center** the data
2. Compute **covariance matrix**
3. **Eigen decomposition** to find principal components
4. **Sort** by eigenvalue magnitude (decreasing)
5. **Project** data onto top-k eigenvectors

### Why PCA + KNN?
- PCA reduces the 64-dimensional space while preserving variance
- KNN operates more efficiently in reduced dimensions
- Removes noise and redundant features, improving classification

## Author

**Radheshyam Modampuri**  
IIIT Hyderabad
