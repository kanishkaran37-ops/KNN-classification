# Breast Cancer Wisconsin (Diagnostic) — KNN Classifier

A K-Nearest Neighbors model that classifies breast tumors as **benign** or **malignant** using the [Wisconsin Diagnostic Breast Cancer (WDBC)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) dataset.

## Dataset

- 569 instances, 30 real-valued features per instance (mean, standard error, and "worst" of 10 nuclear characteristics computed from a digitized fine needle aspirate image).
- Target: `diagnosis` — `M` (malignant) or `B` (benign).
- Source files: `wdbc.data` (data), `wdbc.names` (attribute descriptions).

## Project structure

```
.
├── wdbc.data                # raw dataset (569 rows)
├── wdbc.names                # dataset documentation
├── knn_breast_cancer.py      # training & evaluation script
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Usage

```bash
python knn_breast_cancer.py
```

The script:
1. Loads and labels the raw data.
2. Splits into train/test sets (80/20, stratified).
3. Scales features with `StandardScaler` (required for distance-based KNN).
4. Tunes `n_neighbors` and `weights` via 5-fold `GridSearchCV`.
5. Reports accuracy, ROC-AUC, confusion matrix, and classification report.

## Results

| Metric | Score |
|---|---|
| Best params | `n_neighbors=3, weights=uniform` |
| Accuracy | 0.939 |
| ROC-AUC | 0.983 |

## License

Dataset provided by the UCI Machine Learning Repository, courtesy of Dr. William H. Wolberg, University of Wisconsin.
