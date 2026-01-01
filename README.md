# AI Project — Student Dropout Prediction (Phase 1 & Phase 2)

This repository contains a **two-phase** Artificial Intelligence project using the **Student Dropout Prediction** dataset.

-   **Phase 1:** Decision Tree Classifier **from scratch** (Entropy + Information Gain) + model comparisons
-   **Phase 2:** Naïve Bayes Classifier **from scratch** (hybrid: categorical + Gaussian) + comparison vs Phase 1 tree

The dataset is treated as **binary classification**:

-   **Dropout = 0**
-   **Graduate = 1**

---

## Project Structure

```
.
├── dataset/
│   └── dataset.csv
├── outputs/
│   ├── model_comparison.csv
│   ├── phase1_tree.dot
│   ├── phase1_tree.png
│   ├── phase1_tree.pdf
│   ├── phase1_tree_matplotlib.png
│   ├── phase2_confusion_matrix.png
│   ├── phase2_metrics.csv
│   └── phase2_nb_vs_tree.csv
├── Phase1.py
├── Phase1_notebook.py
├── Phase1_notebook.ipynb
├── Phase-2.md
├── Phase2_notebook.py
├── Phase2_notebook.ipynb
└── requirements.txt
```

---

## Setup

### 1) Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### Optional dependencies

Some Phase 1 comparison models require extra libraries that may not be included in `requirements.txt`:

```bash
pip install xgboost lightgbm catboost
```

Tree rendering (PNG/PDF) via Graphviz may require both the **Python package** and the **system graphviz binary**:

```bash
pip install graphviz
# Ubuntu/Debian
sudo apt-get update && sudo apt-get install -y graphviz
```

---

## Phase 1 — Decision Tree (From Scratch)

### Goal

Implement a Decision Tree classifier from scratch using:

-   **Entropy**
-   **Information Gain**
-   Support for **categorical + numerical** features
    -   categorical: split by equality
    -   numerical: split using the best threshold between adjacent unique values

### Main references

-   Notebook/script (recommended): `Phase1_notebook.ipynb` or `Phase1_notebook.py`
-   Minimal script: `Phase1.py` (trains and prints test accuracy; does not generate the full set of outputs)

### Run Phase 1

**Option A — Run as a notebook**

Open and run:

-   `Phase1_notebook.ipynb`

**Option B — Run the notebook as a Python script**

```bash
python Phase1_notebook.py
```

**Option C — Run the minimal script**

```bash
python Phase1.py
```

### Phase 1 outputs

Generated in `outputs/`:

-   `phase1_tree.dot`
    -   Graphviz DOT source of the from-scratch decision tree.
-   `phase1_tree.png`, `phase1_tree.pdf`
    -   Rendered tree (only if Graphviz rendering works on your machine).
-   `phase1_tree_matplotlib.png`
    -   Fallback visualization (matplotlib) if Graphviz rendering is not available.
-   `model_comparison.csv`
    -   Full comparison table (train/test accuracy + macro precision/recall/F1) for:
        -   DecisionTree (from scratch)
        -   scikit-learn models (e.g., DecisionTreeClassifier, RandomForest, ExtraTrees, GradientBoosting)
        -   optional advanced models (XGBoost, LightGBM, CatBoost) if installed

---

## Phase 2 — Naïve Bayes (From Scratch)

### Goal

Implement a Naïve Bayes classifier using Bayes’ theorem and evaluate with:

-   Confusion matrix
-   Precision
-   Recall
-   F1-score

### Model used (hybrid Naïve Bayes)

Because the dataset is tabular with mixed feature types:

-   **Categorical features:** categorical likelihoods with **Laplace smoothing**
-   **Numerical features:** **Gaussian Naïve Bayes** likelihood

### Run Phase 2

**Option A — Run as a notebook**

Open and run:

-   `Phase2_notebook.ipynb`

**Option B — Run the notebook as a Python script**

```bash
python Phase2_notebook.py
```

> Note: Phase 2 expects `outputs/model_comparison.csv` to exist for the comparison vs the Phase 1 decision tree.
> If it’s missing, run Phase 1 first.

### Phase 2 outputs

Generated in `outputs/`:

-   `phase2_confusion_matrix.png`
    -   Confusion matrix heatmap for Naïve Bayes on the test set.
-   `phase2_metrics.csv`
    -   Per-class precision/recall/F1 + macro averages (test set).
-   `phase2_nb_vs_tree.csv`
    -   Side-by-side comparison of:
        -   NaiveBayes (from scratch)
        -   DecisionTree (from scratch)

---

## Notes on Reproducibility

-   Both phases use the same `RANDOM_SEED = 10000` and the same 80/20 split logic for a fair comparison.
-   Phase 2 also uses simple imputations before training Naïve Bayes:
    -   categorical: most-frequent value (mode)
    -   numerical: median

---

## Troubleshooting

-   **`FileNotFoundError: dataset/dataset.csv`**

    -   Run commands from the project root folder (the folder that contains `dataset/`).

-   **Graphviz render fails** (PNG/PDF not created)

    -   The DOT file is still saved. You can render manually:

    ```bash
    dot -Tpng outputs/phase1_tree.dot -o outputs/phase1_tree.png
    dot -Tpdf outputs/phase1_tree.dot -o outputs/phase1_tree.pdf
    ```

-   **Missing optional ML libraries** (Phase 1 comparison)

    -   Install them if you want to reproduce the full `model_comparison.csv`:

    ```bash
    pip install xgboost lightgbm catboost
    ```
