# ML Model Comparison Lab

Compares Logistic Regression, SVM, Random Forest and a Neural Network (MLP) on the same data split, using Scikit-learn and Matplotlib.

## Setup (Python 3.10+)

Windows (PowerShell):

    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python main.py

macOS / Linux:

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python main.py

## Other data

Add these after `main.py`:

- `--dataset wine` or `--dataset digits`
- `--csv data.csv --target column_name` (classification only; remove ID columns first)

## Method

- Stratified 80/20 train/test split, plus 5-fold cross-validation on the training part.
- Imputing, scaling and encoding are fitted inside a pipeline to avoid data leakage.
- The best model is chosen by cross-validation, not by the test score.
- Precision, recall and F1 are macro averages.
- Models use fixed, mostly default settings (no hyperparameter tuning).

## Output (`results/`)

`results.csv`, `metrics.png`, `confusion_matrices.png`

![Metrics](results/metrics.png)
![Confusion matrices](results/confusion_matrices.png)

## Push to GitHub

Create an empty repository on GitHub, then:

    git init
    git add .
    git commit -m "Add ML model comparison lab"
    git branch -M main
    git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
    git push -u origin main
