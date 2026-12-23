"""Compare four classifiers on the same dataset."""
import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SEED = 42
DATASETS = {"breast_cancer": load_breast_cancer, "wine": load_wine, "digits": load_digits}
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "SVM": CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    "Neural Network": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=SEED),
}


def load_data(args):
    if not args.csv:
        return DATASETS[args.dataset](return_X_y=True, as_frame=True)
    if not args.target:
        raise SystemExit("Please give --target COLUMN_NAME with --csv")
    df = pd.read_csv(args.csv)
    if args.target not in df.columns:
        raise SystemExit(f"Column '{args.target}' not found. Columns: {list(df.columns)}")
    df = df.dropna(subset=[args.target])
    return df.drop(columns=args.target), df[args.target]


def build_pipeline(model):
    # Preprocessing is fitted on training data only, so there is no data leakage
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    text = make_pipeline(SimpleImputer(strategy="most_frequent"),
                         OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    prep = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=["number", "bool"])),
        ("text", text, make_column_selector(dtype_exclude=["number", "bool"])),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def evaluate(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, model in MODELS.items():
        print(f"Training {name}...")
        pipe = build_pipeline(model)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv)
        start = time.perf_counter()
        pipe.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        pred, proba = pipe.predict(X_test), pipe.predict_proba(X_test)
        auc = (roc_auc_score(y_test, proba[:, 1]) if proba.shape[1] == 2
               else roc_auc_score(y_test, proba, multi_class="ovr"))
        avg = {"average": "macro", "zero_division": 0}
        rows.append({
            "Model": name,
            "CV Accuracy": scores.mean(),
            "CV Std": scores.std(),
            "Test Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, **avg),
            "Recall": recall_score(y_test, pred, **avg),
            "F1": f1_score(y_test, pred, **avg),
            "ROC AUC": auc,
            "Train Time (s)": seconds,
        })
        fitted[name] = pipe
    table = pd.DataFrame(rows).sort_values("CV Accuracy", ascending=False)
    return table, fitted, X_test, y_test


def save_plots(table, fitted, X_test, y_test, out):
    metrics = ["Test Accuracy", "Precision", "Recall", "F1", "ROC AUC"]
    ax = table.set_index("Model")[metrics].plot.bar(figsize=(10, 5), rot=0)
    ax.set_ylim(max(0, np.floor((table[metrics].min().min() - 0.05) * 10) / 10), 1.01)
    ax.set_title("Model comparison (note: y-axis may not start at 0)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out / "metrics.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, (name, pipe) in zip(axes.ravel(), fitted.items()):
        ConfusionMatrixDisplay.from_estimator(pipe, X_test, y_test, ax=ax,
                                              cmap="Blues", colorbar=False)
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(out / "confusion_matrices.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="ML Model Comparison Lab")
    parser.add_argument("--dataset", choices=DATASETS, default="breast_cancer")
    parser.add_argument("--csv", help="path to your own CSV file")
    parser.add_argument("--target", help="column to predict (with --csv)")
    args = parser.parse_args()

    X, y = load_data(args)
    table, fitted, X_test, y_test = evaluate(X, y)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "results.csv", index=False)
    save_plots(table, fitted, X_test, y_test, out)
    print("\n" + table.to_string(index=False, float_format="%.4f"))
    print(f"\nBest by cross-validation: {table.iloc[0]['Model']}")
    print(f"Results saved in: {out}")


if __name__ == "__main__":
    main()
