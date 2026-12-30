"""Train, evaluate, and save product-review sentiment classifiers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

from text_preprocessing import clean_text


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "product_reviews.csv"
MODELS_DIR = PROJECT_DIR / "models"
REPORTS_DIR = PROJECT_DIR / "reports"
REQUIRED_COLUMNS = {"review_id", "product_name", "review_text", "sentiment"}
LABELS = ["negative", "positive"]


def load_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load and validate the review CSV, reporting common input problems clearly."""
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}. "
            "Place product_reviews.csv in the project's dataset folder."
        )

    try:
        data = pd.read_csv(dataset_path)
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as error:
        raise ValueError(f"Could not read dataset CSV: {error}") from error

    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    print("Dataset information:")
    print(f"Rows and columns: {data.shape}")
    data.info()
    print("\nMissing values:")
    print(data[list(REQUIRED_COLUMNS)].isna().sum())

    data = data.dropna(subset=["review_text", "sentiment"]).copy()
    data["review_text"] = data["review_text"].map(clean_text)
    data["sentiment"] = data["sentiment"].astype(str).str.strip().str.lower()
    data = data[data["review_text"].ne("")]
    data = data[data["sentiment"].isin(LABELS)]
    data = data.drop_duplicates(subset=["review_text"]).reset_index(drop=True)

    if data.empty:
        raise ValueError("Dataset has no usable reviews after cleaning.")
    if data["sentiment"].value_counts().reindex(LABELS, fill_value=0).min() < 2:
        raise ValueError(
            "At least two usable reviews per sentiment are required for a stratified split."
        )

    print(f"\nUsable reviews after cleaning: {len(data)}")
    print("Sentiment distribution:")
    print(data["sentiment"].value_counts().sort_index())
    return data


def build_models() -> dict[str, Any]:
    """Return the three requested model implementations."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(random_state=42),
    }


def save_reports(
    results: dict[str, dict[str, Any]],
    best_name: str,
    y_test: pd.Series,
    train_size: int,
    best_predictions: Any,
) -> dict[str, Any]:
    """Write model comparison figures and machine-readable evaluation metrics."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    matrix = confusion_matrix(y_test, best_predictions, labels=LABELS)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
    )
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted sentiment")
    plt.ylabel("Actual sentiment")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    comparison = pd.DataFrame(results).T
    comparison[["accuracy", "f1_score"]].plot(
        kind="bar",
        figsize=(9, 5),
        color=["#3182ce", "#38a169"],
        ylim=(0, 1.05),
    )
    plt.title("Model Accuracy and F1-score Comparison")
    plt.ylabel("Score")
    plt.xlabel("Model")
    plt.xticks(rotation=15, ha="right")
    plt.legend(["Accuracy", "F1-score"])
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "model_comparison.png", dpi=160)
    plt.close()

    report = classification_report(
        y_test,
        best_predictions,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )
    metadata = {
        "best_model": best_name,
        "metrics": results[best_name],
        "comparison": results,
        "classification_report": report,
        "labels": LABELS,
        "train_size": train_size,
        "test_size": int(len(y_test)),
        "confusion_matrix": matrix.tolist(),
    }
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def train() -> dict[str, Any]:
    """Train three classifiers with a leakage-safe TF-IDF train/test workflow."""
    data = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        data["review_text"],
        data["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=data["sentiment"],
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    models = build_models()
    results: dict[str, dict[str, float]] = {}
    predictions: dict[str, Any] = {}
    for name, model in models.items():
        model.fit(x_train_tfidf, y_train)
        predicted = model.predict(x_test_tfidf)
        predictions[name] = predicted
        results[name] = {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "precision": float(
                precision_score(y_test, predicted, pos_label="positive", zero_division=0)
            ),
            "recall": float(
                recall_score(y_test, predicted, pos_label="positive", zero_division=0)
            ),
            "f1_score": float(
                f1_score(y_test, predicted, pos_label="positive", zero_division=0)
            ),
        }
        print(f"\n{name}")
        print(classification_report(y_test, predicted, zero_division=0))

    best_name = max(results, key=lambda name: results[name]["f1_score"])
    best_model = models[best_name]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "sentiment_model.pkl")
    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.pkl")
    metadata = save_reports(
        results, best_name, y_test, len(y_train), predictions[best_name]
    )

    print("\nModel comparison:")
    for name, scores in results.items():
        print(
            f"{name}: accuracy={scores['accuracy']:.3f}, "
            f"precision={scores['precision']:.3f}, "
            f"recall={scores['recall']:.3f}, f1={scores['f1_score']:.3f}"
        )
    print(f"\nBest model by positive-class F1-score: {best_name}")
    print(f"Saved model and vectorizer in: {MODELS_DIR}")
    print(f"Saved evaluation reports in: {REPORTS_DIR}")
    return metadata


if __name__ == "__main__":
    try:
        train()
    except Exception as error:
        print(f"Model training failed: {error}", file=sys.stderr)
        raise
