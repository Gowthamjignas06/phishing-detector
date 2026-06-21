"""
Training script for the hybrid phishing detection pipeline.

Usage:
    python -m phishing_detector.train \
        --data data/emails.csv \
        --model models/phishing_model.joblib \
        --test-size 0.25
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .features import (
    SenderDomainFeatureExtractor,
    TextSelector,
    UrlFeatureExtractor,
)

REQUIRED_COLUMNS = {"sender", "subject", "body", "label"}


def build_pipeline() -> Pipeline:
    """
    Assemble the three-branch hybrid feature pipeline.

    Returns a scikit-learn Pipeline that accepts a DataFrame with columns
    [sender, subject, body] and outputs a binary prediction (0=legitimate,
    1=phishing).
    """
    text_pipeline = Pipeline(steps=[
        ("selector", TextSelector()),
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000,
        )),
    ])

    url_pipeline = Pipeline(steps=[
        ("extractor", UrlFeatureExtractor()),
        ("scale", StandardScaler()),
    ])

    sender_pipeline = Pipeline(steps=[
        ("extractor", SenderDomainFeatureExtractor()),
        ("scale", StandardScaler()),
    ])

    hybrid_features = FeatureUnion(transformer_list=[
        ("text", text_pipeline),
        ("url", url_pipeline),
        ("sender_domain", sender_pipeline),
    ])

    return Pipeline(steps=[
        ("features", hybrid_features),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        )),
    ])


def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the email CSV dataset."""
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    return df


def train(data_path: str, model_path: str, test_size: float = 0.25) -> None:
    """
    Full training workflow: load → split → fit → evaluate → serialize.

    Args:
        data_path:  Path to CSV with columns [sender, subject, body, label].
        model_path: Destination path for the serialized .joblib model.
        test_size:  Fraction of data held out for evaluation (default 0.25).
    """
    print(f"Loading dataset from {data_path}...")
    df = load_dataset(data_path)
    print(f"  {len(df):,} emails loaded.")

    X = df[["sender", "subject", "body"]]
    y = df["label"].astype(int)

    stratify = (
        y
        if y.nunique() > 1 and y.value_counts().min() >= 2
        else None
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    print("\nBuilding and fitting pipeline...")
    model = build_pipeline()
    model.fit(X_train, y_train)

    print("\n--- Classification Report ---")
    predictions = model.predict(X_test)
    print(
        classification_report(
            y_test, predictions, target_names=["legitimate", "phishing"]
        )
    )
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the hybrid phishing detection model."
    )
    parser.add_argument(
        "--data",
        default="data/emails.csv",
        help="Path to the training CSV file (default: data/emails.csv)",
    )
    parser.add_argument(
        "--model",
        default="models/phishing_model.joblib",
        help="Output path for the serialized model (default: models/phishing_model.joblib)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Fraction of data to use for testing (default: 0.25)",
    )
    args = parser.parse_args()
    train(args.data, args.model, args.test_size)


if __name__ == "__main__":
    main()
