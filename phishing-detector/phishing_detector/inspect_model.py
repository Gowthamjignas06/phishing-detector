"""
Model inspection utility for the hybrid phishing detection pipeline.

Usage:
    python -m phishing_detector.inspect_model \
        --model models/phishing_model.joblib
"""

import argparse
from pathlib import Path

import joblib


def describe_pipeline(model) -> None:
    """Print a human-readable summary of a fitted scikit-learn pipeline."""
    print(f"Object type : {type(model).__name__}")

    if not hasattr(model, "named_steps"):
        print("Not a scikit-learn Pipeline.")
        return

    print("\nPipeline steps:")
    for name, step in model.named_steps.items():
        print(f"  - {name}: {type(step).__name__}")

    clf = model.named_steps.get("classifier")
    if clf is not None:
        print(f"\nClassifier : {type(clf).__name__}")
        if hasattr(clf, "n_estimators"):
            print(f"  Trees     : {clf.n_estimators}")
        if hasattr(clf, "classes_"):
            print(f"  Classes   : {list(clf.classes_)}")

    features = model.named_steps.get("features")
    if features and hasattr(features, "transformer_list"):
        print("\nFeature branches:")
        for gname, trans in features.transformer_list:
            print(f"  - {gname}: {type(trans).__name__}")
            if gname == "text" and hasattr(trans, "named_steps"):
                tfidf = trans.named_steps.get("tfidf")
                if tfidf and hasattr(tfidf, "vocabulary_"):
                    v = tfidf.vocabulary_
                    preview = sorted(v.keys())[:20]
                    print(f"      vocab size : {len(v):,}")
                    print(f"      sample     : {', '.join(preview)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a serialized .joblib phishing detection model."
    )
    parser.add_argument(
        "--model",
        default="models/phishing_model.joblib",
        help="Path to the .joblib model file to inspect",
    )
    args = parser.parse_args()

    path = Path(args.model)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    describe_pipeline(joblib.load(path))


if __name__ == "__main__":
    main()
