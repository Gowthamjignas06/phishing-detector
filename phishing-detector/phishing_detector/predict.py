"""
Single-email inference for the hybrid phishing detection model.

Usage:
    python -m phishing_detector.predict \
        --model models/phishing_model.joblib \
        --sender "noreply@secure-paypal-verify.com" \
        --subject "Urgent: Verify Your Account Now" \
        --body "Click http://bit.ly/2xDq9 to reset your password."
"""

import argparse

import joblib
import pandas as pd


def predict(
    model_path: str,
    sender: str,
    subject: str,
    body: str,
) -> tuple[int, float | None]:
    """
    Load a saved model and classify a single email.

    Args:
        model_path: Path to a serialized .joblib pipeline file.
        sender:     The From: header value.
        subject:    The email subject line.
        body:       The plain-text email body.

    Returns:
        (prediction, probability) where prediction is 0 (legitimate) or 1
        (phishing), and probability is the model's phishing confidence score
        in [0, 1] (None if the model does not support predict_proba).
    """
    model = joblib.load(model_path)
    email = pd.DataFrame([{
        "sender": sender,
        "subject": subject,
        "body": body,
    }])

    prediction = int(model.predict(email)[0])
    probability = None
    if hasattr(model, "predict_proba"):
        # predict_proba returns [P(legitimate), P(phishing)]
        probability = float(model.predict_proba(email)[0][1])

    return prediction, probability


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify a single email as phishing or legitimate."
    )
    parser.add_argument(
        "--model",
        default="models/phishing_model.joblib",
        help="Path to a saved .joblib model file",
    )
    parser.add_argument("--sender", required=True, help="From: header value")
    parser.add_argument("--subject", required=True, help="Email subject line")
    parser.add_argument("--body", required=True, help="Plain-text email body")
    args = parser.parse_args()

    prediction, probability = predict(
        args.model, args.sender, args.subject, args.body
    )

    label = "phishing" if prediction == 1 else "legitimate"
    print(f"Prediction : {label}")
    if probability is not None:
        print(f"Phishing probability : {probability:.3f}")


if __name__ == "__main__":
    main()
