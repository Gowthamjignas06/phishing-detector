# Hybrid Phishing Email Detector

[![CI](https://github.com/YOUR_USERNAME/phishing-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/phishing-detector/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-ready phishing email detection system that fuses three orthogonal signal families into a single 5,019-dimensional feature vector, classified by a class-balanced Random Forest. Achieves **F1 = 0.975** and **AUC = 0.994** on a balanced benchmark corpus of 11,403 emails — no GPU required.

Based on the paper:
> *Hybrid Phishing Email Detection Using Multi-Branch Feature Fusion and Random Forests*  
> T. Gowtham Jignas, Tanishka Agarwal, Shreeya Jagadish Kumar, Vishnupriya Anamalamudi  
> BMS College of Engineering, Bengaluru, India

---

## Architecture

```
Input email (sender · subject · body)
        │
        ├──── Text branch ──── TF-IDF vectorizer (5,000 n-gram features)
        │
        ├──── URL branch ───── URL extractor + StandardScaler (11 features)
        │
        └──── Sender branch ── Domain extractor + StandardScaler (8 features)
                │
                └──── FeatureUnion → 5,019-dim vector → Random Forest (200 trees)
                                                              │
                                                    prediction + probability
```

### Feature families

| Branch | Features | Key signals |
|--------|----------|-------------|
| **Text** | 5,000 TF-IDF n-grams (1–2) | "click here", "verify now", "urgent" |
| **URL** | 11 aggregate URL stats | raw-IP links, shorteners, suspicious keywords, subdomain stacking |
| **Sender** | 8 domain signals | free-provider abuse, lookalike domains, **cross-channel mismatch** |

The **cross-channel domain mismatch** feature — the most discriminative single non-text feature — fires when the sender's claimed domain does not appear in any URL in the email body.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/YOUR_USERNAME/phishing-detector.git
cd phishing-detector
pip install -e .
```

For development extras (tests, linter):

```bash
pip install -e ".[dev]"
```

### 2. Prepare your dataset

Your CSV must have these four columns:

| Column | Type | Description |
|--------|------|-------------|
| `sender` | string | `From:` header value |
| `subject` | string | Email subject line |
| `body` | string | Plain-text email body |
| `label` | int | `0` = legitimate, `1` = phishing |

See `data/README.md` for recommended public datasets.

### 3. Train

```bash
python -m phishing_detector.train \
    --data data/emails.csv \
    --model models/phishing_model.joblib \
    --test-size 0.25
```

### 4. Classify a single email

```bash
python -m phishing_detector.predict \
    --model models/phishing_model.joblib \
    --sender "noreply@secure-paypal-verify.com" \
    --subject "Urgent: Verify Your Account Now" \
    --body "Click http://bit.ly/2xDq9 to reset your password."
```

```
Prediction         : phishing
Phishing probability : 0.982
```

### 5. Inspect a saved model

```bash
python -m phishing_detector.inspect_model \
    --model models/phishing_model.joblib
```

---

## Python API

```python
import pandas as pd
from phishing_detector.train import build_pipeline

# Build and train
pipeline = build_pipeline()
pipeline.fit(X_train, y_train)   # X_train: DataFrame[sender, subject, body]

# Predict
predictions = pipeline.predict(X_test)           # array of 0/1
probabilities = pipeline.predict_proba(X_test)   # array of [P(legit), P(phish)]
```

```python
from phishing_detector.predict import predict

label, score = predict(
    model_path="models/phishing_model.joblib",
    sender="noreply@secure-paypal-verify.com",
    subject="Urgent: Verify Your Account Now",
    body="Click http://bit.ly/2xDq9 to reset.",
)
# label = 1, score = 0.982
```

---

## Experimental Results

Evaluated on a balanced corpus of 11,403 emails (Enron + SpamAssassin + PhishTank), 75/25 train/test split.

### Classification report

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| Legitimate | 0.97 | 0.98 | 0.975 | 1,428 |
| Phishing | 0.98 | 0.97 | 0.975 | 1,423 |
| **Macro avg** | **0.975** | **0.975** | **0.975** | **2,851** |

**AUC: 0.994**

### Comparison with single-branch baselines

| System | Precision | Recall | F1 | AUC |
|--------|-----------|--------|-----|-----|
| Text only | 0.951 | 0.948 | 0.950 | 0.981 |
| URL only | 0.893 | 0.879 | 0.886 | 0.943 |
| Sender only | 0.812 | 0.795 | 0.803 | 0.879 |
| **Hybrid (ours)** | **0.975** | **0.975** | **0.975** | **0.994** |

### Ablation study

| Configuration | F1 | ΔF1 |
|---|---|---|
| Full hybrid | 0.975 | — |
| Without text branch | 0.907 | −0.068 |
| Without URL branch | 0.962 | −0.013 |
| Without sender branch | 0.968 | −0.007 |

---

## Project Structure

```
phishing-detector/
├── phishing_detector/
│   ├── __init__.py          # Package exports
│   ├── features.py          # TextSelector, UrlFeatureExtractor, SenderDomainFeatureExtractor
│   ├── train.py             # build_pipeline(), train(), CLI entrypoint
│   ├── predict.py           # predict(), CLI entrypoint
│   └── inspect_model.py     # describe_pipeline(), CLI entrypoint
├── tests/
│   └── test_features.py     # Unit + integration tests
├── data/
│   ├── README.md            # Dataset instructions
│   └── sample_emails.csv    # Tiny smoke-test dataset
├── models/                  # Serialized .joblib artifacts (git-ignored)
├── .github/workflows/ci.yml # GitHub Actions CI (lint + test + smoke train)
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Running Tests

```bash
pytest tests/ -v
```

With coverage:

```bash
pytest tests/ --cov=phishing_detector --cov-report=html
```

---

## Deployment Notes

- **Inference latency:** ~2–5 ms per email on commodity CPU hardware.
- **No GPU required.**
- **Memory:** the serialized model (~50–200 MB depending on forest depth) is loaded once at startup.
- **Threshold tuning:** use `predict_proba` output and adjust the classification threshold independently of retraining. Higher threshold → fewer false positives; lower threshold → fewer false negatives.

---

## Limitations & Future Work

- **Vocabulary staleness:** the TF-IDF vocabulary is fixed at training time; periodic retraining is needed as phishing language evolves.
- **No live DNS/WHOIS:** sender features are computed purely from email content, without live lookups.
- **English only:** stop-word list and suspicious-word set are English-specific.
- **No attachment analysis:** malicious attachments are not processed.
- **Adversarial robustness:** white-box attackers with knowledge of the feature set may craft evasion examples.

---

## License

MIT — see [LICENSE](LICENSE).
