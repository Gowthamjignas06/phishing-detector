# Data

Place your training CSV files here. The file must contain these four columns:

| Column    | Type   | Description                          |
|-----------|--------|--------------------------------------|
| `sender`  | string | The `From:` header value             |
| `subject` | string | The email subject line               |
| `body`    | string | The plain-text email body            |
| `label`   | int    | `0` = legitimate, `1` = phishing     |

## Recommended public datasets

- **Enron Email Dataset** (legitimate emails) — [CMU / Kaggle](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset)
- **SpamAssassin Public Corpus** — [Apache](https://spamassassin.apache.org/old/publiccorpus/)
- **PhishTank** — [phishtank.com](https://www.phishtank.com/developer_info.php)

`sample_emails.csv` is a tiny hand-crafted file for smoke-testing the pipeline only.
It is **not** suitable for training a production model.
