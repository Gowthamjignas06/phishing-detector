"""
Feature extraction transformers for hybrid phishing email detection.

Three orthogonal signal families:
  1. TF-IDF weighted n-gram features from subject + body text
  2. Eleven handcrafted URL structural features
  3. Eight sender-domain features including cross-channel mismatch
"""

import ipaddress
import re
from dataclasses import dataclass
from email.utils import parseaddr
from urllib.parse import urlparse

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

URL_PATTERN = re.compile(
    r"https?://[^\s<>\"]+|www\.[^\s<>\"]+", re.IGNORECASE
)

SUSPICIOUS_WORDS = {
    "account", "alert", "bank", "billing", "confirm", "expire",
    "gift", "login", "password", "payment", "prize", "reset",
    "restore", "secure", "suspend", "urgent", "verify",
    "wallet", "winner",
}

SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly",
    "is.gd", "buff.ly", "cutt.ly", "rebrand.ly",
}

FREE_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com",
    "aol.com", "icloud.com", "proton.me", "protonmail.com",
}


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def ensure_dataframe(x) -> pd.DataFrame:
    """Coerce input to a DataFrame (handles both DataFrame and numpy array)."""
    if isinstance(x, pd.DataFrame):
        return x.copy()
    return pd.DataFrame(x)


def extract_urls(text: str) -> list:
    """Return all HTTP/HTTPS/www URLs found in *text*."""
    if not isinstance(text, str):
        return []
    return URL_PATTERN.findall(text)


def normalize_url(url: str) -> str:
    """Prepend http:// to bare www. URLs so urlparse works correctly."""
    if url.lower().startswith("www."):
        return f"http://{url}"
    return url


def get_hostname(url: str) -> str:
    """Extract and lowercase the hostname from a URL string."""
    parsed = urlparse(normalize_url(url))
    return (parsed.hostname or "").lower()


def is_ip_address(hostname: str) -> bool:
    """Return True if *hostname* is a raw IPv4 or IPv6 address."""
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def sender_domain(sender: str) -> str:
    """Parse the From: header value and return the sender's domain."""
    _, address = parseaddr(sender or "")
    if "@" not in address:
        return ""
    return address.rsplit("@", 1)[1].lower()


# ---------------------------------------------------------------------------
# URL statistics dataclass
# ---------------------------------------------------------------------------

@dataclass
class UrlStats:
    """Aggregate URL-level statistics for a single email body."""
    count: int = 0
    https_count: int = 0
    ip_count: int = 0
    shortener_count: int = 0
    suspicious_word_count: int = 0
    max_length: int = 0
    avg_length: float = 0.0
    max_dots: int = 0
    max_hyphens: int = 0
    max_digits: int = 0
    max_special_chars: int = 0


# ---------------------------------------------------------------------------
# Transformers
# ---------------------------------------------------------------------------

class TextSelector(BaseEstimator, TransformerMixin):
    """Concatenate subject and body columns into a single text string."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = ensure_dataframe(X)
        subject = df.get("subject", "").fillna("").astype(str)
        body = df.get("body", "").fillna("").astype(str)
        return (subject + " " + body).to_numpy()


class UrlFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract eleven numeric URL signals from the email body."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = ensure_dataframe(X)
        body = df.get("body", "").fillna("").astype(str)
        rows = [self._features_for_text(t) for t in body]
        return pd.DataFrame(rows).to_numpy()

    def _features_for_text(self, text: str) -> dict:
        urls = extract_urls(text)
        stats = UrlStats(count=len(urls))
        if not urls:
            return vars(stats)

        lengths = []
        for raw_url in urls:
            url = normalize_url(raw_url)
            parsed = urlparse(url)
            hostname = (parsed.hostname or "").lower()
            lowered = url.lower()
            lengths.append(len(url))

            stats.https_count += int(parsed.scheme == "https")
            stats.ip_count += int(is_ip_address(hostname))
            stats.shortener_count += int(hostname in SHORTENERS)
            stats.suspicious_word_count += sum(
                w in lowered for w in SUSPICIOUS_WORDS
            )
            stats.max_dots = max(stats.max_dots, url.count("."))
            stats.max_hyphens = max(stats.max_hyphens, url.count("-"))
            stats.max_digits = max(
                stats.max_digits, sum(c.isdigit() for c in url)
            )
            stats.max_special_chars = max(
                stats.max_special_chars,
                sum(not c.isalnum() for c in url),
            )

        stats.max_length = max(lengths)
        stats.avg_length = sum(lengths) / len(lengths)
        return vars(stats)


class SenderDomainFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract eight sender/domain signals including cross-channel mismatch."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = ensure_dataframe(X)
        senders = df.get("sender", "").fillna("").astype(str)
        bodies = df.get("body", "").fillna("").astype(str)
        rows = [
            self._features_for_email(s, b)
            for s, b in zip(senders, bodies)
        ]
        return pd.DataFrame(rows).to_numpy()

    def _features_for_email(self, sender: str, body: str) -> dict:
        domain = sender_domain(sender)
        urls = extract_urls(body)
        url_domains = {get_hostname(u) for u in urls}

        return {
            "sender_missing": int(not domain),
            "sender_domain_length": len(domain),
            "sender_domain_dots": domain.count("."),
            "sender_domain_hyphens": domain.count("-"),
            "sender_domain_digits": sum(c.isdigit() for c in domain),
            "sender_uses_free_domain": int(domain in FREE_EMAIL_DOMAINS),
            "sender_has_suspicious_word": int(
                any(w in domain for w in SUSPICIOUS_WORDS)
            ),
            # Cross-channel mismatch: sender domain absent from all link domains
            "sender_url_domain_mismatch": int(
                bool(domain and url_domains)
                and all(not d.endswith(domain) for d in url_domains)
            ),
        }
