"""Hybrid phishing email detection package."""

from .features import (
    TextSelector,
    UrlFeatureExtractor,
    SenderDomainFeatureExtractor,
)

__version__ = "1.0.0"
__all__ = [
    "TextSelector",
    "UrlFeatureExtractor",
    "SenderDomainFeatureExtractor",
]
