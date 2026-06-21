"""
Unit tests for the phishing_detector feature extraction module.

Run with:
    pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest

from phishing_detector.features import (
    FREE_EMAIL_DOMAINS,
    SHORTENERS,
    SUSPICIOUS_WORDS,
    SenderDomainFeatureExtractor,
    TextSelector,
    UrlFeatureExtractor,
    ensure_dataframe,
    extract_urls,
    get_hostname,
    is_ip_address,
    normalize_url,
    sender_domain,
)


# ---------------------------------------------------------------------------
# Utility function tests
# ---------------------------------------------------------------------------

class TestEnsureDataframe:
    def test_passthrough_dataframe(self):
        df = pd.DataFrame({"a": [1, 2]})
        result = ensure_dataframe(df)
        pd.testing.assert_frame_equal(result, df)
        assert result is not df  # should be a copy

    def test_converts_dict_list(self):
        data = [{"a": 1}, {"a": 2}]
        result = ensure_dataframe(data)
        assert isinstance(result, pd.DataFrame)


class TestExtractUrls:
    def test_http_url(self):
        urls = extract_urls("Visit http://example.com for details.")
        assert "http://example.com" in urls

    def test_https_url(self):
        urls = extract_urls("Go to https://secure.example.com/login")
        assert len(urls) == 1

    def test_www_url(self):
        urls = extract_urls("See www.example.com for info.")
        assert any("www.example.com" in u for u in urls)

    def test_multiple_urls(self):
        text = "http://a.com and https://b.com"
        urls = extract_urls(text)
        assert len(urls) == 2

    def test_non_string_returns_empty(self):
        assert extract_urls(None) == []
        assert extract_urls(123) == []

    def test_no_urls(self):
        assert extract_urls("No links here.") == []


class TestNormalizeUrl:
    def test_www_gets_http(self):
        assert normalize_url("www.example.com") == "http://www.example.com"

    def test_http_unchanged(self):
        assert normalize_url("http://example.com") == "http://example.com"

    def test_https_unchanged(self):
        assert normalize_url("https://example.com") == "https://example.com"


class TestGetHostname:
    def test_simple_domain(self):
        assert get_hostname("https://example.com/path") == "example.com"

    def test_subdomain(self):
        assert get_hostname("http://sub.example.com") == "sub.example.com"

    def test_www_url(self):
        assert get_hostname("www.example.com") == "www.example.com"

    def test_uppercase_lowercased(self):
        assert get_hostname("https://EXAMPLE.COM") == "example.com"


class TestIsIpAddress:
    def test_ipv4(self):
        assert is_ip_address("192.168.1.1") is True

    def test_ipv6(self):
        assert is_ip_address("::1") is True

    def test_domain_not_ip(self):
        assert is_ip_address("example.com") is False

    def test_empty_string(self):
        assert is_ip_address("") is False


class TestSenderDomain:
    def test_simple_address(self):
        assert sender_domain("user@example.com") == "example.com"

    def test_display_name_format(self):
        assert sender_domain("Alice <alice@example.com>") == "example.com"

    def test_missing_at_sign(self):
        assert sender_domain("notanemail") == ""

    def test_empty_string(self):
        assert sender_domain("") == ""

    def test_none(self):
        assert sender_domain(None) == ""


# ---------------------------------------------------------------------------
# TextSelector tests
# ---------------------------------------------------------------------------

class TestTextSelector:
    def _make_df(self, subject, body):
        return pd.DataFrame([{"subject": subject, "body": body}])

    def test_concatenates_subject_and_body(self):
        df = self._make_df("Hello", "World")
        result = TextSelector().fit_transform(df)
        assert result[0] == "Hello World"

    def test_handles_missing_columns(self):
        df = pd.DataFrame([{"body": "only body"}])
        result = TextSelector().fit_transform(df)
        assert "only body" in result[0]

    def test_handles_nan(self):
        df = pd.DataFrame([{"subject": None, "body": "test"}])
        result = TextSelector().fit_transform(df)
        assert isinstance(result[0], str)

    def test_returns_numpy_array(self):
        df = self._make_df("subj", "body")
        result = TextSelector().fit_transform(df)
        assert hasattr(result, "shape")


# ---------------------------------------------------------------------------
# UrlFeatureExtractor tests
# ---------------------------------------------------------------------------

class TestUrlFeatureExtractor:
    def _extract(self, body):
        df = pd.DataFrame([{"body": body}])
        return UrlFeatureExtractor().fit_transform(df)[0]

    def test_no_urls_gives_zeros(self):
        features = self._extract("No links here.")
        assert features[0] == 0  # count

    def test_counts_urls(self):
        features = self._extract("See http://a.com and http://b.com")
        assert features[0] == 2  # count

    def test_detects_ip_address(self):
        features = self._extract("Visit http://192.168.1.1/login")
        ip_idx = 2
        assert features[ip_idx] == 1

    def test_detects_shortener(self):
        features = self._extract("Click http://bit.ly/abc123")
        shortener_idx = 3
        assert features[shortener_idx] == 1

    def test_detects_suspicious_words(self):
        features = self._extract("Go to https://example.com/login/verify")
        suspicious_idx = 4
        assert features[suspicious_idx] >= 1

    def test_https_counted(self):
        features = self._extract("Visit https://example.com")
        https_idx = 1
        assert features[https_idx] == 1

    def test_output_shape(self):
        df = pd.DataFrame([
            {"body": "http://example.com"},
            {"body": "no urls"},
        ])
        result = UrlFeatureExtractor().fit_transform(df)
        assert result.shape == (2, 11)


# ---------------------------------------------------------------------------
# SenderDomainFeatureExtractor tests
# ---------------------------------------------------------------------------

class TestSenderDomainFeatureExtractor:
    def _extract(self, sender, body):
        df = pd.DataFrame([{"sender": sender, "body": body}])
        return SenderDomainFeatureExtractor().fit_transform(df)[0]

    def test_missing_sender(self):
        features = self._extract("", "http://example.com")
        assert features[0] == 1  # sender_missing

    def test_free_domain_flagged(self):
        features = self._extract("user@gmail.com", "")
        free_idx = 5
        assert features[free_idx] == 1

    def test_legitimate_domain_not_free(self):
        features = self._extract("support@mybank.com", "")
        free_idx = 5
        assert features[free_idx] == 0

    def test_mismatch_detected(self):
        # Sender is paypal.com but links go to evil.com
        features = self._extract(
            "noreply@paypal.com",
            "Click http://evil.com/steal"
        )
        mismatch_idx = 7
        assert features[mismatch_idx] == 1

    def test_no_mismatch_when_domains_match(self):
        features = self._extract(
            "noreply@paypal.com",
            "Click https://www.paypal.com/secure"
        )
        mismatch_idx = 7
        assert features[mismatch_idx] == 0

    def test_output_shape(self):
        df = pd.DataFrame([
            {"sender": "a@example.com", "body": "http://example.com"},
            {"sender": "b@gmail.com", "body": "no urls"},
        ])
        result = SenderDomainFeatureExtractor().fit_transform(df)
        assert result.shape == (2, 8)

    def test_suspicious_word_in_domain(self):
        features = self._extract("noreply@login-secure-verify.com", "")
        suspicious_idx = 6
        assert features[suspicious_idx] == 1


# ---------------------------------------------------------------------------
# Integration: build_pipeline smoke test
# ---------------------------------------------------------------------------

class TestBuildPipeline:
    def test_pipeline_trains_and_predicts(self):
        """Smoke test: pipeline should fit and predict on tiny synthetic data."""
        from phishing_detector.train import build_pipeline

        data = pd.DataFrame([
            {
                "sender": "support@paypal.com",
                "subject": "Your account",
                "body": "Please log in at https://paypal.com.",
                "label": 0,
            },
            {
                "sender": "noreply@evil.com",
                "subject": "URGENT verify now",
                "body": "Click http://bit.ly/steal to verify your password.",
                "label": 1,
            },
        ] * 10)  # repeat to give the forest enough samples

        X = data[["sender", "subject", "body"]]
        y = data["label"]

        pipeline = build_pipeline()
        pipeline.fit(X, y)

        predictions = pipeline.predict(X)
        assert predictions.shape == (len(X),)
        assert set(predictions).issubset({0, 1})

        proba = pipeline.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
