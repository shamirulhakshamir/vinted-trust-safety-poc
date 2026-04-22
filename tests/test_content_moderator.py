"""Tests for content_moderator module."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.content_moderator import (
    generate_synthetic_listings,
    train_moderation_model,
    check_keyword_violations,
    score_listing,
    VIOLATION_TYPES,
    SUSPICIOUS_KEYWORDS,
)


class TestGenerateSyntheticListings:
    def test_returns_correct_shapes(self):
        X, y, vtypes, names = generate_synthetic_listings(n_listings=300)
        assert X.shape == (300, 10)
        assert y.shape == (300,)
        assert len(vtypes) == 300
        assert len(names) == 10

    def test_feature_names(self):
        _, _, _, names = generate_synthetic_listings(n_listings=10)
        assert "title_length" in names
        assert "keyword_hit_count" in names
        assert "price_eur" in names

    def test_violation_rate_approximate(self):
        _, y, _, _ = generate_synthetic_listings(n_listings=2000, violation_rate=0.15)
        actual_rate = y.mean()
        assert 0.10 < actual_rate < 0.20

    def test_violation_types_valid(self):
        _, _, vtypes, _ = generate_synthetic_listings(n_listings=500)
        for vt in vtypes:
            assert vt in VIOLATION_TYPES

    def test_reproducible_with_seed(self):
        X1, y1, _, _ = generate_synthetic_listings(seed=55)
        X2, y2, _, _ = generate_synthetic_listings(seed=55)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_binary_labels(self):
        _, y, _, _ = generate_synthetic_listings(n_listings=500)
        assert set(np.unique(y)).issubset({0, 1})


class TestTrainModerationModel:
    @pytest.fixture
    def trained(self):
        X, y, _, _ = generate_synthetic_listings(n_listings=1000)
        return train_moderation_model(X, y)

    def test_returns_model(self, trained):
        assert trained["model"] is not None

    def test_precision_reasonable(self, trained):
        assert trained["precision"] > 0.4

    def test_recall_reasonable(self, trained):
        assert trained["recall"] > 0.3

    def test_f1_reasonable(self, trained):
        assert trained["f1"] > 0.3

    def test_predictions_shape(self, trained):
        assert trained["y_pred"].shape == trained["y_test"].shape


class TestCheckKeywordViolations:
    def test_detects_counterfeit(self):
        matches = check_keyword_violations("This is an AAA replica bag")
        types = [m[0] for m in matches]
        assert "counterfeit" in types

    def test_detects_prohibited(self):
        matches = check_keyword_violations("Selling prescription medication")
        types = [m[0] for m in matches]
        assert "prohibited_item" in types

    def test_detects_spam(self):
        matches = check_keyword_violations("Contact me on whatsapp for details")
        types = [m[0] for m in matches]
        assert "spam" in types

    def test_clean_description(self):
        matches = check_keyword_violations("Vintage denim jacket, excellent condition, size M")
        assert len(matches) == 0

    def test_case_insensitive(self):
        matches = check_keyword_violations("REPLICA brand items WHATSAPP me")
        assert len(matches) >= 2

    def test_multiple_violations(self):
        matches = check_keyword_violations("AAA replica copy, dm me on telegram")
        assert len(matches) >= 3


class TestScoreListing:
    @pytest.fixture
    def model(self):
        X, y, _, _ = generate_synthetic_listings(n_listings=800)
        result = train_moderation_model(X, y)
        return result["model"]

    def test_returns_dict(self, model):
        score = score_listing(model, 40, 400, 5, 30, 1.0, 500, 0, 0, 0.05, 0)
        assert "violation_probability" in score
        assert "is_violation" in score
        assert "keyword_matches" in score

    def test_probability_range(self, model):
        score = score_listing(model, 40, 400, 5, 30, 1.0, 500, 0, 0, 0.05, 0)
        assert 0 <= score["violation_probability"] <= 1

    def test_suspicious_listing_higher_score(self, model):
        clean = score_listing(model, 45, 500, 6, 35, 1.0, 800, 0, 0, 0.03, 0)
        suspicious = score_listing(
            model, 10, 20, 0, 1, 0.02, 2, 6, 1, 0.8, 12,
            description_text="AAA replica copy whatsapp",
        )
        assert suspicious["violation_probability"] > clean["violation_probability"]

    def test_keyword_boost(self, model):
        without_kw = score_listing(model, 15, 30, 0, 2, 0.05, 5, 5, 1, 0.7, 8)
        with_kw = score_listing(
            model, 15, 30, 0, 2, 0.05, 5, 5, 1, 0.7, 8,
            description_text="replica copy 1:1",
        )
        assert with_kw["violation_probability"] >= without_kw["violation_probability"]
