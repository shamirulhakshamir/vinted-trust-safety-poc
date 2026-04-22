"""Tests for fraud_classifier module."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.fraud_classifier import (
    generate_synthetic_data,
    train_fraud_model,
    score_transaction,
    get_feature_importance,
)


class TestGenerateSyntheticData:
    def test_returns_correct_shapes(self):
        X, y, names = generate_synthetic_data(n_samples=200)
        assert X.shape == (200, 8)
        assert y.shape == (200,)
        assert len(names) == 8

    def test_feature_names(self):
        _, _, names = generate_synthetic_data(n_samples=10)
        assert "transaction_amount" in names
        assert "num_disputes" in names
        assert "account_age_days" in names

    def test_fraud_rate_approximate(self):
        _, y, _ = generate_synthetic_data(n_samples=1000, fraud_rate=0.1)
        actual_rate = y.mean()
        assert 0.05 < actual_rate < 0.15

    def test_reproducible_with_seed(self):
        X1, y1, _ = generate_synthetic_data(seed=99)
        X2, y2, _ = generate_synthetic_data(seed=99)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_binary_labels(self):
        _, y, _ = generate_synthetic_data(n_samples=500)
        assert set(np.unique(y)).issubset({0, 1})


class TestTrainFraudModel:
    @pytest.fixture
    def trained(self):
        X, y, _ = generate_synthetic_data(n_samples=800)
        return train_fraud_model(X, y)

    def test_returns_model(self, trained):
        assert trained["model"] is not None

    def test_precision_reasonable(self, trained):
        assert trained["precision"] > 0.5

    def test_recall_reasonable(self, trained):
        assert trained["recall"] > 0.3

    def test_auc_reasonable(self, trained):
        assert trained["auc"] > 0.7

    def test_predictions_shape(self, trained):
        assert trained["y_pred"].shape == trained["y_test"].shape

    def test_probabilities_range(self, trained):
        assert np.all(trained["y_proba"] >= 0)
        assert np.all(trained["y_proba"] <= 1)


class TestScoreTransaction:
    @pytest.fixture
    def model(self):
        X, y, _ = generate_synthetic_data(n_samples=500)
        result = train_fraud_model(X, y)
        return result["model"]

    def test_returns_dict(self, model):
        score = score_transaction(model, 100, 200, 10, 1.0, 4, 500, 3, 0)
        assert "fraud_probability" in score
        assert "is_fraud" in score

    def test_probability_range(self, model):
        score = score_transaction(model, 100, 200, 10, 1.0, 4, 500, 3, 0)
        assert 0 <= score["fraud_probability"] <= 1

    def test_suspicious_transaction_higher_score(self, model):
        legit = score_transaction(model, 30, 500, 50, 1.0, 5, 600, 2, 0)
        suspicious = score_transaction(model, 400, 3, 0, 0.2, 0, 30, 50, 5)
        assert suspicious["fraud_probability"] > legit["fraud_probability"]


class TestFeatureImportance:
    def test_returns_sorted_list(self):
        X, y, names = generate_synthetic_data(n_samples=500)
        result = train_fraud_model(X, y)
        importances = get_feature_importance(result["model"], names)
        assert len(importances) == 8
        # Check sorted descending
        values = [imp for _, imp in importances]
        assert values == sorted(values, reverse=True)

    def test_importances_sum_to_one(self):
        X, y, names = generate_synthetic_data(n_samples=500)
        result = train_fraud_model(X, y)
        importances = get_feature_importance(result["model"], names)
        total = sum(imp for _, imp in importances)
        assert abs(total - 1.0) < 0.01
