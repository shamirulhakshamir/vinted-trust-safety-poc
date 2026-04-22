"""Tests for user_risk_scorer module."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.user_risk_scorer import (
    generate_synthetic_users,
    compute_risk_scores,
    assign_risk_tier,
    score_single_user,
    tier_distribution,
    RISK_TIERS,
)


class TestGenerateSyntheticUsers:
    def test_returns_correct_shapes(self):
        X, names = generate_synthetic_users(n_users=100)
        assert X.shape == (100, 10)
        assert len(names) == 10

    def test_feature_names(self):
        _, names = generate_synthetic_users(n_users=10)
        assert "account_age_days" in names
        assert "dispute_count" in names
        assert "avg_rating" in names

    def test_reproducible_with_seed(self):
        X1, _ = generate_synthetic_users(seed=77)
        X2, _ = generate_synthetic_users(seed=77)
        np.testing.assert_array_equal(X1, X2)


class TestComputeRiskScores:
    def test_scores_range(self):
        X, names = generate_synthetic_users(n_users=500)
        scores = compute_risk_scores(X, names)
        assert np.all(scores >= 0)
        assert np.all(scores <= 1)

    def test_scores_shape(self):
        X, names = generate_synthetic_users(n_users=200)
        scores = compute_risk_scores(X, names)
        assert scores.shape == (200,)

    def test_scores_vary(self):
        X, names = generate_synthetic_users(n_users=500)
        scores = compute_risk_scores(X, names)
        assert scores.std() > 0.01  # not all same value


class TestAssignRiskTier:
    def test_low_tier(self):
        assert assign_risk_tier(0.1) == "low"

    def test_medium_tier(self):
        assert assign_risk_tier(0.3) == "medium"

    def test_high_tier(self):
        assert assign_risk_tier(0.6) == "high"

    def test_critical_tier(self):
        assert assign_risk_tier(0.9) == "critical"

    def test_boundary_low_medium(self):
        assert assign_risk_tier(0.25) == "medium"

    def test_edge_case_one(self):
        # score == 1.0 falls through to critical
        assert assign_risk_tier(1.0) == "critical"


class TestScoreSingleUser:
    def test_returns_dict(self):
        result = score_single_user(
            account_age_days=500, total_transactions=100, total_sales=60,
            dispute_count=0, avg_response_time_hours=2, profile_completeness=0.9,
            verified_email=1, verified_phone=1, avg_rating=4.5, listing_removal_count=0,
        )
        assert "risk_score" in result
        assert "risk_tier" in result

    def test_score_range(self):
        result = score_single_user(
            account_age_days=500, total_transactions=100, total_sales=60,
            dispute_count=0, avg_response_time_hours=2, profile_completeness=0.9,
            verified_email=1, verified_phone=1, avg_rating=4.5, listing_removal_count=0,
        )
        assert 0 <= result["risk_score"] <= 1

    def test_risky_user_higher_score(self):
        safe = score_single_user(
            account_age_days=1000, total_transactions=200, total_sales=150,
            dispute_count=0, avg_response_time_hours=1, profile_completeness=1.0,
            verified_email=1, verified_phone=1, avg_rating=5.0, listing_removal_count=0,
        )
        risky = score_single_user(
            account_age_days=2, total_transactions=0, total_sales=0,
            dispute_count=10, avg_response_time_hours=60, profile_completeness=0.1,
            verified_email=0, verified_phone=0, avg_rating=1.5, listing_removal_count=8,
        )
        assert risky["risk_score"] > safe["risk_score"]

    def test_tier_is_valid(self):
        result = score_single_user(
            account_age_days=100, total_transactions=20, total_sales=10,
            dispute_count=2, avg_response_time_hours=10, profile_completeness=0.5,
            verified_email=1, verified_phone=0, avg_rating=3.5, listing_removal_count=1,
        )
        assert result["risk_tier"] in RISK_TIERS


class TestTierDistribution:
    def test_total_matches_input(self):
        X, names = generate_synthetic_users(n_users=300)
        scores = compute_risk_scores(X, names)
        dist = tier_distribution(scores)
        assert sum(dist.values()) == 300

    def test_all_tiers_present(self):
        X, names = generate_synthetic_users(n_users=1000)
        scores = compute_risk_scores(X, names)
        dist = tier_distribution(scores)
        for tier in RISK_TIERS:
            assert tier in dist
