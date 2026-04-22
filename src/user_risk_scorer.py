"""
User Risk Scoring Module
Composite risk scoring system that combines account signals, transaction history,
and behavioral patterns into a trust score with risk-tier segmentation.
Uses synthetic marketplace user data for demonstration.
"""

import numpy as np
from sklearn.preprocessing import MinMaxScaler


def generate_synthetic_users(n_users: int = 1000, seed: int = 42) -> tuple:
    """
    Generate synthetic marketplace user profiles for risk scoring.

    Features:
        - account_age_days: days since registration (1-2000)
        - total_transactions: lifetime transactions (0-500)
        - total_sales: lifetime successful sales (0-300)
        - dispute_count: number of disputes filed against user (0-20)
        - avg_response_time_hours: average response time (0.1-72)
        - profile_completeness: fraction of profile filled (0-1)
        - verified_email: 1 if email verified, 0 otherwise
        - verified_phone: 1 if phone verified, 0 otherwise
        - avg_rating: average buyer/seller rating (1-5)
        - listing_removal_count: listings removed for violations (0-10)

    Returns:
        X: feature matrix (n_users, 10)
        feature_names: list of feature names
    """
    rng = np.random.RandomState(seed)

    account_age = rng.uniform(1, 2000, n_users)
    total_transactions = rng.poisson(50, n_users).clip(0, 500)
    total_sales = (total_transactions * rng.uniform(0.3, 0.8, n_users)).astype(int).clip(0, 300)
    dispute_count = rng.poisson(1, n_users).clip(0, 20)
    avg_response_time = rng.exponential(5, n_users).clip(0.1, 72)
    profile_completeness = rng.beta(5, 2, n_users)
    verified_email = rng.binomial(1, 0.85, n_users)
    verified_phone = rng.binomial(1, 0.6, n_users)
    avg_rating = rng.normal(4.0, 0.7, n_users).clip(1, 5)
    listing_removal_count = rng.poisson(0.5, n_users).clip(0, 10)

    X = np.column_stack([
        account_age, total_transactions, total_sales, dispute_count,
        avg_response_time, profile_completeness, verified_email,
        verified_phone, avg_rating, listing_removal_count,
    ])

    feature_names = [
        "account_age_days", "total_transactions", "total_sales",
        "dispute_count", "avg_response_time_hours", "profile_completeness",
        "verified_email", "verified_phone", "avg_rating", "listing_removal_count",
    ]

    return X, feature_names


# Default weights for risk signal components (higher = riskier)
DEFAULT_WEIGHTS = {
    "account_age_days": -0.10,          # older accounts = lower risk
    "total_transactions": -0.08,         # more transactions = lower risk
    "total_sales": -0.08,               # more sales = lower risk
    "dispute_count": 0.25,              # more disputes = higher risk
    "avg_response_time_hours": 0.10,    # slow response = higher risk
    "profile_completeness": -0.10,       # complete profile = lower risk
    "verified_email": -0.07,            # verified = lower risk
    "verified_phone": -0.07,            # verified = lower risk
    "avg_rating": -0.10,               # higher rating = lower risk
    "listing_removal_count": 0.20,      # more removals = higher risk
}

RISK_TIERS = {
    "low": (0.0, 0.25),
    "medium": (0.25, 0.50),
    "high": (0.50, 0.75),
    "critical": (0.75, 1.0),
}


def compute_risk_scores(
    X: np.ndarray,
    feature_names: list,
    weights: dict = None,
) -> np.ndarray:
    """
    Compute composite risk scores for users.

    Each feature is min-max normalized to [0, 1], then weighted and summed.
    Final scores are clipped to [0, 1].

    Returns array of risk scores (n_users,).
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    weight_vector = np.array([weights[name] for name in feature_names])
    raw_scores = X_scaled @ weight_vector

    # Normalize raw scores to [0, 1]
    score_min, score_max = raw_scores.min(), raw_scores.max()
    if score_max - score_min > 0:
        scores = (raw_scores - score_min) / (score_max - score_min)
    else:
        scores = np.zeros_like(raw_scores)

    return scores.clip(0, 1)


def assign_risk_tier(score: float, tiers: dict = None) -> str:
    """
    Assign a risk tier label based on a single risk score.

    Returns one of: 'low', 'medium', 'high', 'critical'.
    """
    if tiers is None:
        tiers = RISK_TIERS

    for tier_name, (low, high) in tiers.items():
        if low <= score < high:
            return tier_name
    return "critical"  # score == 1.0 edge case


def score_single_user(
    account_age_days, total_transactions, total_sales, dispute_count,
    avg_response_time_hours, profile_completeness, verified_email,
    verified_phone, avg_rating, listing_removal_count,
    weights: dict = None,
) -> dict:
    """
    Score a single user and return risk score + tier.

    Returns dict with risk_score, risk_tier.
    """
    feature_names = list(DEFAULT_WEIGHTS.keys())
    X = np.array([[
        account_age_days, total_transactions, total_sales, dispute_count,
        avg_response_time_hours, profile_completeness, verified_email,
        verified_phone, avg_rating, listing_removal_count,
    ]])

    # For a single user we use a simplified scoring approach
    if weights is None:
        weights = DEFAULT_WEIGHTS

    # Normalize using reasonable bounds
    bounds = {
        "account_age_days": (1, 2000),
        "total_transactions": (0, 500),
        "total_sales": (0, 300),
        "dispute_count": (0, 20),
        "avg_response_time_hours": (0.1, 72),
        "profile_completeness": (0, 1),
        "verified_email": (0, 1),
        "verified_phone": (0, 1),
        "avg_rating": (1, 5),
        "listing_removal_count": (0, 10),
    }

    values = X[0]
    normalized = []
    for i, name in enumerate(feature_names):
        lo, hi = bounds[name]
        if hi - lo > 0:
            normalized.append((values[i] - lo) / (hi - lo))
        else:
            normalized.append(0.0)

    normalized = np.array(normalized).clip(0, 1)
    weight_vector = np.array([weights[name] for name in feature_names])
    raw_score = float(normalized @ weight_vector)

    # Map to [0, 1] using sigmoid-like scaling
    risk_score = 1 / (1 + np.exp(-10 * raw_score))
    risk_score = float(np.clip(risk_score, 0, 1))

    return {
        "risk_score": risk_score,
        "risk_tier": assign_risk_tier(risk_score),
    }


def tier_distribution(scores: np.ndarray) -> dict:
    """
    Compute the distribution of users across risk tiers.

    Returns dict mapping tier name to count.
    """
    tiers = {name: 0 for name in RISK_TIERS}
    for score in scores:
        tier = assign_risk_tier(score)
        tiers[tier] += 1
    return tiers


if __name__ == "__main__":
    X, feature_names = generate_synthetic_users()
    scores = compute_risk_scores(X, feature_names)
    dist = tier_distribution(scores)

    print("User Risk Scorer -- Tier Distribution:")
    for tier, count in dist.items():
        print(f"  {tier}: {count} users ({count / len(scores) * 100:.1f}%)")

    # Example single user scoring
    result = score_single_user(
        account_age_days=5, total_transactions=0, total_sales=0,
        dispute_count=3, avg_response_time_hours=48, profile_completeness=0.2,
        verified_email=0, verified_phone=0, avg_rating=2.0, listing_removal_count=4,
    )
    print(f"\nHigh-risk user example: {result}")
