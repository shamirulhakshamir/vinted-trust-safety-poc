"""
Content Moderation Module
Listing content analysis system that detects policy-violating marketplace listings
using text-based feature extraction and rule-augmented ML classification.
Uses synthetic marketplace listing data for demonstration.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score


# Violation categories
VIOLATION_TYPES = ["counterfeit", "prohibited_item", "misleading_price", "spam", "clean"]

# Keyword patterns associated with violations (simplified for demonstration)
SUSPICIOUS_KEYWORDS = {
    "counterfeit": ["replica", "inspired", "aaa", "1:1", "mirror", "copy"],
    "prohibited_item": ["weapon", "drug", "medication", "prescription", "tobacco"],
    "misleading_price": ["free", "giveaway", "test listing", "placeholder", "ignore"],
    "spam": ["whatsapp", "telegram", "external", "dm me", "contact outside"],
}


def generate_synthetic_listings(n_listings: int = 2000, violation_rate: float = 0.15, seed: int = 42) -> tuple:
    """
    Generate synthetic marketplace listing data for content moderation.

    Features:
        - title_length: number of chars in title (5-100)
        - description_length: number of chars in description (10-3000)
        - num_photos: photos in listing (0-10)
        - price_eur: listing price (0.5-1000)
        - price_vs_category_median: ratio to category median price (0.01-10)
        - seller_account_age_days: seller account age (1-2000)
        - keyword_hit_count: number of suspicious keyword matches (0-10)
        - has_external_link: whether description contains external URL (0/1)
        - caps_ratio: fraction of uppercase chars in title (0-1)
        - repeat_listing_count: how many times similar listing posted (0-20)

    Target:
        - is_violation: 1 if policy violation, 0 if clean
        - violation_type: string label for violation category
    """
    rng = np.random.RandomState(seed)

    n_clean = int(n_listings * (1 - violation_rate))
    n_violation = n_listings - n_clean

    # Clean listings
    clean_title_len = rng.normal(40, 15, n_clean).clip(10, 100)
    clean_desc_len = rng.normal(400, 200, n_clean).clip(50, 3000)
    clean_photos = rng.poisson(4, n_clean).clip(1, 10)
    clean_price = rng.lognormal(3.0, 0.8, n_clean).clip(1, 1000)
    clean_price_ratio = rng.normal(1.0, 0.3, n_clean).clip(0.3, 3.0)
    clean_age = rng.uniform(30, 2000, n_clean)
    clean_keywords = rng.poisson(0.1, n_clean).clip(0, 2)
    clean_external = rng.binomial(1, 0.02, n_clean)
    clean_caps = rng.beta(2, 20, n_clean)
    clean_repeat = rng.poisson(0.3, n_clean).clip(0, 3)

    # Violation listings -- distinct patterns
    viol_title_len = rng.normal(20, 10, n_violation).clip(5, 60)
    viol_desc_len = rng.normal(80, 50, n_violation).clip(10, 300)
    viol_photos = rng.poisson(1, n_violation).clip(0, 3)
    viol_price = rng.choice([rng.uniform(0.5, 5, 1)[0], rng.uniform(300, 1000, 1)[0]], size=n_violation)
    viol_price_ratio = rng.choice(
        [rng.uniform(0.01, 0.2, 1)[0], rng.uniform(3.0, 10.0, 1)[0]], size=n_violation
    )
    viol_age = rng.uniform(1, 30, n_violation)
    viol_keywords = rng.poisson(4, n_violation).clip(2, 10)
    viol_external = rng.binomial(1, 0.4, n_violation)
    viol_caps = rng.beta(8, 5, n_violation)
    viol_repeat = rng.poisson(5, n_violation).clip(2, 20)

    X_clean = np.column_stack([
        clean_title_len, clean_desc_len, clean_photos, clean_price,
        clean_price_ratio, clean_age, clean_keywords, clean_external,
        clean_caps, clean_repeat,
    ])
    X_viol = np.column_stack([
        viol_title_len, viol_desc_len, viol_photos, viol_price,
        viol_price_ratio, viol_age, viol_keywords, viol_external,
        viol_caps, viol_repeat,
    ])

    X = np.vstack([X_clean, X_viol])
    y = np.array([0] * n_clean + [1] * n_violation)

    # Assign violation types to violations
    violation_types = ["clean"] * n_clean
    viol_categories = rng.choice(
        ["counterfeit", "prohibited_item", "misleading_price", "spam"],
        size=n_violation,
    ).tolist()
    violation_types.extend(viol_categories)

    # Shuffle
    idx = rng.permutation(n_listings)
    X = X[idx]
    y = y[idx]
    violation_types = [violation_types[i] for i in idx]

    feature_names = [
        "title_length", "description_length", "num_photos", "price_eur",
        "price_vs_category_median", "seller_account_age_days", "keyword_hit_count",
        "has_external_link", "caps_ratio", "repeat_listing_count",
    ]

    return X, y, violation_types, feature_names


def train_moderation_model(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42
) -> dict:
    """
    Train a RandomForestClassifier on listing data.

    Returns dict with: model, metrics (precision, recall, f1), splits.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=6,
        random_state=seed,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    return {
        "model": model,
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
    }


def check_keyword_violations(description: str) -> list:
    """
    Scan a listing description for suspicious keyword matches.

    Returns list of (violation_type, matched_keyword) tuples.
    """
    description_lower = description.lower()
    matches = []
    for viol_type, keywords in SUSPICIOUS_KEYWORDS.items():
        for kw in keywords:
            if kw in description_lower:
                matches.append((viol_type, kw))
    return matches


def score_listing(model, title_length, description_length, num_photos, price_eur,
                  price_vs_category_median, seller_account_age_days, keyword_hit_count,
                  has_external_link, caps_ratio, repeat_listing_count,
                  description_text: str = "") -> dict:
    """
    Score a single listing for policy violation.

    Returns dict with violation_probability, is_violation, keyword_matches.
    """
    X = np.array([[
        title_length, description_length, num_photos, price_eur,
        price_vs_category_median, seller_account_age_days, keyword_hit_count,
        has_external_link, caps_ratio, repeat_listing_count,
    ]])

    proba = float(model.predict_proba(X)[0, 1])
    keyword_matches = check_keyword_violations(description_text) if description_text else []

    # Boost probability if keyword violations found
    if keyword_matches:
        proba = min(1.0, proba + 0.2 * len(keyword_matches))

    return {
        "violation_probability": proba,
        "is_violation": proba >= 0.5,
        "keyword_matches": keyword_matches,
    }


if __name__ == "__main__":
    X, y, violation_types, feature_names = generate_synthetic_listings()
    result = train_moderation_model(X, y)
    print(f"Content Moderator -- Precision: {result['precision']:.3f}, "
          f"Recall: {result['recall']:.3f}, F1: {result['f1']:.3f}")

    # Example: suspicious listing
    score = score_listing(
        result["model"],
        title_length=15, description_length=30, num_photos=0,
        price_eur=2.0, price_vs_category_median=0.05,
        seller_account_age_days=3, keyword_hit_count=5,
        has_external_link=1, caps_ratio=0.8, repeat_listing_count=10,
        description_text="AAA replica brand 1:1 copy, DM me on whatsapp",
    )
    print(f"\nSuspicious listing score: {score}")

    # Example: clean listing
    score_clean = score_listing(
        result["model"],
        title_length=45, description_length=400, num_photos=5,
        price_eur=35.0, price_vs_category_median=1.1,
        seller_account_age_days=500, keyword_hit_count=0,
        has_external_link=0, caps_ratio=0.05, repeat_listing_count=0,
        description_text="Vintage denim jacket, worn twice, excellent condition",
    )
    print(f"Clean listing score: {score_clean}")
