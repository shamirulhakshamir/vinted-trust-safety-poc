"""
Marketplace Fraud Classifier Module
Gradient-boosted classifier detecting fraudulent transactions from behavioral
and transactional features. Uses synthetic marketplace data for demonstration.
"""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


def generate_synthetic_data(n_samples: int = 3000, fraud_rate: float = 0.08, seed: int = 42) -> tuple:
    """
    Generate synthetic marketplace transaction data for fraud detection.

    Features:
        - transaction_amount: listing price in EUR (1-500)
        - account_age_days: seller account age (1-1000)
        - num_previous_sales: seller history (0-200)
        - price_vs_category_avg: ratio of price to category average (0.1-5.0)
        - num_photos: listing photo count (0-10)
        - description_length: listing description char count (10-2000)
        - response_time_hours: seller avg response time (0.1-72)
        - num_disputes: seller dispute count (0-10)

    Target:
        - is_fraud: 1 if fraudulent, 0 if legitimate
    """
    rng = np.random.RandomState(seed)

    n_legit = int(n_samples * (1 - fraud_rate))
    n_fraud = n_samples - n_legit

    # Legitimate transactions
    legit_amount = rng.lognormal(3.5, 0.8, n_legit).clip(1, 500)
    legit_age = rng.uniform(30, 1000, n_legit)
    legit_sales = rng.poisson(25, n_legit).clip(0, 200)
    legit_price_ratio = rng.normal(1.0, 0.3, n_legit).clip(0.3, 2.5)
    legit_photos = rng.poisson(4, n_legit).clip(1, 10)
    legit_desc = rng.normal(500, 200, n_legit).clip(50, 2000)
    legit_response = rng.exponential(4, n_legit).clip(0.1, 48)
    legit_disputes = rng.poisson(0.3, n_legit).clip(0, 5)

    # Fraudulent transactions -- distinct patterns
    fraud_amount = rng.lognormal(4.5, 1.0, n_fraud).clip(50, 500)
    fraud_age = rng.uniform(1, 60, n_fraud)
    fraud_sales = rng.poisson(2, n_fraud).clip(0, 10)
    fraud_price_ratio = rng.uniform(0.1, 0.5, n_fraud)
    fraud_photos = rng.poisson(1, n_fraud).clip(0, 3)
    fraud_desc = rng.normal(100, 50, n_fraud).clip(10, 300)
    fraud_response = rng.exponential(20, n_fraud).clip(5, 72)
    fraud_disputes = rng.poisson(3, n_fraud).clip(1, 10)

    X_legit = np.column_stack([
        legit_amount, legit_age, legit_sales, legit_price_ratio,
        legit_photos, legit_desc, legit_response, legit_disputes,
    ])
    X_fraud = np.column_stack([
        fraud_amount, fraud_age, fraud_sales, fraud_price_ratio,
        fraud_photos, fraud_desc, fraud_response, fraud_disputes,
    ])

    X = np.vstack([X_legit, X_fraud])
    y = np.array([0] * n_legit + [1] * n_fraud)

    # Shuffle
    idx = rng.permutation(n_samples)
    X = X[idx]
    y = y[idx]

    feature_names = [
        "transaction_amount", "account_age_days", "num_previous_sales",
        "price_vs_category_avg", "num_photos", "description_length",
        "response_time_hours", "num_disputes",
    ]

    return X, y, feature_names


def train_fraud_model(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42
) -> dict:
    """
    Train a GradientBoostingClassifier on transaction data.

    Returns dict with: model, metrics (precision, recall, f1, auc), splits.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    model = GradientBoostingClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.1,
        random_state=seed,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "model": model,
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_proba),
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def score_transaction(model, transaction_amount, account_age_days, num_previous_sales,
                      price_vs_category_avg, num_photos, description_length,
                      response_time_hours, num_disputes) -> dict:
    """
    Score a single transaction for fraud probability.

    Returns dict with fraud_probability and is_fraud (threshold=0.5).
    """
    X = np.array([[
        transaction_amount, account_age_days, num_previous_sales,
        price_vs_category_avg, num_photos, description_length,
        response_time_hours, num_disputes,
    ]])
    proba = float(model.predict_proba(X)[0, 1])
    return {
        "fraud_probability": proba,
        "is_fraud": proba >= 0.5,
    }


def get_feature_importance(model, feature_names: list) -> list:
    """
    Return feature importances sorted descending.

    Returns list of (feature_name, importance) tuples.
    """
    importances = model.feature_importances_
    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    return pairs


if __name__ == "__main__":
    X, y, feature_names = generate_synthetic_data()
    result = train_fraud_model(X, y)
    print(f"Fraud Classifier -- Precision: {result['precision']:.3f}, "
          f"Recall: {result['recall']:.3f}, F1: {result['f1']:.3f}, "
          f"AUC: {result['auc']:.3f}")

    importances = get_feature_importance(result["model"], feature_names)
    print("\nFeature Importances:")
    for name, imp in importances:
        print(f"  {name}: {imp:.4f}")

    # Example scoring
    score = score_transaction(
        result["model"], transaction_amount=350, account_age_days=5,
        num_previous_sales=0, price_vs_category_avg=0.3, num_photos=1,
        description_length=50, response_time_hours=40, num_disputes=2,
    )
    print(f"\nSuspicious transaction score: {score}")
