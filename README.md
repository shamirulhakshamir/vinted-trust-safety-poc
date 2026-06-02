# Trust-Safety-ML-Platform

An ML platform for marketplace fraud detection, user risk scoring, and content moderation combining gradient boosting, rule-based classification, and composite risk scoring for production trust and safety systems.

## Modules

### 1. Fraud Classifier (`src/fraud_classifier.py`)
Gradient-boosted classifier that detects fraudulent marketplace transactions using synthetic behavioral and transactional features. Outputs fraud probability scores with configurable detection thresholds, precision/recall metrics, and feature importance rankings.

### 2. User Risk Scorer (`src/user_risk_scorer.py`)
User-level trust scoring system that combines account age, transaction history, dispute rates, and behavioral signals into a composite risk score. Segments users into risk tiers (low/medium/high/critical) for differentiated monitoring and enforcement.

### 3. Content Moderator (`src/content_moderator.py`)
Listing content analysis module that detects policy-violating marketplace listings using text-based feature extraction (keyword density, price anomalies, description patterns). Flags suspicious listings for human review with explainable violation reasons.

## Quick Start

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

## Tech Stack
- Python 3.9+
- scikit-learn (gradient boosting, random forests)
- NumPy / SciPy (statistics, scoring)
- pytest (testing)

## Project Structure
```
trust-safety-ml-platform/
  README.md
  requirements.txt
  src/
    fraud_classifier.py
    user_risk_scorer.py
    content_moderator.py
  tests/
    test_fraud_classifier.py
    test_user_risk_scorer.py
    test_content_moderator.py
```
