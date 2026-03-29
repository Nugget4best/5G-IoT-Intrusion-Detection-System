"""
ML models: Random Forest, XGBoost, and Ensemble (Stacking/Voting).
"""

import time
import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression


def create_random_forest(n_estimators=100, max_depth=None, random_state=42, **kwargs):
    """Create a Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
        **kwargs,
    )


def create_xgboost(n_estimators=100, max_depth=6, learning_rate=0.1,
                    random_state=42, **kwargs):
    """Create an XGBoost classifier."""
    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        n_jobs=-1,
        eval_metric='logloss',
        **kwargs,
    )


def create_stacking_ensemble(rf_params=None, xgb_params=None, random_state=42):
    """Create a Stacking ensemble with RF and XGBoost as base, Logistic Regression as meta."""
    rf_params = rf_params or {}
    xgb_params = xgb_params or {}

    base_estimators = [
        ('rf', create_random_forest(random_state=random_state, **rf_params)),
        ('xgb', create_xgboost(random_state=random_state, **xgb_params)),
    ]

    return StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(max_iter=1000, random_state=random_state),
        cv=5,
        n_jobs=-1,
    )


def create_voting_ensemble(rf_params=None, xgb_params=None,
                           voting='soft', random_state=42):
    """Create a Voting ensemble with RF and XGBoost."""
    rf_params = rf_params or {}
    xgb_params = xgb_params or {}

    estimators = [
        ('rf', create_random_forest(random_state=random_state, **rf_params)),
        ('xgb', create_xgboost(random_state=random_state, **xgb_params)),
    ]

    return VotingClassifier(
        estimators=estimators,
        voting=voting,
        n_jobs=-1,
    )


def train_model(model, X_train, y_train):
    """Train a model and return training time."""
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"Training time: {elapsed:.2f}s")
    return model, elapsed


def train_all_models(X_train, y_train, rf_params=None, xgb_params=None):
    """Train all models (RF, XGBoost, Stacking, Voting) and return results."""
    rf_params = rf_params or {}
    xgb_params = xgb_params or {}
    results = {}

    models = {
        'Random Forest': create_random_forest(**rf_params),
        'XGBoost': create_xgboost(**xgb_params),
        'Stacking Ensemble': create_stacking_ensemble(rf_params, xgb_params),
        'Voting Ensemble (Soft)': create_voting_ensemble(rf_params, xgb_params, voting='soft'),
    }

    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training: {name}")
        print('=' * 50)
        trained_model, train_time = train_model(model, X_train, y_train)
        results[name] = {
            'model': trained_model,
            'train_time': train_time,
        }

    return results
