"""
Feature selection using Pearson correlation and Mutual Information.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif


def compute_mutual_information(X, y, random_state=42):
    """Compute mutual information scores for all features against the target."""
    mi_scores = mutual_info_classif(X, y, random_state=random_state)
    mi_df = pd.DataFrame({
        'feature': X.columns,
        'mi_score': mi_scores,
    }).sort_values('mi_score', ascending=False).reset_index(drop=True)

    # Normalize to [0, 1]
    mi_df['mi_normalized'] = mi_df['mi_score'] / mi_df['mi_score'].max()
    return mi_df


def compute_correlation_matrix(df, feature_cols):
    """Compute Pearson correlation matrix for features."""
    return df[feature_cols].corr(method='pearson')


def remove_correlated_features(corr_matrix, mi_df, threshold=0.7):
    """
    Remove highly correlated features, keeping the one with higher MI score.

    For each pair with |correlation| >= threshold, drop the feature with lower MI.
    """
    mi_lookup = dict(zip(mi_df['feature'], mi_df['mi_score']))
    features = list(corr_matrix.columns)
    to_drop = set()

    for i in range(len(features)):
        if features[i] in to_drop:
            continue
        for j in range(i + 1, len(features)):
            if features[j] in to_drop:
                continue
            if abs(corr_matrix.iloc[i, j]) >= threshold:
                fi, fj = features[i], features[j]
                mi_i = mi_lookup.get(fi, 0)
                mi_j = mi_lookup.get(fj, 0)
                drop = fj if mi_i >= mi_j else fi
                to_drop.add(drop)

    remaining = [f for f in features if f not in to_drop]
    print(f"Correlation filter (threshold={threshold}): {len(features)} -> {len(remaining)} features")
    print(f"Dropped: {sorted(to_drop)}")
    return remaining, to_drop


def filter_by_mi_threshold(mi_df, feature_list, threshold=0.1):
    """Remove features with normalized MI below threshold."""
    above = mi_df[
        (mi_df['feature'].isin(feature_list)) &
        (mi_df['mi_normalized'] >= threshold)
    ]['feature'].tolist()

    removed = set(feature_list) - set(above)
    print(f"MI filter (threshold={threshold}): {len(feature_list)} -> {len(above)} features")
    if removed:
        print(f"Dropped (low MI): {sorted(removed)}")
    return above


def feature_selection_pipeline(df, feature_cols, target_col='binary_label'):
    """
    Full feature selection pipeline:
    1. Compute MI scores
    2. Remove correlated features (Pearson >= 0.7)
    3. Filter by MI threshold (>= 0.1)
    """
    from sklearn.preprocessing import LabelEncoder

    # Encode target if categorical
    le = LabelEncoder()
    y = le.fit_transform(df[target_col])
    X = df[feature_cols]

    # Step 1: Mutual Information
    print("Step 1: Computing Mutual Information scores...")
    mi_df = compute_mutual_information(X, y)

    # Step 2: Correlation-based removal
    print("\nStep 2: Removing highly correlated features...")
    corr_matrix = compute_correlation_matrix(df, feature_cols)
    remaining, dropped_corr = remove_correlated_features(corr_matrix, mi_df, threshold=0.7)

    # Step 3: MI threshold filter
    print("\nStep 3: Filtering by MI threshold...")
    selected = filter_by_mi_threshold(mi_df, remaining, threshold=0.1)

    print(f"\nFinal: {len(feature_cols)} -> {len(selected)} features selected")
    return selected, mi_df, corr_matrix
