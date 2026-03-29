"""
Data preprocessing: cleaning, outlier removal, and normalization.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def remove_zero_variance_features(df, exclude_cols=None):
    """Remove features with zero variance (e.g., Telnet column)."""
    exclude_cols = exclude_cols or []
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    zero_var = [c for c in feature_cols if df[c].nunique() <= 1]
    if zero_var:
        print(f"Removing zero-variance features: {zero_var}")
        df = df.drop(columns=zero_var)
    else:
        print("No zero-variance features found")
    return df


def remove_outliers_zscore(df, feature_cols, threshold=3.0):
    """Remove outliers using z-score thresholding."""
    n_before = len(df)
    z_scores = np.abs((df[feature_cols] - df[feature_cols].mean()) / df[feature_cols].std())
    mask = (z_scores < threshold).all(axis=1)
    df_clean = df[mask].reset_index(drop=True)
    n_removed = n_before - len(df_clean)
    print(f"Outlier removal: {n_removed:,} rows removed ({n_removed/n_before*100:.2f}%)")
    return df_clean


def normalize_features(df, feature_cols, binary_cols=None):
    """Apply MinMax normalization to non-binary features."""
    binary_cols = binary_cols or []
    cols_to_scale = [c for c in feature_cols if c not in binary_cols]

    scaler = MinMaxScaler()
    df = df.copy()
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    print(f"Normalized {len(cols_to_scale)} features (skipped {len(binary_cols)} binary features)")
    return df, scaler


def identify_binary_features(df, feature_cols):
    """Identify features that are binary (only 0 and 1 values)."""
    binary = []
    for col in feature_cols:
        unique = df[col].dropna().unique()
        if set(unique).issubset({0, 1, 0.0, 1.0}):
            binary.append(col)
    return binary


def preprocess_pipeline(df, label_cols=None):
    """Run the full preprocessing pipeline."""
    label_cols = label_cols or ['label', 'attack_group', 'binary_label']
    feature_cols = [c for c in df.columns if c not in label_cols]

    # Step 1: Remove zero-variance
    df = remove_zero_variance_features(df, exclude_cols=label_cols)
    feature_cols = [c for c in df.columns if c not in label_cols]

    # Step 2: Identify binary features
    binary_cols = identify_binary_features(df, feature_cols)
    print(f"Identified {len(binary_cols)} binary features")

    # Step 3: Remove outliers (on non-binary features only)
    non_binary = [c for c in feature_cols if c not in binary_cols]
    df = remove_outliers_zscore(df, non_binary)

    # Step 4: Normalize
    df, scaler = normalize_features(df, feature_cols, binary_cols)

    return df, scaler, feature_cols
