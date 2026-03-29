"""
Data loading and stratified sampling from CICIoT-2023 dataset.
"""

import os
import glob
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


# Attack label mappings from CICIoT-2023
ATTACK_GROUP_MAP = {
    'DDoS-RSTFINFlood': 'DDoS', 'DDoS-PSHACK_Flood': 'DDoS',
    'DDoS-SYN_Flood': 'DDoS', 'DDoS-UDP_Flood': 'DDoS',
    'DDoS-TCP_Flood': 'DDoS', 'DDoS-ICMP_Flood': 'DDoS',
    'DDoS-SynonymousIP_Flood': 'DDoS', 'DDoS-ACK_Fragmentation': 'DDoS',
    'DDoS-UDP_Fragmentation': 'DDoS', 'DDoS-ICMP_Fragmentation': 'DDoS',
    'DDoS-SlowLoris': 'DDoS', 'DDoS-HTTP_Flood': 'DDoS',
    'DoS-UDP_Flood': 'DoS', 'DoS-SYN_Flood': 'DoS',
    'DoS-TCP_Flood': 'DoS', 'DoS-HTTP_Flood': 'DoS',
    'Mirai-greeth_flood': 'Mirai', 'Mirai-greip_flood': 'Mirai',
    'Mirai-udpplain': 'Mirai',
    'Recon-PingSweep': 'Recon', 'Recon-OSScan': 'Recon',
    'Recon-PortScan': 'Recon', 'VulnerabilityScan': 'Recon',
    'Recon-HostDiscovery': 'Recon',
    'DNS_Spoofing': 'Spoofing', 'MITM-ArpSpoofing': 'Spoofing',
    'BrowserHijacking': 'Web', 'Backdoor_Malware': 'Web',
    'XSS': 'Web', 'Uploading_Attack': 'Web',
    'SqlInjection': 'Web', 'CommandInjection': 'Web',
    'DictionaryBruteForce': 'BruteForce',
    'BenignTraffic': 'Benign',
}

BINARY_MAP = {
    'DDoS': 'Attack', 'DoS': 'Attack', 'Mirai': 'Attack',
    'Recon': 'Attack', 'Spoofing': 'Attack', 'Web': 'Attack',
    'BruteForce': 'Attack', 'Benign': 'Benign',
}


def load_all_csv(data_dir):
    """Load and concatenate all CSV files from the CICIoT-2023 dataset directory."""
    csv_files = sorted(glob.glob(os.path.join(data_dir, '*.csv')))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    print(f"Found {len(csv_files)} CSV files")
    dfs = []
    for i, f in enumerate(csv_files):
        df = pd.read_csv(f)
        dfs.append(df)
        if (i + 1) % 20 == 0:
            print(f"  Loaded {i + 1}/{len(csv_files)} files...")

    full_df = pd.concat(dfs, ignore_index=True)
    print(f"Total samples loaded: {len(full_df):,}")
    return full_df


def create_stratified_subset(df, sample_fraction=0.06, random_state=42):
    """Create a stratified subset preserving class distribution."""
    _, subset = train_test_split(
        df,
        test_size=sample_fraction,
        stratify=df['label'],
        random_state=random_state,
    )
    print(f"Subset size: {len(subset):,} ({sample_fraction*100:.0f}% of {len(df):,})")
    return subset.reset_index(drop=True)


def add_classification_labels(df):
    """Add group and binary classification columns."""
    df = df.copy()
    df['attack_group'] = df['label'].map(ATTACK_GROUP_MAP)
    df['binary_label'] = df['attack_group'].map(BINARY_MAP)
    return df


def split_train_test(df, test_size=0.2, random_state=42, stratify_col='label'):
    """Split data into train/test sets with stratification."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[stratify_col],
        random_state=random_state,
    )
    print(f"Train: {len(train_df):,} | Test: {len(test_df):,}")
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
