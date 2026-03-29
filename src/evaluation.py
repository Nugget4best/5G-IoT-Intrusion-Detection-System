"""
Model evaluation: metrics, confusion matrices, and visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize


def compute_metrics(y_true, y_pred, y_prob=None, average='macro'):
    """Compute classification metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0),
    }

    if y_prob is not None:
        try:
            if len(np.unique(y_true)) == 2:
                if y_prob.ndim == 2:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
                else:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
            else:
                metrics['roc_auc'] = roc_auc_score(
                    y_true, y_prob, multi_class='ovr', average=average
                )
        except ValueError:
            metrics['roc_auc'] = None

    return metrics


def evaluate_all_models(results, X_test, y_test):
    """Evaluate all trained models and return a comparison DataFrame."""
    records = []

    for name, data in results.items():
        model = data['model']
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

        metrics = compute_metrics(y_test, y_pred, y_prob)
        metrics['model'] = name
        metrics['train_time'] = data['train_time']
        records.append(metrics)

    df = pd.DataFrame(records).set_index('model')
    col_order = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'train_time']
    return df[[c for c in col_order if c in df.columns]]


def plot_confusion_matrix(y_true, y_pred, labels=None, title='Confusion Matrix',
                          figsize=(8, 6), save_path=None):
    """Plot a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=labels, yticklabels=labels)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


def plot_roc_curves(results, X_test, y_test, figsize=(10, 8), save_path=None):
    """Plot ROC curves for all models (binary classification)."""
    fig, ax = plt.subplots(figsize=figsize)

    for name, data in results.items():
        model = data['model']
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)
            if y_prob.ndim == 2:
                y_score = y_prob[:, 1]
            else:
                y_score = y_prob
            fpr, tpr, _ = roc_curve(y_test, y_score)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.4f})')

    ax.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.5)')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves Comparison')
    ax.legend(loc='lower right')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


def plot_metrics_comparison(eval_df, figsize=(12, 6), save_path=None):
    """Plot bar chart comparing model metrics."""
    metrics_cols = ['accuracy', 'precision', 'recall', 'f1_score']
    available = [c for c in metrics_cols if c in eval_df.columns]

    fig, ax = plt.subplots(figsize=figsize)
    eval_df[available].plot(kind='bar', ax=ax)
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_ylim(0, 1.05)
    ax.legend(loc='lower right')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


def plot_training_times(eval_df, figsize=(10, 5), save_path=None):
    """Plot training time comparison."""
    fig, ax = plt.subplots(figsize=figsize)
    eval_df['train_time'].plot(kind='bar', ax=ax, color='steelblue')
    ax.set_ylabel('Time (seconds)')
    ax.set_title('Training Time Comparison')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


def print_classification_report(y_true, y_pred, target_names=None, title=""):
    """Print a formatted classification report."""
    if title:
        print(f"\n{'='*60}")
        print(f"Classification Report: {title}")
        print('=' * 60)
    print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))
