
"""
Modul Evaluasi Model
Person 3: Evaluasi

Metric evaluasi:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)
from sklearn.preprocessing import LabelBinarizer
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_model(
    y_true,
    y_pred,
    labels=None,
    average='weighted'
):
    """
    Evaluasi model dengan berbagai metric.

    Args:
        y_true: Label sebenarnya (bisa integer encoded atau string)
        y_pred: Label prediksi (bisa integer encoded atau string)
        labels: List nama label (e.g., ['negatif', 'netral', 'positif'])
                Kalau None, akan auto-detect dari data
        average: Metode rata-rata untuk metric multi-class

    Returns:
        Dict dengan hasil evaluasi
    """
    # Auto-detect labels dari data
    if labels is None:
        # Convert ke list kalau numpy array
        y_true_arr = np.array(y_true).flatten()
        y_pred_arr = np.array(y_pred).flatten()
        labels = sorted(set(y_true_arr) | set(y_pred_arr))

    # Hitung metric
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average=average, zero_division=0)
    recall = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)

    # Confusion matrix - handle kasus labels mismatch
    try:
        cm = confusion_matrix(y_true, y_pred)
    except ValueError:
        # Fallback: get unique labels from data
        unique_labels = sorted(set(np.array(y_true).flatten()) | set(np.array(y_pred).flatten()))
        cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
        labels = unique_labels

    # Classification report
    report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)

    result = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': report,
        'labels': labels
    }

    logger.info("=" * 50)
    logger.info("HASIL EVALUASI MODEL")
    logger.info("=" * 50)
    logger.info(f"Accuracy:  {accuracy:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall:    {recall:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    logger.info("=" * 50)

    return result


def print_evaluation(result):
    """
    Print hasil evaluasi dengan format yang rapih.

    Args:
        result: Dict hasil dari evaluate_model()
    """
    print("\n" + "=" * 60)
    print("              HASIL EVALUASI ANALISIS SENTIMEN")
    print("=" * 60)
    print(f"\n{'Metric':<20} {'Score':>10}")
    print("-" * 32)
    print(f"{'Accuracy':<20} {result['accuracy']:>10.4f}")
    print(f"{'Precision':<20} {result['precision']:>10.4f}")
    print(f"{'Recall':<20} {result['recall']:>10.4f}")
    print(f"{'F1-Score':<20} {result['f1_score']:>10.4f}")

    print("\n" + "-" * 32)
    print("PER KELAS:")
    print("-" * 32)

    labels = result['labels']
    for label in labels:
        # Handle both string and integer keys
        label_key = str(label)
        if label_key in result['classification_report']:
            report = result['classification_report'][label_key]
            print(f"\n  Label: {label}")
            print(f"    Precision: {report['precision']:.4f}")
            print(f"    Recall:    {report['recall']:.4f}")
            print(f"    F1-Score:  {report['f1-score']:.4f}")
            print(f"    Support:   {report['support']:.0f}")

    print("\n" + "=" * 60)


def plot_confusion_matrix(
    result,
    title="Confusion Matrix",
    save_path=None,
    figsize=(8, 6)
):
    """
    Plot confusion matrix.

    Args:
        result: Dict hasil dari evaluate_model()
        title: Judul plot
        save_path: Path untuk simpan gambar (opsional)
        figsize: Ukuran figure

    Returns:
        Matplotlib Figure
    """
    cm = result['confusion_matrix']
    labels = [str(l) for l in result['labels']]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        ax=ax
    )

    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix disimpan ke: {save_path}")

    return fig


def plot_class_distribution(
    y_true,
    labels=None,
    title="Class Distribution",
    save_path=None
):
    """
    Plot distribusi kelas.

    Args:
        y_true: Label sebenarnya
        labels: List nama label
        title: Judul plot
        save_path: Path untuk simpan gambar

    Returns:
        Matplotlib Figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Count plot
    if labels is None:
        labels = sorted(set(y_true))

    counts = pd.Series(y_true).value_counts()
    counts = counts.reindex(labels, fill_value=0)

    colors = ['#ff6b6b', '#ffd93d', '#6bcb77'][:len(labels)]

    ax1.bar(counts.index, counts.values, color=colors)
    ax1.set_xlabel('Sentiment')
    ax1.set_ylabel('Count')
    ax1.set_title('Jumlah per Kelas')
    for i, v in enumerate(counts.values):
        ax1.text(i, v + 0.5, str(v), ha='center', va='bottom')

    # Pie chart
    ax2.pie(counts.values, labels=counts.index, autopct='%1.1f%%', colors=colors)
    ax2.set_title('Proporsi Kelas')

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Distribution plot disimpan ke: {save_path}")

    return fig


def cross_validate_model(
    model,
    X,
    y,
    cv=5
):
    """
    Cross-validation untuk оценка stability model.

    Args:
        model: Model yang akan diuji
        X: Feature matrix
        y: Label
        cv: Jumlah fold

    Returns:
        Dict dengan hasil CV
    """
    from sklearn.model_selection import cross_val_predict, StratifiedKFold

    logger.info(f"Cross-validation dengan {cv} folds...")

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    # Get predictions via cross-validation
    y_pred_cv = cross_val_predict(model.model if hasattr(model, 'model') else model, X, y, cv=skf)

    # Evaluate
    result = evaluate_model(y, y_pred_cv, average='weighted')

    return result


def compare_knn_k_values(
    X_train,
    y_train,
    k_range,
    cv=5
):
    """
    Bandingkan performa KNN dengan berbagai nilai k.

    Args:
        X_train: Feature matrix training
        y_train: Label training
        k_range: Range nilai k
        cv: Cross-validation folds

    Returns:
        DataFrame dengan hasil perbandingan
    """
    from sklearn.model_selection import cross_val_score

    results = []

    logger.info("Membandingkan berbagai nilai k...")

    for k in k_range:
        model = type('KNN', (), {})()  # Simple wrapper
        model.model = type('Model', (), {
            'n_neighbors': k,
            'weights': 'distance',
            'metric': 'cosine',
            'fit': lambda self, X, y: self,
            'predict': lambda self, X: np.zeros(len(X))
        })()

        # Actual KNN
        from sklearn.neighbors import KNeighborsClassifier
        knn = KNeighborsClassifier(n_neighbors=k, weights='distance', metric='cosine')

        scores = cross_val_score(knn, X_train, y_train, cv=cv)

        results.append({
            'k': k,
            'mean_accuracy': scores.mean(),
            'std_accuracy': scores.std(),
            'min_accuracy': scores.min(),
            'max_accuracy': scores.max()
        })

        logger.info(f"k={k:2d}: {scores.mean():.4f} (+/- {scores.std():.4f})")

    return pd.DataFrame(results)


if __name__ == "__main__":
    # Test evaluasi
    print("=== Test Evaluasi Model ===\n")

    # Sample data
    y_true = ['positif', 'negatif', 'netral', 'positif', 'negatif',
              'positif', 'negatif', 'netral', 'netral', 'positif']

    y_pred = ['positif', 'negatif', 'positif', 'positif', 'negatif',
              'netral', 'negatif', 'netral', 'positif', 'positif']

    labels = ['negatif', 'netral', 'positif']

    # Evaluate
    result = evaluate_model(y_true, y_pred, labels=labels)

    # Print
    print_evaluation(result)

    # Plot
    fig = plot_confusion_matrix(result)
    plt.show()
