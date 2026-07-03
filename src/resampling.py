
"""
Modul untuk menangani class imbalance (ketidakseimbangan kelas)
dengan metode:
- Oversampling (SMOTE, RandomOverSampler)
- Undersampling (RandomUnderSampler)
- Class weights
"""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def check_class_distribution(y):
    """
    Check the distribution of classes in the target variable.

    Args:
        y: Target labels

    Returns:
        Series with value counts
    """
    dist = y.value_counts()
    logger.info("=== Class Distribution ===")
    for label, count in dist.items():
        logger.info(f"{label}: {count} ({count/len(y)*100:.2f}%")
    return dist


def random_oversample(df, label_col='sentiment', random_state=42):
    """
    Random Oversampling: duplicate samples from minority classes to match majority class size.

    Args:
        df: DataFrame with labeled data
        label_col: Name of the label column
        random_state: Random seed

    Returns:
        Resampled DataFrame
    """
    # Get class distribution
    dist = df[label_col].value_counts()
    max_size = dist.max()

    # Oversample each class
    resampled = []
    for label in dist.index:
        class_data = df[df[label_col] == label]
        resampled_class = class_data.sample(n=max_size, replace=True, random_state=random_state)
        resampled.append(resampled_class)

    df_oversampled = pd.concat(resampled, ignore_index=True).sample(frac=1, random_state=random_state).reset_index(drop=True)

    logger.info(f"Random Oversampling selesai!")
    check_class_distribution(df_oversampled[label_col])
    return df_oversampled


def random_undersample(df, label_col='sentiment', random_state=42):
    """
    Random Undersampling: remove samples from majority classes to match minority class size.

    Args:
        df: DataFrame with labeled data
        label_col: Name of the label column
        random_state: Random seed

    Returns:
        Resampled DataFrame
    """
    # Get class distribution
    dist = df[label_col].value_counts()
    min_size = dist.min()

    # Undersample each class
    resampled = []
    for label in dist.index:
        class_data = df[df[label_col] == label]
        resampled_class = class_data.sample(n=min_size, replace=False, random_state=random_state)
        resampled.append(resampled_class)

    df_undersampled = pd.concat(resampled, ignore_index=True).sample(frac=1, random_state=random_state).reset_index(drop=True)

    logger.info(f"Random Undersampling selesai!")
    check_class_distribution(df_undersampled[label_col])
    return df_undersampled


def smote_oversample(X, y, random_state=42):
    """
    SMOTE (Synthetic Minority Oversampling Technique) - requires numeric features only.

    Args:
        X: Feature matrix (numeric)
        y: Target labels
        random_state: Random seed

    Returns:
        Resampled X and y
    """
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=random_state)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        logger.info("SMOTE Oversampling selesai!")
        check_class_distribution(pd.Series(y_resampled))
        return X_resampled, y_resampled
    except ImportError:
        logger.warning("imbalanced-learn library not found. Install with: pip install imbalanced-learn")
        return X, y


def get_class_weights(y):
    """
    Calculate class weights for imbalanced datasets (can be used in models that support class_weight parameter.

    Args:
        y: Target labels

    Returns:
        Dictionary with class weights
    """
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y)
    class_weights = dict(zip(classes, weights))
    logger.info(f"Class weights: {class_weights}")
    return class_weights
