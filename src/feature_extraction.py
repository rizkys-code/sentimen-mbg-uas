
"""
Modul Feature Extraction
Person 2: Feature Extraction

Mendukung:
- CountVectorizer (Bag of Words)
- TF-IDF Vectorizer
- Custom feature extraction
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_count_vectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2
):
    """
    Buat CountVectorizer (Bag of Words).

    Args:
        max_features: Maksimal fitur yang diambil
        ngram_range: Range n-gram (1,2) = unigram + bigram
        min_df: Minimal document frequency

    Returns:
        CountVectorizer object
    """
    return CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=0.95  # Ignore kata yang muncul di >95% dokumen
    )


def create_tfidf_vectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    norm='l2'
):
    """
    Buat TF-IDF Vectorizer.

    Args:
        max_features: Maksimal fitur yang diambil
        ngram_range: Range n-gram
        min_df: Minimal document frequency
        norm: Normalization ('l1' atau 'l2')

    Returns:
        TfidfVectorizer object
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=0.95,
        norm=norm,
        sublinear_tf=True  # Gunakan 1 + log(tf) daripada tf biasa
    )


def extract_features(
    texts,
    vectorizer_type='tfidf',
    **vectorizer_kwargs
):
    """
    Ekstrak fitur dari teks.

    Args:
        texts: Series teks yang sudah dipreprocess
        vectorizer_type: 'tfidf' atau 'count'
        **vectorizer_kwargs: Parameter untuk vectorizer

    Returns:
        Tuple of (feature_matrix, vectorizer)
    """
    logger.info(f"Ekstrak fitur ({vectorizer_type}) untuk {len(texts)} teks...")

    # Pilih vectorizer
    if vectorizer_type.lower() == 'tfidf':
        vectorizer = create_tfidf_vectorizer(**vectorizer_kwargs)
    elif vectorizer_type.lower() == 'count':
        vectorizer = create_count_vectorizer(**vectorizer_kwargs)
    else:
        raise ValueError(f"Unknown vectorizer type: {vectorizer_type}")

    # Fit dan transform
    features = vectorizer.fit_transform(texts)

    # Log info
    logger.info(f"Shape fitur: {features.shape}")
    logger.info(f"Jumlah fitur: {len(vectorizer.get_feature_names_out())}")

    return features, vectorizer


def get_feature_names(vectorizer):
    """
    Get nama-nama fitur dari vectorizer.

    Args:
        vectorizer: TF-IDF atau Count Vectorizer

    Returns:
        List nama fitur
    """
    return vectorizer.get_feature_names_out().tolist()


def get_top_features(
    features,
    vectorizer,
    n_top=20,
    doc_index=0
):
    """
    Get top N fitur dari satu dokumen.

    Args:
        features: Feature matrix
        vectorizer: Vectorizer object
        n_top: Jumlah top fitur
        doc_index: Index dokumen

    Returns:
        Dict {feature_name: score}
    """
    feature_names = get_feature_names(vectorizer)
    doc_features = features[doc_index].toarray().flatten()

    # Sort dan get top N
    top_indices = doc_features.argsort()[-n_top:][::-1]

    return {
        feature_names[i]: float(doc_features[i])
        for i in top_indices if doc_features[i] > 0
    }


def get_most_common_features(
    features,
    vectorizer,
    n_top=50
):
    """
    Get fitur yang paling umum di seluruh corpus.

    Args:
        features: Feature matrix
        vectorizer: Vectorizer object
        n_top: Jumlah top fitur

    Returns:
        DataFrame dengan fitur dan frekuensinya
    """
    feature_names = get_feature_names(vectorizer)

    # Sum semua fitur
    feature_sums = np.asarray(features.sum(axis=0)).flatten()

    # Create DataFrame
    df_features = pd.DataFrame({
        'feature': feature_names,
        'frequency': feature_sums
    }).sort_values('frequency', ascending=False)

    return df_features.head(n_top)


def split_train_test(
    features,
    labels,
    test_size=0.2,
    random_state=42
):
    """
    Split data untuk training dan testing.

    Args:
        features: Feature matrix
        labels: Series label
        test_size: Proporsi data test (0.0 - 1.0)
        random_state: Seed untuk reproducibility

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels  # Maintain distribusi label
    )

    logger.info(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Test feature extraction
    sample_texts = pd.Series([
        "program makan bergizi gratis sangat bagus untuk anak",
        "korupsi dana bgn triliunan rupiah",
        "sekolah menerima program mb g dengan baik",
        "kepala bgn dadan hindayana tertangkap korupsi",
        "makanan mb g enak dan sehat untuk anak"
    ])

    print("=== Test Feature Extraction ===\n")

    # TF-IDF
    X_tfidf, vec = extract_features(sample_texts, 'tfidf', max_features=100)
    print(f"TF-IDF shape: {X_tfidf.shape}")

    # Top features per dokumen
    for i in range(len(sample_texts)):
        top = get_top_features(X_tfidf, vec, n_top=5, doc_index=i)
        print(f"\nDoc {i}: {top}")

    # Most common features
    common = get_most_common_features(X_tfidf, vec, n_top=10)
    print(f"\nMost common features:\n{common}")
