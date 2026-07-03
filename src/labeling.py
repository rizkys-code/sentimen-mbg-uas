"""
Modul Pelabelan Data
Person 1: Pelabelan

Mendukung:
- Pelabelan manual
- Pelabelan berbasis keyword (automated)
- Pelabelan berbasis lexicon
"""

import pandas as pd
import logging
from typing import List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Lexicon untuk sentiment analysis Bahasa Indonesia - lebih spesifik untuk MBG
POSITIVE_WORDS = {
    # Pujian untuk program MBG
    'bagus', 'baik', 'positif', 'sukses', 'berhasil', 'mantap', 'keren',
    'enak', 'sedap', 'lezat', 'bergizi', 'sehat', 'bermanfaat',
    'suka', 'senang', 'gembira', 'bersyukur', 'puas', 'mantul',
    'terima kasih', 'alhamdulillah', 'syukur', 'maju', 'berkembang',
    'membantu', 'dibantu', 'selamat', 'lancar', 'terobosan', 'inovasi',
    'luar biasa', 'hebat', 'fantastis', 'memuaskan', 'efisien',
    'tepat sasaran', 'bermanfaat', 'menyenangkan', 'menyenangkan'
}

NEGATIVE_WORDS = {
    # Kritik untuk program MBG dan korupsi
    'korupsi', 'bohong', 'jahat', 'buruk', 'gagal', 'salah',
    'rusak', 'hancur', 'mewah', 'hedon', 'pamer', 'suap', 'gratifikasi',
    'tppu', 'pencucian', 'money', 'laundering', 'ott', 'tangkap', 'bui', 'penjara',
    'tersangka', 'suspect', 'criminal', 'kejahatan', 'kriminal',
    'mencuri', 'curang', 'tipu', 'scam', 'hoax', 'fitnah',
    'zalim', 'aniaya', 'kotor', 'najis', 'brengsek', 'bangsat',
    'kecewa', 'marah', 'sedih', 'frustrasi', 'tidak puas', 'kecewa',
    'sial', 'kacau', 'kacau balau', 'tidak berjalan', 'gagal',
    'tidak efektif', 'tidak efisien', 'bencana', 'buruk', 'jelek'
}

NEUTRAL_WORDS = {
    # Kata netral
    'dan', 'atau', 'dengan', 'untuk', 'pada', 'di', 'ke', 'dari',
    'adalah', 'itu', 'ini', 'yang', 'oleh', 'akan', 'sudah', 'telah',
    'ada', 'juga', 'masih', 'sekarang', 'hari', 'tanggal', 'bulan', 'tahun'
}


def get_sentiment_score(text):
    """
    Hitung sentiment score berdasarkan lexicon.

    Args:
        text: Teks yang sudah dipreprocess (lowercase, tokenized)

    Returns:
        1 = positif, 0 = netral, -1 = negatif
    """
    if not isinstance(text, str):
        return 0

    text_lower = text.lower()
    words = text_lower.split()

    # Check for multi-word phrases first
    positive_count = 0
    negative_count = 0

    # Check multi-word positive terms
    for term in POSITIVE_WORDS:
        if ' ' in term:
            if term in text_lower:
                positive_count += 1
        else:
            positive_count += words.count(term)

    # Check multi-word negative terms
    for term in NEGATIVE_WORDS:
        if ' ' in term:
            if term in text_lower:
                negative_count += 1
        else:
            negative_count += words.count(term)

    # Hitung skor
    if positive_count > negative_count:
        return 1
    elif negative_count > positive_count:
        return -1
    else:
        return 0


def label_text_lexicon(text: str) -> str:
    """
    Labeli satu teks berdasarkan lexicon.

    Args:
        text: Teks

    Returns:
        'positif', 'netral', atau 'negatif'
    """
    score = get_sentiment_score(text)

    if score == 1:
        return 'positif'
    elif score == -1:
        return 'negatif'
    else:
        return 'netral'


def label_dataframe(
    df: pd.DataFrame,
    text_column: str = 'clean_text',
    label_column: str = 'sentiment'
) -> pd.DataFrame:
    """
    Labeli seluruh DataFrame.

    Args:
        df: DataFrame dengan teks yang sudah dipreprocess
        text_column: Nama kolom teks
        label_column: Nama kolom label output

    Returns:
        DataFrame dengan kolom label baru
    """
    logger.info(f"Melabeli {len(df)} data...")

    df = df.copy()
    df[label_column] = df[text_column].apply(label_text_lexicon)

    # Log distribusi
    distribusi = df[label_column].value_counts()
    logger.info(f"Distribusi label:\n{distribusi}")

    return df


def export_labels_for_manual_review(
    df: pd.DataFrame,
    text_column: str = 'content',
    label_column: str = 'sentiment',
    output_path: str = 'data/raw/labeling_review.csv',
    sample_size: int = 50
) -> None:
    """
    Export sample untuk review manual.

    Args:
        df: DataFrame
        text_column: Nama kolom teks asli
        label_column: Nama kolom label
        output_path: Path file output
        sample_size: Jumlah sample untuk direview
    """
    # Sample dari masing-masing label
    samples = []
    for label in df[label_column].unique():
        label_data = df[df[label_column] == label].head(sample_size // 3)
        samples.append(label_data)

    df_sample = pd.concat(samples, ignore_index=True)
    df_sample = df_sample[[text_column, label_column]]
    df_sample['manual_label'] = ''  # Kolom kosong untuk diisi manual

    df_sample.to_csv(output_path, index=False)
    logger.info(f"Sample untuk review manual disimpan ke: {output_path}")


def import_manual_labels(
    df: pd.DataFrame,
    manual_labels_path: str,
    text_column: str = 'content'
) -> pd.DataFrame:
    """
    Import hasil pelabelan manual.

    Args:
        df: DataFrame asli
        manual_labels_path: Path file CSV dengan label manual
        text_column: Nama kolom teks

    Returns:
        DataFrame dengan label manual
    """
    df_manual = pd.read_csv(manual_labels_path)
    df_manual = df_manual.dropna(subset=['manual_label'])

    # Merge dengan df asli berdasarkan teks
    df = df.merge(
        df_manual[[text_column, 'manual_label']],
        on=text_column,
        how='left'
    )

    # Update label
    df['sentiment'] = df['manual_label'].combine_first(df['sentiment'])

    logger.info(f"Import {len(df_manual)} label manual")

    return df


if __name__ == "__main__":
    # Test lexicon-based labeling
    test_texts = [
        "Program MBG bagus untuk anak Indonesia",
        "Korupsi dana BGN trillions rupiah",
        "Hari ini makan di sekolah",
        "Plt Kepala BGN makan steak dengan dana korupsi"
    ]

    print("=== Test Pelabelan Lexicon ===\n")
    for text in test_texts:
        label = label_text_lexicon(text)
        print(f"Teks: {text}")
        print(f"Label: {label}")
        print("---")
