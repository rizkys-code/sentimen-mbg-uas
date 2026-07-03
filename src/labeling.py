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
import os
from typing import List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Lexicon untuk sentiment analysis Bahasa Indonesia - lebih spesifik untuk MBG
MBG_POSITIVE_WORDS = {
    # Pujian untuk program MBG
    'bergizi': 3, 'sehat': 3, 'bermanfaat': 2, 'tepat sasaran': 3,
    'terobosan': 2, 'inovasi': 2, 'membantu': 2, 'dibantu': 2,
    'alhamdulillah': 2, 'syukur': 2, 'gratis': 1, 'kenyang': 2,
    'gizi': 2, 'protein': 2, 'susu': 1, 'tumbuh kembang': 3,
    'cegah stunting': 4, 'bebas stunting': 4, 'mencerdaskan': 3,
    'berkembang': 2, 'selamat': 2, 'lancar': 2, 'puas': 2, 'mantul': 2,
    'terima kasih': 2, 'bagus': 3, 'baik': 3, 'positif': 2, 'sukses': 3, 
    'berhasil': 3, 'mantap': 3, 'keren': 3, 'enak': 3, 'sedap': 3, 'lezat': 3, 'suka': 2, 'senang': 2
}

MBG_NEGATIVE_WORDS = {
    # Kritik untuk program MBG dan korupsi
    'korupsi': -4, 'suap': -3, 'gratifikasi': -3, 'tppu': -3, 'pencucian': -3,
    'money laundering': -3, 'ott': -3, 'tangkap': -2, 'bui': -2, 'penjara': -2,
    'tersangka': -3, 'mewah': -2, 'hedon': -2, 'pamer': -2,
    'basi': -3, 'beracun': -4, 'sakit perut': -3, 'keracunan': -4,
    'tidak higienis': -3, 'kotor': -2, 'telat': -2, 'kurang gizi': -3,
    'stunting': -2, 'bocor': -3, 'markup': -3, 'mark-up': -3, 'fiktif': -3,
    'kecewa': -2, 'marah': -2, 'sedih': -2, 'tidak puas': -2,
    'kacau balau': -3, 'tidak berjalan': -2, 'tidak efektif': -2, 'tidak efisien': -2,
    'buruk': -3, 'gagal': -3, 'salah': -2, 'rusak': -3, 'hancur': -3, 'jelek': -3
}

NEUTRAL_WORDS = {
    # Kamus kata netral buatan sendiri
    'dan', 'atau', 'dengan', 'untuk', 'pada', 'di', 'ke', 'dari',
    'adalah', 'itu', 'ini', 'yang', 'oleh', 'akan', 'sudah', 'telah',
    'ada', 'juga', 'masih', 'sekarang', 'hari', 'tanggal', 'bulan', 'tahun',
    'menu', 'nasi', 'sayur', 'lauk', 'piring', 'sendok', 'garpu', 'gelas',
    'sekolah', 'siswa', 'murid', 'guru', 'kepala sekolah', 'dinas', 'pemerintah',
    'program', 'kegiatan', 'pelaksanaan', 'anggaran', 'dana', 'makan', 'minum',
    'juta', 'miliar', 'triliun', 'rupiah', 'rp', 'mbg', 'bgn', 'anak', 'indonesia', 'orang', 'masyarakat'
}

# Variabel global untuk menyimpan kamus lexicon yang sudah digabungkan
lexicon_dict = {}
lexicon_loaded = False

def load_lexicon():
    global lexicon_dict, lexicon_loaded
    if lexicon_loaded:
        return
    
    # 1. Load InSet Positive
    pos_path = 'inset/positive.tsv'
    if os.path.exists(pos_path):
        try:
            df_pos = pd.read_csv(pos_path, sep='\t')
            for _, row in df_pos.iterrows():
                word = str(row['word']).strip().lower()
                weight = int(row['weight'])
                lexicon_dict[word] = weight
        except Exception as e:
            logger.error(f"Gagal memuat {pos_path}: {e}")
            
    # 2. Load InSet Negative
    neg_path = 'inset/negative.tsv'
    if os.path.exists(neg_path):
        try:
            df_neg = pd.read_csv(neg_path, sep='\t')
            for _, row in df_neg.iterrows():
                word = str(row['word']).strip().lower()
                weight = int(row['weight'])
                lexicon_dict[word] = weight
        except Exception as e:
            logger.error(f"Gagal memuat {neg_path}: {e}")
            
    # 3. Add Domain Specific MBG Positive (overwrite if exists)
    for word, weight in MBG_POSITIVE_WORDS.items():
        lexicon_dict[word] = weight
        
    # 4. Add Domain Specific MBG Negative (overwrite if exists)
    for word, weight in MBG_NEGATIVE_WORDS.items():
        lexicon_dict[word] = weight
        
    # 5. Add Neutral Words (Weight = 0, overwrite if exists)
    for word in NEUTRAL_WORDS:
        lexicon_dict[word] = 0
        
    lexicon_loaded = True
    logger.info(f"Berhasil memuat lexicon dengan total {len(lexicon_dict)} kata.")


def get_sentiment_score(text):
    """
    Hitung sentiment score berdasarkan InSet lexicon dan custom domain lexicon.

    Args:
        text: Teks yang sudah dipreprocess (lowercase, tokenized)

    Returns:
        Skor sentimen numerik (positif > 0, netral = 0, negatif < 0)
    """
    if not isinstance(text, str):
        return 0

    load_lexicon()
    text_lower = text.lower()
    score = 0
    
    # Pisahkan key yang memiliki spasi (phrase) dan yang tidak (word)
    phrases = {k: v for k, v in lexicon_dict.items() if ' ' in k}
    words = {k: v for k, v in lexicon_dict.items() if ' ' not in k}
    
    # Cek phrasa multi-kata (n-grams) terlebih dahulu
    for phrase, weight in phrases.items():
        if phrase in text_lower:
            count = text_lower.count(phrase)
            score += weight * count
            # Hapus phrasa dari teks agar kata di dalamnya tidak dihitung lagi
            text_lower = text_lower.replace(phrase, '')
            
    # Cek kata tunggal (unigrams)
    tokens = text_lower.split()
    for token in tokens:
        if token in words:
            score += words[token]

    return score


def label_text_lexicon(text: str) -> str:
    """
    Labeli satu teks berdasarkan lexicon.

    Args:
        text: Teks

    Returns:
        'positif', 'netral', atau 'negatif'
    """
    score = get_sentiment_score(text)

    if score > 0:
        return 'positif'
    elif score < 0:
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
