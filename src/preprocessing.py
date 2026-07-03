
"""
Modul Preprocessing
Person 2: Preprocessing + Feature Extraction

Langkah-langkah preprocessing:
1. Cleansing (hapus URL, mention, hashtag noise, dll)
2. Case folding (lowercase)
3. Tokenisasi
4. Stopword removal
5. Stemming (Bahasa Indonesia)
"""

import re
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import logging

# Download NLTK data (kalau belum ada)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Coba import Sastrawi, jika gagal gunakan simple stemmer
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    stemmer = StemmerFactory().create_stemmer()
    USE_SASTRAWI = True
    logger.info("Using Sastrawi Indonesian stemmer")
except ImportError:
    USE_SASTRAWI = False
    logger.info("Sastrawi not found, using simple Indonesian stemmer")

    # Simple stemmer untuk Bahasa Indonesia (tanpa Sastrawi)
    def simple_stem(word):
        """Simple stemmer - hapus suffix umum Bahasa Indonesia."""
        suffixes = [
            ('kan', 3), ('nya', 3), ('an', 2), ('i', 1),
            ('pun', 3), ('lah', 3), ('kah', 3), ('tah', 3),
            ('ku', 2), ('mu', 2), ('nya', 3), ('wan', 3),
            ('wati', 4), ('man', 3), ('sis', 3), ('ment', 5)
        ]
        for suffix, length in suffixes:
            if word.endswith(suffix) and len(word) > length + 2:
                return word[:-length]
        return word

# Stopwords Bahasa Indonesia
STOPWORDS = set(stopwords.words('indonesian'))

# Tambah stopwords tambahan yang sering muncul tapi tidak penting
CUSTOM_STOPWORDS = {
    'rt', 'url', 'https', 'http', 'www', 'com',
    'yg', 'dg', 'dgn', 'dlm', 'dr', 'dll', 'dst',
    'jd', 'jika', 'krn', 'karena', 'sdh', 'sudah',
    'utk', 'untuk', 'pd', 'pada', 'sm', 'sama',
    'dl', 'dan', 'di', 'ke', 'dari', 'dalam', 'ini'
}
STOPWORDS.update(CUSTOM_STOPWORDS)

# Variabel global untuk kamus slang
SLANG_DICT = {}
slang_loaded = False
import os

def load_slang():
    global SLANG_DICT, slang_loaded
    if slang_loaded:
        return
    try:
        slang_path = 'slangword.csv'
        if os.path.exists(slang_path):
            df_slang = pd.read_csv(slang_path)
            for _, row in df_slang.iterrows():
                baku = str(row['Kata Baku']).strip().lower()
                tidak_baku = str(row['Kata Tidak Baku']).strip().lower()
                SLANG_DICT[tidak_baku] = baku
        slang_loaded = True
        logger.info(f"Berhasil memuat {len(SLANG_DICT)} kata slang.")
    except Exception as e:
        logger.error(f"Gagal memuat kamus slang: {e}")

def normalize_slang(text):
    """
    Normalisasi kata slang menjadi kata baku.
    """
    if not isinstance(text, str):
        return ""
    load_slang()
    words = text.split()
    normalized = [SLANG_DICT.get(word, word) for word in words]
    return ' '.join(normalized)


def clean_text(text):
    """
    Cleansing: Hapus noise dari teks.

    Args:
        text: Teks asli

    Returns:
        Teks yang sudah dibersihkan
    """
    if not isinstance(text, str):
        return ""

    # Hapus URL
    text = re.sub(r'http\S+|www\.\S+', '', text)

    # Hapus mention (@username)
    text = re.sub(r'@\w+', '', text)

    # Hapus hashtag (tapi kata-katanya tetap)
    text = re.sub(r'#(\w+)', r'\1', text)

    # Hapus emoji dan karakter khusus
    text = re.sub(r'[^\w\s]', ' ', text)

    # Hapus extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def case_folding(text):
    """
    Case folding: Ubah semua ke lowercase.

    Args:
        text: Teks yang sudah dibersihkan

    Returns:
        Teks lowercase
    """
    return text.lower()


def tokenize(text):
    """
    Tokenisasi: Pecah teks jadi kata-kata.

    Args:
        text: Teks

    Returns:
        List kata-kata
    """
    return word_tokenize(text)


def remove_stopwords(tokens):
    """
    Hapus stopwords dari tokens.

    Args:
        tokens: List kata-kata

    Returns:
        List kata-kata tanpa stopwords
    """
    return [word for word in tokens if word not in STOPWORDS and len(word) > 2]


def stemming(tokens):
    """
    Stemming: Reduksi kata ke bentuk dasar (Bahasa Indonesia).

    Args:
        tokens: List kata-kata

    Returns:
        List kata yang sudah di-stem
    """
    if USE_SASTRAWI:
        # Stemming seluruh teks sekaligus lebih cepat dengan Sastrawi
        text_stemmed = stemmer.stem(' '.join(tokens))
        return text_stemmed.split()
    else:
        return [simple_stem(word) for word in tokens]


def preprocess_text(text):
    """
    Pipeline preprocessing lengkap untuk satu teks.

    Args:
        text: Teks asli

    Returns:
        Teks yang sudah dipreprocess (string, bukan list)
    """
    # 1. Cleansing
    text = clean_text(text)

    # 2. Case folding
    text = case_folding(text)
    
    # 3. Normalisasi Slangword
    text = normalize_slang(text)

    # 4. Tokenisasi
    tokens = tokenize(text)

    # 4. Stopword removal
    tokens = remove_stopwords(tokens)

    # 5. Stemming
    tokens = stemming(tokens)

    # Join kembali jadi string
    return ' '.join(tokens)


def preprocess_dataframe(
    df,
    text_column='content',
    output_column='clean_text'
):
    """
    Preprocess seluruh DataFrame.

    Args:
        df: DataFrame dengan data mentah
        text_column: Nama kolom yang berisi teks
        output_column: Nama kolom output untuk teks yang sudah dipreprocess

    Returns:
        DataFrame dengan kolom baru hasil preprocessing
    """
    logger.info(f"Memproses {len(df)} data...")

    # Copy untuk tidak modify dataframe asli
    df = df.copy()

    # Apply preprocessing
    df[output_column] = df[text_column].apply(preprocess_text)

    # Remove rows dengan teks kosong
    df = df[df[output_column].str.len() > 0]

    logger.info(f"Selesai! {len(df)} data valid")

    return df


def add_word_count(df, text_column='clean_text'):
    """
    Tambah kolom word count.

    Args:
        df: DataFrame
        text_column: Nama kolom teks

    Returns:
        DataFrame dengan kolom word_count
    """
    df = df.copy()
    df['word_count'] = df[text_column].apply(lambda x: len(x.split()))
    return df


if __name__ == "__main__":
    # Contoh penggunaan
    print("=== Preprocessing Test ===")

    sample_texts = [
        "MBG @mentioned corruption case https://example.com #korupsi",
        "Dadan Hindayana ditahan karena korupsi dana BGN!!!",
        "Makan Bergizi Gratis sangat bagus untuk anak sekolah 🙏",
    ]

    for text in sample_texts:
        cleaned = preprocess_text(text)
        print(f"Asli: {text}")
        print(f"Clean: {cleaned}")
        print("---")

