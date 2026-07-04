"""
Modul Preprocessing - OPTIMALISASI UNTUK DATASET MBG
Program: Makan Bergizi Gratis (MGB)

Pipeline Preprocessing:
1. Cleansing Awal (URL, Mention, Emoji)
2. Case Folding (Lowercase)
3. Slangword Normalization
4. Symbol/Punctuation Removal
5. Tokenization
6. Stopword Removal
7. Stemming (Sastrawi - Bahasa Indonesia)

Author: Tim Analisis Sentimen
"""

import re
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import logging
import os

# Download NLTK data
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

# ============================================================
# SETUP SASTRAWI STEMMER
# ============================================================
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    stemmer = StemmerFactory().create_stemmer()
    USE_SASTRAWI = True
    logger.info("✅ Menggunakan Sastrawi Indonesian Stemmer")
except ImportError:
    USE_SASTRAWI = False
    logger.warning("⚠️ Sastrawi tidak ditemukan, menggunakan Simple Stemmer")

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

# ============================================================
# STOPWORDS BAHASA INDONESIA
# ============================================================
STOPWORDS = set(stopwords.words('indonesian'))

# Stopwords tambahan yang sering muncul di tweet tapi tidak penting
CUSTOM_STOPWORDS = {
    'rt', 'url', 'https', 'http', 'www', 'com', 'co',
    'yg', 'dg', 'dgn', 'dlm', 'dr', 'dll', 'dst',
    'jd', 'jika', 'krn', 'karena', 'sdh', 'sudah',
    'utk', 'untuk', 'pd', 'pada', 'sm', 'sama',
    'dl', 'dan', 'di', 'ke', 'dari', 'dalam', 'ini',
    'itu', 'yang', 'dengan', 'untuk', 'pada', 'adalah',
    'akan', 'sudah', 'telah', 'ada', 'juga', 'masih',
    'sekarang', 'oleh', 'bisa', 'hanya', 'jadi', 'maka'
}
STOPWORDS.update(CUSTOM_STOPWORDS)

# ============================================================
# SLANGWORD DICTIONARY
# ============================================================
SLANG_DICT = {}
slang_loaded = False

def load_slang():
    """Load kamus slangword dari file CSV."""
    global SLANG_DICT, slang_loaded
    if slang_loaded:
        return
    try:
        slang_path = 'slangword.csv'
        if os.path.exists(slang_path):
            df_slang = pd.read_csv(slangword_path := slang_path)
            for _, row in df_slang.iterrows():
                baku = str(row['Kata Baku']).strip().lower()
                tidak_baku = str(row['Kata Tidak Baku']).strip().lower()
                SLANG_DICT[tidak_baku] = baku
        slang_loaded = True
        logger.info(f"✅ Berhasil memuat {len(SLANG_DICT)} kata slang.")
    except Exception as e:
        logger.error(f"❌ Gagal memuat kamus slang: {e}")

# ============================================================
# PREPROCESSING FUNCTIONS
# ============================================================

def remove_urls(text):
    """Hapus semua URL dari teks."""
    if not isinstance(text, str):
        return ""
    # Hapus URL http, https, www
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Hapus t.co links
    text = re.sub(r't\.co/\S+', '', text)
    return text


def remove_mentions(text):
    """Hapus semua @mention dari teks."""
    if not isinstance(text, str):
        return ""
    return re.sub(r'@\w+', '', text)


def extract_hashtag_words(text):
    """Ekstrak kata dari hashtag (#) agar tidak hilang."""
    if not isinstance(text, str):
        return ""
    # Ganti #hashtag dengan kata di dalamnya (tanpa #)
    text = re.sub(r'#(\w+)', r'\1', text)
    return text


def remove_emojis(text):
    """Hapus semua emoji dari teks."""
    if not isinstance(text, str):
        return ""
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001F5FF"  # symbols & pictographs
        u"\U0001F680-\U0001F6FF"  # transport & map symbols
        u"\U0001F1E0-\U0001F1FF"  # flags
        u"\U00002702-\U000027B0"  # dingbats
        u"\U000024C2-\U0001F251"  # enclosed characters
        u"\U0001f926-\U0001f937"  # gestures
        u"\U00010000-\U0010ffff"  # supplementary characters
        "]+", flags=re.UNICODE)
    return emoji_pattern.sub(r'', text)


def remove_rt_prefix(text):
    """Hapus prefix RT (Retweet)."""
    if not isinstance(text, str):
        return ""
    # Hapus "RT @" di awal tweet
    text = re.sub(r'^rt\s+', '', text, flags=re.IGNORECASE)
    return text


def cleansing(text):
    """
    Step 1: Cleansing Awal
    - Hapus URL
    - Hapus mention
    - Ekstrak hashtag words
    - Hapus emoji
    - Hapus RT prefix
    """
    if not isinstance(text, str):
        return ""

    # 1. Hapus URL
    text = remove_urls(text)

    # 2. Hapus RT prefix
    text = remove_rt_prefix(text)

    # 3. Hapus mention (@username)
    text = remove_mentions(text)

    # 4. Ekstrak kata dari hashtag (tetap simpan kata-katanya)
    text = extract_hashtag_words(text)

    # 5. Hapus emoji
    text = remove_emojis(text)

    # 6. Normalisasi whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def case_folding(text):
    """
    Step 2: Case Folding
    - Ubah semua ke lowercase
    """
    if not isinstance(text, str):
        return ""
    return text.lower()


def normalize_slang(text):
    """
    Step 3: Normalisasi Slangword
    - Konversi kata slang ke kata baku
    """
    if not isinstance(text, str):
        return ""
    load_slang()

    # Proses per kata
    words = text.split()
    normalized = [SLANG_DICT.get(word, word) for word in words]
    return ' '.join(normalized)


def remove_punctuation(text):
    """
    Step 4: Punctuation/Symbol Removal
    - Hapus semua karakter non-alfabet (kecuali spasi)
    """
    if not isinstance(text, str):
        return ""
    # Hapus semua karakter non-word kecuali spasi
    text = re.sub(r'[^\w\s]', ' ', text)
    # Normalisasi whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text):
    """
    Step 5: Tokenization
    - Pecah teks jadi kata-kata (tokens)
    """
    if not isinstance(text, str):
        return []
    return word_tokenize(text)


def remove_stopwords(tokens):
    """
    Step 6: Stopword Removal
    - Hapus kata-kata umum yang tidak penting
    - Minimum panjang 2 karakter
    """
    if not isinstance(tokens, list):
        return []
    return [word for word in tokens if word not in STOPWORDS and len(word) > 2]


def stemming(tokens):
    """
    Step 7: Stemming (Bahasa Indonesia)
    - Reduksi kata ke bentuk dasar
    """
    if not isinstance(tokens, list):
        return []

    if USE_SASTRAWI:
        # Stemming seluruh teks sekaligus lebih efisien
        text_stemmed = stemmer.stem(' '.join(tokens))
        return text_stemmed.split()
    else:
        return [simple_stem(word) for word in tokens]


# ============================================================
# MAIN PREPROCESSING PIPELINE
# ============================================================

def preprocess_text(text, verbose=False):
    """
    Pipeline Preprocessing Lengkap untuk Satu Teks

    Pipeline:
    1. Cleansing (URL, Mention, Emoji, Hashtag)
    2. Case Folding (Lowercase)
    3. Slangword Normalization
    4. Punctuation Removal
    5. Tokenization
    6. Stopword Removal
    7. Stemming (Bahasa Indonesia)

    Args:
        text: Teks asli (mentah)
        verbose: Jika True, tampilkan setiap step

    Returns:
        Teks yang sudah dipreprocess (string)
    """
    if verbose:
        print(f"  [0] Original  : {text[:80]}...")

    # Step 1: Cleansing
    text = cleansing(text)
    if verbose:
        print(f"  [1] Cleansing: {text[:80]}...")

    # Step 2: Case Folding
    text = case_folding(text)
    if verbose:
        print(f"  [2] Case Fold: {text[:80]}...")

    # Step 3: Slangword Normalization
    text = normalize_slang(text)
    if verbose:
        print(f"  [3] Slangword: {text[:80]}...")

    # Step 4: Punctuation Removal
    text = remove_punctuation(text)
    if verbose:
        print(f"  [4] Punctuation: {text[:80]}...")

    # Step 5: Tokenization
    tokens = tokenize(text)
    if verbose:
        print(f"  [5] Tokens   : {tokens}")

    # Step 6: Stopword Removal
    tokens = remove_stopwords(tokens)
    if verbose:
        print(f"  [6] Stopword : {tokens}")

    # Step 7: Stemming
    tokens = stemming(tokens)
    if verbose:
        print(f"  [7] Stemmed  : {tokens}")

    # Join kembali jadi string
    return ' '.join(tokens)


def preprocess_dataframe(
    df,
    text_column='content',
    output_column='clean_text'
):
    """
    Preprocess Seluruh DataFrame

    Args:
        df: DataFrame dengan data mentah
        text_column: Nama kolom yang berisi teks
        output_column: Nama kolom output untuk teks yang sudah dipreprocess

    Returns:
        DataFrame dengan kolom baru hasil preprocessing
    """
    logger.info(f"🔄 Memproses {len(df)} data...")

    # Copy untuk tidak modify dataframe asli
    df = df.copy()

    # Apply preprocessing
    df[output_column] = df[text_column].apply(preprocess_text)

    # Remove rows dengan teks kosong atau null
    df = df[df[output_column].str.len() > 0]
    df = df.dropna(subset=[output_column])

    logger.info(f"✅ Selesai! {len(df)} data valid")

    return df


def add_word_count(df, text_column='clean_text'):
    """
    Tambah Kolom Word Count

    Args:
        df: DataFrame
        text_column: Nama kolom teks

    Returns:
        DataFrame dengan kolom word_count
    """
    df = df.copy()
    df['word_count'] = df[text_column].apply(lambda x: len(str(x).split()))
    return df


# ============================================================
# DEMO / TEST
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print("📝 PREPROCESSING DEMO - DATASET MBG")
    print("=" * 70)

    sample_tweets = [
        "Makan Siang Bergizi Gratis sangat bagus untuk anak Indonesia! 🇮🇩",
        "@prabowo Program MBG membantu anak-anak kita tetap sehat dan berkembang",
        "Makan bergizi gratis di sekolah hari ini basi banget 😭",
        "Semoga program makan bergizi gratis ini tetap berlanjut ya amin",
        "https://t.co/abc123 @KemensosRI Pemerintah harus awasi distribusi MBG",
        "RT @berita_aktual Anak-anak dapat susu dan telur gratis, Alhamdulillah! 💪",
        "Menu MBG #MakanBergiziGratis di sekolahku enak dan bergizi 👍",
        "Program makan bergizi gratis gak bisa dipaksain ke semua anak",
    ]

    print("\n" + "-" * 70)
    for i, tweet in enumerate(sample_tweets, 1):
        print(f"\n📌 Tweet #{i}:")
        result = preprocess_text(tweet, verbose=True)
        print(f"  ✅ RESULT: {result}")
        print("-" * 70)
