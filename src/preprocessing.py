"""
Modul Preprocessing - DATASET MBG
Load slang & stopwords dari Database MySQL

Pipeline:
1. Cleansing (URL, Mention, Emoji)
2. Case Folding
3. Slangword Normalization (dari DB)
4. Punctuation Removal
5. Tokenization
6. Stopword Removal (dari DB)
7. Stemming (Sastrawi)
"""

import re
import nltk
from nltk.tokenize import word_tokenize
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# KONFIGURASI DATABASE
# ============================================================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'db_mbg'
}

# ============================================================
# SETUP SASTRAWI STEMMER
# ============================================================
USE_SASTRAWI = False
stemmer = None

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    stem_factory = StemmerFactory()
    stemmer = stem_factory.create_stemmer()
    USE_SASTRAWI = True
    logger.info("✅ Sastrawi loaded")
except ImportError:
    logger.warning("⚠️ Sastrawi not found, stemming disabled")

# ============================================================
# GLOBAL VARIABLES
# ============================================================
STOPWORDS = set()
SLANG_DICT = {}
_db_loaded = False

# ============================================================
# LOAD FROM DATABASE
# ============================================================

def load_from_database():
    """Load slangwords dan stopwords dari database MySQL."""
    global STOPWORDS, SLANG_DICT, _db_loaded

    if _db_loaded:
        return

    try:
        import mysql.connector
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()

        # Load slangwords
        cursor.execute("SELECT kata_tidak_baku, kata_baku FROM slangword")
        for row in cursor.fetchall():
            SLANG_DICT[str(row[0])] = str(row[1])

        # Load stopwords
        cursor.execute("SELECT kata FROM stopword")
        for row in cursor.fetchall():
            STOPWORDS.add(str(row[0]))

        cursor.close()
        conn.close()

        _db_loaded = True
        logger.info(f"✅ Loaded from DB: {len(SLANG_DICT)} slang, {len(STOPWORDS)} stopwords")

    except Exception as e:
        logger.warning(f"⚠️ DB error: {e}")
        logger.warning("⚠️ Using empty dictionaries")
        _db_loaded = True

# Load saat module diimport
load_from_database()

# ============================================================
# NLTK DOWNLOAD
# ============================================================
def ensure_nltk_resources():
    """Download NLTK resources dengan fallback."""
    import nltk
    resources = [
        ('tokenizers/punkt_tab', 'punkt_tab'),
        ('tokenizers/punkt', 'punkt'),
        ('tokenizers/punkt/stopwords', 'stopwords'),
    ]

    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                # Coba download
                nltk.download(name.split('/')[-1], quiet=True)
                logger.info(f"✅ NLTK '{name}' downloaded")
            except Exception as e:
                # Fallback: gunakan simple split jika tokenize gagal
                logger.warning(f"⚠️ NLTK '{name}' not available, using fallback")
                pass

ensure_nltk_resources()

# ============================================================
# PREPROCESSING FUNCTIONS
# ============================================================

def remove_urls(text):
    """Hapus URL."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r't\.co/\S+', '', text)
    return text


def remove_mentions(text):
    """Hapus @mention."""
    if not isinstance(text, str):
        return ""
    return re.sub(r'@\w+', '', text)


def extract_hashtag_words(text):
    """Ekstrak kata dari hashtag."""
    if not isinstance(text, str):
        return ""
    return re.sub(r'#(\w+)', r'\1', text)


def remove_emojis(text):
    """Hapus emoji."""
    if not isinstance(text, str):
        return ""
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001F5FF"  # symbols
        u"\U0001F680-\U0001F6FF"  # transport
        u"\U0001F1E0-\U0001F1FF"  # flags
        u"\U00002702-\U000027B0"  # dingbats
        u"\U000024C2-\U0001F251"  # enclosed
        u"\U0001f926-\U0001f937"  # gestures
        u"\U00010000-\U0010ffff"  # supplementary
        "]+", flags=re.UNICODE)
    return emoji_pattern.sub(r'', text)


def remove_rt_prefix(text):
    """Hapus RT prefix."""
    if not isinstance(text, str):
        return ""
    return re.sub(r'^rt\s+', '', text, flags=re.IGNORECASE)


def cleansing(text):
    """Step 1: Cleansing (URL, mention, emoji, hashtag, RT)."""
    if not isinstance(text, str):
        return ""
    text = remove_urls(text)
    text = remove_rt_prefix(text)
    text = remove_mentions(text)
    text = extract_hashtag_words(text)
    text = remove_emojis(text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def case_folding(text):
    """Step 2: Case folding (lowercase)."""
    if not isinstance(text, str):
        return ""
    return text.lower()


def normalize_slang(text):
    """Step 3: Normalisasi slangword (dari DB)."""
    if not isinstance(text, str):
        return ""
    words = text.split()
    normalized = [SLANG_DICT.get(word, word) for word in words]
    return ' '.join(normalized)


def remove_punctuation(text):
    """Step 4: Hapus punctuation/symbol."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text):
    """Step 5: Tokenization dengan fallback."""
    if not isinstance(text, str):
        return []
    try:
        return word_tokenize(text)
    except Exception:
        # Fallback: split berdasarkan whitespace dan hapus kosong
        return [t for t in text.split() if t.strip()]


def remove_stopwords(tokens):
    """Step 6: Stopword removal (dari DB)."""
    if not isinstance(tokens, list):
        return []
    return [word for word in tokens if word not in STOPWORDS and len(word) > 2]


def stemming_process(tokens):
    """Step 7: Stemming (Sastrawi)."""
    if not isinstance(tokens, list):
        return []
    if USE_SASTRAWI and stemmer:
        text = ' '.join(tokens)
        stemmed = stemmer.stem(text)
        return stemmed.split()
    return tokens


# ============================================================
# MAIN PREPROCESSING
# ============================================================

def preprocess_text(text):
    """
    Pipeline preprocessing lengkap.

    Returns:
        dict dengan semua step untuk disimpan ke DB
    """
    if not isinstance(text, str):
        text = ""

    # Simpan setiap step
    result = {
        'data_mentah': text,
        'cf': '',
        'cleansing': '',
        'slangword': '',
        'rsimbol': '',
        'tokenisasi': '',
        'hasil_stopword': '',
        'stemming': '',
        'data_bersih': '',
        'word_count': 0
    }

    # Step 1: Cleansing
    result['cleansing'] = cleansing(text)

    # Step 2: Case Folding
    result['cf'] = case_folding(result['cleansing'])

    # Step 3: Slangword
    result['slangword'] = normalize_slang(result['cf'])

    # Step 4: Punctuation
    result['rsimbol'] = remove_punctuation(result['slangword'])

    # Step 5: Tokenization
    tokens = tokenize(result['rsimbol'])
    result['tokenisasi'] = ','.join(tokens)

    # Step 6: Stopword
    tokens_no_stop = remove_stopwords(tokens)
    result['hasil_stopword'] = ' '.join(tokens_no_stop)

    # Step 7: Stemming
    tokens_stemmed = stemming_process(tokens_no_stop)
    result['stemming'] = ' '.join(tokens_stemmed)

    # Result
    result['data_bersih'] = result['stemming']
    result['word_count'] = len(tokens_no_stop)

    return result


def preprocess_simple(text):
    """Preprocessing sederhana - return clean text saja."""
    result = preprocess_text(text)
    return result['data_bersih']


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("📝 PREPROCESSING TEST")
    print("=" * 60)
    print(f"📚 DB: {len(SLANG_DICT)} slang, {len(STOPWORDS)} stopwords")

    test = "Makan Bergizi Gratis @prabowo https://t.co/abc123 #MBG gak bagus!"
    result = preprocess_text(test)

    print(f"\n📌 Input: {test}")
    print(f"\n📋 Steps:")
    for key, val in result.items():
        print(f"   {key:15}: {str(val)[:50]}...")
