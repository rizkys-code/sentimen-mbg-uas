"""
Modul Pelabelan Sentimen

Mendukung:
1. Manual Labeling
2. Rule-Based Labeling (tanpa dictionary)
3. Lexicon-Based Labeling (dari InSet + Custom MBG)

PERHATIAN: Lexicon-based menggunakan kombinasi:
- InSet (inset/positive.tsv & inset/negative.tsv)
- Custom MBG keywords (MBG_POSITIVE_WORDS, MBG_NEGATIVE_WORDS)
"""

import pandas as pd
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# CUSTOM MBG KEYWORDS
# ============================================================

# MBG-specific positive keywords dengan skor
MBG_POSITIVE_WORDS = {
    'bergizi': 3, 'sehat': 3, 'bermanfaat': 2, 'tepat sasaran': 3,
    'terobosan': 2, 'inovasi': 2, 'membantu': 2, 'dibantu': 2,
    'alhamdulillah': 2, 'syukur': 2, 'gratis': 1, 'kenyang': 2,
    'gizi': 2, 'protein': 2, 'susu': 1, 'tumbuh kembang': 3,
    'cegah stunting': 4, 'bebas stunting': 4, 'mencerdaskan': 3,
    'berkembang': 2, 'selamat': 2, 'lancar': 2, 'puas': 2, 'mantul': 2,
    'terima kasih': 2, 'bagus': 3, 'baik': 3, 'positif': 2, 'sukses': 3,
    'berhasil': 3, 'mantap': 3, 'keren': 3, 'enak': 3, 'sedap': 3,
    'lezat': 3, 'suka': 2, 'senang': 2
}

# MBG-specific negative keywords dengan skor
MBG_NEGATIVE_WORDS = {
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

# Neutral words
NEUTRAL_WORDS = {
    'dan', 'atau', 'dengan', 'untuk', 'pada', 'di', 'ke', 'dari',
    'adalah', 'itu', 'ini', 'yang', 'oleh', 'akan', 'sudah', 'telah',
    'ada', 'juga', 'masih', 'sekarang', 'hari', 'tanggal', 'bulan', 'tahun',
    'menu', 'nasi', 'sayur', 'lauk', 'piring', 'sendok', 'garpu', 'gelas',
    'sekolah', 'siswa', 'murid', 'guru', 'kepala sekolah', 'dinas', 'pemerintah',
    'program', 'kegiatan', 'pelaksanaan', 'anggaran', 'dana', 'makan', 'minum',
    'juta', 'miliar', 'triliun', 'rupiah', 'rp', 'mbg', 'bgn', 'anak', 'indonesia', 'orang', 'masyarakat'
}


# ============================================================
# RULE-BASED KEYWORDS (tanpa skor)
# ============================================================

POSITIVE_KEYWORDS = {
    'mendukung', 'dukung', 'sukses', 'berhasil', 'berhasilkan',
    'mantap', 'mantul', 'keren', 'bagus', 'good', 'oke', 'ok',
    'terima kasih', 'terima', 'kasih',
    'sehat', 'bergizi', 'gizi', 'bernutrisi', 'protein',
    'enak', 'sedap', 'lezat',
    'senang', 'syukur', 'bersyukur', 'alhamdulillah', 'happy',
    'bangga', 'gembira', 'girang', 'riang',
    'bermanfaat', 'membantu', 'bantu', 'berguna',
    'tepat', 'sasaran', 'efektif',
    'good', 'great', 'best', 'excellent', 'positive',
}

NEGATIVE_KEYWORDS = {
    'basi', 'busuk', 'kotor', 'jelek', 'buruk',
    'gagal', 'problems', 'problem', 'masalah', 'bermasalah', 'rusak', 'hancur',
    'kecewa', 'kesal', 'marah', 'sedih', 'galau', 'kesel', 'benci',
    'tidak', 'nggak', 'enggak', 'gak', 'ga', 'bukan', 'jangan', 'tak', 'niskala',
    'korupsi', 'kpk', 'ott', 'suap', 'gratifikasi', 'markup', 'fiktif', 'penyuapan', 'pencucian',
    'salah', 'keliru', 'bodoh', 'tolol', 'gila', 'parah', 'memalukan', 'malu',
    'kacau', 'chaos', 'ribut', 'rusuh',
}


# ============================================================
# LEXICON DICTIONARY
# ============================================================

lexicon_dict = {}
lexicon_loaded = False


def load_lexicon():
    """
    Load lexicon dari berbagai sumber:
    1. InSet Positive (inset/positive.tsv)
    2. InSet Negative (inset/negative.tsv)
    3. MBG Custom Positive (MBG_POSITIVE_WORDS)
    4. MBG Custom Negative (MBG_NEGATIVE_WORDS)
    5. Neutral Words (NEUTRAL_WORDS)
    """
    global lexicon_dict, lexicon_loaded

    if lexicon_loaded:
        return lexicon_dict

    logger.info("📚 Loading lexicon...")

    # 1. Load InSet Positive
    pos_path = 'inset/positive.tsv'
    if os.path.exists(pos_path):
        try:
            df_pos = pd.read_csv(pos_path, sep='\t')
            for _, row in df_pos.iterrows():
                word = str(row['word']).strip().lower()
                weight = int(row['weight'])
                lexicon_dict[word] = weight
            logger.info(f"  ✅ InSet Positive: {len(df_pos)} kata")
        except Exception as e:
            logger.error(f"  ❌ Gagal memuat {pos_path}: {e}")

    # 2. Load InSet Negative
    neg_path = 'inset/negative.tsv'
    if os.path.exists(neg_path):
        try:
            df_neg = pd.read_csv(neg_path, sep='\t')
            for _, row in df_neg.iterrows():
                word = str(row['word']).strip().lower()
                weight = int(row['weight'])
                lexicon_dict[word] = weight
            logger.info(f"  ✅ InSet Negative: {len(df_neg)} kata")
        except Exception as e:
            logger.error(f"  ❌ Gagal memuat {neg_path}: {e}")

    # 3. Add MBG Custom Positive (overwrite if exists)
    for word, weight in MBG_POSITIVE_WORDS.items():
        lexicon_dict[word] = weight
    logger.info(f"  ✅ MBG Positive: {len(MBG_POSITIVE_WORDS)} kata")

    # 4. Add MBG Custom Negative (overwrite if exists)
    for word, weight in MBG_NEGATIVE_WORDS.items():
        lexicon_dict[word] = weight
    logger.info(f"  ✅ MBG Negative: {len(MBG_NEGATIVE_WORDS)} kata")

    # 5. Add Neutral Words (Weight = 0)
    for word in NEUTRAL_WORDS:
        lexicon_dict[word] = 0
    logger.info(f"  ✅ Neutral Words: {len(NEUTRAL_WORDS)} kata")

    lexicon_loaded = True
    logger.info(f"  📊 Total lexicon: {len(lexicon_dict)} kata")

    return lexicon_dict


def get_sentiment_score(text: str) -> float:
    """
    Hitung sentiment score berdasarkan lexicon.

    Args:
        text: Teks yang sudah dipreprocess

    Returns:
        Skor sentimen numerik (positif > 0, netral = 0, negatif < 0)
    """
    load_lexicon()

    if not isinstance(text, str):
        return 0

    text_lower = text.lower()
    score = 0

    # Pisahkan phrase (multi-word) dan word (single-word)
    phrases = {k: v for k, v in lexicon_dict.items() if ' ' in k}
    words = {k: v for k, v in lexicon_dict.items() if ' ' not in k}

    # Cek phrases (n-grams) terlebih dahulu
    for phrase, weight in phrases.items():
        if phrase in text_lower:
            count = text_lower.count(phrase)
            score += weight * count
            # Hapus phrase dari teks agar tidak dihitung lagi
            text_lower = text_lower.replace(phrase, '')

    # Cek kata tunggal
    tokens = text_lower.split()
    for token in tokens:
        if token in words:
            score += words[token]

    return score


def lexicon_label(text: str) -> tuple:
    """
    Label teks dengan lexicon-based scoring.

    Returns:
        Tuple of (kategori, confidence)
    """
    score = get_sentiment_score(text)

    if score > 0:
        # Confidence: sigmoid-like scaling untuk hasil yang lebih intuitive
        # confidence = 0.5 + (score / (score + threshold)) * 0.5
        # threshold = 5 means score 5 -> 75% confidence, score 10 -> 83%, score 20 -> 90%
        threshold = 5
        confidence = 0.5 + (score / (score + threshold)) * 0.5
        return 'positif', round(min(confidence, 0.99), 2)

    elif score < 0:
        threshold = 5
        confidence = 0.5 + (abs(score) / (abs(score) + threshold)) * 0.5
        return 'negatif', round(min(confidence, 0.99), 2)

    else:
        return 'netral', 0.30


# ============================================================
# RULE-BASED LABELING
# ============================================================

def rule_based_label(text: str) -> tuple:
    """
    Rule-based labeling tanpa lexicon dictionary.

    Returns:
        Tuple of (kategori, confidence)
    """
    if not isinstance(text, str):
        return 'netral', 0.0

    text_lower = text.lower()
    words = set(text_lower.split())

    positive_score = 0
    negative_score = 0

    # Hitung skor berdasarkan keywords
    for word in words:
        if word in POSITIVE_KEYWORDS:
            positive_score += 1
        if word in NEGATIVE_KEYWORDS:
            negative_score += 1

    # Handle NEGATION
    negation_words = {'tidak', 'enggak', 'gak', 'ga', 'nggak', 'bukan', 'jangan', 'tak'}
    words_list = text_lower.split()
    for i, word in enumerate(words_list):
        if word in negation_words and i + 1 < len(words_list):
            next_word = words_list[i + 1]
            if next_word in POSITIVE_KEYWORDS:
                negative_score += 1.5
            elif next_word in NEGATIVE_KEYWORDS:
                positive_score += 0.5

    # Handle INTENSIFIER
    intensifier_words = {'sangat', 'banget', 'sekali', 'amat', 'terlalu'}
    for i, word in enumerate(words_list):
        if word in intensifier_words and i + 1 < len(words_list):
            next_word = words_list[i + 1]
            if next_word in POSITIVE_KEYWORDS:
                positive_score += 0.5
            elif next_word in NEGATIVE_KEYWORDS:
                negative_score += 0.5

    # Handle COMBINATION (korupsi + program = negatif)
    corruption_words = {'korupsi', 'kpk', 'ott', 'suap', 'markup'}
    program_words = {'makan', 'gratis', 'program', 'bergizi', 'mbg', 'bgn'}
    if corruption_words & words and program_words & words:
        negative_score += 2

    # Tentukan label
    total = positive_score + negative_score

    if total == 0:
        return 'netral', 0.3

    if positive_score > negative_score:
        confidence = positive_score / total
        return 'positif', round(min(confidence, 0.99), 2)

    elif negative_score > positive_score:
        confidence = negative_score / total
        return 'negatif', round(min(confidence, 0.99), 2)

    else:
        return 'netral', 0.4


# ============================================================
# MAIN FUNCTIONS
# ============================================================

def label_text(text: str, method='lexicon') -> str:
    """
    Label satu teks.

    Args:
        text: Teks
        method: 'lexicon' atau 'rule'

    Returns:
        'positif', 'netral', atau 'negatif'
    """
    if method == 'rule':
        label, _ = rule_based_label(text)
    else:
        label, _ = lexicon_label(text)
    return label


def label_dataframe(
    df: pd.DataFrame,
    text_column: str = 'data_bersih',
    label_column: str = 'kategori',
    confidence_column: str = 'confidence',
    method: str = 'lexicon'
) -> pd.DataFrame:
    """
    Labeli seluruh DataFrame.

    Args:
        df: DataFrame
        text_column: Nama kolom teks
        label_column: Nama kolom output label
        confidence_column: Nama kolom output confidence
        method: 'lexicon' atau 'rule'

    Returns:
        DataFrame dengan kolom label
    """
    logger.info(f"Melabeli {len(df)} data dengan {method}-based...")

    df = df.copy()

    if method == 'rule':
        results = df[text_column].apply(rule_based_label)
    else:
        results = df[text_column].apply(lexicon_label)

    df[label_column] = results.apply(lambda x: x[0])
    df[confidence_column] = results.apply(lambda x: x[1])

    distribusi = df[label_column].value_counts()
    logger.info(f"Distribusi label:\n{distribusi}")

    return df


def label_dataframe_rule_based(
    df: pd.DataFrame,
    text_column: str = 'data_bersih',
    label_column: str = 'kategori',
    confidence_column: str = 'confidence'
) -> pd.DataFrame:
    """Labeli DataFrame dengan rule-based."""
    return label_dataframe(df, text_column, label_column, confidence_column, method='rule')


def label_dataframe_lexicon(
    df: pd.DataFrame,
    text_column: str = 'data_bersih',
    label_column: str = 'kategori',
    confidence_column: str = 'confidence'
) -> pd.DataFrame:
    """Labeli DataFrame dengan lexicon-based."""
    return label_dataframe(df, text_column, label_column, confidence_column, method='lexicon')


# ============================================================
# DEMO
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print("📝 TEST PELABELAN SENTIMEN")
    print("=" * 70)

    # Load lexicon
    load_lexicon()

    test_texts = [
        "makan gizi gratis bagus untuk anak indonesia",
        "program mb g berhasil kurangi stunting",
        "makan bergizi gratis basi dan tidak sehat",
        "korupsi dana mb g triliunan rupiah",
        "pemerintah bahas anggaran program mb g di dprd",
        "tidak setuju dengan program ini",
        "alhamdulillah anak sekolah dapat makan sehat",
    ]

    print("\n📊 LEXICON-BASED:")
    for text in test_texts:
        label, confidence = lexicon_label(text)
        score = get_sentiment_score(text)
        emoji = "✅" if label == "positif" else ("❌" if label == "negatif" else "⚪")
        print(f"  {emoji} [{label:8}] ({confidence:.2f}) score:{score:+.0f} | {text}")

    print("\n📊 RULE-BASED:")
    for text in test_texts:
        label, confidence = rule_based_label(text)
        emoji = "✅" if label == "positif" else ("❌" if label == "negatif" else "⚪")
        print(f"  {emoji} [{label:8}] ({confidence:.2f}) | {text}")
