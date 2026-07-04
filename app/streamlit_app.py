"""
Streamlit App: Analisis Sentimen MBG

Fitur:
- Upload data & Simpan ke Database
- Preprocessing (load slang/stopword dari DB)
- Pelabelan
- Feature Extraction
- Training KNN
- Evaluasi
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import preprocessing, labeling, feature_extraction, knn_model, evaluation, resampling
from src.crawling import crawl_twitter

# Page config
st.set_page_config(
    page_title="Analisis Sentimen MBG",
    page_icon="🔍",
    layout="wide"
)

# ============================================================
# KONFIGURASI DATABASE
# ============================================================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'db_mbg'
}

def get_db_connection():
    """Buat koneksi ke database MySQL."""
    try:
        # pyrefly: ignore [missing-import]
        import mysql.connector
        return mysql.connector.connect(**DB_CONFIG)
    except Exception as e:
        st.error(f"❌ Koneksi database gagal: {e}")
        return None

def save_to_database(df, text_column):
    """Simpan hasil preprocessing ke database."""
    conn = get_db_connection()
    if conn is None:
        return False

    try:
        cursor = conn.cursor()

        # Clear existing data
        cursor.execute("TRUNCATE TABLE preprocessing")

        # Insert each row
        batch_data = []
        total = len(df)
        progress_bar = st.progress(0)

        for idx, row in df.iterrows():
            # Get preprocessing result
            result = preprocessing.preprocess_text(str(row[text_column]))

            batch_data.append((
                result['data_mentah'],
                result['cf'],
                result['cleansing'],
                result['slangword'],
                result['rsimbol'],
                result['tokenisasi'],
                result['hasil_stopword'],
                result['stemming'],
                result['data_bersih'],
                result['word_count']
            ))

            # Insert in batches
            if len(batch_data) >= 50:
                cursor.executemany("""
                    INSERT INTO preprocessing (
                        data_mentah, cf, cleansing, slangword, rsimbol,
                        tokenisasi, hasil_stopword, stemming, data_bersih, word_count
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """, batch_data)
                conn.commit()
                batch_data = []

            # Update progress
            progress = (idx + 1) / total
            progress_bar.progress(progress)

        # Insert remaining
        if batch_data:
            cursor.executemany("""
                INSERT INTO preprocessing (
                    data_mentah, cf, cleansing, slangword, rsimbol,
                    tokenisasi, hasil_stopword, stemming, data_bersih, word_count
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, batch_data)
            conn.commit()

        cursor.close()
        conn.close()

        return True

    except Exception as e:
        st.error(f"❌ Error saat menyimpan ke database: {e}")
        if conn:
            conn.close()
        return False

def load_from_database():
    """Load data preprocessing dari database."""
    conn = get_db_connection()
    if conn is None:
        return None

    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM preprocessing")
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        cursor.close()
        conn.close()

        import pandas as pd
        df = pd.DataFrame(rows, columns=columns)
        return df

    except Exception as e:
        st.error(f"❌ Error saat load dari database: {e}")
        conn.close()
        return None

# ============================================================
# STREAMLIT APP
# ============================================================

# Title
st.title("🔍 Analisis Sentimen MBG (Makan Bergizi Gratis)")
st.markdown("""
**Topik:** Program Makan Bergizi Gratis (MBG)
**Algoritma:** K-Nearest Neighbors (KNN)
**Database:** MySQL (db_mbg)

---
""")

# Sidebar
st.sidebar.header("📋 Menu")
page = st.sidebar.selectbox(
    "Pilih Halaman:",
    [
        "🏠 Beranda",
        "📥 Upload Data",
        "🔄 Preprocessing",
        "🏷️ Pelabelan",
        "⚖️ Resampling",
        "📊 Feature Extraction",
        "🧠 Training KNN",
        "📈 Evaluasi Model",
        "🗄️ Database"
    ]
)

# Initialize session state
if 'data_raw' not in st.session_state:
    st.session_state['data_raw'] = None
if 'data_processed' not in st.session_state:
    st.session_state['data_processed'] = None
if 'data_labeled' not in st.session_state:
    st.session_state['data_labeled'] = None
if 'features' not in st.session_state:
    st.session_state['features'] = None
if 'vectorizer' not in st.session_state:
    st.session_state['vectorizer'] = None
if 'model' not in st.session_state:
    st.session_state['model'] = None
if 'eval_result' not in st.session_state:
    st.session_state['eval_result'] = None


# ============== BERANDA ==============
if page == "🏠 Beranda":
    st.header("Selamat Datang!")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📝 Tentang Project")
        st.write("""
        Project ini adalah implementasi **Analisis Sentimen** menggunakan algoritma
        **K-Nearest Neighbors (KNN)** untuk menganalisis sentimen publik terhadap
        program **MBG (Makan Bergizi Gratis)**.
        """)

        st.subheader("📊 Pipeline Analisis")
        st.write("""
        1. **Upload Data** - Upload CSV ke database
        2. **Preprocessing** - Cleaning, slang, stopword, stemming
        3. **Pelabelan** - Melabeli data (positif/netral/negatif)
        4. **Feature Extraction** - TF-IDF
        5. **Training KNN** - Melatih model
        6. **Evaluasi** - Accuracy, Precision, Recall, F1-Score
        """)

    with col2:
        st.subheader("📌 Status")
        db_count = load_from_database()
        st.write(f"**Preprocessing DB:** {len(db_count) if db_count is not None else 0} records")


# ============== UPLOAD DATA ==============
elif page == "📥 Upload Data":
    st.header("📥 Upload Data Mentah")

    uploaded_file = st.file_uploader(
        "Pilih file CSV:",
        type=['csv'],
        help="File harus memiliki kolom teks (content/text/full_text)"
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state['data_raw'] = df

            st.success(f"✅ Berhasil load {len(df)} data!")

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📋 Preview")
                st.dataframe(df.head(10))

            with col2:
                st.subheader("📊 Info")
                st.write(f"**Total rows:** {len(df)}")
                st.write(f"**Columns:** {list(df.columns)}")

                text_cols = [col for col in df.columns if 'content' in col.lower() or 'text' in col.lower() or 'tweet' in col.lower()]
                if text_cols:
                    st.info(f"✅ Kolom teks: **{text_cols[0]}**")
                else:
                    st.warning("⚠️ Tidak ada kolom teks!")

        except Exception as e:
            st.error(f"❌ Error: {e}")


# ============== PREPROCESSING ==============
elif page == "🔄 Preprocessing":
    st.header("🔄 Preprocessing Data")

    # Info about data source
    st.info("📚 Slang & Stopword diambil dari **Database MySQL**")

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"📊 Slang words: {len(preprocessing.SLANG_DICT)} kata")
    with col2:
        st.write(f"📊 Stopwords: {len(preprocessing.STOPWORDS)} kata")

    if st.session_state['data_raw'] is None:
        st.warning("⚠️ Upload data dulu di halaman 'Upload Data'")
    else:
        text_column = st.selectbox(
            "Pilih kolom teks:",
            st.session_state['data_raw'].columns.tolist()
        )

        st.write("**Langkah Preprocessing:**")
        st.write("""
        1. ✅ Cleansing (URL, mention, emoji, hashtag)
        2. ✅ Case Folding (lowercase)
        3. ✅ Slangword Normalization (dari DB)
        4. ✅ Punctuation Removal
        5. ✅ Tokenization
        6. ✅ Stopword Removal (dari DB)
        7. ✅ Stemming (Sastrawi)
        """)

        if st.button("🚀 Jalankan Preprocessing & Simpan ke DB", type="primary"):
            with st.spinner("Sedang preprocessing..."):
                # Save to database
                success = save_to_database(st.session_state['data_raw'], text_column)

                if success:
                    st.success("✅ Data tersimpan di database!")

                    # Load back from database
                    df_db = load_from_database()
                    if df_db is not None:
                        st.session_state['data_processed'] = df_db
                        st.success(f"✅ {len(df_db)} data siap diproses!")

                        # Preview
                        st.subheader("📋 Preview (dari Database)")
                        st.dataframe(df_db[['id', 'data_mentah', 'data_bersih', 'word_count']].head(10))
                else:
                    st.error("❌ Gagal menyimpan ke database")

        # Show data from database if exists
        st.subheader("📋 Data dari Database")
        if st.button("🔄 Refresh dari Database"):
            df_db = load_from_database()
            if df_db is not None and len(df_db) > 0:
                st.session_state['data_processed'] = df_db
                st.dataframe(df_db[['id', 'data_mentah', 'data_bersih']].head(20))
            else:
                st.info("Database masih kosong")


# ============== PELABELAN ==============
elif page == "🏷️ Pelabelan":
    st.header("🏷️ Pelabelan Data Sentimen")

    # Load from database if not in session
    if st.session_state['data_processed'] is None:
        df_db = load_from_database()
        if df_db is not None and len(df_db) > 0:
            st.session_state['data_processed'] = df_db
            st.info(f"📊 Data loaded dari database: {len(df_db)} records")
        else:
            st.warning("⚠️ Jalankan preprocessing dulu!")

    if st.session_state['data_processed'] is not None:
        df = st.session_state['data_processed']

        st.write(f"📊 Total data: {len(df)}")

        if st.button("🚀 Jalankan Pelabelan Otomatis", type="primary"):
            with st.spinner("Sedang melabeli..."):
                # Use data_bersih column for labeling
                df_labeled = labeling.label_dataframe(
                    df,
                    text_column='data_bersih',
                    label_column='sentiment'
                )

                st.session_state['data_labeled'] = df_labeled

            st.success("✅ Pelabelan selesai!")

            st.subheader("📊 Distribusi Sentimen")
            dist = df_labeled['sentiment'].value_counts()
            st.bar_chart(dist)

            st.dataframe(df_labeled[['id', 'data_bersih', 'sentiment']].head(20))
    else:
        st.warning("⚠️ Tidak ada data. Jalankan preprocessing dulu!")


# ============== RESAMPLING ==============
elif page == "⚖️ Resampling":
    st.header("⚖️ Resampling")

    if st.session_state['data_labeled'] is None:
        st.warning("⚠️ Jalankan pelabelan dulu!")
    else:
        df = st.session_state['data_labeled']
        st.subheader("Distribusi Sebelum")
        st.bar_chart(df['sentiment'].value_counts())

        method = st.selectbox(
            "Metode:",
            ["Tidak", "Random Oversampling", "Random Undersampling"]
        )

        if method != "Tidak":
            if st.button("🚀 Jalankan", type="primary"):
                with st.spinner("Sedang resampling..."):
                    if method == "Random Oversampling":
                        df_resampled = resampling.random_oversample(df)
                    else:
                        df_resampled = resampling.random_undersample(df)

                    st.session_state['data_labeled'] = df_resampled

                st.success("✅ Selesai!")
                st.bar_chart(df_resampled['sentiment'].value_counts())


# ============== FEATURE EXTRACTION ==============
elif page == "📊 Feature Extraction":
    st.header("📊 Feature Extraction")

    if st.session_state['data_labeled'] is None:
        st.warning("⚠️ Jalankan pelabelan dulu!")
    else:
        method = st.selectbox("Metode:", ["TF-IDF", "Count Vectorizer"])
        max_features = st.slider("Max Features:", 1000, 10000, 5000, 1000)
        test_size = st.slider("Test Size (%):", 10, 40, 20) / 100

        if st.button("🚀 Ekstrak Fitur", type="primary"):
            with st.spinner("Sedang ekstrak fitur..."):
                df = st.session_state['data_labeled']

                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                y = le.fit_transform(df['sentiment'])
                labels = le.classes_.tolist()

                vectorizer_type = 'tfidf' if 'TF-IDF' in method else 'count'
                X, vectorizer = feature_extraction.extract_features(
                    df['data_bersih'],
                    vectorizer_type=vectorizer_type,
                    max_features=max_features
                )

                X_train, X_test, y_train, y_test = feature_extraction.split_train_test(
                    X, pd.Series(y), test_size=test_size
                )

                st.session_state['features'] = {
                    'X_train': X_train, 'X_test': X_test,
                    'y_train': y_train, 'y_test': y_test,
                    'labels': labels, 'label_encoder': le
                }
                st.session_state['vectorizer'] = vectorizer

            st.success("✅ Selesai!")
            st.metric("Features", X.shape[1])
            st.metric("Train", X_train.shape[0])
            st.metric("Test", X_test.shape[0])


# ============== TRAINING KNN ==============
elif page == "🧠 Training KNN":
    st.header("🧠 Training Model KNN")

    if st.session_state['features'] is None:
        st.warning("⚠️ Jalankan feature extraction dulu!")
    else:
        k_value = st.number_input("Nilai K:", 1, 50, 5)
        tune_k = st.checkbox("Auto-tune K", value=True)

        if st.button("🚀 Train Model", type="primary"):
            with st.spinner("Sedang training..."):
                features = st.session_state['features']
                knn = knn_model.SentimentKNN(n_neighbors=k_value)
                result = knn.train(
                    features['X_train'], features['y_train'],
                    tune_k=tune_k, k_range=range(3, 21, 2), cv=5
                )
                st.session_state['model'] = knn

            st.success("✅ Training selesai!")
            st.metric("Best K", result['best_k'])
            st.metric("CV Accuracy", f"{result['cv_accuracy']:.4f}")


# ============== EVALUASI ==============
elif page == "📈 Evaluasi Model":
    st.header("📈 Evaluasi Model")

    if st.session_state['model'] is None or st.session_state['features'] is None:
        st.warning("⚠️ Train model dulu!")
    else:
        features = st.session_state['features']
        model = st.session_state['model']
        le = features['label_encoder']

        y_pred = model.predict(features['X_test'])
        y_test = features['y_test']

        labels = list(le.classes_)
        y_test_labels = le.inverse_transform(y_test)
        y_pred_labels = le.inverse_transform(y_pred)

        result = evaluation.evaluate_model(y_test_labels, y_pred_labels, labels=labels)
        st.session_state['eval_result'] = result

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{result['accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{result['precision']:.4f}")
        with col3:
            st.metric("Recall", f"{result['recall']:.4f}")
        with col4:
            st.metric("F1-Score", f"{result['f1_score']:.4f}")

        st.subheader("📊 Confusion Matrix")
        fig = evaluation.plot_confusion_matrix(result)
        st.pyplot(fig)


# ============== DATABASE ==============
elif page == "🗄️ Database":
    st.header("🗄️ Database")

    st.subheader("📊 Statistik")

    conn = get_db_connection()
    if conn:
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM slangword")
        slang_count = cursor.fetchone()[0]
        st.metric("Slang Words", slang_count)

        cursor.execute("SELECT COUNT(*) FROM stopword")
        stopword_count = cursor.fetchone()[0]
        st.metric("Stopwords", stopword_count)

        cursor.execute("SELECT COUNT(*) FROM preprocessing")
        prep_count = cursor.fetchone()[0]
        st.metric("Preprocessed Data", prep_count)

        cursor.close()
        conn.close()

        st.subheader("📋 Data Preprocessing")
        df = load_from_database()
        if df is not None:
            st.dataframe(df[['id', 'data_mentah', 'data_bersih', 'word_count']].head(20))


# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray;">
    Dibuat dengan ❤️ untuk tugas Analisis Sentimen<br>
    © 2026 - Tim 16 UAS
</div>
""", unsafe_allow_html=True)
