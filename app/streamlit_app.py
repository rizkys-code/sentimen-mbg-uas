"""
Streamlit App: Analisis Sentimen MBG
Person 3: Web Interface

Fitur:
- Upload data
- Preprocessing
- Labeling
- Feature Extraction
- Training KNN
- Evaluasi
- Visualisasi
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

# Title
st.title("🔍 Analisis Sentimen MBG (Makan Bergizi Gratis)")
st.markdown("""
**Topik:** Korupsi Dadan Hindayana (Kepala BGN)
**Algoritma:** K-Nearest Neighbors (KNN)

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
        "🐦 Crawling Twitter"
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
        program **MBG (Makan Bergizi Gratis)** terkait kasus korupsi
        **Dadan Hindayana** (Kepala BGN).
        """)

        st.subheader("📊 Pipeline Analisis")
        st.write("""
        1. **Crawling Data** - Mengambil data dari Twitter/berita
        2. **Preprocessing** - Cleaning, tokenisasi, stopword, stemming
        3. **Pelabelan** - Melabeli data (positif/netral/negatif)
        4. **Feature Extraction** - TF-IDF / CountVectorizer
        5. **Training KNN** - Melatih model KNN
        6. **Evaluasi** - Accuracy, Precision, Recall, F1-Score
        """)

    with col2:
        st.subheader("📌 Status Data")
        status_data = {
            "Data Mentah": st.session_state['data_raw'] is not None,
            "Data Preprocessed": st.session_state['data_processed'] is not None,
            "Data Labeled": st.session_state['data_labeled'] is not None,
            "Feature Extracted": st.session_state['features'] is not None,
            "Model Trained": st.session_state['model'] is not None,
        }

        for key, value in status_data.items():
            status_icon = "✅" if value else "❌"
            st.write(f"{status_icon} {key}")

        if st.button("🔄 Reset Semua Data"):
            st.session_state.clear()
            st.rerun()


# ============== UPLOAD DATA ==============
elif page == "📥 Upload Data":
    st.header("Upload Data Mentah")

    uploaded_file = st.file_uploader(
        "Pilih file CSV atau Excel:",
        type=['csv', 'xlsx'],
        help="File harus memiliki kolom 'content' atau 'text'"
    )

    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)

            st.session_state['data_raw'] = df

            st.success(f"✅ Berhasil load {len(df)} data!")

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📋 Preview Data")
                st.dataframe(df.head(10))

            with col2:
                st.subheader("📊 Info Data")
                st.write(f"**Total rows:** {len(df)}")
                st.write(f"**Columns:** {list(df.columns)}")

                # Check for content column
                text_cols = [col for col in df.columns if 'content' in col.lower() or 'text' in col.lower() or 'tweet' in col.lower()]
                if text_cols:
                    st.info(f"✅ Kolom teks terdeteksi: **{text_cols[0]}**")
                else:
                    st.warning("⚠️ Tidak ada kolom 'content'/'text'. Pastikan kolom teks ada!")

        except Exception as e:
            st.error(f"❌ Error: {e}")


# ============== PREPROCESSING ==============
elif page == "🔄 Preprocessing":
    st.header("Preprocessing Data")

    if st.session_state['data_raw'] is None:
        st.warning("⚠️ Silakan upload data dulu di halaman 'Upload Data'")
    else:
        st.subheader("Pengaturan Preprocessing")

        col1, col2 = st.columns(2)

        with col1:
            text_column = st.selectbox(
                "Pilih kolom teks:",
                st.session_state['data_raw'].columns.tolist()
            )

        with col2:
            st.write("**Langkah Preprocessing:**")
            st.write("""
            1. ✅ Cleansing (URL, mention, emoji)
            2. ✅ Case folding (lowercase)
            3. ✅ Tokenisasi
            4. ✅ Stopword removal
            5. ✅ Stemming (Sastrawi)
            """)

        if st.button("🚀 Jalankan Preprocessing", type="primary"):
            with st.spinner("Sedang preprocessing..."):
                df_processed = preprocessing.preprocess_dataframe(
                    st.session_state['data_raw'],
                    text_column=text_column,
                    output_column='clean_text'
                )

                # Add word count
                df_processed = preprocessing.add_word_count(df_processed)

                st.session_state['data_processed'] = df_processed

            st.success(f"✅ Preprocessing selesai! {len(df_processed)} data valid.")

            # Preview
            st.subheader("📋 Preview Hasil Preprocessing")
            
            # Preview step-by-step untuk streamlit
            def preprocess_step_by_step(text):
                """Preview setiap step preprocessing."""
                # Step 1: Cleansing
                cleansing = preprocessing.cleansing(text)
                # Step 2: Case Folding
                case_fold = preprocessing.case_folding(cleansing)
                # Step 3: Slangword
                slang = preprocessing.normalize_slang(case_fold)
                # Step 4: Punctuation
                punct = preprocessing.remove_punctuation(slang)
                # Step 5: Tokenization
                tokens = preprocessing.tokenize(punct)
                # Step 6: Stopword
                no_stop = preprocessing.remove_stopwords(tokens)
                # Step 7: Stemming
                stemmed = preprocessing.stemming(no_stop)
                return case_fold, cleansing, slang, punct, no_stop, stemmed

            # Generate preview
            preview_df = df_processed.head(10).copy()
            if 'id' not in preview_df.columns:
                preview_df.insert(0, 'id', range(1, len(preview_df) + 1))

            preview_df['data_mentah'] = preview_df[text_column]
            preview_results = preview_df['data_mentah'].astype(str).apply(preprocess_step_by_step)
            preview_df['p_cf'] = preview_results.apply(lambda x: x[0])
            preview_df['p_cleansing'] = preview_results.apply(lambda x: x[1])
            preview_df['p_slangword'] = preview_results.apply(lambda x: x[2])
            preview_df['p_punct'] = preview_results.apply(lambda x: x[3])
            preview_df['p_stopword'] = preview_results.apply(lambda x: ' '.join(x[4]))
            preview_df['p_stemming'] = preview_results.apply(lambda x: ' '.join(x[5]))
            preview_df['data_bersih'] = preview_df['clean_text']

            display_cols = [
                'id', 'data_mentah', 'p_cf', 'p_cleansing',
                'p_slangword', 'p_punct', 'p_stopword',
                'p_stemming', 'data_bersih'
            ]

            # Rename columns for a more readable UI
            rename_dict = {
                'id': 'ID',
                'data_mentah': 'Data Mentah',
                'p_cf': 'Case Folding',
                'p_cleansing': 'Cleansing',
                'p_slangword': 'Slangword',
                'p_punct': 'Punctuation',
                'p_stopword': 'Stopword',
                'p_stemming': 'Stemming',
                'data_bersih': 'Data Bersih'
            }

            st.dataframe(preview_df[display_cols].rename(columns=rename_dict))


# ============== PELABELAN ==============
elif page == "🏷️ Pelabelan":
    st.header("Pelabelan Data Sentimen")

    if st.session_state['data_processed'] is None:
        st.warning("⚠️ Silakan preprocessing dulu di halaman 'Preprocessing'")
    else:
        st.subheader("Metode Pelabelan")

        method = st.radio(
            "Pilih metode pelabelan:",
            ["🤖 Otomatis (Lexicon-Based)", "📝 Manual (Upload CSV)"]
        )

        if method == "🤖 Otomatis (Lexicon-Based)":
            st.info("""
            **Metode Lexicon-Based:**
            - Kata-kata positif (bagus, baik, sehat) → label **positif**
            - Kata-kata negatif (korupsi, salah, gagal) → label **negatif**
            - Lainnya → label **netral**
            """)

            if st.button("🚀 Jalankan Pelabelan Otomatis", type="primary"):
                with st.spinner("Sedang melabeli..."):
                    df_labeled = labeling.label_dataframe(
                        st.session_state['data_processed'],
                        text_column='clean_text',
                        label_column='sentiment'
                    )

                    st.session_state['data_labeled'] = df_labeled

                st.success("✅ Pelabelan selesai!")

                # Show distribution
                st.subheader("📊 Distribusi Sentimen")
                dist = df_labeled['sentiment'].value_counts()
                st.bar_chart(dist)

        else:
            st.warning("Fitur upload label manual belum diimplementasi.")


# ============== RESAMPLING ==============
elif page == "⚖️ Resampling":
    st.header("Resampling (Penanganan Ketidakseimbangan Kelas)")

    if st.session_state['data_labeled'] is None:
        st.warning("⚠️ Silakan labeli data dulu di halaman 'Pelabelan'")
    else:
        df = st.session_state['data_labeled']
        st.subheader("Distribusi Sebelum Resampling")
        dist_before = df['sentiment'].value_counts()
        st.bar_chart(dist_before)

        st.subheader("Pilih Metode Resampling")
        resample_method = st.selectbox(
            "Metode:",
            ["Tidak Resampling", "Random Oversampling", "Random Undersampling"]
        )

        if resample_method != "Tidak Resampling":
            if st.button("🚀 Jalankan Resampling", type="primary"):
                with st.spinner("Sedang resampling..."):
                    if resample_method == "Random Oversampling":
                        df_resampled = resampling.random_oversample(df)
                    elif resample_method == "Random Undersampling":
                        df_resampled = resampling.random_undersample(df)

                    st.session_state['data_labeled'] = df_resampled

                st.success("✅ Resampling selesai!")
                st.subheader("Distribusi Setelah Resampling")
                dist_after = df_resampled['sentiment'].value_counts()
                st.bar_chart(dist_after)


# ============== FEATURE EXTRACTION ==============
elif page == "📊 Feature Extraction":
    st.header("Feature Extraction")

    if st.session_state['data_labeled'] is None:
        st.warning("⚠️ Silakan labeli data dulu di halaman 'Pelabelan'")
    else:
        st.subheader("Pengaturan Fitur")

        col1, col2 = st.columns(2)

        with col1:
            method = st.selectbox(
                "Metode:",
                ["TF-IDF (Recommended)", "Count Vectorizer"]
            )

            max_features = st.slider(
                "Max Features:",
                min_value=1000,
                max_value=10000,
                value=5000,
                step=1000
            )

            ngram = st.multiselect(
                "N-gram Range:",
                options=[(1, 1), (1, 2), (1, 3), (2, 2), (2, 3)],
                default=[(1, 2)]
            )
            ngram = ngram[0] if ngram else (1, 2)

        with col2:
            test_size = st.slider(
                "Test Size (%):",
                min_value=10,
                max_value=40,
                value=20
            ) / 100

            st.write(f"**Train:** {(1-test_size)*100:.0f}% | **Test:** {test_size*100:.0f}%")

        if st.button("🚀 Ekstrak Fitur & Split Data", type="primary"):
            with st.spinner("Sedang ekstrak fitur..."):
                df = st.session_state['data_labeled']

                # Encode labels
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                y = le.fit_transform(df['sentiment'])
                labels = le.classes_.tolist()

                # Extract features
                vectorizer_type = 'tfidf' if 'TF-IDF' in method else 'count'
                X, vectorizer = feature_extraction.extract_features(
                    df['clean_text'],
                    vectorizer_type=vectorizer_type,
                    max_features=max_features,
                    ngram_range=ngram
                )

                # Split
                X_train, X_test, y_train, y_test = feature_extraction.split_train_test(
                    X, pd.Series(y), test_size=test_size
                )

                st.session_state['features'] = {
                    'X_train': X_train,
                    'X_test': X_test,
                    'y_train': y_train,
                    'y_test': y_test,
                    'labels': labels,
                    'label_encoder': le
                }
                st.session_state['vectorizer'] = vectorizer

            st.success("✅ Feature extraction selesai!")

            # Show info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Features", X.shape[1])
            with col2:
                st.metric("Training Data", X_train.shape[0])
            with col3:
                st.metric("Test Data", X_test.shape[0])


# ============== TRAINING KNN ==============
elif page == "🧠 Training KNN":
    st.header("Training Model KNN")

    if st.session_state['features'] is None:
        st.warning("⚠️ Silakan ekstrak fitur dulu di halaman 'Feature Extraction'")
    else:
        st.subheader("Pengaturan KNN")

        col1, col2 = st.columns(2)

        with col1:
            k_value = st.number_input(
                "Nilai K (neighbors):",
                min_value=1,
                max_value=50,
                value=5
            )

            tune_k = st.checkbox("🔧 Auto-tune K (cari K terbaik)", value=True)

        with col2:
            st.write("**Parameter Lain:**")
            weights = st.selectbox("Weights:", ["distance", "uniform"])
            metric = st.selectbox("Distance Metric:", ["cosine", "euclidean", "manhattan"])

        if st.button("🚀 Train Model", type="primary"):
            with st.spinner("Sedang training..."):
                features = st.session_state['features']

                # Create model
                knn = knn_model.SentimentKNN(n_neighbors=k_value)

                # Train
                result = knn.train(
                    features['X_train'],
                    features['y_train'],
                    tune_k=tune_k,
                    k_range=range(3, 21, 2),
                    cv=5
                )

                st.session_state['model'] = knn

            st.success("✅ Training selesai!")

            # Show result
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Best K", result['best_k'])
            with col2:
                st.metric("Train Accuracy", f"{result['train_accuracy']:.4f}")
            with col3:
                if result['cv_accuracy']:
                    st.metric("CV Accuracy", f"{result['cv_accuracy']:.4f}")


# ============== EVALUASI ==============
elif page == "📈 Evaluasi Model":
    st.header("Evaluasi Model")

    if st.session_state['model'] is None or st.session_state['features'] is None:
        st.warning("⚠️ Silakan train model dulu di halaman 'Training KNN'")
    else:
        features = st.session_state['features']
        model = st.session_state['model']
        le = features.get('label_encoder')

        # Predict on test set
        with st.spinner("Menghitung evaluasi..."):
            y_pred = model.predict(features['X_test'])
            y_test = features['y_test']

        # Convert back to string labels for display
        if le:
            labels = list(le.classes_)
            y_test_labels = le.inverse_transform(y_test)
            y_pred_labels = le.inverse_transform(y_pred)
        else:
            labels = features['labels']
            y_test_labels = y_test
            y_pred_labels = y_pred

        # Evaluate
        result = evaluation.evaluate_model(
            y_test_labels,
            y_pred_labels,
            labels=labels
        )

        st.session_state['eval_result'] = result

        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{result['accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{result['precision']:.4f}")
        with col3:
            st.metric("Recall", f"{result['recall']:.4f}")
        with col4:
            st.metric("F1-Score", f"{result['f1_score']:.4f}")

        # Tabs for visualizations
        tab1, tab2 = st.tabs(["📊 Confusion Matrix", "📈 Distribusi"])

        with tab1:
            fig = evaluation.plot_confusion_matrix(result)
            st.pyplot(fig)

        with tab2:
            fig2 = evaluation.plot_class_distribution(y_test_labels, labels)
            st.pyplot(fig2)

        # Classification report
        st.subheader("📋 Classification Report")
        report_df = pd.DataFrame(result['classification_report']).transpose()
        st.dataframe(report_df)


# ============== CRAWLING TWITTER ==============
elif page == "🐦 Crawling Twitter":
    st.header("Crawling Data dari Twitter")

    st.info("""
    **Catatan:** Untuk crawling Twitter/X, butuh library `snscrape`.
    Bisa juga menggunakan alternatif lain seperti:
    - Twitter API (butuh credentials)
    - Browser automation (Selenium)
    """)

    col1, col2 = st.columns(2)

    with col1:
        keyword = st.text_input(
            "Keyword Pencarian:",
            value="Makan Bergizi Gratis Dadan Hindayana"
        )

        max_tweets = st.number_input(
            "Jumlah Tweet:",
            min_value=10,
            max_value=10000,
            value=500
        )

    with col2:
        since_days = st.number_input(
            "Ambil tweet dari (hari):",
            min_value=1,
            max_value=365,
            value=30
        )

    if st.button("🚀 Mulai Crawling", type="primary"):
        if 'snscrape' not in sys.modules:
            st.warning("⚠️ snscrape belum terinstall. Install dulu dengan: `pip install snscrape`")
        else:
            with st.spinner(f"Melakukan crawling {max_tweets} tweet..."):
                df_crawled = crawl_twitter(
                    keyword=keyword,
                    max_tweets=max_tweets,
                    since_days=since_days
                )

                if len(df_crawled) > 0:
                    st.session_state['data_raw'] = df_crawled
                    st.success(f"✅ Berhasil crawl {len(df_crawled)} tweet!")

                    # Preview
                    st.dataframe(df_crawled.head(10))

                    # Download button
                    csv = df_crawled.to_csv(index=False)
                    st.download_button(
                        "📥 Download CSV",
                        csv,
                        f"tweets_{keyword[:20].replace(' ', '_')}.csv",
                        "text/csv"
                    )
                else:
                    st.error("❌ Gagal crawl data. Check keyword atau koneksi internet.")


# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray;">
    Dibuat dengan ❤️ untuk tugas Analisis Sentimen<br>
    © 2026 - Tim 16 UAS
</div>
""", unsafe_allow_html=True)
