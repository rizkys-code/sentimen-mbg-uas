"""Home page."""

import streamlit as st


def show():
    st.header("Selamat Datang")

    st.subheader("Tentang Project")
    st.write("""
    **Analisis Sentimen** menggunakan **KNN** untuk program **MBG**.

    **Pipeline:**
    1. Upload & Preprocessing
    2. Pelabelan (Manual/Rule-Based/Lexicon)
    3. Feature Extraction (TF-IDF)
    4. Training KNN
    5. Evaluasi
    """)

    st.subheader("Status")
    try:
        import os
        import sys
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        from src.repositories import PreprocessingRepository, SentimentRepository
        repo_prep = PreprocessingRepository()
        repo_sent = SentimentRepository()
        st.metric("Preprocessed", repo_prep.count())
        st.metric("Labeled", repo_sent.count())
    except Exception as e:
        st.warning(f"Database error: {e}")
