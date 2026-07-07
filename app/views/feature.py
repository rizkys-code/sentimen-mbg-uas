"""Feature Extraction page."""

import os
import sys

# Ensure project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer


def show():
    st.header("Feature Extraction")

    if st.session_state.get('data_labeled') is None:
        st.warning("Jalankan resampling dulu!")
        return

    df = st.session_state['data_labeled']
    method = st.selectbox("Metode:", ["TF-IDF", "Count Vectorizer"])
    max_features = st.slider("Max Features:", 1000, 10000, 5000, 1000)
    test_size = st.slider("Test Size (%):", 10, 40, 20) / 100

    if st.button("Ekstrak Fitur", type="primary"):
        with st.spinner("Memproses..."):
            le = LabelEncoder()
            y = le.fit_transform(df['kategori'])

            if "TF-IDF" in method:
                vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
            else:
                vec = CountVectorizer(max_features=max_features, ngram_range=(1, 2))

            X = vec.fit_transform(df['data_bersih'])
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )

            st.session_state['features'] = {
                'X_train': X_train, 'X_test': X_test,
                'y_train': y_train, 'y_test': y_test,
                'label_encoder': le, 'vectorizer': vec,
                'X': X,
                'method': method
            }

        st.success("Selesai!")
        
    if st.session_state.get('features') is not None:
        features = st.session_state['features']
        X = features['X']
        X_train = features['X_train']
        X_test = features['X_test']
        vec = features['vectorizer']
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Features", X.shape[1])
        col2.metric("Train", X_train.shape[0])
        col3.metric("Test", X_test.shape[0])
        
        st.subheader(f"Sampel Matriks {features['method']}")
        st.caption("Menampilkan 10 data pertama dari matriks hasil ekstraksi fitur.")
        
        feature_names = vec.get_feature_names_out()
        sample_X = X[:10].toarray()
        
        df_features = pd.DataFrame(sample_X, columns=feature_names)
        st.dataframe(df_features, use_container_width=True)
        
        st.subheader("Daftar Fitur (Vocabulary)")
        st.caption(f"Menampilkan 100 fitur pertama dari total {len(feature_names)} fitur.")
        st.write(feature_names[:100])
