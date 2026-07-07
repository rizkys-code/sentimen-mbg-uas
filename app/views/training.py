"""Training KNN page."""

import os
import sys

# Ensure project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score


def show():
    st.header("Training KNN")

    if st.session_state.get('features') is None:
        st.warning("Jalankan feature extraction dulu!")
        return

    st.subheader("Konsep dan Rumus KNN")
    st.markdown("""
    **K-Nearest Neighbors (KNN)** memprediksi kelas data uji dengan mencari sejumlah *K* data latih terdekat (neighbors).
    Pada sistem ini, karena kita berurusan dengan data teks (TF-IDF/Count Vectorizer), jarak antar dokumen diukur menggunakan **Cosine Distance**.
    
    **1. Cosine Similarity & Distance**
    """)
    st.latex(r"Cosine\ Similarity(A, B) = \frac{A \cdot B}{||A|| \times ||B||}")
    st.latex(r"Cosine\ Distance(A, B) = 1 - Cosine\ Similarity(A, B)")
    
    st.markdown("""
    **2. Prediksi Kelas Berdasarkan Bobot (Distance Weighting)**
    Sistem menggunakan bobot *distance*, yang berarti tetangga dengan jarak yang lebih dekat akan memiliki pengaruh atau bobot yang lebih besar saat menentukan kelas.
    """)
    st.latex(r"\hat{y} = \arg\max_{c} \sum_{i \in N_k(x), y_i = c} \frac{1}{Distance(x, x_i)}")
    st.divider()

    k = st.number_input("Nilai K:", 1, 50, st.session_state.get('best_k', 5))
    tune_k = st.checkbox("Auto-tune K", value=True)

    if st.button("Train Model", type="primary"):
        with st.spinner("Training..."):
            feat = st.session_state['features']
            
            # Using specific parameters
            knn = KNeighborsClassifier(n_neighbors=k, weights='distance', metric='cosine')
            knn.fit(feat['X_train'], feat['y_train'])
            
            st.session_state['model'] = knn
            st.session_state['k_used'] = k
            
            if tune_k:
                # Hitung CV folds berdasarkan jumlah minimum per kelas
                y_train = feat['y_train']
                min_class_size = min(np.bincount(y_train))
                cv_folds = max(2, min(min_class_size, 5))  # 2-5 folds

                best_score = 0
                best_k = k
                for kk in range(3, 21, 2):
                    m = KNeighborsClassifier(n_neighbors=kk, weights='distance', metric='cosine')
                    scores = cross_val_score(m, feat['X_train'], feat['y_train'], cv=cv_folds)
                    if scores.mean() > best_score:
                        best_score = scores.mean()
                        best_k = kk
                
                st.session_state['best_k'] = best_k
                st.session_state['cv_folds'] = cv_folds
                st.session_state['best_score'] = best_score
                
                # Fit final model with best K if auto-tune is on
                knn_best = KNeighborsClassifier(n_neighbors=best_k, weights='distance', metric='cosine')
                knn_best.fit(feat['X_train'], feat['y_train'])
                st.session_state['model'] = knn_best
                st.session_state['k_used'] = best_k
            else:
                train_acc = knn.score(feat['X_train'], feat['y_train'])
                st.session_state['train_acc'] = train_acc
                
        st.success("Training Selesai!")

    # Jika model sudah ada di session state, tampilkan hasil dan contoh
    if st.session_state.get('model') is not None:
        knn = st.session_state['model']
        feat = st.session_state['features']
        k_used = st.session_state['k_used']
        
        col1, col2, col3 = st.columns(3)
        col1.metric("K yang Digunakan", k_used)
        if 'best_score' in st.session_state and tune_k:
            col2.metric("CV Folds", st.session_state['cv_folds'])
            col3.metric("CV Accuracy", f"{st.session_state['best_score']:.4f}")
        elif 'train_acc' in st.session_state:
            col2.metric("Train Accuracy", f"{st.session_state['train_acc']:.4f}")
            
        # Tampilkan Contoh Perhitungan KNN
        st.subheader("Contoh Data Real: Pencarian Tetangga Terdekat")
        st.caption(f"Mengambil 1 data dari set pengujian (X_test) untuk mencari {k_used} tetangga terdekat dari set pelatihan (X_train).")
        
        if feat['X_test'].shape[0] > 0:
            sample_idx = 0
            query = feat['X_test'][sample_idx]
            query_label = feat['y_test'][sample_idx]
            
            # Cari K tetangga
            distances, indices = knn.kneighbors(query, n_neighbors=k_used)
            
            query_label_name = feat['label_encoder'].inverse_transform([query_label])[0]
            
            st.markdown(f"**Data Uji yang Dianalisis (Label Sebenarnya: `{query_label_name}`)**")
            
            # Tampilkan beberapa fitur berbobot tertinggi dari data uji ini
            query_dense = query.toarray()[0]
            top_features_idx = query_dense.argsort()[::-1][:5]
            feature_names = feat['vectorizer'].get_feature_names_out()
            
            top_features_dict = {feature_names[i]: float(query_dense[i]) for i in top_features_idx if query_dense[i] > 0}
            st.write("Fitur dominan pada kalimat uji ini (misal hasil TF-IDF):")
            st.json(top_features_dict)
            
            st.write(f"**Tabel {k_used} Tetangga Terdekat yang Ditemukan di Data Latih:**")
            
            neighbors_data = []
            for d, idx in zip(distances[0], indices[0]):
                label_encoded = feat['y_train'][idx]
                label_name = feat['label_encoder'].inverse_transform([label_encoded])[0]
                neighbors_data.append({
                    "Indeks Data Latih": idx,
                    "Jarak Cosine (Distance)": d,
                    "Bobot Suara (1 / Distance)": (1.0 / d) if d > 0 else float('inf'),
                    "Label Kelas Tetangga": label_name
                })
            
            df_neighbors = pd.DataFrame(neighbors_data)
            st.dataframe(df_neighbors, use_container_width=True)
            
            st.info("💡 **Penjelasan:** Kelas untuk data uji ini diprediksi dari penjumlahan bobot masing-masing kelas pada tetangga di atas. Kelas dengan total bobot terbesar menjadi hasil prediksi akhir.")
