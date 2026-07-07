"""Training KNN page."""

import os
import sys

# Ensure project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score


def show():
    st.header("Training KNN")

    if st.session_state.get('features') is None:
        st.warning("Jalankan feature extraction dulu!")
        return

    k = st.number_input("Nilai K:", 1, 50, 5)
    tune_k = st.checkbox("Auto-tune K", value=True)

    if st.button("Train Model", type="primary"):
        with st.spinner("Training..."):
            feat = st.session_state['features']
            knn = KNeighborsClassifier(n_neighbors=k, weights='distance', metric='cosine')
            knn.fit(feat['X_train'], feat['y_train'])
            st.session_state['model'] = knn

            if tune_k:
                # Hitung CV folds berdasarkan jumlah minimum per kelas
                from sklearn.model_selection import StratifiedKFold
                import numpy as np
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
                st.metric("Best K", best_k)
                st.metric("CV Folds", cv_folds)
                st.metric("CV Accuracy", f"{best_score:.4f}")
            else:
                st.metric("K", k)
                train_acc = knn.score(feat['X_train'], feat['y_train'])
                st.metric("Train Accuracy", f"{train_acc:.4f}")
