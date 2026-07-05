"""Resampling page."""

import os
import sys

# Ensure project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
from src.resampling import random_oversample, random_undersample
from src.repositories import SentimentRepository


def show():
    st.header("Resampling")

    if 'data_labeled' not in st.session_state:
        st.session_state['data_labeled'] = None

    if st.session_state['data_labeled'] is None:
        repo = SentimentRepository()
        df = repo.get_all()
        if len(df) > 0:
            st.session_state['data_labeled'] = df

    if st.session_state['data_labeled'] is None:
        st.warning("Jalankan labeling dulu!")
        return

    df = st.session_state['data_labeled']
    st.bar_chart(df['sentiment'].value_counts())

    method = st.selectbox("Metode:", ["Tidak", "Oversampling", "Undersampling"])

    if method != "Tidak" and st.button("Jalankan", type="primary"):
        with st.spinner("Memproses..."):
            if method == "Oversampling":
                df_resampled = random_oversample(df)
            else:
                df_resampled = random_undersample(df)
            st.session_state['data_labeled'] = df_resampled
        st.success("Selesai!")
        st.bar_chart(df_resampled['sentiment'].value_counts())
