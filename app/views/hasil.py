"""Hasil Analisis page."""

import os
import sys

# Ensure project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
import pandas as pd
from src.repositories import SentimentRepository


def show():
    st.header("Hasil Analisis Sentimen")

    repo = SentimentRepository()
    dist = repo.get_distribution()
    total = sum(dist.values())

    if total == 0:
        st.warning("Jalankan labeling dulu!")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Total", total)
    c2.metric("Positif", dist.get('positif', 0))
    c3.metric("Negatif", dist.get('negatif', 0))

    st.divider()
    st.bar_chart(pd.DataFrame({
        'Sentimen': list(dist.keys()),
        'Jumlah': list(dist.values())
    }).set_index('Sentimen'))

    st.divider()
    st.subheader("Detail Persentase")

    for s in ['positif', 'netral', 'negatif']:
        if s in dist:
            pct = dist[s] / total * 100
            st.write(f"**{s.upper()}:** {dist[s]} ({pct:.1f}%)")

    st.divider()
    st.subheader("Kesimpulan")

    pos = dist.get('positif', 0) / total * 100
    neg = dist.get('negatif', 0) / total * 100

    if pos > neg:
        st.success(f"Domina: POSITIF ({pos:.1f}%)")
        st.info("Mayoritas tweet mendukung program MBG")
    else:
        st.success(f"Domina: NEGATIF ({neg:.1f}%)")
        st.info("Mayoritas tweet mengritik program MBG")
