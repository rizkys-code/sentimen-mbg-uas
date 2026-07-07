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

    # Handle jika dict kosong
    if not dist:
        st.warning("Belum ada data sentimen. Jalankan labeling dulu!")
        return

    total = sum(dist.values())

    if total == 0:
        st.warning("Data sentimen kosong. Jalankan labeling dulu!")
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

    # Urutkan distribusi dari terbesar ke terkecil
    sorted_dist = dict(sorted(dist.items(), key=lambda x: x[1], reverse=True))
    dominant = list(sorted_dist.keys())[0]  # Kategori dominan
    dominant_pct = sorted_dist[dominant] / total * 100

    if dominant == 'positif':
        st.success(f"Domina: POSITIF ({dominant_pct:.1f}%)")
        st.info("Mayoritas tweet mendukung program MBG")
    elif dominant == 'negatif':
        st.success(f"Domina: NEGATIF ({dominant_pct:.1f}%)")
        st.info("Mayoritas tweet mengritik program MBG")
    else:  # netral
        st.warning(f"Domina: NETRAL ({dominant_pct:.1f}%)")
        st.info("Mayoritas tweet bersifat netral/tidak Opinionated")

    # Tampilkan ranking
    st.markdown("**Ranking Kategori:**")
    for i, (kat, count) in enumerate(sorted_dist.items(), 1):
        pct = count / total * 100
        st.write(f"{i}. {kat.upper()}: {count} ({pct:.1f}%)")
