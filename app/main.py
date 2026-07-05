"""
Streamlit Main App
Entry point untuk Analisis Sentimen MBG
"""

import os
import sys

# Ensure project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
from views import (
    home, upload, preprocessing, labeling,
    resampling, feature, training,
    evaluation, hasil, database
)

st.set_page_config(page_title="Analisis Sentimen MBG", page_icon="🔍", layout="wide")

st.title("🔍 Analisis Sentimen MBG")
st.markdown("""
**Program:** Makan Bergizi Gratis (MBG)
**Algoritma:** K-Nearest Neighbors (KNN)
""")

st.sidebar.header("Menu")
page = st.sidebar.selectbox("Pilih Halaman:", [
    "Home", "Upload", "Preprocessing", "Labeling",
    "Resampling", "Feature Extraction", "Training KNN",
    "Evaluasi", "Hasil Analisis", "Database"
])

pages = {
    "Home": home, "Upload": upload, "Preprocessing": preprocessing,
    "Labeling": labeling, "Resampling": resampling,
    "Feature Extraction": feature, "Training KNN": training,
    "Evaluasi": evaluation, "Hasil Analisis": hasil, "Database": database
}

if page in pages:
    pages[page].show()
else:
    st.error("Halaman tidak ditemukan")

st.divider()
st.caption("Analisis Sentimen MBG © 2026")
