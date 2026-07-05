"""Database page."""

import os
import sys

# Ensure project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
from src.repositories import PreprocessingRepository, SentimentRepository


def show():
    st.header("Database")
    st.subheader("Statistik")

    repo_prep = PreprocessingRepository()
    repo_sent = SentimentRepository()

    c1, c2 = st.columns(2)
    c1.metric("Preprocessed", repo_prep.count())
    c2.metric("Labeled", repo_sent.count())
