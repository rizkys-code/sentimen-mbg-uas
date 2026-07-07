"""Labeling page."""

import os
import sys

# Ensure project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
from src.labeling import label_dataframe_lexicon, label_dataframe_rule_based
from src.repositories import PreprocessingRepository, SentimentRepository


def show():
    st.header("Pelabelan Sentimen")

    if 'manual_idx' not in st.session_state:
        st.session_state['manual_idx'] = 0
    if 'data_labeled' not in st.session_state:
        st.session_state['data_labeled'] = None
    if 'last_method' not in st.session_state:
        st.session_state['last_method'] = None

    repo_prep = PreprocessingRepository()
    df = repo_prep.get_all()

    if len(df) == 0:
        st.warning("Jalankan preprocessing dulu!")
        return

    st.write(f"**Total data:** {len(df)}")
    tab1, tab2, tab3 = st.tabs(["Manual", "Rule-Based", "Lexicon"])

    # MANUAL
    with tab1:
        st.subheader("Manual Labeling")
        idx = st.session_state['manual_idx']

        if idx < len(df):
            row = df.iloc[idx]
            st.write(f"**Tweet #{idx + 1}/{len(df)}**")
            st.text_area("Teks:", row.get('data_mentah', ''), height=80, disabled=True)

            c1, c2, c3 = st.columns(3)
            if c1.button("Positif", use_container_width=True):
                row_id = int(df.iloc[idx]['id'])  # Ambil ID langsung dari row
                repo_prep.update_sentiment(row_id, 'positif')
                st.session_state['data_labeled'] = repo_prep.get_all()
                st.session_state['last_method'] = 'manual'
                st.session_state['manual_idx'] += 1
                st.rerun()
            if c2.button("Netral", use_container_width=True):
                row_id = int(df.iloc[idx]['id'])  # Ambil ID langsung dari row
                repo_prep.update_sentiment(row_id, 'netral')
                st.session_state['data_labeled'] = repo_prep.get_all()
                st.session_state['last_method'] = 'manual'
                st.session_state['manual_idx'] += 1
                st.rerun()
            if c3.button("Negatif", use_container_width=True):
                row_id = int(df.iloc[idx]['id'])  # Ambil ID langsung dari row
                repo_prep.update_sentiment(row_id, 'negatif')
                st.session_state['data_labeled'] = repo_prep.get_all()
                st.session_state['last_method'] = 'manual'
                st.session_state['manual_idx'] += 1
                st.rerun()

            col_p, col_r, col_s = st.columns(3)
            if col_p.button("Prev") and idx > 0:
                st.session_state['manual_idx'] -= 1
                st.rerun()
            if col_r.button("Reset"):
                st.session_state['manual_idx'] = 0
                st.rerun()
            if col_s.button("Skip"):
                st.session_state['manual_idx'] += 1
                st.rerun()
        else:
            # Cek apakah ada data yang sudah dilabeli
            labeled_count = df['kategori'].notna().sum()
            total_count = len(df)

            st.success(f"Semua sudah dilabeli! ({labeled_count}/{total_count})")

            if labeled_count == 0:
                st.warning("Belum ada data yang dilabeli!")
            elif st.button("Simpan ke DB", type="primary"):
                repo_sent = SentimentRepository()
                with st.spinner("Menyimpan..."):
                    if repo_sent.insert_batch(df, 'manual'):
                        st.success("Berhasil disimpan ke database!")
                    else:
                        st.error("Gagal menyimpan ke database!")

    # RULE-BASED
    with tab2:
        st.subheader("Rule-Based Labeling")
        if st.button("Jalankan Rule-Based", type="primary"):
            with st.spinner("Melabeli..."):
                df_labeled = label_dataframe_rule_based(df)
                st.session_state['data_labeled'] = df_labeled
                st.session_state['last_method'] = 'rule'

        if st.session_state.get('data_labeled') is not None and st.session_state.get('last_method') == 'rule':
            df_labeled = st.session_state['data_labeled']
            dist = df_labeled['kategori'].value_counts()
            st.bar_chart(dist)

            if st.button("Simpan Rule-Based ke DB"):
                repo_sent = SentimentRepository()
                if repo_sent.insert_batch(df_labeled, 'rule'):
                    st.success("Berhasil disimpan ke database!")
                else:
                    st.error("Gagal menyimpan ke database!")

    # LEXICON
    with tab3:
        st.subheader("Lexicon-Based Labeling")
        if st.button("Jalankan Lexicon", type="primary"):
            with st.spinner("Melabeli..."):
                df_labeled = label_dataframe_lexicon(df)
                st.session_state['data_labeled'] = df_labeled
                st.session_state['last_method'] = 'lexicon'

        if st.session_state.get('data_labeled') is not None and st.session_state.get('last_method') == 'lexicon':
            df_labeled = st.session_state['data_labeled']
            dist = df_labeled['kategori'].value_counts()
            st.bar_chart(dist)
            for s in ['positif', 'netral', 'negatif']:
                if s in dist:
                    pct = dist[s] / len(df_labeled) * 100
                    st.write(f"**{s.upper()}:** {dist[s]} ({pct:.1f}%)")

            if st.button("Simpan Lexicon ke DB"):
                repo_sent = SentimentRepository()
                if repo_sent.insert_batch(df_labeled, 'lexicon'):
                    st.success("Berhasil disimpan ke database!")
                else:
                    st.error("Gagal menyimpan ke database!")
