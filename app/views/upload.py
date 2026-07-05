"""Upload page."""

import streamlit as st
import pandas as pd

if 'data_raw' not in st.session_state:
    st.session_state['data_raw'] = None


def show():
    st.header("Upload Data Mentah")

    uploaded_file = st.file_uploader("Pilih file CSV:", type=['csv'])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.session_state['data_raw'] = df
        st.success(f"Berhasil load {len(df)} data!")

        c1, c2 = st.columns(2)
        with c1:
            st.dataframe(df.head(10))
        with c2:
            st.write(f"**Total:** {len(df)} rows")
            st.write(f"**Columns:** {list(df.columns)}")
