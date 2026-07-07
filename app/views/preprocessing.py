"""Preprocessing page."""

def show():
    import os
    import sys
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    import streamlit as st
    from src.preprocessing import preprocess_text, STOPWORDS, SLANG_DICT
    from src.repositories import PreprocessingRepository

    st.header("Preprocessing Data")
    st.info(f"**Slang:** {len(SLANG_DICT)} | **Stopwords:** {len(STOPWORDS)}")

    if st.session_state.get('data_raw') is None:
        st.warning("Upload data dulu!")
        return

    text_col = st.selectbox("Kolom teks:", st.session_state['data_raw'].columns.tolist())

    # Warning sebelum proses
    st.warning("⚠️ **Peringatan:** Proses preprocessing akan **menghapus semua data lama** di database!")

    if st.button("Preprocess & Simpan ke DB", type="primary"):
        with st.spinner("Memproses..."):
            df = st.session_state['data_raw']
            repo = PreprocessingRepository()
            data = []
            progress = st.progress(0)
            for idx, row in df.iterrows():
                result = preprocess_text(str(row[text_col]))
                data.append((
                    result['data_mentah'], result['cf'], result['cleansing'],
                    result['slangword'], result['rsimbol'], result['tokenisasi'],
                    result['hasil_stopword'], result['stemming'],
                    result['data_bersih'], result['word_count']
                ))
                progress.progress((idx + 1) / len(df))
            if repo.insert_batch(data):
                st.success(f"Selesai! {len(df)} data berhasil diproses")
                st.session_state['data_processed'] = repo.get_all()
            else:
                st.error("Gagal menyimpan data ke database!")

    if st.session_state.get('data_processed') is not None:
        st.dataframe(st.session_state['data_processed'][['id', 'data_mentah', 'data_bersih']].head(10))
