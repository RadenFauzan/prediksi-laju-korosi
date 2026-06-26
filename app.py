import streamlit as st
import pandas as pd
import joblib

# ============================
# LOAD MODEL
# ============================

model = joblib.load("model_korosi.pkl")
fitur = joblib.load("fitur_model.pkl")

# ============================
# JUDUL
# ============================

st.set_page_config(
    page_title="Prediksi Laju Korosi",
    layout="wide"
)

st.title("Prediksi Laju Korosi")

st.write("""
Masukkan nilai parameter
""")

# ============================
# INPUT USER
# ============================

input_data = {}

col1, col2 = st.columns(2)

for i, feature in enumerate(fitur):

    if i % 2 == 0:
        with col1:
            input_data[feature] = st.number_input(
                feature,
                value=0.0,
                format="%.4f"
            )
    else:
        with col2:
            input_data[feature] = st.number_input(
                feature,
                value=0.0,
                format="%.4f"
            )

# ============================
# DATAFRAME
# ============================

input_df = pd.DataFrame([input_data])

# memastikan urutan kolom sama
input_df = input_df[fitur]

# ============================
# TOMBOL PREDIKSI
# ============================

if st.button("Hitung Prediksi"):

    hasil = model.predict(input_df)

    st.success("Prediksi berhasil dilakukan.")

    st.metric(
        label="Nilai Laju Korosi (mmpy)",
        value=f"{hasil[0]:.6f}"
    )

# ============================
# DATA INPUT
# ============================

with st.expander("Lihat Data Input"):

    st.dataframe(input_df)