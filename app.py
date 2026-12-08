
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Memuat model
model = joblib.load("mushroom_final_pipeline.joblib")

# Konfigurasi halaman
st.set_page_config(
    page_title="Mushroom Classification",
    page_icon="🍄",
    layout="centered"
)

# Judul aplikasi
st.title("🍄 Mushroom Classification")
st.write(
    "Aplikasi untuk mengklasifikasikan karakteristik jamur "
    "menggunakan algoritma Random Forest."
)

st.warning(
    "Aplikasi ini hanya untuk demonstrasi machine learning. "
    "Prediksi tidak boleh dijadikan dasar untuk mengonsumsi jamur."
)

# Daftar fitur dan kategori
options = {
    'cap-shape': ['b', 'c', 'x', 'f', 'k', 's'],
    'cap-surface': ['f', 'g', 'y', 's'],
    'cap-color': ['n', 'b', 'c', 'g', 'r', 'p', 'u', 'e', 'w', 'y'],
    'bruises': ['t', 'f'],
    'odor': ['a', 'l', 'c', 'y', 'f', 'm', 'n', 'p', 's'],
    'gill-attachment': ['a', 'd', 'f', 'n'],
    'gill-spacing': ['c', 'w', 'd'],
    'gill-size': ['b', 'n'],
    'gill-color': ['k', 'n', 'b', 'h', 'g', 'r', 'o', 'p', 'u', 'e', 'w', 'y'],
    'stalk-shape': ['e', 't'],
    'stalk-root': ['b', 'c', 'u', 'e', 'z', 'r', '?'],
    'stalk-surface-above-ring': ['f', 'y', 'k', 's'],
    'stalk-surface-below-ring': ['f', 'y', 'k', 's'],
    'stalk-color-above-ring': ['n', 'b', 'c', 'g', 'o', 'p', 'e', 'w', 'y'],
    'stalk-color-below-ring': ['n', 'b', 'c', 'g', 'o', 'p', 'e', 'w', 'y'],
    'veil-type': ['p', 'u'],
    'veil-color': ['n', 'o', 'w', 'y'],
    'ring-number': ['n', 'o', 't'],
    'ring-type': ['c', 'e', 'f', 'l', 'n', 'p', 's', 'z'],
    'spore-print-color': ['k', 'n', 'b', 'h', 'r', 'o', 'u', 'w', 'y'],
    'population': ['a', 'c', 'n', 's', 'v', 'y'],
    'habitat': ['g', 'l', 'm', 'p', 'u', 'w', 'd']
}

# Form input
st.subheader("Masukkan Karakteristik Jamur")

with st.form("mushroom_form"):
    input_data = {}

    for feature, values in options.items():
        input_data[feature] = st.selectbox(
            feature.replace('-', ' ').title(),
            values
        )

    submitted = st.form_submit_button("Prediksi Jamur")

# Prediksi
if submitted:
    df_input = pd.DataFrame([input_data])
    df_input = df_input.replace('?', np.nan)

    prediction = model.predict(df_input)[0]
    probabilities = model.predict_proba(df_input)[0]

    st.subheader("Hasil Prediksi")

    # Asumsi LabelEncoder: edible = 0, poisonous = 1
    if prediction == 0:
        st.success("Prediksi: Edible (Bisa Dimakan)")
    else:
        st.error("Prediksi: Poisonous (Beracun)")

    st.write("Probabilitas setiap kelas:")

    st.write(f"Edible: {probabilities[0] * 100:.2f}%")
    st.write(f"Poisonous: {probabilities[1] * 100:.2f}%")

    st.progress(float(probabilities[prediction]))

    st.caption(
        "Hasil ini merupakan prediksi model dan bukan jaminan "
        "keamanan jamur untuk dikonsumsi."
    )
