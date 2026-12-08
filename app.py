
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
# Mapping kode kategori menjadi nama yang mudah dipahami
labels = {
    'cap-shape': {
        'b': 'Bell (Bentuk Lonceng)',
        'c': 'Conical (Kerucut)',
        'x': 'Convex (Cembung)',
        'f': 'Flat (Datar)',
        'k': 'Knobbed (Berbonggol)',
        's': 'Sunken (Cekung)'
    },

    'cap-surface': {
        'f': 'Fibrous (Berserat)',
        'g': 'Grooves (Beralur)',
        'y': 'Scaly (Bersisik)',
        's': 'Smooth (Halus)'
    },

    'cap-color': {
        'n': 'Brown (Cokelat)',
        'b': 'Buff (Krem)',
        'c': 'Cinnamon (Kayu Manis)',
        'g': 'Gray (Abu-abu)',
        'r': 'Green (Hijau)',
        'p': 'Pink (Merah Muda)',
        'u': 'Purple (Ungu)',
        'e': 'Red (Merah)',
        'w': 'White (Putih)',
        'y': 'Yellow (Kuning)'
    },

    'bruises': {
        't': 'Yes (Memiliki Bekas Memar)',
        'f': 'No (Tidak Memiliki Bekas Memar)'
    },

    'odor': {
        'a': 'Almond (Almond)',
        'l': 'Anise (Adas Manis)',
        'c': 'Creosote (Kreosot)',
        'y': 'Fishy (Bau Ikan)',
        'f': 'Foul (Bau Busuk)',
        'm': 'Musty (Bau Apek)',
        'n': 'None (Tidak Berbau)',
        'p': 'Pungent (Bau Menyengat)',
        's': 'Spicy (Bau Rempah)'
    },

    'gill-attachment': {
        'a': 'Attached (Melekat)',
        'd': 'Descending (Menurun)',
        'f': 'Free (Bebas)',
        'n': 'Notched (Berlekuk)'
    },

    'gill-spacing': {
        'c': 'Close (Rapat)',
        'w': 'Crowded (Sangat Rapat)',
        'd': 'Distant (Berjarak)'
    },

    'gill-size': {
        'b': 'Broad (Lebar)',
        'n': 'Narrow (Sempit)'
    },

    'gill-color': {
        'k': 'Black (Hitam)',
        'n': 'Brown (Cokelat)',
        'b': 'Buff (Krem)',
        'h': 'Chocolate (Cokelat Tua)',
        'g': 'Gray (Abu-abu)',
        'r': 'Green (Hijau)',
        'o': 'Orange (Oranye)',
        'p': 'Pink (Merah Muda)',
        'u': 'Purple (Ungu)',
        'e': 'Red (Merah)',
        'w': 'White (Putih)',
        'y': 'Yellow (Kuning)'
    },

    'stalk-shape': {
        'e': 'Enlarging (Membesar)',
        't': 'Tapering (Meruncing)'
    },

    'stalk-root': {
        'b': 'Bulbous (Menggelembung)',
        'c': 'Club (Berbentuk Gada)',
        'u': 'Cup (Berbentuk Cawan)',
        'e': 'Equal (Seragam)',
        'z': 'Rhizomorphs (Rizomorf)',
        'r': 'Rooted (Berakar)',
        '?': 'Unknown (Tidak Diketahui)'
    },

    'stalk-surface-above-ring': {
        'f': 'Fibrous (Berserat)',
        'y': 'Scaly (Bersisik)',
        'k': 'Silky (Seperti Sutra)',
        's': 'Smooth (Halus)'
    },

    'stalk-surface-below-ring': {
        'f': 'Fibrous (Berserat)',
        'y': 'Scaly (Bersisik)',
        'k': 'Silky (Seperti Sutra)',
        's': 'Smooth (Halus)'
    },

    'stalk-color-above-ring': {
        'n': 'Brown (Cokelat)',
        'b': 'Buff (Krem)',
        'c': 'Cinnamon (Kayu Manis)',
        'g': 'Gray (Abu-abu)',
        'o': 'Orange (Oranye)',
        'p': 'Pink (Merah Muda)',
        'e': 'Red (Merah)',
        'w': 'White (Putih)',
        'y': 'Yellow (Kuning)'
    },

    'stalk-color-below-ring': {
        'n': 'Brown (Cokelat)',
        'b': 'Buff (Krem)',
        'c': 'Cinnamon (Kayu Manis)',
        'g': 'Gray (Abu-abu)',
        'o': 'Orange (Oranye)',
        'p': 'Pink (Merah Muda)',
        'e': 'Red (Merah)',
        'w': 'White (Putih)',
        'y': 'Yellow (Kuning)'
    },

    'veil-type': {
        'p': 'Partial (Parsial)',
        'u': 'Universal (Universal)'
    },

    'veil-color': {
        'n': 'Brown (Cokelat)',
        'o': 'Orange (Oranye)',
        'w': 'White (Putih)',
        'y': 'Yellow (Kuning)'
    },

    'ring-number': {
        'n': 'None (Tidak Ada)',
        'o': 'One (Satu)',
        't': 'Two (Dua)'
    },

    'ring-type': {
        'c': 'Cobwebby (Seperti Jaring)',
        'e': 'Evanescent (Mudah Menghilang)',
        'f': 'Flaring (Melebar)',
        'l': 'Large (Besar)',
        'n': 'None (Tidak Ada)',
        'p': 'Pendant (Menggantung)',
        's': 'Sheathing (Menyelubungi)',
        'z': 'Zone (Berzona)'
    },

    'spore-print-color': {
        'k': 'Black (Hitam)',
        'n': 'Brown (Cokelat)',
        'b': 'Buff (Krem)',
        'h': 'Chocolate (Cokelat Tua)',
        'r': 'Green (Hijau)',
        'o': 'Orange (Oranye)',
        'u': 'Purple (Ungu)',
        'w': 'White (Putih)',
        'y': 'Yellow (Kuning)'
    },

    'population': {
        'a': 'Abundant (Melimpah)',
        'c': 'Clustered (Mengelompok)',
        'n': 'Numerous (Banyak)',
        's': 'Scattered (Tersebar)',
        'v': 'Several (Beberapa)',
        'y': 'Solitary (Tunggal)'
    },

    'habitat': {
        'g': 'Grasses (Area Rumput)',
        'l': 'Leaves (Daun-daunan)',
        'm': 'Meadows (Padang Rumput)',
        'p': 'Paths (Jalur atau Jalan)',
        'u': 'Urban (Area Perkotaan)',
        'w': 'Waste (Area Limbah)',
        'd': 'Woods (Hutan)'
    }
}

# Form input
st.subheader("Masukkan Karakteristik Jamur")

with st.form("mushroom_form"):
    input_data = {}

    for feature, values in options.items():
        input_data[feature] = st.selectbox(
            feature.replace('-', ' ').title(),
            options=values,
            format_func=lambda code, f=feature: labels[f][code]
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
