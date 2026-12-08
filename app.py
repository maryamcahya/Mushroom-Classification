
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# =========================
# 1. MEMUAT MODEL
# =========================
@st.cache_resource
def load_model():
    return joblib.load("mushroom_final_pipeline.joblib")

model = load_model()


# =========================
# 2. KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="Mushroom Classification",
    page_icon="🍄",
    layout="centered"
)

st.title("🍄 Mushroom Classification")

st.write(
    "Aplikasi untuk mengklasifikasikan karakteristik jamur "
    "menggunakan algoritma Random Forest."
)

st.warning(
    "Aplikasi ini hanya untuk demonstrasi machine learning. "
    "Prediksi tidak boleh dijadikan dasar untuk mengonsumsi jamur."
)


# =========================
# 3. LABEL KATEGORI
# =========================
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


# =========================
# 4. FORM INPUT
# =========================
st.subheader("Masukkan Karakteristik Jamur")

with st.form("mushroom_form"):

    input_data = {}

    for feature, label_map in labels.items():

        values = list(label_map.keys())

        input_data[feature] = st.selectbox(
            feature.replace('-', ' ').title(),
            options=values,
            format_func=lambda code, f=feature: labels[f][code]
        )

    submitted = st.form_submit_button(
        "🔍 Prediksi Jamur",
        use_container_width=True
    )


# =========================
# 5. PROSES PREDIKSI
# =========================
if submitted:

    df_input = pd.DataFrame([input_data])

    df_input = df_input.replace('?', np.nan)

    prediction = model.predict(df_input)[0]

    probabilities = model.predict_proba(df_input)[0]

    classes = model.classes_

    # Mapping kelas target
    def get_class_name(class_value):

        value = str(class_value).lower()

        if value in ['0', 'e', 'edible']:
            return "Edible (Bisa Dimakan)"

        elif value in ['1', 'p', 'poisonous']:
            return "Poisonous (Beracun)"

        else:
            return str(class_value)

    # Menentukan hasil prediksi
    predicted_label = get_class_name(prediction)

    st.divider()

    st.subheader("🍄 Hasil Prediksi")

    if predicted_label == "Edible (Bisa Dimakan)":

        st.success(
            f"Prediksi Model: {predicted_label}"
        )

    elif predicted_label == "Poisonous (Beracun)":

        st.error(
            f"Prediksi Model: {predicted_label}"
        )

    else:

        st.info(
            f"Prediksi Model: {predicted_label}"
        )

    # =========================
    # 6. PROBABILITAS
    # =========================
    st.subheader("Probabilitas Prediksi")

    for class_value, probability in zip(classes, probabilities):

        class_name = get_class_name(class_value)

        st.write(
            f"**{class_name}: {probability * 100:.2f}%**"
        )

        st.progress(float(probability))

    st.caption(
        "Hasil prediksi merupakan keluaran model machine learning "
        "dan bukan jaminan keamanan jamur untuk dikonsumsi."
    )
