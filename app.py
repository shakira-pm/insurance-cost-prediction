
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "insurance_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

st.set_page_config(
    page_title="Prediksi Biaya Asuransi",
    page_icon="🏥",
    layout="wide"
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "File model tidak ditemukan. Jalankan train_model.py terlebih dahulu."
        )

    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            "File metrics.json tidak ditemukan."
        )

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

st.title("🏥 Prediksi Biaya Asuransi Kesehatan")

st.write(
    "Aplikasi ini digunakan untuk memperkirakan biaya asuransi "
    "kesehatan berdasarkan karakteristik seseorang menggunakan "
    "algoritma Random Forest Regressor."
)

st.info(
    "Masukkan informasi pada setiap kolom, kemudian tekan tombol "
    "Prediksi untuk mendapatkan perkiraan biaya asuransi."
)

try:
    model = load_model()
    metrics = load_metrics()

except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

except Exception as error:
    st.error(f"Terjadi kesalahan saat memuat model: {error}")
    st.stop()

st.header("1. Masukkan Data Pengguna")

with st.form("insurance_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Umur (tahun)",
            min_value=18,
            max_value=64,
            value=25,
            step=1
        )

        sex = st.selectbox(
            "Jenis Kelamin",
            ["female", "male"]
        )

        bmi = st.number_input(
            "BMI (Body Mass Index)",
            min_value=15.9,
            max_value=53.2,
            value=27.5,
            step=0.1
        )

    with col2:
        children = st.number_input(
            "Jumlah Anak",
            min_value=0,
            max_value=5,
            value=0,
            step=1
        )

        smoker = st.selectbox(
            "Status Merokok",
            ["no", "yes"]
        )

        region = st.selectbox(
            "Wilayah Tempat Tinggal",
            [
                "northeast",
                "northwest",
                "southeast",
                "southwest"
            ]
        )

    submitted = st.form_submit_button(
        "Prediksi Biaya Asuransi",
        use_container_width=True
    )

if submitted:

    if not 18 <= age <= 64:
        st.error("Umur harus berada dalam rentang 18 sampai 64 tahun.")

    elif not 15.9 <= bmi <= 53.2:
        st.error("BMI harus berada dalam rentang 15.9 sampai 53.2.")

    elif not 0 <= children <= 5:
        st.error("Jumlah anak harus berada dalam rentang 0 sampai 5.")

    elif sex not in ["female", "male"]:
        st.error("Jenis kelamin tidak valid.")

    elif smoker not in ["yes", "no"]:
        st.error("Status merokok tidak valid.")

    elif region not in [
        "northeast",
        "northwest",
        "southeast",
        "southwest"
    ]:
        st.error("Wilayah tidak valid.")

    else:
        try:
            input_data = pd.DataFrame(
                [{
                    "age": int(age),
                    "sex": sex,
                    "bmi": float(bmi),
                    "children": int(children),
                    "smoker": smoker,
                    "region": region
                }]
            )

            prediction = model.predict(input_data)[0]

            if not pd.notna(prediction):
                raise ValueError("Hasil prediksi tidak valid.")

            if prediction < 0:
                raise ValueError("Hasil prediksi tidak boleh negatif.")

            st.success("Prediksi berhasil dilakukan!")

            st.subheader("Hasil Prediksi")

            st.metric(
                label="Perkiraan Biaya Asuransi",
                value=f"US$ {prediction:,.2f}"
            )

            st.write("Informasi input yang digunakan:")

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Hasil merupakan estimasi berdasarkan pola dataset "
                "dan bukan penawaran atau tagihan asuransi sebenarnya."
            )

        except Exception as error:
            st.error(
                f"Prediksi gagal dilakukan. Periksa input dan file model. "
                f"Detail error: {error}"
            )

st.divider()

st.header("2. Informasi Model")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Algoritma",
    "Random Forest"
)

col2.metric(
    "Jumlah Data",
    f"{metrics['total_data']:,}"
)

col3.metric(
    "Jumlah Atribut Input",
    len(metrics["features"])
)

st.write("**Dataset:**", metrics["dataset"])
st.write("**Target Prediksi:**", metrics["target"])
st.write("**Jumlah Data Latih:**", metrics["training_data"])
st.write("**Jumlah Data Uji:**", metrics["testing_data"])

st.subheader("3. Evaluasi Model")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "MAE",
    f"{metrics['MAE']:,.2f}"
)

col2.metric(
    "MSE",
    f"{metrics['MSE']:,.2f}"
)

col3.metric(
    "RMSE",
    f"{metrics['RMSE']:,.2f}"
)

col4.metric(
    "R² Score",
    f"{metrics['R2']:.4f}"
)

st.subheader("4. Visualisasi Tingkat Kepentingan Atribut")

importance_df = pd.DataFrame(
    metrics["feature_importances"]
)

importance_df = importance_df.head(10)

importance_df = importance_df.sort_values(
    "importance",
    ascending=True
)

st.bar_chart(
    importance_df.set_index("feature"),
    horizontal=True
)

st.caption(
    "Feature importance menunjukkan kontribusi relatif fitur "
    "dalam model Random Forest, bukan hubungan sebab-akibat."
)

st.divider()

st.header("5. Versi Library")

for library, version in metrics["python_library_versions"].items():
    st.write(f"**{library}:** {version}")

st.caption(
    "Aplikasi Prediksi Biaya Asuransi Kesehatan | "
    "Praktikum Machine Learning - Regresi"
)