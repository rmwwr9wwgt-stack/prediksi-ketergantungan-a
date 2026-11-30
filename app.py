import joblib
import pandas as pd
import streamlit as st

bundle = joblib.load("model_ketergantungan_ai.joblib")
model, FITUR = bundle["model"], bundle["features"]
OPSI = {"Jenis_kelamin": ["Laki-laki", "Perempuan"], "Jenis_PT": ["Negeri", "Swasta"], "Jenjang": ["D3", "S1", "Lainnya"],
        "Kelompok_studi": ["STEM", "Non-STEM", "Tidak diketahui"], "Jenis_AI": ["ChatGPT", "Canva AI", "Perplexity", "Lainnya"]}
SARAN = {
    "Rendah": "Pola penggunaan AI Anda tergolong ringan. Pertahankan, dan gunakan AI sebagai pendamping, bukan pengganti proses belajar.",
    "Sedang": "Penggunaan AI Anda tergolong sedang. Coba kerjakan draf awal sendiri sebelum bertanya ke AI dan periksa kembali jawabannya.",
    "Tinggi": "Kecenderungan ketergantungan Anda tergolong tinggi. Batasi penggunaan untuk tugas tertentu, latih pengerjaan mandiri, dan verifikasi ke sumber lain.",
}

st.title("Skrining Kecenderungan Ketergantungan AI Generatif")
st.caption("Alat skrining mandiri berbasis model Machine Learning. Hasilnya bukan diagnosis.")

with st.form("form"):
    jk = st.selectbox("Jenis kelamin", OPSI["Jenis_kelamin"])
    pt = st.selectbox("Jenis perguruan tinggi", OPSI["Jenis_PT"])
    jj = st.selectbox("Jenjang", OPSI["Jenjang"])
    ks = st.selectbox("Kelompok studi", OPSI["Kelompok_studi"])
    ai = st.selectbox("AI yang paling sering dipakai", OPSI["Jenis_AI"])
    pe = st.slider("Rata-rata skor ekspektasi performa (PE), 1-4", 1.0, 4.0, 2.5, 0.05)
    cu = st.slider("Rata-rata skor tantangan penggunaan AI (CU), 1-4", 1.0, 4.0, 2.5, 0.05)
    aup = st.slider("Rata-rata skor persepsi penggunaan AI (AUP), 1-4", 1.0, 4.0, 2.5, 0.05)
    kirim = st.form_submit_button("Prediksi")

if kirim:
    X = pd.DataFrame([{"Jenis_kelamin": jk, "Jenis_PT": pt, "Jenjang": jj, "Kelompok_studi": ks, "Jenis_AI": ai,
                       "PE_mean": pe, "CU_mean": cu, "AUP_mean": aup}])[FITUR]
    proba = model.predict_proba(X)[0]
    kelas = model.classes_[proba.argmax()]
    st.subheader(f"Kategori: {kelas}")
    st.bar_chart(pd.Series(proba, index=model.classes_))
    st.info(SARAN[kelas])

st.divider()
st.subheader("Prediksi banyak data (unggah CSV)")
st.caption("Kolom wajib: " + ", ".join(FITUR))
f = st.file_uploader("Unggah file CSV", type="csv")
if f is not None:
    d = pd.read_csv(f)
    kurang = [c for c in FITUR if c not in d.columns]
    if kurang:
        st.error("Kolom tidak lengkap: " + ", ".join(kurang))
    else:
        d["Prediksi"] = model.predict(d[FITUR])
        st.dataframe(d)
