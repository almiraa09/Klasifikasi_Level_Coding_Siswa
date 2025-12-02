import pandas
import streamlit as st
import joblib

model = joblib.load('model Class Level coding')

st.set_page_config(
	page_title="Classificcation")

st.title("Classification Level Coding Siswa")
st.markdown("Model Machine Learning untuk memprediksi skill dan level coding pada siswa ")


hours_coding_daily = st.slider("Hours Coding Daily", 1, 7, 3)
preferred_language = st.pills("Preferred Language", ["Python","C++","Java"], default="Python")
typing_speed = st.slider("Typing Speed", 10, 70, 45)
import_usage = st.pills("Import Usage", ["Yes", "No"], default="Yes")
oop_usage = st.pills("OOP Usage", ["Yess", "No"], default="Yess")

if st.button("Prediksi", type="primary"):
	data_baru = pd.DataFrame([[hours_coding_daily,preferred_language,typing_speed,import_usage,oop_usage]],
                         columns=["hours_coding_daily", "preferred_language", "typing_speed","import_usage","oop_usage"])
	prediksi = model.predict(data_baru)[0]
	presentase = max(model.predict_proba(data_baru)[0])
	st.success(f"Model Memprediksi {prediksi} dengan akurasi {presentase*100:.2f}%")
	st.balloons()

st.divider()
st.caption("dibuat oleh Almiraa")
