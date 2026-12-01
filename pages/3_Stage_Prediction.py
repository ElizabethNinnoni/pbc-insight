import numpy as np
import pandas as pd
import streamlit as st
from common import apply_theme, sidebar, load_model, safety_notice

st.set_page_config(page_title="Stage Prediction | PBC Insight", page_icon="🧬", layout="wide")
apply_theme()
sidebar()
st.markdown('<div class="eyebrow">Interactive model</div><h1>Histological Stage Prediction</h1>', unsafe_allow_html=True)
st.write("Enter the available measurements using the units and conventions of the source dataset. Choose **Not provided** when a categorical value is unavailable.")
try:
    model = load_model()
except Exception as exc:
    st.error(f"The prediction model could not be loaded: {exc}")
    st.stop()

NUM = ["Age_years","Bilirubin","Cholesterol","Albumin","Copper","Alk_Phos","SGOT","Tryglicerides","Platelets","Prothrombin"]
CAT = ["Sex","Ascites","Hepatomegaly","Spiders","Edema"]

with st.form("pbc_prediction_form"):
    st.markdown("### 1. Clinical and laboratory measurements")
    st.caption("Numerical fields")
    lcol, rcol = st.columns(2, gap="large")
    with lcol:
        age = st.number_input("Age (years)", min_value=18.0, max_value=110.0, value=55.0, step=1.0)
        bilirubin = st.number_input("Bilirubin", min_value=0.0, value=1.0, step=0.1)
        cholesterol = st.number_input("Cholesterol", min_value=0.0, value=250.0, step=1.0)
        albumin = st.number_input("Albumin", min_value=0.0, value=3.5, step=0.1)
        copper = st.number_input("Copper", min_value=0.0, value=100.0, step=1.0)
    with rcol:
        alk_phos = st.number_input("Alkaline phosphatase (Alk_Phos)", min_value=0.0, value=1000.0, step=10.0)
        sgot = st.number_input("SGOT", min_value=0.0, value=100.0, step=1.0)
        triglycerides = st.number_input("Triglycerides", min_value=0.0, value=100.0, step=1.0)
        platelets = st.number_input("Platelets", min_value=0.0, value=200.0, step=1.0)
        prothrombin = st.number_input("Prothrombin", min_value=0.0, value=11.0, step=0.1)
    st.divider()
    st.markdown("### 2. Categorical measurements")
    c1,c2 = st.columns(2, gap="large")
    with c1:
        sex = st.selectbox("Sex", ["Not provided","F","M"])
        ascites = st.selectbox("Ascites", ["Not provided","N","Y"])
        hepatomegaly = st.selectbox("Hepatomegaly", ["Not provided","N","Y"])
    with c2:
        spiders = st.selectbox("Spiders", ["Not provided","N","Y"])
        edema = st.selectbox("Edema", ["Not provided","N","S","Y"])
    submitted = st.form_submit_button("Generate Stage estimate", use_container_width=True)

if submitted:
    def missing_if_unknown(value):
        return np.nan if value == "Not provided" else value
    patient = pd.DataFrame([{
        "Age_years":age, "Bilirubin":bilirubin, "Cholesterol":cholesterol,
        "Albumin":albumin, "Copper":copper, "Alk_Phos":alk_phos, "SGOT":sgot,
        "Tryglicerides":triglycerides, "Platelets":platelets, "Prothrombin":prothrombin,
        "Sex":missing_if_unknown(sex), "Ascites":missing_if_unknown(ascites),
        "Hepatomegaly":missing_if_unknown(hepatomegaly), "Spiders":missing_if_unknown(spiders),
        "Edema":missing_if_unknown(edema)
    }], columns=NUM+CAT)
    try:
        prediction = int(model.predict(patient)[0])
        st.session_state["pbc_last_prediction"] = prediction
        st.session_state["pbc_last_patient"] = patient
    except Exception as exc:
        st.error(f"Prediction could not be generated: {exc}")

if "pbc_last_prediction" in st.session_state:
    prediction = st.session_state["pbc_last_prediction"]
    patient = st.session_state["pbc_last_patient"]
    st.markdown("---")
    st.markdown('<div class="eyebrow">Model output</div><h2>Estimated class</h2>', unsafe_allow_html=True)
    st.success(f"Predicted recorded histological Stage: **Stage {prediction}**")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(patient)[0]
        probability_df = pd.DataFrame({
            "Stage": [f"Stage {int(s)}" for s in model.classes_],
            "Estimated probability (%)": probabilities * 100
        })
        st.markdown("### Class probability breakdown")
        st.bar_chart(probability_df.set_index("Stage"))
        st.dataframe(probability_df.style.format({"Estimated probability (%)":"{:.1f}%"}), hide_index=True, use_container_width=True)
    st.caption("These are classifier-estimated probabilities for the entered values; they are not clinical probabilities.")
safety_notice()
