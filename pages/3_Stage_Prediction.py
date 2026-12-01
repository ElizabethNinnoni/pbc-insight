import numpy as np
import pandas as pd
import streamlit as st
from common import apply_theme, sidebar, load_model, safety_notice

st.set_page_config(page_title="Stage Prediction | PBC Insight", page_icon="✳", layout="wide")
apply_theme(); sidebar()
st.markdown('<div class="eyebrow">Random Forest · Interactive estimate</div><h1>Stage prediction</h1><p class="subhead">Enter the available measurements. Use “Not provided” for unavailable categorical values.</p>', unsafe_allow_html=True)
try: model = load_model()
except Exception as exc: st.error(f"The prediction model could not be loaded: {exc}"); st.stop()

with st.form("pbc_prediction_form"):
    st.markdown("### Clinical & laboratory measurements")
    st.caption("Enter values using the conventions and units of the source dataset.")
    left, right = st.columns(2, gap="large")
    with left:
        age = st.number_input("Age (years)", min_value=18.0, max_value=110.0, value=55.0, step=1.0)
        bilirubin = st.number_input("Bilirubin", min_value=0.0, value=1.0, step=0.1)
        cholesterol = st.number_input("Cholesterol", min_value=0.0, value=250.0, step=1.0)
        albumin = st.number_input("Albumin", min_value=0.0, value=3.5, step=0.1)
        copper = st.number_input("Copper", min_value=0.0, value=100.0, step=1.0)
    with right:
        alk_phos = st.number_input("Alkaline phosphatase", min_value=0.0, value=1000.0, step=10.0)
        sgot = st.number_input("SGOT", min_value=0.0, value=100.0, step=1.0)
        triglycerides = st.number_input("Triglycerides", min_value=0.0, value=100.0, step=1.0)
        platelets = st.number_input("Platelets", min_value=0.0, value=200.0, step=1.0)
        prothrombin = st.number_input("Prothrombin", min_value=0.0, value=11.0, step=0.1)
    st.divider()
    st.markdown("### Categorical measurements")
    c1,c2 = st.columns(2)
    with c1:
        sex = st.selectbox("Sex", ["Not provided","F","M"])
        ascites = st.selectbox("Ascites", ["Not provided","N","Y"])
        hepatomegaly = st.selectbox("Hepatomegaly", ["Not provided","N","Y"])
    with c2:
        spiders = st.selectbox("Spiders", ["Not provided","N","Y"])
        edema = st.selectbox("Edema", ["Not provided","N","S","Y"])
    submitted = st.form_submit_button("Generate stage estimate", use_container_width=True)

if submitted:
    def missing(v): return np.nan if v == "Not provided" else v
    patient = pd.DataFrame([{
        "Age_years":age,"Bilirubin":bilirubin,"Cholesterol":cholesterol,"Albumin":albumin,"Copper":copper,
        "Alk_Phos":alk_phos,"SGOT":sgot,"Tryglicerides":triglycerides,"Platelets":platelets,"Prothrombin":prothrombin,
        "Sex":missing(sex),"Ascites":missing(ascites),"Hepatomegaly":missing(hepatomegaly),"Spiders":missing(spiders),"Edema":missing(edema)
    }])
    try:
        st.session_state["pbc_prediction"] = int(model.predict(patient)[0])
        st.session_state["pbc_patient"] = patient
    except Exception as exc: st.error(f"Prediction could not be generated: {exc}")

if "pbc_prediction" in st.session_state:
    prediction = st.session_state["pbc_prediction"]
    patient = st.session_state["pbc_patient"]
    st.markdown("---")
    st.markdown('<div class="eyebrow">Model result</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="result-stage"><div class="result-label">Estimated recorded histological Stage</div><div class="result-value">Stage {prediction}</div></div>', unsafe_allow_html=True)
    if hasattr(model,"predict_proba"):
        probabilities = model.predict_proba(patient)[0]
        prob_df = pd.DataFrame({"Stage":[f"Stage {int(s)}" for s in model.classes_],"Estimated probability (%)":(probabilities*100).round(1)})
        st.markdown("### Class probability breakdown")
        st.bar_chart(prob_df.set_index("Stage"), color="#11B8C8")
        st.dataframe(prob_df, hide_index=True, use_container_width=True)
    st.caption("Classifier probabilities reflect the model's output for the entered values; they are not clinical probabilities.")
safety_notice()
