import streamlit as st
from common import apply_theme, sidebar, safety_notice

st.set_page_config(page_title="About | PBC Insight", page_icon="🧬", layout="wide")
apply_theme()
sidebar()
st.markdown('<div class="eyebrow">Project information</div><h1>About PBC Insight</h1>', unsafe_allow_html=True)
st.write("PBC Insight is a student research prototype exploring whether selected clinical and laboratory measurements can estimate the histological Stage recorded in the historical Mayo Clinic Primary Biliary Cholangitis dataset.")
st.markdown("### Project scope")
st.markdown("""
- **Prediction target:** recorded histological Stage, classified into Stages 1–4.
- **Candidate inputs:** age in years, bilirubin, cholesterol, albumin, copper, alkaline phosphatase, SGOT, triglycerides, platelets, prothrombin, sex, ascites, hepatomegaly, spiders and edema.
- **Model:** Random Forest pipeline.
- **Validation approach:** five-fold stratified cross-validation for candidate comparison and a held-out test set for final evaluation.
""")
st.markdown("### How the model workflow works")
steps = [
    ("1. Data preparation","Numerical and categorical predictors are prepared; missing values are imputed within the preprocessing pipeline."),
    ("2. Feature processing","Numerical variables are imputed and standardised; categorical variables are imputed and one-hot encoded."),
    ("3. Model training","Candidate classifiers are compared using stratified cross-validation."),
    ("4. Evaluation","The selected candidate is evaluated on a held-out test subset."),
    ("5. Application","The fitted pipeline is loaded by Streamlit to generate a Stage estimate and class-probability breakdown.")
]
for title,desc in steps:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.write(desc)
st.markdown("### Project team")
st.write("The original application identifies the student project team as Elizabeth Ninnoni, Larian Worlali and Adelle Dumashie. Confirm the preferred spelling and presentation of names before public submission.")
st.markdown("### Important limitations")
st.markdown("""
- The dataset is historical and relatively small.
- The Stage classes are imbalanced, with Stage 1 under-represented.
- Stage 1 recall was reported as zero in the held-out test split.
- The model has not been externally validated.
- The application estimates a label recorded in the source dataset; it does not diagnose PBC or predict future disease progression.
""")
safety_notice()
