import streamlit as st
from common import apply_theme, sidebar

st.set_page_config(page_title="PBC Insight | Home", page_icon="🧬", layout="wide")
apply_theme()
sidebar()

st.markdown("""
<section class="hero">
  <div class="eyebrow">Research prototype · Four-class classification</div>
  <h1>Explore PBC<br>histological stages.</h1>
  <p>A machine-learning demonstration using selected clinical and laboratory measurements from the Mayo Primary Biliary Cholangitis dataset to estimate the histological Stage recorded in the dataset.</p>
</section>
""", unsafe_allow_html=True)

a,b,c = st.columns(3)
for col, label, value, note in [
    (a,"Prediction target","Stage 1–4","Recorded histological classification"),
    (b,"Selected model","Random Forest","Selected using cross-validation Macro F1"),
    (c,"Source dataset","Mayo PBC","Historical clinical research dataset"),
]:
    with col:
        st.markdown(f'<div class="panel"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

st.markdown("## Welcome to PBC Insight")
st.write("The application is organised into separate sections so that the dataset, prediction workflow and model evaluation can be explored independently.")
left,right = st.columns(2)
with left:
    st.markdown('<div class="panel"><div class="eyebrow">01 · Understand the data</div><h3>Dataset Explorer</h3><p>Review dataset structure, missingness and the distribution of recorded Stage values. Upload the project CSV to generate dataset-specific charts.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel"><div class="eyebrow">02 · Make an estimate</div><h3>Stage Prediction</h3><p>Enter available clinical and laboratory measurements and view the model output with its estimated class probabilities.</p></div>', unsafe_allow_html=True)
with right:
    st.markdown('<div class="panel"><div class="eyebrow">03 · Understand performance</div><h3>Model Performance</h3><p>Explore the model-selection approach and the performance figures documented in the project README.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel"><div class="eyebrow">04 · Project context</div><h3>About the Project</h3><p>Read about the project scope, intended use, modelling workflow and limitations.</p></div>', unsafe_allow_html=True)

st.info("Use the page links in the sidebar to navigate through PBC Insight.")
st.markdown('<div class="footer">PBC Insight · Student research prototype · Mayo PBC dataset</div>', unsafe_allow_html=True)
