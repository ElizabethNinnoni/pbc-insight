import streamlit as st
from common import apply_theme, sidebar, safety_notice

st.set_page_config(page_title="About | PBC Insight", page_icon="✳", layout="wide")
apply_theme(); sidebar()
st.markdown('<div class="eyebrow">Project information</div><h1>About PBC Insight</h1><p class="subhead">A student research prototype using the historical Mayo Primary Biliary Cholangitis dataset.</p>', unsafe_allow_html=True)
st.markdown('''<div class="surface">
  <h3 style="margin-top:0">What this app does</h3>
  <p>PBC Insight explores whether selected clinical and laboratory measurements can estimate the histological Stage recorded in the historical dataset. It classifies records into Stage 1–4 using a trained Random Forest pipeline.</p>
</div>''', unsafe_allow_html=True)
st.markdown("### Project details")
a,b,c = st.columns(3)
with a: st.markdown('<div class="surface"><div class="stat-label">Dataset</div><h3>Mayo PBC</h3><p>418 historical records; 412 have a recorded Stage.</p></div>', unsafe_allow_html=True)
with b: st.markdown('<div class="surface"><div class="stat-label">Model</div><h3>Random Forest</h3><p>Compared with Logistic Regression and a majority-class baseline.</p></div>', unsafe_allow_html=True)
with c: st.markdown('<div class="surface"><div class="stat-label">Validation</div><h3>5-fold CV</h3><p>Stratified cross-validation and a held-out test subset.</p></div>', unsafe_allow_html=True)
st.markdown("### Project team")
st.write("Elizabeth Ninnoni · Larian Worlali · Adelle Dumashie")
st.markdown("### Important limitations")
st.markdown("- The dataset is historical and relatively small.\n- Stage classes are imbalanced, with Stage 1 under-represented.\n- Stage 1 recall was zero in the held-out test split.\n- The model has not been externally validated.\n- The app estimates a label recorded in the source dataset; it does not diagnose PBC or predict future disease progression.")
safety_notice()
