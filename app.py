import streamlit as st
from common import apply_theme, sidebar

st.set_page_config(page_title="PBC Insight", page_icon="✳", layout="wide", initial_sidebar_state="expanded")
apply_theme()
sidebar()

st.markdown('''<section class="hero">
  <div class="eyebrow">Mayo PBC · Machine learning research</div>
  <h1>Clearer insight into<br>recorded histological stages.</h1>
  <p>Explore the historical dataset, review model performance, or estimate a recorded Stage label using the project's Random Forest model.</p>
</section>''', unsafe_allow_html=True)

st.markdown("<div class='eyebrow'>Start here</div>", unsafe_allow_html=True)
left, right = st.columns([1.12, 1], gap="large")
with left:
    st.markdown('''<div class="surface-blue">
      <div class="stat-label">Main tool</div><h2 style="margin:.35rem 0 .5rem">Stage prediction</h2>
      <p style="color:#405578;margin-bottom:1rem">Enter clinical and laboratory measurements to see the model's estimated class and probability breakdown.</p>
      <div style="font-weight:800;color:#2457F5">Use “Stage Prediction” in the sidebar →</div>
    </div>''', unsafe_allow_html=True)
with right:
    st.markdown('''<div class="surface" style="height:100%">
      <div class="stat-label">Project at a glance</div>
      <div style="font-family:Manrope;font-size:2.05rem;font-weight:800;color:#14264A">418 <span style="font-size:1rem;color:#64748B;font-weight:600">records</span></div>
      <p style="color:#52627B;margin:.1rem 0 .8rem">412 records have a recorded Stage label.</p>
      <div style="height:1px;background:#DCE5F2;margin:.7rem 0"></div>
      <div style="font-weight:800;color:#14264A">Random Forest</div><div style="color:#52627B;font-size:.9rem">Selected model · Four-class classification</div>
    </div>''', unsafe_allow_html=True)

st.markdown("## Explore the app")
a,b,c = st.columns(3, gap="medium")
for col, number, title, desc in [
    (a,"01","Data insights","Explore the dataset, stage distribution and model evaluation."),
    (b,"02","Stage prediction","Run an estimate with the saved model pipeline."),
    (c,"03","About","Review the project scope and limitations."),
]:
    with col:
        st.markdown(f'<div class="action-card"><div class="card-kicker">{number} / PBC INSIGHT</div><div class="card-title">{title}</div><div class="card-copy">{desc}</div></div>', unsafe_allow_html=True)

st.markdown("<div class='footer'>PBC Insight · Historical Mayo PBC dataset · Educational research prototype</div>", unsafe_allow_html=True)
