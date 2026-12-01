"""PBC Insight — educational histological Stage prediction demo."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "pbc_stage_model.pkl"
NUM = ["Age_years", "Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos", "SGOT", "Tryglicerides", "Platelets", "Prothrombin"]
CAT = ["Sex", "Ascites", "Hepatomegaly", "Spiders", "Edema"]

st.set_page_config(page_title="PBC Insight | Histological Stage Research", page_icon="🧬", layout="wide")
st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--navy:#101d3a;--blue:#3a5fcd;--muted:#68758d;--line:#e4eaf4}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:#f5f8fd;color:#17233d}
[data-testid="stHeader"]{background:rgba(245,248,253,.9)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#101d3a,#203f82)}
[data-testid="stSidebar"] *{color:#eef3ff!important}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.18)}
.block-container{max-width:1240px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3{font-family:'Manrope',sans-serif!important;color:var(--navy)}
.hero{position:relative;overflow:hidden;border-radius:26px;padding:36px 40px;margin-bottom:24px;color:white;
background:radial-gradient(circle at 88% 12%,rgba(115,154,255,.48),transparent 28%),linear-gradient(120deg,#101d3a,#203f82 58%,#3a5fcd);box-shadow:0 18px 45px rgba(26,54,112,.18)}
.hero h1{color:white!important;font-size:clamp(2.1rem,4vw,3.2rem);line-height:1.08;letter-spacing:-.04em;margin:15px 0 12px}
.hero p{color:#dce7ff;max-width:660px;font-size:1.04rem;line-height:1.65;margin:0}
.hero-tag{display:inline-block;color:#e1eaff;border:1px solid #ffffff44;background:#ffffff16;border-radius:999px;padding:7px 12px;font-size:11px;font-weight:700;letter-spacing:.09em}
.hero-art{position:absolute;right:4%;top:6%;width:290px;opacity:.92}
.kicker{color:#4969bc;font-size:12px;font-weight:800;letter-spacing:.12em;text-transform:uppercase;margin:5px 0}
.section-title{font-family:'Manrope',sans-serif;font-size:1.55rem;font-weight:800;color:#142344;margin:0 0 5px}
.section-copy{color:#71809a;margin:0 0 18px}
.panel{background:white;border:1px solid var(--line);border-radius:18px;padding:19px 21px;box-shadow:0 7px 22px #1a2f580b;margin-bottom:16px}
.mini-label{color:#77849a;font-size:11px;text-transform:uppercase;font-weight:800;letter-spacing:.1em}
.stat-value{color:#142344;font-family:'Manrope',sans-serif;font-size:1.45rem;font-weight:800;margin-top:5px}
.stat-note{color:#78869c;font-size:12px;margin-top:2px}
div[data-testid="stForm"]{background:white;border:1px solid var(--line);border-radius:20px;padding:22px 24px;box-shadow:0 7px 22px #1a2f580b}
div[data-testid="stForm"] label{color:#273858;font-weight:600}
.stNumberInput input,.stSelectbox div[data-baseweb="select"]{border-radius:10px!important}
.stFormSubmitButton button{background:linear-gradient(100deg,#3458bd,#5278e5)!important;color:white!important;border:0!important;border-radius:11px!important;font-weight:700!important;padding:.72rem 1.2rem!important;box-shadow:0 7px 16px #3a5fcd33}
.result-card{border:1px solid #d8e4ff;border-radius:20px;padding:22px 24px;background:linear-gradient(120deg,#edf3ff,white 75%);box-shadow:0 8px 22px #294b960f;margin:18px 0}
.result-stage{font-family:'Manrope',sans-serif;font-size:2.5rem;font-weight:800;color:#284cae;line-height:1.1}
.result-sub{color:#687895;font-size:13px;margin-top:5px}
.prob-row{display:grid;grid-template-columns:75px 1fr 58px;align-items:center;gap:12px;margin:13px 0}
.prob-name{color:#34435f;font-weight:700;font-size:13px}.prob-track{height:10px;background:#e9eef7;border-radius:20px;overflow:hidden}
.prob-fill{height:100%;border-radius:20px;background:linear-gradient(90deg,#3a5fcd,#79a0ff)}
.prob-fill.active{background:linear-gradient(90deg,#1e3e91,#5278e5)}.prob-pct{text-align:right;color:#34435f;font-size:13px;font-weight:700}
.notice{background:#fff8e8;border:1px solid #f4dfad;border-radius:14px;color:#74551a;padding:13px 16px;font-size:13px;line-height:1.6}
.footer{text-align:center;color:#8a96a9;font-size:12px;padding:22px 0 4px}
@media(max-width:850px){.hero-art{display:none}.hero{padding:28px 24px}}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧬 PBC Insight")
    st.markdown("**Liver research · Machine learning**")
    st.markdown("---")
    st.markdown("### About this project")
    st.write("An academic prototype exploring whether selected clinical measurements can estimate the histological Stage recorded in the Mayo PBC dataset.")
    st.markdown("---")
    st.markdown("### Model information")
    st.markdown("- **Model:** Random Forest\n- **Target:** Histological Stage (1–4)\n- **Validation:** 5-fold cross-validation\n- **Evaluation:** Held-out test set")
    st.markdown("---")
    st.caption("Student research demonstration · Not for clinical use")

st.markdown('''<section class="hero"><span class="hero-tag">RESEARCH PROTOTYPE &nbsp;·&nbsp; FOUR-CLASS CLASSIFICATION</span>
<h1>Explore PBC<br>histological stages.</h1><p>A machine-learning demonstration using clinical measurements from the Mayo Primary Biliary Cholangitis dataset to estimate histological Stage.</p>
<svg class="hero-art" viewBox="0 0 330 245" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><circle cx="173" cy="120" r="102" stroke="#ffffff38" stroke-width="1.5"/><circle cx="173" cy="120" r="78" stroke="#ffffff30" stroke-width="1.5" stroke-dasharray="5 7"/><path d="M79 113C94 76 143 56 193 67C220 73 241 89 251 111C259 128 247 150 226 158C205 166 187 160 170 169C150 180 123 181 102 164C84 150 71 133 79 113Z" fill="#bcd3ff33" stroke="#DCE8FF" stroke-width="3"/><path d="M163 72C158 95 158 119 169 165M169 121C191 116 212 120 235 137" stroke="#DCE8FF" stroke-width="2.2" stroke-linecap="round"/><circle cx="251" cy="111" r="5" fill="#9FC0FF"/><circle cx="79" cy="113" r="5" fill="#9FC0FF"/><path d="M35 202H295" stroke="#ffffff38"/><circle cx="56" cy="202" r="3" fill="#AFC8FF"/><circle cx="165" cy="202" r="3" fill="#AFC8FF"/><circle cx="274" cy="202" r="3" fill="#AFC8FF"/></svg></section>''', unsafe_allow_html=True)

c1,c2,c3=st.columns(3)
for col,label,value,note in [
    (c1,"Prediction target","Stage 1–4","Histological classification"),
    (c2,"Model approach","Random Forest","Selected by CV Macro F1"),
    (c3,"Project dataset","Mayo PBC","Clinical research dataset")]:
    with col: st.markdown(f'<div class="panel"><div class="mini-label">{label}</div><div class="stat-value">{value}</div><div class="stat-note">{note}</div></div>',unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("The trained model file `pbc_stage_model.pkl` is missing. Keep it beside app.py.")
    st.stop()

@st.cache_resource
def load_model(): return joblib.load(MODEL_PATH)
model=load_model()
st.markdown('<div class="kicker">Interactive prediction</div><div class="section-title">Patient measurement explorer</div><p class="section-copy">Enter the available measurements. Choose “Not provided” when a categorical value is unavailable.</p>',unsafe_allow_html=True)

with st.form("patient_measurements",border=False):
    st.markdown("#### 01 · Clinical measurements")
    st.caption("Use the units and conventions associated with the source dataset.")
    left,right=st.columns(2,gap="large")
    with left:
        age=st.number_input("Age (years)",18.0,110.0,55.0,1.0)
        bilirubin=st.number_input("Bilirubin",min_value=0.0,value=1.0,step=0.1)
        cholesterol=st.number_input("Cholesterol",min_value=0.0,value=250.0,step=1.0)
        albumin=st.number_input("Albumin",min_value=0.0,value=3.5,step=0.1)
        copper=st.number_input("Copper",min_value=0.0,value=100.0,step=1.0)
    with right:
        alk_phos=st.number_input("Alkaline phosphatase (Alk_Phos)",min_value=0.0,value=1000.0,step=10.0)
        sgot=st.number_input("SGOT",min_value=0.0,value=100.0,step=1.0)
        triglycerides=st.number_input("Triglycerides",min_value=0.0,value=100.0,step=1.0)
        platelets=st.number_input("Platelets",min_value=0.0,value=200.0,step=1.0)
        prothrombin=st.number_input("Prothrombin",min_value=0.0,value=11.0,step=0.1)
    st.markdown("---")
    st.markdown("#### 02 · Categorical measurements")
    ca,cb=st.columns(2,gap="large")
    with ca:
        sex=st.selectbox("Sex",["Not provided","F","M"])
        ascites=st.selectbox("Ascites",["Not provided","N","Y"])
        hepatomegaly=st.selectbox("Hepatomegaly",["Not provided","N","Y"])
    with cb:
        spiders=st.selectbox("Spiders",["Not provided","N","Y"])
        edema=st.selectbox("Edema",["Not provided","N","S","Y"])
    submitted=st.form_submit_button("Generate Stage estimate  →",use_container_width=True)

if submitted:
    def unknown(v): return np.nan if v=="Not provided" else v
    patient=pd.DataFrame([{
        "Age_years":age,"Bilirubin":bilirubin,"Cholesterol":cholesterol,"Albumin":albumin,"Copper":copper,
        "Alk_Phos":alk_phos,"SGOT":sgot,"Tryglicerides":triglycerides,"Platelets":platelets,"Prothrombin":prothrombin,
        "Sex":unknown(sex),"Ascites":unknown(ascites),"Hepatomegaly":unknown(hepatomegaly),"Spiders":unknown(spiders),"Edema":unknown(edema)
    }],columns=NUM+CAT)
    prediction=int(model.predict(patient)[0])
    st.markdown(f'<div class="result-card"><div class="mini-label">Model output · predicted class</div><div class="result-stage">Stage {prediction}</div><div class="result-sub">The model assigned the highest estimated class probability to Stage {prediction}.</div></div>',unsafe_allow_html=True)
    if hasattr(model,"predict_proba"):
        probs=model.predict_proba(patient)[0]
        st.markdown('<div class="kicker">Prediction breakdown</div><div class="section-title">Model class probabilities</div><p class="section-copy">Estimated class probabilities produced by the fitted classifier for these inputs.</p>',unsafe_allow_html=True)
        for stage,prob in zip(model.classes_.astype(int),probs):
            pct=float(prob)*100; active=" active" if int(stage)==prediction else ""
            st.markdown(f'<div class="prob-row"><div class="prob-name">Stage {int(stage)}</div><div class="prob-track"><div class="prob-fill{active}" style="width:{pct:.2f}%"></div></div><div class="prob-pct">{pct:.1f}%</div></div>',unsafe_allow_html=True)
    st.markdown('<div class="notice"><strong>Interpretation and safety:</strong> This is an educational model output, not a confirmed clinical finding. The model has modest held-out test performance, did not correctly identify any Stage 1 cases in its test split, and has not been externally validated. It must not be used for diagnosis, treatment decisions, or clinical decision-making.</div>',unsafe_allow_html=True)

st.markdown("---")
with st.expander("About the modelling approach"):
    st.write("The target is recorded histological Stage (1–4). A majority-class baseline, logistic regression, and random forest are compared using five-fold stratified cross-validation. The candidate with the highest mean Macro F1 is selected and evaluated on a held-out test set. The deployment pipeline is then refitted on all labelled records.")
    st.write("ID, N_Days, and Status are excluded from the predictors. Records without a known Stage are excluded from supervised training.")
st.markdown("---")
st.markdown('<div class="kicker">The people behind the project</div><div class="section-title">Meet the Team</div><p class="section-copy">The student team behind PBC Insight.</p>', unsafe_allow_html=True)
team_cols = st.columns(3, gap="medium")
team_members = ["Elizabeth Ninnoni", "Larian Worlali", "Adelle Dumashie"]
for col, member in zip(team_cols, team_members):
    with col:
        st.markdown(
            f'<div class="panel" style="text-align:center; min-height:112px;">'
            f'<div style="font-size:30px; margin-bottom:8px;">✦</div>'
            f'<div style="font-weight:800; color:#17233d;">{member}</div>'
            f'<div style="font-size:12px; color:#78869c; margin-top:4px;">Project team</div></div>',
            unsafe_allow_html=True,
        )
st.markdown(
    '<div class="panel" style="text-align:center;">'
    '<div class="mini-label">Contact the team</div>'
    '<div style="font-size:19px; font-weight:800; color:#284cae; margin:8px 0;">'
    '<a href="tel:+233241066298" style="color:#284cae; text-decoration:none;">+233 24 106 6298</a>'
    '</div><div class="stat-note">Call the project team for enquiries about this student research prototype.</div></div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="footer">PBC Insight · Student research prototype · Mayo PBC dataset<br>For educational and research demonstration only — not a medical device.</div>',unsafe_allow_html=True)
