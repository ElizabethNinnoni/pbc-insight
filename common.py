from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "pbc_stage_model.pkl"

def apply_theme():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --navy:#102044; --blue:#3d63d3; --muted:#68758d; --line:#e5eaf3; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background:#f5f8fd; color:#17233d; }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#101d3a,#203f82); }
    [data-testid="stSidebar"] * { color:#eef3ff !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#dce7ff !important; }
    [data-testid="stHeader"] { background:rgba(245,248,253,.92); }
    .block-container { max-width:1220px; padding-top:2rem; padding-bottom:3rem; }
    h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:var(--navy); letter-spacing:-.025em; }
    .hero { border-radius:24px; padding:34px 38px; margin-bottom:22px; color:white;
      background:radial-gradient(circle at 90% 10%,rgba(130,164,255,.48),transparent 28%),
      linear-gradient(120deg,#101d3a,#23488f 62%,#456fe0); box-shadow:0 18px 45px #1a36701f; }
    .hero h1 { color:white !important; font-size:clamp(2rem,4vw,3rem); line-height:1.08; margin:12px 0; }
    .hero p { color:#dce7ff; max-width:720px; font-size:1.02rem; line-height:1.65; margin:0; }
    .eyebrow { color:#526fbd; font-size:11px; font-weight:800; letter-spacing:.13em; text-transform:uppercase; margin-bottom:7px; }
    .hero .eyebrow { color:#dce7ff; }
    .panel { background:white; border:1px solid var(--line); border-radius:18px; padding:20px 22px; box-shadow:0 7px 22px #1a2f580b; margin-bottom:14px; }
    .metric-label { color:#77849a; font-size:11px; text-transform:uppercase; font-weight:800; letter-spacing:.1em; }
    .metric-value { color:#142344; font-family:'Manrope',sans-serif; font-size:1.55rem; font-weight:800; margin-top:6px; }
    .metric-note { color:#78869c; font-size:12px; margin-top:3px; }
    .notice { background:#fff8e8; border:1px solid #f0dfb8; border-radius:14px; color:#70551e; padding:14px 16px; line-height:1.6; font-size:13px; }
    div[data-testid="stForm"] { background:white; border:1px solid var(--line); border-radius:18px; padding:22px 24px; box-shadow:0 7px 22px #1a2f580b; }
    .stButton>button, .stFormSubmitButton>button { background:linear-gradient(100deg,#3458bd,#5278e5); color:white; border:0; border-radius:11px; font-weight:700; min-height:2.8rem; }
    .stButton>button:hover, .stFormSubmitButton>button:hover { color:white; border:0; filter:brightness(1.05); }
    [data-testid="stMetric"] { background:white; border:1px solid var(--line); padding:14px 16px; border-radius:15px; }
    .footer { color:#8a96a9; text-align:center; font-size:12px; padding:22px 0 5px; }
    </style>
    """, unsafe_allow_html=True)

def sidebar():
    with st.sidebar:
        st.markdown("## 🧬 PBC Insight")
        st.markdown("**Liver research · Machine learning**")
        st.divider()
        st.markdown("A student research prototype exploring the estimation of recorded histological Stage in the Mayo PBC dataset.")
        st.divider()
        st.markdown("**Model**  \nRandom Forest")
        st.markdown("**Target**  \nHistological Stage 1–4")
        st.markdown("**Validation**  \nFive-fold stratified cross-validation")
        st.divider()
        st.caption("Educational research demonstration · Not for clinical use")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH.name}")
    return joblib.load(MODEL_PATH)

def safety_notice():
    st.markdown(
        '<div class="notice"><b>Important safety information:</b> PBC Insight is an educational research prototype. '
        'Its output is an estimate of a historical dataset label, not a diagnosis or confirmed clinical finding. '
        'It has not been externally validated and must not be used for diagnosis, treatment decisions or clinical decision-making.</div>',
        unsafe_allow_html=True
    )
