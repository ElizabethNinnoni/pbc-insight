from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "pbc_stage_model.pkl"
DATA_PATH = ROOT / "cirrhosis.csv"
METRICS_PATH = ROOT / "model_metrics.json"


def apply_theme():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
    :root {
      --ink:#101D36; --muted:#52627B; --blue:#2457F5; --blue2:#477BFF;
      --cyan:#11B8C8; --lime:#C8F169; --line:#DCE5F2; --paper:#F4F7FC;
    }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; font-size:17px; }
    .stApp { background:var(--paper); color:var(--ink); }
    [data-testid="stHeader"] { background:rgba(244,247,252,.94); }
    .block-container { max-width:1320px; padding-top:2rem; padding-bottom:3.2rem; }
    h1,h2,h3,h4 { font-family:'Manrope','DM Sans',sans-serif !important; color:var(--ink) !important; letter-spacing:-.035em; }
    h1 { font-size:clamp(2.5rem,4.8vw,3.8rem) !important; line-height:1.06 !important; font-weight:800 !important; }
    h2 { font-size:2rem !important; font-weight:800 !important; }
    h3 { font-size:1.35rem !important; font-weight:800 !important; }
    p, li, label, [data-testid="stMarkdownContainer"] { color:var(--ink); }
    p { line-height:1.62; }
    [data-testid="stSidebar"] { background:#101D36; border-right:1px solid #253654; }
    [data-testid="stSidebar"] * { color:#F4F7FF !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#C7D4EB !important; }
    [data-testid="stSidebar"] hr { border-color:#31415D; }
    [data-testid="stSidebarNav"] { padding-top:.5rem; }
    [data-testid="stSidebarNav"] span { font-size:1.02rem; font-weight:650; }
    [data-testid="stSidebar"] [data-testid="stImage"] { margin-bottom:.2rem; }
    .brand-mark { font-family:'Manrope'; font-size:1.42rem; font-weight:800; letter-spacing:-.04em; color:white; }
    .brand-sub { color:#AFC2E2; font-size:.88rem; margin-top:2px; }
    .side-pill { display:inline-block; background:#20365D; border:1px solid #35517D; color:#DDE9FF; border-radius:30px; padding:6px 11px; font-size:.78rem; font-weight:700; margin-top:14px; }
    .hero { position:relative; overflow:hidden; border-radius:28px; padding:42px 46px; margin-bottom:25px; color:white;
      background:radial-gradient(circle at 88% 18%,rgba(17,184,200,.42),transparent 25%),
      radial-gradient(circle at 72% 110%,rgba(200,241,105,.20),transparent 30%),
      linear-gradient(118deg,#101D36 0%,#183A85 58%,#2457F5 100%);
      box-shadow:0 20px 55px rgba(25,64,150,.20); }
    .hero:after { content:''; position:absolute; width:250px; height:250px; right:-70px; bottom:-145px; border:1px solid rgba(255,255,255,.22); border-radius:50%; box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025); }
    .hero .eyebrow { color:#C8F169; }
    .hero h1 { color:white !important; max-width:760px; margin:.6rem 0 1rem; }
    .hero p { color:#E0E9FF; font-size:1.13rem; max-width:760px; margin:0; }
    .eyebrow { color:var(--blue); font-size:.78rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; margin-bottom:9px; }
    .subhead { color:var(--muted); font-size:1.05rem; margin-top:-.35rem; margin-bottom:1.5rem; }
    .surface { background:white; border:1px solid var(--line); border-radius:20px; padding:23px 25px; box-shadow:0 8px 25px rgba(21,44,83,.055); }
    .surface-blue { background:#EAF0FF; border:1px solid #D3DFFF; border-radius:20px; padding:22px 24px; }
    .stat-label { color:#61718A; text-transform:uppercase; letter-spacing:.09em; font-size:.76rem; font-weight:800; }
    .stat-value { font-family:'Manrope'; color:#14264A; font-size:2.05rem; font-weight:800; letter-spacing:-.05em; margin-top:4px; }
    .stat-note { color:#687994; font-size:.85rem; margin-top:3px; }
    .action-card { display:block; background:white; border:1px solid var(--line); border-radius:20px; padding:23px 24px; min-height:150px; box-shadow:0 8px 25px rgba(21,44,83,.05); }
    .action-card .card-kicker { color:var(--blue); font-size:.75rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; }
    .action-card .card-title { color:var(--ink); font-family:'Manrope'; font-size:1.42rem; font-weight:800; margin:9px 0 5px; }
    .action-card .card-copy { color:var(--muted); font-size:.95rem; line-height:1.5; }
    .notice { background:#FFF7E3; border:1px solid #F2D891; border-left:5px solid #E7AA24; border-radius:14px; color:#634B16; padding:15px 18px; line-height:1.55; font-size:.9rem; }
    div[data-testid="stForm"] { background:white; border:1px solid var(--line); border-radius:20px; padding:24px 26px; box-shadow:0 8px 25px rgba(21,44,83,.055); }
    .stButton>button, .stFormSubmitButton>button { background:linear-gradient(100deg,#2457F5,#477BFF); color:white; border:0; border-radius:12px; font-size:1rem; font-weight:800; min-height:3.15rem; padding:.5rem 1.3rem; box-shadow:0 7px 16px rgba(36,87,245,.2); }
    .stButton>button:hover, .stFormSubmitButton>button:hover { color:white; border:0; filter:brightness(1.06); transform:translateY(-1px); }
    [data-testid="stMetric"] { background:white; border:1px solid var(--line); padding:18px 20px; border-radius:17px; box-shadow:0 5px 18px rgba(21,44,83,.04); }
    [data-testid="stMetricLabel"] p { color:#61718A !important; font-size:.84rem !important; font-weight:700 !important; }
    [data-testid="stMetricValue"] { color:#14264A !important; font-family:'Manrope'; font-weight:800; }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
    [data-testid="stTabs"] button { font-size:1rem; font-weight:750; }
    .result-stage { background:linear-gradient(120deg,#10244B,#2457F5); border-radius:22px; padding:24px 28px; color:white; }
    .result-stage .result-label { color:#C8D8FF; text-transform:uppercase; font-size:.78rem; letter-spacing:.12em; font-weight:800; }
    .result-stage .result-value { color:white; font-family:'Manrope'; font-size:2.7rem; font-weight:800; letter-spacing:-.04em; }
    .footer { color:#7A8AA4; text-align:center; font-size:.8rem; padding:26px 0 5px; }
    @media (max-width: 800px) { .hero { padding:30px 25px; } .surface { padding:18px; } }
    </style>
    """, unsafe_allow_html=True)


def sidebar():
    with st.sidebar:
        st.markdown('<div class="brand-mark">✳ PBC INSIGHT</div><div class="brand-sub">Histological stage research</div><div class="side-pill">STUDENT RESEARCH APP</div>', unsafe_allow_html=True)
        st.divider()
        st.markdown("**Mayo PBC dataset**  \nRandom Forest classifier")
        st.markdown("**Target**  \nRecorded Stage 1–4")
        st.divider()
        st.caption("For educational research only. Not a clinical tool.")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH.name}")
    return joblib.load(MODEL_PATH)


def safety_notice():
    st.markdown('<div class="notice"><b>Research use only.</b> This tool estimates a histological Stage label recorded in a historical dataset. It is not a diagnosis, does not predict future disease progression, and must not guide treatment or clinical decisions.</div>', unsafe_allow_html=True)
