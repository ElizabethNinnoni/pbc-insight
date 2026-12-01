import pandas as pd
import streamlit as st
from common import apply_theme, sidebar

st.set_page_config(page_title="Dataset Explorer | PBC Insight", page_icon="🧬", layout="wide")
apply_theme()
sidebar()
st.markdown('<div class="eyebrow">Data understanding</div><h1>Dataset Explorer</h1>', unsafe_allow_html=True)
st.write("Explore the historical Mayo PBC dataset supplied with this project.")
DEFAULT_DATA = __import__("pathlib").Path(__file__).resolve().parents[1] / "cirrhosis.csv"
uploaded = st.file_uploader("Optionally upload another dataset (CSV)", type=["csv"])
try:
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        source_label = "Uploaded CSV"
    else:
        df = pd.read_csv(DEFAULT_DATA)
        source_label = "Bundled project dataset"
except Exception as exc:
    st.error(f"The dataset could not be loaded: {exc}")
    st.stop()

st.caption(f"Data source: {source_label}")
if "Stage" not in df.columns:
    st.error("The dataset does not contain the required 'Stage' column.")
    st.stop()

labelled = df.dropna(subset=["Stage"]).copy()
a,b,c,d = st.columns(4)
a.metric("Total records", f"{len(df):,}")
b.metric("Records with Stage", f"{len(labelled):,}")
c.metric("Missing Stage", f"{df['Stage'].isna().sum():,}")
d.metric("Variables", f"{len(df.columns):,}")

st.markdown("### Histological Stage distribution")
stage_counts = labelled["Stage"].astype(int).value_counts().sort_index()
stage_chart = pd.DataFrame({"Stage":[f"Stage {i}" for i in stage_counts.index], "Records":stage_counts.values})
left,right = st.columns([1.25,1])
with left:
    st.bar_chart(stage_chart.set_index("Stage"))
with right:
    st.dataframe(stage_chart, hide_index=True, use_container_width=True)
    st.caption("Six records have no recorded Stage and are not included in this labelled-class distribution.")

st.markdown("### Missing values by variable")
missing = df.isna().sum().sort_values(ascending=False)
missing_df = missing[missing > 0].rename("Missing records").reset_index()
missing_df.columns = ["Variable","Missing records"]
if missing_df.empty:
    st.success("No missing values were found.")
else:
    st.bar_chart(missing_df.set_index("Variable"))
    st.dataframe(missing_df, hide_index=True, use_container_width=True)

st.markdown("### Dataset preview")
st.dataframe(df.head(12), use_container_width=True)
st.caption("The dataset contains historical research records. It is presented for educational analysis, not clinical use.")
