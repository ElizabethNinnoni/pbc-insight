import json
import pandas as pd
import streamlit as st
from common import apply_theme, sidebar, DATA_PATH, METRICS_PATH

st.set_page_config(page_title="Dataset Explorer | PBC Insight", page_icon="✳", layout="wide")
apply_theme(); sidebar()
st.markdown('<div class="eyebrow">Dataset & model evaluation</div><h1>Dataset explorer</h1><p class="subhead">A concise view of the dataset and how the model performed.</p>', unsafe_allow_html=True)
try:
    df = pd.read_csv(DATA_PATH)
    with open(METRICS_PATH, encoding="utf-8") as f: m = json.load(f)
except Exception as exc:
    st.error(f"Project data could not be loaded: {exc}"); st.stop()

tab_data, tab_model = st.tabs(["Dataset overview", "Model performance"])
with tab_data:
    labelled = df.dropna(subset=["Stage"])
    a,b,c,d = st.columns(4)
    a.metric("Total records", f"{len(df):,}")
    b.metric("Labelled records", f"{len(labelled):,}")
    c.metric("Missing Stage", f"{df['Stage'].isna().sum():,}")
    d.metric("Variables", f"{len(df.columns):,}")
    st.markdown("### Recorded Stage distribution")
    counts = labelled.Stage.astype(int).value_counts().sort_index()
    chart = pd.DataFrame({"Stage":[f"Stage {i}" for i in counts.index],"Records":counts.values})
    x,y = st.columns([1.3,1], gap="large")
    with x: st.bar_chart(chart.set_index("Stage"), color="#2457F5")
    with y: st.dataframe(chart, hide_index=True, use_container_width=True)
    with st.expander("Missing values by variable"):
        missing = df.isna().sum().sort_values(ascending=False)
        missing = missing[missing > 0].rename("Missing records").reset_index()
        missing.columns = ["Variable", "Missing records"]
        if missing.empty: st.success("No missing values found.")
        else: st.dataframe(missing, hide_index=True, use_container_width=True)
    with st.expander("Preview dataset records"):
        st.dataframe(df.head(20), hide_index=True, use_container_width=True)
        st.caption("Showing the first 20 rows of the bundled historical dataset.")
with tab_model:
    test = m["test_metrics"]
    a,b,c,d = st.columns(4)
    a.metric("Test accuracy", f"{test['accuracy']:.1%}")
    b.metric("Balanced accuracy", f"{test['balanced_accuracy']:.1%}")
    c.metric("Macro precision", f"{test['macro_precision']:.1%}")
    d.metric("Macro F1", f"{test['macro_f1']:.1%}")
    st.markdown("### Candidate model comparison")
    cv = pd.DataFrame(m["cross_validation"])
    cv_display = cv.rename(columns={"model":"Model","accuracy_mean":"Accuracy","balanced_accuracy_mean":"Balanced accuracy","macro_f1_mean":"Macro F1","macro_f1_sd":"Macro F1 SD","macro_recall_mean":"Macro recall"})
    for col in ["Accuracy","Balanced accuracy","Macro F1","Macro F1 SD","Macro recall"]: cv_display[col] = cv_display[col].map(lambda v: f"{v:.3f}")
    st.dataframe(cv_display, hide_index=True, use_container_width=True)
    st.markdown("### Held-out test results by Stage")
    report = m["classification_report"]
    rows = [{"Stage":f"Stage {s}","Precision":report[s]["precision"],"Recall":report[s]["recall"],"F1-score":report[s]["f1-score"],"Records":int(report[s]["support"])} for s in ["1","2","3","4"]]
    report_df = pd.DataFrame(rows)
    for col in ["Precision","Recall","F1-score"]: report_df[col] = report_df[col].map(lambda v: f"{v:.3f}")
    st.dataframe(report_df, hide_index=True, use_container_width=True)
    st.markdown("### Confusion matrix")
    st.caption("Rows = actual Stage · Columns = predicted Stage")
    cm = pd.DataFrame(m["confusion_matrix"], index=["Actual 1","Actual 2","Actual 3","Actual 4"], columns=["Predicted 1","Predicted 2","Predicted 3","Predicted 4"])
    st.dataframe(cm, use_container_width=True)
    st.caption(f"Held-out test set: {m['test_rows']} records · Training set: {m['train_rows']} records · Labelled dataset: {m['labelled_rows']} of {m['dataset_rows']} records.")
    st.warning("Performance is modest and varies by Stage. Stage 1 recall was 0.0% on only four test examples. The model has not been externally validated.")
