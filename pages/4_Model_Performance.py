import json
from pathlib import Path
import pandas as pd
import streamlit as st
from common import apply_theme, sidebar, safety_notice

st.set_page_config(page_title="Model Performance | PBC Insight", page_icon="🧬", layout="wide")
apply_theme()
sidebar()
st.markdown('<div class="eyebrow">Evaluation and validation</div><h1>Model Performance</h1>', unsafe_allow_html=True)
metrics_path = Path(__file__).resolve().parents[1] / "model_metrics.json"
try:
    with open(metrics_path, "r", encoding="utf-8") as f:
        m = json.load(f)
except Exception as exc:
    st.error(f"Model metrics could not be loaded: {exc}")
    st.stop()

test = m["test_metrics"]
a,b,c,d = st.columns(4)
a.metric("Test accuracy", f'{test["accuracy"]:.1%}')
b.metric("Balanced accuracy", f'{test["balanced_accuracy"]:.1%}')
c.metric("Macro precision", f'{test["macro_precision"]:.1%}')
d.metric("Macro F1", f'{test["macro_f1"]:.1%}')

st.markdown("### Model comparison · 5-fold stratified cross-validation")
cv = pd.DataFrame(m["cross_validation"])
cv_display = cv.rename(columns={
    "model":"Model","accuracy_mean":"Mean accuracy",
    "balanced_accuracy_mean":"Mean balanced accuracy",
    "macro_f1_mean":"Mean Macro F1","macro_f1_sd":"Macro F1 standard deviation",
    "macro_recall_mean":"Mean Macro recall"
})
st.dataframe(cv_display.style.format({
    "Mean accuracy":"{:.3f}","Mean balanced accuracy":"{:.3f}",
    "Mean Macro F1":"{:.3f}","Macro F1 standard deviation":"{:.3f}",
    "Mean Macro recall":"{:.3f}"
}), hide_index=True, use_container_width=True)
st.bar_chart(cv.set_index("model")[["macro_f1_mean"]])

st.markdown("### Held-out test-set classification report")
report = m["classification_report"]
rows = []
for stage in ["1","2","3","4"]:
    v = report[stage]
    rows.append({"Stage":f"Stage {stage}","Precision":v["precision"],"Recall":v["recall"],"F1-score":v["f1-score"],"Support":int(v["support"])})
report_df = pd.DataFrame(rows)
st.dataframe(report_df.style.format({"Precision":"{:.3f}","Recall":"{:.3f}","F1-score":"{:.3f}"}), hide_index=True, use_container_width=True)
st.caption(f"Test set: {m['test_rows']} records. Training set: {m['train_rows']} records. Labelled dataset: {m['labelled_rows']} of {m['dataset_rows']} total records.")

st.markdown("### Confusion matrix")
st.caption("Rows show actual Stage; columns show predicted Stage.")
cm = pd.DataFrame(m["confusion_matrix"],
    index=["Actual Stage 1","Actual Stage 2","Actual Stage 3","Actual Stage 4"],
    columns=["Predicted 1","Predicted 2","Predicted 3","Predicted 4"])
st.dataframe(cm.style.background_gradient(cmap="Blues").format("{:.0f}"), use_container_width=True)

st.markdown("### How to interpret these results")
st.write("Random Forest was selected because it achieved the highest mean cross-validation Macro F1 among the three candidates. On the held-out test set, overall accuracy was 44.6% and Macro F1 was 34.6%. Performance differs across stages: Stage 4 had the highest recall (65.5%), while Stage 1 recall was 0.0% on four test examples. These results indicate modest performance and important class-specific limitations.")
st.warning("The test set contains only four Stage 1 examples. A zero recall for this class means the model did not correctly identify any of those four cases in this particular split.")
safety_notice()
