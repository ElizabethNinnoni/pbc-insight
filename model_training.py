"""Train and evaluate the Mayo PBC histological Stage models.

Run from this folder:
    python model_training.py

The script uses cirrhosis.csv beside this file, compares three candidate
pipelines using five-fold stratified CV, evaluates the selected candidate
on a held-out test set, then refits it on all labelled rows for deployment.
"""
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "cirrhosis.csv"
MODEL_PATH = ROOT / "pbc_stage_model.pkl"
METRICS_PATH = ROOT / "model_metrics.json"

NUM = [
    "Age_years", "Bilirubin", "Cholesterol", "Albumin", "Copper",
    "Alk_Phos", "SGOT", "Tryglicerides", "Platelets", "Prothrombin"
]
CAT = ["Sex", "Ascites", "Hepatomegaly", "Spiders", "Edema"]

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_PATH.name}. Keep it in the same folder as this script."
    )

df = pd.read_csv(DATA_PATH)
required = set(NUM + CAT + ["Age", "Stage"])
missing = required.difference(set(df.columns) | {"Age_years"})
if missing:
    raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

df["Age_years"] = pd.to_numeric(df["Age"], errors="coerce") / 365.25
for col in NUM:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Stage is the prediction target. Rows without a known Stage cannot train
# a supervised classifier and are excluded from model development.
model_data = df.dropna(subset=["Stage"]).copy()
X = model_data[NUM + CAT].copy()
y = model_data["Stage"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
try:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
except TypeError:  # compatibility with older scikit-learn versions
    encoder = OneHotEncoder(handle_unknown="ignore", sparse=True)

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", encoder)
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, NUM),
    ("categorical", categorical_pipeline, CAT)
])

models = {
    "Majority class": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DummyClassifier(strategy="most_frequent"))
    ]),
    "Logistic regression": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=42
        ))
    ]),
    "Random forest": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2,
            class_weight="balanced", random_state=42
        ))
    ])
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "macro_f1": "f1_macro",
    "macro_recall": "recall_macro"
}

rows = []
for name, pipeline in models.items():
    scores = cross_validate(
        pipeline, X_train, y_train, cv=cv, scoring=scoring,
        return_train_score=False, n_jobs=1
    )
    rows.append({
        "model": name,
        "accuracy_mean": float(scores["test_accuracy"].mean()),
        "balanced_accuracy_mean": float(scores["test_balanced_accuracy"].mean()),
        "macro_f1_mean": float(scores["test_macro_f1"].mean()),
        "macro_f1_sd": float(scores["test_macro_f1"].std()),
        "macro_recall_mean": float(scores["test_macro_recall"].mean())
    })

cv_results = pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False)
print("\nCROSS-VALIDATION RESULTS")
print(cv_results.round(3).to_string(index=False))

best_name = str(cv_results.iloc[0]["model"])
best_pipeline = clone(models[best_name]).fit(X_train, y_train)
test_predictions = best_pipeline.predict(X_test)

test_metrics = {
    "accuracy": float(accuracy_score(y_test, test_predictions)),
    "balanced_accuracy": float(balanced_accuracy_score(y_test, test_predictions)),
    "macro_precision": float(precision_score(
        y_test, test_predictions, average="macro", zero_division=0
    )),
    "macro_recall": float(recall_score(
        y_test, test_predictions, average="macro", zero_division=0
    )),
    "macro_f1": float(f1_score(
        y_test, test_predictions, average="macro", zero_division=0
    ))
}

print(f"\nSELECTED CANDIDATE: {best_name}")
print("\nHELD-OUT TEST METRICS")
for metric, value in test_metrics.items():
    print(f"{metric}: {value:.3f}")
print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test, test_predictions, labels=[1, 2, 3, 4], zero_division=0
))
print("CONFUSION MATRIX (rows=true Stage, columns=predicted Stage)")
print(confusion_matrix(y_test, test_predictions, labels=[1, 2, 3, 4]))

# Important: only after the test-set evaluation is complete, refit a fresh
# copy of the selected pipeline on all labelled records for website use.
final_model = clone(models[best_name]).fit(X, y)
joblib.dump(final_model, MODEL_PATH)

results = {
    "selected_candidate": best_name,
    "dataset_rows": int(len(df)),
    "labelled_rows": int(len(model_data)),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "cross_validation": cv_results.round(6).to_dict(orient="records"),
    "test_metrics": test_metrics,
    "classification_report": classification_report(
        y_test, test_predictions, labels=[1, 2, 3, 4],
        output_dict=True, zero_division=0
    ),
    "confusion_matrix": confusion_matrix(
        y_test, test_predictions, labels=[1, 2, 3, 4]
    ).tolist()
}
METRICS_PATH.write_text(json.dumps(results, indent=2))

print(f"\nDeployment pipeline saved to: {MODEL_PATH}")
print(f"Metrics saved to: {METRICS_PATH}")
