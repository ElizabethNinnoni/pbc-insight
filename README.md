# PBC Insight

PBC Insight is a Streamlit student research prototype that explores estimation of the histological Stage (1–4) recorded in the historical Mayo Primary Biliary Cholangitis (PBC) dataset.

## App pages
- **Home** – focused landing page and app overview.
- **Data Insights** – dataset summary, recorded Stage distribution, missingness, model comparison, held-out test metrics and confusion matrix.
- **Stage Prediction** – interactive estimate using the saved Random Forest pipeline.
- **About** – project scope and limitations.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py`: home page
- `common.py`: shared theme, sidebar and model loader
- `pages/`: Streamlit multi-page app
- `pbc_stage_model.pkl`: trained preprocessing and Random Forest pipeline
- `cirrhosis.csv`: bundled dataset
- `model_metrics.json`: model evaluation results
- `model_training.py`: training and evaluation script
- `liver_cirrhosis_eda_updated.ipynb`: exploratory data analysis notebook

## Scope and limitations
The app estimates a Stage label recorded in a historical dataset. It is not a diagnosis, does not predict future disease progression, has not been externally validated, and must not be used for clinical decisions. Model performance is modest and varies across classes; Stage 1 is particularly under-represented.
