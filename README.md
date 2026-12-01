# PBC Insight — redesigned Streamlit application

This folder contains a multi-page redesign of the existing PBC Insight application.
It retains the supplied fitted Random Forest pipeline and existing predictor names.

## Pages

- Home
- Dataset Explorer
- Stage Prediction
- Model Performance
- About the Project

## Run locally

1. Extract the project folder.
2. Open a terminal in the extracted folder.
3. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Start the application:

```bash
streamlit run app.py
```

Keep `pbc_stage_model.pkl` in the same folder as `app.py`.

## Deploy to Streamlit Community Cloud

Upload the contents of this folder to the GitHub repository connected to your Streamlit deployment. Set the main file path to `app.py`. Streamlit will detect the `pages/` folder and show the page navigation in the sidebar.

## Important project-file notes

- The supplied dataset upload was named `cirrhosis.xls`, but its contents are comma-separated text (CSV), not an Excel workbook. It has been saved in this project as `cirrhosis.csv` so the app can load it reliably.
- `model_metrics.json` is included. The Model Performance page displays the supplied cross-validation comparison, held-out test metrics, classification report and confusion matrix.
- `model_training.py` expects `cirrhosis.csv` beside it. Run `python model_training.py` to regenerate the model and `model_metrics.json` when retraining is required.
- The team contact phone number from the original public-facing app has been omitted from this redesign. Team member names are shown only on the About page and should be checked for preferred spelling before publication.

## Safety

PBC Insight is an educational research prototype. It is not a medical device, has not been externally validated and must not be used for diagnosis, treatment decisions or clinical decision-making.
