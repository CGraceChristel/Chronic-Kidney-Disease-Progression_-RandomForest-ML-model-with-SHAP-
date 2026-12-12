
# Chronic-Kidney-Disease-Progression_-RandomForest-ML-model-with-SHAP-
# CKD Outcome Modeling

A multipage Streamlit application that models the recorded outcome in
`Chronic_Kidney_Disease.csv` with a Random Forest classifier, benchmarks Gini
against Entropy, and uses SHAP for global and patient-level explanations.

> **Dataset limitation:** The included CSV labels patients as `ckd` or
> `notckd`; it does not contain CKD stages or longitudinal follow-up. The app
> therefore predicts these recorded classes and must not be interpreted as a
> Stage 1–5 progression model or as medical advice.

## Run locally

1. Install Python 3.10 or newer.
2. From the project directory, create and activate a virtual environment if
   desired.
3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Start the app:

   ```powershell
   streamlit run app.py
   ```

The application loads the repository CSV by default. Use the sidebar uploader
to try another compatible CSV. The target column is detected from common names
such as `stage`, `ckd_stage`, `classification`, and `class`.

## Deploy on Streamlit Community Cloud (free tier)

1. Create a GitHub repository and push `app.py`, `src/`, `pages/`,
   `requirements.txt`, and the CSV dataset to it. Do not include a virtual
   environment.
2. Visit [share.streamlit.io](https://share.streamlit.io/) and sign in with
   GitHub.
3. Choose **Create app**, select the repository and branch, and set the main
   file path to `app.py`.
4. In **Advanced settings**, choose Python 3.10 or 3.11.
5. Confirm that `requirements.txt` is in the repository root and includes the
   app's runtime dependencies. Deploy, then review the build logs if dependency
   installation or startup fails.
6. Open the deployed app and verify both navigation pages, the default CSV,
   model benchmark, and patient form.

For another dataset, upload a CSV with a detectable outcome column and
predictor columns. The default 80/20 split is stratified; the model uses up to
five stratified folds depending on the smallest training class.
