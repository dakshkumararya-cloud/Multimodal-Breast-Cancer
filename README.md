# Breast Cancer Classification — Streamlit Application

This package expands the original research/educational Streamlit interface while retaining the supplied project assets and trained mammography models.

## Navigation
The current application has eight sidebar pages:
- Project Overview
- Dataset Explorer
- Data Preprocessing
- Model Evaluation (stored benchmark, single-model held-out evaluation, and all-classifier confusion-matrix tabs)
- Interactive Prediction (MASS/CALC metadata only)
- WDBC / FNA Analysis (descriptive exploration only)
- Methodology & Limitations
- Downloads & Resources

## Project scope
- MASS and CALC: five saved classifiers per dataset, ten saved mammography models in total.
- WDBC/FNA: 569 records and 30 numeric features, for exploratory analysis only.
- No trained WDBC/FNA classifier or combined mammography + FNA fusion model is included.
- The saved classifiers were trained on the processed model-ready splits in `data/cbis_ddsm/processed/`. Held-out evaluation in the app uses those same processed test splits, so it is comparable with the training script's stored benchmark outputs.
- The cleaned MASS/CALC CSVs are raw view-level source tables and can contain more rows than the model-ready splits. The app labels these counts separately.
- This is not external clinical validation.

## Run locally
Install the packages in `requirements.txt`, then run:
```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload the complete contents of this folder to the root of your GitHub repository.
2. Open https://share.streamlit.io/ and choose **Create app**.
3. Select the repository, branch `main`, and main file path `app.py`.
4. Deploy.

Keep the `data`, `models`, `outputs`, and `.streamlit` folders in the repository. Do not upload unrelated credentials or private files.

## Important
For research and educational use only. This prototype is not a medical device and must not be used to diagnose, screen, or guide treatment.
