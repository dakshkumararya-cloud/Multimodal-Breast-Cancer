# Breast Cancer Classification — Streamlit App

This deployment package contains a Streamlit interface for the supplied breast-cancer project.

## Features
- Project overview for the supplied datasets.
- Model-performance table and comparison charts for CBIS-DDSM MASS and CALC.
- Prediction using the ten saved MASS/CALC machine-learning models and their saved preprocessing pipelines.
- Explorer for the included Wisconsin Diagnostic Breast Cancer (WDBC) FNA dataset.

## Important scope note
The supplied project includes the WDBC FNA dataset, but it does **not** include a trained FNA model. The saved classifiers are separate MASS and CALC mammography-metadata models. The supplied files do not demonstrate a trained model fusing mammography and FNA inputs. The app makes this limitation explicit rather than presenting an unimplemented fusion model.

## Run locally
Use Python 3.12.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload the contents of this folder to its root.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
4. Deploy. When the build finishes, Streamlit provides a shareable public URL.

Keep the `data/`, `models/`, and `outputs/` folders in the repository. Do not upload a local `.venv` or `venv` folder.

## Safety
This is an educational research prototype, not a medical device. Predictions and probabilities are not diagnoses and must not be used for clinical decisions.
