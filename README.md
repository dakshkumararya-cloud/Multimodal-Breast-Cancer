# Breast Cancer AI — Expanded Streamlit Application

This package expands the original research/educational Streamlit interface while retaining the supplied project assets and trained mammography models.

## Navigation
- Project Overview
- Dataset Explorer (MASS, CALC and WDBC/FNA)
- Data Preprocessing
- Model Performance
- Model Validation (recalculates metrics on the supplied held-out MASS/CALC test partitions)
- Interactive Prediction (MASS/CALC metadata only)
- Model Comparison
- Confusion Matrices & ROC
- FNA Dataset Analysis (exploration only)
- Results & Downloads
- Methodology & About

## Project scope
- MASS and CALC: five saved classifiers per dataset, ten saved mammography models in total.
- WDBC/FNA: 569 records and 30 numeric features, for exploratory analysis only.
- No trained WDBC/FNA classifier or combined mammography + FNA fusion model is included.
- Validation panels use the supplied held-out test partitions. This is not external clinical validation.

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


## FNA / WDBC classification (added)

The WDBC fine-needle aspiration dataset is now used for an independent supervised
classification workflow, in addition to descriptive exploration. It contains 569 records,
30 numerical nuclear measurements, and diagnosis labels (benign / malignant).

Run from the project root:

```bash
python train_fna_models.py
```

This trains five classifiers (Logistic Regression, Random Forest, SVM, K-Nearest
Neighbors, and Decision Tree) using a stratified 80/20 train/test split with
`random_state=42`. The preprocessing and classifier are saved together as sklearn
pipelines. Numerical missing values are median-imputed and features are standardised.
The positive class is malignant (1); benign is 0.

Outputs include `models/fna_*.joblib`, `outputs/fna_model_comparison.csv`,
per-model confusion matrices and ROC curve coordinates, and the exact held-out test
partition. The Streamlit FNA page displays the model comparison and offers an
interactive prediction form.

The mammography and FNA workflows remain independent. The project does not have
patient-linked observations and therefore does not implement patient-level multimodal
fusion. All predictions and metrics are for educational/research demonstration only,
not clinical diagnosis or calibrated clinical risk.
