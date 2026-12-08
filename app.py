from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MAMMO_DIR = DATA_DIR / "cbis_ddsm"
CLEANED_DIR = MAMMO_DIR / "cleaned"
PROCESSED_DIR = MAMMO_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
GRAPH_DIR = OUTPUT_DIR / "graphs"
FNA_FILE = DATA_DIR / "fna" / "wdbc.data"

st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.7rem; padding-bottom: 2.5rem;}
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 14px 16px;
        border-radius: 12px;
    }
    .hero {
        padding: 1.35rem 1.5rem;
        border-radius: 16px;
        background: linear-gradient(115deg, rgba(176, 76, 126, .17), rgba(115, 91, 174, .10));
        border: 1px solid rgba(176, 76, 126, .22);
        margin-bottom: 1rem;
    }
    .muted {color: #777; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Dataset and model helpers
# ---------------------------------------------------------------------
FNA_COLUMNS = [
    "id", "diagnosis",
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se",
    "smoothness_se", "compactness_se", "concavity_se",
    "concave_points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave_points_worst", "symmetry_worst", "fractal_dimension_worst",
]

MODEL_FILES = {
    "Logistic Regression": "logistic_regression",
    "Random Forest": "random_forest",
    "SVM": "svm",
    "K-Nearest Neighbors": "knn",
    "Decision Tree": "decision_tree",
}

DATASET_CONFIG = {
    "MASS": {
        "slug": "mass",
        "train_csv": "mass_case_description_train_set.csv",
        "numeric_labels": ["breast_density", "assessment", "subtlety"],
        "categorical_labels": ["mass shape", "mass margins"],
        "numeric_columns": ["breast_density", "assessment", "subtlety"],
        "categorical_columns": ["mass shape", "mass margins"],
        "description": "Mammography mass findings and associated metadata.",
    },
    "CALC": {
        "slug": "calc",
        "train_csv": "calc_case_description_train_set.csv",
        "numeric_labels": ["breast density", "assessment", "subtlety"],
        "categorical_labels": ["calc type", "calc distribution"],
        "numeric_columns": ["breast density", "assessment", "subtlety"],
        "categorical_columns": ["calc type", "calc distribution"],
        "description": "Mammography calcification findings and associated metadata.",
    },
}


@st.cache_data(show_spinner=False)
def load_results():
    path = OUTPUT_DIR / "mammography_model_comparison.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_training_data(dataset_key):
    cfg = DATASET_CONFIG[dataset_key]
    path = CLEANED_DIR / cfg["train_csv"]
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_fna_data():
    if not FNA_FILE.exists():
        return pd.DataFrame(columns=FNA_COLUMNS)
    frame = pd.read_csv(FNA_FILE, header=None, names=FNA_COLUMNS)
    frame["diagnosis"] = frame["diagnosis"].map({"M": "Malignant", "B": "Benign"})
    return frame


@st.cache_resource(show_spinner="Loading trained model...")
def load_model(dataset_key, model_label):
    slug = DATASET_CONFIG[dataset_key]["slug"]
    model_file = MODEL_FILES[model_label]
    path = MODEL_DIR / f"{slug}_{model_file}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found: {path.name}")
    return joblib.load(path)


@st.cache_resource(show_spinner="Loading preprocessing pipeline...")
def load_preprocessor(dataset_key):
    slug = DATASET_CONFIG[dataset_key]["slug"]
    path = PROCESSED_DIR / f"{slug}_preprocessor.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Preprocessor not found: {path.name}")
    return joblib.load(path)


def safe_metric(value):
    return f"{value:.1%}" if pd.notna(value) else "N/A"


# ---------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------
st.sidebar.title("🎗️ Breast Cancer AI")
st.sidebar.caption("Research and educational application")
page = st.sidebar.radio(
    "Navigate",
    [
        "Project Overview",
        "Model Performance",
        "Mammography Prediction",
        "FNA Dataset Explorer",
        "About & Methodology",
    ],
)
st.sidebar.divider()
st.sidebar.caption(
    "For educational and research use only. This tool is not a medical "
    "device and must not be used to diagnose or guide treatment."
)

# ---------------------------------------------------------------------
# Project overview
# ---------------------------------------------------------------------
if page == "Project Overview":
    st.markdown(
        """
        <div class="hero">
          <h1>🎗️ Breast Cancer Classification</h1>
          <p>Machine-learning analysis of mammography metadata, with an
          accompanying fine-needle aspiration (FNA) breast-cancer dataset.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(
        "Explore the available datasets, compare the trained mammography "
        "classifiers, and test the saved models with manually entered "
        "mammography metadata."
    )

    results = load_results()
    mass_train = load_training_data("MASS") if (CLEANED_DIR / DATASET_CONFIG["MASS"]["train_csv"]).exists() else pd.DataFrame()
    calc_train = load_training_data("CALC") if (CLEANED_DIR / DATASET_CONFIG["CALC"]["train_csv"]).exists() else pd.DataFrame()
    fna = load_fna_data()

    mass_test_path = CLEANED_DIR / "mass_case_description_test_set.csv"
    calc_test_path = CLEANED_DIR / "calc_case_description_test_set.csv"
    mass_test_n = len(pd.read_csv(mass_test_path)) if mass_test_path.exists() else 0
    calc_test_n = len(pd.read_csv(calc_test_path)) if calc_test_path.exists() else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MASS records", f"{len(mass_train) + mass_test_n:,}")
    c2.metric("CALC records", f"{len(calc_train) + calc_test_n:,}")
    c3.metric("FNA records", f"{len(fna):,}")
    c4.metric("Saved mammography models", f"{len(results):,}" if not results.empty else "0")

    st.subheader("Project components")
    left, right = st.columns(2)
    with left:
        st.markdown("**Mammography metadata — CBIS-DDSM**")
        st.write(
            "- MASS: mass findings\n"
            "- CALC: calcification findings\n"
            "- Five trained classifiers for each dataset\n"
            "- Saved preprocessing pipelines and evaluation metrics"
        )
    with right:
        st.markdown("**Fine-needle aspiration — WDBC**")
        st.write(
            "- 569 samples\n"
            "- 30 numeric cell-nucleus features\n"
            "- Benign and malignant labels\n"
            "- Dataset exploration is provided; no trained FNA model "
            "was included in the supplied project files"
        )

    st.info(
        "The supplied project contains separate mammography and FNA data "
        "workflows. The saved classifiers in this application are trained "
        "on MASS and CALC mammography metadata; the supplied files do not "
        "contain a fused multimodal model."
    )

# ---------------------------------------------------------------------
# Model performance
# ---------------------------------------------------------------------
elif page == "Model Performance":
    st.title("Model Performance")
    results = load_results()
    if results.empty:
        st.error("The model comparison file is missing or empty.")
        st.stop()

    dataset_filter = st.selectbox("Dataset", ["Both", "MASS", "CALC"])
    view = results if dataset_filter == "Both" else results[results["Dataset"] == dataset_filter]

    metric_cols = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
    st.subheader("Evaluation results")
    display = view.copy()
    for col in metric_cols:
        if col in display:
            display[col] = display[col].map(safe_metric)
    st.dataframe(display, use_container_width=True, hide_index=True)

    if not view.empty:
        best = view.loc[view["Accuracy"].idxmax()]
        a, b, c = st.columns(3)
        a.metric("Highest accuracy model", str(best["Model"]))
        b.metric("Dataset", str(best["Dataset"]))
        c.metric("Accuracy", safe_metric(best["Accuracy"]))

    st.subheader("Metric comparisons")
    selected_metric = st.selectbox("Choose metric", metric_cols, index=0)
    chart_data = view.pivot(index="Model", columns="Dataset", values=selected_metric)
    st.bar_chart(chart_data, y_label=selected_metric, height=360)

    st.subheader("Saved performance graphs")
    graph_names = {
        "Accuracy": "accuracy.png",
        "Precision": "precision.png",
        "Recall": "recall.png",
        "F1 Score": "f1_score.png",
        "ROC AUC": "roc_auc.png",
    }
    tabs = st.tabs(list(graph_names.keys()))
    for tab, (metric, filename) in zip(tabs, graph_names.items()):
        with tab:
            graph_path = GRAPH_DIR / filename
            if graph_path.exists():
                st.image(str(graph_path), use_container_width=True)
            else:
                st.warning(f"Graph not found: {filename}")

# ---------------------------------------------------------------------
# Mammography prediction
# ---------------------------------------------------------------------
elif page == "Mammography Prediction":
    st.title("Mammography Metadata Prediction")
    st.write(
        "Choose the mammography dataset and one of the saved classifiers. "
        "Enter the metadata fields, then submit the form."
    )
    st.warning(
        "This is an experimental educational model. A prediction or model "
        "probability is not a clinical diagnosis."
    )

    dataset_key = st.selectbox("Mammography dataset", ["MASS", "CALC"])
    model_label = st.selectbox("Machine-learning model", list(MODEL_FILES.keys()))
    cfg = DATASET_CONFIG[dataset_key]

    try:
        preprocessor = load_preprocessor(dataset_key)
        model = load_model(dataset_key, model_label)
        train_df = load_training_data(dataset_key)
    except Exception as exc:
        st.error(f"Could not load the required project files: {exc}")
        st.stop()

    numeric_features = list(preprocessor.transformers_[0][2])
    categorical_features = list(preprocessor.transformers_[1][2])
    encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    category_values = encoder.categories_

    st.caption(cfg["description"])
    st.subheader("Enter mammography features")

    with st.form("mammography_prediction_form"):
        values = {}
        numeric_cols = st.columns(3)
        for idx, feature in enumerate(numeric_features):
            series = pd.to_numeric(train_df[feature], errors="coerce")
            median = float(series.median()) if series.notna().any() else 0.0
            minimum = float(series.min()) if series.notna().any() else 0.0
            maximum = float(series.max()) if series.notna().any() else max(median, 1.0)
            step = 1.0
            with numeric_cols[idx % 3]:
                values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=min(0.0, minimum),
                    max_value=max(maximum * 2, median + 1, 1.0),
                    value=median,
                    step=step,
                    help=f"Training-data median: {median:g}",
                )

        st.markdown("**Categorical features**")
        categorical_cols = st.columns(2)
        for idx, (feature, categories) in enumerate(zip(categorical_features, category_values)):
            options = [str(x) for x in categories]
            with categorical_cols[idx % 2]:
                values[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options,
                )

        submitted = st.form_submit_button(
            "Run prediction",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            input_frame = pd.DataFrame([values], columns=numeric_features + categorical_features)
            transformed = preprocessor.transform(input_frame)
            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()

            prediction = model.predict(transformed)[0]
            classes = list(model.classes_)
            malignant_index = classes.index(1) if 1 in classes else None

            st.divider()
            st.subheader("Model output")
            if int(prediction) == 1:
                st.error("Model classification: MALIGNANT")
            else:
                st.success("Model classification: BENIGN")

            col_a, col_b = st.columns(2)
            col_a.metric("Dataset", dataset_key)
            col_b.metric("Selected model", model_label)

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(transformed)[0]
                if malignant_index is not None:
                    malignant_probability = float(probabilities[malignant_index])
                    benign_probability = 1.0 - malignant_probability
                    st.markdown("**Model-estimated class probabilities**")
                    p1, p2 = st.columns(2)
                    p1.metric("Benign", f"{benign_probability:.1%}")
                    p2.metric("Malignant", f"{malignant_probability:.1%}")
                    st.progress(malignant_probability)
                    st.caption(
                        "These are model outputs, not calibrated clinical risk "
                        "estimates or measures of diagnostic certainty."
                    )
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")

# ---------------------------------------------------------------------
# FNA dataset explorer
# ---------------------------------------------------------------------
elif page == "FNA Dataset Explorer":
    st.title("Fine-Needle Aspiration (FNA) Dataset")
    st.write(
        "The supplied WDBC file contains measurements computed from digitised "
        "fine-needle aspirate images of breast masses. This section explores "
        "the tabular data included in the project."
    )
    fna = load_fna_data()
    if fna.empty:
        st.error("FNA data file was not found.")
        st.stop()

    benign_n = int((fna["diagnosis"] == "Benign").sum())
    malignant_n = int((fna["diagnosis"] == "Malignant").sum())
    a, b, c = st.columns(3)
    a.metric("Total samples", f"{len(fna):,}")
    b.metric("Benign samples", f"{benign_n:,}")
    c.metric("Malignant samples", f"{malignant_n:,}")

    st.subheader("Diagnosis distribution")
    st.bar_chart(fna["diagnosis"].value_counts())

    st.subheader("Explore records")
    diagnosis_filter = st.multiselect(
        "Filter diagnosis",
        ["Benign", "Malignant"],
        default=["Benign", "Malignant"],
    )
    filtered = fna[fna["diagnosis"].isin(diagnosis_filter)]
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    st.download_button(
        "Download displayed FNA data as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="fna_wdbc_data.csv",
        mime="text/csv",
    )

    st.subheader("Feature summary")
    feature = st.selectbox(
        "Select a feature",
        [c for c in fna.columns if c not in ["id", "diagnosis"]],
    )
    summary = fna.groupby("diagnosis")[feature].agg(["count", "mean", "median", "std"]).round(4)
    st.dataframe(summary, use_container_width=True)

    st.info(
        "The supplied project includes the WDBC dataset and its feature "
        "description, but does not include a trained FNA classifier or a "
        "fusion model combining FNA with mammography."
    )

# ---------------------------------------------------------------------
# About and methodology
# ---------------------------------------------------------------------
elif page == "About & Methodology":
    st.title("About the Project")
    st.markdown(
        """
        This application presents the datasets, saved machine-learning
        evaluation results, and prediction interface available in the
        uploaded project.

        **Mammography workflow**
        1. Cleaned CBIS-DDSM MASS and CALC case-description tables are loaded.
        2. Numerical fields are imputed and standardised.
        3. Categorical fields are imputed and one-hot encoded.
        4. Five classifiers are trained separately for MASS and CALC.
        5. Performance is reported using accuracy, precision, recall,
           F1-score and ROC AUC.
        6. Saved preprocessing pipelines and models are used for prediction.

        **FNA dataset**
        - The included WDBC dataset has 569 records and 30 numeric features,
          plus an ID and benign/malignant diagnosis label.
        - The uploaded project does not include a saved FNA prediction model.
        """
    )

    st.subheader("Algorithms included in the saved mammography models")
    st.write(
        "- Logistic Regression\n"
        "- Random Forest\n"
        "- Support Vector Machine (SVM)\n"
        "- K-Nearest Neighbors (KNN)\n"
        "- Decision Tree"
    )

    st.subheader("Important scope clarification")
    st.warning(
        "The supplied files contain two breast-cancer data sources, but the "
        "saved models are separate MASS and CALC mammography classifiers. "
        "There is no evidence in the supplied files of a trained multimodal "
        "fusion model combining mammography and FNA inputs."
    )

    st.caption(
        "Research/educational prototype only. Not intended for clinical "
        "diagnosis, screening decisions, or treatment recommendations."
    )

st.divider()
st.caption("Breast Cancer Classification | Educational research prototype")
