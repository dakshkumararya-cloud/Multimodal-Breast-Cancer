
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULT_FILE = BASE_DIR / "outputs" / "mammography_model_comparison.csv"
GRAPH_DIR = BASE_DIR / "outputs" / "graphs"

MODEL_DIR = BASE_DIR / "models"

PROCESSED_DIR = BASE_DIR / "data" / "cbis_ddsm" / "processed"
CLEANED_DIR = BASE_DIR / "data" / "cbis_ddsm" / "cleaned"


# ==========================================
# STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🎗️",
    layout="wide"
)


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("🎗️ Breast Cancer Classification")

st.subheader(
    "Mammography-based Machine Learning Analysis"
)

st.info(
    "Educational research project for benign and malignant "
    "classification using mammography metadata."
)


# ==========================================
# LOAD MODEL COMPARISON RESULTS
# ==========================================

if not RESULT_FILE.exists():
    st.error(
        "Model comparison file not found. "
        "Please run model training first."
    )
    st.stop()

df = pd.read_csv(RESULT_FILE)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Project Navigation")

page = st.sidebar.radio(
    "Choose Section",
    [
        "Dashboard",
        "Cancer Prediction",
        "About Project"
    ]
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    dataset = st.sidebar.selectbox(
        "Select Dataset",
        ["Both", "MASS", "CALC"]
    )

    if dataset == "Both":
        filtered_df = df.copy()
    else:
        filtered_df = df[
            df["Dataset"] == dataset
        ].copy()

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", "3,508")
    col2.metric("Datasets", "2")
    col3.metric("Models Trained", "10")

    st.divider()

    # MODEL COMPARISON

    st.header("Machine Learning Model Comparison")

    st.dataframe(
        filtered_df.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC AUC": "{:.2%}"
        }),
        width="stretch"
    )

    # BEST ACCURACY MODEL

    st.subheader("Highest Accuracy Model")

    if not filtered_df.empty:

        best_model = filtered_df.loc[
            filtered_df["Accuracy"].idxmax()
        ]

        col1, col2 = st.columns(2)

        col1.metric(
            "Model",
            best_model["Model"]
        )

        col2.metric(
            "Accuracy",
            f"{best_model['Accuracy']:.2%}"
        )

    st.divider()

    # PERFORMANCE GRAPHS

    st.header("Performance Visualization")

    graph_files = {
        "Accuracy": "accuracy.png",
        "Precision": "precision.png",
        "Recall": "recall.png",
        "F1 Score": "f1_score.png",
        "ROC AUC": "roc_auc.png"
    }

    for metric, filename in graph_files.items():

        graph_path = GRAPH_DIR / filename

        if graph_path.exists():

            st.subheader(f"{metric} Comparison")

            st.image(
                str(graph_path),
                width="stretch"
            )

        else:

            st.warning(
                f"{filename} was not found."
            )


# ==========================================
# CANCER PREDICTION
# ==========================================

elif page == "Cancer Prediction":

    st.header("Benign / Malignant Prediction")

    st.write(
        "Enter mammography metadata and select a "
        "machine learning model to generate a prediction."
    )

    # DATASET SELECTION

    dataset_type = st.selectbox(
        "Select Mammography Dataset",
        ["MASS", "CALC"]
    )

    # MODEL SELECTION

    model_names = [
        "Logistic Regression",
        "Random Forest",
        "SVM",
        "KNN",
        "Decision Tree"
    ]

    selected_model = st.selectbox(
        "Select Machine Learning Model",
        model_names
    )

    model_key = selected_model.lower().replace(
        " ", "_"
    )

    # MODEL FILE

    model_path = (
        MODEL_DIR /
        f"{dataset_type.lower()}_{model_key}.joblib"
    )

    # PREPROCESSOR FILE

    preprocessor_path = (
        PROCESSED_DIR /
        f"{dataset_type.lower()}_preprocessor.joblib"
    )

    # ORIGINAL CLEANED TRAINING FILE

    if dataset_type == "MASS":

        train_file = (
            CLEANED_DIR /
            "mass_case_description_train_set.csv"
        )

    else:

        train_file = (
            CLEANED_DIR /
            "calc_case_description_train_set.csv"
        )

    # CHECK REQUIRED FILES

    required_files = [
        model_path,
        preprocessor_path,
        train_file
    ]

    missing_files = [
        str(file)
        for file in required_files
        if not file.exists()
    ]

    if missing_files:

        st.error("Required project files are missing:")

        for file in missing_files:
            st.write(file)

        st.stop()

    # LOAD SAVED FILES

    model = joblib.load(model_path)

    preprocessor = joblib.load(
        preprocessor_path
    )

    raw_train = pd.read_csv(
        train_file
    )

    # GET FEATURE NAMES

    numerical_features = list(
        preprocessor.transformers_[0][2]
    )

    categorical_features = list(
        preprocessor.transformers_[1][2]
    )

    # GET CATEGORIES FROM TRAINED ENCODER

    encoder = (
        preprocessor
        .named_transformers_["cat"]
        .named_steps["encoder"]
    )

    categories = encoder.categories_

    # VERIFY ORIGINAL CSV COLUMNS

    required_columns = (
        numerical_features +
        categorical_features
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in raw_train.columns
    ]

    if missing_columns:

        st.error(
            "Some original input columns are missing "
            "from the cleaned training CSV:"
        )

        st.write(missing_columns)

        st.stop()

    st.divider()

    # NUMERICAL INPUTS

    st.subheader("Enter Numerical Features")

    input_values = {}

    with st.form("prediction_form"):

        numerical_columns = st.columns(3)

        for i, feature in enumerate(
            numerical_features
        ):

            default_value = pd.to_numeric(
                raw_train[feature],
                errors="coerce"
            ).median()

            if pd.isna(default_value):
                default_value = 0.0

            with numerical_columns[i % 3]:

                input_values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=0.0,
                    value=float(default_value),
                    step=1.0
                )

        # CATEGORICAL INPUTS

        st.divider()

        st.subheader("Select Categorical Features")

        for feature, available_categories in zip(
            categorical_features,
            categories
        ):

            options = list(available_categories)

            input_values[feature] = st.selectbox(
                feature.replace("_", " ").title(),
                options
            )

        # SUBMIT BUTTON

        submitted = st.form_submit_button(
            "Predict Cancer Classification",
            type="primary"
        )

    # ======================================
    # PREDICTION RESULT
    # ======================================

    if submitted:

        input_df = pd.DataFrame(
            [input_values]
        )

        try:

            # APPLY SAVED PREPROCESSOR

            transformed_data = preprocessor.transform(
                input_df
            )

            # FIX SVM DENSE INPUT REQUIREMENT

            if selected_model == "SVM":

                if hasattr(transformed_data, "toarray"):

                    transformed_data = (
                        transformed_data.toarray()
                    )

            # MODEL PREDICTION

            prediction = model.predict(
                transformed_data
            )[0]

            st.divider()

            st.header("Prediction Result")

            if int(prediction) == 1:

                st.error(
                    "Model Prediction: MALIGNANT"
                )

            else:

                st.success(
                    "Model Prediction: BENIGN"
                )

            col1, col2 = st.columns(2)

            col1.metric(
                "Selected Dataset",
                dataset_type
            )

            col2.metric(
                "Selected Model",
                selected_model
            )

            # PREDICTION PROBABILITY

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    transformed_data
                )[0]

                classes = list(model.classes_)

                predicted_index = classes.index(
                    prediction
                )

                confidence = (
                    probabilities[predicted_index] * 100
                )

                st.subheader("Prediction Probability")

                st.metric(
                    "Probability for Predicted Class",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    float(confidence / 100)
                )

                st.caption(
                    "This is a model probability, not a "
                    "clinically validated measure of certainty."
                )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.header("About This Project")

    st.write("""
    This project uses two mammography metadata datasets:

    **1. MASS Dataset**

    Mammography mass classification.

    **2. CALC Dataset**

    Mammography calcification classification.

    Both datasets are processed and evaluated separately.
    """)

    st.subheader("Machine Learning Algorithms")

    st.write("""
    1. Logistic Regression
    2. Random Forest
    3. Support Vector Machine
    4. K-Nearest Neighbors
    5. Decision Tree
    """)

    st.subheader("Project Features")

    st.write("""
    - Mammography metadata preprocessing
    - Five machine learning algorithms per dataset
    - Model performance comparison
    - Benign and malignant prediction
    - Performance visualization
    """)

    st.warning(
        "This application is designed for educational "
        "and research purposes only. It is not a "
        "medical diagnostic system."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Breast Cancer Classification | Machine Learning Project"
)
