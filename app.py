from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CLEANED_DIR = DATA_DIR / "cbis_ddsm" / "cleaned"
PROCESSED_DIR = DATA_DIR / "cbis_ddsm" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
GRAPH_DIR = OUTPUT_DIR / "graphs"
FNA_FILE = DATA_DIR / "fna" / "wdbc.data"

st.set_page_config(page_title="Breast Cancer Classification", page_icon="🎗️", layout="wide")

st.markdown("""
<style>
:root {
  --lab-bg:#1b201d;
  --lab-panel:#242b26;
  --lab-panel-soft:#202722;
  --lab-border:#39443d;
  --lab-text:#e6eee8;
  --lab-muted:#a7b5aa;
  --lab-green:#55ad7b;
  --lab-green-dark:#367e58;
}
.stApp,[data-testid="stAppViewContainer"]{background:var(--lab-bg);color:var(--lab-text);}
[data-testid="stHeader"]{background:rgba(27,32,29,.94);}
[data-testid="stSidebar"]{background:#202722;border-right:1px solid #354039;}
[data-testid="stSidebar"] *{color:#dce7df;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong{color:#73c493;letter-spacing:.055em;font-size:.78rem;}
.block-container{padding-top:1.55rem;padding-bottom:2.6rem;max-width:1450px;}
h1,h2,h3,h4{color:#edf4ef!important;letter-spacing:-.012em;}
p,li,label,.stCaption{color:#c3cec6;}
[data-testid="stMetric"]{background:#242b26;border:1px solid #39443d;padding:14px 16px;border-radius:10px;box-shadow:none;}
[data-testid="stMetricLabel"]{color:#a7b5aa!important;}
[data-testid="stMetricValue"]{color:#e8f2eb!important;}
.hero{padding:1.45rem 1.6rem;border-radius:12px;background:#242d27;border:1px solid #3b5142;border-left:4px solid #55ad7b;margin-bottom:1.1rem;}
.hero h1{color:#eff6f0!important}.hero p{color:#b9c9bd!important;margin-bottom:.15rem;}
.small-muted{color:#a7b5aa;font-size:.88rem}
.stButton>button,[data-testid="stFormSubmitButton"] button{background:#367e58;color:#fff;border:1px solid #438f65;border-radius:7px;font-weight:600;}
.stButton>button:hover,[data-testid="stFormSubmitButton"] button:hover{background:#286744;border-color:#55ad7b;color:#fff;}
button:focus,[data-baseweb="radio"] input:focus-visible{outline-color:#65bd88!important;}
[data-baseweb="select"]>div,[data-baseweb="input"]>div{background:#242b26;border-color:#46534a;border-radius:7px;color:#e6eee8;}
[data-baseweb="popover"],[data-baseweb="menu"]{background:#242b26;color:#e6eee8;}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid #39443d;border-radius:8px;overflow:hidden;}
[data-testid="stAlert"]{border-radius:8px;}
[data-baseweb="tab-list"]{gap:.35rem;border-bottom-color:#39443d;}
button[role="tab"]{color:#b7c5bb;}
button[role="tab"][aria-selected="true"]{color:#78c996;border-bottom-color:#55ad7b;}
[data-testid="stRadio"] label:has(input:checked) div[ data-testid="stMarkdownContainer"]{color:#83d09e;}
[data-testid="stCheckbox"] label:has(input:checked) div{color:#83d09e;}
[data-testid="stSlider"] [role="slider"]{background:#55ad7b;border-color:#55ad7b;}
[data-testid="stProgressBar"]>div>div{background:#55ad7b;}
.prep-step{display:flex;gap:.75rem;align-items:flex-start;padding:.9rem;margin:.6rem 0;border:1px solid #39443d;border-radius:9px;background:#242b26;}
.prep-step-number{display:flex;align-items:center;justify-content:center;min-width:1.7rem;height:1.7rem;border-radius:50%;background:#294735;color:#8bd1a4;font-weight:700;}
.prep-step span{color:#b7c5bb;font-size:.9rem;}
.prep-flow{display:flex;align-items:center;justify-content:space-between;gap:.45rem;flex-wrap:wrap;padding:1rem;border:1px solid #39443d;border-radius:10px;background:#242b26;}
.prep-flow-box{flex:1;min-width:115px;text-align:center;padding:.85rem .55rem;border-radius:8px;background:#2b3b30;color:#dcebe0;font-weight:600;font-size:.9rem;}
.prep-flow-arrow{font-size:1.35rem;color:#78c996;}
hr{border-color:#39443d!important;}
</style>
""", unsafe_allow_html=True)

FNA_COLUMNS = [
    "id","diagnosis","radius_mean","texture_mean","perimeter_mean","area_mean",
    "smoothness_mean","compactness_mean","concavity_mean","concave_points_mean",
    "symmetry_mean","fractal_dimension_mean","radius_se","texture_se",
    "perimeter_se","area_se","smoothness_se","compactness_se","concavity_se",
    "concave_points_se","symmetry_se","fractal_dimension_se","radius_worst",
    "texture_worst","perimeter_worst","area_worst","smoothness_worst",
    "compactness_worst","concavity_worst","concave_points_worst",
    "symmetry_worst","fractal_dimension_worst"
]
MODEL_FILES = {
    "Logistic Regression":"logistic_regression",
    "Random Forest":"random_forest",
    "SVM":"svm",
    "K-Nearest Neighbors":"knn",
    "Decision Tree":"decision_tree"
}
DATASET_CONFIG = {
    "MASS": {
        "slug":"mass", "train":"mass_case_description_train_set.csv",
        "test":"mass_case_description_test_set.csv",
        "numeric":["breast_density","assessment","subtlety"],
        "categorical":["mass shape","mass margins"],
        "description":"CBIS-DDSM mass findings"
    },
    "CALC": {
        "slug":"calc", "train":"calc_case_description_train_set.csv",
        "test":"calc_case_description_test_set.csv",
        "numeric":["breast density","assessment","subtlety"],
        "categorical":["calc type","calc distribution"],
        "description":"CBIS-DDSM calcification findings"
    }
}

@st.cache_data(show_spinner=False)
def read_csv(path):
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_fna():
    if not FNA_FILE.exists():
        return pd.DataFrame(columns=FNA_COLUMNS)
    frame = pd.read_csv(FNA_FILE, header=None, names=FNA_COLUMNS)
    frame["diagnosis"] = frame["diagnosis"].map({"M":"Malignant","B":"Benign"})
    return frame

@st.cache_data(show_spinner=False)
def load_results():
    return read_csv(OUTPUT_DIR / "mammography_model_comparison.csv")

@st.cache_resource(show_spinner="Loading model...")
def load_model(dataset, model_label):
    return joblib.load(MODEL_DIR / f"{DATASET_CONFIG[dataset]['slug']}_{MODEL_FILES[model_label]}.joblib")

@st.cache_resource(show_spinner="Loading preprocessing pipeline...")
def load_preprocessor(dataset):
    return joblib.load(PROCESSED_DIR / f"{DATASET_CONFIG[dataset]['slug']}_preprocessor.joblib")

def train_data(dataset):
    return read_csv(CLEANED_DIR / DATASET_CONFIG[dataset]["train"])

def test_data(dataset):
    return read_csv(CLEANED_DIR / DATASET_CONFIG[dataset]["test"])

def processed_split_data(dataset, split):
    """Load the exact model-ready split used by src/train_models.py."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    return read_csv(PROCESSED_DIR / f"{DATASET_CONFIG[dataset]['slug']}_{split}.csv")

def metric_pct(v):
    return f"{v:.1%}" if pd.notna(v) else "N/A"

def model_input_frame(df, dataset):
    pre = load_preprocessor(dataset)
    features = list(pre.feature_names_in_) if hasattr(pre, "feature_names_in_") else (
        DATASET_CONFIG[dataset]["numeric"] + DATASET_CONFIG[dataset]["categorical"]
    )
    return df[features].copy()

def validation_output(dataset, model_label):
    # Evaluate on the same already-transformed test split used by the training script.
    df = processed_split_data(dataset, "test")
    if df.empty or "label" not in df:
        raise ValueError(f"Processed test data for {dataset} is missing.")
    model = load_model(dataset, model_label)
    Xp = df.drop(columns=["label"])
    y = pd.to_numeric(df["label"], errors="coerce").astype(int).to_numpy()
    pred = model.predict(Xp)
    cm = confusion_matrix(y, pred, labels=[0,1])
    result = {
        "Accuracy":accuracy_score(y,pred),
        "Precision":precision_score(y,pred,zero_division=0),
        "Recall":recall_score(y,pred,zero_division=0),
        "F1 Score":f1_score(y,pred,zero_division=0)
    }
    score = None
    if hasattr(model,"predict_proba"):
        score = model.predict_proba(Xp)[:, list(model.classes_).index(1)]
    elif hasattr(model,"decision_function"):
        raw = model.decision_function(Xp)
        score = raw if list(model.classes_)[-1] == 1 else -raw
    if score is not None and len(np.unique(y)) == 2:
        result["ROC AUC"] = roc_auc_score(y,score)
        fpr,tpr,_ = roc_curve(y,score)
        roc = pd.DataFrame({"False positive rate":fpr,"True positive rate":tpr})
    else:
        roc = pd.DataFrame()
    return result, cm, roc, len(df)

def show_dataset_summary(df, label):
    if df.empty:
        st.warning(f"{label} file is unavailable.")
        return
    a,b,c = st.columns(3)
    a.metric("Records", f"{len(df):,}")
    b.metric("Columns", f"{len(df.columns):,}")
    c.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)

# Sidebar
st.sidebar.title("Breast Cancer Classification")
st.sidebar.caption("Student research prototype · CBIS-DDSM and WDBC")
st.sidebar.markdown("**PROJECT & DATA**")
project_pages = ["Project Overview", "Dataset Explorer", "Data Preprocessing"]
st.sidebar.markdown("**MODEL EVALUATION**")
ml_pages = ["Model Evaluation", "Interactive Prediction"]
st.sidebar.markdown("**EXPLORATORY ANALYSIS**")
analysis_pages = ["WDBC / FNA Analysis"]
st.sidebar.markdown("**METHODOLOGY & RESOURCES**")
info_pages = ["Methodology & Limitations", "Downloads & Resources"]
page = st.sidebar.radio(
    "Project navigation",
    project_pages + ml_pages + analysis_pages + info_pages,
    label_visibility="collapsed"
)
st.sidebar.divider()
st.sidebar.caption(
    "For academic and research use only. This prototype is not a medical device "
    "and must not be used for screening, diagnosis or treatment decisions."
)

if page == "Project Overview":
    st.markdown('<div class="hero"><h1>🎗️ Breast Cancer Classification</h1><p>Machine-learning analysis of mammography metadata, accompanied by an FNA-derived breast-cancer dataset for exploration.</p></div>', unsafe_allow_html=True)
    st.write("Explore the datasets, inspect preprocessing, compare saved classifiers, review test-set validation and run an experimental mammography prediction.")
    mass_train, mass_test = processed_split_data("MASS", "train"), processed_split_data("MASS", "test")
    calc_train, calc_test = processed_split_data("CALC", "train"), processed_split_data("CALC", "test")
    mass_raw = len(train_data("MASS")) + len(test_data("MASS"))
    calc_raw = len(train_data("CALC")) + len(test_data("CALC"))
    fna, results = load_fna(), load_results()
    cols = st.columns(4)
    cols[0].metric("MASS model-ready records",f"{len(mass_train)+len(mass_test):,}")
    cols[1].metric("CALC model-ready records",f"{len(calc_train)+len(calc_test):,}")
    cols[2].metric("WDBC / FNA records",f"{len(fna):,}")
    cols[3].metric("Saved mammography models",f"{len(results):,}")
    st.caption(
        f"Raw cleaned source tables contain {mass_raw:,} MASS and {calc_raw:,} CALC view-level rows. "
        "Model-ready counts refer to processed train/test records used by the saved classifiers."
    )
    st.subheader("Project components")
    left,right=st.columns(2)
    with left:
        st.markdown("**Mammography metadata — CBIS-DDSM**")
        st.write("• MASS: mass findings\n\n• CALC: calcification findings\n\n• Five classifiers per dataset\n\n• Ten saved models and two preprocessing pipelines")
    with right:
        st.markdown("**Fine-needle aspiration — WDBC**")
        st.write("• 569 records\n\n• 30 numeric cell-nucleus measurements\n\n• 357 benign and 212 malignant records\n\n• Exploratory analysis only; no saved FNA classifier")
    st.info("The mammography and FNA workflows are separate. No fused model combining both modalities is included in the supplied project.")
    st.subheader("Quick navigation")
    st.write("Use **Model Evaluation** to review stored results and calculate test-set metrics from the saved models, **Interactive Prediction** to test mammography metadata, and **Dataset Explorer** to inspect all three datasets.")

elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
    dataset = st.selectbox("Choose dataset",["MASS","CALC","WDBC / FNA"])
    if dataset in DATASET_CONFIG:
        key=dataset
        tr,te=train_data(key),test_data(key)
        st.subheader(f"{key} — {DATASET_CONFIG[key]['description']}")
        a,b,c=st.columns(3); a.metric("Raw training rows",f"{len(tr):,}"); b.metric("Raw test rows",f"{len(te):,}"); c.metric("Total raw rows",f"{len(tr)+len(te):,}")
        model_train, model_test = processed_split_data(key, "train"), processed_split_data(key, "test")
        st.caption(
            f"Model-ready records used by saved classifiers: {len(model_train):,} training and "
            f"{len(model_test):,} test records. Raw source tables above are view-level records."
        )
        st.markdown("**Training data preview**"); show_dataset_summary(tr,key+" training")
        st.markdown("**Test data preview**"); show_dataset_summary(te,key+" test")
        if not tr.empty:
            st.subheader("Label distribution")
            if "label" in tr: st.bar_chart(tr["label"].value_counts().sort_index())
            feature_options=[x for x in tr.columns if x not in ["patient_id","image file path","cropped image file path","ROI mask file path"]]
            feature=st.selectbox("Inspect a feature",feature_options)
            st.write(tr[feature].value_counts(dropna=False).head(20).rename_axis(feature).to_frame("Count"))
        st.download_button(f"Download {key} training CSV",tr.to_csv(index=False).encode(),file_name=f"{key.lower()}_training.csv",mime="text/csv",disabled=tr.empty)
    else:
        fna = load_fna()
        st.subheader("WDBC / FNA dataset")
        show_dataset_summary(fna, "WDBC")
        if not fna.empty:
            st.caption(
                "This view provides a compact data preview. Diagnosis distribution and "
                "feature-level summaries are in WDBC / FNA Analysis."
            )
            st.dataframe(fna.head(10), use_container_width=True, hide_index=True)

elif page == "Data Preprocessing":
    st.title("Data Preprocessing")
    st.write(
        "This section explains how the supplied mammography metadata is prepared "
        "before it is passed to the saved classification models."
    )

    dataset = st.selectbox("Mammography dataset", ["MASS", "CALC"])
    try:
        pre = load_preprocessor(dataset)
        if not hasattr(pre, "transformers_"):
            raise ValueError("The saved preprocessing object does not expose fitted transformer details.")

        transformer_map = {
            name: (transformer, list(columns))
            for name, transformer, columns in pre.transformers_
            if name != "remainder"
        }
        num_transformer, numeric_fields = transformer_map.get("num", (None, []))
        cat_transformer, categorical_fields = transformer_map.get("cat", (None, []))

        st.success(f"Saved preprocessing pipeline loaded for {dataset}.")

        total_fields = len(numeric_fields) + len(categorical_fields)
        m1, m2, m3 = st.columns(3)
        m1.metric("Numerical features", len(numeric_fields))
        m2.metric("Categorical features", len(categorical_fields))
        m3.metric("Total input features", total_fields)

        st.subheader("How the data is prepared")
        st.caption(
            "The steps below are read from the fitted preprocessing pipeline "
            "saved with this project."
        )

        left, right = st.columns(2)
        with left:
            st.markdown("#### Numerical features")
            st.markdown("**Input fields**")
            st.write(", ".join(numeric_fields) if numeric_fields else "Not listed in the saved pipeline.")
            st.markdown(
                """
                <div class="prep-step">
                    <div class="prep-step-number">1</div>
                    <div><b>Missing-value imputation</b><br><span>Missing numerical values are filled using the median.</span></div>
                </div>
                <div class="prep-step">
                    <div class="prep-step-number">2</div>
                    <div><b>Feature standardisation</b><br><span>StandardScaler transforms numerical values to a common scale.</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("View numerical transformer details"):
                if num_transformer is not None:
                    st.code(str(num_transformer), language="text")
                st.write("Input columns:", numeric_fields)

        with right:
            st.markdown("#### Categorical features")
            st.markdown("**Input fields**")
            st.write(", ".join(categorical_fields) if categorical_fields else "Not listed in the saved pipeline.")
            st.markdown(
                """
                <div class="prep-step">
                    <div class="prep-step-number">1</div>
                    <div><b>Missing-value imputation</b><br><span>Missing categories are filled using the most frequent value.</span></div>
                </div>
                <div class="prep-step">
                    <div class="prep-step-number">2</div>
                    <div><b>One-hot encoding</b><br><span>Categorical values are converted into model-readable indicator features.</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("View categorical transformer details"):
                if cat_transformer is not None:
                    st.code(str(cat_transformer), language="text")
                st.write("Input columns:", categorical_fields)

        st.subheader("Model-ready data")
        st.markdown(
            """
            <div class="prep-flow">
                <div class="prep-flow-box">Raw mammography<br>metadata</div>
                <div class="prep-flow-arrow">→</div>
                <div class="prep-flow-box">Numerical + categorical<br>preprocessing</div>
                <div class="prep-flow-arrow">→</div>
                <div class="prep-flow-box">Transformed<br>features</div>
                <div class="prep-flow-arrow">→</div>
                <div class="prep-flow-box">Saved classifier</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info(
            "The fitted preprocessing pipeline is reused with the saved model. "
            "This page documents the existing pipeline; it does not retrain the "
            "pipeline or change the model inputs."
        )
        with st.expander("View complete saved pipeline (technical details)"):
            st.code(str(pre), language="text")

    except Exception as exc:
        st.error(f"Could not inspect the saved preprocessing pipeline: {exc}")

elif page == "Model Evaluation":
    st.title("Model Evaluation")
    st.write(
        "Review the stored benchmark results, then recalculate performance for a selected "
        "classifier on the supplied held-out test set."
    )
    results = load_results()
    if results.empty:
        st.error("The stored model-comparison file is missing.")
        st.stop()

    stored_tab, test_tab, matrix_tab = st.tabs([
        "Stored benchmark",
        "Held-out test evaluation",
        "All classifier confusion matrices"
    ])

    with stored_tab:
        st.caption(
            "These values are read from the project's saved comparison file. "
            "They are shown separately from the fresh test-set calculation."
        )
        dataset_filter = st.selectbox("Dataset", ["Both", "MASS", "CALC"], key="stored_dataset")
        view = results if dataset_filter == "Both" else results[results["Dataset"] == dataset_filter]
        metric_cols = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
        display = view.copy()
        for col in metric_cols:
            if col in display:
                display[col] = display[col].map(metric_pct)
        st.dataframe(display, use_container_width=True, hide_index=True)

        selected_metric = st.selectbox("Metric to compare", metric_cols, key="stored_metric")
        if not view.empty and selected_metric in view.columns:
            chart = view.pivot(index="Model", columns="Dataset", values=selected_metric)
            st.bar_chart(chart)
            best = view.loc[view[selected_metric].idxmax()]
            a, b, c = st.columns(3)
            a.metric(f"Highest {selected_metric.lower()}", str(best["Model"]))
            b.metric("Dataset", str(best["Dataset"]))
            c.metric("Score", metric_pct(best[selected_metric]))

    with test_tab:
        st.caption(
            "This reruns prediction using the saved classifier on the already-transformed "
            "model-ready test partition used by the training script and stored benchmark."
        )
        st.warning(
            "This is internal held-out test-set evaluation, not independent or external clinical validation."
        )
        dataset = st.selectbox("Test dataset", ["MASS", "CALC"], key="test_dataset")
        model_label = st.selectbox("Classifier", list(MODEL_FILES), key="test_model")
        if st.button("Run test-set evaluation", type="primary", key="run_test_eval"):
            try:
                metrics, cm, roc, n = validation_output(dataset, model_label)
                st.success(f"Evaluation completed on {n:,} model-ready held-out test records.")
                cols = st.columns(len(metrics))
                for col, (name, value) in zip(cols, metrics.items()):
                    col.metric(name, metric_pct(value))

                st.subheader("Confusion matrix")
                cm_frame = pd.DataFrame(
                    cm,
                    index=["Actual benign", "Actual malignant"],
                    columns=["Predicted benign", "Predicted malignant"]
                )
                st.dataframe(cm_frame, use_container_width=True)

                if not roc.empty:
                    st.subheader("Receiver operating characteristic (ROC)")
                    st.line_chart(roc.set_index("False positive rate"))
                    st.caption(f"ROC AUC: {metrics.get('ROC AUC', float('nan')):.4f}")
                st.caption(
                    "The positive class is label 1 (malignant) in the supplied datasets. "
                    "Results depend on the selected dataset, model and decision threshold."
                )
            except Exception as exc:
                st.error(f"Test-set evaluation could not be completed: {exc}")

    with matrix_tab:
        st.subheader("Confusion matrices for all saved classifiers")
        st.write(
            "Generate the ten confusion matrices from the saved MASS and CALC classifiers "
            "using their corresponding processed held-out test partitions."
        )
        st.warning(
            "These are internal held-out test results, not external clinical validation. "
            "The positive class is label 1 (malignant)."
        )
        matrix_scope = st.selectbox(
            "Datasets to include",
            ["Both MASS and CALC", "MASS only", "CALC only"],
            key="all_cm_scope"
        )
        if st.button(
            "Generate confusion matrices",
            type="primary",
            key="generate_all_confusion_matrices"
        ):
            selected_datasets = (
                ["MASS", "CALC"] if matrix_scope == "Both MASS and CALC"
                else ["MASS"] if matrix_scope == "MASS only"
                else ["CALC"]
            )
            generated = {}
            try:
                progress = st.progress(0, text="Evaluating saved classifiers...")
                total = len(selected_datasets) * len(MODEL_FILES)
                completed = 0
                for dataset_name in selected_datasets:
                    for classifier_name in MODEL_FILES:
                        _, cm, _, n_records = validation_output(dataset_name, classifier_name)
                        generated[(dataset_name, classifier_name)] = {
                            "matrix": cm.tolist(),
                            "records": n_records
                        }
                        completed += 1
                        progress.progress(
                            completed / total,
                            text=f"Evaluated {completed} of {total} classifiers"
                        )
                progress.empty()
                st.session_state["all_classifier_confusion_matrices"] = generated
                st.session_state["all_classifier_confusion_scope"] = matrix_scope
                st.success(
                    f"Generated {len(generated)} confusion matrices from the selected "
                    "model-ready held-out test partitions."
                )
            except Exception as exc:
                st.session_state.pop("all_classifier_confusion_matrices", None)
                st.error(f"Confusion-matrix generation could not be completed: {exc}")

        saved_matrices = st.session_state.get("all_classifier_confusion_matrices")
        saved_scope = st.session_state.get("all_classifier_confusion_scope")
        if saved_matrices and saved_scope == matrix_scope:
            matrix_rows = []
            selected_datasets = (
                ["MASS", "CALC"] if matrix_scope == "Both MASS and CALC"
                else ["MASS"] if matrix_scope == "MASS only"
                else ["CALC"]
            )
            for dataset_name in selected_datasets:
                st.markdown(f"### {dataset_name} — {DATASET_CONFIG[dataset_name]['description']}")
                classifier_names = list(MODEL_FILES)
                for start in range(0, len(classifier_names), 2):
                    display_cols = st.columns(2)
                    for col, classifier_name in zip(display_cols, classifier_names[start:start + 2]):
                        item = saved_matrices[(dataset_name, classifier_name)]
                        cm = np.asarray(item["matrix"], dtype=int)
                        cm_frame = pd.DataFrame(
                            cm,
                            index=["Actual benign", "Actual malignant"],
                            columns=["Predicted benign", "Predicted malignant"]
                        )
                        with col:
                            st.markdown(f"**{classifier_name}**")
                            st.caption(f"{item['records']:,} held-out test records")
                            st.dataframe(
                                cm_frame.style.background_gradient(cmap="Greens", axis=None).format("{:.0f}"),
                                use_container_width=True
                            )
                        matrix_rows.append({
                            "Dataset": dataset_name,
                            "Classifier": classifier_name,
                            "True negative": int(cm[0, 0]),
                            "False positive": int(cm[0, 1]),
                            "False negative": int(cm[1, 0]),
                            "True positive": int(cm[1, 1]),
                            "Test records": int(item["records"])
                        })
                st.divider()

            matrix_export = pd.DataFrame(matrix_rows)
            st.download_button(
                "Download confusion-matrix counts (CSV)",
                matrix_export.to_csv(index=False).encode("utf-8"),
                file_name="all_classifier_confusion_matrices.csv",
                mime="text/csv",
                key="download_all_confusion_matrices"
            )
        else:
            st.info(
                "Choose the datasets above and select **Generate confusion matrices** "
                "to calculate the matrices from the saved classifiers."
            )

elif page == "Interactive Prediction":
    st.title("Interactive Mammography Prediction")
    st.write("Enter metadata values and select one of the saved MASS or CALC classifiers.")
    st.warning("Experimental model output only — not a medical diagnosis.")
    dataset=st.selectbox("Dataset",["MASS","CALC"])
    model_label=st.selectbox("Classifier",list(MODEL_FILES))
    try:
        pre=load_preprocessor(dataset); model=load_model(dataset,model_label); train=train_data(dataset)
        numeric=list(pre.transformers_[0][2]); categorical=list(pre.transformers_[1][2])
        encoder=pre.named_transformers_["cat"].named_steps["encoder"]
        categories=encoder.categories_
        st.caption(DATASET_CONFIG[dataset]["description"])
        with st.form("prediction_form"):
            values={}
            st.markdown("**Numeric / ordinal fields**")
            cols=st.columns(3)
            for i,feature in enumerate(numeric):
                series=pd.to_numeric(train[feature],errors="coerce")
                median=float(series.median()) if series.notna().any() else 0
                lo=float(series.min()) if series.notna().any() else 0
                hi=float(series.max()) if series.notna().any() else max(1,median)
                with cols[i%3]:
                    values[feature]=st.number_input(feature.replace("_"," ").title(),min_value=min(0.0,lo),max_value=max(hi*2,median+1,1),value=median,step=1.0,help=f"Training-data median: {median:g}")
            st.markdown("**Categorical fields**")
            cols=st.columns(2)
            for i,(feature,cats) in enumerate(zip(categorical,categories)):
                with cols[i%2]: values[feature]=st.selectbox(feature.replace("_"," ").title(),[str(x) for x in cats])
            submitted=st.form_submit_button("Generate model output",type="primary",use_container_width=True)
        if submitted:
            frame=pd.DataFrame([values],columns=numeric+categorical)
            xp=pre.transform(frame)
            if hasattr(xp,"toarray"): xp=xp.toarray()
            pred=int(model.predict(xp)[0])
            st.subheader("Prediction output")
            if pred==1: st.error("Model classification: MALIGNANT")
            else: st.success("Model classification: BENIGN")
            a,b=st.columns(2); a.metric("Dataset",dataset); b.metric("Classifier",model_label)
            if hasattr(model,"predict_proba"):
                probs=model.predict_proba(xp)[0]
                classes=list(model.classes_)
                if 1 in classes:
                    malignant=float(probs[classes.index(1)])
                    a,b=st.columns(2); a.metric("Benign model probability",metric_pct(1-malignant)); b.metric("Malignant model probability",metric_pct(malignant))
                    st.progress(malignant)
                    st.caption("Probabilities are model outputs and are not calibrated clinical risk estimates.")
    except Exception as exc: st.error(f"Prediction components could not be loaded: {exc}")

elif page == "WDBC / FNA Analysis":
    st.title("WDBC / FNA Analysis")
    st.write(
        "Explore the Wisconsin Diagnostic Breast Cancer dataset, which contains "
        "measurements derived from fine-needle aspiration samples."
    )
    fna = load_fna()
    if fna.empty:
        st.error("The WDBC data file was not found.")
        st.stop()

    benign = int((fna.diagnosis == "Benign").sum())
    malignant = int((fna.diagnosis == "Malignant").sum())
    a, b, c = st.columns(3)
    a.metric("Records", f"{len(fna):,}")
    b.metric("Benign", f"{benign:,}")
    c.metric("Malignant", f"{malignant:,}")

    st.subheader("Diagnosis distribution")
    diagnosis_counts = fna["diagnosis"].value_counts().rename_axis("Diagnosis").to_frame("Records")
    left, right = st.columns([1, 1])
    with left:
        st.bar_chart(diagnosis_counts)
    with right:
        st.dataframe(diagnosis_counts, use_container_width=True)

    numeric = [col for col in fna.columns if col not in ["id", "diagnosis"]]
    feature = st.selectbox("Feature to inspect", numeric)
    st.subheader(f"{feature.replace('_', ' ').title()} by diagnosis")
    feature_summary = fna.groupby("diagnosis")[feature].agg(["count", "mean", "median", "std"]).round(3)
    st.dataframe(feature_summary, use_container_width=True)

    st.subheader("Feature summary")
    st.caption("Mean values for each numeric feature, grouped by the supplied diagnosis labels.")
    st.dataframe(fna.groupby("diagnosis")[numeric].mean().T.round(3), use_container_width=True)
    st.info(
        "This is descriptive analysis only. The project does not include a trained "
        "WDBC/FNA classifier or an FNA prediction function."
    )

elif page == "Downloads & Resources":
    st.title("Downloads & Resources")
    st.write(
        "Download the project datasets and saved evaluation summary used by this application. "
        "Files are provided as included in the project package."
    )

    download_options = {
        "MASS — training records": CLEANED_DIR / DATASET_CONFIG["MASS"]["train"],
        "MASS — held-out test records": CLEANED_DIR / DATASET_CONFIG["MASS"]["test"],
        "CALC — training records": CLEANED_DIR / DATASET_CONFIG["CALC"]["train"],
        "CALC — held-out test records": CLEANED_DIR / DATASET_CONFIG["CALC"]["test"],
    }
    for label, path in download_options.items():
        if path.exists():
            st.download_button(
                f"Download {label}",
                path.read_bytes(),
                file_name=path.name,
                mime="text/csv",
                key=f"download_{path.name}"
            )
        else:
            st.caption(f"{label}: file not available in this deployment.")

    fna = load_fna()
    if not fna.empty:
        st.download_button(
            "Download WDBC / FNA dataset (CSV)",
            fna.to_csv(index=False).encode("utf-8"),
            file_name="wdbc_fna_dataset.csv",
            mime="text/csv"
        )

    results = load_results()
    if not results.empty:
        st.download_button(
            "Download stored model comparison (CSV)",
            results.to_csv(index=False).encode("utf-8"),
            file_name="mammography_model_comparison.csv",
            mime="text/csv"
        )

    st.subheader("Project links")
    st.markdown(
        "- [Open the project repository](https://github.com/dakshkumararya-cloud/Multimodal-Breast-Cancer)\n"
        "- [Open the deployed Streamlit application](https://multimodal-breast-cancer-ux6xwfrxqkgpqnrr4d54q3.streamlit.app/)"
    )
    st.caption(
        "The downloads page contains source data and stored result files only. "
        "Model evaluation charts and test-set calculations are available under Model Evaluation."
    )

elif page == "Methodology & Limitations":
    st.title("Methodology & Limitations")
    st.subheader("Mammography workflow")
    st.markdown("""
    1. Load the supplied cleaned CBIS-DDSM MASS and CALC case-description tables.
    2. Apply the saved preprocessing pipeline for the selected dataset.
    3. Use one of five saved classifiers: Logistic Regression, Random Forest, SVM, K-Nearest Neighbors or Decision Tree.
    4. Compare the supplied evaluation metrics and, where possible, recalculate metrics on the supplied held-out test partition.
    5. Use the saved model and matching preprocessor for interactive metadata prediction.
    """)
    st.subheader("WDBC / FNA workflow")
    st.write("The WDBC file contains 569 records, 30 numeric features, an identifier and a benign/malignant label (357 benign and 212 malignant). It is used for data exploration and descriptive analysis only.")
    st.subheader("Scope and limitations")
    st.warning("The project contains separate mammography and FNA workflows. It does not include a trained FNA classifier, a patient-level multimodal fusion model, external clinical validation, or a clinical decision-support system.")
    st.subheader("Algorithms")
    st.write(", ".join(MODEL_FILES.keys()))
    st.caption("For educational and research use only. Not intended for diagnosis, screening or treatment decisions.")

st.divider()
st.caption("Breast Cancer Classification | Student research project")
