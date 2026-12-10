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

st.set_page_config(page_title="Breast Cancer AI", page_icon="🎗️", layout="wide")

st.markdown("""
<style>
:root {
  --app-bg: #050907;
  --sidebar-bg: #071a12;
  --panel-bg: #0b1510;
  --panel-border: rgba(112, 190, 143, .20);
  --accent: #68c994;
  --accent-bright: #8ce0ad;
  --muted: #9aa99f;
}
.stApp, [data-testid="stAppViewContainer"] {
  background: radial-gradient(ellipse at 75% 100%, rgba(13,74,43,.17), transparent 42%), var(--app-bg);
  color: #edf4ef;
}
[data-testid="stHeader"] { background: rgba(5,9,7,.96); }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #071a12 0%, #06130d 58%, #040d09 100%);
  border-right: 1px solid rgba(112,190,143,.20);
}
[data-testid="stSidebar"] > div:first-child { background: transparent; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 {
  color: #f0f7f2; letter-spacing: -.02em;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color: #a6b7ac; font-size: .78rem; line-height: 1.45;
}
[data-testid="stSidebar"] .nav-heading {
  color: #69d49a; font-size: .69rem; font-weight: 800;
  letter-spacing: .075em; text-transform: uppercase;
  margin: .8rem 0 .28rem;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > label { display:none; }
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
  gap: .12rem;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  padding: .12rem .15rem; color: #d5e2d9; font-size: .82rem;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { color: var(--accent-bright); }
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] {
  color: #8ce0ad; font-weight: 700;
}
[data-testid="stSidebar"] hr { border-color: rgba(112,190,143,.20); }
[data-testid="stSidebar"] .nav-heading {
  color: #69d49a; font-size: .69rem; font-weight: 800;
  letter-spacing: .075em; text-transform: uppercase;
  margin: .85rem 0 .35rem;
}
.block-container { padding-top: 1.55rem; padding-bottom: 2.5rem; max-width: 1500px; }
h1, h2, h3 { color: #f1f7f3; letter-spacing: -.025em; }
h2, h3 { margin-top: .8rem; }
p, li { color: #d4dfd8; }
[data-testid="stMetric"] {
  background: linear-gradient(145deg, rgba(19,43,30,.88), rgba(8,20,13,.94));
  border: 1px solid var(--panel-border); padding: 14px 16px; border-radius: 12px;
}
[data-testid="stMetricLabel"] { color: #a8b9ae; }
[data-testid="stMetricValue"] { color: #e8f5ec; }
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(145deg, rgba(13,29,20,.78), rgba(7,15,10,.88));
  border: 1px solid var(--panel-border); border-radius: 13px;
}
[data-testid="stAlert"] { border-radius: 10px; }
.stAlert [data-testid="stMarkdownContainer"] p { color: inherit; }
.stButton > button, [data-testid="stFormSubmitButton"] > button, .stDownloadButton > button {
  color: #f0fff4; border: 1px solid rgba(116,211,151,.38);
  border-radius: 8px; font-weight: 650;
  background: linear-gradient(105deg, #174c31 0%, #247447 48%, #155b36 100%);
  box-shadow: 0 3px 14px rgba(17,91,51,.18);
  transition: filter .15s ease, transform .15s ease;
}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover, .stDownloadButton > button:hover {
  color: white; border-color: #8ce0ad; filter: brightness(1.15); transform: translateY(-1px);
}
[data-baseweb="select"] > div, [data-baseweb="input"] > div,
[data-baseweb="textarea"] > div, [data-baseweb="popover"] {
  background-color: #17231c; border-color: rgba(151,183,161,.28); border-radius: 7px;
}
[data-baseweb="select"] *, [data-baseweb="input"] input { color: #e8f1eb; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--panel-border); border-radius: 9px; overflow: hidden;
}
[data-testid="stTabs"] button { color: #b9c9bf; }
[data-testid="stTabs"] button[aria-selected="true"] {
  color: #8ce0ad; border-bottom-color: #68c994;
}
.hero {
  padding: 1.45rem 1.6rem; border-radius: 15px;
  background: linear-gradient(112deg, rgba(17,75,44,.62), rgba(8,30,19,.78) 55%, rgba(15,52,34,.48));
  border: 1px solid rgba(104,201,148,.27); margin-bottom: 1rem;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.025), 0 10px 35px rgba(0,0,0,.16);
}
.hero h1 { color: #f2fbf5; }
.small-muted { color: var(--muted); font-size: .88rem; }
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

def metric_pct(v):
    return f"{v:.1%}" if pd.notna(v) else "N/A"

def model_input_frame(df, dataset):
    pre = load_preprocessor(dataset)
    features = list(pre.feature_names_in_) if hasattr(pre, "feature_names_in_") else (
        DATASET_CONFIG[dataset]["numeric"] + DATASET_CONFIG[dataset]["categorical"]
    )
    return df[features].copy()

def validation_output(dataset, model_label):
    df = test_data(dataset)
    if df.empty or "label" not in df:
        raise ValueError(f"Test data for {dataset} is missing.")
    pre = load_preprocessor(dataset)
    model = load_model(dataset, model_label)
    X = model_input_frame(df, dataset)
    Xp = pre.transform(X)
    if hasattr(Xp, "toarray"):
        Xp = Xp.toarray()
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

# One radio group, with visual section headings matching the supplied sidebar reference.
st.sidebar.title("Breast Cancer")
st.sidebar.markdown("## Classification")
st.sidebar.markdown(
    '<div class="small-muted">Student research<br>prototype · CBIS-DDSM and WDBC</div>',
    unsafe_allow_html=True
)
st.sidebar.markdown('<div class="nav-heading">PROJECT &amp; DATA</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="nav-heading">MODEL EVALUATION</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="nav-heading">EXPLORATORY ANALYSIS</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="nav-heading">METHODOLOGY &amp;<br>RESOURCES</div>', unsafe_allow_html=True)

NAV_LABELS = [
    "Project Overview",
    "Dataset Explorer",
    "Data Preprocessing",
    "Model Evaluation",
    "Interactive Prediction",
    "WDBC / FNA Analysis",
    "Methodology & Limitations",
    "Downloads & Resources",
]
PAGE_BY_LABEL = {
    "Project Overview": "Project Overview",
    "Dataset Explorer": "Dataset Explorer",
    "Data Preprocessing": "Data Preprocessing",
    "Model Evaluation": "Model Performance",
    "Interactive Prediction": "Interactive Prediction",
    "WDBC / FNA Analysis": "FNA Dataset Analysis",
    "Methodology & Limitations": "Methodology & About",
    "Downloads & Resources": "Results & Downloads",
}
LABEL_BY_PAGE = {v: k for k, v in PAGE_BY_LABEL.items()}
if "active_nav_label" not in st.session_state:
    st.session_state.active_nav_label = "Project Overview"
selected_label = st.sidebar.radio(
    "Navigation",
    NAV_LABELS,
    key="active_nav_label",
    label_visibility="collapsed"
)
page = PAGE_BY_LABEL[selected_label]
st.sidebar.divider()
st.sidebar.caption(
    "For academic and research use only. This prototype is not a medical device "
    "and must not be used for screening, diagnosis or treatment decisions."
)

if page == "Project Overview":
    st.markdown('<div class="hero"><h1>🎗️ Breast Cancer Classification</h1><p>Machine-learning analysis of mammography metadata, accompanied by an FNA-derived breast-cancer dataset for exploration.</p></div>', unsafe_allow_html=True)
    st.write("Explore the datasets, inspect preprocessing, compare saved classifiers, review test-set validation and run an experimental mammography prediction.")
    mass_train, mass_test = train_data("MASS"), test_data("MASS")
    calc_train, calc_test = train_data("CALC"), test_data("CALC")
    fna, results = load_fna(), load_results()
    cols = st.columns(4)
    cols[0].metric("MASS records",f"{len(mass_train)+len(mass_test):,}")
    cols[1].metric("CALC records",f"{len(calc_train)+len(calc_test):,}")
    cols[2].metric("WDBC / FNA records",f"{len(fna):,}")
    cols[3].metric("Saved models (all datasets)",f"{len(results)+5:,}")
    st.subheader("Project components")
    left,right=st.columns(2)
    with left:
        st.markdown("**Mammography metadata — CBIS-DDSM**")
        st.write("• MASS: mass findings\n\n• CALC: calcification findings\n\n• Five classifiers per dataset\n\n• Ten saved models and two preprocessing pipelines")
    with right:
        st.markdown("**Fine-needle aspiration — WDBC**")
        st.write("• 569 records\\n\\n• 30 numeric cell-nucleus measurements\\n\\n• Benign and malignant labels\\n\\n• Five independently trained classifiers\\n\\n• Held-out test evaluation and FNA prediction")
    st.info("The mammography and FNA workflows are separate. No fused model combining both modalities is included in the supplied project.")
    st.subheader("Quick navigation")
    st.write("Use **Model Validation** to calculate test-set metrics from the saved models, **Interactive Prediction** to test mammography metadata, and **Dataset Explorer** to inspect all three datasets.")

elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
    dataset = st.selectbox("Choose dataset",["MASS","CALC","WDBC / FNA"])
    if dataset in DATASET_CONFIG:
        key=dataset
        tr,te=train_data(key),test_data(key)
        st.subheader(f"{key} — {DATASET_CONFIG[key]['description']}")
        a,b,c=st.columns(3); a.metric("Training records",f"{len(tr):,}"); b.metric("Test records",f"{len(te):,}"); c.metric("Total records",f"{len(tr)+len(te):,}")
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
        fna=load_fna(); st.subheader("WDBC fine-needle aspiration dataset")
        show_dataset_summary(fna,"WDBC")
        if not fna.empty:
            diagnosis=st.multiselect("Diagnosis filter",["Benign","Malignant"],default=["Benign","Malignant"])
            view=fna[fna["diagnosis"].isin(diagnosis)]
            st.bar_chart(view["diagnosis"].value_counts())
            st.dataframe(view,use_container_width=True,hide_index=True)
            st.download_button("Download filtered WDBC CSV",view.to_csv(index=False).encode(),file_name="wdbc_fna_exploration.csv",mime="text/csv")

elif page == "Data Preprocessing":
    st.title("Data Preprocessing")
    st.write("See the actual input records and the values produced after applying the saved preprocessing pipeline. This page demonstrates the transformation rather than displaying implementation code.")
    dataset = st.selectbox("Choose mammography dataset", ["MASS", "CALC"])
    try:
        pre = load_preprocessor(dataset)
        raw = train_data(dataset)
        if raw.empty:
            st.warning("Training data file is unavailable.")
        else:
            # Select only the features expected by the fitted preprocessor.
            feature_cols = list(pre.feature_names_in_) if hasattr(pre, "feature_names_in_") else (
                DATASET_CONFIG[dataset]["numeric"] + DATASET_CONFIG[dataset]["categorical"]
            )
            raw_features = raw[feature_cols].copy()
            st.subheader("1. Original data")
            st.caption(f"{dataset} training split — first 10 records before transformation.")
            st.dataframe(raw_features.head(10), use_container_width=True, hide_index=True)

            st.subheader("2. Apply the saved preprocessing pipeline")
            sample_n = min(10, len(raw_features))
            sample = raw_features.head(sample_n)
            transformed = pre.transform(sample)
            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()
            try:
                output_names = pre.get_feature_names_out()
            except Exception:
                output_names = [f"Processed feature {i+1}" for i in range(transformed.shape[1])]
            transformed_df = pd.DataFrame(transformed, columns=output_names, index=sample.index)
            st.success(f"Successfully transformed {sample_n} records into {transformed_df.shape[1]} model-ready features.")
            st.dataframe(transformed_df.round(3), use_container_width=True)

            st.subheader("3. What changed?")
            left, right = st.columns(2)
            left.metric("Input columns", f"{raw_features.shape[1]:,}")
            right.metric("Output columns", f"{transformed_df.shape[1]:,}")
            summary_rows = []
            if hasattr(pre, "transformers_"):
                for name, transformer, columns in pre.transformers_:
                    if name == "remainder" and transformer == "drop":
                        continue
                    summary_rows.append({
                        "Stage": str(name).replace("_", " ").title(),
                        "Input fields": ", ".join(map(str, columns)),
                        "Operation": str(transformer).split("(")[0]
                    })
            if summary_rows:
                st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
            st.markdown("""
            **How to read this demonstration**
            - Numerical fields are imputed using the fitted numerical preprocessing steps and standardised.
            - Categorical fields are imputed using the fitted categorical steps and one-hot encoded.
            - The fitted pipeline is applied consistently to the selected records; the model receives the transformed feature matrix, not the raw table.
            """)
            st.info("The pipeline was fitted during model preparation and is loaded here for inspection. This page applies it to sample training records; it does not refit the pipeline.")
    except Exception as exc:
        st.error(f"Could not demonstrate preprocessing: {exc}")

elif page == "Model Performance":
    st.title("Model Performance")
    results=load_results()
    if results.empty: st.error("The stored model-comparison file is missing."); st.stop()
    dataset_filter=st.selectbox("Dataset",["Both","MASS","CALC"])
    view=results if dataset_filter=="Both" else results[results["Dataset"]==dataset_filter]
    metric_cols=["Accuracy","Precision","Recall","F1 Score","ROC AUC"]
    display=view.copy()
    for col in metric_cols:
        if col in display: display[col]=display[col].map(metric_pct)
    st.subheader("Stored evaluation results")
    st.dataframe(display,use_container_width=True,hide_index=True)
    st.caption("These values are read from the supplied model-comparison CSV. See Model Validation for metrics recalculated against the supplied held-out test files.")
    if not view.empty:
        best=view.loc[view["Accuracy"].idxmax()]
        a,b,c=st.columns(3); a.metric("Highest stored accuracy",str(best["Model"])); b.metric("Dataset",str(best["Dataset"])); c.metric("Accuracy",metric_pct(best["Accuracy"]))
    selected=st.selectbox("Compare metric",metric_cols)
    chart=view.pivot(index="Model",columns="Dataset",values=selected)
    st.bar_chart(chart)
    st.subheader("Saved performance plots")
    graphs={"Accuracy":"accuracy.png","Precision":"precision.png","Recall":"recall.png","F1 Score":"f1_score.png","ROC AUC":"roc_auc.png"}
    tabs=st.tabs(list(graphs))
    for tab,(name,filename) in zip(tabs,graphs.items()):
        with tab:
            path=GRAPH_DIR/filename
            if path.exists(): st.image(str(path),use_container_width=True)
            else: st.info(f"Saved {name} plot not found.")

elif page == "Model Validation":
    st.title("Model Validation — Held-out Test Sets")
    st.write("Recalculates classification metrics by applying each saved model and its saved preprocessing pipeline to the supplied MASS or CALC test partition.")
    st.warning("This is internal dataset test-set evaluation, not external clinical validation.")
    dataset=st.selectbox("Dataset",["MASS","CALC"])
    model_label=st.selectbox("Classifier",list(MODEL_FILES))
    if st.button("Run test-set validation",type="primary"):
        try:
            metrics,cm,roc,n=validation_output(dataset,model_label)
            st.success(f"Evaluation completed on {n:,} supplied test records.")
            cols=st.columns(len(metrics))
            for col,(name,value) in zip(cols,metrics.items()): col.metric(name,metric_pct(value))
            st.subheader("Confusion matrix")
            st.dataframe(pd.DataFrame(cm,index=["Actual benign (0)","Actual malignant (1)"],columns=["Predicted benign (0)","Predicted malignant (1)"]),use_container_width=True)
            if not roc.empty:
                st.subheader("ROC curve data")
                st.line_chart(roc.set_index("False positive rate"))
                st.caption(f"ROC AUC: {metrics.get('ROC AUC',float('nan')):.4f}")
            st.caption("Positive class is label 1 as encoded in the supplied dataset.")
        except Exception as exc: st.error(f"Validation could not be completed: {exc}")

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

elif page == "Model Comparison":
    st.title("Side-by-side Model Comparison")
    results=load_results()
    if results.empty: st.error("No stored model comparison results found."); st.stop()
    dataset=st.selectbox("Dataset",["MASS","CALC"])
    subset=results[results["Dataset"]==dataset].copy()
    metric=st.selectbox("Ranking metric",["Accuracy","Precision","Recall","F1 Score","ROC AUC"])
    subset=subset.sort_values(metric,ascending=False)
    st.dataframe(subset.assign(**{metric:subset[metric].map(metric_pct)}),use_container_width=True,hide_index=True)
    st.subheader(f"{metric} by classifier")
    st.bar_chart(subset.set_index("Model")[[metric]])
    st.caption("Comparison is limited to the stored metrics provided with the project.")

elif page == "Confusion Matrices & ROC":
    st.title("Confusion Matrices & ROC")
    st.write("Choose a dataset and classifier to generate diagnostic evaluation plots from the supplied test partition.")
    dataset=st.selectbox("Dataset",["MASS","CALC"])
    model_label=st.selectbox("Classifier",list(MODEL_FILES))
    if st.button("Generate evaluation plots",type="primary"):
        try:
            metrics,cm,roc,n=validation_output(dataset,model_label)
            st.subheader(f"{dataset} — {model_label}")
            st.dataframe(pd.DataFrame(cm,index=["Actual 0","Actual 1"],columns=["Predicted 0","Predicted 1"]),use_container_width=True)
            if not roc.empty:
                st.line_chart(roc.set_index("False positive rate"))
                st.metric("ROC AUC",metric_pct(metrics["ROC AUC"]))
            else: st.info("This saved model does not expose a score suitable for ROC plotting.")
            st.caption(f"Generated from {n:,} held-out test records. Not external clinical validation.")
        except Exception as exc: st.error(f"Could not generate plots: {exc}")

elif page == "FNA Dataset Analysis":
    st.title("FNA Dataset Analysis — WDBC")
    fna=load_fna()
    if fna.empty: st.error("WDBC data file not found."); st.stop()
    benign=int((fna.diagnosis=="Benign").sum()); malignant=int((fna.diagnosis=="Malignant").sum())
    a,b,c=st.columns(3); a.metric("Total records",len(fna)); b.metric("Benign",benign); c.metric("Malignant",malignant)
    st.bar_chart(fna["diagnosis"].value_counts())
    numeric=[c for c in fna.columns if c not in ["id","diagnosis"]]
    feature=st.selectbox("Feature distribution",numeric)
    st.bar_chart(fna.groupby("diagnosis")[feature].mean())
    st.subheader("Descriptive statistics by diagnosis")
    st.dataframe(fna.groupby("diagnosis")[numeric].mean().T.round(3),use_container_width=True)
    st.subheader("FNA classifier comparison")
    fna_results = pd.read_csv(OUTPUT_DIR / "fna_model_comparison.csv") if (OUTPUT_DIR / "fna_model_comparison.csv").exists() else pd.DataFrame()
    if not fna_results.empty:
        st.dataframe(fna_results.style.format({c:"{:.1%}" for c in ["Accuracy","Precision","Recall","F1 Score","ROC AUC"]}), use_container_width=True, hide_index=True)
        best = fna_results.loc[fna_results["Accuracy"].idxmax()]
        st.success(f"Highest accuracy on this held-out split: {best['Model']} ({best['Accuracy']:.1%}).")
        selected_fna_model = st.selectbox("Choose FNA model for test-set details", list(MODEL_FILES.keys()))
        slug = {"Logistic Regression":"logistic_regression","Random Forest":"random_forest","SVM":"svm","K-Nearest Neighbors":"knn","Decision Tree":"decision_tree"}[selected_fna_model]
        fna_cm_path = OUTPUT_DIR / f"fna_{slug}_confusion_matrix.csv"
        if fna_cm_path.exists():
            st.caption("Confusion matrix on the stratified 20% held-out test split (benign = 0, malignant = 1).")
            st.dataframe(pd.read_csv(fna_cm_path, index_col=0), use_container_width=True)
        st.download_button("Download FNA model comparison CSV", fna_results.to_csv(index=False).encode(), file_name="fna_model_comparison.csv", mime="text/csv")
    else:
        st.warning("FNA model results are missing. Run train_fna_models.py to generate them.")

    st.subheader("Interactive FNA prediction")
    st.caption("Choose a real example from the WDBC dataset or use the synthetic dataset median, then edit any of the 30 measurements before classification.")

    preset = st.selectbox(
        "Starting example",
        ["Typical benign example", "Typical malignant example", "Dataset median (synthetic)"],
        key="fna_example_preset"
    )
    if preset == "Typical benign example":
        preset_rows = fna[fna["diagnosis"] == "Benign"]
        preset_row = preset_rows.iloc[0]
    elif preset == "Typical malignant example":
        preset_rows = fna[fna["diagnosis"] == "Malignant"]
        preset_row = preset_rows.iloc[0]
    else:
        preset_row = fna[numeric].median()

    model_choice = st.selectbox("Select trained FNA classifier", list(MODEL_FILES.keys()), key="fna_predict_model")
    slug = MODEL_FILES[model_choice]
    with st.form("fna_prediction_form"):
        entered = {}
        for start_idx in range(0, len(numeric), 3):
            feature_cols = st.columns(3)
            for col, feature_name in zip(feature_cols, numeric[start_idx:start_idx+3]):
                default_value = float(preset_row[feature_name])
                entered[feature_name] = col.number_input(
                    feature_name.replace("_"," ").title(),
                    value=default_value,
                    format="%.5f",
                    key=f"fna_input_{preset}_{feature_name}"
                )
        submitted = st.form_submit_button("Classify FNA sample")
    if submitted:
        model_path = MODEL_DIR / f"fna_{slug}.joblib"
        if model_path.exists():
            try:
                model = joblib.load(model_path)
                sample = pd.DataFrame([[entered[name] for name in numeric]], columns=numeric)
                prediction = int(model.predict(sample)[0])
                class_names = {0: "Benign", 1: "Malignant"}
                predicted_label = class_names.get(prediction, str(prediction))

                st.subheader("FNA classification result")
                if prediction == 1:
                    st.error(f"Model classification: {predicted_label.upper()}")
                else:
                    st.success(f"Model classification: {predicted_label.upper()}")

                result_cols = st.columns(2)
                result_cols[0].metric("Selected classifier", model_choice)
                result_cols[1].metric("Predicted class", predicted_label)

                if hasattr(model, "predict_proba"):
                    raw_probabilities = model.predict_proba(sample)[0]
                    model_classes = list(model.classes_)
                    probability_by_class = {
                        int(class_label): float(raw_probabilities[index])
                        for index, class_label in enumerate(model_classes)
                    }
                    benign_probability = probability_by_class.get(0)
                    malignant_probability = probability_by_class.get(1)
                    if benign_probability is not None and malignant_probability is not None:
                        prob_cols = st.columns(2)
                        prob_cols[0].metric("Benign-class probability", f"{benign_probability:.2%}")
                        prob_cols[1].metric("Malignant-class probability", f"{malignant_probability:.2%}")
                        st.progress(max(0.0, min(1.0, malignant_probability)))
                        st.caption("The progress bar represents the model-estimated malignant-class probability.")
                    else:
                        st.warning("The saved model's class labels did not contain both expected classes (0 = benign, 1 = malignant).")
                elif hasattr(model, "decision_function"):
                    st.info("This classifier provides a decision score rather than class probabilities. The predicted class is shown above; no probability is inferred.")
                else:
                    st.info("This classifier does not provide class probabilities. The predicted class is shown above.")

                st.warning("Educational demonstration only. Model probabilities are not calibrated clinical risk estimates and must not be used for diagnosis or treatment.")
            except Exception as exc:
                st.error(f"FNA prediction could not be completed: {exc}")
        else:
            st.error(f"Saved FNA model not found: {model_path.name}")
    st.download_button("Download WDBC dataset CSV",fna.to_csv(index=False).encode(),file_name="wdbc_fna_dataset.csv",mime="text/csv")

elif page == "Results & Downloads":
    st.title("Results & Downloads")
    results=load_results()
    st.subheader("Model comparison results")
    if not results.empty:
        st.dataframe(results,use_container_width=True,hide_index=True)
        st.download_button("Download model comparison CSV",results.to_csv(index=False).encode(),file_name="mammography_model_comparison.csv",mime="text/csv")
    st.subheader("Saved plots")
    for name in ["accuracy.png","precision.png","recall.png","f1_score.png","roc_auc.png"]:
        path=GRAPH_DIR/name
        if path.exists():
            with st.expander(name): st.image(str(path),use_container_width=True)
    st.caption("Downloads are limited to files already included in the supplied project package.")

elif page == "Methodology & About":
    st.title("Methodology & About")
    st.subheader("Mammography workflow")
    st.markdown("""
    1. Load the supplied cleaned CBIS-DDSM MASS and CALC case-description tables.
    2. Apply the saved preprocessing pipeline for the selected dataset.
    3. Use one of five saved classifiers: Logistic Regression, Random Forest, SVM, K-Nearest Neighbors or Decision Tree.
    4. Compare the supplied evaluation metrics and, where possible, recalculate metrics on the supplied held-out test partition.
    5. Use the saved model and matching preprocessor for interactive metadata prediction.
    """)
    st.subheader("WDBC / FNA workflow")
    st.write("The WDBC file contains 569 records, 30 numeric features, an identifier and a benign/malignant label. Five independent classifiers are trained and evaluated on a stratified held-out test split.")
    st.subheader("Scope and limitations")
    st.warning("The project contains separate mammography and FNA classification workflows. It does not include a patient-level multimodal fusion model, external clinical validation, or a clinical decision-support system.")
    st.subheader("Algorithms")
    st.write(", ".join(MODEL_FILES.keys()))
    st.caption("For educational and research use only. Not intended for diagnosis, screening or treatment decisions.")

st.divider()
st.caption("Breast Cancer Classification | Educational research prototype")
