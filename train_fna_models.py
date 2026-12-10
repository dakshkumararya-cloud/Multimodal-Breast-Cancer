"""Train five independent classifiers on the Wisconsin Diagnostic Breast Cancer (WDBC) FNA dataset.

Run from the project root:
    python train_fna_models.py

The script creates saved sklearn pipelines in models/ and evaluation outputs in outputs/.
Positive class: malignant (M=1); negative class: benign (B=0).
"""
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fna" / "wdbc.data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

COLUMNS = [
    "id", "diagnosis", "radius_mean", "texture_mean", "perimeter_mean",
    "area_mean", "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se", "smoothness_se",
    "compactness_se", "concavity_se", "concave_points_se", "symmetry_se",
    "fractal_dimension_se", "radius_worst", "texture_worst", "perimeter_worst",
    "area_worst", "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave_points_worst", "symmetry_worst", "fractal_dimension_worst"
]

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"WDBC data file not found: {DATA}")
    frame = pd.read_csv(DATA, header=None, names=COLUMNS)
    X = frame.drop(columns=["id", "diagnosis"])
    y = frame["diagnosis"].map({"B": 0, "M": 1})
    if y.isna().any():
        raise ValueError("Unexpected diagnosis labels in WDBC data.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    classifiers = {
        "Logistic Regression": ("logistic_regression",
            LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": ("random_forest",
            RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")),
        "SVM": ("svm",
            SVC(probability=True, random_state=42, class_weight="balanced")),
        "K-Nearest Neighbors": ("knn", KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": ("decision_tree",
            DecisionTreeClassifier(random_state=42, class_weight="balanced")),
    }

    rows = []
    for name, (slug, classifier) in classifiers.items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        rows.append({
            "Dataset": "WDBC / FNA",
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0),
            "ROC AUC": roc_auc_score(y_test, probabilities),
        })
        joblib.dump(pipeline, MODEL_DIR / f"fna_{slug}.joblib")

        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        pd.DataFrame(
            matrix,
            index=["Actual Benign", "Actual Malignant"],
            columns=["Predicted Benign", "Predicted Malignant"],
        ).to_csv(OUTPUT_DIR / f"fna_{slug}_confusion_matrix.csv")

        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
        pd.DataFrame({
            "False positive rate": false_positive_rate,
            "True positive rate": true_positive_rate,
        }).to_csv(OUTPUT_DIR / f"fna_{slug}_roc_curve.csv", index=False)

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "fna_model_comparison.csv", index=False)
    # Save the exact held-out partition for reproducibility and app transparency.
    test_export = X_test.copy()
    test_export.insert(0, "diagnosis", y_test.map({0: "Benign", 1: "Malignant"}))
    test_export.to_csv(OUTPUT_DIR / "fna_test_split.csv", index=False)

    print("WDBC FNA model training completed.")
    print(f"Records: {len(frame)} | Features: {X.shape[1]}")
    print(f"Training records: {len(X_train)} | Held-out test records: {len(X_test)}")
    print(results.to_string(index=False, formatters={
        c: (lambda value: f"{value:.4f}") for c in
        ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
    }))
    print(f"Saved five FNA pipelines to: {MODEL_DIR}")
    print(f"Saved evaluation outputs to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
