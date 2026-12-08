
import pandas as pd
import joblib

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "cbis_ddsm" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def train_dataset(dataset_type):

    train_df = pd.read_csv(DATA_DIR / f"{dataset_type}_train.csv")
    test_df = pd.read_csv(DATA_DIR / f"{dataset_type}_test.csv")

    X_train = train_df.drop(columns=["label"])
    y_train = train_df["label"]

    X_test = test_df.drop(columns=["label"])
    y_test = test_df["label"]

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ),

        "SVM": SVC(
            probability=True,
            random_state=42,
            class_weight="balanced"
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        )
    }

    results = []

    print(f"\n{'=' * 45}")
    print(f"{dataset_type.upper()} MODEL TRAINING")
    print(f"{'=' * 45}")

    for name, model in models.items():

        print(f"\nTraining: {name}")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )
        roc_auc = roc_auc_score(y_test, probabilities)

        results.append({
            "Dataset": dataset_type.upper(),
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": roc_auc
        })

        model_name = name.lower().replace(" ", "_")

        joblib.dump(
            model,
            MODEL_DIR / f"{dataset_type}_{model_name}.joblib"
        )

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")

    return results


if __name__ == "__main__":

    all_results = []

    all_results.extend(train_dataset("mass"))
    all_results.extend(train_dataset("calc"))

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        OUTPUT_DIR / "mammography_model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    print("\nResults saved successfully!")
