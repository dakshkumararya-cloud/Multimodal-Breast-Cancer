
import pandas as pd
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "cbis_ddsm" / "cleaned"
OUTPUT_DIR = BASE_DIR / "data" / "cbis_ddsm" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_dataset(dataset_type):

    # Select features according to dataset
    if dataset_type == "mass":

        features = [
            "breast_density",
            "assessment",
            "subtlety",
            "mass shape",
            "mass margins"
        ]

    elif dataset_type == "calc":

        features = [
            "breast density",
            "assessment",
            "subtlety",
            "calc type",
            "calc distribution"
        ]

    else:
        raise ValueError("Dataset must be 'mass' or 'calc'")

    # Numerical and categorical features
    numerical_features = [
        features[0],
        "assessment",
        "subtlety"
    ]

    categorical_features = features[3:]

    # Load training and testing data
    train_file = DATA_DIR / f"{dataset_type}_case_description_train_set.csv"
    test_file = DATA_DIR / f"{dataset_type}_case_description_test_set.csv"

    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)

    # Check required columns
    required_columns = features + ["label"]

    for column in required_columns:
        if column not in train_df.columns:
            raise ValueError(f"Missing column in training data: {column}")

        if column not in test_df.columns:
            raise ValueError(f"Missing column in testing data: {column}")

    # Separate features and labels
    X_train = train_df[features]
    X_test = test_df[features]

    y_train = train_df["label"]
    y_test = test_df["label"]

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing pipelines
    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    # Fit only on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform testing data using the same fitted pipeline
    X_test_processed = preprocessor.transform(X_test)

    # Convert sparse matrices to dense arrays if needed
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()

    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Create processed DataFrames
    train_processed_df = pd.DataFrame(
        X_train_processed,
        columns=feature_names
    )

    test_processed_df = pd.DataFrame(
        X_test_processed,
        columns=feature_names
    )

    # Add labels
    train_processed_df["label"] = y_train.reset_index(drop=True)
    test_processed_df["label"] = y_test.reset_index(drop=True)

    # Save processed datasets
    train_processed_df.to_csv(
        OUTPUT_DIR / f"{dataset_type}_train.csv",
        index=False
    )

    test_processed_df.to_csv(
        OUTPUT_DIR / f"{dataset_type}_test.csv",
        index=False
    )

    # Save fitted preprocessing pipeline
    joblib.dump(
        preprocessor,
        OUTPUT_DIR / f"{dataset_type}_preprocessor.joblib"
    )

    # Display results
    print(f"\n{'=' * 40}")
    print(f"{dataset_type.upper()} DATASET")
    print(f"{'=' * 40}")

    print("Training shape:", X_train_processed.shape)
    print("Testing shape:", X_test_processed.shape)

    print("Training labels:", y_train.value_counts().to_dict())
    print("Testing labels:", y_test.value_counts().to_dict())

    print("Preprocessor saved successfully!")


if __name__ == "__main__":

    prepare_dataset("mass")
    prepare_dataset("calc")

    print("\nBoth datasets processed successfully!")
