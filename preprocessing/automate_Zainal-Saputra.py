"""
Automated preprocessing - IBM Telco Customer Churn
===================================================
Expected project structure:
Eksperimen_SML_Zainal-Saputra/
├── raw_dataset/
│   └── Telco-Customer-Churn.csv
└── preprocessing/
    └── automate_Zainal-Saputra.py

Run from any working directory:
    python automate_Zainal-Saputra.py

Outputs are written to preprocessing/processed/.
"""

from pathlib import Path
import json
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Churn"
DATASET_FILENAME = "Telco-Customer-Churn.csv"

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATASET_PATH = PROJECT_DIR / "raw_dataset" / DATASET_FILENAME
OUTPUT_DIR = SCRIPT_DIR / "processed"

REQUIRED_COLUMNS = {
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", TARGET
}


def load_dataset(path: Path) -> pd.DataFrame:
    """Load CSV and validate the expected dataset schema."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {path}\n"
            "Pastikan file berada di ../raw_dataset/Telco-Customer-Churn.csv "
            "relatif terhadap script."
        )

    data = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "Struktur dataset tidak sesuai. Kolom yang hilang: "
            f"{sorted(missing_columns)}"
        )
    return data


def preprocess(data: pd.DataFrame):
    """Clean, split, and fit preprocessing using training data only."""
    data = data.copy()
    initial_rows = len(data)

    # Remove exact duplicate rows and the non-predictive customer identifier.
    data = data.drop_duplicates().reset_index(drop=True)
    duplicate_rows_removed = initial_rows - len(data)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.drop(columns=["customerID"])

    # Keep only valid target labels and map them to binary values.
    data[TARGET] = data[TARGET].astype(str).str.strip()
    data = data[data[TARGET].isin(["Yes", "No"])].copy()
    data[TARGET] = data[TARGET].map({"No": 0, "Yes": 1}).astype(int)

    X = data.drop(columns=[TARGET])
    y = data[TARGET]

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    X_train_array = preprocessor.fit_transform(X_train)
    X_test_array = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    train_processed = pd.DataFrame(
        X_train_array, columns=feature_names, index=X_train.index
    )
    test_processed = pd.DataFrame(
        X_test_array, columns=feature_names, index=X_test.index
    )
    train_processed[TARGET] = y_train
    test_processed[TARGET] = y_test

    metadata = {
        "dataset": "IBM Telco Customer Churn",
        "source_url": (
            "https://github.com/IBM/telco-customer-churn-on-icp4d/"
            "blob/master/data/Telco-Customer-Churn.csv"
        ),
        "target": TARGET,
        "target_mapping": {"No": 0, "Yes": 1},
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "duplicate_rows_removed": duplicate_rows_removed,
        "dropped_columns": ["customerID"],
        "numeric_features_before_transform": numeric_features,
        "categorical_features_before_transform": categorical_features,
        "processed_feature_names": list(feature_names),
        "train_rows": len(train_processed),
        "test_rows": len(test_processed),
    }

    return train_processed, test_processed, metadata


def main() -> int:
    print(f"[INFO] Loading dataset: {DATASET_PATH}")
    raw_data = load_dataset(DATASET_PATH)
    print(f"[INFO] Raw dataset shape: {raw_data.shape}")

    train_data, test_data, metadata = preprocess(raw_data)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUTPUT_DIR / "train_processed.csv"
    test_path = OUTPUT_DIR / "test_processed.csv"
    metadata_path = OUTPUT_DIR / "preprocessing_metadata.json"

    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("[SUCCESS] Preprocessing completed.")
    print(f"[INFO] Train shape : {train_data.shape}")
    print(f"[INFO] Test shape  : {test_data.shape}")
    print(f"[INFO] Train churn : {train_data[TARGET].mean():.2%}")
    print(f"[INFO] Test churn  : {test_data[TARGET].mean():.2%}")
    print(f"[OUTPUT] {train_path}")
    print(f"[OUTPUT] {test_path}")
    print(f"[OUTPUT] {metadata_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise
