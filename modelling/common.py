"""Shared utilities for the baseline and tuning experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent
MODEL_DIR = PACKAGE_DIR
DATA_CANDIDATES = (
    ROOT / "preprocessing" / "processed",
    PACKAGE_DIR / "preprocessing" / "processed",
)
DATA_DIR = next(
    (path for path in DATA_CANDIDATES if path.is_dir()),
    DATA_CANDIDATES[0],
)
TARGET = "Churn"
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))


def configure_mlflow():
    load_dotenv(ROOT / ".env")
    manual_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()

    # DagsHub is optional. Local SQLite is the default so the project
    # remains reproducible without a DagsHub account or registration.
    if manual_uri:
        mlflow.set_tracking_uri(manual_uri)
        print(f"[INFO] Custom MLflow tracking: {mlflow.get_tracking_uri()}")
    else:
        database_path = ROOT / "mlflow.db"
        mlflow.set_tracking_uri(f"sqlite:///{database_path.as_posix()}")
        print(f"[INFO] Local SQLite tracking: {mlflow.get_tracking_uri()}")

    mlflow.set_experiment(
        os.getenv("MLFLOW_EXPERIMENT_NAME", "Telco Customer Churn")
    )
    return mlflow.get_tracking_uri()


def load_processed_data():
    train_path = DATA_DIR / "train_processed.csv"
    test_path = DATA_DIR / "test_processed.csv"

    for path in (train_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} tidak ditemukan. Jalankan preprocessing terlebih dahulu."
            )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    for name, frame in (("train", train), ("test", test)):
        if TARGET not in frame:
            raise ValueError(f"Kolom target {TARGET} tidak ditemukan di {name}.")
        if frame.empty or frame.isna().any().any():
            raise ValueError(f"Dataset {name} kosong atau mengandung missing values.")
        if not set(frame[TARGET].unique()).issubset({0, 1}):
            raise ValueError(f"Target {name} harus berupa 0/1.")

    features = [column for column in train.columns if column != TARGET]
    if features != [column for column in test.columns if column != TARGET]:
        raise ValueError("Kolom fitur train dan test tidak sama/urutannya berbeda.")
    if not all(
        pd.api.types.is_numeric_dtype(train[column])
        and pd.api.types.is_numeric_dtype(test[column])
        for column in features
    ):
        raise ValueError("Semua fitur processed harus numerik.")

    X_train = train[features].astype(float)
    X_test = test[features].astype(float)
    if (
        not np.isfinite(X_train.to_numpy()).all()
        or not np.isfinite(X_test.to_numpy()).all()
    ):
        raise ValueError("Fitur mengandung inf/-inf.")

    y_train = train[TARGET].astype(int)
    y_test = test[TARGET].astype(int)
    print(f"[INFO] Train: {X_train.shape}; Test: {X_test.shape}")
    print(
        f"[INFO] Churn rate train={y_train.mean():.2%}; "
        f"test={y_test.mean():.2%}"
    )
    return X_train, X_test, y_train, y_test


def evaluate_and_log(
    y_true,
    y_pred,
    y_prob,
    feature_names,
    model,
    prefix="evaluation",
    local_artifact_dir=None,
):
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }
    mlflow.log_metrics({f"test_{key}": value for key, value in metrics.items()})

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["No Churn", "Churn"],
        output_dict=True,
        zero_division=0,
    )

    # Keep local outputs for each experiment stage separate. MLflow artifacts
    # remain logged to the active run under the requested prefix.
    output_dir = (
        Path(local_artifact_dir)
        if local_artifact_dir is not None
        else MODEL_DIR / "artifacts"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix(y_true, y_pred, labels=[0, 1]),
        display_labels=["No Churn", "Churn"],
    ).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Telco Customer Churn - Confusion Matrix")
    fig.tight_layout()
    confusion_path = output_dir / "confusion_matrix.png"
    fig.savefig(confusion_path, dpi=150)
    plt.close(fig)
    mlflow.log_artifact(str(confusion_path), artifact_path=prefix)

    report_path = output_dir / "classification_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(report_path), artifact_path=prefix)

    metrics_path = output_dir / "test_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(metrics_path), artifact_path=prefix)

    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame({
            "feature": feature_names,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False)
        importance_path = output_dir / "feature_importance.csv"
        importance.to_csv(importance_path, index=False)
        mlflow.log_artifact(str(importance_path), artifact_path=prefix)

    print("[METRICS]", metrics)
    return metrics
