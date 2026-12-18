import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.utils import estimator_html_repr

from common import configure_mlflow, load_processed_data, evaluate_and_log, RANDOM_STATE, MODEL_DIR


def log_training_artifacts(model, X_train, y_train, report_dir):
    """Manually log the same metrics/artifacts that sklearn autolog produces."""
    prediction = model.predict(X_train)
    probability = model.predict_proba(X_train)

    training_metrics = {
        "training_accuracy_score": float(accuracy_score(y_train, prediction)),
        "training_precision_score": float(precision_score(y_train, prediction, zero_division=0)),
        "training_recall_score": float(recall_score(y_train, prediction, zero_division=0)),
        "training_f1_score": float(f1_score(y_train, prediction, zero_division=0)),
        "training_roc_auc": float(roc_auc_score(y_train, probability[:, 1])),
        "training_log_loss": float(log_loss(y_train, probability)),
        "training_score": float(model.score(X_train, y_train)),
    }
    mlflow.log_metrics(training_metrics)

    # model/ folder: MLmodel, conda.yaml, model.pkl, python_env.yaml, requirements.txt
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        signature=infer_signature(X_train, prediction),
        input_example=X_train.head(5),
    )

    report_dir.mkdir(parents=True, exist_ok=True)

    estimator_file = report_dir / "estimator.html"
    estimator_file.write_text(estimator_html_repr(model), encoding="utf-8")
    mlflow.log_artifact(str(estimator_file))

    metric_info_file = report_dir / "metric_info.json"
    metric_info_file.write_text(json.dumps(training_metrics, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(metric_info_file))

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_train, prediction, display_labels=["No Churn", "Churn"],
        ax=ax, cmap="Blues", values_format="d", colorbar=False,
    )
    ax.set_title("Training Confusion Matrix")
    fig.tight_layout()
    confusion_file = report_dir / "training_confusion_matrix.png"
    fig.savefig(confusion_file, dpi=150)
    plt.close(fig)
    mlflow.log_artifact(str(confusion_file))


def main():
    tracking_uri = configure_mlflow()
    X_train, X_test, y_train, y_test = load_processed_data()

    # Manual logging is used instead of autolog (Skilled requirement).
    search = RandomizedSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions={
            "n_estimators": randint(200, 501),
            "max_depth": [None, 8, 12, 16, 20],
            "min_samples_split": randint(2, 11),
            "min_samples_leaf": randint(1, 6),
            "max_features": ["sqrt", "log2", 0.5],
            "class_weight": ["balanced", "balanced_subsample"],
        },
        n_iter=15,
        scoring="f1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
    )

    with mlflow.start_run(run_name="Random_Forest_RandomizedSearch") as run:
        mlflow.set_tags({
            "project": "telecom-customer-churn",
            "stage": "hyperparameter-tuning",
            "model_family": "RandomForestClassifier",
            "selection_metric": "f1",
            "target": "Churn",
        })
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        prediction = best_model.predict(X_test)
        probability = best_model.predict_proba(X_test)[:, 1]

        mlflow.log_params({f"best_{k}": v for k, v in search.best_params_.items()})
        mlflow.log_params({
            "cv_strategy": "StratifiedKFold",
            "cv_splits": 5,
            "search_iterations": 15,
            "search_scoring": "f1",
        })
        mlflow.log_metric("best_cv_f1", float(search.best_score_))

        report_dir = MODEL_DIR / "reports"
        log_training_artifacts(best_model, X_train, y_train, report_dir)

        metrics = evaluate_and_log(
            y_test, prediction, probability, X_train.columns.tolist(),
            best_model,
            prefix="tuned_evaluation",
            local_artifact_dir=MODEL_DIR / "artifacts" / "tuning",
        )

        cv_file = report_dir / "randomized_search_cv_results.csv"
        pd.DataFrame(search.cv_results_).to_csv(cv_file, index=False)
        mlflow.log_artifact(str(cv_file), artifact_path="tuning")

        summary = {
            "best_params": search.best_params_,
            "best_cv_f1": float(search.best_score_),
            "holdout_metrics": metrics,
            "run_id": run.info.run_id,
        }
        summary_file = report_dir / "tuning_summary.json"
        summary_file.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        mlflow.log_artifact(str(summary_file), artifact_path="tuning")

        print("\n[BEST PARAMS]", search.best_params_)
        print("[BEST CV F1]", search.best_score_)
        print("[HOLDOUT]", metrics)

    print("[MLFLOW URI]", tracking_uri)


if __name__ == "__main__":
    main()
