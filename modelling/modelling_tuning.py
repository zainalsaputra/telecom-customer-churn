import json
import pandas as pd
import mlflow
import mlflow.sklearn
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from common import configure_mlflow, load_processed_data, evaluate_and_log, RANDOM_STATE, MODEL_DIR

def main():
    tracking_uri = configure_mlflow()
    X_train, X_test, y_train, y_test = load_processed_data()

    mlflow.sklearn.autolog(
        log_input_examples=True, log_model_signatures=True, log_models=True,
        log_datasets=True, pos_label=1, max_tuning_runs=10, silent=False,
    )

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

        # Manual parameter and metric logging complements sklearn autolog.
        mlflow.log_params({f"best_{k}": v for k, v in search.best_params_.items()})
        mlflow.log_params({
            "cv_strategy": "StratifiedKFold",
            "cv_splits": 5,
            "search_iterations": 15,
            "search_scoring": "f1",
        })
        mlflow.log_metric("best_cv_f1", float(search.best_score_))
        metrics = evaluate_and_log(
            y_test, prediction, probability, X_train.columns.tolist(),
            best_model, prefix="tuned_evaluation",
        )

        report_dir = MODEL_DIR / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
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

        print("\\n[BEST PARAMS]", search.best_params_)
        print("[BEST CV F1]", search.best_score_)
        print("[HOLDOUT]", metrics)

    print("[MLFLOW URI]", tracking_uri)

if __name__ == "__main__":
    main()
