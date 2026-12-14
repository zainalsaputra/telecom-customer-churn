"""Select the best baseline run by training-only OOF F1 and its MLflow model."""

from pathlib import Path

import mlflow

from common import ROOT, configure_mlflow


def main():
    configure_mlflow()

    experiment_name = "Telco Customer Churn"
    experiment = mlflow.get_experiment_by_name(experiment_name)

    if experiment is None:
        raise RuntimeError(
            f"MLflow experiment '{experiment_name}' was not found."
        )

    # Exclude historical runs that do not contain training-only OOF metrics.
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "tags.stage = 'baseline' AND metrics.cv_f1_score > 0"
        ),
        order_by=["metrics.cv_f1_score DESC"],
        max_results=1,
    )

    if runs.empty:
        raise RuntimeError(
            "No eligible baseline runs with cv_f1_score were found. "
            "Run the updated MLflow Project first."
        )

    best = runs.iloc[0]
    run_id = str(best["run_id"])

    logged_models = mlflow.search_logged_models(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"source_run_id = '{run_id}'",
        output_format="list",
    )

    ready_models = [
        model for model in logged_models
        if model.status == "READY"
    ]

    if not ready_models:
        raise RuntimeError(
            f"No READY logged model found for run {run_id}."
        )

    selected_model = ready_models[0]
    model_id = selected_model.model_id

    report_dir = ROOT / "modelling" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    (report_dir / "best_model_run_id.txt").write_text(
        run_id, encoding="utf-8"
    )
    (report_dir / "best_model_id.txt").write_text(
        model_id, encoding="utf-8"
    )

    print(
        "[BEST BASELINE] "
        f"run_id={run_id}, "
        f"model_id={model_id}, "
        f"cv_f1_score={float(best['metrics.cv_f1_score']):.6f}, "
        f"decision_threshold={float(best['params.decision_threshold']):.6f}, "
        f"test_f1_score={float(best['metrics.test_f1_score']):.6f}"
    )


if __name__ == "__main__":
    main()
