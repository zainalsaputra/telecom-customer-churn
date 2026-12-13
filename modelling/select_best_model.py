"""Select the best baseline MLflow run and persist its run ID."""

from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from common import ROOT, configure_mlflow


def main():
    configure_mlflow()

    experiment_name = "Telco Customer Churn"
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError(
            f"MLflow experiment '{experiment_name}' was not found."
        )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.stage = 'baseline'",
        order_by=["metrics.test_f1_score DESC"],
        max_results=1,
    )

    if runs.empty:
        raise RuntimeError(
            "No baseline MLflow runs with test_f1_score were found."
        )

    best = runs.iloc[0]
    run_id = str(best["run_id"])

    # Verify that sklearn autolog stored the model under the expected path.
    artifacts = MlflowClient().list_artifacts(run_id)
    artifact_paths = {item.path for item in artifacts}
    if "model" not in artifact_paths:
        raise RuntimeError(
            f"Run {run_id} does not contain the expected 'model' artifact. "
            f"Available artifacts: {sorted(artifact_paths)}"
        )

    report_dir = ROOT / "modelling" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "best_model_run_id.txt").write_text(
        run_id,
        encoding="utf-8",
    )

    print(
        "[BEST BASELINE] "
        f"run_id={run_id}, "
        f"test_f1_score={float(best['metrics.test_f1_score']):.6f}"
    )


if __name__ == "__main__":
    main()
