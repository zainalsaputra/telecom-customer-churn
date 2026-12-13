import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from common import configure_mlflow, load_processed_data, evaluate_and_log, RANDOM_STATE, MODEL_DIR

def main():
    tracking_uri = configure_mlflow()
    X_train, X_test, y_train, y_test = load_processed_data()

    mlflow.sklearn.autolog(
        log_input_examples=True, log_model_signatures=True, log_models=True,
        log_datasets=True, pos_label=1, silent=False,
    )

    models = {
        "Logistic_Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=400, class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "Gradient_Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }
    results = []
    for name, model in models.items():
        print(f"\\n[TRAIN] {name}")
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags({
                "project": "telecom-customer-churn",
                "stage": "baseline",
                "model_family": name,
                "target": "Churn",
            })
            model.fit(X_train, y_train)
            prediction = model.predict(X_test)
            probability = model.predict_proba(X_test)[:, 1]
            metrics = evaluate_and_log(
                y_test, prediction, probability, X_train.columns.tolist(), model
            )
            results.append({"model": name, "run_id": run.info.run_id, **metrics})

    report_dir = MODEL_DIR / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(results).sort_values(
        ["f1_score", "recall"], ascending=False
    )
    comparison.to_csv(report_dir / "baseline_model_comparison.csv", index=False)
    print("\\n[BASELINE COMPARISON]\\n", comparison.to_string(index=False))
    print("[MLFLOW URI]", tracking_uri)

if __name__ == "__main__":
    main()
