import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, FixedThresholdClassifier
from sklearn.metrics import precision_recall_curve
import numpy as np

from common import (
    configure_mlflow,
    load_processed_data,
    evaluate_and_log,
    RANDOM_STATE,
    MODEL_DIR,
)


def calibrate_threshold(model, X_train, y_train, cv):
    """Calibrate a decision threshold using out-of-fold training probabilities."""
    oof_probability = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_train,
        oof_probability,
        pos_label=1,
    )
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )

    best_index = int(np.argmax(f1_scores))
    return float(thresholds[best_index]), float(f1_scores[best_index])


def main():
    tracking_uri = configure_mlflow()
    X_train, X_test, y_train, y_test = load_processed_data()

    models = {
        "Logistic_Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient_Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }

    # Calibrate all thresholds before enabling MLflow sklearn autologging.
    # The held-out test set is not used for model or threshold selection.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    calibrated = []
    for name, estimator in models.items():
        print(f"[CROSS-VALIDATION] {name}")
        threshold, cv_f1 = calibrate_threshold(
            estimator,
            X_train,
            y_train,
            cv,
        )
        calibrated.append({
            "name": name,
            "estimator": estimator,
            "threshold": threshold,
            "cv_f1_score": cv_f1,
        })
        print(
            f"[CALIBRATION] {name}: "
            f"threshold={threshold:.4f}, OOF F1={cv_f1:.4f}"
        )

    mlflow.sklearn.autolog(
        log_input_examples=True,
        log_model_signatures=True,
        log_models=True,
        log_datasets=True,
        pos_label=1,
        silent=False,
    )

    results = []
    for candidate in calibrated:
        name = candidate["name"]
        threshold = candidate["threshold"]
        cv_f1 = candidate["cv_f1_score"]

        print(f"[TRAIN] {name} with threshold={threshold:.4f}")
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags({
                "project": "telecom-customer-churn",
                "stage": "baseline",
                "model_family": name,
                "target": "Churn",
                "threshold_strategy": "out_of_fold_f1",
            })
            mlflow.log_params({
                "decision_threshold": threshold,
                "threshold_selection": "StratifiedKFold OOF maximizing F1",
                "cv_strategy": "StratifiedKFold",
                "cv_splits": 5,
                "selection_metric": "cv_f1_score",
            })
            mlflow.log_metric("cv_f1_score", cv_f1)

            # The fitted threshold classifier is the model logged by MLflow
            # and subsequently packaged for serving.
            threshold_model = FixedThresholdClassifier(
                estimator=candidate["estimator"],
                threshold=threshold,
                pos_label=1,
                response_method="predict_proba",
            )
            threshold_model.fit(X_train, y_train)

            prediction = threshold_model.predict(X_test)
            probability = threshold_model.predict_proba(X_test)[:, 1]
            metrics = evaluate_and_log(
                y_test,
                prediction,
                probability,
                X_train.columns.tolist(),
                threshold_model,
            )
            results.append({
                "model": name,
                "run_id": run.info.run_id,
                "decision_threshold": threshold,
                "cv_f1_score": cv_f1,
                **metrics,
            })

    report_dir = MODEL_DIR / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(results).sort_values(
        ["cv_f1_score", "test_f1_score"] if "test_f1_score" in results[0] else ["cv_f1_score"],
        ascending=False,
    )
    comparison.to_csv(
        report_dir / "baseline_model_comparison.csv",
        index=False,
    )
    print("[BASELINE COMPARISON]\n", comparison.to_string(index=False))
    print("[MLFLOW URI]", tracking_uri)


if __name__ == "__main__":
    main()
