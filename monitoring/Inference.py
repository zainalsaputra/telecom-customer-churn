"""Run a reproducible batch inference smoke test against the local gateway.

Run from the repository root:
    python monitoring/Inference.py
    python monitoring/Inference.py --rows 40 --url http://localhost:8000/invocations

The request uses the already-preprocessed test split and sends only feature columns.
The Churn target is never included in the inference payload.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "preprocessing" / "processed" / "test_processed.csv"
DEFAULT_URL = "http://localhost:8000/invocations"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke-test the Telco Churn model through the monitoring gateway."
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="Gateway inference URL.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to processed test CSV.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=20,
        help="Number of rows to infer (balanced by Churn label when possible).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="HTTP request timeout in seconds.",
    )
    return parser.parse_args()


def select_samples(data: pd.DataFrame, rows: int) -> pd.DataFrame:
    if rows < 1:
        raise ValueError("--rows must be at least 1.")
    if "Churn" not in data.columns:
        raise ValueError("Input CSV must contain the Churn target column.")

    # Take a deterministic, balanced sample so the smoke test exercises both
    # target groups where both are present in the test split.
    per_class = max(1, rows // 2)
    selected = []
    for label in (0, 1):
        group = data[data["Churn"] == label]
        if not group.empty:
            selected.append(group.sample(
                n=min(per_class, len(group)),
                random_state=42,
            ))

    sample = pd.concat(selected).drop_duplicates()
    if len(sample) < rows:
        remaining = data.drop(index=sample.index)
        extra = remaining.sample(
            n=min(rows - len(sample), len(remaining)),
            random_state=42,
        )
        sample = pd.concat([sample, extra])

    return sample.sample(frac=1, random_state=42).reset_index(drop=True)


def main() -> int:
    args = parse_args()

    if not args.data.is_file():
        print(f"[ERROR] Dataset not found: {args.data}", file=sys.stderr)
        return 1

    try:
        test_data = pd.read_csv(args.data)
        sample = select_samples(test_data, args.rows)

        y_true = sample["Churn"].astype(int).tolist()
        features = sample.drop(columns=["Churn"])
        payload = {
            "dataframe_split": {
                "columns": features.columns.tolist(),
                "data": features.astype(float).values.tolist(),
            }
        }

        print("=" * 68)
        print("TELCO CUSTOMER CHURN - BATCH INFERENCE")
        print("=" * 68)
        print(f"Endpoint       : {args.url}")
        print(f"Dataset        : {args.data.relative_to(ROOT)}")
        print(f"Rows requested : {args.rows}")
        print(f"Rows submitted : {len(features)}")
        print(f"Feature count  : {features.shape[1]}")
        print("[REQUEST] Sending dataframe_split payload...")

        started = time.perf_counter()
        response = requests.post(
            args.url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=args.timeout,
        )
        elapsed = time.perf_counter() - started

        print(f"[RESPONSE] HTTP {response.status_code}")
        print(f"[LATENCY]  {elapsed:.3f} seconds")

        if not response.ok:
            print(response.text[:3000], file=sys.stderr)
            return 1

        result = response.json()
        predictions = result.get("predictions")
        if predictions is None:
            print(
                "[ERROR] Response JSON does not contain 'predictions'.\n"
                + json.dumps(result, indent=2)[:3000],
                file=sys.stderr,
            )
            return 1

        predictions = [int(value) for value in predictions]
        if len(predictions) != len(features):
            print(
                f"[ERROR] Expected {len(features)} predictions, "
                f"received {len(predictions)}.",
                file=sys.stderr,
            )
            return 1

        prediction_counts = pd.Series(predictions).value_counts().sort_index()
        print("\n[PREDICTION DISTRIBUTION]")
        for label in (0, 1):
            print(
                f"Class {label}: "
                f"{int(prediction_counts.get(label, 0))} "
                f"({prediction_counts.get(label, 0) / len(predictions):.1%})"
            )

        comparison = pd.DataFrame({
            "actual_Churn": y_true,
            "predicted_Churn": predictions,
        })
        print("\n[FIRST 10 PREDICTIONS]")
        print(comparison.head(10).to_string(index=False))

        accuracy = (comparison["actual_Churn"] == comparison["predicted_Churn"]).mean()
        print(f"\n[SMOKE TEST] PASS - received {len(predictions)} predictions.")
        print(
            f"[REFERENCE ONLY] Accuracy on this sampled test subset: "
            f"{accuracy:.4f}"
        )
        print(
            "Note: subset accuracy is a smoke-test reference, not the official "
            "model evaluation metric."
        )
        return 0

    except requests.RequestException as exc:
        print(
            f"[ERROR] Could not reach the inference endpoint: {exc}\n"
            "Check that the model and gateway containers are running.",
            file=sys.stderr,
        )
        return 1
    except (ValueError, KeyError, TypeError) as exc:
        print(f"[ERROR] Invalid inference data or response: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
