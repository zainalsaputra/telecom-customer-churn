# Telecom Customer Churn Prediction

[![MLflow CI/CD](https://github.com/zainalsaputra/telecom-customer-churn/actions/workflows/mlflow-cicd.yml/badge.svg)](https://github.com/zainalsaputra/telecom-customer-churn/actions/workflows/mlflow-cicd.yml)
[![Preprocessing](https://github.com/zainalsaputra/telecom-customer-churn/actions/workflows/preprocessing.yml/badge.svg)](https://github.com/zainalsaputra/telecom-customer-churn/actions/workflows/preprocessing.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An end-to-end machine learning project that predicts customer churn for a telecom provider: data preparation, experiment tracking with MLflow, automated CI/CD with a Docker image, and production-style monitoring with Prometheus and Grafana.

**Stack:** Python, scikit-learn, MLflow, FastAPI, Docker, GitHub Actions, Prometheus, Grafana.

## Highlights

- **Leak-aware model selection.** Candidates and the decision threshold are chosen from out-of-fold F1 on the training split only. The test set is used once, for the final evaluation.
- **Threshold-aware serving.** The logged model is a `FixedThresholdClassifier`, so the calibrated threshold is applied at serving time.
- **Automated delivery.** GitHub Actions runs the MLflow Project, picks the best run, builds the serving image, and pushes it to Docker Hub.
- **Observability.** A FastAPI gateway exposes inference and health metrics. Prometheus scrapes them, and Grafana shows a provisioned dashboard with three alert rules.

## Results

Holdout test set (1,409 customers). `Churn = 1` is the positive class, so recall and F1 matter more than accuracy.

| Model | Threshold | CV F1 (train, OOF) | Test F1 | Test recall | Test precision | Test ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.291 | 0.638 | 0.632 | 0.770 | 0.536 | 0.845 |
| Logistic Regression | 0.573 | 0.638 | 0.620 | 0.727 | 0.540 | 0.841 |
| Random Forest | 0.338 | 0.609 | 0.588 | 0.658 | 0.531 | 0.822 |
| Random Forest (tuned, RandomizedSearchCV) | n/a | 0.635 | 0.627 | 0.767 | 0.530 | 0.840 |

Numbers come from `modelling/reports/` and `modelling/artifacts/`. Churn data is imbalanced, so the models trade precision for recall on purpose.

## Dataset

IBM Telco Customer Churn: **7,043 customers and 21 original columns**. After preprocessing the data has 46 columns: 5,634 training rows and 1,409 test rows (`preprocessing/processed/`). The target column is `Churn`.

> Check the license and provenance of the exact dataset source before redistributing it. This repository does not grant extra rights to the data.

## Architecture

```mermaid
flowchart LR
    A[Raw dataset] --> B[Preprocessing]
    B --> C[Train / test data]
    C --> D[MLflow experiments]
    D --> E[Best model]
    E --> F[Docker image]
    G[Client] --> H[FastAPI gateway]
    H --> F
    H --> I[Prometheus]
    I --> J[Grafana + alerts]
```

More detail: [System Architecture](docs/architecture.md), [Modeling Guide](docs/modeling.md), [Monitoring Guide](docs/monitoring.md).

## Quick start

```bash
git clone https://github.com/zainalsaputra/telecom-customer-churn.git
cd telecom-customer-churn
pip install -r requirements.txt

python modelling/modelling.py          # baseline models
python modelling/modelling_tuning.py   # hyperparameter tuning
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Without DagsHub settings the code tracks to a local SQLite file (`mlflow.db`). Copy `.env.example` to `.env` to use a remote tracking server.

## Repository layout

| Path | Contents |
|---|---|
| `raw_dataset/` | Original dataset |
| `preprocessing/` | Experiment notebook, automated preprocessing script, processed data |
| `modelling/` | Baseline and tuning scripts, shared utilities, evaluation artifacts and reports |
| `MLProject/` | MLflow Project definition used by CI |
| `monitoring/` | Gateway, Prometheus, Grafana, and the Docker Compose stack |
| `docs/` | Architecture, modeling, and monitoring guides |
| `.github/workflows/` | Preprocessing and MLflow CI/CD pipelines |

## Monitoring stack

The monitoring stack is defined in `monitoring/docker-compose.yml`.

| Component | Purpose | Local URL |
|---|---|---|
| Model serving | MLflow model inference and health endpoint | Internal Compose network |
| FastAPI gateway | Inference proxy and Prometheus metrics | http://localhost:8000 |
| Prometheus | Metrics collection, queries, and alert evaluation | http://localhost:9090 |
| Grafana | Monitoring dashboard | http://localhost:3000 |

### Start the monitoring stack

Run from the repository root:

```bash
docker compose -f monitoring/docker-compose.yml up -d --build
```

Check container status:

```bash
docker compose -f monitoring/docker-compose.yml ps
```

Check the gateway and metrics endpoints:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/metrics
```

Open Prometheus at `http://localhost:9090` and Grafana at `http://localhost:3000`. The provisioned dashboard is available at:

```
http://localhost:3000/d/zainalsaputra/zainalsaputra
```

The local Compose configuration currently defines Grafana credentials through environment variables. These values are intended only for local development; replace them with secure secrets before any shared or production deployment.

### Stop the monitoring stack

```bash
docker compose -f monitoring/docker-compose.yml down
```

To also remove persisted Prometheus and Grafana data, use `docker compose ... down -v`. This permanently deletes the named volumes.

## Alerting

Prometheus loads alert rules from `monitoring/prometheus/rules/alerts.yml`.

| Alert | Condition | Pending period | Severity |
|---|---|---:|---|
| `ModelDown` | `model_up == 0` | 1 minute | critical |
| `HighInferenceErrorRate` | Error rate above 5% over a 5-minute rate window | 2 minutes | warning |
| `HighInferenceLatency` | P95 inference latency above 1 second over a 5-minute rate window | 2 minutes | warning |

All three rules were manually exercised during development, including recovery after the simulated failure condition was removed. Alertmanager delivery/notification routing is not configured as part of the current local stack.

## Related repositories

This project is the experiment workspace. The cleaned deliverables for the Dicoding *Membangun Sistem Machine Learning* course live in separate repositories:

- [Eksperimen_SML_Zainal-Saputra](https://github.com/zainalsaputra/Eksperimen_SML_Zainal-Saputra): experiment and automated preprocessing.
- [Workflow-CI](https://github.com/zainalsaputra/Workflow-CI): MLflow Project and CI pipeline.

## Reproducibility notes

- The monitoring stack needs Docker Engine with the Compose plugin.
- The serving image is pulled from `stackqueue11/telco-customer-churn:latest`; make sure the tag exists.
- Prometheus and Grafana data persist in Docker named volumes.

## Scope and limitations

This is an educational and portfolio project. The monitoring stack shows operational observability. It makes no claim of production security, high availability, or incident notification (Alertmanager is not configured). The processed features are already encoded and scaled, so serving raw customer data needs the fitted preprocessing transformer.

## License

[MIT](LICENSE) for the code. The dataset keeps its own terms.
