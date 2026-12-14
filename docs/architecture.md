# System Architecture

## Overview

The project is organized as an end-to-end machine learning workflow, from tabular data preparation to model inference and operational observability.

```mermaid
flowchart TD
    A[IBM Telco Customer Churn dataset] --> B[Preprocessing]
    B --> C[Processed train and test data]
    C --> D[Model experiments]
    D --> E[MLflow tracking]
    D --> F[Packaged model]
    F --> G[MLflow model serving]
    H[Client] --> I[FastAPI monitoring gateway]
    I --> G
    I --> J[Prometheus metrics endpoint]
    J --> K[Prometheus]
    K --> L[Grafana dashboard]
    K --> M[Prometheus alert rules]
```

## Main components

### Data preparation

The source dataset contains 7,043 rows and 21 columns. The preprocessing workflow produces model-ready data with 46 columns:

- Training split: 5,634 rows.
- Test split: 1,409 rows.
- Target: `Churn`.

The generated processed datasets are stored in `preprocessing/processed/`.

### Model experimentation and tracking

Multiple classification experiments are tracked with MLflow. The project history records three tracked model experiments. MLflow is used to retain experiment/run information and support model packaging and serving.

The project uses local MLflow workflows. DagsHub model registration was not used in the completed workflow.

### Model serving

The monitoring Compose stack runs the model-serving container from:

```text
stackqueue11/telco-customer-churn:latest
```

The model service listens on port 8080 inside the Compose network. Its `/ping` endpoint is used for health probing, while `/invocations` receives inference requests.

### FastAPI gateway

The gateway is the client-facing inference entry point:

- `POST /invocations` forwards the request body to the model service.
- `GET /health` reports gateway health and the latest model availability gauge.
- `GET /metrics` exposes Prometheus metrics.

The gateway measures inference duration, request/response sizes, request counts, error counts, prediction classes, in-flight requests, model availability, last successful inference, and health-probe duration.

The Compose network uses `http://model:8080` as the internal model URL. The gateway is published on host port 8000.

### Prometheus

Prometheus scrapes the gateway's `/metrics` endpoint every 15 seconds and evaluates alert rules every 15 seconds. Its data is persisted in the `prometheus_data` Docker volume.

### Grafana

Grafana queries Prometheus and displays the operational dashboard. Dashboard and datasource provisioning are mounted from the repository. Grafana's data is persisted in the `grafana_data` Docker volume.

## Request flow

1. A client sends an inference request to `http://localhost:8000/invocations`.
2. The gateway records request size and increments the in-progress gauge.
3. The gateway forwards the payload to the model service.
4. The gateway records latency, HTTP status, response size, and predicted class when available.
5. Prometheus scrapes the gateway metrics endpoint.
6. Grafana visualizes the metrics, while Prometheus evaluates alert expressions.

## Operational boundaries

- The Compose file is intended for local development and demonstration.
- The model service is exposed only to the Compose network; the gateway is exposed on host port 8000.
- The current setup does not configure Alertmanager notification receivers.
- Local credentials and image tags should be reviewed before deployment beyond a development machine.
