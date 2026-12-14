# Monitoring and Operations Guide

This guide describes how to start, inspect, test, and stop the local monitoring stack.

## Prerequisites

- Docker Engine and Docker Compose plugin.
- Access to the configured model image: `stackqueue11/telco-customer-churn:latest`.
- Ports 8000, 9090, and 3000 available on the host.

Run all Compose commands from the repository root.

## Start services

```bash
docker compose -f monitoring/docker-compose.yml up -d --build
```

Inspect service status:

```bash
docker compose -f monitoring/docker-compose.yml ps
```

Expected containers:

| Container | Role | Host port |
|---|---|---:|
| `telco-churn-model` | MLflow model serving | Not published |
| `telco-churn-gateway` | FastAPI gateway | 8000 |
| `telco-churn-prometheus` | Metrics and alert evaluation | 9090 |
| `telco-churn-grafana` | Dashboard | 3000 |

The gateway depends on the model health check. Prometheus depends on a healthy gateway.

## Verify health and metrics

```bash
curl -i http://localhost:8000/health
curl -s http://localhost:8000/metrics | head
```

The model-serving health endpoint is checked by the gateway at `/ping`. Prometheus should show the gateway target as healthy under **Status → Targets**.

Open the interfaces:

- Gateway health: http://localhost:8000/health
- Gateway metrics: http://localhost:8000/metrics
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000
- Grafana dashboard: http://localhost:3000/d/zainalsaputra/zainalsaputra

The local Compose file sets the Grafana username to `admin` and a development password through `GF_SECURITY_ADMIN_PASSWORD`. Treat this as a local-only configuration and rotate it before sharing the environment.

## Send a test inference request

The gateway expects the model's MLflow-compatible `dataframe_split` request format. The following example uses the processed test dataset from the repository and sends one row:

```python
import pandas as pd
import requests

df = pd.read_csv("preprocessing/processed/test_processed.csv")
X = df.drop(columns=["Churn"])

payload = {
    "dataframe_split": {
        "columns": X.columns.tolist(),
        "data": [X.iloc[0].tolist()],
    }
}

response = requests.post(
    "http://localhost:8000/invocations",
    json=payload,
    timeout=60,
)
print(response.status_code)
print(response.text)
response.raise_for_status()
```

Run this script in the Conda environment where pandas and requests are installed. A successful request should return HTTP 200 with a prediction response.

## Metrics reference

| Metric | Meaning |
|---|---|
| `inference_requests_total` | Inference requests, labeled by HTTP status code |
| `inference_errors_total` | Inference errors |
| `inference_duration_seconds` | Inference duration histogram |
| `inference_request_size_bytes` | Request body size histogram |
| `inference_response_size_bytes` | Response body size histogram |
| `predictions_total` | Predictions by predicted class |
| `model_up` | Model availability gauge |
| `model_last_success_timestamp_seconds` | Timestamp of the latest successful inference |
| `model_probe_duration_seconds` | Latest model health-probe duration |
| `inference_requests_in_progress` | Number of in-flight inference requests |

## Alert rules

Rules are defined in `monitoring/prometheus/rules/alerts.yml`.

| Alert | Expression intent | Hold duration |
|---|---|---:|
| `ModelDown` | Model availability gauge is zero | 1m |
| `HighInferenceErrorRate` | Error rate exceeds 5%, calculated from a 5-minute rate window | 2m |
| `HighInferenceLatency` | P95 inference latency exceeds 1 second, calculated from a 5-minute histogram rate window | 2m |

### Inspect active alerts

Open Prometheus at http://localhost:9090/alerts or query its API:

```bash
curl -s http://localhost:9090/api/v1/alerts
```

### Validation scenarios performed

The following tests were performed during project validation:

1. **Model availability:** stop the model container and wait for the configured alert hold period; verify `ModelDown` fires. Start the model again and verify recovery.
2. **Inference errors:** send invalid inference payloads to increase the error rate above the threshold; verify `HighInferenceErrorRate` fires. Send valid requests and wait for the rolling window and hold period to recover.
3. **Inference latency:** temporarily introduce a 1.5-second delay in the gateway inference path, rebuild the gateway, and send repeated valid requests; verify `HighInferenceLatency` fires. Restore the original gateway source, rebuild, and wait for the 5-minute rate window to clear.

All three alert scenarios and their recovery behavior were confirmed during development. The temporary latency injection was removed after testing. Alertmanager notification delivery is not configured.

## Stop services

```bash
docker compose -f monitoring/docker-compose.yml down
```

To remove persistent Prometheus and Grafana data as well:

```bash
docker compose -f monitoring/docker-compose.yml down -v
```

**Warning:** the `-v` option deletes the named data volumes and their contents.
