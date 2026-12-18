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
| `telco-churn-prometheus` | Metrics and Prometheus rule evaluation | 9090 |
| `telco-churn-grafana` | Dashboard and Grafana-managed alerting | 3000 |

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
- Prometheus alerts: http://localhost:9090/alerts
- Grafana: http://localhost:3000
- Grafana dashboard: http://localhost:3000/d/dashboard-zainalsaputra/dashboard-zainalsaputra
- Grafana alert rules: http://localhost:3000/alerting/list

The local Compose file sets the Grafana username to `admin` and a development password through `GF_SECURITY_ADMIN_PASSWORD`. Treat this as a local-only configuration and rotate it before sharing the environment.

## Send a test inference request

The gateway expects the model's MLflow-compatible `dataframe_split` request format. The repository includes a batch smoke-test script:

```bash
pip install pandas requests
python monitoring/Inference.py
python monitoring/Inference.py --rows 40
```

The script reads the processed test data, sends a balanced sample to the gateway, and verifies that the prediction count matches the submitted row count. Its subset accuracy is diagnostic only; use the MLflow holdout evaluation as the official model evaluation.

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

The project provisions the same three operational conditions in two places for demonstration and independent validation:

1. **Prometheus rules** in `monitoring/prometheus/rules/alerts.yml`, evaluated by Prometheus and visible at http://localhost:9090/alerts.
2. **Grafana-managed alert rules** in `monitoring/grafana/provisioning/alerting/alert-rules.yml`, provisioned at Grafana startup and visible at http://localhost:3000/alerting/list.

| Alert | Condition | Hold duration |
|---|---|---:|
| `Telco Churn Model Down` | `model_up == 0` | 1m |
| `Telco Churn High Inference Error Rate` | Error rate exceeds 5% over a 5-minute rate window | 2m |
| `Telco Churn High Inference Latency` | P95 inference latency exceeds 1 second over a 5-minute histogram rate window | 2m |

Grafana provisioning is mounted read-only from the repository. Provisioned rules are managed from their YAML file; edit the file and restart Grafana to apply changes.

### Apply Grafana alert provisioning

After pulling the latest repository changes:

```bash
docker compose -f monitoring/docker-compose.yml up -d --force-recreate grafana
docker compose -f monitoring/docker-compose.yml logs --tail=100 grafana
```

Open Grafana Alerting → Alert rules. Confirm the folder **Telco Churn** contains the three rules above. Their initial state may be Normal, Pending, or No data depending on available metrics and evaluation timing.

### Validate Grafana alert firing and recovery

Use the same controlled scenarios as the Prometheus tests, then inspect the Grafana alert rule state:

1. **Model availability:** stop the model container and wait at least 1 minute after the gateway reports `model_up=0`. Confirm **Telco Churn Model Down** fires. Restart the model and confirm recovery.
2. **Inference errors:** send invalid inference payloads repeatedly until the 5-minute error rate exceeds 5%. Maintain the condition for 2 minutes, confirm **Telco Churn High Inference Error Rate** fires, then send valid requests and allow the rolling window to recover.
3. **Inference latency:** temporarily introduce a controlled delay in the gateway inference path, rebuild the gateway, and send repeated valid requests until P95 exceeds 1 second for 2 minutes. Confirm **Telco Churn High Inference Latency** fires. Restore the original source, rebuild, and wait for recovery.

The three Prometheus rule scenarios were previously tested and their firing/recovery behavior was confirmed. Grafana-managed rules are now provisioned separately; capture their firing and recovery states in the Grafana UI before claiming Grafana alerting validation complete.

No notification contact point or external email/webhook delivery is configured. The current implementation demonstrates rule evaluation and state transitions in Grafana.

## Stop services

```bash
docker compose -f monitoring/docker-compose.yml down
```

To remove persistent Prometheus and Grafana data as well:

```bash
docker compose -f monitoring/docker-compose.yml down -v
```

**Warning:** the `-v` option deletes the named data volumes and their contents.
