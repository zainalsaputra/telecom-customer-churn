
import os
import threading
import time

import requests
from fastapi import FastAPI, Request
from fastapi.responses import Response, JSONResponse
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    CONTENT_TYPE_LATEST,
    generate_latest,
)

MODEL_URL = os.getenv("MODEL_URL", "http://model:8080")
PROBE_INTERVAL = int(os.getenv("PROBE_INTERVAL", "15"))

app = FastAPI(title="Telco Customer Churn Monitoring Gateway")

# 1. Total inference requests
REQUESTS = Counter(
    "inference_requests_total",
    "Total inference requests",
    ["status_code"],
)

# 2. Total inference errors
ERRORS = Counter(
    "inference_errors_total",
    "Total inference errors",
)

# 3. Inference duration
DURATION = Histogram(
    "inference_duration_seconds",
    "Inference request duration",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)

# 4. Request size
REQUEST_SIZE = Histogram(
    "inference_request_size_bytes",
    "Inference request size in bytes",
)

# 5. Response size
RESPONSE_SIZE = Histogram(
    "inference_response_size_bytes",
    "Inference response size in bytes",
)

# 6. Prediction distribution
PREDICTIONS = Counter(
    "predictions_total",
    "Total predictions by predicted class",
    ["predicted_class"],
)

# 7. Model availability
MODEL_UP = Gauge(
    "model_up",
    "Whether the MLflow model server is available",
)

# 8. Last successful inference
LAST_SUCCESS = Gauge(
    "model_last_success_timestamp_seconds",
    "Unix timestamp of last successful inference",
)

# 9. Model health probe duration
PROBE_DURATION = Gauge(
    "model_probe_duration_seconds",
    "Duration of the latest model health probe",
)

# 10. In-flight requests
IN_PROGRESS = Gauge(
    "inference_requests_in_progress",
    "Number of inference requests currently in progress",
)


def probe_model():
    while True:
        started = time.perf_counter()

        try:
            response = requests.get(
                f"{MODEL_URL}/ping",
                timeout=5,
            )
            MODEL_UP.set(1 if response.status_code == 200 else 0)

        except requests.RequestException:
            MODEL_UP.set(0)

        PROBE_DURATION.set(time.perf_counter() - started)
        time.sleep(PROBE_INTERVAL)


@app.on_event("startup")
def start_probe():
    thread = threading.Thread(
        target=probe_model,
        daemon=True,
    )
    thread.start()


@app.get("/health")
def gateway_health():
    return {
        "gateway": "ok",
        "model_up": int(MODEL_UP._value.get()),
    }


@app.get("/metrics")
def metrics():
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.post("/invocations")
async def predict(request: Request):
    body = await request.body()

    REQUEST_SIZE.observe(len(body))
    IN_PROGRESS.inc()

    started = time.perf_counter()

    try:
        time.sleep(1.5)  # TEMPORARY LATENCY TEST
        response = requests.post(
            f"{MODEL_URL}/invocations",
            data=body,
            headers={
                "Content-Type": request.headers.get(
                    "content-type",
                    "application/json",
                )
            },
            timeout=60,
        )

        elapsed = time.perf_counter() - started
        DURATION.observe(elapsed)

        status_code = str(response.status_code)
        REQUESTS.labels(status_code=status_code).inc()
        RESPONSE_SIZE.observe(len(response.content))

        if not response.ok:
            ERRORS.inc()

        else:
            LAST_SUCCESS.set(time.time())

            try:
                result = response.json()
                predictions = result.get("predictions", [])

                for prediction in predictions:
                    PREDICTIONS.labels(
                        predicted_class=str(prediction)
                    ).inc()

            except (ValueError, AttributeError):
                pass

        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type=response.headers.get(
                "content-type",
                "application/json",
            ),
        )

    except requests.RequestException as exc:
        ERRORS.inc()
        REQUESTS.labels(status_code="502").inc()

        return JSONResponse(
            status_code=502,
            content={"error": "Model serving unavailable", "detail": str(exc)},
        )

    finally:
        IN_PROGRESS.dec()
