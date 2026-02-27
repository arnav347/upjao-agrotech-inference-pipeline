from fastapi import APIRouter
from fastapi.responses import PlainTextResponse
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

router = APIRouter(tags=["operations"])

REQUEST_COUNT = Counter(
    "predict_requests_total",
    "Total prediction requests",
    ["endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "predict_latency_seconds",
    "End-to-end request latency",
    ["endpoint"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

INFERENCE_LATENCY = Histogram(
    "triton_inference_seconds",
    "Triton inference latency only",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

ACTIVE_REQUESTS = Gauge(
    "predict_active_requests",
    "Number of requests currently being processed",
)

BATCH_SIZE = Histogram(
    "predict_batch_size",
    "Number of images per batch request",
    buckets=(1, 2, 4, 8),
)


@router.get("/metrics")
async def metrics() -> PlainTextResponse:
    """Expose Prometheus-compatible metrics."""
    return PlainTextResponse(
        content=generate_latest().decode("utf-8"),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
