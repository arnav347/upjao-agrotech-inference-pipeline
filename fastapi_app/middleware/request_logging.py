import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from routers.metrics import ACTIVE_REQUESTS, REQUEST_COUNT, REQUEST_LATENCY

logger = logging.getLogger("uvicorn.access")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Assigns a request ID, measures latency, and updates Prometheus metrics."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id

        endpoint = request.url.path
        is_predict = endpoint.startswith("/predict")

        if is_predict:
            ACTIVE_REQUESTS.inc()

        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            if is_predict:
                ACTIVE_REQUESTS.dec()
                REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
            raise

        elapsed = time.perf_counter() - start

        if is_predict:
            ACTIVE_REQUESTS.dec()
            status_label = "success" if response.status_code < 400 else "error"
            REQUEST_COUNT.labels(endpoint=endpoint, status=status_label).inc()
            REQUEST_LATENCY.labels(endpoint=endpoint).observe(elapsed)

        response.headers["X-Request-ID"] = request_id

        logger.info(
            '{"request_id": "%s", "method": "%s", "path": "%s", '
            '"status": %d, "latency_ms": %.2f}',
            request_id,
            request.method,
            endpoint,
            response.status_code,
            elapsed * 1000,
        )

        return response
