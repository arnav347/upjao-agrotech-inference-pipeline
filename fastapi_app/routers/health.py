import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from dependencies import get_triton_client
from schemas.prediction import HealthResponse
from services.triton_client import TritonHTTPClient

router = APIRouter(tags=["operations"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    request: Request,
    triton: TritonHTTPClient = Depends(get_triton_client),
) -> JSONResponse:
    """Check health of FastAPI, Triton server, and model readiness."""
    triton_ready = await triton.check_health()
    model_ready = await triton.check_model_ready() if triton_ready else False

    start_time = getattr(request.app.state, "start_time", time.time())
    uptime = time.time() - start_time

    all_healthy = triton_ready and model_ready
    response = HealthResponse(
        status="healthy" if all_healthy else "degraded",
        triton_status="ready" if triton_ready else "unavailable",
        model_status="loaded" if model_ready else "not_loaded",
        uptime_seconds=round(uptime, 2),
    )

    status_code = 200 if all_healthy else 503
    return JSONResponse(content=response.model_dump(), status_code=status_code)
