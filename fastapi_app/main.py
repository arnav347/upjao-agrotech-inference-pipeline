import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import Settings
from exceptions import AppError
from middleware.request_logging import RequestLoggingMiddleware
from routers import health, metrics, predict
from schemas.prediction import ErrorResponse
from services.inference import InferenceService
from services.postprocessing import Postprocessor
from services.preprocessing import Preprocessor
from services.onnx_local_client import OnnxLocalClient
from services.triton_client import TritonHTTPClient

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create singleton services at startup, tear down on shutdown.

    Tries Triton first; if unavailable, falls back to local ONNX Runtime.
    Both backends implement the same interface (LSP/DIP).
    """
    settings = Settings()

    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    executor = ThreadPoolExecutor(max_workers=settings.MAX_THREAD_WORKERS)

    triton_client = TritonHTTPClient(settings, executor)
    triton_ready = await triton_client.wait_for_ready(max_retries=3, delay=2)

    if triton_ready:
        inference_client = triton_client
        logger.info("Using Triton Inference Server at %s", settings.TRITON_URL)
    else:
        logger.warning("Triton unavailable -- falling back to local ONNX Runtime")
        inference_client = OnnxLocalClient(settings, executor)
        triton_client.close()

    preprocessor = Preprocessor(settings)
    postprocessor = Postprocessor()
    inference_service = InferenceService(inference_client, preprocessor, postprocessor, settings)

    app.state.settings = settings
    app.state.triton_client = inference_client
    app.state.inference_service = inference_service
    app.state.start_time = time.time()

    logger.info("All systems ready")

    yield

    logger.info("Shutting down...")
    executor.shutdown(wait=False)
    inference_client.close()


app = FastAPI(
    title="Upjao Agrotech -- YOLOv8 Inference API",
    description="Production-ready image inference pipeline with NVIDIA Triton",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict.router)
app.include_router(health.router)
app.include_router(metrics.router)


@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    body = ErrorResponse(
        error=type(exc).__name__,
        message=exc.message,
        request_id=request_id,
    )
    return JSONResponse(status_code=exc.status_code, content=body.model_dump())


@app.get("/", include_in_schema=False)
async def root():
    return {"service": "Upjao Agrotech Inference API", "docs": "/docs"}
