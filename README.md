# Upjao Agrotech -- AI Inference Pipeline

Production-ready, containerized image inference system using **YOLOv8n** (ONNX) with a **FastAPI** async gateway, **NVIDIA Triton / ONNX Runtime** dual-backend inference, and a **Streamlit** interactive dashboard.

Built following **SOLID** and **DRY** principles with full error handling, Prometheus metrics, graceful degradation, and batch processing support.

---

## Architecture

```
┌─────────────────┐     ┌──────────────────────────┐     ┌──────────────────────┐
│  Streamlit UI    │────▶│   FastAPI Gateway :8080   │────▶│  Inference Backend   │
│  :8501           │     │                          │     │                      │
│                  │     │  POST /predict            │     │  Option A: Triton    │
│ • 5-page app     │     │  POST /predict/batch      │     │  (x86_64 + GPU)      │
│ • Upload & BBox  │     │  GET  /health             │     │                      │
│ • Batch detect   │     │  GET  /metrics            │     │  Option B: ONNX RT   │
│ • Session metrics│     │                          │     │  (CPU, any arch)     │
│ • Health dash    │     │  Async + ThreadPool(20)   │     │  ← auto-fallback     │
└─────────────────┘     └──────────────────────────┘     └──────────────────────┘
```

### Dual-Backend Design

The system automatically detects the available inference backend at startup:

- **Triton mode**: On x86_64 servers with Docker, the NVIDIA Triton Inference Server handles inference via its HTTP API (`tritonclient[http]`). Supports GPU acceleration, dynamic batching, and multi-model serving.
- **Local ONNX Runtime mode**: On Apple Silicon or when Triton is unavailable, the system falls back to ONNX Runtime running directly inside the FastAPI container. Same interface, same results -- zero code changes required.

Both backends implement the same async interface (`infer`, `check_health`, `check_model_ready`), following the **Liskov Substitution Principle**. The `InferenceService` orchestrator doesn't know or care which backend is active.

### Design Principles

| Principle | Implementation |
|-----------|---------------|
| **SRP** | Each service has one job: Preprocessor, Postprocessor, TritonClient, InferenceService |
| **OCP** | Swap YOLOv8 for ResNet by changing only Postprocessor + config |
| **LSP** | `TritonHTTPClient` and `OnnxLocalClient` are interchangeable |
| **ISP** | Routers depend only on the service they need via `Depends()` |
| **DIP** | Services created in lifespan, injected via `app.state` |
| **DRY** | Batch methods reuse single-image methods; shared validation; centralized error handler |

---

## Prerequisites

- **Docker Desktop** (with Compose v2)
- **Python 3.9+** (for model export only)
- **k6** (optional, for load testing) -- `brew install k6`

## Quick Start

### 1. Export the YOLOv8n Model

```bash
cd scripts
pip install -r requirements.txt
python export_model.py
cd ..
```

This downloads YOLOv8n, exports to ONNX (opset 17, dynamic batch axis), verifies shapes with both single and batch inputs, and copies the model to `triton_models/yolov8n/1/model.onnx`.

### 2. Start the Services

**On Apple Silicon (M1/M2/M3) or without GPU:**
```bash
docker compose up --build fastapi streamlit
```
FastAPI detects Triton is unavailable and automatically uses local ONNX Runtime.

**On x86_64 with Docker (production):**
```bash
docker compose up --build
```
All three services start: Triton loads the model, FastAPI connects to Triton, Streamlit connects to FastAPI.

### 3. Access the Services

| Service | URL | Description |
|---------|-----|-------------|
| Streamlit UI | http://localhost:8501 | Interactive 5-page dashboard |
| FastAPI Swagger | http://localhost:8080/docs | Interactive API documentation |
| FastAPI API | http://localhost:8080 | Direct API access |
| Triton HTTP | http://localhost:8000 | Triton native endpoint (x86_64 only) |

---

## Streamlit UI

The interactive frontend has 5 pages:

| Page | Features |
|------|----------|
| **About** | Project overview, feature cards, architecture diagram, SOLID principles |
| **Single Predict** | Upload image, side-by-side view, class distribution chart, confidence chart, detection table |
| **Batch Predict** | Multi-image upload (up to 8), per-image expandable results, batch metrics |
| **Session Metrics** | Live KPI cards, class distribution chart, latency trend, prediction history log |
| **Health Dashboard** | Component status cards, Prometheus metrics, latency distribution chart, API reference |

---

## API Reference

### POST /predict

Single image object detection.

```bash
curl -X POST http://localhost:8080/predict \
  -F "image=@photo.jpg"
```

**Response:**
```json
{
  "model_name": "yolov8n",
  "model_version": "1",
  "detections": [
    {
      "class_name": "person",
      "class_id": 0,
      "confidence": 0.8952,
      "bbox": {"x1": 669.98, "y1": 388.57, "x2": 809.83, "y2": 876.59}
    }
  ],
  "inference_time_ms": 247.1,
  "total_time_ms": 295.05
}
```

### POST /predict/batch

Batch inference -- multiple images in a single call.

```bash
curl -X POST http://localhost:8080/predict/batch \
  -F "images=@photo1.jpg" \
  -F "images=@photo2.jpg" \
  -F "images=@photo3.jpg"
```

**Response:**
```json
{
  "results": [
    {"model_name": "yolov8n", "detections": [...], "inference_time_ms": 909.01, "total_time_ms": 1042.59},
    {"model_name": "yolov8n", "detections": [...], "inference_time_ms": 909.01, "total_time_ms": 1042.59}
  ],
  "total_images": 2,
  "total_time_ms": 1042.59
}
```

Max batch size: 8 images (configurable via `MAX_BATCH_SIZE`).

### GET /health

```bash
curl http://localhost:8080/health
```

Returns 200 if healthy, 503 if degraded:
```json
{
  "status": "healthy",
  "triton_status": "ready",
  "model_status": "loaded",
  "uptime_seconds": 1551.14
}
```

### GET /metrics

Prometheus-compatible metrics:
```bash
curl http://localhost:8080/metrics
```

Exposes: `predict_requests_total`, `predict_latency_seconds`, `triton_inference_seconds`, `predict_active_requests`, `predict_batch_size`.

---

## Load Testing

```bash
k6 run load_tests/k6_script.js
```

Ramps from 0 to 15 virtual users over 60 seconds:
- 0-10s: Ramp to 5 VUs
- 10-40s: Hold at 10 VUs (core concurrency test)
- 40-50s: Spike to 15 VUs
- 50-60s: Ramp down

**Thresholds:** p95 response time < 5s, error rate < 5%.

---

## Concurrency Model

```
10 concurrent requests arrive at FastAPI
  → Event loop: 10 async coroutines (non-blocking, single thread)
  → ThreadPoolExecutor(20): all 10 get a thread immediately
  → 10 inference calls dispatched in parallel
  → Inference backend processes them (Triton: 2 instances, ONNX RT: sequential)
  → All 10 complete within ~1-2s on CPU
  → 30s timeout per request as safety net
```

---

## Configuration

All settings are environment variables (configured in `docker-compose.yml`):

| Variable | Default | Description |
|----------|---------|-------------|
| `TRITON_URL` | `triton:8000` | Triton server address |
| `MODEL_NAME` | `yolov8n` | Model name in repository |
| `CONFIDENCE_THRESHOLD` | `0.5` | Min detection confidence |
| `NMS_IOU_THRESHOLD` | `0.45` | NMS IoU threshold |
| `MAX_BATCH_SIZE` | `8` | Max images per batch request |
| `INFERENCE_TIMEOUT_S` | `30.0` | Timeout for inference calls |
| `MAX_THREAD_WORKERS` | `20` | Thread pool size for async inference |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## Error Handling

All errors return structured JSON:

```json
{"error": "ImageValidationError", "message": "Unsupported image type 'text/plain'. Allowed: JPEG, PNG", "request_id": "abc-123"}
```

| Exception | Status | Trigger |
|-----------|--------|---------|
| `ImageValidationError` | 400 | Wrong file type, too large, empty upload |
| `PreprocessingError` | 422 | Corrupt image, decode failure |
| `InferenceError` | 500 | Model error, shape mismatch |
| `TritonUnavailableError` | 503 | Inference backend unreachable |
| `InferenceTimeoutError` | 504 | Inference exceeds 30s timeout |

---

## Horizontal Scaling Strategy

### Level 1: Vertical Scaling (Single Node)
- Increase Triton `instance_group` count from 2 to 4-8
- Add uvicorn workers (`--workers 2-4`)
- Tune `MAX_THREAD_WORKERS` to match total instance count

### Level 2: Triton Dynamic Batching
```
dynamic_batching {
  preferred_batch_size: [2, 4, 8]
  max_queue_delay_microseconds: 100000
}
```
Triton collects individual requests and batches them into a single inference call, improving throughput under load.

### Level 3: Horizontal Scaling (Multi-Node)
```
                    ┌──── FastAPI Pod 1 ───── Triton Pod 1
Internet → Ingress ─┤
                    ├──── FastAPI Pod 2 ───── Triton Pod 2
                    └──── FastAPI Pod N ───── Triton Pod N
```

- **Kubernetes**: Separate Deployments for FastAPI and Triton
- **HPA**: Autoscale based on CPU or custom request-rate metrics
- **Shared Model Store**: NFS or S3-backed model repository
- **Stateless FastAPI**: No session state -- any pod handles any request
- **Service Mesh**: Istio/Linkerd for observability and traffic management

---

## Project Structure

```
upjao-agrotech-assignment/
├── fastapi_app/
│   ├── main.py                     # App factory, lifespan, dual-backend startup
│   ├── config.py                   # Pydantic BaseSettings (env-driven)
│   ├── dependencies.py             # FastAPI Depends() providers
│   ├── exceptions.py               # Custom exception hierarchy (5 types)
│   ├── routers/
│   │   ├── predict.py              # POST /predict + POST /predict/batch
│   │   ├── health.py               # GET /health
│   │   └── metrics.py              # GET /metrics (Prometheus)
│   ├── services/
│   │   ├── inference.py            # InferenceService orchestrator
│   │   ├── preprocessing.py        # Decode → RGB → resize → normalize → NCHW
│   │   ├── postprocessing.py       # NMS, bbox scaling, class mapping
│   │   ├── triton_client.py        # Async Triton HTTP client
│   │   └── onnx_local_client.py    # Local ONNX Runtime fallback
│   ├── schemas/prediction.py       # Pydantic response models
│   ├── middleware/request_logging.py
│   ├── utils/
│   │   ├── image_validation.py     # Reusable file validation
│   │   └── coco_labels.py          # COCO 80-class label mapping
│   ├── Dockerfile
│   └── requirements.txt
├── streamlit_app/
│   ├── app.py                      # 5-page interactive UI
│   ├── utils.py                    # API client, bbox drawing
│   ├── Dockerfile
│   └── requirements.txt
├── triton_models/yolov8n/
│   ├── config.pbtxt                # Triton model config (dynamic batch)
│   └── 1/model.onnx               # ONNX model (generated by export script)
├── scripts/
│   ├── export_model.py             # YOLOv8n → ONNX export + shape verification
│   └── requirements.txt
├── load_tests/
│   ├── k6_script.js                # Load test (10+ concurrent users)
│   └── sample_image.jpg            # Test image (bus scene)
├── docker-compose.yml              # 3-service orchestration
├── .env.example
├── .gitignore
└── README.md
```

---

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Model format | ONNX (not TensorRT) | Cross-platform, CPU-compatible, no GPU required |
| ONNX opset | 17 | Widest compatibility with onnxruntime versions |
| Batch axis | `dynamic=True` in export | Same model serves single and batch requests |
| Triton protocol | HTTP (not gRPC) | Simpler debugging, sufficient for this workload |
| Inference fallback | ONNX Runtime local | Works on Apple Silicon, ARM, and any CPU architecture |
| Batch strategy | Client-controlled `/predict/batch` | Explicit batching, no hidden queuing |
| Async approach | `asyncio.to_thread()` + `wait_for()` | Non-blocking event loop + 30s timeout safety |
| UI framework | Streamlit | Rapid prototyping, built-in charting, minimal code |
| Metrics | Prometheus client | Industry standard, easy Grafana integration |

---

## Hardware Specifications

- **OS**: macOS (Darwin 24.5.0)
- **CPU**: Apple M1 Pro
- **RAM**: (fill in before submission)
- **Docker**: Docker Desktop 28.3.2 with Compose v2.38
- **GPU**: None (CPU-only inference via ONNX Runtime)
- **Python**: 3.9.6 (for model export)
