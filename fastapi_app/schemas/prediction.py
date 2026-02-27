from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float = Field(..., description="Left x coordinate")
    y1: float = Field(..., description="Top y coordinate")
    x2: float = Field(..., description="Right x coordinate")
    y2: float = Field(..., description="Bottom y coordinate")


class Detection(BaseModel):
    class_name: str
    class_id: int
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: BoundingBox


class PredictionResponse(BaseModel):
    model_name: str
    model_version: str
    detections: list[Detection]
    inference_time_ms: float
    total_time_ms: float


class BatchPredictionResponse(BaseModel):
    results: list[PredictionResponse]
    total_images: int
    total_time_ms: float


class HealthResponse(BaseModel):
    status: str
    triton_status: str
    model_status: str
    uptime_seconds: float


class ErrorResponse(BaseModel):
    error: str
    message: str
    request_id: str | None = None
