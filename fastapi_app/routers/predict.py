from fastapi import APIRouter, Depends, File, UploadFile

from dependencies import get_inference_service
from schemas.prediction import BatchPredictionResponse, PredictionResponse
from services.inference import InferenceService
from utils.image_validation import validate_image

router = APIRouter(tags=["inference"])


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    image: UploadFile = File(..., description="Image file (JPEG or PNG)"),
    service: InferenceService = Depends(get_inference_service),
) -> PredictionResponse:
    """Run YOLOv8 object detection on a single image."""
    validate_image(image)
    image_bytes = await image.read()
    return await service.predict(image_bytes)


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    images: list[UploadFile] = File(..., description="Multiple image files (JPEG or PNG)"),
    service: InferenceService = Depends(get_inference_service),
) -> BatchPredictionResponse:
    """Run YOLOv8 object detection on a batch of images in a single Triton call."""
    for img in images:
        validate_image(img)
    images_bytes = [await img.read() for img in images]
    return await service.predict_batch(images_bytes)
