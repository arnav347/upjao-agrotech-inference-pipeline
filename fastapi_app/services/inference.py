import time

from config import Settings
from schemas.prediction import BatchPredictionResponse, PredictionResponse
from services.postprocessing import Postprocessor
from services.preprocessing import Preprocessor
from services.triton_client import TritonHTTPClient


class InferenceService:
    """Orchestrates the full inference pipeline: preprocess -> infer -> postprocess.

    This class owns no logic of its own -- it delegates each step to the
    appropriate service (SRP) and collects timing information.
    """

    def __init__(
        self,
        triton_client: TritonHTTPClient,
        preprocessor: Preprocessor,
        postprocessor: Postprocessor,
        settings: Settings,
    ):
        self._triton = triton_client
        self._preprocess = preprocessor
        self._postprocess = postprocessor
        self._settings = settings

    async def predict(self, image_bytes: bytes) -> PredictionResponse:
        """Run single-image inference."""
        t_start = time.perf_counter()

        tensor, original_size = self._preprocess.process(image_bytes)
        t_pre = time.perf_counter()

        raw_output = await self._triton.infer(tensor)
        t_infer = time.perf_counter()

        detections = self._postprocess.process(
            raw_output,
            original_size,
            conf_threshold=self._settings.CONFIDENCE_THRESHOLD,
            iou_threshold=self._settings.NMS_IOU_THRESHOLD,
        )
        t_post = time.perf_counter()

        return PredictionResponse(
            model_name=self._settings.MODEL_NAME,
            model_version=self._settings.MODEL_VERSION,
            detections=detections,
            inference_time_ms=round((t_infer - t_pre) * 1000, 2),
            total_time_ms=round((t_post - t_start) * 1000, 2),
        )

    async def predict_batch(self, images_bytes: list[bytes]) -> BatchPredictionResponse:
        """Run batch inference -- single Triton call for N images."""
        t_start = time.perf_counter()

        batch_tensor, original_sizes = self._preprocess.process_batch(images_bytes)
        t_pre = time.perf_counter()

        raw_output = await self._triton.infer(batch_tensor)
        t_infer = time.perf_counter()

        batch_detections = self._postprocess.process_batch(
            raw_output,
            original_sizes,
            conf_threshold=self._settings.CONFIDENCE_THRESHOLD,
            iou_threshold=self._settings.NMS_IOU_THRESHOLD,
        )
        t_post = time.perf_counter()

        results: list[PredictionResponse] = []
        for i, dets in enumerate(batch_detections):
            results.append(
                PredictionResponse(
                    model_name=self._settings.MODEL_NAME,
                    model_version=self._settings.MODEL_VERSION,
                    detections=dets,
                    inference_time_ms=round((t_infer - t_pre) * 1000, 2),
                    total_time_ms=round((t_post - t_start) * 1000, 2),
                )
            )

        return BatchPredictionResponse(
            results=results,
            total_images=len(images_bytes),
            total_time_ms=round((t_post - t_start) * 1000, 2),
        )
