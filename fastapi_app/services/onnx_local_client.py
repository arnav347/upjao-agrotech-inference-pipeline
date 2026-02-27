import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort

from config import Settings
from exceptions import InferenceError, InferenceTimeoutError

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = "/models/yolov8n/1/model.onnx"


class OnnxLocalClient:
    """Local ONNX Runtime fallback when Triton is unavailable.

    Implements the same interface as TritonHTTPClient so the
    InferenceService works identically with either backend (LSP/DIP).
    """

    def __init__(self, settings: Settings, executor: ThreadPoolExecutor):
        self._settings = settings
        self._executor = executor
        self._session: ort.InferenceSession | None = None

        model_path = self._find_model()
        if model_path:
            self._session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
            )
            inp = self._session.get_inputs()[0]
            out = self._session.get_outputs()[0]
            self._input_name = inp.name
            self._output_name = out.name
            logger.info(
                "OnnxLocalClient loaded model: %s (input=%s, output=%s)",
                model_path, inp.name, out.name,
            )
        else:
            logger.error("ONNX model not found -- inference will fail")

    @staticmethod
    def _find_model() -> Path | None:
        """Search for model.onnx in common locations."""
        candidates = [
            Path(DEFAULT_MODEL_PATH),
            Path("/app/model.onnx"),
            Path("model.onnx"),
            Path(__file__).resolve().parent.parent.parent
            / "triton_models" / "yolov8n" / "1" / "model.onnx",
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    async def infer(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run inference via ONNX Runtime in a thread pool."""
        if self._session is None:
            raise InferenceError("ONNX model not loaded")

        try:
            result = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(
                    self._executor, self._sync_infer, input_tensor
                ),
                timeout=self._settings.INFERENCE_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            raise InferenceTimeoutError(
                f"Local inference timed out after {self._settings.INFERENCE_TIMEOUT_S}s"
            )
        return result

    def _sync_infer(self, input_tensor: np.ndarray) -> np.ndarray:
        result = self._session.run(
            [self._output_name],
            {self._input_name: input_tensor},
        )
        return result[0]

    async def check_health(self) -> bool:
        return self._session is not None

    async def check_model_ready(self) -> bool:
        return self._session is not None

    async def wait_for_ready(self, max_retries: int = 1, delay: float = 0) -> bool:
        return self._session is not None

    def close(self) -> None:
        pass
