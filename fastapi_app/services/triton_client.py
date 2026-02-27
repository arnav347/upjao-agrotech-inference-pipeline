import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException

from config import Settings
from exceptions import (
    InferenceError,
    InferenceTimeoutError,
    TritonUnavailableError,
)

logger = logging.getLogger(__name__)


class TritonHTTPClient:
    """Async wrapper around Triton's synchronous HTTP client.

    All blocking Triton calls are dispatched to a ThreadPoolExecutor
    via asyncio.to_thread, with an outer asyncio.wait_for timeout
    to prevent thread starvation.
    """

    def __init__(self, settings: Settings, executor: ThreadPoolExecutor):
        self._settings = settings
        self._executor = executor
        self._client = httpclient.InferenceServerClient(
            url=settings.TRITON_URL,
            connection_timeout=5.0,
            network_timeout=settings.INFERENCE_TIMEOUT_S,
        )

    async def infer(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run inference on Triton. Accepts any batch size [N, 3, 640, 640]."""
        try:
            result = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(
                    self._executor, self._sync_infer, input_tensor
                ),
                timeout=self._settings.INFERENCE_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            raise InferenceTimeoutError(
                f"Inference timed out after {self._settings.INFERENCE_TIMEOUT_S}s"
            )
        except (ConnectionRefusedError, OSError) as e:
            raise TritonUnavailableError(f"Cannot reach Triton: {e}")
        except InferenceServerException as e:
            raise InferenceError(f"Triton inference failed: {e}")
        return result

    def _sync_infer(self, input_tensor: np.ndarray) -> np.ndarray:
        """Synchronous Triton inference call (runs in thread pool)."""
        inputs = [
            httpclient.InferInput(
                "images", list(input_tensor.shape), "FP32"
            )
        ]
        inputs[0].set_data_from_numpy(input_tensor)

        outputs = [httpclient.InferRequestedOutput("output0")]

        try:
            response = self._client.infer(
                model_name=self._settings.MODEL_NAME,
                model_version=self._settings.MODEL_VERSION,
                inputs=inputs,
                outputs=outputs,
            )
        except InferenceServerException:
            raise
        except Exception as e:
            raise ConnectionRefusedError(str(e)) from e

        return response.as_numpy("output0")

    async def check_health(self) -> bool:
        try:
            return await asyncio.get_event_loop().run_in_executor(
                self._executor, self._client.is_server_ready
            )
        except Exception:
            return False

    async def check_model_ready(self) -> bool:
        try:
            return await asyncio.get_event_loop().run_in_executor(
                self._executor,
                self._client.is_model_ready,
                self._settings.MODEL_NAME,
            )
        except Exception:
            return False

    async def wait_for_ready(self, max_retries: int = 5, delay: float = 3.0) -> bool:
        """Poll Triton until it's ready or retries are exhausted."""
        for attempt in range(1, max_retries + 1):
            if await self.check_health():
                model_ready = await self.check_model_ready()
                if model_ready:
                    logger.info("Triton ready (attempt %d/%d)", attempt, max_retries)
                    return True
                logger.warning(
                    "Triton server ready but model '%s' not loaded (attempt %d/%d)",
                    self._settings.MODEL_NAME, attempt, max_retries,
                )
            else:
                logger.warning(
                    "Triton not ready (attempt %d/%d)", attempt, max_retries
                )
            await asyncio.sleep(delay)
        return False

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
