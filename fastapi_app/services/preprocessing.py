import cv2
import numpy as np

from config import Settings
from exceptions import ImageValidationError, PreprocessingError

INPUT_SIZE = 640


class Preprocessor:
    """Decodes, resizes, normalizes, and transposes images for YOLOv8 inference."""

    def __init__(self, settings: Settings):
        self._max_batch = settings.MAX_BATCH_SIZE

    def process(self, image_bytes: bytes) -> tuple[np.ndarray, tuple[int, int]]:
        """Preprocess a single image.

        Returns:
            (tensor [1, 3, 640, 640] float32, original_size (height, width))
        """
        image = self._decode(image_bytes)
        original_size = (image.shape[0], image.shape[1])
        tensor = self._to_tensor(image)
        return tensor, original_size

    def process_batch(
        self, images_bytes: list[bytes]
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Preprocess a batch of images.

        Returns:
            (tensor [N, 3, 640, 640] float32, list of original_sizes)
        """
        if len(images_bytes) > self._max_batch:
            raise ImageValidationError(
                f"Batch size {len(images_bytes)} exceeds max {self._max_batch}"
            )

        tensors: list[np.ndarray] = []
        sizes: list[tuple[int, int]] = []
        for i, img_bytes in enumerate(images_bytes):
            try:
                tensor, size = self.process(img_bytes)
                tensors.append(tensor)
                sizes.append(size)
            except PreprocessingError as e:
                raise PreprocessingError(f"Image {i}: {e.message}")

        return np.concatenate(tensors, axis=0), sizes

    @staticmethod
    def _decode(image_bytes: bytes) -> np.ndarray:
        """Decode bytes to BGR numpy array, converting to RGB."""
        buf = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if image is None:
            raise PreprocessingError("Failed to decode image (corrupt or unsupported format)")

        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return image

    @staticmethod
    def _to_tensor(image: np.ndarray) -> np.ndarray:
        """Resize, normalize, and transpose to NCHW float32."""
        resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        normalized = resized.astype(np.float32) / 255.0
        transposed = np.transpose(normalized, (2, 0, 1))
        return np.expand_dims(transposed, axis=0)
