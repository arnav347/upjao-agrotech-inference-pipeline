import numpy as np

from schemas.prediction import BoundingBox, Detection
from utils.coco_labels import COCO_LABELS


class Postprocessor:
    """Converts raw YOLOv8 output tensors into structured Detection objects."""

    def process(
        self,
        output: np.ndarray,
        original_size: tuple[int, int],
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
    ) -> list[Detection]:
        """Postprocess a single image output.

        Args:
            output: Raw tensor, shape [1, 84, 8400] or [84, 8400].
            original_size: (height, width) of the original image.
            conf_threshold: Minimum confidence to keep a detection.
            iou_threshold: IoU threshold for NMS.

        Returns:
            List of Detection objects.
        """
        data = output.squeeze()
        if data.ndim != 2 or data.shape[0] == 84:
            data = data.T

        boxes_xywh = data[:, :4]
        class_probs = data[:, 4:]

        max_conf = class_probs.max(axis=1)
        class_ids = class_probs.argmax(axis=1)

        mask = max_conf >= conf_threshold
        if not mask.any():
            return []

        boxes_xywh = boxes_xywh[mask]
        max_conf = max_conf[mask]
        class_ids = class_ids[mask]

        boxes_xyxy = self._xywh_to_xyxy(boxes_xywh)
        boxes_xyxy = self._scale_boxes(boxes_xyxy, original_size)
        keep = self._nms(boxes_xyxy, max_conf, iou_threshold)

        detections: list[Detection] = []
        for idx in keep:
            x1, y1, x2, y2 = boxes_xyxy[idx]
            detections.append(
                Detection(
                    class_name=COCO_LABELS.get(int(class_ids[idx]), "unknown"),
                    class_id=int(class_ids[idx]),
                    confidence=round(float(max_conf[idx]), 4),
                    bbox=BoundingBox(
                        x1=round(float(x1), 2),
                        y1=round(float(y1), 2),
                        x2=round(float(x2), 2),
                        y2=round(float(y2), 2),
                    ),
                )
            )
        return detections

    def process_batch(
        self,
        output: np.ndarray,
        original_sizes: list[tuple[int, int]],
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
    ) -> list[list[Detection]]:
        """Postprocess a batch of outputs. Iterates batch dim, calls process() per image."""
        results: list[list[Detection]] = []
        for i in range(output.shape[0]):
            single_output = output[i : i + 1]
            detections = self.process(single_output, original_sizes[i], conf_threshold, iou_threshold)
            results.append(detections)
        return results

    @staticmethod
    def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
        """Convert center-x, center-y, width, height to x1, y1, x2, y2."""
        xyxy = np.empty_like(boxes)
        xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
        xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2
        return xyxy

    @staticmethod
    def _scale_boxes(
        boxes: np.ndarray, original_size: tuple[int, int], model_size: int = 640
    ) -> np.ndarray:
        """Scale bounding boxes from model input space to original image dimensions."""
        orig_h, orig_w = original_size
        scale_x = orig_w / model_size
        scale_y = orig_h / model_size
        boxes[:, 0] *= scale_x
        boxes[:, 2] *= scale_x
        boxes[:, 1] *= scale_y
        boxes[:, 3] *= scale_y
        boxes[:, 0] = np.clip(boxes[:, 0], 0, orig_w)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, orig_w)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, orig_h)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, orig_h)
        return boxes

    @staticmethod
    def _nms(
        boxes: np.ndarray, scores: np.ndarray, iou_threshold: float
    ) -> list[int]:
        """Non-Maximum Suppression. Returns indices of boxes to keep."""
        if len(boxes) == 0:
            return []

        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep: list[int] = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))

            if order.size == 1:
                break

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

            remaining = np.where(iou <= iou_threshold)[0]
            order = order[remaining + 1]

        return keep
