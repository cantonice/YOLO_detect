from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from yolo_detect.app.data.structures import DetectionItem, InferenceResult, ModelInfo


@dataclass(slots=True)
class PreprocessMeta:
    scale: float
    pad_x: int
    pad_y: int
    input_width: int
    input_height: int
    original_width: int
    original_height: int


class ONNXModel:
    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        providers: list[str] | None = None,
    ) -> None:
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.providers = providers or ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(self.model_path, providers=self.providers)
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name
        self.input_shape = tuple(self.input_meta.shape)
        self.output_names = [output.name for output in self.session.get_outputs()]
        # self.class_names = self._parse_class_names()
        self.class_names = ["cellosilk", "black_spot", "fragment", "crack", "scratch"]

        self.input_height, self.input_width = self._resolve_input_size()

    def _resolve_input_size(self) -> tuple[int, int]:
        shape = self.input_shape
        if len(shape) >= 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            return int(shape[2]), int(shape[3])
        return 640, 640

    def _parse_class_names(self) -> list[str]:
        metadata = self.session.get_modelmeta().custom_metadata_map
        for key in ("names", "class_names", "classes"):
            if key not in metadata:
                continue
            raw_value = metadata[key]
            try:
                decoded = json.loads(raw_value)
                if isinstance(decoded, dict):
                    return [str(decoded[k]) for k in sorted(decoded, key=lambda x: int(x))]
                if isinstance(decoded, list):
                    return [str(item) for item in decoded]
            except json.JSONDecodeError:
                pass

            names = [name.strip() for name in raw_value.split(",") if name.strip()]
            if names:
                return names

        return []

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            model_path=self.model_path,
            input_name=self.input_name,
            input_shape=self.input_shape,
            output_names=self.output_names,
            class_names=self.class_names,
            providers=self.session.get_providers(),
        )

    def _preprocess(self, image_bgr: np.ndarray) -> tuple[np.ndarray, PreprocessMeta]:
        original_height, original_width = image_bgr.shape[:2]

        scale = min(self.input_width / original_width, self.input_height / original_height)
        resized_width = max(1, int(round(original_width * scale)))
        resized_height = max(1, int(round(original_height * scale)))

        resized = cv2.resize(image_bgr, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)

        pad_x = (self.input_width - resized_width) // 2
        pad_y = (self.input_height - resized_height) // 2
        canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]

        meta = PreprocessMeta(
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            input_width=self.input_width,
            input_height=self.input_height,
            original_width=original_width,
            original_height=original_height,
        )
        return tensor, meta

    def _to_xyxy(self, boxes: np.ndarray, assume_center: bool) -> np.ndarray:
        if boxes.size == 0:
            return boxes

        converted = boxes.copy().astype(np.float32)
        if assume_center:
            cx = converted[:, 0]
            cy = converted[:, 1]
            w = converted[:, 2]
            h = converted[:, 3]
            converted[:, 0] = cx - w / 2
            converted[:, 1] = cy - h / 2
            converted[:, 2] = cx + w / 2
            converted[:, 3] = cy + h / 2

        return converted

    def _scale_boxes(self, boxes: np.ndarray, meta: PreprocessMeta) -> np.ndarray:
        if boxes.size == 0:
            return boxes

        boxes[:, [0, 2]] -= meta.pad_x
        boxes[:, [1, 3]] -= meta.pad_y
        boxes /= max(meta.scale, 1e-6)

        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, meta.original_width - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, meta.original_height - 1)

        return boxes

    def _compute_iou(self, box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

        box_area = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
        boxes_area = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))

        union = box_area + boxes_area - inter
        return inter / np.maximum(union, 1e-6)

    def _nms(self, boxes: np.ndarray, scores: np.ndarray) -> list[int]:
        if boxes.size == 0:
            return []

        keep: list[int] = []
        order = np.argsort(scores)[::-1]

        while order.size > 0:
            current = int(order[0])
            keep.append(current)
            if order.size == 1:
                break

            iou = self._compute_iou(boxes[current], boxes[order[1:]])
            remaining = np.where(iou < self.iou_threshold)[0]
            order = order[remaining + 1]

        return keep

    def _decode_predictions(self, raw_output: np.ndarray, meta: PreprocessMeta) -> list[DetectionItem]:
        predictions = np.asarray(raw_output)
        if predictions.ndim == 3 and predictions.shape[0] == 1:
            predictions = predictions[0]

        if predictions.ndim != 2:
            return []

        if predictions.shape[0] < predictions.shape[1] and predictions.shape[0] <= 128:
            predictions = predictions.T

        if predictions.shape[1] < 6:
            return []

        boxes = predictions[:, :4].astype(np.float32)

        if predictions.shape[1] == 6 or predictions.shape[1] == 7:
            scores = predictions[:, 4].astype(np.float32)
            class_ids = predictions[:, 5].astype(np.int32)
            assume_center = False
        else:
            class_logits: np.ndarray
            objectness: np.ndarray

            if predictions.shape[1] > 5:
                objectness = predictions[:, 4].astype(np.float32)
                class_logits = predictions[:, 5:].astype(np.float32)
                if class_logits.shape[1] == 0:
                    return []
                class_ids = np.argmax(class_logits, axis=1).astype(np.int32)
                class_scores = class_logits[np.arange(len(class_ids)), class_ids]
                scores = objectness * class_scores
                assume_center = True
            else:
                return []

            if np.max(scores, initial=0.0) <= 1e-6 and predictions.shape[1] > 4:
                class_logits = predictions[:, 4:].astype(np.float32)
                class_ids = np.argmax(class_logits, axis=1).astype(np.int32)
                scores = class_logits[np.arange(len(class_ids)), class_ids]
                assume_center = True

        keep_mask = scores >= self.confidence_threshold
        boxes = boxes[keep_mask]
        scores = scores[keep_mask]
        class_ids = class_ids[keep_mask]

        if boxes.size == 0:
            return []

        if np.max(boxes) <= 1.5:
            boxes[:, [0, 2]] *= meta.input_width
            boxes[:, [1, 3]] *= meta.input_height
            assume_center = True

        boxes = self._to_xyxy(boxes, assume_center=assume_center)
        boxes = self._scale_boxes(boxes, meta)

        keep_indices = self._nms(boxes, scores)

        detections: list[DetectionItem] = []
        for index in keep_indices:
            class_id = int(class_ids[index])
            class_name = (
                self.class_names[class_id]
                if 0 <= class_id < len(self.class_names)
                else f"class_{class_id}"
            )
            x1, y1, x2, y2 = boxes[index]
            detections.append(
                DetectionItem(
                    class_id=class_id,
                    class_name=class_name,
                    score=float(scores[index]),
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                )
            )

        return detections

    def predict(self, image_bgr: np.ndarray) -> InferenceResult:
        total_start = time.perf_counter()
        tensor, meta = self._preprocess(image_bgr)

        infer_start = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        infer_end = time.perf_counter()

        detections = self._decode_predictions(outputs[0], meta)

        total_end = time.perf_counter()
        return InferenceResult(
            detections=detections,
            inference_time_ms=(infer_end - infer_start) * 1000,
            total_time_ms=(total_end - total_start) * 1000,
            raw_outputs=[],
        )
