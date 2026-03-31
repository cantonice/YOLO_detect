from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class DetectionItem:
    class_id: int
    class_name: str
    score: float
    bbox: tuple[int, int, int, int]


@dataclass(slots=True)
class FrameData:
    source_type: str
    image: np.ndarray
    frame_id: int
    source_path: str
    timestamp: float


@dataclass(slots=True)
class InferenceResult:
    detections: list[DetectionItem]
    inference_time_ms: float
    total_time_ms: float
    raw_outputs: list[np.ndarray] = field(default_factory=list)


@dataclass(slots=True)
class ModelInfo:
    model_path: str
    input_name: str
    input_shape: tuple[Any, ...]
    output_names: list[str]
    class_names: list[str]
    providers: list[str]
