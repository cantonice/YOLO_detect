from dataclasses import dataclass, field
from typing import List, Tuple, Any
import numpy as np

@dataclass
class DetectionItem:
    class_name: str
    score: float
    bbox: Tuple[int, int, int, int]  # xmin, ymin, xmax, ymax

@dataclass
class FrameData:
    source_type: str
    image: np.ndarray
    frame_id: int

@dataclass
class InferenceResult:
    detections: List[DetectionItem]
    time: float
    image_with_bboxes: np.ndarray = field(default=None)
