from abc import ABC, abstractmethod
from yolo_detect.app.data.structures import FrameData
import numpy as np
import cv2
import os

class BaseDataSource(ABC):
    @abstractmethod
    def read_frame(self) -> FrameData | None:
        pass

    @abstractmethod
    def release(self):
        pass

class ImageSource(BaseDataSource):
    def __init__(self, image_path: str):
        self.image_path = image_path
        self.frame_id = 0
        self.is_read = False

    def read_frame(self) -> FrameData | None:
        if self.is_read:
            return None
        self.is_read = True
        img = cv2.imread(self.image_path)
        if img is None:
            return None
        return FrameData(source_type="image", image=img, frame_id=self.frame_id)

    def release(self):
        pass
