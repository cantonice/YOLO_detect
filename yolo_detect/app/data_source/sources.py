from __future__ import annotations

import time
from pathlib import Path

import cv2

from yolo_detect.app.data.structures import FrameData
from yolo_detect.app.data_source.base import BaseDataSource

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


class ImageSource(BaseDataSource):
    def __init__(self, image_path: str) -> None:
        self.source_type = "image"
        self.source_path = image_path
        self._read = False

    def start(self) -> None:
        self._read = False

    def read_frame(self) -> FrameData | None:
        if self._read:
            return None

        image = cv2.imread(self.source_path)
        self._read = True
        if image is None:
            return None

        return FrameData(
            source_type=self.source_type,
            image=image,
            frame_id=0,
            source_path=self.source_path,
            timestamp=time.time(),
        )

    def release(self) -> None:
        return None


class FolderSource(BaseDataSource):
    def __init__(self, folder_path: str) -> None:
        self.source_type = "folder"
        self.source_path = folder_path
        self._paths = [
            p for p in sorted(Path(folder_path).iterdir()) if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        ]
        self._index = 0

    def start(self) -> None:
        self._index = 0

    def read_frame(self) -> FrameData | None:
        while self._index < len(self._paths):
            path = self._paths[self._index]
            frame_id = self._index
            self._index += 1

            image = cv2.imread(str(path))
            if image is None:
                continue

            return FrameData(
                source_type=self.source_type,
                image=image,
                frame_id=frame_id,
                source_path=str(path),
                timestamp=time.time(),
            )

        return None

    def release(self) -> None:
        return None


class VideoSource(BaseDataSource):
    def __init__(self, video_path: str) -> None:
        self.source_type = "video"
        self.source_path = video_path
        self._capture: cv2.VideoCapture | None = None
        self._frame_id = 0

    def start(self) -> None:
        self._capture = cv2.VideoCapture(self.source_path)
        if not self._capture.isOpened():
            self._capture.release()
            self._capture = None
            raise RuntimeError(f"Cannot open video: {self.source_path}")
        self._frame_id = 0

    def read_frame(self) -> FrameData | None:
        if self._capture is None:
            return None

        success, image = self._capture.read()
        if not success or image is None:
            return None

        frame = FrameData(
            source_type=self.source_type,
            image=image,
            frame_id=self._frame_id,
            source_path=self.source_path,
            timestamp=time.time(),
        )
        self._frame_id += 1
        return frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class CameraSource(BaseDataSource):
    def __init__(self, camera_index: int = 0) -> None:
        self.source_type = "camera"
        self.source_path = str(camera_index)
        self.camera_index = camera_index
        self._capture: cv2.VideoCapture | None = None
        self._frame_id = 0

    def start(self) -> None:
        self._capture = cv2.VideoCapture(self.camera_index)
        if not self._capture.isOpened():
            self._capture.release()
            self._capture = None
            raise RuntimeError(f"Cannot open camera index: {self.camera_index}")
        self._frame_id = 0

    def read_frame(self) -> FrameData | None:
        if self._capture is None:
            return None

        success, image = self._capture.read()
        if not success or image is None:
            return None

        frame = FrameData(
            source_type=self.source_type,
            image=image,
            frame_id=self._frame_id,
            source_path=self.source_path,
            timestamp=time.time(),
        )
        self._frame_id += 1
        return frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


def is_supported_video(path: str) -> bool:
    return Path(path).suffix.lower() in _VIDEO_EXTENSIONS
