from __future__ import annotations

from pathlib import Path

from yolo_detect.app.data_source.base import BaseDataSource
from yolo_detect.app.data_source.sources import CameraSource, FolderSource, ImageSource, VideoSource, is_supported_video


def build_data_source(source_type: str, source_path: str, camera_index: int = 0) -> BaseDataSource:
    if source_type == "image":
        return ImageSource(source_path)

    if source_type == "folder":
        return FolderSource(source_path)

    if source_type == "video":
        if not is_supported_video(source_path):
            suffix = Path(source_path).suffix.lower()
            raise ValueError(f"Unsupported video format: {suffix}")
        return VideoSource(source_path)

    if source_type == "camera":
        return CameraSource(camera_index)

    raise ValueError(f"Unknown source type: {source_type}")
