from __future__ import annotations

from abc import ABC, abstractmethod

from yolo_detect.app.data.structures import FrameData


class BaseDataSource(ABC):
    source_type: str
    source_path: str

    @abstractmethod
    def start(self) -> None:
        """Prepare source before consuming frames."""

    @abstractmethod
    def read_frame(self) -> FrameData | None:
        """Read one frame from source. Return None when source is exhausted."""

    @abstractmethod
    def release(self) -> None:
        """Release source resources."""
