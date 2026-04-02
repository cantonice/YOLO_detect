from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from logging import Logger

import cv2
import numpy as np

from yolo_detect.app.tools.qt_bootstrap import bootstrap_qt_runtime

bootstrap_qt_runtime()

from PySide6.QtCore import QThread, Signal

from yolo_detect.app.data.repository import AppRepository
from yolo_detect.app.data.structures import FrameData, InferenceResult
from yolo_detect.app.data_source.base import BaseDataSource
from yolo_detect.app.inference.onnx_model import ONNXModel
from yolo_detect.app.tools.exporter import ExportManager


@dataclass(slots=True)
class WorkerSummary:
    total_frames: int
    avg_inference_ms: float
    avg_fps: float


def draw_detections(image_bgr: np.ndarray, result: InferenceResult) -> np.ndarray:
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    
    # 绘制缺陷边框与小字（红色）
    for detection in result.detections:
        x1, y1, x2, y2 = detection.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"{detection.class_name} {detection.score:.2f}"
        cv2.putText(
            canvas,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            1,  # 线宽改为1更清晰
            cv2.LINE_AA,
        )
        
    # 右上角总体判定结果 (NG为红，OK为绿)
    if len(result.detections) > 0:
        text, color = "NG", (0, 0, 255) 
    else:
        text, color = "OK", (0, 255, 0) 
        
    font_scale = 1.5
    thickness = 3
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.putText(
        canvas,
        text,
        (w - text_w - 20, text_h + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    
    return canvas


class InferenceWorker(QThread):
    frame_ready = Signal(object, object, object, object)
    stats_ready = Signal(object)
    processing_finished = Signal(object)
    error_occurred = Signal(str)

    def __init__(
        self,
        data_source: BaseDataSource,
        model: ONNXModel,
        repository: AppRepository,
        session_id: int,
        exporter: ExportManager,
        auto_export: bool,
        logger: Logger,
        parent: object | None = None,
    ) -> None:
        super().__init__(parent)
        self.data_source = data_source
        self.model = model
        self.repository = repository
        self.session_id = session_id
        self.exporter = exporter
        self.auto_export = auto_export
        self.logger = logger

        self._running = False

    def stop(self) -> None:
        self._running = False
        self.wait(2000)

    def run(self) -> None:
        self._running = True
        total_frames = 0
        total_inference_ms = 0.0
        start_time = time.perf_counter()

        try:
            self.data_source.start()

            if self.auto_export:
                self.exporter.start_session()

            while self._running:
                frame_data = self.data_source.read_frame()
                if frame_data is None:
                    break

                result = self.model.predict(frame_data.image)
                rendered_bgr = draw_detections(frame_data.image, result)

                exported_image_path = None
                exported_csv_path = None
                if self.auto_export:
                    exported_image_path, exported_csv_path = self.exporter.export_frame(
                        frame_data=frame_data,
                        result=result,
                        rendered_bgr=rendered_bgr,
                    )

                self.repository.record_frame(
                    session_id=self.session_id,
                    frame_id=frame_data.frame_id,
                    inference_ms=result.inference_time_ms,
                    detection_count=len(result.detections),
                    created_at=datetime.now().isoformat(timespec="seconds"),
                    exported_image_path=exported_image_path,
                    exported_csv_path=exported_csv_path,
                )

                total_frames += 1
                total_inference_ms += result.inference_time_ms

                elapsed_seconds = max(time.perf_counter() - start_time, 1e-6)
                avg_fps = total_frames / elapsed_seconds
                avg_inference_ms = total_inference_ms / total_frames

                rendered_rgb = cv2.cvtColor(rendered_bgr, cv2.COLOR_BGR2RGB)

                self.frame_ready.emit(frame_data, result, rendered_rgb, rendered_bgr)
                self.stats_ready.emit(
                    {
                        "total_frames": total_frames,
                        "avg_inference_ms": avg_inference_ms,
                        "avg_fps": avg_fps,
                        "last_inference_ms": result.inference_time_ms,
                        "last_detection_count": len(result.detections),
                    }
                )

                if frame_data.source_type in {"video", "camera"}:
                    time.sleep(0.001)

            elapsed_seconds = max(time.perf_counter() - start_time, 1e-6)
            avg_fps = total_frames / elapsed_seconds if total_frames else 0.0
            avg_inference_ms = total_inference_ms / total_frames if total_frames else 0.0
            summary = WorkerSummary(
                total_frames=total_frames,
                avg_inference_ms=avg_inference_ms,
                avg_fps=avg_fps,
            )
            self.processing_finished.emit(summary)

        except Exception as exc:
            self.logger.exception("Worker failed: %s", exc)
            self.error_occurred.emit(str(exc))
        finally:
            self.data_source.release()
            self._running = False
