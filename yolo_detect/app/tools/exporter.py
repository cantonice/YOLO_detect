from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from yolo_detect.app.data.structures import FrameData, InferenceResult


class ExportManager:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.session_dir: Path | None = None
        self.csv_path: Path | None = None

    def start_session(self) -> None:
        session_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        self.session_dir = self.output_root / session_name
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.csv_path = self.session_dir / "detections.csv"
        with self.csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "frame_id",
                "source_type",
                "source_path",
                "class_id",
                "class_name",
                "score",
                "xmin",
                "ymin",
                "xmax",
                "ymax",
                "inference_ms",
            ])

    def export_frame(
        self,
        frame_data: FrameData,
        result: InferenceResult,
        rendered_bgr: np.ndarray,
    ) -> tuple[str, str]:
        if self.session_dir is None or self.csv_path is None:
            self.start_session()

        assert self.session_dir is not None
        assert self.csv_path is not None

        image_name = f"frame_{frame_data.frame_id:06d}.jpg"
        image_path = self.session_dir / image_name
        cv2.imwrite(str(image_path), rendered_bgr)

        with self.csv_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if result.detections:
                for det in result.detections:
                    writer.writerow(
                        [
                            frame_data.frame_id,
                            frame_data.source_type,
                            frame_data.source_path,
                            det.class_id,
                            det.class_name,
                            f"{det.score:.4f}",
                            det.bbox[0],
                            det.bbox[1],
                            det.bbox[2],
                            det.bbox[3],
                            f"{result.inference_time_ms:.3f}",
                        ]
                    )
            else:
                writer.writerow(
                    [
                        frame_data.frame_id,
                        frame_data.source_type,
                        frame_data.source_path,
                        -1,
                        "none",
                        0,
                        0,
                        0,
                        0,
                        0,
                        f"{result.inference_time_ms:.3f}",
                    ]
                )

        return str(image_path), str(self.csv_path)
