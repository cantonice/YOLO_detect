import time
from PySide6.QtCore import QThread, Signal, QObject
from yolo_detect.app.data.structures import FrameData, InferenceResult
from yolo_detect.app.data_source.base import BaseDataSource
from yolo_detect.app.inference.onnx_model import ONNXModel
import cv2
import numpy as np

class InferenceWorker(QThread):
    frame_ready = Signal(np.ndarray, object)  # Image, InferenceResult
    finished_processing = Signal()
    error_occurred = Signal(str)

    def __init__(self, data_source: BaseDataSource, model: ONNXModel, parent: QObject = None):
        super().__init__(parent)
        self.data_source = data_source
        self.model = model
        self.running = False

    def run(self):
        self.running = True
        try:
            while self.running:
                frame_data = self.data_source.read_frame()
                if frame_data is None:
                    break

                img = frame_data.image
                # Run inference
                result = self.model(img)
                
                # Draw bboxes
                draw_img = img.copy()
                for det in result.detections:
                    pt1 = (det.bbox[0], det.bbox[1])
                    pt2 = (det.bbox[2], det.bbox[3])
                    cv2.rectangle(draw_img, pt1, pt2, (0, 255, 0), 2)
                    cv2.putText(draw_img, f"{det.class_name} {det.score:.2f}", (pt1[0], pt1[1] - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                result.image_with_bboxes = draw_img
                # Convert color format BGR->RGB for UI
                draw_img_rgb = cv2.cvtColor(draw_img, cv2.COLOR_BGR2RGB)
                
                self.frame_ready.emit(draw_img_rgb, result)
                # Cap the fps to avoid UI overload for videos
                time.sleep(0.01)
        except Exception as e:
            self.error_occurred.emit(str(e))
        finally:
            self.data_source.release()
            self.running = False
            self.finished_processing.emit()

    def stop(self):
        self.running = False
        self.wait()
