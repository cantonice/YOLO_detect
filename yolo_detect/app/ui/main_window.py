from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                                QPushButton, QLabel, QFileDialog, QMessageBox,
                                QGroupBox)
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import Qt
import cv2
import numpy as np

from yolo_detect.app.core.engine import InferenceWorker
from yolo_detect.app.inference.onnx_model import ONNXModel
from yolo_detect.app.data_source.base import ImageSource

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Vision Detect")
        self.resize(1024, 768)
        
        self.model: ONNXModel = None
        self.worker: InferenceWorker = None
        
        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        
        # Left side - Controls
        left_panel = QVBoxLayout()
        left_panel.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        # Model loading group
        model_group = QGroupBox("1. 模型管理")
        model_layout = QVBoxLayout()
        self.load_model_btn = QPushButton("加载 ONNX 模型")
        self.load_model_btn.clicked.connect(self.on_load_model)
        self.model_label = QLabel("当前模型: 未加载")
        model_layout.addWidget(self.load_model_btn)
        model_layout.addWidget(self.model_label)
        model_group.setLayout(model_layout)
        
        # Data source loading group
        data_group = QGroupBox("2. 数据源")
        data_layout = QVBoxLayout()
        self.load_img_btn = QPushButton("加载单张图片")
        self.load_img_btn.clicked.connect(self.on_load_image)
        self.load_img_btn.setEnabled(False)
        data_layout.addWidget(self.load_img_btn)
        data_group.setLayout(data_layout)
        
        # Results group
        stats_group = QGroupBox("3. 统计结果")
        stats_layout = QVBoxLayout()
        self.fps_label = QLabel("耗时: - ms")
        self.count_label = QLabel("检测到目标数: 0")
        stats_layout.addWidget(self.fps_label)
        stats_layout.addWidget(self.count_label)
        stats_group.setLayout(stats_layout)
        
        left_panel.addWidget(model_group)
        left_panel.addWidget(data_group)
        left_panel.addWidget(stats_group)
        
        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_widget.setFixedWidth(250)
        
        # Right side - Image Display
        self.image_label = QLabel("图片显示区域")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #333; color: white; font-size: 16px;")
        
        main_layout.addWidget(left_widget)
        main_layout.addWidget(self.image_label, stretch=1)

    def on_load_model(self):
        filepath, _ = QFileDialog.getOpenFileName(self, "选择 ONNX 模型", "", "ONNX Files (*.onnx)")
        if filepath:
            try:
                self.model = ONNXModel(filepath)
                self.model_label.setText(f"当前模型: {filepath.split('/')[-1]}")
                self.load_img_btn.setEnabled(True)
            except Exception as e:
                QMessageBox.critical(self, "错误", f"模型加载失败: {str(e)}")

    def on_load_image(self):
        filepath, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg)")
        if filepath:
            if self.worker is not None and self.worker.isRunning():
                self.worker.stop()
            
            data_source = ImageSource(filepath)
            self.worker = InferenceWorker(data_source, self.model)
            self.worker.frame_ready.connect(self.update_image)
            self.worker.error_occurred.connect(self.show_error)
            self.worker.start()

    def update_image(self, rgb_image: np.ndarray, result):
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        q_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        # Scaled to fit label
        self.image_label.setPixmap(pixmap.scaled(self.image_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        
        # Update metrics
        self.fps_label.setText(f"耗时: {result.time * 1000:.2f} ms")
        self.count_label.setText(f"检测到目标数: {len(result.detections)}")

    def show_error(self, err_msg):
        QMessageBox.critical(self, "推断错误", err_msg)

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
        event.accept()
