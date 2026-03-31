from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from yolo_detect.app.tools.qt_bootstrap import bootstrap_qt_runtime

bootstrap_qt_runtime()

from PySide6.QtCore import QUrl, Qt
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolo_detect.app.core.engine import InferenceWorker, WorkerSummary
from yolo_detect.app.data.repository import AppRepository
from yolo_detect.app.data.structures import FrameData, InferenceResult
from yolo_detect.app.data_source.factory import build_data_source
from yolo_detect.app.inference.onnx_model import ONNXModel
from yolo_detect.app.tools.exporter import ExportManager
from yolo_detect.app.tools.logger import build_logger


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("视觉检测模型部署软件")
        self.resize(1280, 820)

        self.app_data_dir = Path.home() / ".yolo_detect"
        self.repository = AppRepository(self.app_data_dir)
        self.logger = build_logger(self.app_data_dir / "logs")
        self.exporter = ExportManager(self.app_data_dir / "exports")

        self.model: ONNXModel | None = None
        self.model_path: str = ""
        self.worker: InferenceWorker | None = None
        self.current_session_id: int | None = None

        self.latest_frame_data: FrameData | None = None
        self.latest_result: InferenceResult | None = None
        self.latest_rendered_bgr: np.ndarray | None = None

        self._build_ui()
        self._load_config()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QHBoxLayout(root)

        left_panel = QVBoxLayout()
        left_panel.setAlignment(Qt.AlignmentFlag.AlignTop)
        left_panel.setSpacing(10)

        model_group = QGroupBox("1. 模型管理")
        model_layout = QVBoxLayout()
        self.btn_load_model = QPushButton("加载 ONNX 模型")
        self.btn_load_model.clicked.connect(self._on_load_model)

        threshold_row = QHBoxLayout()
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.01, 1.0)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.25)
        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.01, 0.95)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setValue(0.45)
        threshold_row.addWidget(QLabel("置信度"))
        threshold_row.addWidget(self.spin_conf)
        threshold_row.addWidget(QLabel("NMS IoU"))
        threshold_row.addWidget(self.spin_iou)

        self.label_model = QLabel("当前模型: 未加载")
        self.label_model.setWordWrap(True)
        self.text_model_info = QTextEdit()
        self.text_model_info.setReadOnly(True)
        self.text_model_info.setFixedHeight(120)

        model_layout.addWidget(self.btn_load_model)
        model_layout.addLayout(threshold_row)
        model_layout.addWidget(self.label_model)
        model_layout.addWidget(self.text_model_info)
        model_group.setLayout(model_layout)

        source_group = QGroupBox("2. 数据源")
        source_layout = QFormLayout()

        self.combo_source_type = QComboBox()
        self.combo_source_type.addItems(["image", "folder", "video", "camera"])
        self.combo_source_type.currentTextChanged.connect(self._on_source_type_changed)

        self.btn_choose_source = QPushButton("选择输入源")
        self.btn_choose_source.clicked.connect(self._on_choose_source)
        self.label_source = QLabel("当前输入: 未选择")
        self.label_source.setWordWrap(True)

        self.spin_camera = QSpinBox()
        self.spin_camera.setRange(0, 16)
        self.spin_camera.setValue(0)
        self.spin_camera.valueChanged.connect(self._on_camera_changed)

        source_layout.addRow("类型", self.combo_source_type)
        source_layout.addRow("路径", self.btn_choose_source)
        source_layout.addRow("当前输入", self.label_source)
        source_layout.addRow("相机索引", self.spin_camera)
        source_group.setLayout(source_layout)

        run_group = QGroupBox("3. 推理执行")
        run_layout = QHBoxLayout()
        self.btn_start = QPushButton("开始")
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop)
        self.check_auto_export = QCheckBox("自动导出图片+CSV")
        run_layout.addWidget(self.btn_start)
        run_layout.addWidget(self.btn_stop)
        run_layout.addWidget(self.check_auto_export)
        run_group.setLayout(run_layout)

        stats_group = QGroupBox("4. 性能统计")
        stats_layout = QVBoxLayout()
        self.label_last_infer = QLabel("单帧推理: - ms")
        self.label_avg_infer = QLabel("平均推理: - ms")
        self.label_avg_fps = QLabel("平均 FPS: -")
        self.label_total_frames = QLabel("累计帧数: 0")
        self.label_last_det = QLabel("当前目标数: 0")
        stats_layout.addWidget(self.label_last_infer)
        stats_layout.addWidget(self.label_avg_infer)
        stats_layout.addWidget(self.label_avg_fps)
        stats_layout.addWidget(self.label_total_frames)
        stats_layout.addWidget(self.label_last_det)
        stats_group.setLayout(stats_layout)

        export_group = QGroupBox("5. 结果导出")
        export_layout = QHBoxLayout()
        self.btn_export_frame = QPushButton("导出当前帧")
        self.btn_export_frame.clicked.connect(self._on_export_current)
        self.btn_export_frame.setEnabled(False)
        self.btn_open_export_dir = QPushButton("打开导出目录")
        self.btn_open_export_dir.clicked.connect(self._on_open_export_dir)
        export_layout.addWidget(self.btn_export_frame)
        export_layout.addWidget(self.btn_open_export_dir)
        export_group.setLayout(export_layout)

        left_panel.addWidget(model_group)
        left_panel.addWidget(source_group)
        left_panel.addWidget(run_group)
        left_panel.addWidget(stats_group)
        left_panel.addWidget(export_group)

        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_widget.setFixedWidth(470)

        right_panel = QVBoxLayout()
        self.label_preview = QLabel("检测结果预览")
        self.label_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_preview.setStyleSheet("background: #1f1f1f; color: #f5f5f5; font-size: 16px;")
        self.text_detections = QTextEdit()
        self.text_detections.setReadOnly(True)
        self.text_detections.setFixedHeight(220)

        right_panel.addWidget(self.label_preview, stretch=1)
        right_panel.addWidget(self.text_detections)

        right_widget = QWidget()
        right_widget.setLayout(right_panel)

        main_layout.addWidget(left_widget)
        main_layout.addWidget(right_widget, stretch=1)

        self.statusBar().showMessage("就绪")

    def _save_config(self) -> None:
        payload = {
            "model_path": self.model_path,
            "source_type": self.combo_source_type.currentText(),
            "source_path": self.label_source.text().replace("当前输入: ", ""),
            "camera_index": self.spin_camera.value(),
            "confidence": self.spin_conf.value(),
            "iou": self.spin_iou.value(),
            "auto_export": self.check_auto_export.isChecked(),
        }
        self.repository.save_config(payload)

    def _load_config(self) -> None:
        config = self.repository.load_config()

        source_type = str(config.get("source_type", "image"))
        index = self.combo_source_type.findText(source_type)
        if index >= 0:
            self.combo_source_type.setCurrentIndex(index)

        self.spin_camera.setValue(int(config.get("camera_index", 0)))
        self.spin_conf.setValue(float(config.get("confidence", 0.25)))
        self.spin_iou.setValue(float(config.get("iou", 0.45)))
        self.check_auto_export.setChecked(bool(config.get("auto_export", False)))

        source_path = str(config.get("source_path", ""))
        if source_path:
            self.label_source.setText(f"当前输入: {source_path}")

        latest = self.repository.get_latest_session()
        if latest is not None:
            self.statusBar().showMessage(
                f"上次运行: 帧数 {latest.total_frames}, 平均 {latest.avg_inference_ms:.2f} ms, FPS {latest.avg_fps:.2f}"
            )

    def _on_source_type_changed(self) -> None:
        source_type = self.combo_source_type.currentText()
        is_camera = source_type == "camera"
        self.spin_camera.setEnabled(is_camera)
        self.btn_choose_source.setEnabled(not is_camera)

        if is_camera:
            self.label_source.setText(f"当前输入: camera:{self.spin_camera.value()}")

        self._save_config()

    def _on_camera_changed(self) -> None:
        if self.combo_source_type.currentText() == "camera":
            self.label_source.setText(f"当前输入: camera:{self.spin_camera.value()}")
            self._save_config()

    def _on_load_model(self) -> None:
        model_path, _ = QFileDialog.getOpenFileName(self, "选择 ONNX 模型", "", "ONNX (*.onnx)")
        if not model_path:
            return

        try:
            model = ONNXModel(
                model_path=model_path,
                confidence_threshold=self.spin_conf.value(),
                iou_threshold=self.spin_iou.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "模型加载失败", str(exc))
            self.logger.exception("Load model failed: %s", exc)
            return

        self.model = model
        self.model_path = model_path

        info = model.get_model_info()
        class_count = len(info.class_names)
        info_text = (
            f"Input: {info.input_name} {info.input_shape}\n"
            f"Outputs: {', '.join(info.output_names)}\n"
            f"Providers: {', '.join(info.providers)}\n"
            f"Classes: {class_count if class_count else 'Unknown'}"
        )

        self.label_model.setText(f"当前模型: {Path(model_path).name}")
        self.text_model_info.setText(info_text)
        self.statusBar().showMessage("模型加载完成")
        self._save_config()

    def _on_choose_source(self) -> None:
        source_type = self.combo_source_type.currentText()
        selected = ""

        if source_type == "image":
            selected, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.jpg *.jpeg *.png *.bmp *.webp)")
        elif source_type == "folder":
            selected = QFileDialog.getExistingDirectory(self, "选择图片文件夹", "")
        elif source_type == "video":
            selected, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Video (*.mp4 *.avi *.mov *.mkv *.wmv)")

        if not selected:
            return

        self.label_source.setText(f"当前输入: {selected}")
        self._save_config()

    def _resolve_source_path(self) -> str:
        if self.combo_source_type.currentText() == "camera":
            return f"camera:{self.spin_camera.value()}"

        text = self.label_source.text().replace("当前输入: ", "").strip()
        if not text or text == "未选择":
            return ""
        return text

    def _set_running_state(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_load_model.setEnabled(not running)
        self.btn_choose_source.setEnabled(not running and self.combo_source_type.currentText() != "camera")
        self.combo_source_type.setEnabled(not running)
        self.spin_camera.setEnabled(not running and self.combo_source_type.currentText() == "camera")
        self.spin_conf.setEnabled(not running)
        self.spin_iou.setEnabled(not running)

    def _on_start(self) -> None:
        if self.model is None:
            QMessageBox.warning(self, "提示", "请先加载 ONNX 模型")
            return

        source_type = self.combo_source_type.currentText()
        source_path = self._resolve_source_path()
        if source_type != "camera" and not source_path:
            QMessageBox.warning(self, "提示", "请先选择输入源")
            return

        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()

        try:
            data_source = build_data_source(
                source_type=source_type,
                source_path=source_path,
                camera_index=self.spin_camera.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "输入源错误", str(exc))
            self.logger.exception("Build data source failed: %s", exc)
            return

        self.current_session_id = self.repository.create_session(
            started_at=datetime.now().isoformat(timespec="seconds"),
            model_path=self.model_path,
            source_type=source_type,
            source_path=source_path,
        )

        self.worker = InferenceWorker(
            data_source=data_source,
            model=self.model,
            repository=self.repository,
            session_id=self.current_session_id,
            exporter=self.exporter,
            auto_export=self.check_auto_export.isChecked(),
            logger=self.logger,
        )
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.stats_ready.connect(self._on_stats_ready)
        self.worker.processing_finished.connect(self._on_finished)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.start()

        self.latest_frame_data = None
        self.latest_result = None
        self.latest_rendered_bgr = None
        self.btn_export_frame.setEnabled(False)
        self._set_running_state(True)

        self.statusBar().showMessage("推理运行中")
        self._save_config()

    def _on_stop(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()

    def _on_frame_ready(
        self,
        frame_data: FrameData,
        result: InferenceResult,
        rendered_rgb: np.ndarray,
        rendered_bgr: np.ndarray,
    ) -> None:
        self.latest_frame_data = frame_data
        self.latest_result = result
        self.latest_rendered_bgr = rendered_bgr
        self.btn_export_frame.setEnabled(True)

        h, w, ch = rendered_rgb.shape
        image = QImage(rendered_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image)
        self.label_preview.setPixmap(
            pixmap.scaled(
                self.label_preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

        if result.detections:
            lines = [
                f"[{idx + 1}] {det.class_name}({det.class_id}) score={det.score:.3f} bbox={det.bbox}"
                for idx, det in enumerate(result.detections)
            ]
            self.text_detections.setText("\n".join(lines))
        else:
            self.text_detections.setText("当前帧未检测到目标")

    def _on_stats_ready(self, stats: dict[str, float | int]) -> None:
        self.label_last_infer.setText(f"单帧推理: {stats['last_inference_ms']:.2f} ms")
        self.label_avg_infer.setText(f"平均推理: {stats['avg_inference_ms']:.2f} ms")
        self.label_avg_fps.setText(f"平均 FPS: {stats['avg_fps']:.2f}")
        self.label_total_frames.setText(f"累计帧数: {int(stats['total_frames'])}")
        self.label_last_det.setText(f"当前目标数: {int(stats['last_detection_count'])}")

    def _on_finished(self, summary: WorkerSummary) -> None:
        if self.current_session_id is not None:
            self.repository.finish_session(
                session_id=self.current_session_id,
                ended_at=datetime.now().isoformat(timespec="seconds"),
                total_frames=summary.total_frames,
                avg_inference_ms=summary.avg_inference_ms,
                avg_fps=summary.avg_fps,
            )
        self.current_session_id = None

        self._set_running_state(False)
        self.statusBar().showMessage(
            f"运行结束: 帧数 {summary.total_frames}, 平均 {summary.avg_inference_ms:.2f} ms, FPS {summary.avg_fps:.2f}"
        )

    def _on_error(self, message: str) -> None:
        QMessageBox.critical(self, "推理错误", message)
        self._set_running_state(False)
        self.statusBar().showMessage("运行失败")

    def _on_export_current(self) -> None:
        if self.latest_frame_data is None or self.latest_result is None or self.latest_rendered_bgr is None:
            QMessageBox.warning(self, "提示", "当前没有可导出的结果")
            return

        image_path, csv_path = self.exporter.export_frame(
            frame_data=self.latest_frame_data,
            result=self.latest_result,
            rendered_bgr=self.latest_rendered_bgr,
        )

        self.statusBar().showMessage(f"已导出: {image_path}")
        QMessageBox.information(self, "导出成功", f"图片: {image_path}\nCSV: {csv_path}")

    def _on_open_export_dir(self) -> None:
        export_root = self.exporter.output_root
        export_root.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(export_root)))

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self.latest_frame_data is not None and self.label_preview.pixmap() is not None:
            self.label_preview.setPixmap(
                self.label_preview.pixmap().scaled(
                    self.label_preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()

        self._save_config()
        event.accept()


def launch() -> int:
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()
