from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from yolo_detect.app.tools.qt_bootstrap import bootstrap_qt_runtime

bootstrap_qt_runtime()

from PySide6.QtCore import QUrl, Qt
from PySide6.QtGui import QDesktopServices, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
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

APPLE_THEME_QSS = """
/* 1. 克制：基础浅色背景，极简呈现 */
QMainWindow, QWidget {
    background-color: #F5F5F7;
    color: #1D1D1F;
    font-family: -apple-system, "SF Pro Text", "Helvetica Neue", "Microsoft YaHei", Arial, sans-serif;
    font-size: 14px; /* 稍微调大一点点保证中文字体显示更饱满 */
}

/* 2. 层次：白色卡片、模糊阴影和圆角 */
QGroupBox {
    background-color: #FFFFFF;
    border: 1px solid #E5E5EA;
    border-radius: 12px; 
    margin-top: 40px;   /* 断开并大幅增加外顶距，给标题留出高达40px的专属纯净空间 */
    padding-top: 10px;  
    padding-bottom: 12px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 6px 8px; /* 用内边距把中文字体上下撑开，彻底杜绝切边 */
    left: 12px;
    top: 4px; /* 取消负数，变为正数向下顶，稳稳落在外距范围内 */
    font-size: 15px;
    font-weight: bold;
    color: #86868B;
    background-color: transparent;
}

/* 3. 基础按钮设计：圆角，灰底蓝字（默认操作级别） */
QPushButton {
    background-color: #E5E5EA; /* 默认次要操作使用沉静灰 */
    border: none;
    border-radius: 6px;
    padding: 7px 16px;
    color: #007AFF;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #D1D1D6;
}
QPushButton:pressed {
    background-color: #C7C7CC;
}
QPushButton:disabled {
    background-color: #F2F2F7;
    color: #aeaeb2;
}

/* 4. 色彩：重点突出的主操作按钮（开始 / 默认色变蓝） */
QPushButton#btn_start {
    background-color: #007AFF; 
    color: #FFFFFF;
}
QPushButton#btn_start:hover { background-color: #006ce6; }
QPushButton#btn_start:pressed { background-color: #005bb5; }
QPushButton#btn_start:disabled { background-color: #E5E5EA; color: #aeaeb2; }

QPushButton#btn_stop {
    background-color: #FF3B30; 
    color: #FFFFFF;
}
QPushButton#btn_stop:hover { background-color: #E0352A; }
QPushButton#btn_stop:pressed { background-color: #C02D24; }
QPushButton#btn_stop:disabled { background-color: #F2F2F7; color: #aeaeb2; }

/* 5. 留白：输入框轻盈微描边，内部留白 */
QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #FFFFFF;
    border: 1px solid #D1D1D6;
    border-radius: 6px;
    padding: 6px 10px; /* 加大内边距 */
    color: #1D1D1F;
    min-height: 22px; /* 加大最小高度 */
}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover,
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #007AFF;
    outline: none;
}

QTextEdit {
    background-color: #FFFFFF;
    border: 1px solid #E5E5EA;
    border-radius: 8px;
    color: #1D1D1F;
    padding: 12px; /* 加大内边距 */
    font-family: "SF Mono", Consolas, "Microsoft YaHei", monospace; /* 补充中文字体退坡 */
    font-size: 13px;
    line-height: 1.6; /* 加大行高 */
}

/* 状态栏：轻量化细线分隔 */
QStatusBar {
    background-color: #FFFFFF;
    color: #86868B;
    border-top: 1px solid #E5E5EA;
    font-weight: 500;
}

/* 右侧大视野预览区：保留极简灰底以凸显图像内容 */
QLabel#label_preview {
    background-color: #EBEBEF;
    border: 1px solid #D1D1D6;
    border-radius: 12px;
    color: #8E8E93;
    font-size: 16px;
    font-weight: 500;
}

/* 滚动条静音设计 */
QScrollBar:vertical {
    background: transparent;
    width: 6px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #D1D1D6;
    min-height: 20px;
    border-radius: 3px;
}
QScrollBar::handle:vertical:hover {
    background: #86868B;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    border: none;
}
"""

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("视觉检测模型部署软件v1.3")
        self.resize(1280, 820)
        
        # 尝试加载当前目录下的 logo.png 作为软件图标
        icon_path = Path(__file__).parent / "logo3.png"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
            
        self.setStyleSheet(APPLE_THEME_QSS)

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
        main_layout.setContentsMargins(24, 24, 24, 24)
        main_layout.setSpacing(24)

        left_panel = QVBoxLayout()
        left_panel.setAlignment(Qt.AlignmentFlag.AlignTop)
        left_panel.setSpacing(16)

        model_group = QGroupBox("模型管理")
        model_layout = QVBoxLayout()
        model_layout.setContentsMargins(16, 20, 16, 16)
        model_layout.setSpacing(12)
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
        # 增加高度以显示完整的信息
        self.text_model_info.setFixedHeight(120)

        model_layout.addWidget(self.btn_load_model)
        model_layout.addLayout(threshold_row)
        model_layout.addWidget(self.label_model)
        model_layout.addWidget(self.text_model_info)
        model_group.setLayout(model_layout)

        source_group = QGroupBox("数据源")
        source_layout = QFormLayout()
        source_layout.setContentsMargins(16, 20, 16, 16)
        source_layout.setSpacing(12)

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
        source_layout.addRow("当前", self.label_source)
        source_layout.addRow("相机", self.spin_camera)
        source_group.setLayout(source_layout)

        run_group = QGroupBox("推理执行")
        run_layout = QHBoxLayout()
        run_layout.setContentsMargins(16, 20, 16, 16)
        run_layout.setSpacing(12)
        
        self.btn_start = QPushButton("开始")
        self.btn_start.setObjectName("btn_start")
        self.btn_start.clicked.connect(self._on_start)
        
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("btn_stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop)
        self.check_auto_export = QCheckBox("自动导出图片+CSV")
        run_layout.addWidget(self.btn_start)
        run_layout.addWidget(self.btn_stop)
        run_layout.addWidget(self.check_auto_export)
        run_group.setLayout(run_layout)

        stats_group = QGroupBox("性能统计")
        stats_layout = QVBoxLayout()
        stats_layout.setContentsMargins(16, 20, 16, 16)
        stats_layout.setSpacing(8)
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

        export_group = QGroupBox("结果导出")
        export_layout = QHBoxLayout()
        export_layout.setContentsMargins(16, 20, 16, 16)
        export_layout.setSpacing(12)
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
        # 移除固定的宽度，交给 ScrollArea
        
        # 引入滚动区域，杜绝屏幕尺寸较小或最大化复原时左侧内容溢出被截断
        left_scroll = QScrollArea()
        left_scroll.setWidget(left_widget)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(410)  # 留出滚动条呼吸空间
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        right_panel = QVBoxLayout()
        right_panel.setContentsMargins(0, 0, 0, 0)
        right_panel.setSpacing(20)
        
        self.label_preview = QLabel("等待预测输入...")
        self.label_preview.setObjectName("label_preview")
        self.label_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # 解除 QLabel 跟随 QPixmap 强行撑开导致不能缩小的 BUG
        self.label_preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.label_preview.setMinimumSize(400, 300)
        
        self.text_detections = QTextEdit()
        self.text_detections.setReadOnly(True)
        self.text_detections.setFixedHeight(200)

        right_panel.addWidget(self.label_preview, stretch=1)
        right_panel.addWidget(self.text_detections)

        right_widget = QWidget()
        right_widget.setLayout(right_panel)

        main_layout.addWidget(left_scroll)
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
        
        # 缓存当前原比例大图，防止因拖动窗口被低配缩小图二次模糊
        self._current_preview_pixmap = pixmap
        self._update_preview()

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

    def _update_preview(self) -> None:
        if hasattr(self, '_current_preview_pixmap') and not self._current_preview_pixmap.isNull():
            scaled = self._current_preview_pixmap.scaled(
                self.label_preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.label_preview.setPixmap(scaled)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        # 用原图重新测算大小，避免“小图拉大变马赛克”和“无限循环 BUG”
        self._update_preview()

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
