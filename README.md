# YOLO Detect Deploy 🚀

![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey.svg)
![Framework](https://img.shields.io/badge/UI-PySide6-brightgreen.svg)

一个开箱即用、基于 PySide6 (Qt) 与 ONNX Runtime 的 YOLO 目标检测 Windows 桌面部署工具。

## ✨ 特性 (Features)

- 🍎 **Apple 风格极简 UI**：采用克制、留白的现代设计美学。
- ⚡ **无缝兼容**：完美支持 YOLOv5 ~ YOLOv8 等系列 ONNX 模型，并自动解析元数据配置（无需手动对齐类别）。
- 🎥 **全场景多数据源接入**：
  - 单张图片 / 本地测试图
  - 批量图片文件夹测试
  - 视频文件动态推理
  - USB 实体摄像头 / 笔记本自带相机实时推理
- 🧵 **高效异步引擎**：UI 线程与推理 QThread 完全分离，永不卡顿界面。
- 📊 **性能监控**：实时呈现 FPS、单帧耗时、累计帧数及对象计数。
- 💾 **自动持久化**：一键导出检测后叠加画面的预览图与附带框坐标、置信度的 CSV 表格；支持自动生成 SQLite 运行时会话记录。

---

## 🛠️ 安装与运行 (Installation)

### 1. 克隆代码

```bash
git clone https://github.com/your-username/yolo-detect.git
cd yolo-detect
```

### 2. 创建并激活虚拟环境 (推荐使用 Conda)

```bash
conda create -n YOLO_detect python=3.10
conda activate YOLO_detect
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 运行主程序

```bash
python -m yolo_detect.app.main
```

---

## 📦 打包为 EXE (Build Executable)

为了方便分发给没有 Python 环境的用户使用，可以通过自带的构建脚本一键转化为独立的 `.exe` 可执行文件。

1. **安装构建依赖**：
    ```bash
    pip install -r requirements-build.txt
    ```

2. **执行 PowerShell 构建脚本**：
    ```powershell
    .\scripts\build_windows.ps1 -AppName YOLODetect -Clean
    ```

3. **获取产物**：
    打包成功后，直接将 `dist/YOLODetect` 整个文件夹发给目标电脑运行即可。

---

## 📌 快速上手 (Quick Start)

1. 点击 **"加载 ONNX 模型"** 选择你的 `.onnx` 权重文件。
2. 调整你期望的 **"置信度 (Confidence)"** 和 **"NMS IoU"**。
3. 在 **"数据源"** 下拉框中，选择你想要识别的输入类型。
4. 点击 **"开始"** 进入预测流程。

---

## 📂 落盘目录

程序默认的各种配置及产出会保存在用户目录下的隐藏文件夹中：
`C:\Users\<Your_Name>\.yolo_detect\`
- `/config.json`: 本地选项保留凭证
- `/runtime.db`: SQL 历史检测会话库
- `/exports/`: 检测出来的图片及 CSV 日志
- `/logs/`: 运行期报错记录

## 📄 License

This project is licensed under the MIT License.