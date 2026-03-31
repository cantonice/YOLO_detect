# Windows 运行说明

## 1. 环境准备
- Windows 10/11
- Python 3.10+
- 建议使用 Conda 或 venv

## 2. 安装依赖
在项目根目录执行：

```powershell
pip install -r requirements.txt
```

## 3. 启动软件
在项目根目录执行：

```powershell
python -m yolo_detect.app.main
```

## 4. 功能流程
1. 点击“加载 ONNX 模型”
2. 选择数据源类型（image / folder / video / camera）
3. 点击“开始”执行推理
4. 在右侧查看检测框、标签和置信度
5. 使用“导出当前帧”或“自动导出图片+CSV”导出结果

## 5. 数据落盘位置
程序运行时会自动在用户目录生成：
- `~/.yolo_detect/config.json`（UI配置）
- `~/.yolo_detect/runtime.db`（SQLite会话与帧记录）
- `~/.yolo_detect/exports/`（导出图片与CSV）
- `~/.yolo_detect/logs/app.log`（日志）

## 6. 已支持的数据源
- 单张图片
- 图片文件夹
- 视频文件
- 本机摄像头

## 7. 说明
- UI 推理在后台线程运行，界面不会阻塞。
- 模型后处理已包含置信度筛选和 NMS。
- 若模型输出格式与常见 YOLO ONNX 差异较大，可在 `yolo_detect/app/inference/onnx_model.py` 内调整解码逻辑。

## 8. 打包 EXE（PyInstaller）
在项目根目录执行：

```powershell
python -m pip install -r requirements-build.txt
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows.ps1 -AppName YOLODetect -Clean
```

构建输出目录：
- `dist/YOLODetect/`

可执行文件：
- `dist/YOLODetect/YOLODetect.exe`

## 9. 分发建议
- 直接分发整个 `dist/YOLODetect/` 目录，不要只拷贝 exe 单文件。
- 初次在目标机器运行时，建议放在英文路径下，避免路径编码问题。
- 若目标机器缺少运行库，请安装最新 Visual C++ Redistributable (x64)。
