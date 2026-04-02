from __future__ import annotations

import os
import sys
from pathlib import Path

_DLL_HANDLES: list[object] = []


def bootstrap_qt_runtime() -> None:
    if sys.platform != "win32":
        return

    # If running inside a PyInstaller frozen bundle, do not modify paths manually
    if getattr(sys, "frozen", False):
        return

    try:
        import PySide6  # type: ignore
    except Exception:
        return

    package_dir = Path(PySide6.__file__).resolve().parent
    site_packages_dir = package_dir.parent
    qt_bin_dir = package_dir / "Qt" / "bin"
    env_root = Path(sys.executable).resolve().parent.parent

    shiboken_dir: Path | None = None
    try:
        import shiboken6  # type: ignore

        shiboken_dir = Path(shiboken6.__file__).resolve().parent
    except Exception:
        shiboken_dir = None

    candidates = [
        package_dir,
        site_packages_dir,
        qt_bin_dir,
        package_dir / "plugins",  # pip/wheel 标准结构
        package_dir / "Qt" / "plugins",  # conda-forge 结构
        env_root,
        env_root / "DLLs",
        env_root / "Library" / "bin",
        env_root / "Scripts",
    ]
    if shiboken_dir is not None:
        candidates.insert(1, shiboken_dir)
    
    # 显式设置 QT_PLUGIN_PATH（某些环境中必要）
    plugins_path = package_dir / "plugins"
    if not plugins_path.exists():
        plugins_path = package_dir / "Qt" / "plugins"
    if plugins_path.exists():
        os.environ["QT_PLUGIN_PATH"] = str(plugins_path)
    for candidate in candidates:
        if not candidate.exists():
            continue
        path_text = str(candidate)
        try:
            handle = os.add_dll_directory(path_text)
            _DLL_HANDLES.append(handle)
        except (AttributeError, FileNotFoundError, OSError):
            pass

        path_value = os.environ.get("PATH", "")
        if path_text.lower() not in path_value.lower():
            os.environ["PATH"] = f"{path_text};{path_value}" if path_value else path_text
