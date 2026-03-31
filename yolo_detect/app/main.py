from __future__ import annotations

from yolo_detect.app.tools.qt_bootstrap import bootstrap_qt_runtime


def main() -> int:
    bootstrap_qt_runtime()
    from yolo_detect.app.ui.main_window import launch

    return launch()


if __name__ == "__main__":
    raise SystemExit(main())
