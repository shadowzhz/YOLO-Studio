"""PySide6 桌面应用启动入口与兼容导出。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    from PySide6.QtCore import QLibraryInfo
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication
except ImportError as exc:  # pragma: no cover - depends on local desktop runtime
    raise RuntimeError("Install the desktop extra: python -m pip install PySide6") from exc

from app.config import ASSETS_DIR, IMAGE_SUFFIXES, is_frozen_runtime
from app.ui_annotation_page import AnnotationPage
from app.ui_canvas import ImageCanvas
from app.ui_capture_dialog import CaptureDialog
from app.ui_helpers import FileDialogTranslator, PreventWheelSwitchFilter, TrainingLogStream
from app.ui_main_window import MainWindow
from app.ui_settings_pages import AboutPage, SettingsPage, ShortcutSettingsPage
from app.ui_training_page import TrainingPage
from app.ui_validation_page import ValidationPage

__all__ = [
    "ASSETS_DIR",
    "IMAGE_SUFFIXES",
    "AboutPage",
    "AnnotationPage",
    "CaptureDialog",
    "FileDialogTranslator",
    "ImageCanvas",
    "MainWindow",
    "PreventWheelSwitchFilter",
    "SettingsPage",
    "ShortcutSettingsPage",
    "TrainingLogStream",
    "TrainingPage",
    "ValidationPage",
    "main",
]


def _relaunch_with_cuda_runtime() -> None:
    """当设置了 ``YOLO_STUDIO_PYTHON`` 时，使用指定解释器重启桌面端。"""
    if is_frozen_runtime():
        return
    configured = os.environ.get("YOLO_STUDIO_PYTHON", "").strip()
    if not configured or os.environ.get("YOLO_CUDA_RELAUNCHED") == "1":
        return
    target = Path(configured).expanduser()
    if not target.is_file():
        return
    try:
        if Path(sys.executable).resolve() == target.resolve():
            return
    except OSError:
        return
    os.environ["YOLO_CUDA_RELAUNCHED"] = "1"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent.parent / "data"))
    os.execv(str(target), [str(target), "-m", "app.qt_app", *sys.argv[1:]])


def _register_bundled_fonts() -> None:
    """注册随包分发的中文字体，确保精简 Linux 桌面环境显示清晰。"""
    candidates: list[Path] = []
    env_fonts = os.environ.get("YOLO_STUDIO_FONTS_DIR", "").strip()
    if env_fonts:
        candidates.append(Path(env_fonts).expanduser())
    bundle_root = Path(__file__).resolve().parent.parent
    if bundle_root.name == "app":
        candidates.append(bundle_root.parent / "runtime" / "fonts")
    candidates.append(ASSETS_DIR / "fonts")
    seen: set[Path] = set()
    for folder in candidates:
        try:
            resolved = folder.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        for font_file in sorted(resolved.iterdir()):
            if font_file.is_file() and font_file.suffix.lower() in {".ttf", ".ttc", ".otf"}:
                QFontDatabase.addApplicationFont(str(font_file))


def main() -> None:
    """初始化 Qt 应用、字体、中文翻译与主窗口并进入事件循环。"""
    if is_frozen_runtime():
        os.chdir(Path(sys.executable).resolve().parent)
    _relaunch_with_cuda_runtime()
    app = QApplication([])
    _register_bundled_fonts()
    # Qt 内置文件对话框在 C.UTF-8 等精简环境下仍需显式加载中文翻译文件。
    translator = FileDialogTranslator(app)
    translations_dir = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    translator.load("qtbase_zh_CN", translations_dir)
    app.installTranslator(translator)
    app._qt_translator = translator
    wheel_filter = PreventWheelSwitchFilter(app)
    app.installEventFilter(wheel_filter)
    font = QFont()
    font.setFamilies(["Segoe UI", "PingFang SC", "Microsoft YaHei UI", "WenQuanYi Micro Hei", "sans-serif"])
    font.setPointSize(9)
    app.setFont(font)
    window = MainWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
