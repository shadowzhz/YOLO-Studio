"""PySide6 界面通用辅助组件、事件过滤器与日志转发流。"""

from __future__ import annotations

import re
import sys

from PySide6.QtCore import QEvent, QObject, QTranslator
from PySide6.QtWidgets import QComboBox

from app.capture import discover_camera_devices


def populate_camera_combo(combo: QComboBox) -> None:
    """用系统可用摄像头设备填充下拉框。"""
    combo.clear()
    for label, idx in discover_camera_devices():
        combo.addItem(label, idx)


def parse_camera_source(combo: QComboBox) -> int | str:
    """从摄像头下拉框中解析设备序号或自定义视频流地址。"""
    idx = combo.currentIndex()
    if idx >= 0 and combo.itemText(idx) == combo.currentText():
        cam_data = combo.itemData(idx)
        if cam_data is not None and str(cam_data) != "":
            return cam_data
    cam_text = combo.currentText().strip()
    match = re.search(r"摄像头\s*(\d+)", cam_text)
    if match:
        return int(match.group(1))
    if cam_text.isdigit():
        return int(cam_text)
    return cam_text or 0


class FileDialogTranslator(QTranslator):
    """补齐 Qt 中文文件选择对话框中缺失的英文标签翻译。"""

    _strings = {
        "&Look in:": "查找范围(&L)：",
        "Files of &type:": "文件类型(&T)：",
    }

    def translate(self, context, sourceText, disambiguation=None, n=-1):
        if context == "QFileDialog" and sourceText in self._strings:
            return self._strings[sourceText]
        return super().translate(context, sourceText, disambiguation, n)


class PreventWheelSwitchFilter(QObject):
    """全局滚轮事件过滤器：禁止未展开的下拉框因鼠标滚轮误切选项。"""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel and isinstance(obj, QComboBox):
            view = obj.view()
            if view is None or not view.isVisible():
                event.ignore()
                return True
        return super().eventFilter(obj, event)


class TrainingLogStream:
    """将 Ultralytics 标准输出/日志流按行转发到界面日志控件。"""

    ansi_pattern = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

    def __init__(self, callback) -> None:
        self._callback = callback
        self._buffer = ""

    def isatty(self) -> bool:
        return False

    def write(self, text: str) -> int:
        if not text:
            return 0
        if sys.__stdout__ is not None:
            sys.__stdout__.write(text)
            sys.__stdout__.flush()
        self._buffer += self.ansi_pattern.sub("", text)
        lines = self._buffer.split("\n")
        self._buffer = lines.pop()
        for line in lines:
            line = line.rsplit("\r", 1)[-1].strip()
            if line:
                self._callback(line)
        return len(text)

    def flush(self) -> None:
        line = self._buffer.rsplit("\r", 1)[-1].strip()
        if line:
            self._callback(line)
        self._buffer = ""
