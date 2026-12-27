"""便携版的配置目录与启动日志。"""

from __future__ import annotations

import io
import os
import sys
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TextIO


class _TeeTextIO(io.TextIOBase):
    """Write text to both the portable log file and an attached console stream."""

    def __init__(self, log_file: TextIO, console_stream: TextIO | None) -> None:
        self._log_file = log_file
        self._console_stream = console_stream

    def write(self, text: str) -> int:
        if not text:
            return 0
        self._log_file.write(text)
        self._log_file.flush()
        if self._console_stream is not None:
            try:
                self._console_stream.write(text)
                self._console_stream.flush()
            except OSError:
                pass
        return len(text)

    def flush(self) -> None:
        self._log_file.flush()
        if self._console_stream is not None:
            try:
                self._console_stream.flush()
            except OSError:
                pass


def _is_writable_dir(path: Path) -> bool:
    """Verify actual write capability without relying on os.access."""
    probe = path / f".yolo-studio-write-probe-{os.getpid()}"
    try:
        probe.write_text("", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _writable_data_dir(bundle_root: Path) -> Path:
    """Store state inside the extracted bundle when writable, else per-user data dir."""
    if _is_writable_dir(bundle_root):
        return bundle_root
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        target = base / "YOLO-Studio"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        target = base / "yolo-studio"
    target.mkdir(parents=True, exist_ok=True)
    return target


def configure_portable_runtime(bundle_root: Path) -> Path:
    """配置便携包中的资源路径，返回用于保存配置与日志的目录。"""
    data_root = _writable_data_dir(bundle_root)
    config_dir = data_root / "config"
    os.environ["YOLO_STUDIO_HOME"] = str(bundle_root)
    os.environ["YOLO_STUDIO_CONFIG_DIR"] = str(config_dir)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    os.environ["MPLCONFIGDIR"] = str(config_dir / "matplotlib")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    fonts_dir = bundle_root / "runtime" / "fonts"
    if fonts_dir.is_dir():
        os.environ.setdefault("YOLO_STUDIO_FONTS_DIR", str(fonts_dir))
    return data_root


def run_with_launch_log(data_root: Path, start_desktop: Callable[[], None]) -> None:
    """从便携版数据目录启动桌面端并记录启动输出。"""
    os.chdir(data_root)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    with (data_root / "launch.log").open("a", encoding="utf-8", buffering=1) as log:
        sys.stdout = _TeeTextIO(log, orig_stdout)
        sys.stderr = _TeeTextIO(log, orig_stderr)
        print(f"\n[{datetime.now().isoformat(timespec='seconds')}] YOLO Studio ({sys.platform})")
        try:
            start_desktop()
        except Exception:
            traceback.print_exc()
            raise SystemExit(1) from None
        finally:
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr
