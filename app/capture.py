"""摄像头设备发现与后台视频帧采集。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from threading import Event, Lock, Thread
from uuid import uuid4


def discover_camera_devices() -> list[tuple[str, int]]:
    """枚举当前系统可用摄像头设备，返回 ``(显示名称, 设备序号)`` 列表。"""
    valid_cameras: list[tuple[str, int]] = []
    sys_video = Path("/sys/class/video4linux")
    if sys_video.exists():
        for entry in sorted(sys_video.glob("video*"), key=lambda x: int(x.name[5:]) if x.name[5:].isdigit() else 999):
            num_str = entry.name[5:]
            if not num_str.isdigit():
                continue
            dev_idx = int(num_str)
            idx_file = entry / "index"
            name_file = entry / "name"
            if idx_file.exists() and idx_file.read_text(encoding="utf-8").strip() not in {"", "0"}:
                continue
            hw_name = name_file.read_text(encoding="utf-8").strip() if name_file.exists() else ""
            hw_name = hw_name.split(":")[0].strip()
            label = f"摄像头 {dev_idx} ({hw_name})" if hw_name else f"摄像头 {dev_idx}"
            valid_cameras.append((label, dev_idx))
    else:
        try:
            from PySide6.QtMultimedia import QMediaDevices

            for dev_idx, device in enumerate(QMediaDevices.videoInputs()):
                desc = device.description().strip()
                label = f"摄像头 {dev_idx} ({desc})" if desc else f"摄像头 {dev_idx}"
                valid_cameras.append((label, dev_idx))
        except (ImportError, RuntimeError, OSError):
            pass
    if not valid_cameras:
        valid_cameras = [("摄像头 0 (默认主摄)", 0), ("摄像头 1 (外接设备)", 1)]
    return valid_cameras


class CameraCapture:
    """在后台守护线程中持续读取摄像头画面，避免阻塞界面线程。"""

    def __init__(self, source: int | str) -> None:
        self.source = source
        self._stop = Event()
        self._lock = Lock()
        self._frame = None
        self._status = "正在连接摄像头…"
        self._thread = Thread(target=self._run, daemon=True, name="camera-capture")

    def start(self) -> None:
        """启动后台采集线程。"""
        self._thread.start()

    def stop(self) -> None:
        """通知后台采集线程停止。"""
        self._stop.set()

    def snapshot(self) -> tuple[object, str]:
        """线程安全地获取最新一帧拷贝与当前状态描述。"""
        with self._lock:
            return (self._frame.copy() if self._frame is not None else None, self._status)

    def _run(self) -> None:
        cap = None
        try:
            import cv2

            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                raise RuntimeError("无法打开摄像头，请检查设备编号、权限或是否被其他程序占用。")
            failures = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= 30:
                        raise RuntimeError("无法读取摄像头画面，请检查设备连接。")
                    self._stop.wait(0.05)  # 单位: s
                    continue
                failures = 0
                with self._lock:
                    self._frame = frame
                    self._status = "摄像头已连接"
        except (ImportError, RuntimeError, OSError) as exc:
            with self._lock:
                self._frame = None
                self._status = f"采集失败：{exc}"
        finally:
            if cap is not None:
                cap.release()


def save_frame(frame, directory: Path) -> Path:
    """将单帧图像编码为 JPEG 并保存，确保不覆盖已有文件。"""
    import cv2

    success, encoded = cv2.imencode(".jpg", frame)
    if not success:
        raise OSError("图片编码失败")
    directory.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        name = f"capture_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}.jpg"
        path = directory / name
        try:
            with path.open("xb") as output:
                output.write(encoded.tobytes())
            return path
        except FileExistsError:
            continue
    raise OSError("无法生成唯一的图片文件名")
