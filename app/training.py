"""Ultralytics YOLO 训练封装与指标提取。"""

from __future__ import annotations

import gc
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event
from typing import Any

from app.config import DEFAULT_TRAIN_PROJECT, configure_yolo_config_dir, resolve_model_path

configure_yolo_config_dir()


@dataclass
class TrainingConfig:
    """YOLO 模型训练配置参数。"""

    model: str = "yolo11n.pt"
    data: str = "data.yaml"
    epochs: int = 100
    imgsz: int = 640
    batch: int | float = -1
    patience: int = 30
    device: str = "cpu"
    workers: int = 0
    project: str = DEFAULT_TRAIN_PROJECT
    name: str = "experiment"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EpochMetrics:
    """单个训练轮次的验证精度与训练损失快照。"""

    epoch: int
    map50_box: float | None
    map50_mask: float | None
    train_loss: float | None


class TrainingStopped(RuntimeError):
    """用户主动请求中断训练时抛出。"""


def detect_training_device() -> str:
    """探测可用 CUDA 设备，不可用时回退至 ``cpu``。"""
    try:
        import torch
    except ImportError:
        return "cpu"
    return "0" if torch.cuda.is_available() else "cpu"


def train(
    config: TrainingConfig,
    stop_event: Event | None = None,
    metrics_callback: Callable[[EpochMetrics], None] | None = None,
):
    """按给定配置执行 Ultralytics YOLO 模型训练。"""
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
    except ImportError:
        pass
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics first: python -m pip install ultralytics") from exc

    device = config.device.strip() or "cpu"
    if device.lower() not in {"cpu", "mps"}:
        try:
            import torch
        except ImportError:
            torch = None  # type: ignore[assignment]
        if torch is not None and not torch.cuda.is_available():
            raise RuntimeError("未检测到可用 CUDA GPU。请将计算设备改为 cpu，或安装可用的 CUDA PyTorch。")

    model = YOLO(resolve_model_path(config.model))
    if stop_event is not None:

        def stop_if_requested(_trainer) -> None:
            if stop_event.is_set():
                raise TrainingStopped("训练已停止")

        model.add_callback("on_train_batch_end", stop_if_requested)

    if metrics_callback is not None:
        last_training_epoch: int | None = None

        def remember_epoch(trainer) -> None:
            nonlocal last_training_epoch
            last_training_epoch = trainer.epoch

        def report_epoch(trainer) -> None:
            # Ultralytics 在最终 best 权重验证时也会触发该回调，此时 epoch 已递增且未进行新一轮训练。
            if trainer.epoch == last_training_epoch:
                metrics_callback(epoch_metrics(trainer))

        model.add_callback("on_train_epoch_end", remember_epoch)
        model.add_callback("on_fit_epoch_end", report_epoch)

    kwargs = {
        "data": config.data,
        "epochs": config.epochs,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "patience": config.patience,
        "device": device,
        "workers": config.workers,
        "project": config.project,
        "name": config.name,
    }
    kwargs.update(config.extra)
    try:
        return model.train(**kwargs)
    finally:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def _finite_float(value: object) -> float | None:
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def epoch_metrics(trainer) -> EpochMetrics:
    """从 Ultralytics trainer 对象中提取当轮 mAP50 与训练总损失。"""
    metrics = getattr(trainer, "metrics", None) or {}
    losses = trainer.label_loss_items(getattr(trainer, "tloss", None))
    values = [v for key, val in losses.items() if key.startswith("train/") if (v := _finite_float(val)) is not None]
    return EpochMetrics(
        epoch=int(trainer.epoch) + 1,
        map50_box=_finite_float(metrics.get("metrics/mAP50(B)")),
        map50_mask=_finite_float(metrics.get("metrics/mAP50(M)")),
        train_loss=sum(values) if values else None,
    )
