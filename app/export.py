"""Ultralytics 与 MaixCAM 模型导出统一入口。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from app.config import DEFAULT_MAIX_CHIP, DEFAULT_MAIX_DOCKER_IMAGE, resolve_model_path
from app.maixcam import MaixCamConfig, export_to_maixcam


class ExportFormat(str, Enum):
    """支持的模型导出格式。"""

    ONNX = "onnx"
    OPENVINO = "openvino"
    ENGINE = "engine"
    NCNN = "ncnn"
    MAIXCAM = "maixcam"
    CVIMODEL = "cvimodel"


@dataclass(frozen=True)
class ExportConfig:
    """模型导出配置参数。"""

    model: str
    format: str = ExportFormat.ONNX.value
    imgsz: int | str | tuple[int, int] = 640
    opset: int | None = 12
    simplify: bool = True
    device: str | None = None
    quantize: str = "INT8"
    calib_dataset: str | None = None
    calib_num: int = 50
    output_dir: str | None = None
    docker_image: str = DEFAULT_MAIX_DOCKER_IMAGE
    chip: str = DEFAULT_MAIX_CHIP
    log_callback: Callable[[str], None] | None = None


def export_model(config: ExportConfig):
    """按指定格式导出 YOLO 模型权重。"""
    resolved_model = resolve_model_path(config.model)
    if config.format.lower() in {ExportFormat.MAIXCAM.value, ExportFormat.CVIMODEL.value}:
        maix_cfg = MaixCamConfig(
            model_path=resolved_model,
            imgsz=config.imgsz,
            quantize=config.quantize,
            calib_dataset=config.calib_dataset,
            calib_num=config.calib_num,
            output_dir=config.output_dir,
            docker_image=config.docker_image,
            chip=config.chip,
            log_callback=config.log_callback,
        )
        return str(export_to_maixcam(maix_cfg).output_dir)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics first: python -m pip install ultralytics") from exc

    kwargs: dict[str, object] = {
        "format": config.format,
        "imgsz": config.imgsz,
        "simplify": config.simplify,
    }
    if config.opset is not None and config.format == ExportFormat.ONNX.value:
        kwargs["opset"] = config.opset
    if config.device and config.format in {ExportFormat.ENGINE.value, ExportFormat.NCNN.value}:
        kwargs["device"] = config.device
    return YOLO(resolved_model).export(**kwargs)
