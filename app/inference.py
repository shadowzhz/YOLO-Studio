"""YOLO 模型推理业务层（单图、文件夹、视频与摄像头实时推理）。"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from threading import Event
from typing import Any

from app.config import IMAGE_SUFFIXES


class InferenceSourceKind(str, Enum):
    """模型验证推理输入源类型。"""

    IMAGE = "image"
    FOLDER = "folder"
    VIDEO = "video"
    CAMERA = "camera"


@dataclass(frozen=True)
class BatchInferenceConfig:
    """离线批量推理（单图 / 文件夹 / 视频）参数。"""

    model_path: str
    source: Path
    kind: InferenceSourceKind
    confidence: float
    output_dir: Path


@dataclass(frozen=True)
class BatchInferenceResult:
    """离线批量推理结果摘要。"""

    output_dir: Path
    output_images: tuple[str, ...]
    processed_count: int
    cancelled: bool = False


def run_batch_inference(
    config: BatchInferenceConfig,
    stop_event: Event,
    on_status: Callable[[str], None] | None = None,
) -> BatchInferenceResult:
    """执行单图、图片文件夹或视频的 YOLO 推理并保存可视化结果。"""
    from ultralytics import YOLO

    model = YOLO(config.model_path)
    source = config.source.resolve()
    output_dir = config.output_dir.resolve()
    if (config.kind == InferenceSourceKind.FOLDER and output_dir == source) or (
        config.kind != InferenceSourceKind.FOLDER and output_dir == source.parent
    ):
        raise ValueError("输出目录不能与输入目录相同，以免覆盖源文件")
    output_dir.mkdir(parents=True, exist_ok=True)

    if config.kind == InferenceSourceKind.VIDEO:
        for _ in model.predict(
            str(source),
            conf=config.confidence,
            save=True,
            stream=True,
            project=str(output_dir.parent),
            name=output_dir.name,
            exist_ok=True,
            verbose=False,
        ):
            if stop_event.is_set():
                if on_status is not None:
                    on_status("视频推理已取消")
                return BatchInferenceResult(output_dir=output_dir, output_images=(), processed_count=0, cancelled=True)
        if on_status is not None:
            on_status(f"视频推理完成，结果目录：{output_dir}")
        return BatchInferenceResult(output_dir=output_dir, output_images=(), processed_count=1)

    sources = (
        [source]
        if config.kind == InferenceSourceKind.IMAGE
        else sorted(
            path
            for path in source.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
            and not path.resolve().is_relative_to(output_dir)
        )
    )
    outputs: list[str] = []
    for image_path in sources:
        if stop_event.is_set():
            if on_status is not None:
                on_status("推理已取消")
            return BatchInferenceResult(
                output_dir=output_dir,
                output_images=tuple(outputs),
                processed_count=len(outputs),
                cancelled=True,
            )
        result = model.predict(str(image_path), conf=config.confidence, verbose=False)[0]
        output = output_dir / (image_path.relative_to(source) if config.kind == InferenceSourceKind.FOLDER else image_path.name)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.save(filename=str(output))
        outputs.append(str(output))

    if on_status is not None:
        on_status(f"图片推理完成，共处理 {len(sources)} 张")
    return BatchInferenceResult(output_dir=output_dir, output_images=tuple(outputs), processed_count=len(sources))


def run_camera_inference(
    model_path: str,
    camera_source: int | str,
    get_confidence: Callable[[], float],
    stop_event: Event,
    on_frame: Callable[[Any], None],
    on_hud: Callable[[str], None],
    on_status: Callable[[str], None],
) -> None:
    """在后台线程持续读取摄像头画面并执行 YOLO 实时推理。"""
    import cv2
    from ultralytics import YOLO

    cap = None
    try:
        on_status("正在加载模型权重...")
        on_hud("加载模型中…")
        model = YOLO(model_path)
        on_status(f"正在连接摄像头 {camera_source}...")
        cap = cv2.VideoCapture(camera_source)
        if not cap.isOpened():
            on_status(f"无法打开摄像头 {camera_source}，请检查设备序号或权限。")
            on_hud("摄像头连接失败")
            return

        on_status(f"摄像头 {camera_source} 已连接，开始实时推理")
        on_hud("实时推理中")
        fps_time = time.time()
        fps_count = 0
        failures = 0
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret or frame is None:
                failures += 1
                if failures >= 30:
                    raise RuntimeError("摄像头连续读取失败，请重新连接")
                stop_event.wait(0.05)  # 单位: s
                continue
            failures = 0

            results = model.predict(frame, conf=get_confidence(), verbose=False)
            annotated = results[0].plot()
            on_frame(annotated)

            fps_count += 1
            now = time.time()
            if now - fps_time >= 1.0:
                fps = fps_count / (now - fps_time)
                fps_count = 0
                fps_time = now
                num_obj = len(results[0].boxes) if results[0].boxes is not None else 0
                summary = f"{fps:.1f} FPS · 目标 {num_obj}"
                on_hud(f"实时推理 · {summary}")
                on_status(f"实时推理中 - 帧率: {fps:.1f} FPS | 目标数: {num_obj}")
            time.sleep(0.001)  # 单位: s
    finally:
        if cap is not None and cap.isOpened():
            cap.release()
