"""基于 Ultralytics SAM 2 的交互式辅助分割与轮廓提取。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from app.config import configure_yolo_config_dir, resolve_model_path

configure_yolo_config_dir()


class SamOutputMode(str, Enum):
    """SAM 辅助分割的输出标注类型。"""

    DETECT = "detect"
    SEGMENT = "segment"


@dataclass(frozen=True)
class SamResult:
    """单次 SAM 分割输出的结构化结果。"""

    request_id: int
    image_path: Path
    class_id: int
    normalized_points: tuple[tuple[float, float], ...]
    output_mode: str
    ignored_components: int = 0
    missed_positive_point: bool = False


class SamAnnotator:
    """Ultralytics SAM 模型封装。"""

    def __init__(self, model: str = "sam2.1_t.pt") -> None:
        try:
            from ultralytics import SAM
        except ImportError as exc:
            raise RuntimeError("Install ultralytics first: python -m pip install ultralytics") from exc
        self.model = SAM(resolve_model_path(model))

    def segment(
        self,
        image: str | Path,
        boxes: Sequence[Sequence[float]] | None = None,
        points: Sequence[Sequence[float]] | None = None,
        labels: Sequence[int] | None = None,
    ):
        """使用框或点提示对图片执行 SAM 分割推理。"""
        kwargs: dict[str, object] = {}
        if boxes:
            kwargs["bboxes"] = boxes
        if points:
            kwargs["points"] = points
        if labels:
            kwargs["labels"] = labels
        return self.model(str(image), **kwargs)


def polygon_area(points: Sequence[Sequence[float]]) -> float:
    """使用鞋带公式计算二维多边形面积。"""
    values = [(float(x), float(y)) for x, y in points]
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(values, values[1:] + values[:1], strict=True))) / 2


def main_mask_contour(
    masks,
    positive_points: Sequence[Sequence[float]],
) -> tuple[tuple[tuple[float, float], ...], int, bool]:
    """提取与前景点最匹配的归一化主轮廓，避免分离连通域被连线合并。"""
    import cv2
    import numpy as np
    from ultralytics.utils.ops import scale_coords

    data = masks.data
    if hasattr(data, "detach"):
        data = data.detach().cpu().numpy()
    data = np.asarray(data)
    if data.ndim != 3 or not data.size:
        raise ValueError("模型没有返回有效掩膜")
    height, width = masks.orig_shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("图片尺寸无效")

    candidates: list[tuple[int, float, int, object]] = []
    component_counts: list[int] = []
    for mask_index, mask in enumerate(data):
        binary = np.ascontiguousarray(mask > 0, dtype=np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [contour for contour in contours if len(contour) >= 3 and cv2.contourArea(contour) > 0]
        component_counts.append(len(contours))
        for contour in valid:
            area = float(cv2.contourArea(contour))
            scaled = scale_coords(binary.shape, contour.reshape(-1, 2).astype(np.float32), (height, width))
            hits = sum(
                cv2.pointPolygonTest(scaled.reshape(-1, 1, 2), (float(x) * width, float(y) * height), False) >= 0
                for x, y in positive_points
            )
            candidates.append((hits, area, mask_index, scaled))
    if not candidates:
        raise ValueError("掩膜没有可用的多边形轮廓")
    hits, _, mask_index, contour = max(candidates, key=lambda item: (item[0], item[1]))
    normalized = tuple((float(x) / width, float(y) / height) for x, y in contour)
    return normalized, component_counts[mask_index] - 1, bool(positive_points) and hits == 0


def run_sam_segmentation(
    annotator: SamAnnotator,
    image_path: Path,
    points: Sequence[tuple[float, float]],
    labels: Sequence[int],
    output_mode: str,
    class_id: int,
    request_id: int,
) -> SamResult:
    """对单张图片运行 SAM 点选推理并提取归一化边界轮廓。"""
    from PIL import Image

    with Image.open(image_path) as img:
        width, height = img.size
    pixel_points = [[x * width, y * height] for x, y in points]
    results = annotator.segment(image_path, points=pixel_points, labels=labels)
    if not results or results[0].masks is None:
        raise RuntimeError("模型没有返回有效掩膜")
    masks = results[0].masks
    if output_mode == SamOutputMode.SEGMENT.value:
        positive_points = [point for point, label in zip(points, labels, strict=True) if label == 1]
        normalized, ignored, missed = main_mask_contour(masks, positive_points)
    else:
        polygons = masks.xy
        if not polygons:
            raise RuntimeError("模型没有返回有效掩膜")
        polygon = max(polygons, key=polygon_area)
        normalized = tuple((float(x) / width, float(y) / height) for x, y in polygon)
        ignored, missed = 0, False
    if len(normalized) < 3:
        raise RuntimeError("掩膜轮廓点不足")
    return SamResult(
        request_id=request_id,
        image_path=image_path,
        class_id=class_id,
        normalized_points=normalized,
        output_mode=output_mode,
        ignored_components=ignored,
        missed_positive_point=missed,
    )
