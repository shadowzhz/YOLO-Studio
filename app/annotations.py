"""YOLO 目标检测与实例分割标注数据结构及读写。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias


@dataclass(frozen=True)
class Detection:
    """归一化矩形框标注（坐标范围 0.0~1.0）。"""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


@dataclass(frozen=True)
class Polygon:
    """归一化多边形分割标注（点坐标范围 0.0~1.0）。"""

    class_id: int
    points: tuple[tuple[float, float], ...]


Annotation: TypeAlias = Detection | Polygon


def load_detections(path: str | Path) -> list[Detection]:
    """仅加载标注文件中的矩形框条目。"""
    return [item for item in load_annotations(path) if isinstance(item, Detection)]


def load_annotations(path: str | Path) -> list[Annotation]:
    """从单个 YOLO ``.txt`` 标签文件加载矩形框与多边形标注。"""
    file_path = Path(path)
    if not file_path.exists():
        return []
    annotations: list[Annotation] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) == 5:
            try:
                annotations.append(Detection(int(fields[0]), *(float(value) for value in fields[1:])))
            except ValueError:
                pass
        elif len(fields) >= 7 and len(fields[1:]) % 2 == 0:
            try:
                values = [float(value) for value in fields[1:]]
                if all(0.0 <= value <= 1.0 for value in values):
                    annotations.append(Polygon(int(fields[0]), tuple(zip(values[::2], values[1::2], strict=True))))
            except ValueError:
                pass
    return annotations


def save_detections(path: str | Path, annotations: list[Detection]) -> None:
    """保存矩形框标注列表到文件。"""
    save_annotations(path, list(annotations))


def save_annotations(path: str | Path, annotations: list[Annotation]) -> None:
    """将矩形框与多边形混合标注原子写入 YOLO ``.txt`` 文件。"""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    for item in annotations:
        if isinstance(item, Detection):
            rows.append(f"{item.class_id} {item.x_center:.6f} {item.y_center:.6f} {item.width:.6f} {item.height:.6f}")
        else:
            values = " ".join(f"{value:.6f}" for point in item.points for value in point)
            rows.append(f"{item.class_id} {values}")
    temporary = file_path.with_suffix(".txt.tmp")
    temporary.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    temporary.replace(file_path)
