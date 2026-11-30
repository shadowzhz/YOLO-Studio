import sys
from pathlib import Path

from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
if (ROOT_DIR / "app").is_dir() and str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import resolve_model_path  # noqa: E402

# 载入训练后的权重（优先复用项目 models/ 目录中的权重）
model = YOLO(resolve_model_path("yolo11n.pt"))

# 导出为通用动态尺寸 ONNX 格式
model.export(format="onnx", imgsz=640, dynamic=True)
