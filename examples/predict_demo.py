import sys
from pathlib import Path

from ultralytics import YOLO

CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent
if (ROOT_DIR / "app").is_dir() and str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import resolve_model_path  # noqa: E402
from app.training import detect_training_device  # noqa: E402

model = YOLO(resolve_model_path("yolo11n.pt"))

# source 可以是单张图片、文件夹路径、或者图片 URL
results = model.predict(
    source=str(CURRENT_DIR / "bus.jpg"),
    save=True,                          # 自动保存画框后的图片
    conf=0.25,                          # 置信度阈值
    device=detect_training_device(),    # 自动使用 CUDA GPU 或回退 CPU
    project=str(CURRENT_DIR / "runs"),  # 输出目录
    name="predict",                     # 文件夹名
)

# 遍历并解析检测结果
for r in results:
    boxes = r.boxes
    for box in boxes:
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        # xyxy 格式: [左上角x, 左上角y, 右下角x, 右下角y]
        x1, y1, x2, y2 = [round(x, 1) for x in box.xyxy[0].tolist()]

        label = model.names[cls_id]
        print(f"检测到: {label:10s} | 置信度: {conf:.2f} | 坐标: [{x1}, {y1}, {x2}, {y2}]")
