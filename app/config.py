"""非敏感配置、路径解析与本地设置存储。"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ASSETS_DIR = Path(__file__).resolve().parent / "assets"

DEFAULT_SAM_MODEL = "sam2.1_t.pt"
DEFAULT_TRAIN_MODEL = "yolo11n.pt"
DEFAULT_VALIDATION_MODEL = "best.pt"
DEFAULT_TRAIN_PROJECT = "data/runs/train"
DEFAULT_VALIDATION_OUTPUT_DIR = "data/runs/validation"
DEFAULT_EXPORT_OUTPUT_DIR = "data/runs/export"
DEFAULT_MAIX_DOCKER_IMAGE = "sophgo/tpuc_dev:latest"
DEFAULT_MAIX_CHIP = "cv181x"


def is_frozen_runtime() -> bool:
    """判断当前是否运行在 PyInstaller 等冻结打包环境中。"""
    return bool(getattr(sys, "frozen", False))


def configure_yolo_config_dir() -> Path:
    """设置 Ultralytics 配置目录到应用可控目录，避免污染用户全局目录。"""
    app_root = Path(sys.executable).resolve().parent if is_frozen_runtime() else Path.cwd()
    config_dir = Path(os.environ.get("YOLO_CONFIG_DIR") or (app_root / "data"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    return config_dir


def _app_roots() -> list[Path]:
    """返回查找内置资源与预训练权重的候选根目录。"""
    roots: list[Path] = [Path.cwd()]
    env_home = os.environ.get("YOLO_STUDIO_HOME", "").strip()
    if env_home:
        home_path = Path(env_home).expanduser()
        if home_path not in roots:
            roots.append(home_path)
    if is_frozen_runtime():
        exe_dir = Path(sys.executable).resolve().parent
        if exe_dir not in roots:
            roots.append(exe_dir)
    repo_root = Path(__file__).resolve().parent.parent
    if repo_root not in roots:
        roots.append(repo_root)
    if repo_root.name == "app" and repo_root.parent not in roots:
        roots.append(repo_root.parent)
    return roots


def resolve_model_path(model: str | Path) -> str:
    """解析权重文件名或相对路径，优先在 ``data/models/`` 与 ``models/`` 目录中查找。"""
    text = str(model).strip()
    if not text:
        return text
    candidate = Path(text).expanduser()
    if candidate.exists() or candidate.is_absolute():
        return text
    for root in _app_roots():
        for base in (root / "data" / "models", root / "models", root):
            option = base / candidate
            if option.exists():
                return str(option)
    return text


def default_model_dialog_path(model: str | Path) -> str:
    """返回文件选择对话框默认定位的模型路径或权重目录。"""
    resolved = resolve_model_path(model)
    if resolved and Path(resolved).exists():
        return resolved
    for root in _app_roots():
        for models_dir in (root / "data" / "models", root / "models"):
            if models_dir.is_dir():
                return str(models_dir)
    return str(model).strip()


def resolve_saved_path(value: str, fallback: str = "") -> str:
    """将持久化路径在宿主机与 Docker 容器（``/workspace``）之间做兼容转换。"""
    text = value.strip()
    if not text:
        return fallback
    candidate = Path(text)
    if candidate.exists():
        return text
    if text == "/workspace":
        return str(Path.cwd())
    if text.startswith("/workspace/"):
        rel = text[len("/workspace/") :].strip("/")
        local = Path.cwd() / rel if rel else Path.cwd()
        if local.exists():
            return str(local)
        return fallback
    return text


@dataclass(frozen=True)
class DisplaySettings:
    """画布显示与辅助线配置。"""

    show_guide_lines: bool = True
    zoom_step_percent: int = 25
    keep_zoom_on_image_switch: bool = False
    annotation_line_width: int = 2
    annotation_fill_enabled: bool = False


@dataclass(frozen=True)
class ShortcutSettings:
    """标注页面快捷键配置。"""

    previous_image_shortcut: str = "A"
    next_image_shortcut: str = "D"
    save_annotation_shortcut: str = "Ctrl+S"


@dataclass
class AppSettings:
    """桌面应用本地持久化配置。"""

    theme: str = "深色"
    show_guide_lines: bool = True
    zoom_step_percent: int = 25
    keep_zoom_on_image_switch: bool = False
    annotation_line_width: int = 2
    annotation_fill_enabled: bool = False
    previous_image_shortcut: str = "A"
    next_image_shortcut: str = "D"
    save_annotation_shortcut: str = "Ctrl+S"
    last_project: str = ""
    sam_model: str = DEFAULT_SAM_MODEL
    training_model: str = DEFAULT_TRAIN_MODEL
    training_data: str = "data.yaml"
    training_project: str = DEFAULT_TRAIN_PROJECT
    validation_model: str = DEFAULT_VALIDATION_MODEL
    validation_output_dir: str = DEFAULT_VALIDATION_OUTPUT_DIR


class SettingsStore:
    """本地 JSON 配置文件读写器，支持环境变量覆盖路径。"""

    def __init__(self, path: str | Path | None = None) -> None:
        if path:
            self.path = Path(path)
        else:
            env_dir = os.environ.get("YOLO_STUDIO_CONFIG_DIR", "").strip()
            config_dir = Path(env_dir).expanduser() if env_dir else Path.cwd() / "data"
            self.path = config_dir / "app_settings.json"

    def load(self) -> AppSettings:
        """从磁盘读取配置，遇到缺失或损坏字段时回退默认值。"""
        if not self.path.exists():
            return AppSettings()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return AppSettings()
        if not isinstance(raw, dict):
            return AppSettings()
        defaults = AppSettings()
        values: dict[str, object] = {}
        for field in fields(AppSettings):
            value = raw.get(field.name)
            default = getattr(defaults, field.name)
            if isinstance(default, bool) and isinstance(value, bool) or isinstance(default, int) and not isinstance(default, bool) and isinstance(value, int) and not isinstance(value, bool) or isinstance(default, str) and isinstance(value, str):
                values[field.name] = value
        return AppSettings(**values)  # type: ignore[arg-type]

    def save(self, settings: AppSettings) -> None:
        """以临时文件替换方式原子写入配置到磁盘。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(asdict(settings), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)
