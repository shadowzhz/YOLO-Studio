"""MaixCAM（Sophgo SG2002 / CV181x）模型导出与 TPU 编译流水线。"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from app.config import (
    DEFAULT_EXPORT_OUTPUT_DIR,
    DEFAULT_MAIX_CHIP,
    DEFAULT_MAIX_DOCKER_IMAGE,
    IMAGE_SUFFIXES,
    resolve_model_path,
)


@dataclass
class MaixCamConfig:
    """MaixCAM 模型导出配置参数。"""

    model_path: str
    imgsz: int | str | tuple[int, int] | list[int] = (224, 320)  # (高, 宽)
    quantize: str = "INT8"
    calib_dataset: str | None = None
    calib_num: int = 50
    output_dir: str | None = None
    docker_image: str = DEFAULT_MAIX_DOCKER_IMAGE
    chip: str = DEFAULT_MAIX_CHIP
    log_callback: Callable[[str], None] | None = None


@dataclass(frozen=True)
class MaixModelInfo:
    """从权重文件中解析出的 YOLO 架构与检测头信息。"""

    model_name: str
    model_type: str
    detect_layer_idx: int
    class_names: list[str]
    yolo_obj: Any


@dataclass(frozen=True)
class MaixExportResult:
    """MaixCAM 导出流水线的产物路径汇总。"""

    output_dir: Path
    mud: Path
    cvimodel: Path | None
    main_py: Path
    quantize: str
    resolution: tuple[int, int]


def parse_resolution(imgsz: int | str | tuple[int, int] | list[int] | Sequence[int]) -> tuple[int, int]:
    """将分辨率参数解析为 ``(height, width)`` 元组。"""
    if isinstance(imgsz, (tuple, list)) and len(imgsz) == 2:
        return int(imgsz[0]), int(imgsz[1])
    if isinstance(imgsz, int):
        return int(imgsz), int(imgsz)

    text = str(imgsz).strip().lower()
    cleaned = re.sub(r"[x*,\s]+", " ", text).strip()
    parts = cleaned.split()
    if len(parts) == 1:
        val = int(parts[0])
        return val, val
    if len(parts) >= 2:
        return int(parts[0]), int(parts[1])
    return 224, 320


def detect_model_info(model_path: str | Path) -> MaixModelInfo:
    """读取权重文件以识别 YOLO 版本、检测头层序号与类别名称。"""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("请先安装 ultralytics: pip install ultralytics") from exc

    resolved = Path(resolve_model_path(model_path)).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"未找到模型权重文件：{resolved}")

    y = YOLO(str(resolved))
    task = getattr(y, "task", None) or getattr(getattr(y, "model", None), "task", None)
    if task and task != "detect":
        raise ValueError(f"MaixCAM 当前仅支持目标检测模型 (detect)，暂不支持 {task} 任务模型")
    model_name = resolved.stem

    raw_names = getattr(y, "names", {})
    if isinstance(raw_names, dict):
        class_names = [raw_names[k] for k in sorted(raw_names.keys())]
    elif isinstance(raw_names, (list, tuple)):
        class_names = list(raw_names)
    else:
        class_names = ["object"]

    total_layers = len(getattr(y.model, "model", []))
    detect_layer_idx = max(0, total_layers - 1)
    name_lower = model_name.lower()
    if "yolo11" in name_lower or total_layers >= 24:
        model_type = "yolo11"
    elif "yolov8" in name_lower or total_layers == 23:
        model_type = "yolov8"
    elif "yolov5" in name_lower:
        model_type = "yolov5"
    else:
        model_type = "yolo11" if total_layers >= 24 else "yolov8"

    return MaixModelInfo(
        model_name=model_name,
        model_type=model_type,
        detect_layer_idx=detect_layer_idx,
        class_names=class_names,
        yolo_obj=y,
    )


def prune_and_clean_onnx(
    raw_onnx_path: str | Path,
    clean_onnx_path: str | Path,
    model_type: str,
    detect_layer_idx: int,
    log_fn: Callable[[str], None] | None = None,
) -> list[str]:
    """裁剪 ONNX 检测头后的软件后处理节点，保留 TPU 所需输出张量。"""
    del model_type
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("请先安装 onnx: pip install onnx") from exc

    raw_path = Path(raw_onnx_path).resolve()
    clean_path = Path(clean_onnx_path).resolve()

    if log_fn is not None:
        log_fn(f"[阶段 2] 正在分析 ONNX 模型结构：{raw_path.name}")

    model = onnx.load(str(raw_path))
    input_names = [item.name for item in model.graph.input] or ["images"]

    head_prefix = f"/model.{detect_layer_idx}/"
    head_dfl = None
    head_sig = None
    dfl_out = None
    sigmoid_out = None
    tensor_names = {item.name for item in model.graph.input}

    for node in model.graph.node:
        for out in node.output:
            tensor_names.add(out)
        name_lower = node.name.lower()
        if "dfl" in name_lower and node.op_type == "Conv" and node.output:
            dfl_out = node.output[0]
            if node.name.startswith(head_prefix):
                head_dfl = node.output[0]
        elif ("sigmoid" in name_lower or node.op_type == "Sigmoid") and node.output:
            sigmoid_out = node.output[0]
            if node.name.startswith(head_prefix):
                head_sig = node.output[0]

    chosen_dfl = head_dfl or dfl_out or f"/model.{detect_layer_idx}/dfl/conv/Conv_output_0"
    chosen_sig = head_sig or sigmoid_out or f"/model.{detect_layer_idx}/Sigmoid_output_0"
    output_names = [chosen_dfl, chosen_sig]

    missing = [name for name in output_names if name not in tensor_names]
    if missing:
        raise RuntimeError(
            f"未在 ONNX 图中找到预期检测头输出节点 {missing}。"
            "MaixCAM 导出仅支持带 DFL/Sigmoid 检测头的 YOLOv8 / YOLO11 目标检测模型。"
        )

    if log_fn is not None:
        log_fn(f"[阶段 2] 提取后处理前级输出节点: {output_names}")

    tmp_extract = clean_path.with_name(f"{clean_path.stem}_extract.onnx")
    onnx.utils.extract_model(str(raw_path), str(tmp_extract), input_names, output_names)

    try:
        from onnxsim import simplify

        extracted_model = onnx.load(str(tmp_extract))
        simplified_model, check = simplify(extracted_model)
        if check:
            onnx.save(simplified_model, str(clean_path))
            if log_fn is not None:
                log_fn("[阶段 2] ONNX 简化成功 (onnxsim)")
        else:
            shutil.copy(tmp_extract, clean_path)
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        if log_fn is not None:
            log_fn(f"[阶段 2] 提示：onnxsim 简化跳过 ({exc})，使用直接提取模型")
        shutil.copy(tmp_extract, clean_path)
    finally:
        tmp_extract.unlink(missing_ok=True)

    return output_names


def collect_calibration_images(
    source: str | Path | None,
    target_dir: Path,
    max_count: int = 50,
    log_fn: Callable[[str], None] | None = None,
) -> list[Path]:
    """从图片目录或 ``data.yaml`` 收集 INT8 量化校准图片到指定目录。"""
    shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[Path] = []

    if source:
        source_path = Path(source).expanduser().resolve()
        if source_path.is_dir():
            candidates = _collect_images_from_dir(source_path, max_count)
        elif source_path.is_file() and source_path.suffix.lower() in {".yaml", ".yml"}:
            candidates = _collect_images_from_yaml(source_path, max_count, log_fn)

    selected: list[Path] = []
    for index, img_path in enumerate(candidates[:max_count]):
        dst = target_dir / f"calib_{index:04d}{img_path.suffix.lower()}"
        shutil.copy(img_path, dst)
        selected.append(dst)

    if log_fn is not None:
        log_fn(f"[校准集] 已收集 {len(selected)} 张场景图片用于 INT8 量化")
    return selected


def _collect_images_from_dir(directory: Path, max_count: int) -> list[Path]:
    found: list[Path] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            found.append(path)
            if len(found) >= max_count:
                break
    return found


def _collect_images_from_yaml(
    yaml_path: Path,
    max_count: int,
    log_fn: Callable[[str], None] | None,
) -> list[Path]:
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError, ValueError) as exc:
        if log_fn is not None:
            log_fn(f"[校准集] 读取 YAML 遇到异常：{exc}")
        return []
    if not isinstance(data, dict):
        return []

    root = Path(data.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()

    for key in ("val", "train", "test"):
        split_val = data.get(key)
        if not split_val:
            continue
        split_dir = Path(split_val)
        if not split_dir.is_absolute():
            split_dir = (root / split_dir).resolve()
        if split_dir.is_dir():
            found = _collect_images_from_dir(split_dir, max_count)
            if found:
                return found
    return []


def generate_mud_file(
    output_path: Path,
    cvimodel_filename: str,
    model_type: str,
    labels: list[str],
) -> None:
    """生成 MaixPy 所需的 ``.mud`` 模型描述文件。"""
    labels_str = ", ".join(labels)
    content = (
        "[basic]\n"
        "type = cvimodel\n"
        f"model = {cvimodel_filename}\n\n"
        "[extra]\n"
        f"model_type = {model_type}\n"
        "input_type = rgb\n"
        "mean = 0, 0, 0\n"
        "scale = 0.00392156862745098, 0.00392156862745098, 0.00392156862745098\n"
        f"labels = {labels_str}\n"
    )
    output_path.write_text(content, encoding="utf-8")


def generate_maixpy_script(
    output_path: Path,
    mud_filename: str,
    model_type: str,
) -> None:
    """生成可在 MaixCAM 板端直接运行的 MaixPy v4 示例检测脚本。"""
    cls_name = {"yolo11": "YOLO11", "yolov8": "YOLOv8", "yolov5": "YOLOv5"}.get(model_type, "YOLOv8")
    script = f'''"""MaixCAM 目标检测快速验证脚本 (MaixPy v4)"""
from maix import app, camera, display, image, nn
import os
import time

def main():
    candidates = ["{mud_filename}", "/root/models/{mud_filename}", "/root/{mud_filename}"]
    model_path = next((p for p in candidates if os.path.exists(p)), None)
    if not model_path:
        raise FileNotFoundError(
            "未在 MaixCAM 板端找到 {mud_filename}！\\n"
            "请将 {mud_filename} 和配套 .cvimodel 上传到板端 /root/models/ 目录。"
        )
    print(f"正在加载模型: {{model_path}} ...")
    detector = nn.{cls_name}(model=model_path, dual_buff=True)
    for font_path in ("/maixapp/share/font/SourceHanSansCN-Regular.otf", "/maixapp/share/font/Alibaba-PuHuiTi-Regular.otf"):
        if os.path.exists(font_path):
            image.load_font("cn", font_path, size=16)
            image.set_default_font("cn")
            break

    cam = camera.Camera(detector.input_width(), detector.input_height(), detector.input_format())
    disp = display.Display()

    print("YOLO 检测已就绪，按 Ctrl+C 退出。")
    fps_last = time.time()
    frames = 0
    fps = 0.0

    try:
        while not app.need_exit():
            img = cam.read()
            if img is None:
                continue
            objs = detector.detect(img, conf_th=0.3, iou_th=0.45)
            for obj in objs:
                img.draw_rect(obj.x, obj.y, obj.w, obj.h, color=image.COLOR_RED, thickness=2)
                label = detector.labels[obj.class_id] if obj.class_id < len(detector.labels) else str(obj.class_id)
                img.draw_string(obj.x, max(0, obj.y - 18), f"{{label}}: {{obj.score:.2f}}", color=image.COLOR_RED, scale=1.0)

            frames += 1
            now = time.time()
            if now - fps_last >= 1.0:
                fps = frames / (now - fps_last)
                frames = 0
                fps_last = now
            img.draw_string(10, 10, f"FPS: {{fps:.1f}}", color=image.COLOR_GREEN, scale=1.2)
            disp.show(img)
    finally:
        cam.close()

if __name__ == "__main__":
    main()
'''
    output_path.write_text(script, encoding="utf-8")


def check_docker_available() -> bool:
    """检查当前环境是否可与 Docker 守护进程通信。"""
    try:
        res = subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def resolve_host_path(local_path: str | Path) -> str:
    """在容器内运行 Sibling Docker 时，将容器路径映射回宿主机真实路径。"""
    path = Path(local_path).resolve()
    if not Path("/.dockerenv").exists():
        return str(path)
    host_ws = os.environ.get("HOST_WORKSPACE")
    if host_ws and path.is_relative_to("/workspace"):
        return str(Path(host_ws).resolve() / path.relative_to("/workspace"))
    try:
        hostname = subprocess.run(["hostname"], capture_output=True, text=True, timeout=2, check=False).stdout.strip()
        cids = [hostname] if hostname else []
        ps = subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True, timeout=2, check=False)
        if ps.returncode == 0:
            cids.extend(c for c in ps.stdout.split() if c and c not in cids)
        for cid in cids:
            res = subprocess.run(
                ["docker", "inspect", "-f", "{{json .Mounts}}", cid],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            if res.returncode != 0 or not res.stdout.strip():
                continue
            for mount in json.loads(res.stdout):
                dest = Path(mount.get("Destination", "")).resolve()
                src = Path(mount.get("Source", "")).resolve()
                if path.is_relative_to(dest):
                    return str(src / path.relative_to(dest))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return str(path)


def _export_raw_onnx(
    yolo_obj: Any,
    resolved_model_path: str,
    raw_onnx_path: Path,
    staging_dir: Path,
    height: int,
    width: int,
    log: Callable[[str], None],
) -> None:
    sibling_onnx = Path(resolved_model_path).resolve().with_suffix(".onnx")
    pre_existing_onnx = sibling_onnx.exists()
    log(f"[阶段 1] 正在导出静态 ONNX 到: {raw_onnx_path.name} ...")
    exported_res = yolo_obj.export(format="onnx", imgsz=(height, width), opset=17, simplify=False, dynamic=False)

    exported_file: Path | None = None
    if exported_res and Path(exported_res).is_file():
        exported_file = Path(exported_res)
    else:
        candidates = list(staging_dir.rglob("*.onnx")) + list(Path.cwd().glob("*.onnx"))
        if candidates:
            exported_file = max(candidates, key=os.path.getmtime)

    if not exported_file or not exported_file.exists():
        raise RuntimeError("Ultralytics ONNX 导出失败，未生成 .onnx 文件")
    if exported_file.resolve() == sibling_onnx and not pre_existing_onnx and exported_file.resolve() != raw_onnx_path.resolve():
        shutil.move(str(exported_file), str(raw_onnx_path))
    else:
        shutil.copy(exported_file, raw_onnx_path)


def _prepare_calibration_images(
    config: MaixCamConfig,
    staging_dir: Path,
    log: Callable[[str], None],
) -> tuple[str, list[Path]]:
    quantize_mode = config.quantize.upper()
    if quantize_mode != "INT8":
        return quantize_mode, []

    calib_source: str | Path | None = config.calib_dataset
    if calib_source and not Path(calib_source).expanduser().exists():
        raise ValueError(f"指定的校准来源不存在：{calib_source}")
    if not calib_source:
        for parent in Path(config.model_path).resolve().parents:
            candidate_yaml = parent / "data.yaml"
            if candidate_yaml.is_file():
                calib_source = candidate_yaml
                break
    calib_images = collect_calibration_images(
        source=calib_source,
        target_dir=staging_dir / "calib_images",
        max_count=config.calib_num,
        log_fn=log,
    )
    if not calib_images:
        log("⚠️ 未检测到有效校准图片，自动降级为 BF16 浮点转换（无需校准集）")
        return "BF16", []
    return quantize_mode, calib_images


def _build_tpu_commands(
    model_name: str,
    clean_onnx_name: str,
    cvimodel_name: str,
    output_names: list[str],
    height: int,
    width: int,
    quantize_mode: str,
    calib_count: int,
    chip: str,
) -> str:
    output_names_str = ",".join(output_names)
    commands = [
        (
            "if ! command -v model_transform.py >/dev/null 2>&1; then "
            'echo "正在为容器安装 tpu_mlir (仅首次需要)..." && pip install --no-cache-dir tpu_mlir; fi'
        ),
        (
            f"model_transform.py \\\n"
            f"    --model_name {model_name} \\\n"
            f"    --model_def /workspace/{clean_onnx_name} \\\n"
            f'    --input_shapes "[[1,3,{height},{width}]]" \\\n'
            f'    --mean "0,0,0" \\\n'
            f'    --scale "0.00392156862745098,0.00392156862745098,0.00392156862745098" \\\n'
            f"    --keep_aspect_ratio \\\n"
            f"    --pixel_format rgb \\\n"
            f"    --channel_format nchw \\\n"
            f'    --output_names "{output_names_str}" \\\n'
            f"    --mlir {model_name}.mlir"
        ),
    ]
    if quantize_mode == "INT8":
        commands.append(
            f"run_calibration.py {model_name}.mlir \\\n"
            f"    --dataset /workspace/calib_images \\\n"
            f"    --input_num {calib_count} \\\n"
            f"    -o {model_name}_cali_table"
        )
        commands.append(
            f"model_deploy.py \\\n"
            f"    --mlir {model_name}.mlir \\\n"
            f"    --quantize INT8 \\\n"
            f"    --quant_input \\\n"
            f"    --calibration_table {model_name}_cali_table \\\n"
            f"    --chip {chip} \\\n"
            f"    --model /workspace/{cvimodel_name}"
        )
    else:
        commands.append(
            f"model_deploy.py \\\n"
            f"    --mlir {model_name}.mlir \\\n"
            f"    --quantize BF16 \\\n"
            f"    --chip {chip} \\\n"
            f"    --model /workspace/{cvimodel_name}"
        )
    return " && \\\n".join(commands)


def _write_docker_scripts(staging_dir: Path, docker_image: str, cvimodel_name: str, full_cmd: str) -> Path:
    sh_script = staging_dir / "convert_docker.sh"
    sh_content = (
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'cd "$(dirname "$0")"\n'
        'echo "Starting TPU-MLIR conversion..."\n'
        f"docker run --rm -v \"$PWD\":/workspace -w /workspace {docker_image} bash -c '\n"
        f"{full_cmd}\n"
        "'\n"
        f'echo "Done! Generated: {cvimodel_name}"\n'
    )
    sh_script.write_text(sh_content, encoding="utf-8")
    sh_script.chmod(0o755)

    bat_script = staging_dir / "convert_docker.bat"
    bat_content = (
        "@echo off\n"
        'cd /d "%~dp0"\n'
        "echo Starting TPU-MLIR conversion...\n"
        f'docker run --rm -v "%cd%":/workspace -w /workspace {docker_image} bash -c "{full_cmd.replace(chr(10), " ")}"\n'
        f"echo Done! Generated: {cvimodel_name}\n"
        "pause\n"
    )
    bat_script.write_text(bat_content, encoding="utf-8")
    return sh_script


def _run_docker_compile(
    staging_dir: Path,
    cvimodel_target: Path,
    docker_image: str,
    full_cmd: str,
    log: Callable[[str], None],
) -> None:
    log(f"[阶段 3] 正在启动 Docker 容器 ({docker_image}) 编译 TPU 指令...")
    host_staging_dir = resolve_host_path(staging_dir)
    docker_cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{host_staging_dir}:/workspace",
        "-w",
        "/workspace",
        docker_image,
        "bash",
        "-c",
        full_cmd,
    ]
    process = subprocess.Popen(docker_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    if process.stdout is not None:
        for line in iter(process.stdout.readline, ""):
            line_str = line.strip()
            if line_str and not line_str.startswith("#"):
                log(f"  [TPU-MLIR] {line_str}")
        process.stdout.close()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"TPU-MLIR 容器编译失败 (退出码 {return_code})，详细日志请见上方输出。")

    staged_cvimodel = staging_dir / cvimodel_target.name
    if not staged_cvimodel.exists():
        raise FileNotFoundError(f"编译完成但未在容器工作区找到目标模型：{staged_cvimodel}")
    shutil.move(staged_cvimodel, cvimodel_target)
    size_mb = cvimodel_target.stat().st_size / 1024 / 1024
    log(f"[阶段 3] cvimodel 生成成功：{cvimodel_target.name} ({size_mb:.2f} MB)")


def _write_deploy_readme(
    readme_target: Path,
    model_type: str,
    quantize_mode: str,
    width: int,
    height: int,
    labels: list[str],
    mud_name: str,
    cvimodel_name: str,
) -> None:
    readme_content = (
        "MaixCAM 目标检测模型部署包\n"
        "========================================\n"
        f"- 模型架构: {model_type}\n"
        f"- 量化类型: {quantize_mode}\n"
        f"- 输入分辨率: {width} x {height} (宽 x 高)\n"
        f'- 类别列表: {", ".join(labels)}\n\n'
        "部署步骤:\n"
        f"1. 将本目录下的 `{mud_name}` 和 `{cvimodel_name}` 拷贝到 MaixCAM 设备（例如 /root/models/ 目录）。\n"
        "2. 在 MaixCAM 上运行同目录下的 `main.py` 即可查看摄像头实时检测效果。\n\n"
        "调试提示:\n"
        "- 若识别不到目标或漏检严重，请编辑 main.py 将 conf_th 调小（如 0.2 ~ 0.3）。\n"
        "- 若 INT8 量化精度受损明显，可在工具中将量化精度选为 BF16 重新导出测试。\n"
    )
    readme_target.write_text(readme_content, encoding="utf-8")


def export_to_maixcam(config: MaixCamConfig) -> MaixExportResult:
    """执行端到端 MaixCAM 模型裁剪、TPU 编译与部署包生成流水线。"""
    log = config.log_callback or (lambda msg: print(msg, flush=True))
    log("==================================================")
    log("🚀 开始 MaixCAM 模型导出与编译流水线")
    log(f"   - 目标架构: Sophgo SG2002 ({config.chip})")
    log(f"   - 量化模式: {config.quantize}")
    log("==================================================")

    resolved_model_path = resolve_model_path(config.model_path)
    model_info = detect_model_info(resolved_model_path)
    h, w = parse_resolution(config.imgsz)
    log(f"[阶段 1] 模型识别: {model_info.model_name} (架构: {model_info.model_type}, 类别数: {len(model_info.class_names)})")
    log(f"[阶段 1] 设定输入尺寸: H={h}, W={w} (形状 [1, 3, {h}, {w}])")

    output_root = Path(config.output_dir or f"{DEFAULT_EXPORT_OUTPUT_DIR}/maixcam_{model_info.model_name}").resolve()
    staging_dir = output_root / "_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)

    raw_onnx_path = staging_dir / f"{model_info.model_name}_raw.onnx"
    _export_raw_onnx(model_info.yolo_obj, resolved_model_path, raw_onnx_path, staging_dir, h, w, log)

    clean_onnx_path = staging_dir / f"{model_info.model_name}_clean.onnx"
    output_names = prune_and_clean_onnx(
        raw_onnx_path=raw_onnx_path,
        clean_onnx_path=clean_onnx_path,
        model_type=model_info.model_type,
        detect_layer_idx=model_info.detect_layer_idx,
        log_fn=log,
    )

    quantize_mode, calib_images = _prepare_calibration_images(config, staging_dir, log)
    cvimodel_name = f"{model_info.model_name}_{quantize_mode.lower()}.cvimodel"
    full_cmd = _build_tpu_commands(
        model_name=model_info.model_name,
        clean_onnx_name=clean_onnx_path.name,
        cvimodel_name=cvimodel_name,
        output_names=output_names,
        height=h,
        width=w,
        quantize_mode=quantize_mode,
        calib_count=min(len(calib_images), config.calib_num),
        chip=config.chip,
    )
    sh_script = _write_docker_scripts(staging_dir, config.docker_image, cvimodel_name, full_cmd)

    cvimodel_target = output_root / cvimodel_name
    if check_docker_available():
        _run_docker_compile(staging_dir, cvimodel_target, config.docker_image, full_cmd, log)
    else:
        log("⚠️ [环境警告] 未检测到可用的 Docker 服务或 Docker 套接字。")
        log(f"   已生成离线一键转换脚本：{sh_script}")
        log("   请在具备 Docker 的宿主机终端直接运行上述脚本以完成编译。")

    mud_target = output_root / f"{model_info.model_name}.mud"
    main_py_target = output_root / "main.py"
    generate_mud_file(mud_target, cvimodel_name, model_info.model_type, model_info.class_names)
    generate_maixpy_script(main_py_target, mud_target.name, model_info.model_type)
    _write_deploy_readme(
        output_root / "README.txt",
        model_info.model_type,
        quantize_mode,
        w,
        h,
        model_info.class_names,
        mud_target.name,
        cvimodel_name,
    )
    raw_onnx_path.unlink(missing_ok=True)

    log("==================================================")
    log(f"🎉 导出完成！成果输出目录: {output_root}")
    log(f"   - 模型描述: {mud_target.name}")
    if cvimodel_target.exists():
        log(f"   - 编译模型: {cvimodel_target.name}")
    log(f"   - 示例脚本: {main_py_target.name}")
    log("==================================================")

    return MaixExportResult(
        output_dir=output_root,
        mud=mud_target,
        cvimodel=cvimodel_target if cvimodel_target.exists() else None,
        main_py=main_py_target,
        quantize=quantize_mode,
        resolution=(h, w),
    )
