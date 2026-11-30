"""YOLO Studio 命令行入口。"""

from __future__ import annotations

import argparse

from app.config import DEFAULT_TRAIN_PROJECT
from app.dataset import make_dataset_yaml, split_annotated_dataset, validate_dataset
from app.export import ExportConfig, ExportFormat, export_model
from app.training import TrainingConfig, detect_training_device, train


def main() -> None:
    """解析命令行参数并分发至对应业务模块或桌面端。"""
    parser = argparse.ArgumentParser(prog="app")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="Validate a YOLO dataset")
    validate.add_argument("root")
    validate.add_argument("--classes", type=int, default=None, help="Number of classes; omit to skip class-range validation")

    split = sub.add_parser("split", help="Split annotated images into train/val and create data.yaml")
    split.add_argument("root")
    split.add_argument("names", nargs="+", help="Class names in class-id order")
    split.add_argument("--val-fraction", type=float, default=0.2)
    split.add_argument("--seed", type=int, default=42)

    yaml_cmd = sub.add_parser("make-yaml", help="Create an Ultralytics data.yaml")
    yaml_cmd.add_argument("root")
    yaml_cmd.add_argument("names", nargs="+")
    yaml_cmd.add_argument("--output", default=None)

    fit = sub.add_parser("train", help="Train a YOLO model")
    fit.add_argument("--model", default="yolo11n.pt")
    fit.add_argument("--data", default="data.yaml")
    fit.add_argument("--epochs", type=int, default=100)
    fit.add_argument("--imgsz", type=int, default=640)
    fit.add_argument("--batch", type=float, default=-1)
    fit.add_argument("--patience", type=int, default=30)
    fit.add_argument("--workers", type=int, default=0)
    fit.add_argument("--device", default=None, help="cpu, mps, or CUDA device such as 0; defaults to automatic CUDA/CPU detection")
    fit.add_argument("--project", default=DEFAULT_TRAIN_PROJECT)
    fit.add_argument("--name", default="experiment")

    convert = sub.add_parser("export", help="Export a trained model")
    convert.add_argument("--model", required=True)
    convert.add_argument("--format", choices=tuple(fmt.value for fmt in ExportFormat), default=ExportFormat.ONNX.value)
    convert.add_argument("--imgsz", default=None, help="Input size (e.g. 640 or 224x320 for maixcam)")
    convert.add_argument("--opset", type=int, default=12)
    convert.add_argument("--no-simplify", action="store_true", help="Disable ONNX graph simplification")
    convert.add_argument("--device", default=None)
    convert.add_argument("--quantize", choices=("INT8", "BF16"), default="INT8", help="MaixCAM quantization mode")
    convert.add_argument("--calib-dataset", default=None, help="Calibration image directory or data.yaml for MaixCAM INT8")
    convert.add_argument("--calib-num", type=int, default=50, help="Max calibration images for MaixCAM INT8")
    convert.add_argument("--output-dir", default=None, help="Output directory for MaixCAM export")
    convert.add_argument("--docker-image", default="sophgo/tpuc_dev:latest", help="TPU-MLIR Docker image")
    convert.add_argument("--chip", default="cv181x", help="Target Sophgo chip for MaixCAM")

    sub.add_parser("gui", help="Launch the lightweight Tkinter desktop UI")
    sub.add_parser("qt", help="Launch the PySide6 desktop UI module")

    args = parser.parse_args()

    if args.command == "validate":
        report = validate_dataset(args.root, args.classes)
        print(
            f"images={report.images} labels={report.labels} "
            f"missing={len(report.missing_labels)} malformed={len(report.malformed_labels)} ok={report.ok}"
        )
        if report.missing_labels:
            print("Missing labels:")
            print("\n".join(report.missing_labels))
        if report.malformed_labels:
            print("Malformed labels:")
            print("\n".join(report.malformed_labels))
        if not report.ok:
            raise SystemExit(1)
    elif args.command == "split":
        report = split_annotated_dataset(args.root, args.names, val_fraction=args.val_fraction, seed=args.seed)
        print(
            f"source={report.source_images} train={report.train_images} "
            f"val={report.val_images} skipped_unlabeled={len(report.skipped_unlabeled)} yaml={report.yaml_path}"
        )
    elif args.command == "make-yaml":
        print(make_dataset_yaml(args.root, args.names, args.output))
    elif args.command == "train":
        device = args.device or detect_training_device()
        train(
            TrainingConfig(
                model=args.model,
                data=args.data,
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                patience=args.patience,
                device=device,
                workers=args.workers,
                project=args.project,
                name=args.name,
            )
        )
    elif args.command == "export":
        is_maix = args.format in {ExportFormat.MAIXCAM.value, ExportFormat.CVIMODEL.value}
        if args.imgsz is None:
            imgsz: int | str | tuple[int, int] = (224, 320) if is_maix else 640
        elif str(args.imgsz).strip().isdigit():
            imgsz = int(str(args.imgsz).strip())
        elif is_maix:
            imgsz = str(args.imgsz).strip()
        else:
            parser.error("--imgsz must be an integer for non-MaixCAM formats")
        result = export_model(
            ExportConfig(
                model=args.model,
                format=args.format,
                imgsz=imgsz,
                opset=args.opset,
                simplify=not args.no_simplify,
                device=args.device,
                quantize=args.quantize,
                calib_dataset=args.calib_dataset,
                calib_num=args.calib_num,
                output_dir=args.output_dir,
                docker_image=args.docker_image,
                chip=args.chip,
            )
        )
        print(result)
    elif args.command == "gui":
        from app.tk_gui import main as gui_main

        gui_main()
    else:
        from app.qt_app import main as qt_main

        qt_main()


if __name__ == "__main__":
    main()
