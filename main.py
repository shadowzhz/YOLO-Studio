"""YOLO Studio 的统一启动入口。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _relaunch_in_project_venv() -> None:
    """Use a local environment without requiring shell activation.

    Respect explicitly selected virtual environments.
    Check sys.prefix, not the executable's resolved path: POSIX virtual
    environments often symlink their Python executable to the system Python.
    """
    if sys.prefix != sys.base_prefix:
        return

    root = Path(_ROOT)
    for name in (".venv", "venv"):
        environment = root / name
        if not (environment / "pyvenv.cfg").is_file():
            continue
        executable = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        if executable.is_file():
            os.execv(str(executable), [str(executable), str(root / "main.py"), *sys.argv[1:]])
            return


def _launch_docker_gui() -> None:
    """Open the Linux desktop through Docker when started with system Python."""
    if sys.argv[1:] or sys.platform != "linux":
        return
    if sys.prefix != sys.base_prefix:
        return

    script = Path(_ROOT) / "scripts" / "run_gui.sh"
    if script.is_file():
        os.execvp("bash", ["bash", str(script)])


def _uses_bundled_python() -> bool:
    """识别便携包内置的 Windows 或 Linux Python。"""
    runtime = Path(_ROOT) / "runtime"
    python_dir = Path(sys.executable).parent.resolve()
    return python_dir in (runtime, runtime / "bin")


def _start_desktop() -> None:
    """导入并启动桌面端，让便携版能记录导入阶段的错误。"""
    from app.qt_app import run_desktop

    run_desktop()


def main(argv: list[str] | None = None) -> None:
    """无参数时打开桌面界面，有参数时执行命令行任务。"""
    args = sys.argv[1:] if argv is None else argv
    data_root = None
    if _uses_bundled_python():
        from app.portable_runtime import configure_portable_runtime

        data_root = configure_portable_runtime(Path(_ROOT))
    elif argv is None and os.environ.get("YOLO_STUDIO_IN_DOCKER") != "1":
        _relaunch_in_project_venv()
        _launch_docker_gui()

    if args:
        from app.cli import run_cli

        run_cli(args)
        return

    if data_root is None:
        _start_desktop()
        return

    from app.portable_runtime import run_with_launch_log

    run_with_launch_log(data_root, _start_desktop)


if __name__ == "__main__":
    main()
