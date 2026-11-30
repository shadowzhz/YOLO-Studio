"""轻量级 Tkinter 桌面训练入口。"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from collections.abc import Callable
from tkinter import filedialog, messagebox, ttk

from app.training import TrainingConfig, train


class App(tk.Tk):
    """基于 Tkinter 的极简 YOLO 训练窗口。"""

    def __init__(self) -> None:
        super().__init__()
        self.title("YOLO Studio")
        self.geometry("720x420")
        self._events: queue.Queue[str] = queue.Queue()
        self.model = tk.StringVar(value="yolo11n.pt")
        self.data = tk.StringVar(value="data.yaml")
        self._build()
        self.after(100, self._drain_events)

    def _build(self) -> None:
        panel = ttk.Frame(self, padding=16)
        panel.pack(fill="both", expand=True)
        fields = [("训练模型", self.model), ("数据集 YAML", self.data)]
        for row, (title, variable) in enumerate(fields):
            ttk.Label(panel, text=title).grid(row=row, column=0, sticky="w", pady=6)
            ttk.Entry(panel, textvariable=variable, width=72).grid(row=row, column=1, sticky="ew", pady=6)
            if title == "数据集 YAML":
                ttk.Button(panel, text="浏览", command=lambda v=variable, t=title: self._browse(v, t)).grid(
                    row=row, column=2, padx=(8, 0)
                )
        panel.columnconfigure(1, weight=1)
        actions = ttk.Frame(panel)
        actions.grid(row=len(fields), column=0, columnspan=3, sticky="ew", pady=(18, 8))
        ttk.Button(actions, text="开始训练", command=lambda: self._run(self._train)).pack(side="left")
        self.status = tk.StringVar(value="就绪")
        ttk.Label(panel, textvariable=self.status).grid(row=len(fields) + 1, column=0, columnspan=3, sticky="w", pady=12)

    def _browse(self, variable: tk.StringVar, title: str) -> None:
        if title == "数据集 YAML":
            selected = filedialog.askopenfilename(filetypes=[("YAML", "*.yaml *.yml"), ("All files", "*.*")])
        else:
            selected = filedialog.askdirectory()
        if selected:
            variable.set(selected)

    def _run(self, function: Callable[[], str]) -> None:
        threading.Thread(target=self._worker, args=(function,), daemon=True).start()

    def _worker(self, function: Callable[[], str]) -> None:
        try:
            result = function()
            self._events.put(f"完成：{result}")
        except Exception as exc:
            self._events.put(f"错误：{exc}")

    def _train(self) -> str:
        if not self.data.get():
            raise ValueError("请先选择数据集 YAML")
        train(TrainingConfig(model=self.model.get(), data=self.data.get()))
        return "训练已启动"

    def _drain_events(self) -> None:
        try:
            while True:
                message = self._events.get_nowait()
                self.status.set(message)
                if message.startswith("错误："):
                    messagebox.showerror("YOLO Studio", message[3:].strip())
        except queue.Empty:
            pass
        self.after(100, self._drain_events)


def main() -> None:
    """启动 Tkinter 桌面界面主循环。"""
    App().mainloop()


if __name__ == "__main__":
    main()
