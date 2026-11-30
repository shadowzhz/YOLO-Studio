"""应用级串行后台任务队列，支持显式协作式取消。"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event, Lock


@dataclass(frozen=True)
class _ScheduledTask:
    """已提交任务的取消令牌与可选停止事件。"""

    token: Event
    stop_event: Event | None


class TaskManager:
    """单工作线程串行任务管理器，通过显式注入供各页面共享。"""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo-task")
        self._lock = Lock()
        self._jobs: dict[object, _ScheduledTask] = {}
        self._closing = False

    @property
    def busy(self) -> bool:
        """当前是否有任何后台任务正在排队或执行。"""
        with self._lock:
            return bool(self._jobs)

    def is_owner_busy(self, owner: object) -> bool:
        """判断指定页面是否仍有未结束的后台任务。"""
        with self._lock:
            return owner in self._jobs

    def submit(
        self,
        owner: object,
        target: Callable[[], None],
        *,
        stop_event: Event | None = None,
        on_status: Callable[[str], None] | None = None,
        on_cancel: Callable[[], None] | None = None,
    ) -> None:
        """将无参任务函数提交到串行队列。"""
        token = Event()
        with self._lock:
            if self._closing:
                raise RuntimeError("任务管理器正在关闭")
            if owner in self._jobs:
                raise RuntimeError("该页面仍有任务未结束")
            self._jobs[owner] = _ScheduledTask(token=token, stop_event=stop_event)

        if on_status is not None:
            on_status("任务已排队，等待其他后台任务结束")

        def run() -> None:
            try:
                if token.is_set():
                    if on_cancel is not None:
                        on_cancel()
                    return
                if on_status is not None:
                    on_status("后台任务开始")
                target()
            finally:
                with self._lock:
                    self._jobs.pop(owner, None)

        self._pool.submit(run)

    def cancel(self, owner: object) -> None:
        """取消指定页面当前排队或运行中的任务。"""
        with self._lock:
            job = self._jobs.get(owner)
        if job is None:
            return
        job.token.set()
        if job.stop_event is not None:
            job.stop_event.set()

    def shutdown(self) -> None:
        """窗口关闭时取消全部任务并释放线程池。"""
        with self._lock:
            self._closing = True
            owners = list(self._jobs)
        for owner in owners:
            self.cancel(owner)
        self._pool.shutdown(wait=False)
