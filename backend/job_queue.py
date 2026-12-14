"""Bound the local application to one active processing job."""
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore


class QueueFull(RuntimeError):
    pass


class JobQueue:
    def __init__(self, limit=8):
        self._slots = BoundedSemaphore(limit)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="auto-labeling-jobs")

    def submit(self, operation, *args):
        if not self._slots.acquire(blocking=False):
            raise QueueFull("Очередь заполнена. Дождитесь завершения одной из задач")
        try:
            future = self._worker.submit(operation, *args)
        except RuntimeError:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return future
