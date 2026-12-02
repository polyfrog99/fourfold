"""Background jobs that keep the interface responsive, with progress and cancellation."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QRunnable, Signal, QThreadPool


class _Signals(QObject):
    progress = Signal(float)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()


class Job(QRunnable):
    """Runs ``fn(progress=..., cancelled=...)`` on a worker thread."""

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = _Signals()
        self._cancel = False
        self.setAutoDelete(False)

    def cancel(self):
        self._cancel = True

    def is_cancelled(self):
        return self._cancel

    def run(self):
        try:
            res = self.fn(*self.args, progress=self.signals.progress.emit, cancelled=self.is_cancelled, **self.kwargs)
        except InterruptedError:
            self.signals.cancelled.emit()
        except MemoryError:
            self.signals.failed.emit("Ran out of memory. Try closing other programs or exporting at a smaller size.")
        except Exception as exc:  # report a readable message, keep the trace for the log
            traceback.print_exc()
            self.signals.failed.emit(str(exc) or exc.__class__.__name__)
        else:
            self.signals.finished.emit(res)


def start(job: Job):
    QThreadPool.globalInstance().start(job)
    return job
