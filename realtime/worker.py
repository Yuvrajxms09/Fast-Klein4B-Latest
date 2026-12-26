"""Serialized inference worker and deterministic CPU backend.

The worker deliberately owns all backend calls on one thread.  The Klein
pipeline contains mutable CUDA graph and step-reuse buffers, so a shared
pipeline must never be entered concurrently.
"""

from __future__ import annotations

import hashlib
import logging
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

logger = logging.getLogger(__name__)


class InferenceBackend(Protocol):
    """Minimal backend contract used by the serving runtime."""

    def initialize(self) -> None: ...

    def prepare_source(self, image: Any) -> Any: ...

    def render(self, prepared_source: Any, prompt: str) -> "BackendRender": ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class BackendRender:
    image: Any
    inference_wall_ms: float
    cuda_event_ms: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RenderJob:
    session_id: str
    base_generation: int
    revision: int
    prompt: str
    prepared_source: Any
    received_ns: int
    enqueued_ns: int

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.session_id, self.base_generation, self.revision)


@dataclass(frozen=True)
class RenderResult:
    job: RenderJob
    image: Any | None
    inference_wall_ms: float | None
    cuda_event_ms: float | None
    worker_start_ns: int
    inference_start_ns: int
    inference_end_ns: int
    completed_ns: int
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def timing(self) -> dict[str, Any]:
        return {
            "request_received_ns": self.job.received_ns,
            "enqueue_ns": self.job.enqueued_ns,
            "worker_start_ns": self.worker_start_ns,
            "inference_start_ns": self.inference_start_ns,
            "inference_end_ns": self.inference_end_ns,
            "completed_ns": self.completed_ns,
            "scheduling_delay_ms": (self.worker_start_ns - self.job.enqueued_ns)
            / 1_000_000,
            "inference_wall_ms": self.inference_wall_ms,
            "inference_cuda_ms": self.cuda_event_ms,
            **self.details,
        }


@dataclass(frozen=True)
class _PrepareCommand:
    image: Any
    future: Future[Any]


class InferenceWorker:
    """Own one backend and serialize fair, latest-wins render requests."""

    def __init__(
        self,
        backend: InferenceBackend | None = None,
        *,
        backend_factory: Callable[[], InferenceBackend] | None = None,
        on_result: Callable[[RenderResult], None] | None = None,
    ) -> None:
        if backend is None and backend_factory is None:
            raise ValueError("backend or backend_factory is required")
        if backend is not None and backend_factory is not None:
            raise ValueError("backend and backend_factory are mutually exclusive")
        self._backend = backend
        self._backend_factory = backend_factory
        self._on_result = on_result
        self._control: queue.Queue[_PrepareCommand] = queue.Queue()
        self._pending: dict[str, RenderJob] = {}
        self._ready_sessions: deque[str] = deque()
        self._ready_set: set[str] = set()
        self._active_job: RenderJob | None = None
        self._condition = threading.Condition()
        self._stop = False
        self._started = False
        self._owner: threading.Thread | None = None
        self._backend_ready = threading.Event()
        self._startup_error: BaseException | None = None
        self.dropped_replacements = 0
        self.completed_requests = 0
        self.failed_requests = 0

    def start(self) -> None:
        with self._condition:
            if self._started:
                return
            self._started = True
            self._owner = threading.Thread(
                target=self._run,
                name="klein-realtime-gpu-owner",
                daemon=True,
            )
            self._owner.start()
        self._backend_ready.wait()
        if self._startup_error is not None:
            raise RuntimeError(
                "realtime backend initialization failed"
            ) from self._startup_error

    def _run(self) -> None:
        try:
            if self._backend is None:
                assert self._backend_factory is not None
                self._backend = self._backend_factory()
            self._backend.initialize()
        except BaseException as exc:  # surface the original exception from start()
            self._startup_error = exc
            self._backend_ready.set()
            return
        self._backend_ready.set()

        while True:
            command = self._take_control_nowait()
            if command is not None:
                self._run_prepare(command)
                continue
            job = self._take_job()
            if job is None:
                with self._condition:
                    if self._stop and not self._pending and self._control.empty():
                        break
                continue
            self._run_job(job)

        backend = self._backend
        if backend is not None:
            try:
                backend.close()
            except Exception:
                logger.exception("realtime backend cleanup failed")

    def _take_control_nowait(self) -> _PrepareCommand | None:
        try:
            return self._control.get_nowait()
        except queue.Empty:
            return None

    def _take_job(self) -> RenderJob | None:
        with self._condition:
            while not self._stop and not self._pending and self._control.empty():
                self._condition.wait()
            if self._stop and not self._pending and self._control.empty():
                return None
            if self._control.empty() and self._pending:
                while self._ready_sessions:
                    session_id = self._ready_sessions.popleft()
                    self._ready_set.discard(session_id)
                    job = self._pending.pop(session_id, None)
                    if job is not None:
                        self._active_job = job
                        return job
            return None

    def _run_prepare(self, command: _PrepareCommand) -> None:
        try:
            assert self._backend is not None
            command.future.set_result(self._backend.prepare_source(command.image))
        except BaseException as exc:
            command.future.set_exception(exc)

    def _run_job(self, job: RenderJob) -> None:
        worker_start_ns = time.monotonic_ns()
        inference_start_ns = worker_start_ns
        result: RenderResult
        try:
            assert self._backend is not None
            rendered = self._backend.render(job.prepared_source, job.prompt)
            inference_end_ns = time.monotonic_ns()
            result = RenderResult(
                job=job,
                image=rendered.image,
                inference_wall_ms=rendered.inference_wall_ms,
                cuda_event_ms=rendered.cuda_event_ms,
                worker_start_ns=worker_start_ns,
                inference_start_ns=inference_start_ns,
                inference_end_ns=inference_end_ns,
                completed_ns=inference_end_ns,
                details=dict(rendered.details),
            )
            self.completed_requests += 1
        except Exception as exc:
            completed_ns = time.monotonic_ns()
            self.failed_requests += 1
            result = RenderResult(
                job=job,
                image=None,
                inference_wall_ms=None,
                cuda_event_ms=None,
                worker_start_ns=worker_start_ns,
                inference_start_ns=inference_start_ns,
                inference_end_ns=completed_ns,
                completed_ns=completed_ns,
                error=f"{type(exc).__name__}: {exc}",
            )
            logger.exception("realtime inference failed for %s", job.key)
        finally:
            with self._condition:
                self._active_job = None
                self._condition.notify_all()
        if self._on_result is not None:
            try:
                self._on_result(result)
            except Exception:
                logger.exception("realtime result callback failed for %s", job.key)

    def submit(self, job: RenderJob) -> bool:
        """Replace a session's pending job; return false for a duplicate active job."""
        self.start()
        with self._condition:
            if self._stop:
                raise RuntimeError("realtime worker is closed")
            active = self._active_job
            if (
                active is not None
                and active.key == job.key
                and active.prompt == job.prompt
            ):
                return False
            previous = self._pending.get(job.session_id)
            if previous is not None:
                self.dropped_replacements += 1
            self._pending[job.session_id] = job
            if job.session_id not in self._ready_set:
                self._ready_sessions.append(job.session_id)
                self._ready_set.add(job.session_id)
            self._condition.notify()
        return True

    def set_result_callback(
        self, callback: Callable[[RenderResult], None] | None
    ) -> None:
        """Install the container-local dispatcher after the worker has started."""
        self._on_result = callback

    def cancel_session(self, session_id: str) -> None:
        with self._condition:
            if session_id in self._pending:
                self._pending.pop(session_id, None)
                self.dropped_replacements += 1
            self._ready_set.discard(session_id)
            self._condition.notify_all()

    def prepare_source(self, image: Any, *, timeout: float = 120.0) -> Any:
        """Prepare a committed source on the owner thread, synchronously to the caller."""
        self.start()
        if threading.current_thread() is self._owner:
            assert self._backend is not None
            return self._backend.prepare_source(image)
        future: Future[Any] = Future()
        self._control.put(_PrepareCommand(image=image, future=future))
        with self._condition:
            self._condition.notify()
        return future.result(timeout=timeout)

    def active_job(self) -> RenderJob | None:
        with self._condition:
            return self._active_job

    def pending_count(self) -> int:
        with self._condition:
            return len(self._pending)

    def close(self) -> None:
        with self._condition:
            if not self._started or self._stop:
                return
            self._stop = True
            self._pending.clear()
            self._ready_sessions.clear()
            self._ready_set.clear()
            self._condition.notify_all()
        if self._owner is not None and self._owner is not threading.current_thread():
            self._owner.join(timeout=30.0)


class SimulationBackend:
    """CPU-only opt-in backend used by tests and browser benchmark runs."""

    backend_name = "cpu-simulation"

    def __init__(self, *, delay_ms: float = 65.0) -> None:
        self.delay_ms = delay_ms
        self.active_calls = 0
        self.max_active_calls = 0
        self.call_count = 0

    def initialize(self) -> None:
        return None

    def prepare_source(self, image: Any) -> Any:
        return image.copy() if hasattr(image, "copy") else image

    def render(self, prepared_source: Any, prompt: str) -> BackendRender:
        started = time.perf_counter()
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)
        self.call_count += 1
        try:
            time.sleep(max(0.0, self.delay_ms) / 1000.0)
            output = (
                prepared_source.copy()
                if hasattr(prepared_source, "copy")
                else prepared_source
            )
            try:
                from PIL import ImageDraw

                digest = hashlib.sha256(prompt.encode("utf-8")).digest()
                width, height = output.size
                x = digest[0] % max(1, width - 24)
                y = digest[1] % max(1, height - 24)
                color = tuple(digest[2:5])
                ImageDraw.Draw(output).rectangle((x, y, x + 23, y + 23), fill=color)
            except (ImportError, AttributeError):
                # Core scheduling tests can use a small fake image object.
                pass
            return BackendRender(
                image=output,
                inference_wall_ms=(time.perf_counter() - started) * 1000.0,
                details={
                    "backend": self.backend_name,
                    "simulated_delay_ms": self.delay_ms,
                },
            )
        finally:
            self.active_calls -= 1

    def close(self) -> None:
        return None
