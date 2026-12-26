"""Per-browser edit state and latest-wins revision management."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from realtime.worker import InferenceWorker, RenderJob, RenderResult


@dataclass(frozen=True)
class SessionEvent:
    kind: str
    base_generation: int
    revision: int
    image: Any | None = None
    prompt: str = ""
    final: bool = False
    accepted: bool = False
    accepted_base_generation: int | None = None
    timing: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    history_depth: int = 0


@dataclass
class _HistoryEntry:
    image: Any
    prompt: str


def _copy_image(image: Any) -> Any:
    if not hasattr(image, "copy"):
        return image
    copied = image.copy()
    if getattr(image, "_realtime_prepared", False):
        copied._realtime_prepared = True
    return copied


class EditingSession:
    """A single editing timeline backed by one shared serialized worker."""

    def __init__(
        self,
        worker: InferenceWorker,
        *,
        session_id: str | None = None,
        on_event: Callable[[SessionEvent], None] | None = None,
        history_limit: int = 10,
        max_prompt_chars: int = 512,
    ) -> None:
        self.worker = worker
        self.session_id = session_id or uuid.uuid4().hex
        self.on_event = on_event
        self.history_limit = max(1, history_limit)
        self.max_prompt_chars = max_prompt_chars
        self._lock = threading.RLock()
        self._closed = False
        self._ready = False
        self._preparing = False
        self._accepted_image: Any | None = None
        self._prepared_source: Any | None = None
        self._base_generation = 0
        self._draft_revision = 0
        self._draft_prompt = ""
        self._candidate: RenderResult | None = None
        self._commit_target: tuple[int, int, str] | None = None
        self._committing = False
        self._deferred_prompt: tuple[str, int, int] | None = None
        self._history: deque[_HistoryEntry] = deque(maxlen=self.history_limit)
        self.last_activity_ns = time.monotonic_ns()
        self.dropped_results = 0
        self.coalesced_edits = 0

    def _touch(self) -> None:
        self.last_activity_ns = time.monotonic_ns()

    def _emit(self, event: SessionEvent) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def _error(self, message: str, *, revision: int | None = None) -> None:
        with self._lock:
            base = self._base_generation
            rev = self._draft_revision if revision is None else revision
        self._emit(
            SessionEvent(
                kind="error", base_generation=base, revision=rev, error=message
            )
        )

    def _validate_base(self, base_generation: int | None) -> bool:
        return base_generation is None or base_generation == self._base_generation

    def _make_job(self, *, received_ns: int) -> RenderJob:
        return RenderJob(
            session_id=self.session_id,
            base_generation=self._base_generation,
            revision=self._draft_revision,
            prompt=self._draft_prompt,
            prepared_source=self._prepared_source,
            received_ns=received_ns,
            enqueued_ns=time.monotonic_ns(),
        )

    async def upload(self, image: Any) -> None:
        """Install a new source image and prepare it exactly once on the worker."""
        with self._lock:
            self._ensure_open()
            self._base_generation += 1
            generation = self._base_generation
            self._draft_revision = 0
            self._ready = False
            self._preparing = True
            self._accepted_image = _copy_image(image)
            self._prepared_source = None
            self._draft_prompt = ""
            self._candidate = None
            self._commit_target = None
            self._committing = False
            self._deferred_prompt = None
            self._history.clear()
            self._touch()
            self.worker.cancel_session(self.session_id)
        try:
            import asyncio

            prepared = await asyncio.to_thread(
                self.worker.prepare_source, self._accepted_image
            )
        except Exception as exc:
            with self._lock:
                self._preparing = False
            self._error(f"source preparation failed: {exc}")
            raise
        with self._lock:
            if self._closed or generation != self._base_generation:
                return
            self._prepared_source = prepared
            self._preparing = False
            self._ready = True
            self._touch()
            event = SessionEvent(
                kind="ready",
                base_generation=self._base_generation,
                revision=self._draft_revision,
                history_depth=0,
            )
        self._emit(event)

    def edit(
        self,
        prompt: str,
        *,
        base_generation: int | None = None,
        client_revision: int | None = None,
        received_ns: int | None = None,
    ) -> bool:
        """Accept a complete prompt state and replace any pending render."""
        prompt = prompt.strip()
        if len(prompt) > self.max_prompt_chars:
            self._error(f"prompt exceeds {self.max_prompt_chars} characters")
            return False
        with self._lock:
            self._ensure_open()
            self._touch()
            if not self._validate_base(base_generation):
                self.dropped_results += 1
                return False
            if self._committing:
                self._deferred_prompt = (
                    prompt,
                    client_revision
                    if client_revision is not None
                    else self._draft_revision + 1,
                    received_ns or time.monotonic_ns(),
                )
                self.coalesced_edits += 1
                return True
            if client_revision is not None and client_revision <= self._draft_revision:
                return False
            if prompt == self._draft_prompt and self._candidate is not None:
                return False
            if not self._ready:
                self._error("source is not ready")
                return False
            self._draft_revision = (
                client_revision
                if client_revision is not None
                else self._draft_revision + 1
            )
            self._draft_prompt = prompt
            self._candidate = None
            self._commit_target = None
            self._committing = False
            self._deferred_prompt = None
            self.worker.cancel_session(self.session_id)
            if not prompt:
                event = SessionEvent(
                    kind="cleared",
                    base_generation=self._base_generation,
                    revision=self._draft_revision,
                )
                self._emit(event)
                return True
            job = self._make_job(received_ns=received_ns or time.monotonic_ns())
        self.worker.submit(job)
        return True

    async def accept(
        self,
        *,
        base_generation: int | None = None,
        revision: int | None = None,
        received_ns: int | None = None,
    ) -> bool:
        """Accept exactly the requested revision, scheduling it if necessary."""
        with self._lock:
            self._ensure_open()
            self._touch()
            if not self._validate_base(base_generation):
                return False
            target_revision = self._draft_revision if revision is None else revision
            if target_revision != self._draft_revision or not self._draft_prompt:
                return False
            candidate = self._candidate
            self._commit_target = (
                self._base_generation,
                target_revision,
                self._draft_prompt,
            )
            self._committing = True
            if candidate is not None and candidate.job.revision == target_revision:
                pass
            else:
                job = self._make_job(received_ns=received_ns or time.monotonic_ns())
                candidate = None
        if candidate is None:
            self.worker.submit(job)
            return True
        await self._commit_async(candidate)
        return True

    def escape(self, *, base_generation: int | None = None) -> bool:
        with self._lock:
            self._ensure_open()
            if not self._validate_base(base_generation):
                return False
            if self._committing:
                self._deferred_prompt = (
                    "",
                    self._draft_revision + 1,
                    time.monotonic_ns(),
                )
                return True
            self._draft_revision = 0
            self._draft_prompt = ""
            self._candidate = None
            self._commit_target = None
            self._committing = False
            self._deferred_prompt = None
            self.worker.cancel_session(self.session_id)
            self._touch()
            event = SessionEvent(
                kind="cleared",
                base_generation=self._base_generation,
                revision=self._draft_revision,
            )
        self._emit(event)
        return True

    async def undo(self, *, base_generation: int | None = None) -> bool:
        with self._lock:
            self._ensure_open()
            if (
                self._committing
                or not self._validate_base(base_generation)
                or not self._history
            ):
                return False
            entry = self._history.pop()
            self._base_generation += 1
            generation = self._base_generation
            self._draft_revision = 0
            self._draft_prompt = ""
            self._candidate = None
            self._commit_target = None
            self._committing = False
            self._accepted_image = _copy_image(entry.image)
            self._prepared_source = None
            self._preparing = True
            self._ready = False
            self.worker.cancel_session(self.session_id)
            self._touch()
            image = self._accepted_image
        try:
            import asyncio

            prepared = await asyncio.to_thread(self.worker.prepare_source, image)
        except Exception as exc:
            with self._lock:
                self._preparing = False
            self._error(f"undo preparation failed: {exc}")
            raise
        with self._lock:
            if self._closed or generation != self._base_generation:
                return False
            self._prepared_source = prepared
            self._preparing = False
            self._ready = True
            self._touch()
            event = SessionEvent(
                kind="preview",
                base_generation=self._base_generation,
                revision=self._draft_revision,
                image=_copy_image(self._accepted_image),
                final=True,
                accepted=True,
                accepted_base_generation=self._base_generation,
                history_depth=len(self._history),
            )
        self._emit(event)
        return True

    def _begin_commit(self, result: RenderResult) -> tuple[Any, int] | None:
        with self._lock:
            if self._closed or result.image is None:
                return None
            if result.job.base_generation != self._base_generation:
                self.dropped_results += 1
                return None
            if (
                result.job.revision != self._draft_revision
                or result.job.prompt != self._draft_prompt
            ):
                self.dropped_results += 1
                return None
            if self._commit_target != (
                self._base_generation,
                result.job.revision,
                result.job.prompt,
            ):
                return None
            if self._accepted_image is None:
                return None
            self._history.append(
                _HistoryEntry(_copy_image(self._accepted_image), self._draft_prompt)
            )
            self._accepted_image = _copy_image(result.image)
            self._base_generation += 1
            new_generation = self._base_generation
            self._draft_revision = 0
            self._draft_prompt = ""
            self._candidate = None
            self._commit_target = None
            self._committing = True
            self._prepared_source = None
            self._preparing = True
            self._ready = False
            self.worker.cancel_session(self.session_id)
            self._touch()
            return _copy_image(self._accepted_image), new_generation

    def _finish_commit(
        self,
        result: RenderResult,
        prepared: Any,
        image: Any,
        generation: int,
    ) -> None:
        with self._lock:
            if self._closed or generation != self._base_generation:
                return
            self._prepared_source = prepared
            self._preparing = False
            self._ready = True
            deferred = self._deferred_prompt
            self._deferred_prompt = None
            self._committing = False
            self._touch()
            event = SessionEvent(
                kind="preview",
                base_generation=generation,
                revision=result.job.revision,
                image=image,
                prompt=result.job.prompt,
                final=True,
                accepted=True,
                accepted_base_generation=generation,
                timing=result.timing,
                history_depth=len(self._history),
            )
        self._emit(event)
        if deferred is not None and deferred[0]:
            prompt, revision, received_ns = deferred
            with self._lock:
                if self._closed or not self._ready:
                    return
                self._draft_prompt = prompt
                self._draft_revision = max(1, revision)
                self._candidate = None
                job = self._make_job(received_ns=received_ns)
            self.worker.submit(job)

    def _commit_from_worker(self, result: RenderResult) -> bool:
        begun = self._begin_commit(result)
        if begun is None:
            return False
        image, generation = begun
        try:
            prepared = self.worker.prepare_source(image)
        except Exception as exc:
            with self._lock:
                self._committing = False
            self._error(f"committed source preparation failed: {exc}")
            return False
        self._finish_commit(result, prepared, image, generation)
        return True

    async def _commit_async(self, result: RenderResult) -> None:
        begun = self._begin_commit(result)
        if begun is None:
            return
        image, generation = begun
        import asyncio

        prepared = await asyncio.to_thread(self.worker.prepare_source, image)
        self._finish_commit(result, prepared, image, generation)

    def _on_result(self, result: RenderResult) -> None:
        with self._lock:
            if self._closed:
                return
            matches = (
                result.job.base_generation == self._base_generation
                and result.job.revision == self._draft_revision
                and result.job.prompt == self._draft_prompt
            )
            commit_matches = self._commit_target == (
                result.job.base_generation,
                result.job.revision,
                result.job.prompt,
            )
            if not matches:
                self.dropped_results += 1
                return
            if result.error is not None:
                if commit_matches:
                    self._commit_target = None
                    self._committing = False
                self._emit(
                    SessionEvent(
                        kind="error",
                        base_generation=self._base_generation,
                        revision=self._draft_revision,
                        error=result.error,
                        timing=result.timing,
                    )
                )
                return
        if commit_matches:
            self._commit_from_worker(result)
            return
        with self._lock:
            if self._closed or not matches:
                self.dropped_results += 1
                return
            self._candidate = result
            event = SessionEvent(
                kind="preview",
                base_generation=self._base_generation,
                revision=result.job.revision,
                image=result.image,
                prompt=result.job.prompt,
                timing=result.timing,
            )
        self._emit(event)

    def accepted_image(self) -> Any:
        with self._lock:
            self._ensure_open()
            if self._accepted_image is None:
                raise RuntimeError("session has no accepted image")
            return _copy_image(self._accepted_image)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "session_id": self.session_id,
                "ready": self._ready,
                "preparing": self._preparing,
                "base_generation": self._base_generation,
                "revision": self._draft_revision,
                "draft_prompt": self._draft_prompt,
                "history_depth": len(self._history),
                "has_candidate": self._candidate is not None,
                "commit_pending": self._commit_target is not None or self._committing,
                "dropped_results": self.dropped_results,
                "coalesced_edits": self.coalesced_edits,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._accepted_image = None
            self._prepared_source = None
            self._candidate = None
            self._commit_target = None
            self.worker.cancel_session(self.session_id)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("session is closed")


class SessionManager:
    """Bounded in-process session registry with idle cleanup."""

    def __init__(
        self,
        worker: InferenceWorker,
        *,
        max_sessions: int = 32,
        history_limit: int = 10,
    ) -> None:
        self.worker = worker
        self.max_sessions = max_sessions
        self.history_limit = history_limit
        self._sessions: dict[str, EditingSession] = {}
        self._lock = threading.RLock()
        self.worker.set_result_callback(self._dispatch_result)

    def _dispatch_result(self, result: RenderResult) -> None:
        with self._lock:
            session = self._sessions.get(result.job.session_id)
        if session is not None:
            session._on_result(result)

    def create(
        self,
        *,
        on_event: Callable[[SessionEvent], None] | None = None,
        max_prompt_chars: int = 512,
    ) -> EditingSession:
        with self._lock:
            if len(self._sessions) >= self.max_sessions:
                raise RuntimeError("maximum realtime sessions reached")
            session = EditingSession(
                self.worker,
                on_event=on_event,
                history_limit=self.history_limit,
                max_prompt_chars=max_prompt_chars,
            )
            self._sessions[session.session_id] = session
            return session

    def remove(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            session.close()

    def cleanup_idle(self, idle_seconds: float) -> int:
        cutoff = time.monotonic_ns() - int(idle_seconds * 1_000_000_000)
        with self._lock:
            expired = [
                session_id
                for session_id, session in self._sessions.items()
                if session.last_activity_ns < cutoff
            ]
        for session_id in expired:
            self.remove(session_id)
        return len(expired)

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)
