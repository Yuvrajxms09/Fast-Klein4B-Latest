"""FastAPI WebSocket application for prompt-only live image editing."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import secrets
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    from fastapi import WebSocket as _FastAPIWebSocket
except ImportError:  # core/session tests do not require the ASGI dependency
    _FastAPIWebSocket = Any  # type: ignore[misc,assignment]

from realtime.protocol import (
    JPEG_QUALITY,
    MAX_WEBSOCKET_MESSAGE_BYTES,
    UPLOAD_CHUNK_BYTES,
    pack_binary,
)
from realtime.session import EditingSession, SessionEvent, SessionManager
from realtime.worker import InferenceWorker, SimulationBackend

logger = logging.getLogger(__name__)


def _worker_is_simulated(worker: InferenceWorker | None) -> bool:
    backend = getattr(worker, "_backend", None)
    return getattr(backend, "backend_name", None) == "cpu-simulation"


@dataclass(frozen=True)
class RealtimeConfig:
    width: int = 576
    height: int = 384
    jpeg_quality: int = JPEG_QUALITY
    max_prompt_chars: int = 512
    max_upload_bytes: int = 12 * 1024 * 1024
    max_upload_pixels: int = 20_000_000
    max_sessions: int = 32
    history_limit: int = 10
    max_unacknowledged_previews: int = 2
    idle_session_seconds: float = 30 * 60
    max_upload_chunk_bytes: int = UPLOAD_CHUNK_BYTES
    max_messages_per_second: int = 240
    max_edit_messages_per_second: int = 120
    auth_token: str | None = None
    allowed_origins: frozenset[str] = frozenset()
    metrics_jsonl: str | None = None

    @classmethod
    def from_environment(cls) -> "RealtimeConfig":
        origin_text = os.environ.get("REALTIME_ALLOWED_ORIGINS", "")
        origins = frozenset(
            item.strip() for item in origin_text.split(",") if item.strip()
        )
        return cls(
            auth_token=os.environ.get("REALTIME_AUTH_TOKEN") or None,
            allowed_origins=origins,
            metrics_jsonl=os.environ.get("REALTIME_METRICS_JSONL") or None,
        )


class MetricsRecorder:
    """In-memory server records with optional JSONL persistence."""

    def __init__(self, path: str | None = None) -> None:
        self._path = Path(path) if path else None
        self._lock = threading.Lock()
        self.records: list[dict[str, Any]] = []

    def add(self, record: dict[str, Any]) -> None:
        with self._lock:
            self.records.append(record)
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as output:
                    output.write(
                        json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n"
                    )


@dataclass(frozen=True)
class _WireMessage:
    kind: str
    payload: Any


def _encode_jpeg(image: Any, quality: int) -> bytes:
    output = io.BytesIO()
    image.convert("RGB").save(
        output,
        format="JPEG",
        quality=quality,
        optimize=False,
        progressive=False,
    )
    return output.getvalue()


def _encode_png(image: Any) -> bytes:
    output = io.BytesIO()
    image.convert("RGB").save(output, format="PNG", optimize=False)
    return output.getvalue()


class _OutboundChannel:
    """One sender with two in-flight previews and one replaceable pending frame."""

    def __init__(
        self,
        *,
        loop: asyncio.AbstractEventLoop,
        config: RealtimeConfig,
        on_send: Callable[[SessionEvent, dict[str, Any]], None],
    ) -> None:
        self.loop = loop
        self.config = config
        self.on_send = on_send
        self.condition = asyncio.Condition()
        self.controls: deque[_WireMessage] = deque(maxlen=32)
        self.pending_preview: SessionEvent | None = None
        self.unacknowledged: dict[tuple[int, int], SessionEvent] = {}
        self.coalesced_count = 0
        self.closed = False

    def offer_event(self, event: SessionEvent) -> None:
        if self.closed:
            return
        if event.kind == "preview":
            if self.pending_preview is not None:
                self.coalesced_count += 1
            if (
                self.pending_preview is not None
                and not event.accepted
                and event.base_generation == self.pending_preview.base_generation
                and event.revision <= self.pending_preview.revision
            ):
                return
            self.pending_preview = event
        else:
            self.controls.append(_WireMessage("json", self._event_json(event)))
        self.loop.create_task(self._notify())

    def offer_json(self, payload: dict[str, Any]) -> None:
        if self.closed:
            return
        self.controls.append(_WireMessage("json", payload))
        self.loop.create_task(self._notify())

    def offer_bytes(self, payload: bytes) -> None:
        if self.closed:
            return
        self.controls.append(_WireMessage("bytes", payload))
        self.loop.create_task(self._notify())

    async def _notify(self) -> None:
        async with self.condition:
            self.condition.notify_all()

    def acknowledge(self, base_generation: int, revision: int) -> None:
        self.unacknowledged.pop((base_generation, revision), None)
        self.loop.create_task(self._notify())

    def close(self) -> None:
        self.closed = True
        self.loop.create_task(self._notify())

    @staticmethod
    def _event_json(event: SessionEvent) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": event.kind,
            "base_generation": event.base_generation,
            "revision": event.revision,
            "history_depth": event.history_depth,
        }
        if event.error:
            payload["error"] = event.error
        if event.accepted:
            payload["accepted"] = True
            payload["accepted_base_generation"] = event.accepted_base_generation
        if event.timing:
            payload["timing"] = event.timing
        return payload

    async def send_loop(self, websocket: Any) -> None:
        while True:
            async with self.condition:
                await self.condition.wait_for(
                    lambda: (
                        self.closed
                        or self.controls
                        or (
                            self.pending_preview is not None
                            and len(self.unacknowledged)
                            < self.config.max_unacknowledged_previews
                        )
                    )
                )
                if self.closed and not self.controls and self.pending_preview is None:
                    return
                if self.controls:
                    message = self.controls.popleft()
                else:
                    event = self.pending_preview
                    assert event is not None
                    self.pending_preview = None
                    key = (event.base_generation, event.revision)
                    self.unacknowledged[key] = event
                    message = _WireMessage("preview", event)

            if message.kind == "json":
                await websocket.send_text(
                    json.dumps(message.payload, separators=(",", ":"))
                )
                continue
            if message.kind == "bytes":
                await websocket.send_bytes(message.payload)
                continue

            event = message.payload
            encode_start_ns = time.monotonic_ns()
            jpeg = await asyncio.to_thread(
                _encode_jpeg, event.image, self.config.jpeg_quality
            )
            encode_end_ns = time.monotonic_ns()
            metadata = {
                "type": "preview",
                "frame_type": "preview",
                "base_generation": event.base_generation,
                "revision": event.revision,
                "accepted": event.accepted,
                "accepted_base_generation": event.accepted_base_generation,
                "history_depth": event.history_depth,
                "width": self.config.width,
                "height": self.config.height,
                "jpeg_quality": self.config.jpeg_quality,
                "payload_bytes": len(jpeg),
                "server_jpeg_encode_start_ns": encode_start_ns,
                "server_jpeg_encode_end_ns": encode_end_ns,
                "timing": event.timing,
            }
            message_bytes = pack_binary(metadata, jpeg)
            send_start_ns = time.monotonic_ns()
            try:
                await websocket.send_bytes(message_bytes)
            except Exception:
                self.unacknowledged.pop((event.base_generation, event.revision), None)
                raise
            send_end_ns = time.monotonic_ns()
            self.on_send(
                event,
                {
                    "server_jpeg_encode_start_ns": encode_start_ns,
                    "server_jpeg_encode_end_ns": encode_end_ns,
                    "server_send_start_ns": send_start_ns,
                    "server_send_end_ns": send_end_ns,
                    "payload_bytes": len(message_bytes),
                    "coalesced_requests": self.coalesced_count,
                },
            )


class RealtimeService:
    def __init__(
        self,
        *,
        worker: InferenceWorker | None = None,
        backend_factory: Callable[[], Any] | None = None,
        config: RealtimeConfig | None = None,
        manage_worker: bool = True,
    ) -> None:
        self.config = config or RealtimeConfig.from_environment()
        self.worker = worker
        self.backend_factory = backend_factory
        self.manage_worker = manage_worker
        self.sessions: SessionManager | None = None
        self.metrics = MetricsRecorder(self.config.metrics_jsonl)
        self._cleanup_task: asyncio.Task[None] | None = None

    async def startup(self) -> None:
        if self.worker is None:
            self.worker = InferenceWorker(
                backend_factory=self.backend_factory or _default_backend_factory
            )
        self.worker.start()
        self.sessions = SessionManager(
            self.worker,
            max_sessions=self.config.max_sessions,
            history_limit=self.config.history_limit,
        )
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def shutdown(self) -> None:
        if self._cleanup_task is not None:
            self._cleanup_task.cancel()
            await asyncio.gather(self._cleanup_task, return_exceptions=True)
            self._cleanup_task = None
        if self.sessions is not None:
            self.sessions.cleanup_idle(0)
        if self.manage_worker and self.worker is not None:
            self.worker.close()

    async def _cleanup_loop(self) -> None:
        while True:
            await asyncio.sleep(60.0)
            if self.sessions is not None:
                self.sessions.cleanup_idle(self.config.idle_session_seconds)

    def record_send(self, event: SessionEvent, details: dict[str, Any]) -> None:
        record = {
            "base_generation": event.base_generation,
            "revision": event.revision,
            "accepted": event.accepted,
            **event.timing,
            **details,
        }
        self.metrics.add(record)


def _default_backend_factory() -> Any:
    if os.environ.get("REALTIME_SIMULATION", "1") != "0":
        return SimulationBackend(
            delay_ms=float(os.environ.get("REALTIME_SIMULATED_DELAY_MS", "65"))
        )
    from realtime.klein_backend import KleinBackend

    root = Path(
        os.environ.get("REALTIME_REPO_ROOT", Path(__file__).resolve().parent.parent)
    )
    inputs = root / "inputs"
    return KleinBackend(
        model_dir=os.environ.get(
            "REALTIME_MODEL_DIR", "/mnt/flux2-klein-4b-assets/flux2-klein-4b"
        ),
        cutlass_dir=os.environ.get("REALTIME_CUTLASS_DIR", "/root/cutlass"),
        taef2_cache_dir=os.environ.get(
            "REALTIME_TAEF2_CACHE_DIR", "/root/klein4B/.cache/taef2"
        ),
        calibration_images=(
            Path(
                os.environ.get(
                    "REALTIME_CALIBRATION_CAR", inputs / "blue_car_resize.jpeg"
                )
            ),
            Path(
                os.environ.get(
                    "REALTIME_CALIBRATION_BIRD", inputs / "bird_reference.jpg"
                )
            ),
        ),
    )


def _normalize_upload(data: bytes, config: RealtimeConfig) -> Any:
    from PIL import Image, ImageOps

    if len(data) > config.max_upload_bytes:
        raise ValueError("upload exceeds the configured byte limit")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
            if width * height > config.max_upload_pixels:
                raise ValueError("upload exceeds the configured pixel limit")
            probe.verify()
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("upload is not a valid image") from exc

    if os.environ.get("REALTIME_SIMULATION", "1") != "0":
        scale = max(config.width / image.width, config.height / image.height)
        resized = image.resize(
            (
                max(config.width, round(image.width * scale)),
                max(config.height, round(image.height * scale)),
            ),
            resample=Image.Resampling.LANCZOS,
        )
        left = (resized.width - config.width) // 2
        top = (resized.height - config.height) // 2
        return resized.crop((left, top, left + config.width, top + config.height))

    from klein_fastest.preprocess import prepare_pil_for_klein

    image = prepare_pil_for_klein(
        image,
        width=config.width,
        height=config.height,
        mode="center_crop",
        upscale_method="lanczos",
    )
    image._realtime_prepared = True
    return image


def create_app(
    worker: InferenceWorker | None = None,
    *,
    backend_factory: Callable[[], Any] | None = None,
    config: RealtimeConfig | None = None,
    manage_worker: bool = True,
) -> Any:
    """Create an ASGI app; Modal and local hosts use this same application."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.staticfiles import StaticFiles

    service = RealtimeService(
        worker=worker,
        backend_factory=backend_factory,
        config=config,
        manage_worker=manage_worker,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await service.startup()
        try:
            yield
        finally:
            await service.shutdown()

    web_app = FastAPI(title="Klein Test Realtime", lifespan=lifespan)
    web_app.state.realtime_service = service
    static_dir = Path(__file__).with_name("static")
    web_app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @web_app.get("/")
    async def index() -> Any:
        from fastapi.responses import FileResponse

        return FileResponse(static_dir / "index.html")

    @web_app.get("/healthz")
    async def healthz() -> Any:
        return JSONResponse(
            {
                "ok": service.worker is not None,
                "backend": getattr(
                    getattr(service.worker, "_backend", None), "backend_name", None
                ),
                "sessions": len(service.sessions)
                if service.sessions is not None
                else 0,
                "width": service.config.width,
                "height": service.config.height,
                "jpeg_quality": service.config.jpeg_quality,
                "simulation": _worker_is_simulated(service.worker),
            }
        )

    @web_app.get("/metrics")
    async def metrics() -> Any:
        return JSONResponse({"records": service.metrics.records[-1000:]})

    @web_app.websocket("/ws")
    async def websocket_endpoint(websocket: _FastAPIWebSocket) -> None:
        await _serve_websocket(websocket, service)

    return web_app


async def _serve_websocket(websocket: Any, service: RealtimeService) -> None:
    from fastapi import WebSocketDisconnect

    config = service.config
    origin = websocket.headers.get("origin")
    if (
        config.allowed_origins
        and origin not in config.allowed_origins
        and "*" not in config.allowed_origins
    ):
        await websocket.close(code=4403, reason="origin is not allowed")
        return
    await websocket.accept()
    try:
        hello = await websocket.receive_json()
        if not isinstance(hello, dict) or hello.get("type") != "hello":
            await websocket.close(code=4400, reason="hello is required")
            return
        supplied_token = hello.get("token", "")
        if config.auth_token and (
            not isinstance(supplied_token, str)
            or not secrets.compare_digest(supplied_token, config.auth_token)
        ):
            await websocket.close(code=4401, reason="authentication failed")
            return
    except Exception:
        await websocket.close(code=4400, reason="malformed hello")
        return

    loop = asyncio.get_running_loop()
    channel: _OutboundChannel
    session: EditingSession | None = None

    def on_event(event: SessionEvent) -> None:
        loop.call_soon_threadsafe(channel.offer_event, event)

    if service.sessions is None:
        await websocket.close(code=1011, reason="service is not ready")
        return
    try:
        session = service.sessions.create(
            on_event=on_event, max_prompt_chars=config.max_prompt_chars
        )
    except RuntimeError as exc:
        await websocket.close(code=1013, reason=str(exc))
        return

    channel = _OutboundChannel(loop=loop, config=config, on_send=service.record_send)
    sender = asyncio.create_task(channel.send_loop(websocket))
    channel.offer_json(
        {
            "type": "connected",
            "session_id": session.session_id,
            "width": config.width,
            "height": config.height,
            "jpeg_quality": config.jpeg_quality,
            "simulated": _worker_is_simulated(service.worker),
        }
    )
    upload_id: str | None = None
    upload_buffer = bytearray()
    message_times: deque[int] = deque()
    edit_times: deque[int] = deque()
    try:
        while True:
            message = await websocket.receive()
            received_ns = time.monotonic_ns()
            cutoff_ns = received_ns - 1_000_000_000
            message_times.append(received_ns)
            while message_times and message_times[0] < cutoff_ns:
                message_times.popleft()
            if len(message_times) > config.max_messages_per_second:
                channel.offer_json(
                    {"type": "error", "error": "message rate limit exceeded"}
                )
                break
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                chunk = message["bytes"]
                if upload_id is None:
                    channel.offer_json(
                        {"type": "error", "error": "binary data requires upload_start"}
                    )
                    continue
                if len(chunk) > config.max_upload_chunk_bytes:
                    channel.offer_json(
                        {"type": "error", "error": "upload chunk is too large"}
                    )
                    break
                upload_buffer.extend(chunk)
                if len(upload_buffer) > config.max_upload_bytes:
                    channel.offer_json(
                        {
                            "type": "error",
                            "error": "upload exceeds the configured byte limit",
                        }
                    )
                    break
                continue
            raw_text = message.get("text")
            if raw_text is None:
                continue
            if len(raw_text.encode("utf-8")) > MAX_WEBSOCKET_MESSAGE_BYTES:
                channel.offer_json(
                    {"type": "error", "error": "text message is too large"}
                )
                break
            try:
                payload = json.loads(raw_text)
            except json.JSONDecodeError:
                channel.offer_json(
                    {"type": "error", "error": "message is not valid JSON"}
                )
                continue
            if not isinstance(payload, dict) or not isinstance(
                payload.get("type"), str
            ):
                channel.offer_json(
                    {"type": "error", "error": "message must contain a string type"}
                )
                continue
            kind = payload["type"]
            if kind == "edit":
                edit_times.append(received_ns)
                while edit_times and edit_times[0] < cutoff_ns:
                    edit_times.popleft()
                if len(edit_times) > config.max_edit_messages_per_second:
                    channel.offer_json(
                        {"type": "error", "error": "edit rate limit exceeded"}
                    )
                    break
            try:
                if kind == "upload_start":
                    if upload_id is not None:
                        raise ValueError("an upload is already in progress")
                    upload_id = str(payload.get("upload_id", ""))
                    if not upload_id or len(upload_id) > 128:
                        raise ValueError("upload_id is required")
                    upload_buffer.clear()
                elif kind == "upload_end":
                    if upload_id is None or payload.get("upload_id") != upload_id:
                        raise ValueError("upload_id does not match")
                    image = _normalize_upload(bytes(upload_buffer), config)
                    upload_id = None
                    upload_buffer.clear()
                    await session.upload(image)
                elif kind == "edit":
                    prompt = payload.get("prompt")
                    if not isinstance(prompt, str):
                        raise ValueError("edit prompt must be a string")
                    session.edit(
                        prompt,
                        base_generation=payload.get("base_generation"),
                        client_revision=payload.get("revision"),
                        received_ns=received_ns,
                    )
                elif kind == "accept":
                    await session.accept(
                        base_generation=payload.get("base_generation"),
                        revision=payload.get("revision"),
                        received_ns=received_ns,
                    )
                elif kind in {"escape", "clear"}:
                    session.escape(base_generation=payload.get("base_generation"))
                elif kind == "undo":
                    await session.undo(base_generation=payload.get("base_generation"))
                elif kind == "ack":
                    channel.acknowledge(
                        int(payload["base_generation"]), int(payload["revision"])
                    )
                elif kind == "download":
                    png = await asyncio.to_thread(_encode_png, session.accepted_image())
                    metadata = {
                        "type": "download",
                        "frame_type": "download",
                        "base_generation": session.snapshot()["base_generation"],
                        "width": config.width,
                        "height": config.height,
                        "payload_bytes": len(png),
                        "mime": "image/png",
                    }
                    channel.offer_bytes(pack_binary(metadata, png))
                elif kind == "ping":
                    channel.offer_json(
                        {"type": "pong", "client_time": payload.get("client_time")}
                    )
                elif kind == "metrics":
                    client_record = payload.get("record")
                    if isinstance(client_record, dict):
                        service.metrics.add(
                            {
                                "kind": "browser",
                                "session_id": session.session_id,
                                **client_record,
                            }
                        )
                else:
                    raise ValueError(f"unknown message type: {kind}")
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                channel.offer_json({"type": "error", "error": str(exc)})
    except WebSocketDisconnect:
        pass
    finally:
        channel.close()
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)
        service.sessions.remove(session.session_id)


app = create_app()
