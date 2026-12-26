from __future__ import annotations

import asyncio
import time
import unittest

from realtime.session import SessionManager
from realtime.worker import BackendRender, InferenceWorker


class FakeImage:
    size = (576, 384)
    mode = "RGB"

    def __init__(self, data: str) -> None:
        self.data = data

    def copy(self) -> "FakeImage":
        return FakeImage(self.data)


class FakeBackend:
    backend_name = "fake"

    def __init__(self, delay: float = 0.025) -> None:
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self.prepared: list[str] = []
        self.rendered: list[tuple[str, str]] = []

    def initialize(self) -> None:
        return None

    def prepare_source(self, image: FakeImage) -> FakeImage:
        self.prepared.append(image.data)
        return image.copy()

    def render(self, source: FakeImage, prompt: str) -> BackendRender:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay)
            self.rendered.append((source.data, prompt))
            return BackendRender(
                FakeImage(f"{source.data}|render:{prompt}"),
                inference_wall_ms=self.delay * 1000,
            )
        finally:
            self.active -= 1

    def close(self) -> None:
        return None


class RealtimeSessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.backend = FakeBackend()
        self.worker = InferenceWorker(backend=self.backend)
        self.worker.start()
        self.events: asyncio.Queue = asyncio.Queue()
        self.manager = SessionManager(self.worker, max_sessions=4, history_limit=4)
        loop = asyncio.get_running_loop()

        def sink(event) -> None:
            loop.call_soon_threadsafe(self.events.put_nowait, event)

        self.session = self.manager.create(on_event=sink)
        await self.session.upload(FakeImage("original"))
        await asyncio.wait_for(self.events.get(), timeout=1)

    async def asyncTearDown(self) -> None:
        self.manager.remove(self.session.session_id)
        self.worker.close()

    async def next_preview(self, revision: int, *, accepted: bool = False):
        while True:
            event = await asyncio.wait_for(self.events.get(), timeout=2)
            if (
                event.kind == "preview"
                and event.revision == revision
                and event.accepted == accepted
            ):
                return event

    async def test_latest_wins_and_commit_uses_exact_rgb(self) -> None:
        self.session.edit("first", client_revision=1)
        self.session.edit("second", client_revision=2)
        preview = await self.next_preview(2)
        self.assertEqual(preview.image.data, "original|render:second")
        self.assertEqual(self.backend.max_active, 1)
        self.assertEqual(self.worker.pending_count(), 0)

        await self.session.accept(base_generation=1, revision=2)
        accepted = await self.next_preview(2, accepted=True)
        self.assertEqual(accepted.image.data, "original|render:second")
        self.assertEqual(self.session.snapshot()["base_generation"], 2)
        self.assertEqual(self.backend.prepared[-1], "original|render:second")

        self.session.edit("third", client_revision=1)
        next_preview = await self.next_preview(1)
        self.assertEqual(next_preview.image.data, "original|render:second|render:third")
        self.assertEqual(self.backend.rendered[-1][0], "original|render:second")

    async def test_accept_while_inference_is_running_commits_requested_revision(
        self,
    ) -> None:
        self.session.edit("slow edit", client_revision=1)
        await self.session.accept(base_generation=1, revision=1)
        self.session.edit("next edit", client_revision=2, base_generation=1)
        accepted = await self.next_preview(1, accepted=True)
        self.assertEqual(accepted.image.data, "original|render:slow edit")
        self.assertEqual(
            self.session.accepted_image().data, "original|render:slow edit"
        )
        next_preview = await self.next_preview(2)
        self.assertEqual(
            next_preview.image.data, "original|render:slow edit|render:next edit"
        )

    async def test_escape_invalidates_stale_result_and_undo_restores_committed_image(
        self,
    ) -> None:
        self.session.edit("committed", client_revision=1)
        await self.next_preview(1)
        await self.session.accept(base_generation=1, revision=1)
        await self.next_preview(1, accepted=True)

        self.session.edit("discarded", client_revision=1)
        self.session.escape(base_generation=2)
        await asyncio.sleep(0.08)
        self.assertNotEqual(self.session.snapshot()["draft_prompt"], "discarded")
        self.assertEqual(
            self.session.accepted_image().data, "original|render:committed"
        )

        self.assertTrue(await self.session.undo(base_generation=2))
        await self.events.get()
        self.assertEqual(self.session.accepted_image().data, "original")
        self.session.edit("after undo", client_revision=1)
        restored_edit = await self.next_preview(1)
        self.assertEqual(restored_edit.image.data, "original|render:after undo")

    async def test_two_sessions_are_isolated(self) -> None:
        other_events: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        other = self.manager.create(
            on_event=lambda event: loop.call_soon_threadsafe(
                other_events.put_nowait, event
            )
        )
        await other.upload(FakeImage("other"))
        await other_events.get()
        self.session.edit("one", client_revision=1)
        other.edit("two", client_revision=1)
        first = await self.next_preview(1)
        second = await asyncio.wait_for(other_events.get(), timeout=2)
        self.assertEqual(first.image.data, "original|render:one")
        self.assertEqual(second.image.data, "other|render:two")
        self.manager.remove(other.session_id)


if __name__ == "__main__":
    unittest.main()
