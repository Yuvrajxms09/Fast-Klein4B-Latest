from __future__ import annotations

import io
import unittest

try:
    from fastapi.testclient import TestClient
    from PIL import Image

    from realtime.app import RealtimeConfig, create_app
    from realtime.protocol import unpack_binary
    from realtime.worker import InferenceWorker, SimulationBackend

    APP_TEST_DEPENDENCIES = True
except ImportError:
    APP_TEST_DEPENDENCIES = False


@unittest.skipUnless(
    APP_TEST_DEPENDENCIES, "FastAPI and Pillow are optional local test dependencies"
)
class ASGIIntegrationTests(unittest.TestCase):
    def test_websocket_upload_edit_accept_download_and_malformed_message(self) -> None:
        worker = InferenceWorker(backend=SimulationBackend(delay_ms=1))
        web_app = create_app(worker, config=RealtimeConfig(), manage_worker=True)
        service = None
        with TestClient(web_app) as client:
            service = web_app.state.realtime_service
            with client.websocket_connect("/ws") as websocket:
                websocket.send_json({"type": "hello"})
                self.assertEqual(websocket.receive_json()["type"], "connected")

                source = io.BytesIO()
                Image.new("RGB", (32, 32), (20, 30, 40)).save(source, format="PNG")
                websocket.send_json({"type": "upload_start", "upload_id": "u1"})
                websocket.send_bytes(source.getvalue())
                websocket.send_json({"type": "upload_end", "upload_id": "u1"})
                self.assertEqual(websocket.receive_json()["type"], "ready")

                websocket.send_json(
                    {
                        "type": "edit",
                        "base_generation": 1,
                        "revision": 1,
                        "prompt": "make it red",
                    }
                )
                preview_metadata, _ = unpack_binary(websocket.receive_bytes())
                self.assertFalse(preview_metadata["accepted"])
                websocket.send_json(
                    {"type": "ack", "base_generation": 1, "revision": 1}
                )

                websocket.send_json(
                    {"type": "accept", "base_generation": 1, "revision": 1}
                )
                accepted_metadata, _ = unpack_binary(websocket.receive_bytes())
                self.assertTrue(accepted_metadata["accepted"])
                self.assertEqual(accepted_metadata["base_generation"], 2)

                websocket.send_json({"type": "download"})
                download_metadata, png = unpack_binary(websocket.receive_bytes())
                self.assertEqual(download_metadata["frame_type"], "download")
                self.assertEqual(Image.open(io.BytesIO(png)).size, (576, 384))

                websocket.send_text("{malformed")
                self.assertEqual(websocket.receive_json()["type"], "error")
        self.assertIsNotNone(service)
        self.assertEqual(len(service.sessions), 0)


if __name__ == "__main__":
    unittest.main()
