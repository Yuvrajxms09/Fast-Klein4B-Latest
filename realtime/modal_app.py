"""Modal-only adapter for the provider-independent realtime ASGI app.

This is a new app named ``klein-test-realtime``.  It does not reference or
overwrite the deployed ``klein-fastest-65ms`` app.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

if Path("/root/klein4B").is_dir() and "/root/klein4B" not in sys.path:
    sys.path.insert(0, "/root/klein4B")

from benchmarks.modal_runtime import (
    HF_SECRET,
    MODEL_VOLUME,
    VOLUME_MOUNT,
    image as MODAL_IMAGE,
)

app = modal.App("klein-test-realtime")

_CLASS_KWARGS = {
    "image": MODAL_IMAGE,
    "gpu": "RTX-PRO-6000",
    "timeout": 24 * 60 * 60,
    "startup_timeout": 45 * 60,
    "volumes": {VOLUME_MOUNT: MODEL_VOLUME},
    "secrets": [HF_SECRET],
    "min_containers": 0,
    "max_containers": 1,
    "scaledown_window": 120,
}
if os.environ.get("REALTIME_MODAL_REGION"):
    _CLASS_KWARGS["region"] = os.environ["REALTIME_MODAL_REGION"]
if os.environ.get("REALTIME_MODAL_ROUTING_REGION"):
    _CLASS_KWARGS["routing_region"] = os.environ["REALTIME_MODAL_ROUTING_REGION"]


@app.cls(**_CLASS_KWARGS)
@modal.concurrent(max_inputs=2, target_inputs=1)
class KleinRealtimeContainer:
    """One container-local model and one serialized GPU owner."""

    @modal.enter()
    def load(self) -> None:
        os.environ["REALTIME_SIMULATION"] = "0"
        from realtime.klein_backend import KleinBackend
        from realtime.worker import InferenceWorker

        self.worker = InferenceWorker(
            backend=KleinBackend(
                model_dir="/mnt/flux2-klein-4b-assets/flux2-klein-4b",
                cutlass_dir="/root/cutlass",
                taef2_cache_dir="/root/klein4B/.cache/taef2",
                hf_token=os.environ.get("HF_TOKEN"),
                calibration_images=(
                    "/root/eval_inputs/blue_car_resize.jpeg",
                    "/root/eval_inputs/bird_reference.jpg",
                ),
                warmup_count=3,
            )
        )
        self.worker.start()

    @modal.asgi_app()
    def web(self):
        from realtime.app import RealtimeConfig, create_app

        config = RealtimeConfig.from_environment()
        return create_app(self.worker, config=config, manage_worker=False)

    @modal.exit()
    def close(self) -> None:
        self.worker.close()


@app.local_entrypoint()
def main() -> None:
    print("Use `modal serve realtime/modal_app.py` for temporary testing.")
    print("Deploy only when authorized: `modal deploy realtime/modal_app.py`.")
