"""Adapter from the realtime worker contract to the unchanged Klein V3 runner."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Sequence

from realtime.worker import BackendRender


class KleinBackend:
    """One V3 pipeline instance with the benchmark's exact timing boundary."""

    backend_name = "klein_fastest_v3"

    def __init__(
        self,
        *,
        model_dir: str,
        cutlass_dir: str = "/root/cutlass",
        taef2_cache_dir: str | None = None,
        hf_token: str | None = None,
        calibration_images: Sequence[str | Path] | None = None,
        warmup_count: int = 3,
    ) -> None:
        self.model_dir = model_dir
        self.cutlass_dir = cutlass_dir
        self.taef2_cache_dir = taef2_cache_dir
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")
        self.calibration_images = tuple(calibration_images or ())
        self.warmup_count = warmup_count
        self.pipe: Any | None = None
        self._closed = False

    def initialize(self) -> None:
        import torch

        from klein_fastest import load_klein_fastest_pipeline

        torch.set_grad_enabled(False)
        self.pipe = load_klein_fastest_pipeline(
            model_dir=self.model_dir,
            cutlass_dir=self.cutlass_dir,
            taef2_cache_dir=self.taef2_cache_dir,
            hf_token=self.hf_token,
            calibration_images=self.calibration_images or None,
        )
        if self.calibration_images:
            warm_source = self.prepare_source_from_path(self.calibration_images[0])
            from klein_fastest.step_reuse import _run_4step_multistep

            for index in range(self.warmup_count):
                self.pipe._prompt_cache.clear()
                _run_4step_multistep(
                    self.pipe,
                    prompt=f"realtime warmup prompt {index}",
                    full_image=warm_source,
                )

    def prepare_source_from_path(self, path: str | Path) -> Any:
        from PIL import Image

        return self.prepare_source(Image.open(path).convert("RGB"))

    def prepare_source(self, image: Any) -> Any:
        if self.pipe is None:
            raise RuntimeError("Klein backend is not initialized")
        from klein_fastest.preprocess import prepare_pil_for_klein

        if getattr(image, "_realtime_prepared", False):
            pil_image = image
        else:
            pil_image = prepare_pil_for_klein(
                image,
                width=576,
                height=384,
                mode="center_crop",
                upscale_method="lanczos",
            )
        prepared = self.pipe.image_processor.preprocess(
            pil_image, height=384, width=576, resize_mode="crop"
        )
        if prepared.device.type == "cpu" and not prepared.is_pinned():
            prepared = prepared.pin_memory()
        return prepared

    def render(self, prepared_source: Any, prompt: str) -> BackendRender:
        if self.pipe is None:
            raise RuntimeError("Klein backend is not initialized")
        import torch

        from klein_fastest.step_reuse import _run_4step_multistep

        self.pipe._prompt_cache.clear()
        stage_timings: dict[str, float] = {}
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        start_event.record()
        image, _ = _run_4step_multistep(
            self.pipe,
            prompt=prompt,
            full_image=prepared_source,
            stage_timings=stage_timings,
        )
        end_event.record()
        end_event.synchronize()
        return BackendRender(
            image=image,
            inference_wall_ms=(time.perf_counter() - wall_start) * 1000.0,
            cuda_event_ms=float(start_event.elapsed_time(end_event)),
            details={
                "backend": self.backend_name,
                "stage_timings_ms": stage_timings,
                "calibration_mode": getattr(
                    self.pipe, "_klein_calibration_mode", "unknown"
                ),
                "image_width": 576,
                "image_height": 384,
                "guidance_scale": 1.0,
                "seed": 0,
                "max_sequence_length": 256,
                "compile_graphs": False,
            },
        )

    def close(self) -> None:
        self._closed = True
        self.pipe = None
