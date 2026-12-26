"""CPU simulation and optional real-browser latency benchmark.

Simulation output is explicitly labeled and never substitutes for a GPU or
browser measurement.  Browser mode requires the optional Playwright package and
uses the same static client served by ``realtime.app``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    fraction = index - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def _summary(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean_ms": statistics.fmean(values) if values else 0.0,
        "median_ms": statistics.median(values) if values else 0.0,
        "p95_ms": _percentile(values, 0.95),
        "max_ms": max(values) if values else 0.0,
    }


def _commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


async def _event_queue_session(
    worker: Any, image: Any
) -> tuple[Any, asyncio.Queue[Any]]:
    from realtime.session import SessionManager

    loop = asyncio.get_running_loop()
    events: asyncio.Queue[Any] = asyncio.Queue()

    def on_event(event: Any) -> None:
        loop.call_soon_threadsafe(events.put_nowait, event)

    manager = SessionManager(worker, max_sessions=2, history_limit=4)
    session = manager.create(on_event=on_event)
    await session.upload(image)
    await events.get()  # ready
    return session, events


async def run_simulation(args: argparse.Namespace) -> dict[str, Any]:
    from PIL import Image

    from realtime.worker import InferenceWorker, SimulationBackend

    image = Image.open(args.image).convert("RGB")
    backend = SimulationBackend(delay_ms=args.delay_ms)
    worker = InferenceWorker(backend=backend)
    worker.start()
    session, events = await _event_queue_session(worker, image)
    records: list[dict[str, Any]] = []
    isolated: list[float] = []

    for index in range(args.requests):
        revision = index + 1
        prompt = f"simulation isolated edit {index:04d}"
        started = time.perf_counter()
        session.edit(prompt, client_revision=revision)
        while True:
            event = await events.get()
            if event.kind == "preview" and event.revision == revision:
                break
        elapsed = (time.perf_counter() - started) * 1000.0
        isolated.append(elapsed)
        records.append(
            {
                "scenario": "simulation_isolated",
                "index": index,
                "revision": revision,
                "e2e_ms": elapsed,
                "inference_ms": event.timing.get("inference_wall_ms"),
                "scheduling_delay_ms": event.timing.get("scheduling_delay_ms"),
            }
        )
        session.escape()

    bursts: list[float] = []
    for burst in range(args.bursts):
        base_revision = args.requests + burst * 32
        final_prompt = f"simulation typing burst {burst:04d} with a final scene"
        started = time.perf_counter()
        for offset, char in enumerate(final_prompt, start=1):
            session.edit(final_prompt[:offset], client_revision=base_revision + offset)
        final_revision = base_revision + len(final_prompt)
        while True:
            event = await events.get()
            if event.kind == "preview" and event.revision == final_revision:
                break
        elapsed = (time.perf_counter() - started) * 1000.0
        bursts.append(elapsed)
        records.append(
            {
                "scenario": "simulation_typing_burst",
                "index": burst,
                "revision": final_revision,
                "e2e_ms_from_last_input": elapsed,
                "inference_ms": event.timing.get("inference_wall_ms"),
                "scheduling_delay_ms": event.timing.get("scheduling_delay_ms"),
            }
        )
        session.escape()

    session.close()
    worker.close()
    return {
        "mode": "cpu_simulation",
        "simulated": True,
        "simulation_delay_ms": args.delay_ms,
        "git_commit": _commit(),
        "hardware": platform.platform(),
        "image_dimensions": [576, 384],
        "jpeg_quality": 85,
        "isolated": _summary(isolated),
        "typing_bursts": _summary(bursts),
        "samples": records,
        "worker_max_active_calls": backend.max_active_calls,
        "worker_call_count": backend.call_count,
    }


async def run_browser(args: argparse.Namespace) -> dict[str, Any]:
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise RuntimeError(
            "browser mode requires `pip install playwright` and a browser install"
        ) from exc

    raw_records: list[dict[str, Any]] = []
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=not args.headed)
        page = await browser.new_page(viewport={"width": 1280, "height": 900})
        await page.goto(args.url, wait_until="networkidle")
        await page.wait_for_function(
            "document.querySelector('#connection-state').textContent.includes('Connected')"
        )
        await page.set_input_files("#file-input", str(Path(args.image).resolve()))
        await page.wait_for_function(
            "document.querySelector('#status-line').textContent.includes('Ready')"
        )

        async def render_prompt(prompt: str, scenario: str, index: int) -> None:
            before = await page.evaluate("window.__realtimeMetrics.length")
            await page.fill("#prompt-input", prompt)
            await page.keyboard.press("Enter")
            await page.wait_for_function(
                "(count) => window.__realtimeMetrics.length > count", arg=before
            )
            metrics = await page.evaluate(
                "(start) => window.__realtimeMetrics.slice(start)", before
            )
            for metric in metrics:
                raw_records.append({"scenario": scenario, "index": index, **metric})

        for index in range(args.requests):
            await render_prompt(
                f"browser isolated edit {index:04d}", "browser_isolated", index
            )
        for burst in range(args.bursts):
            prompt = f"browser typing burst {burst:04d} with a final scene"
            before = await page.evaluate("window.__realtimeMetrics.length")
            for offset in range(1, len(prompt) + 1):
                await page.fill("#prompt-input", prompt[:offset])
            await page.keyboard.press("Enter")
            await page.wait_for_function(
                "(count) => window.__realtimeMetrics.length > count", arg=before
            )
            metrics = await page.evaluate(
                "(start) => window.__realtimeMetrics.slice(start)", before
            )
            for metric in metrics:
                raw_records.append(
                    {"scenario": "browser_typing_burst", "index": burst, **metric}
                )
        await browser.close()

    isolated = [r["e2eMs"] for r in raw_records if r["scenario"] == "browser_isolated"]
    bursts = [
        r["e2eMs"] for r in raw_records if r["scenario"] == "browser_typing_burst"
    ]
    return {
        "mode": "real_browser",
        "simulated": False,
        "git_commit": _commit(),
        "hardware": platform.platform(),
        "browser_url": args.url,
        "image_dimensions": [576, 384],
        "jpeg_quality": 85,
        "isolated": _summary(isolated),
        "typing_bursts": _summary(bursts),
        "samples": raw_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark realtime browser and CPU-simulation latency"
    )
    parser.add_argument(
        "--mode", choices=("simulation", "browser"), default="simulation"
    )
    parser.add_argument("--image", default="inputs/blue_car_resize.jpeg")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--bursts", type=int, default=20)
    parser.add_argument("--delay-ms", type=float, default=65.0)
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--raw", default="realtime_latency.jsonl")
    parser.add_argument("--summary", default="realtime_latency_summary.json")
    args = parser.parse_args()
    result = asyncio.run(
        run_simulation(args) if args.mode == "simulation" else run_browser(args)
    )
    raw_path = Path(args.raw)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8") as output:
        for sample in result.pop("samples"):
            output.write(
                json.dumps(sample, separators=(",", ":"), sort_keys=True) + "\n"
            )
    Path(args.summary).write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
