"""Modal profiler for the active four-step progressive Klein paths.

The profiler deliberately reuses ``progressive_resolution_benchmark`` and
``progressive_klein``. It captures one fixed blue-car request in either the
compiled or eager execution mode and stores traces, outputs, and manifests on
the model Volume.

Examples:

    modal run --detach progressive_profile.py::profile_pytorch --mode dct_rewind
    modal run --detach progressive_profile.py::profile_pytorch --mode selflift_zero
    modal run --detach progressive_profile.py::profile_nsys --mode dct_rewind
    modal run --detach progressive_profile.py::profile_nsys --mode selflift_zero
    modal run --detach progressive_profile.py::profile_eager_pytorch --mode selflift_zero
    modal run --detach progressive_profile.py::profile_eager_nsys --mode selflift_zero
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

REMOTE_REPO = Path("/root/klein4B")
if REMOTE_REPO.is_dir() and str(REMOTE_REPO) not in sys.path:
    sys.path.insert(0, str(REMOTE_REPO))

import progressive_resolution_benchmark as benchmark  # noqa: E402


PROFILE_APP = modal.App("klein4b-progressive-profile")
NSYS_SYSTEMS_VERSION = "2026.5.1.161-265138896106v0"
NSYS_SYSTEMS_RELEASE = "2026.5.1"
NSYS_IMAGE = benchmark.image.run_commands(
    "apt-get update && "
    "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl gnupg && "
    "rm -rf /usr/local/cuda*/NsightSystems-cli-* /opt/nvidia/nsight-systems* && "
    "apt-get remove --purge -y --allow-change-held-packages 'nsight-systems*' || true && "
    f"NSYS_VERSION='{NSYS_SYSTEMS_VERSION}' && "
    f"NSYS_RELEASE='{NSYS_SYSTEMS_RELEASE}' && "
    'NSYS_REPO="https://developer.download.nvidia.com/devtools/repos/ubuntu$(. /etc/lsb-release; echo "$DISTRIB_RELEASE" | tr -d .)/$(dpkg --print-architecture)" && '
    'curl -fsSL "${NSYS_REPO}/nvidia.pub" -o /usr/share/keyrings/nvidia-devtools.asc && '
    'echo "deb [signed-by=/usr/share/keyrings/nvidia-devtools.asc] ${NSYS_REPO}/ /" > /etc/apt/sources.list.d/nvidia-devtools.list && '
    'apt-get update && '
    'DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "nsight-systems-cli-${NSYS_RELEASE}=${NSYS_VERSION}" && '
    'nsys --version && '
    "test \"$(dpkg-query -W -f='${Version}' \"nsight-systems-cli-${NSYS_RELEASE}\")\" = \"${NSYS_VERSION}\" && "
    'NSYS_CONFIG="$(nsys -z)" && '
    'mkdir -p "$(dirname "${NSYS_CONFIG}")" && '
    'printf "%s\\n" "CuptiUseRawGpuTimestamps=false" > "${NSYS_CONFIG}" && '
    'grep -Fx "CuptiUseRawGpuTimestamps=false" "${NSYS_CONFIG}" && '
    'rm -f /etc/apt/sources.list.d/nvidia-devtools.list /usr/share/keyrings/nvidia-devtools.asc && '
    'apt-get clean && rm -rf /var/lib/apt/lists/*',
    "command -v nsys && nsys --version",
    "nsys profile --help | grep -q -- '--capture-range-end'",
    "nsys profile --help | grep -q -- '--force-overwrite'",
)

GPU = "RTX-PRO-6000"
COMPILED_PROFILE_NAME = "compiled_progressive_cutlass_final_taef2"
EAGER_PROFILE_NAME = "eager_progressive_cutlass_final_taef2"
PROMPT = "make the blue car black"
IMAGE_PATH = "/root/klein4B/blue_car_resize.jpeg"
HEIGHT = 384
WIDTH = 576
LOW_HEIGHT = 192
LOW_WIDTH = 288
STEPS = 4
SEED = 0
GUIDANCE = 1.0
WARMUP_RUNS = 5
OPTIMIZATION_PROFILE = "cutlass-final"
USE_TAEF2_FOR_SELFLIFT = True


def _profile_name(compile_graphs: bool) -> str:
    return COMPILED_PROFILE_NAME if compile_graphs else EAGER_PROFILE_NAME


def _utc_run_id(mode: str, profiler: str, compile_graphs: bool) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{_profile_name(compile_graphs)}_{mode}_{profiler}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_manifest(root: Path) -> list[dict[str, Any]]:
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        files.append(
            {
                "path": str(path.relative_to(root)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    return files


def _source_revision() -> str:
    try:
        result = subprocess.run(
            ["git", "-C", "/root/klein4B", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        revision = result.stdout.strip()
        return revision or "source-attached-without-git-metadata"
    except OSError:
        return "source-attached-without-git-metadata"


def _set_compile_cache_environment(mode: str, profiler: str) -> str:
    cache_root = (
        Path(benchmark.VOLUME_MOUNT)
        / "compiled_caches"
        / "flux_clean_progressive"
        / OPTIMIZATION_PROFILE
        / mode
        / profiler
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "torchinductor")
    os.environ["TRITON_CACHE_DIR"] = str(cache_root / "triton")
    os.environ["CUDA_CACHE_PATH"] = str(cache_root / "cuda")
    return str(cache_root)


def _prepare_runtime(mode: str, profiler: str, *, compile_graphs: bool):
    cache_root = _set_compile_cache_environment(mode, profiler) if compile_graphs else None
    benchmark._prepare_modal_runtime()
    from progressive_klein import run_progressive_request

    if mode not in {"dct_rewind", "selflift_zero"}:
        raise ValueError(f"unsupported mode: {mode!r}")
    use_taef2 = mode == "dct_rewind" or USE_TAEF2_FOR_SELFLIFT
    pipe, prepared_image, prequantized_report = benchmark._load_pipeline_and_inputs(
        model_dir="/mnt/flux2-klein-4b-assets/flux2-klein-4b",
        prequantized_repo_id=benchmark.PREQUANTIZED_REPO_ID,
        prequantized_revision=benchmark.PREQUANTIZED_REVISION,
        image_path=IMAGE_PATH,
        height=HEIGHT,
        width=WIDTH,
        taef2_cache_dir="/root/klein4B/.cache/taef2",
        local_files_only=True,
        compile_graphs=compile_graphs,
        use_taef2=use_taef2,
        optimization_profile=OPTIMIZATION_PROFILE,
    )
    if not getattr(pipe.vae, "_is_taef2", False):
        raise RuntimeError("the profiler expected the approved TAEF2 decoder path")
    return pipe, prepared_image, prequantized_report, run_progressive_request, cache_root


def _run_request(
    pipe,
    prepared_image,
    run_progressive_request,
    *,
    mode: str,
    prompt: str,
    annotations: bool,
):
    return run_progressive_request(
        pipe,
        prompt=prompt,
        full_image=prepared_image,
        full_height=HEIGHT,
        full_width=WIDTH,
        low_height=LOW_HEIGHT,
        low_width=LOW_WIDTH,
        generator_seed=SEED,
        mode=mode,
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE,
        allow_taef2_selflift=USE_TAEF2_FOR_SELFLIFT,
        overlap_preparation=True,
        profile_annotations=annotations,
    )


def _warmup_and_capture(
    *,
    mode: str,
    profiler: str,
    run_dir: Path,
    capture: bool,
    compile_graphs: bool,
) -> dict[str, Any]:
    import torch

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    pipe, prepared_image, prequantized_report, run_progressive_request, cache_root = _prepare_runtime(
        mode, profiler, compile_graphs=compile_graphs
    )

    # In compiled mode this compiles the ordinary full-resolution graph and the
    # progressive specializations before profiling. In eager mode it is only a
    # behavior validation and does not invoke torch.compile or Inductor.
    validation_start = time.perf_counter()
    validation = pipe(
        prompt="compiled progressive profiler validation",
        image=prepared_image,
        height=HEIGHT,
        width=WIDTH,
        guidance_scale=GUIDANCE,
        num_inference_steps=STEPS,
        generator=torch.Generator(device="cuda").manual_seed(SEED),
        output_type="pil",
    )
    del validation
    torch.cuda.synchronize()
    validation_ms = (time.perf_counter() - validation_start) * 1000.0

    warmups = []
    for index in range(WARMUP_RUNS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _run_request(
            pipe,
            prepared_image,
            run_progressive_request,
            mode=mode,
            prompt=f"compiled progressive profiler warmup {index + 1}",
            annotations=False,
        )
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000.0
        warmups.append(elapsed)
        print(f"profile warmup {index + 1}: {elapsed:.3f} ms", flush=True)

    pipe._prompt_cache.clear()
    capture_start = time.perf_counter()
    capture_output = None
    capture_metadata = None
    profiler_table = None
    profiler_trace = None
    if profiler == "pytorch" and capture:
        import torch.profiler

        profiler_trace = run_dir / "pytorch_trace.json"
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            with torch.profiler.record_function("flux_clean.compiled_progressive.request"):
                with torch.inference_mode():
                    capture_output, capture_metadata = _run_request(
                        pipe,
                        prepared_image,
                        run_progressive_request,
                        mode=mode,
                        prompt=PROMPT,
                        annotations=True,
                    )
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(profiler_trace))
        profiler_table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=80)
        (run_dir / "pytorch_operator_summary.txt").write_text(profiler_table, encoding="utf-8")
    elif profiler == "nsys" and capture:
        torch.cuda.cudart().cudaProfilerStart()
        torch.cuda.nvtx.range_push("flux_clean.compiled_progressive.request")
        try:
            with torch.inference_mode():
                capture_output, capture_metadata = _run_request(
                    pipe,
                    prepared_image,
                    run_progressive_request,
                    mode=mode,
                    prompt=PROMPT,
                    annotations=True,
                )
            torch.cuda.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()
            torch.cuda.cudart().cudaProfilerStop()
    else:
        raise ValueError(f"unsupported profiler: {profiler!r}")
    capture_ms = (time.perf_counter() - capture_start) * 1000.0

    output_path = run_dir / "output.png"
    if capture_output is not None:
        capture_output.save(output_path, format="PNG")
    result = {
        "status": "complete",
        "profile_name": _profile_name(compile_graphs),
        "profiler": profiler,
        "mode": mode,
        "execution_mode": "compiled" if compile_graphs else "eager",
        "optimization_profile": OPTIMIZATION_PROFILE,
        "vae": "taef2_approximate_selflift" if mode == "selflift_zero" else "taef2",
        "request": {
            "prompt": PROMPT,
            "image_path": IMAGE_PATH,
            "resolution": [HEIGHT, WIDTH],
            "low_resolution": [LOW_HEIGHT, LOW_WIDTH],
            "num_inference_steps": STEPS,
            "guidance_scale": GUIDANCE,
            "seed": SEED,
            "transition": "3 low-resolution denoiser forwards + 1 full-resolution denoiser forward",
        },
        "compile": {
            "enabled": compile_graphs,
            "mode": "max-autotune" if compile_graphs else None,
            "warmup_runs": WARMUP_RUNS,
            "warmup_purpose": (
                "compile_and_runtime_stabilization"
                if compile_graphs
                else "eager_runtime_validation_only"
            ),
            "validation_ms": validation_ms,
            "warmup_ms": warmups,
            "cache_root": cache_root,
        },
        "capture": {
            "count": 1,
            "elapsed_wall_ms_including_profiler_overhead": capture_ms,
            "profiler_options": (
                {
                    "activities": ["CPU", "CUDA"],
                    "record_shapes": True,
                    "profile_memory": True,
                    "with_stack": False,
                }
                if profiler == "pytorch"
                else {
                    "trace": ["cuda", "nvtx"],
                    "sample": "none",
                    "cpuctxsw": "none",
                    "capture_range": "cudaProfilerApi",
                    "capture_range_end": "stop",
                    "CuptiUseRawGpuTimestamps": "false",
                }
            ),
            "metadata": capture_metadata,
        },
        "source_revision": _source_revision(),
        "gpu": GPU,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "prequantized_report": prequantized_report,
        "profile_trace": str(profiler_trace) if profiler_trace else None,
        "output_sha256": _sha256(output_path) if output_path.is_file() else None,
        "operator_summary_written": profiler_table is not None,
    }
    (run_dir / "request_result.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


def _finalize(run_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    result = dict(result)
    result["files"] = _file_manifest(run_dir)
    (run_dir / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    benchmark.MODEL_VOLUME.commit()
    return result


def _preflight_impl(*, profiler: str) -> str:
    """Fail fast on image/source/GPU wiring before model loading or compilation."""
    import torch

    required_files = (
        "/root/klein4B/progressive_klein.py",
        "/root/klein4B/progressive_resolution_benchmark.py",
        "/root/klein4B/klein_pipeline.py",
        IMAGE_PATH,
        "/mnt/flux2-klein-4b-assets/flux2-klein-4b",
    )
    missing = [path for path in required_files if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"preflight missing required paths: {missing}")
    if not torch.cuda.is_available():
        raise RuntimeError("preflight requires a CUDA device")
    capability = tuple(int(value) for value in torch.cuda.get_device_capability())
    if capability != (12, 0):
        raise RuntimeError(f"preflight requires compute capability 12.0, got {capability}")
    if profiler == "nsys":
        nsys = subprocess.run(["nsys", "--version"], capture_output=True, text=True, check=False)
        if nsys.returncode != 0:
            raise RuntimeError(f"nsys preflight failed with exit code {nsys.returncode}")
        nsys_version = nsys.stdout.strip()
        smoke_dir = (
            Path(benchmark.VOLUME_MOUNT)
            / "profiling"
            / "flux_clean_progressive"
            / f"preflight_nsys_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_%f')}"
        )
        smoke_dir.mkdir(parents=True, exist_ok=False)
        smoke_base = smoke_dir / "nsys_smoke"
        smoke_env = os.environ.copy()
        smoke_env["CuptiUseRawGpuTimestamps"] = "false"
        smoke_exit = _run_command(
            [
                "nsys",
                "profile",
                "--trace=cuda,nvtx",
                "--sample=none",
                "--cpuctxsw=none",
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
                "--force-overwrite=true",
                f"--output={smoke_base}",
                sys.executable,
                "-c",
                (
                    "import torch; torch.ones(1, device='cuda'); torch.cuda.synchronize(); "
                    "torch.cuda.cudart().cudaProfilerStart(); x=torch.ones(1024, device='cuda')+1; "
                    "torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop(); assert x[0].item()==2"
                ),
            ],
            output=smoke_dir / "nsys_smoke.log",
            env=smoke_env,
        )
        smoke_report = smoke_base.with_suffix(".nsys-rep")
        smoke_bytes = smoke_report.stat().st_size if smoke_report.is_file() else 0
        if smoke_exit != 0 or smoke_bytes == 0:
            (smoke_dir / "preflight_failure.json").write_text(
                json.dumps(
                    {"exit_code": smoke_exit, "report": str(smoke_report), "report_bytes": smoke_bytes},
                    indent=2,
                ),
                encoding="utf-8",
            )
            benchmark.MODEL_VOLUME.commit()
            raise RuntimeError(
                "Nsight Systems smoke preflight failed; model profiling was not attempted "
                f"(exit_code={smoke_exit}, report_bytes={smoke_bytes})"
            )
        result_smoke = {"report": str(smoke_report), "report_bytes": smoke_bytes}
    else:
        nsys_version = None
        result_smoke = None
    result = {
        "status": "ready",
        "profiler": profiler,
        "gpu": torch.cuda.get_device_name(),
        "capability": capability,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "nsys_version": nsys_version,
        "nsys_smoke": result_smoke,
        "required_paths_present": True,
    }
    payload = json.dumps(result, sort_keys=True)
    print("PROGRESSIVE_PROFILE_PREFLIGHT_READY " + payload, flush=True)
    return payload


def _profile_pytorch_impl(mode: str, *, compile_graphs: bool) -> dict[str, Any]:
    run_dir = (
        Path(benchmark.VOLUME_MOUNT)
        / "profiling"
        / "flux_clean_progressive"
        / _utc_run_id(mode, "pytorch", compile_graphs)
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = {"status": "running", "run_dir": str(run_dir)}
    try:
        result.update(
            _warmup_and_capture(
                mode=mode,
                profiler="pytorch",
                run_dir=run_dir,
                capture=True,
                compile_graphs=compile_graphs,
            )
        )
    except Exception as exc:
        result.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        (run_dir / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        _finalize(run_dir, result)
    print("PROGRESSIVE_PYTORCH_PROFILE_COMPLETE " + json.dumps(result, sort_keys=True), flush=True)
    return result


def _run_command(command: list[str], *, output: Path, env: dict[str, str] | None = None) -> int:
    print("PROFILE_COMMAND " + json.dumps(command), flush=True)
    with output.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            check=False,
        )
    return completed.returncode


def _profile_nsys_impl(mode: str, *, compile_graphs: bool) -> dict[str, Any]:
    run_dir = (
        Path(benchmark.VOLUME_MOUNT)
        / "profiling"
        / "flux_clean_progressive"
        / _utc_run_id(mode, "nsys", compile_graphs)
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = {
        "status": "running",
        "run_dir": str(run_dir),
        "profiler": "nsys",
        "mode": mode,
    }
    nsys_env = os.environ.copy()
    nsys_env["CuptiUseRawGpuTimestamps"] = "false"
    try:
        result["nsys_version"] = subprocess.run(
            ["nsys", "--version"], capture_output=True, text=True, check=False
        ).stdout.strip()
        result["nsys_status_exit_code"] = _run_command(
            ["nsys", "status", "-e"], output=run_dir / "nsys_status.log", env=nsys_env
        )
        probe_base = run_dir / "nsys_probe"
        probe = _run_command(
            [
                "nsys",
                "profile",
                "--trace=cuda,nvtx",
                "--sample=none",
                "--cpuctxsw=none",
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
                "--force-overwrite=true",
                f"--output={probe_base}",
                "python",
                "-c",
                (
                    "import torch; torch.ones(1, device='cuda'); torch.cuda.synchronize(); "
                    "torch.cuda.cudart().cudaProfilerStart(); x=torch.ones(1024, device='cuda')+1; "
                    "torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop(); assert x[0].item()==2"
                ),
            ],
            output=run_dir / "nsys_probe.log",
            env=nsys_env,
        )
        probe_report = probe_base.with_suffix(".nsys-rep")
        result["probe"] = {
            "exit_code": probe,
            "report": str(probe_report),
            "report_bytes": probe_report.stat().st_size if probe_report.is_file() else 0,
        }
        if probe != 0 or not probe_report.is_file() or probe_report.stat().st_size == 0:
            raise RuntimeError("Nsight Systems CUDA smoke capture failed; model compilation was skipped")

        config_path = run_dir / "child_config.json"
        config_path.write_text(
            json.dumps(
                {"compile_graphs": compile_graphs, "mode": mode, "run_dir": str(run_dir)},
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        report_base = run_dir / "flux_clean_progressive"
        command = [
            "nsys",
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--force-overwrite=true",
            f"--output={report_base}",
            sys.executable,
            str(Path(__file__).resolve()),
            "--child-nsys",
            str(config_path),
        ]
        child_exit = _run_command(command, output=run_dir / "nsys_profile.log", env=nsys_env)
        report = report_base.with_suffix(".nsys-rep")
        result["capture"] = {
            "exit_code": child_exit,
            "report": str(report),
            "report_bytes": report.stat().st_size if report.is_file() else 0,
        }
        if child_exit != 0 or not report.is_file() or report.stat().st_size == 0:
            raise RuntimeError("Nsight Systems did not produce a non-empty progressive report")
        sqlite = report_base.with_suffix(".sqlite")
        export_exit = _run_command(
            ["nsys", "export", "--type=sqlite", "--force-overwrite=true", f"--output={sqlite}", str(report)],
            output=run_dir / "nsys_export.log",
            env=nsys_env,
        )
        result["export_exit_code"] = export_exit
        result["status"] = "complete"
    except Exception as exc:
        result.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        (run_dir / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        _finalize(run_dir, result)
    print("PROGRESSIVE_NSYS_PROFILE_COMPLETE " + json.dumps(result, sort_keys=True), flush=True)
    return result


@PROFILE_APP.function(
    image=benchmark.image,
    gpu=GPU,
    timeout=60 * 60 * 4,
    volumes={benchmark.VOLUME_MOUNT: benchmark.MODEL_VOLUME},
    secrets=[benchmark.HF_SECRET],
)
def profile_pytorch(mode: str = "dct_rewind") -> dict[str, Any]:
    return _profile_pytorch_impl(mode, compile_graphs=True)


@PROFILE_APP.function(
    image=benchmark.image,
    gpu=GPU,
    timeout=60 * 60 * 4,
    volumes={benchmark.VOLUME_MOUNT: benchmark.MODEL_VOLUME},
    secrets=[benchmark.HF_SECRET],
)
def profile_eager_pytorch(mode: str = "selflift_zero") -> dict[str, Any]:
    """Profile the four-step SelfLift path without torch.compile or Inductor."""
    return _profile_pytorch_impl(mode, compile_graphs=False)


@PROFILE_APP.function(
    image=NSYS_IMAGE,
    gpu=GPU,
    timeout=60 * 60 * 4,
    volumes={benchmark.VOLUME_MOUNT: benchmark.MODEL_VOLUME},
    secrets=[benchmark.HF_SECRET],
)
def profile_nsys(mode: str = "dct_rewind") -> dict[str, Any]:
    return _profile_nsys_impl(mode, compile_graphs=True)


@PROFILE_APP.function(
    image=NSYS_IMAGE,
    gpu=GPU,
    timeout=60 * 60 * 4,
    volumes={benchmark.VOLUME_MOUNT: benchmark.MODEL_VOLUME},
    secrets=[benchmark.HF_SECRET],
)
def profile_eager_nsys(mode: str = "selflift_zero") -> dict[str, Any]:
    """Profile the four-step SelfLift path without torch.compile or Inductor."""
    return _profile_nsys_impl(mode, compile_graphs=False)


@PROFILE_APP.function(
    image=benchmark.image,
    gpu=GPU,
    timeout=15 * 60,
    volumes={benchmark.VOLUME_MOUNT: benchmark.MODEL_VOLUME},
    secrets=[benchmark.HF_SECRET],
)
def preflight_pytorch() -> str:
    return _preflight_impl(profiler="pytorch")


@PROFILE_APP.function(
    image=NSYS_IMAGE,
    gpu=GPU,
    timeout=15 * 60,
    volumes={benchmark.VOLUME_MOUNT: benchmark.MODEL_VOLUME},
    secrets=[benchmark.HF_SECRET],
)
def preflight_nsys() -> str:
    return _preflight_impl(profiler="nsys")


def _child_nsys(config_path: str) -> None:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    mode = config["mode"]
    compile_graphs = bool(config["compile_graphs"])
    run_dir = Path(config["run_dir"])
    result = _warmup_and_capture(
        mode=mode,
        profiler="nsys",
        run_dir=run_dir,
        capture=True,
        compile_graphs=compile_graphs,
    )
    (run_dir / "nsys_child_result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child-nsys")
    args = parser.parse_args()
    if args.child_nsys:
        _child_nsys(args.child_nsys)
    else:
        parser.error("this module is launched with `modal run`; only the Nsight child uses Python directly")
