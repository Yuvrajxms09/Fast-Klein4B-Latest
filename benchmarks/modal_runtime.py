"""Shared Modal image, volume, SM120 extension builder, and model loaders for FLUX.2 Klein 4B."""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import modal

HF_SECRET = modal.Secret.from_name("huggingface-secret")


def _workspace_root() -> Path:
    return Path(__file__).resolve().parent.parent


REFERENCE_AO_REVISION = "5f2baf9d575cf732362594c998c399902942531f"
REFERENCE_AO_SOURCE = _workspace_root() / "vendor" / "ao"

image = (
    # The CUTLASS SM120 extension is compiled inside the image. CUDA 12.4
    # cannot provide the required NVCC/toolchain even though the Torch wheel
    # itself is cu130.
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "libopenblas-dev")
    .env({"TORCH_CUDA_ARCH_LIST": "12.0", "USE_HUB_KERNELS": "NO"})
    .run_commands(
        "pip install --index-url https://download.pytorch.org/whl/cu130 "
        "torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0"
    )
    .pip_install("numpy")
    .pip_install("pillow")
    .pip_install("fastapi")
    .pip_install("uvicorn")
    .pip_install("accelerate")
    .pip_install("safetensors")
    .pip_install("huggingface_hub")
    .pip_install("importlib-metadata", "filelock", "httpx", "regex", "requests")
    .pip_install("einops")
    .pip_install("pybase64")
    .pip_install("cache-dit")
    .pip_install("kernels==0.16.0")
    .pip_install("ninja", "setuptools", "wheel")
    .run_commands(
        "pip install -U git+https://github.com/huggingface/transformers.git@"
        "63f32a8782cb70da3365acab16f2b67947737985"
    )
    .run_commands("pip install mslk-cuda==1.1.0")
    .run_commands(
        "git clone --quiet --depth 1 --filter=blob:none --sparse --branch v4.5.2 "
        "https://github.com/NVIDIA/cutlass.git /root/cutlass "
        "&& git -C /root/cutlass sparse-checkout set include tools/util/include"
    )
    .run_commands(
        "git clone --quiet --depth 1 https://github.com/thu-ml/SageAttention.git /root/SageAttention "
        "&& cd /root/SageAttention "
        "&& CC=gcc CXX=g++ EXT_PARALLEL=4 NVCC_APPEND_FLAGS='--threads 8' MAX_JOBS=16 "
        "TORCH_CUDA_ARCH_LIST='12.0' pip install --no-build-isolation --no-deps ."
    )
    .add_local_dir(str(_workspace_root()), remote_path="/root/klein4B", copy=True)
    .add_local_dir(
        str(_workspace_root() / "vendor" / "diffusers"),
        remote_path="/root/diffusers",
        copy=True,
    )
)
if REFERENCE_AO_SOURCE.is_dir():
    image = image.add_local_dir(str(REFERENCE_AO_SOURCE), remote_path="/root/ao", copy=True)
else:
    image = image.run_commands(
        "git clone --quiet --depth 1 https://github.com/pytorch/ao.git /root/ao "
        f"&& git -C /root/ao fetch --quiet --depth 1 origin {REFERENCE_AO_REVISION} "
        f"&& git -C /root/ao checkout --quiet {REFERENCE_AO_REVISION}"
    )
image = image.run_commands("USE_CPP=0 pip install --no-build-isolation --no-deps -e /root/ao")
_INPUTS_DIR = _workspace_root() / "inputs"
if _INPUTS_DIR.is_dir():
    image = image.add_local_dir(str(_INPUTS_DIR), remote_path="/root/eval_inputs", copy=True)

MODEL_VOLUME = modal.Volume.from_name("flux2-klein-4b-diffusers-assets", create_if_missing=False)
VOLUME_MOUNT = "/mnt/flux2-klein-4b-assets"
PREQUANTIZED_REPO_ID = "Yuvrajxms09/klein-torchao-artifacts"
PREQUANTIZED_REVISION = "7fd5321202831de6c833bd55f318c2f5e92a1bdd"

OPTIMIZATION_PROFILES = {
    "baseline",
    "direct-dispatch",
    "cutlass-sm120",
    "cutlass-final",
}


def _require_nvfp4_linears(module, *, expected: int, component: str) -> int:
    import torchao.prototype.mx_formats  # noqa: F401
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
    import torch

    count = sum(
        1
        for child in module.modules()
        if isinstance(child, torch.nn.Linear)
        and isinstance(child.weight, NVFP4Tensor)
    )
    if count != expected:
        raise RuntimeError(
            f"{component} is not fully quantized to NVFP4: expected {expected} linear layers, found {count}"
        )
    invalid = []
    for name, child in module.named_modules():
        weight = getattr(child, "weight", None)
        if weight is None or not isinstance(weight, NVFP4Tensor):
            continue
        config = getattr(weight, "act_quant_kwargs", None)
        if config is None or not getattr(config, "use_dynamic_per_tensor_scale", False):
            invalid.append(name)
    if invalid:
        raise RuntimeError(
            f"{component} contains NVFP4 weights without dynamic activation quantization: {invalid[:5]}"
        )
    return count


def _require_prequantized_loader(model, *, component: str) -> None:
    quantizer = getattr(model, "hf_quantizer", None)
    if quantizer is None or not getattr(quantizer, "pre_quantized", False):
        raise RuntimeError(
            f"{component} was not loaded as a pre-quantized checkpoint; refusing a runtime-quantized fallback"
        )


def _load_prequantized_components(
    *, repo_id: str, revision: str, dtype, token: str | None, load_transformer: bool = True
):
    import torchao.prototype.mx_formats  # noqa: F401
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM

    manifest_path = hf_hub_download(
        repo_id=repo_id, filename="manifest.json", revision=revision, token=token
    )
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("quantization", {}).get("format") != "torchao-nvfp4":
        raise RuntimeError(f"Unexpected artifact format in {repo_id}@{revision}")
    transformer = None
    if load_transformer:
        from diffusers import Flux2Transformer2DModel

        transformer = Flux2Transformer2DModel.from_pretrained(
            repo_id,
            subfolder="transformer",
            revision=revision,
            token=token,
            torch_dtype=dtype,
            local_files_only=False,
            use_safetensors=False,
        )
    text_encoder = AutoModelForCausalLM.from_pretrained(
        repo_id,
        subfolder="text_encoder",
        revision=revision,
        token=token,
        torch_dtype=dtype,
        local_files_only=False,
    )
    if transformer is not None:
        _require_prequantized_loader(transformer, component="Transformer")
    _require_prequantized_loader(text_encoder, component="Qwen text encoder")
    transformer_count = (
        _require_nvfp4_linears(transformer, expected=109, component="Transformer")
        if transformer is not None
        else None
    )
    decoder = text_encoder.model
    if len(decoder.layers) != 27:
        raise RuntimeError(f"Pre-quantized Qwen artifact must contain 27 layers, found {len(decoder.layers)}")
    text_encoder_count = _require_nvfp4_linears(
        decoder, expected=27 * 7, component="Qwen decoder"
    )
    return transformer, text_encoder, {
        "artifact_repo_id": repo_id,
        "artifact_revision": revision,
        "weights_loaded_prequantized": True,
        "transformer_loaded_from_prequantized_artifact": transformer is not None,
        "transformer_nvfp4_linear_count": transformer_count,
        "text_encoder_nvfp4_linear_count": text_encoder_count,
        "text_encoder_decoder_layers": 27,
    }


def _build_sm120_fast_ops_extension(source_dir: Path):
    """Build or load the lightweight CUDA fast-ops extension (fused amax+scales)."""
    import hashlib
    import importlib.util
    import shutil
    import torch
    from torch.utils.cpp_extension import load

    src_path = source_dir / "sm120_fast_ops.cu"
    if not src_path.is_file():
        return None
    src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
    ext_cache_dir = (
        Path(VOLUME_MOUNT) / "compiled_caches" / "sm120_fast_ops_ext" / f"cu130_sm120f_{src_hash}"
    )
    cached_so = ext_cache_dir / "klein_sm120_fast_ops_ext.so"
    if cached_so.is_file():
        local_so = Path(f"/tmp/klein_sm120_fast_ops_ext_{src_hash}.so")
        shutil.copy2(cached_so, local_so)
        spec = importlib.util.spec_from_file_location("klein_sm120_fast_ops_ext", str(local_so))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to create module spec for {local_so}")
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
    else:
        local_build_dir = Path(f"/tmp/klein_sm120_fast_ops_build_{src_hash}")
        local_build_dir.mkdir(parents=True, exist_ok=True)
        previous_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
        try:
            ext = load(
                name="klein_sm120_fast_ops_ext",
                sources=[str(src_path)],
                build_directory=str(local_build_dir),
                extra_cuda_cflags=["-O3", "-std=c++17", "-arch=sm_120f"],
                with_cuda=True,
                verbose=False,
            )
        finally:
            if previous_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch
        built_so = local_build_dir / "klein_sm120_fast_ops_ext.so"
        if built_so.is_file():
            ext_cache_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built_so, cached_so)
            MODEL_VOLUME.commit()
    if hasattr(torch.ops, "klein_fast") and hasattr(torch.ops.klein_fast, "nvfp4_amax_scales"):
        print(f"sm120_fast_ops_extension=loaded hash={src_hash}")
    return ext


def _build_sm120_nvfp4_extension():
    """Build the pinned CUTLASS 4.5.2 SM120 NVFP4 extension in the Modal image."""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    if torch.version.cuda is None or int(torch.version.cuda.split(".", maxsplit=1)[0]) < 13:
        raise RuntimeError(f"SM120 CUTLASS NVFP4 requires CUDA 13+, got {torch.version.cuda}")
    capability = torch.cuda.get_device_capability()
    if capability != (12, 0):
        raise RuntimeError(f"SM120 CUTLASS NVFP4 requires compute capability 12.0, got {capability}")
    if CUDA_HOME is None or not (Path(CUDA_HOME) / "bin" / "nvcc").is_file():
        raise RuntimeError(f"SM120 CUTLASS build requires NVCC, CUDA_HOME={CUDA_HOME!r}")

    source_dir = Path("/root/klein4B/cuda_kernels")
    cutlass_version_header = Path("/root/cutlass/include/cutlass/version.h")
    cutlass_util_include = Path("/root/cutlass/tools/util/include")
    packed_stride_header = cutlass_util_include / "cutlass" / "util" / "packed_stride.hpp"
    if not cutlass_version_header.is_file():
        raise FileNotFoundError(f"CUTLASS version header not found: {cutlass_version_header}")
    if not packed_stride_header.is_file():
        raise FileNotFoundError(
            "CUTLASS utility headers were not copied into the image: "
            f"missing={packed_stride_header}"
        )
    version_text = cutlass_version_header.read_text(encoding="utf-8")

    def version_component(name: str) -> int:
        match = re.search(rf"^#define CUTLASS_{name} (\d+)$", version_text, re.MULTILINE)
        if match is None:
            raise RuntimeError(f"CUTLASS version header is missing CUTLASS_{name}")
        return int(match.group(1))

    cutlass_version = tuple(version_component(name) for name in ("MAJOR", "MINOR", "PATCH"))
    if cutlass_version != (4, 5, 2):
        raise RuntimeError(
            "SM120 NVFP4 extension is pinned to CUTLASS 4.5.2, "
            f"found={'.'.join(map(str, cutlass_version))}"
        )

    import hashlib
    import importlib.util
    import shutil

    source_files = [
        source_dir / "sm120_nvfp4.cpp",
        source_dir / "sm120_nvfp4.cu",
    ]
    source_hasher = hashlib.sha256()
    for src_path in source_files:
        source_hasher.update(src_path.name.encode("utf-8"))
        source_hasher.update(src_path.read_bytes())
    source_hash = source_hasher.hexdigest()[:16]
    ext_cache_dir = (
        Path(VOLUME_MOUNT) / "compiled_caches" / "sm120_nvfp4_ext" / f"cu130_sm120f_{source_hash}"
    )
    cached_so = ext_cache_dir / "klein_sm120_nvfp4_ext.so"

    if cached_so.is_file():
        local_so = Path(f"/tmp/klein_sm120_nvfp4_ext_{source_hash}.so")
        shutil.copy2(cached_so, local_so)
        spec = importlib.util.spec_from_file_location("klein_sm120_nvfp4_ext", str(local_so))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to create module spec for {local_so}")
        extension = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(extension)
    else:
        local_build_dir = Path(f"/tmp/klein_sm120_nvfp4_build_{source_hash}")
        local_build_dir.mkdir(parents=True, exist_ok=True)
        previous_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
        try:
            extension = load(
                name="klein_sm120_nvfp4_ext",
                sources=[str(p) for p in source_files],
                build_directory=str(local_build_dir),
                extra_include_paths=["/root/cutlass/include", str(cutlass_util_include)],
                extra_cflags=["-O3", "-std=c++17"],
                extra_cuda_cflags=["-O3", "-std=c++17", "-arch=sm_120f"],
                with_cuda=True,
                verbose=True,
            )
        finally:
            if previous_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch
        built_so = local_build_dir / "klein_sm120_nvfp4_ext.so"
        if built_so.is_file():
            ext_cache_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built_so, cached_so)
            MODEL_VOLUME.commit()

    from cuda_kernels.sm120_nvfp4 import register_extension

    register_extension(extension)
    if not hasattr(torch.ops.klein_sm120, "nvfp4_gemm_out"):
        raise RuntimeError("SM120 extension loaded without nvfp4_gemm_out")
    dispatch_checks = {
        key: bool(
            torch._C._dispatch_has_kernel_for_dispatch_key("klein_sm120::nvfp4_gemm_out", key)
        )
        for key in ("CUDA", "Meta")
    }
    if not all(dispatch_checks.values()):
        raise RuntimeError(f"SM120 extension dispatch registration incomplete: {dispatch_checks}")
    print(
        "sm120_nvfp4_extension=loaded "
        "cutlass=4.5.2 tiles=128x128x256,128x128x128,128x64x256,128x64x128,"
        "128x32x256,128x32x128 cluster=1x1x1 "
        f"dispatch={json.dumps(dispatch_checks, sort_keys=True)}"
    )
    _build_sm120_fast_ops_extension(source_dir)
    return extension


def _load_runtime_quantized_transformer(
    *, model_dir: str, dtype, local_files_only: bool, fuse_qkv_before_quantization: bool
):
    """Load the BF16 transformer and reproduce the reference's quantize topology."""
    import torch
    from diffusers import Flux2Transformer2DModel
    from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
    from torchao.quantization import quantize_

    config = NVFP4DynamicActivationNVFP4WeightConfig(
        use_triton_kernel=True,
        use_dynamic_per_tensor_scale=True,
    )
    transformer = Flux2Transformer2DModel.from_pretrained(
        model_dir,
        subfolder="transformer",
        torch_dtype=dtype,
        local_files_only=local_files_only,
    ).to("cuda")

    if not fuse_qkv_before_quantization:
        quantize_(transformer, config)
        count = _require_nvfp4_linears(transformer, expected=109, component="runtime transformer")
        transformer._klein_prequant_qkv_fusion_report = {
            "requested": False,
            "enabled": False,
            "fused_double_blocks": 0,
            "nvfp4_linear_modules": count,
            "expected_nvfp4_gemms_per_step": 109,
        }
        return transformer

    expected_fused_modules = len(transformer.transformer_blocks)
    transformer.fuse_qkv_projections()
    transformer._is_qkv_fused = True
    fused_modules = [
        module
        for module in transformer.modules()
        if module.__class__.__name__ == "Flux2Attention"
        and getattr(module, "fused_projections", False)
    ]
    if len(fused_modules) != expected_fused_modules:
        raise RuntimeError(
            "BF16-first QKV fusion did not cover every double-stream block: "
            f"expected={expected_fused_modules}, observed={len(fused_modules)}"
        )
    if not all(
        hasattr(module, "to_qkv") and hasattr(module, "to_added_qkv") for module in fused_modules
    ):
        raise RuntimeError("BF16-first QKV fusion produced an incomplete Flux2Attention topology")

    inactive_projection_ids = {
        id(projection)
        for module in fused_modules
        for projection in (
            module.to_q,
            module.to_k,
            module.to_v,
            module.add_q_proj,
            module.add_k_proj,
            module.add_v_proj,
        )
    }

    def active_linear_filter(module: torch.nn.Module, _fqn: str) -> bool:
        return isinstance(module, torch.nn.Linear) and id(module) not in inactive_projection_ids

    quantize_(transformer, config, filter_fn=active_linear_filter)
    count = sum(
        1
        for module in transformer.modules()
        if isinstance(module, torch.nn.Linear)
        and module.weight.__class__.__name__ == "NVFP4Tensor"
    )
    expected_count = 109 - 4 * len(fused_modules)
    if count != expected_count:
        raise RuntimeError(
            "BF16-first QKV fusion produced an unexpected NVFP4 topology: "
            f"expected={expected_count}, observed={count}"
        )

    projection_validation = []
    generator = torch.Generator(device="cuda").manual_seed(0)
    with torch.inference_mode():
        for block_index, module in enumerate(fused_modules):
            sample = torch.randn(
                (128, module.to_q.in_features),
                generator=generator,
                device="cuda",
                dtype=dtype,
            )
            for stream, fused, separate in (
                ("image", module.to_qkv, (module.to_q, module.to_k, module.to_v)),
                (
                    "text",
                    module.to_added_qkv,
                    (module.add_q_proj, module.add_k_proj, module.add_v_proj),
                ),
            ):
                bf16_reference = torch.cat([projection(sample) for projection in separate], dim=-1).float()
                nvfp4_reference_parts = []
                for projection in separate:
                    quantized_projection = torch.nn.Linear(
                        projection.in_features,
                        projection.out_features,
                        bias=projection.bias is not None,
                        device=projection.weight.device,
                        dtype=projection.weight.dtype,
                    )
                    quantized_projection.load_state_dict(projection.state_dict())
                    quantize_(quantized_projection, config)
                    nvfp4_reference_parts.append(quantized_projection(sample))
                reference = torch.cat(nvfp4_reference_parts, dim=-1).float()
                candidate = fused(sample).float()
                incremental_difference = candidate - reference
                bf16_difference = candidate - bf16_reference
                relative_l2 = float(
                    torch.linalg.vector_norm(incremental_difference)
                    .div(torch.linalg.vector_norm(reference).clamp_min(1e-12))
                    .item()
                )
                cosine = float(
                    torch.nn.functional.cosine_similarity(
                        candidate.flatten(), reference.flatten(), dim=0
                    ).item()
                )
                bf16_relative_l2 = float(
                    torch.linalg.vector_norm(bf16_difference)
                    .div(torch.linalg.vector_norm(bf16_reference).clamp_min(1e-12))
                    .item()
                )
                bf16_cosine = float(
                    torch.nn.functional.cosine_similarity(
                        candidate.flatten(), bf16_reference.flatten(), dim=0
                    ).item()
                )
                projection_validation.append(
                    {
                        "block": block_index,
                        "stream": stream,
                        "incremental_relative_l2": relative_l2,
                        "incremental_cosine": cosine,
                        "bf16_relative_l2": bf16_relative_l2,
                        "bf16_cosine": bf16_cosine,
                        "max_abs": float(incremental_difference.abs().max().item()),
                    }
                )

    rejected_projections = [
        item
        for item in projection_validation
        if item["incremental_relative_l2"] > 0.1 or item["incremental_cosine"] < 0.99
    ]
    if rejected_projections:
        transformer.unfuse_qkv_projections()
        transformer._is_qkv_fused = False

        def original_projection_filter(module: torch.nn.Module, _fqn: str) -> bool:
            return isinstance(module, torch.nn.Linear) and id(module) in inactive_projection_ids

        quantize_(transformer, config, filter_fn=original_projection_filter)
        fallback_count = _require_nvfp4_linears(
            transformer, expected=109, component="runtime transformer fallback"
        )
        transformer._klein_prequant_qkv_fusion_report = {
            "requested": True,
            "enabled": False,
            "fallback": "separate-torchao-nvfp4-projections",
            "rejected_projection_count": len(rejected_projections),
            "fused_double_blocks": 0,
            "nvfp4_linear_modules": fallback_count,
            "expected_nvfp4_gemms_per_step": 109,
            "projection_validation": projection_validation,
        }
        return transformer

    transformer._klein_prequant_qkv_fusion_report = {
        "requested": True,
        "enabled": True,
        "fused_double_blocks": len(fused_modules),
        "nvfp4_linear_modules": count,
        "inactive_bf16_fallback_projections": len(inactive_projection_ids),
        "expected_nvfp4_gemms_per_step": count,
        "projection_validation": projection_validation,
    }
    return transformer


def _optimization_profile_config(profile: str) -> dict[str, object]:
    """Return explicit backend knobs for one reproducible A/B profile."""
    if profile not in OPTIMIZATION_PROFILES:
        raise ValueError(
            f"optimization_profile must be one of {sorted(OPTIMIZATION_PROFILES)}, got {profile!r}"
        )
    if profile == "baseline":
        return {
            "nvfp4_gemm_backend": "torch-scaled-mm",
            "direct_nvfp4_dispatch": False,
            "runtime_quantized_transformer": False,
            "fuse_qkv_before_quantization": False,
            "fused_qkv_packing": False,
            "overlap_preparation": False,
        }
    if profile == "direct-dispatch":
        return {
            "nvfp4_gemm_backend": "torch-scaled-mm",
            "direct_nvfp4_dispatch": True,
            "runtime_quantized_transformer": False,
            "fuse_qkv_before_quantization": False,
            "fused_qkv_packing": False,
            "overlap_preparation": False,
        }
    if profile == "cutlass-sm120":
        return {
            "nvfp4_gemm_backend": "cutlass-sm120",
            "direct_nvfp4_dispatch": True,
            "runtime_quantized_transformer": False,
            "fuse_qkv_before_quantization": False,
            "fused_qkv_packing": False,
            "overlap_preparation": False,
        }
    return {
        "nvfp4_gemm_backend": "cutlass-sm120",
        "direct_nvfp4_dispatch": True,
        "runtime_quantized_transformer": True,
        "fuse_qkv_before_quantization": True,
        "fused_qkv_packing": True,
        "overlap_preparation": True,
    }


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    fraction = index - lo
    return ordered[lo] * (1 - fraction) + ordered[hi] * fraction


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": _percentile(values, 0.95),
        "min": min(values),
    }


def _prepare_modal_runtime() -> None:
    repo_root = Path("/root/klein4B")
    os.chdir(repo_root)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    diffusers_root = Path("/root/diffusers/src")
    if str(diffusers_root) not in sys.path:
        sys.path.insert(0, str(diffusers_root))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")


def _timed_call(torch, fn):
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    start_event.record()
    output, metadata = fn()
    end_event.record()
    end_event.synchronize()
    return output, metadata, (time.perf_counter() - wall_start) * 1000.0, start_event.elapsed_time(end_event)
