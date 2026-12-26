"""Modal benchmark for four-step FLUX.2 Klein progressive resolution.

Run one isolated method per Modal invocation:

    modal run progressive_resolution_benchmark.py --mode dct_rewind
    modal run progressive_resolution_benchmark.py --mode selflift_zero
    modal run progressive_resolution_benchmark.py --mode dct_rewind \
        --optimization-profile cutlass-final

Both modes retain all four distilled denoiser evaluations. Compilation and
autotuning are completed in warmups; the measured request includes prompt
encoding, resolution-specific image encodes, transition work, all four denoiser
calls, and final VAE decode. DCT uses the approved TAEF2 path. Canonical
SelfLift uses the native FLUX.2 encoder-decoder VAE required by the reference
implementation; an explicit `use_taef2_for_selflift` flag exists only for a
separately labeled fast-TAEF2 approximation experiment.

`cutlass-final` is opt-in: it ports the reference 105.86 ms backend topology,
but its latency must be measured independently for each progressive method.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import modal

PROGRESSIVE_APP = modal.App("klein4b-progressive-resolution-bench")
HF_SECRET = modal.Secret.from_name("huggingface-secret")


def _workspace_root() -> Path:
    return Path(__file__).resolve().parent


REFERENCE_AO_REVISION = "5f2baf9d575cf732362594c998c399902942531f"
REFERENCE_AO_SOURCE = _workspace_root() / "vendor" / "ao"


image = (
    # The CUTLASS SM120 extension is compiled inside the image.  CUDA 12.4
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


MODEL_VOLUME = modal.Volume.from_name("flux2-klein-4b-diffusers-assets", create_if_missing=False)
VOLUME_MOUNT = "/mnt/flux2-klein-4b-assets"
PREQUANTIZED_REPO_ID = "Yuvrajxms09/klein-torchao-artifacts"
PREQUANTIZED_REVISION = "7fd5321202831de6c833bd55f318c2f5e92a1bdd"


DEFAULT_BENCHMARK_PROMPTS: tuple[str, ...] = (
    "from top angle",
    "on a bike",
    "on a mountain road",
    "in a rainy city at night",
    "under golden sunset light",
    "in a snowy forest",
    "with a cinematic teal and orange look",
    "as a watercolor painting",
    "as a realistic product photo",
    "with dramatic studio lighting",
    "in a futuristic cyberpunk street",
    "as a vintage film photograph",
    "with soft pastel colors",
    "as a high-detail oil painting",
    "in a desert at noon",
    "with neon reflections on wet pavement",
    "as a comic book illustration",
    "with a minimalist background",
    "in a lush tropical jungle",
    "as a high contrast black and white photo",
    "from top angle",
    "on a bike",
    "on a mountain road",
    "in a rainy city at night",
)

EAGER_VISUAL_PROMPTS: tuple[str, ...] = (
    "make the blue car black",
    "put the blue car in a night scene",
    "make the blue car a rainy-season scene",
)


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
                # PyTorch does not accept the family suffix in TORCH_CUDA_ARCH_LIST;
                # use the exact SM120f target explicitly for this extension.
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

    # This is the reference parity check: use the same relative-L2/cosine
    # thresholds as the cloned benchmark.  FP4 max-absolute error alone is too
    # strict for this quantizer and is not the reference acceptance criterion.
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
        # Keep the reference's safe fallback.  The cutlass-final profile will
        # reject this topology later because fused QKV packing requires 5
        # fused double-stream blocks and the 89-linear layout.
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


def _safe_prompt_slug(prompt: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^\w\s-]", "", prompt.lower())
    slug = re.sub(r"[-\s]+", "-", slug).strip("-")[:max_len]
    return slug or "prompt"


def _save_benchmark_images_after_timing(*, images, prompts, base_dir, volume, volume_mount, benchmark_result=None):
    base_dir = Path(base_dir).expanduser().resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    run_dir = base_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=True)
    for index, (prompt, image_item) in enumerate(zip(prompts, images), start=1):
        image_item.save(run_dir / f"{index:02d}_{_safe_prompt_slug(prompt)}.png", format="PNG")
    (run_dir / "prompts.txt").write_text(
        "\n".join(f"{index:02d}\t{prompt}" for index, prompt in enumerate(prompts, start=1)) + "\n",
        encoding="utf-8",
    )
    if benchmark_result is not None:
        (run_dir / "benchmark.json").write_text(
            json.dumps(benchmark_result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if run_dir.is_relative_to(Path(volume_mount).resolve()):
        volume.commit()
    return run_dir


LOW_HEIGHT = 192
LOW_WIDTH = 288

OPTIMIZATION_PROFILES = {
    "baseline",
    "direct-dispatch",
    "cutlass-sm120",
    "cutlass-final",
}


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
    # This is the reference repository's 105.86 ms kernel topology adapted to
    # the current four-step progressive caller.  It must use the BF16 model
    # transformer because QKV fusion has to happen before NVFP4 quantization.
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


def _configure_pipeline(
    pipe,
    *,
    taef2_cache_dir: str,
    compile_graphs: bool = True,
    use_taef2: bool = True,
    nvfp4_gemm_backend: str = "torch-scaled-mm",
    direct_nvfp4_dispatch: bool = False,
    fuse_qkv: bool = False,
    fused_qkv_packing: bool = False,
    use_fp8_attention: bool = False,
    use_sage_attention: bool = False,
    use_sage3_attention: bool = False,
    static_activation_scales: dict | None = None,
    qwen_static_activation_scales: dict | None = None,
    max_sequence_length: int = 512,
    low_res_ref_for_low_steps: bool = False,
    reuse_step2_blocks: int = 0,
    reuse_step3_blocks: int = 0,
):
    import torch

    pipe.set_progress_bar_config(disable=True)
    pipe._cache_image_latent_ids = True
    pipe._cache_timesteps = True
    pipe = pipe.to("cuda")
    if use_taef2:
        from taef2_vae import replace_pipeline_vae_with_taef2

        replace_pipeline_vae_with_taef2(pipe, cache_dir=taef2_cache_dir)
        if hasattr(pipe.vae, "taesd") and hasattr(pipe.vae.taesd, "decoder"):
            pipe.vae.taesd.decoder.to(memory_format=torch.channels_last)
        pipe.vae.to(memory_format=torch.channels_last)
    else:
        pipe.vae.eval().requires_grad_(False)
        if not hasattr(pipe.vae, "bn") or not hasattr(pipe.vae.bn, "running_mean"):
            raise RuntimeError(
                "SelfLift requires the standard FLUX.2 VAE with BatchNorm statistics"
            )
    vae_constant_ref = torch.empty(
        (), device=pipe.vae.bn.running_mean.device, dtype=pipe.vae.dtype
    )
    pipe._get_vae_bn_constants(vae_constant_ref)
    pipe.transformer.set_attention_backend("native")

    backend_report = {
        "nvfp4_gemm_backend": nvfp4_gemm_backend,
        "direct_nvfp4_dispatch_requested": direct_nvfp4_dispatch,
        "fused_qkv_packing_requested": fused_qkv_packing,
        "sm120_extension_loaded": False,
    }
    if nvfp4_gemm_backend not in {"torch-scaled-mm", "cutlass-sm120"}:
        raise ValueError(f"unsupported NVFP4 GEMM backend: {nvfp4_gemm_backend!r}")
    if nvfp4_gemm_backend == "cutlass-sm120":
        _build_sm120_nvfp4_extension()
        backend_report["sm120_extension_loaded"] = True
    if direct_nvfp4_dispatch or fused_qkv_packing:
        from cache_dit_klein import prepare_transformer_for_speed

        attention_backend = prepare_transformer_for_speed(
            pipe,
            backend="native",
            fuse_qkv=fuse_qkv,
            direct_nvfp4_dispatch=direct_nvfp4_dispatch,
            fused_qkv_packing=fused_qkv_packing,
            nvfp4_gemm_backend=nvfp4_gemm_backend,
            static_activation_scales=static_activation_scales,
            max_sequence_length=max_sequence_length,
            low_res_ref_for_low_steps=low_res_ref_for_low_steps,
        )
        backend_report["attention_backend"] = attention_backend
        backend_report["direct_nvfp4_dispatch"] = getattr(
            pipe.transformer, "_klein_nvfp4_dispatch_report", None
        )
        backend_report["prequant_qkv_fusion"] = getattr(
            pipe.transformer, "_klein_prequant_qkv_fusion_report", None
        )
        backend_report["fused_qkv_packing"] = getattr(
            pipe.transformer, "_klein_fused_qkv_packing_report", None
        )
        if direct_nvfp4_dispatch and not backend_report["direct_nvfp4_dispatch"]:
            raise RuntimeError("direct NVFP4 dispatch was requested but no patch report was produced")
        if nvfp4_gemm_backend == "cutlass-sm120":
            dispatch_report = backend_report["direct_nvfp4_dispatch"]
            selected_counts = dispatch_report.get("selected_backend_counts", {})
            patched_count = int(dispatch_report.get("patched", 0))
            cutlass_count = int(selected_counts.get("cutlass-sm120", 0))
            if cutlass_count == 0 or sum(selected_counts.values()) != patched_count:
                raise RuntimeError(
                    "explicit CUTLASS profile failed to patch NVFP4 linears: "
                    f"cutlass={cutlass_count} patched={patched_count} "
                    f"selected={selected_counts}"
                )
        if fused_qkv_packing:
            packing_report = backend_report["fused_qkv_packing"]
            if not packing_report or packing_report.get("patched_double_blocks") != 5 or packing_report.get(
                "patched_single_blocks"
            ) != 20:
                raise RuntimeError(f"fused QKV packing did not cover the Klein topology: {packing_report}")
            if use_sage3_attention:
                from cuda_kernels.triton_qkv import SAGE3_ATTENTION_BACKEND
                from sageattn3 import sageattn3_blackwell

                sage3_blocks = 0
                for block in (*pipe.transformer.transformer_blocks, *pipe.transformer.single_transformer_blocks):
                    block.attn.processor._attention_backend = SAGE3_ATTENTION_BACKEND
                    sage3_blocks += 1
                gen = torch.Generator(device="cuda").manual_seed(0)
                sage3_bench = {}
                for seq_test in (688, 1984):
                    q_t = torch.randn((1, 24, seq_test, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
                    k_t = torch.randn((1, 24, seq_test, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
                    v_t = torch.randn((1, 24, seq_test, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
                    ref_out = torch.nn.functional.scaled_dot_product_attention(q_t, k_t, v_t)
                    s3_out = sageattn3_blackwell(q_t, k_t, v_t, is_causal=False)
                    cos_sim = float(
                        torch.nn.functional.cosine_similarity(
                            s3_out.float().flatten(), ref_out.float().flatten(), dim=0
                        ).item()
                    )
                    for _ in range(5):
                        _ = torch.nn.functional.scaled_dot_product_attention(q_t, k_t, v_t)
                        _ = sageattn3_blackwell(q_t, k_t, v_t, is_causal=False)
                    s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s1.record()
                    for _ in range(30):
                        _ = torch.nn.functional.scaled_dot_product_attention(q_t, k_t, v_t)
                    e1.record()
                    s2, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s2.record()
                    for _ in range(30):
                        _ = sageattn3_blackwell(q_t, k_t, v_t, is_causal=False)
                    e2.record()
                    torch.cuda.synchronize()
                    ref_ms = s1.elapsed_time(e1) / 30.0
                    s3_ms = s2.elapsed_time(e2) / 30.0
                    sage3_bench[str(seq_test)] = {
                        "ref_ms": round(ref_ms, 4),
                        "sage3_ms": round(s3_ms, 4),
                        "speedup": round(ref_ms / s3_ms, 3),
                        "cosine": round(cos_sim, 6),
                    }
                print(f"sage3_attention=enabled blocks={sage3_blocks} bench={json.dumps(sage3_bench, sort_keys=True)}")
                backend_report["attention_backend"] = SAGE3_ATTENTION_BACKEND
                backend_report["sage3_attention"] = {"blocks": sage3_blocks, "bench": sage3_bench}
            elif use_sage_attention:
                from cuda_kernels.triton_qkv import SAGE_ATTENTION_BACKEND
                from sageattention import sageattn

                sage_blocks = 0
                for block in (*pipe.transformer.transformer_blocks, *pipe.transformer.single_transformer_blocks):
                    block.attn.processor._attention_backend = SAGE_ATTENTION_BACKEND
                    sage_blocks += 1
                gen = torch.Generator(device="cuda").manual_seed(0)
                sage_bench = {}
                for seq_test in (688, 1984):
                    q_t = torch.randn((1, seq_test, 24, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
                    k_t = torch.randn((1, seq_test, 24, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
                    v_t = torch.randn((1, seq_test, 24, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
                    ref_out = torch.nn.functional.scaled_dot_product_attention(
                        q_t.transpose(1, 2), k_t.transpose(1, 2), v_t.transpose(1, 2)
                    ).transpose(1, 2)
                    sage_out = sageattn(q_t, k_t, v_t, tensor_layout="NHD", is_causal=False)
                    cos_sim = float(
                        torch.nn.functional.cosine_similarity(
                            sage_out.float().flatten(), ref_out.float().flatten(), dim=0
                        ).item()
                    )
                    for _ in range(5):
                        _ = torch.nn.functional.scaled_dot_product_attention(
                            q_t.transpose(1, 2), k_t.transpose(1, 2), v_t.transpose(1, 2)
                        )
                        _ = sageattn(q_t, k_t, v_t, tensor_layout="NHD", is_causal=False)
                    s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s1.record()
                    for _ in range(30):
                        _ = torch.nn.functional.scaled_dot_product_attention(
                            q_t.transpose(1, 2), k_t.transpose(1, 2), v_t.transpose(1, 2)
                        )
                    e1.record()
                    s2, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s2.record()
                    for _ in range(30):
                        _ = sageattn(q_t, k_t, v_t, tensor_layout="NHD", is_causal=False)
                    e2.record()
                    torch.cuda.synchronize()
                    ref_ms = s1.elapsed_time(e1) / 30.0
                    sage_ms = s2.elapsed_time(e2) / 30.0
                    sage_bench[str(seq_test)] = {
                        "ref_ms": round(ref_ms, 4),
                        "sage_ms": round(sage_ms, 4),
                        "speedup": round(ref_ms / sage_ms, 3),
                        "cosine": round(cos_sim, 6),
                    }
                print(f"sage_attention=enabled blocks={sage_blocks} bench={json.dumps(sage_bench, sort_keys=True)}")
                backend_report["attention_backend"] = SAGE_ATTENTION_BACKEND
                backend_report["sage_attention"] = {"blocks": sage_blocks, "bench": sage_bench}
            elif use_fp8_attention:
                from cuda_kernels.triton_qkv import TRITON_FP8_ATTENTION_BACKEND
                from cuda_kernels.triton_fp8_attn import triton_fp8_attention

                fp8_attn_blocks = 0
                for block in (*pipe.transformer.transformer_blocks, *pipe.transformer.single_transformer_blocks):
                    block.attn.processor._attention_backend = TRITON_FP8_ATTENTION_BACKEND
                    fp8_attn_blocks += 1
                # Quick startup validation & microbenchmark vs native FA2
                gen = torch.Generator(device="cuda").manual_seed(0)
                q_t = torch.randn((1, 2240, 24, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
                k_t = torch.randn((1, 2240, 24, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
                v_t = torch.randn((1, 2240, 24, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
                ref_out = torch.nn.functional.scaled_dot_product_attention(
                    q_t.transpose(1, 2), k_t.transpose(1, 2), v_t.transpose(1, 2)
                ).transpose(1, 2)
                fp8_out = triton_fp8_attention(q_t, k_t, v_t)
                cos_sim = float(
                    torch.nn.functional.cosine_similarity(
                        fp8_out.float().flatten(), ref_out.float().flatten(), dim=0
                    ).item()
                )
                print(f"triton_fp8_attention=enabled blocks={fp8_attn_blocks} cosine={cos_sim:.6f}")
                backend_report["attention_backend"] = TRITON_FP8_ATTENTION_BACKEND
                backend_report["triton_fp8_attention"] = {
                    "blocks": fp8_attn_blocks,
                    "cosine_2240": cos_sim,
                }
        if direct_nvfp4_dispatch and hasattr(pipe, "text_encoder") and hasattr(pipe.text_encoder, "model"):
            from cache_dit_klein import patch_qwen_text_encoder_for_speed

            backend_report["text_encoder_nvfp4_dispatch"] = patch_qwen_text_encoder_for_speed(
                pipe.text_encoder.model,
                gemm_backend=nvfp4_gemm_backend,
                validate=True,
                sequence_length=max_sequence_length,
                static_activation_scales=qwen_static_activation_scales,
            )
    pipe._klein_progressive_backend_report = backend_report

    if reuse_step2_blocks > 0 or reuse_step3_blocks > 0:
        from cache_dit_klein import install_single_block_residual_reuse

        backend_report["single_block_residual_reuse"] = install_single_block_residual_reuse(
            pipe.transformer,
            step2_skip=reuse_step2_blocks,
            step3_skip=reuse_step3_blocks,
        )

    if not compile_graphs:
        if direct_nvfp4_dispatch and hasattr(pipe, "text_encoder"):
            from cache_dit_klein import (
                install_qwen_eager_cudagraph,
                install_taef2_eager_cudagraph,
                install_transformer_eager_cudagraph,
            )

            install_qwen_eager_cudagraph(pipe.text_encoder)
            install_transformer_eager_cudagraph(pipe.transformer)
            if getattr(pipe.vae, "_is_taef2", False):
                install_taef2_eager_cudagraph(pipe.vae)
        return pipe

    pipe.text_encoder.model = torch.compile(
        pipe.text_encoder.model,
        mode="max-autotune",
        fullgraph=False,
        dynamic=False,
    )

    torch._inductor.config.conv_1x1_as_mm = True
    torch._inductor.config.coordinate_descent_tuning = True
    torch._inductor.config.coordinate_descent_check_all_directions = True
    torch._inductor.config.epilogue_fusion = False

    pipe.transformer = torch.compile(
        pipe.transformer,
        mode="max-autotune",
        fullgraph=False,
        dynamic=False,
    )

    def _vae_encode_fn(image, generator):
        return pipe._encode_vae_image(image=image, generator=generator)

    pipe._vae_encode_fn = torch.compile(
        _vae_encode_fn,
        mode="max-autotune-no-cudagraphs",
        fullgraph=False,
        dynamic=False,
    )

    def _vae_decode_fn(latents):
        return pipe.vae.decode(latents, return_dict=False)[0]

    pipe._vae_decode_fn = torch.compile(
        _vae_decode_fn,
        mode="max-autotune",
        fullgraph=False,
        dynamic=False,
    )
    return pipe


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


def _load_pipeline_and_inputs(
    *,
    model_dir: str,
    prequantized_repo_id: str,
    prequantized_revision: str,
    image_path: str,
    height: int,
    width: int,
    taef2_cache_dir: str,
    local_files_only: bool,
    compile_graphs: bool,
    use_taef2: bool,
    optimization_profile: str,
    use_fp8_attention: bool = False,
    use_sage_attention: bool = False,
    use_sage3_attention: bool = False,
    use_static_act_scales: bool = False,
    low_res_ref_for_low_steps: bool = False,
    max_sequence_length: int = 512,
    reuse_step2_blocks: int = 0,
    reuse_step3_blocks: int = 0,
):
    import torch
    from PIL import Image
    from klein_pipeline import Flux2KleinPipeline

    if not Path(model_dir).exists():
        raise FileNotFoundError(f"model_dir not found: {model_dir}")
    if not Path(image_path).exists():
        raise FileNotFoundError(f"image_path not found: {image_path}")

    input_image = Image.open(image_path).convert("RGB").resize((width, height))
    dtype = torch.bfloat16
    profile = _optimization_profile_config(optimization_profile)
    transformer, text_encoder, prequantized_report = _load_prequantized_components(
        repo_id=prequantized_repo_id,
        revision=prequantized_revision,
        dtype=dtype,
        token=os.environ.get("HF_TOKEN"),
        load_transformer=not profile["runtime_quantized_transformer"],
    )
    if profile["runtime_quantized_transformer"]:
        transformer = _load_runtime_quantized_transformer(
            model_dir=model_dir,
            dtype=dtype,
            local_files_only=local_files_only,
            fuse_qkv_before_quantization=profile["fuse_qkv_before_quantization"],
        )
        prequantized_report["runtime_quantized_transformer"] = True
        prequantized_report["runtime_transformer_qkv_fusion"] = getattr(
            transformer, "_klein_prequant_qkv_fusion_report", None
        )
    pipe = Flux2KleinPipeline.from_pretrained(
        model_dir,
        transformer=transformer,
        text_encoder=text_encoder,
        torch_dtype=dtype,
        local_files_only=local_files_only,
    )
    prepared_image = pipe.image_processor.preprocess(
        input_image, height=height, width=width, resize_mode="crop"
    )
    if prepared_image.device.type == "cpu" and not prepared_image.is_pinned():
        prepared_image = prepared_image.pin_memory()
    low_prepared_image = None
    if low_res_ref_for_low_steps:
        low_pil = input_image.resize((LOW_WIDTH, LOW_HEIGHT))
        low_prepared_image = pipe.image_processor.preprocess(
            low_pil, height=LOW_HEIGHT, width=LOW_WIDTH, resize_mode="crop"
        )
        if low_prepared_image.device.type == "cpu" and not low_prepared_image.is_pinned():
            low_prepared_image = low_prepared_image.pin_memory()

    static_scales = None
    qwen_static_scales = None
    if profile["direct_nvfp4_dispatch"] and hasattr(pipe, "text_encoder") and hasattr(pipe.text_encoder, "model"):
        from cache_dit_klein import fuse_qwen3_qkv_and_gate_up

        pipe.text_encoder = pipe.text_encoder.to("cuda")
        fuse_qwen3_qkv_and_gate_up(pipe.text_encoder.model)

    if use_static_act_scales and profile["direct_nvfp4_dispatch"]:
        from cache_dit_klein import (
            calibrate_torchao_nvfp4_activation_scales,
            load_calibrated_static_nvfp4_scales,
        )
        from progressive_klein import run_progressive_request

        pipe = pipe.to("cuda")
        if use_taef2:
            from taef2_vae import replace_pipeline_vae_with_taef2

            replace_pipeline_vae_with_taef2(pipe, cache_dir=taef2_cache_dir)
            if hasattr(pipe.vae, "taesd") and hasattr(pipe.vae.taesd, "decoder"):
                pipe.vae.taesd.decoder.to(memory_format=torch.channels_last)
            pipe.vae.to(memory_format=torch.channels_last)

        qwen_model = pipe.text_encoder.model if hasattr(pipe, "text_encoder") and hasattr(pipe.text_encoder, "model") else None
        static_scales, qwen_static_scales, _ = load_calibrated_static_nvfp4_scales(
            pipe.transformer,
            qwen_model,
            device="cuda",
        )
        if static_scales is None:
            raw_tr_scales, cal_report = calibrate_torchao_nvfp4_activation_scales(
                pipe.transformer,
                lambda: run_progressive_request(
                    pipe,
                    prompt="make the blue car black",
                    full_image=prepared_image,
                    full_height=height,
                    full_width=width,
                    low_height=LOW_HEIGHT,
                    low_width=LOW_WIDTH,
                    generator_seed=0,
                    mode="selflift_zero",
                    num_inference_steps=4,
                    guidance_scale=1.0,
                    allow_taef2_selflift=use_taef2,
                    overlap_preparation=False,
                    low_res_ref_image=low_prepared_image,
                    max_sequence_length=max_sequence_length,
                ),
            )
            static_scales = {k: v * 1.15 for k, v in raw_tr_scales.items()}
            print(f"static_nvfp4_calibration={json.dumps(cal_report, sort_keys=True)}")
        if qwen_static_scales is None and qwen_model is not None:
            def _calibrate_qwen():
                for cal_prompt in (
                    "make the blue car black",
                    "turn this into a dark rainy cyberpunk night scene with neon reflections",
                    "add golden hour sunset light and warm dramatic shadows",
                ):
                    pipe._prompt_cache.clear()
                    pipe.encode_prompt(
                        prompt=cal_prompt,
                        device="cuda",
                        num_images_per_prompt=1,
                        max_sequence_length=max_sequence_length,
                    )

            raw_qwen_scales, qwen_cal_report = calibrate_torchao_nvfp4_activation_scales(
                qwen_model,
                _calibrate_qwen,
            )
            # Apply 1.15x headroom so unseen prompts never clip NVFP4 range.
            qwen_static_scales = {k: v * 1.15 for k, v in raw_qwen_scales.items()}
            print(f"qwen_static_nvfp4_calibration={json.dumps(qwen_cal_report, sort_keys=True)}")
        pipe._prompt_cache.clear()
        pipe._denoiser_input_buffer = None
        pipe._denoiser_image_ids_buffer = None
        pipe._denoiser_static_suffix_key = None
        pipe._denoiser_static_ids_key = None

    pipe = _configure_pipeline(
        pipe,
        taef2_cache_dir=taef2_cache_dir,
        compile_graphs=compile_graphs,
        use_taef2=use_taef2,
        nvfp4_gemm_backend=profile["nvfp4_gemm_backend"],
        direct_nvfp4_dispatch=profile["direct_nvfp4_dispatch"],
        fuse_qkv=False,
        fused_qkv_packing=profile["fused_qkv_packing"],
        use_fp8_attention=use_fp8_attention,
        use_sage_attention=use_sage_attention,
        use_sage3_attention=use_sage3_attention,
        static_activation_scales=static_scales,
        qwen_static_activation_scales=qwen_static_scales,
        max_sequence_length=max_sequence_length,
        low_res_ref_for_low_steps=low_res_ref_for_low_steps,
        reuse_step2_blocks=reuse_step2_blocks,
        reuse_step3_blocks=reuse_step3_blocks,
    )
    pipe._klein_low_prepared_image = low_prepared_image
    pipe._klein_max_sequence_length = int(max_sequence_length)
    prequantized_report["optimization_profile"] = optimization_profile
    prequantized_report["low_res_ref_for_low_steps"] = low_res_ref_for_low_steps
    prequantized_report["max_sequence_length"] = int(max_sequence_length)
    prequantized_report["backend_report"] = getattr(pipe, "_klein_progressive_backend_report", None)
    return pipe, prepared_image, prequantized_report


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


def _run_standard_request(pipe, *, prompt, prepared_image, height, width, seed, steps, guidance):
    import torch

    output = pipe(
        prompt=prompt,
        image=prepared_image,
        height=height,
        width=width,
        guidance_scale=guidance,
        num_inference_steps=steps,
        generator=torch.Generator(device="cuda").manual_seed(seed),
        output_type="pil",
    )
    return output.images[0], {"mode": "full_resolution_control", "denoiser_forwards": steps}


@PROGRESSIVE_APP.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=60 * 60,
    volumes={VOLUME_MOUNT: MODEL_VOLUME},
    secrets=[HF_SECRET],
)
def benchmark_progressive(
    *,
    mode: str = "dct_rewind",
    model_dir: str = "/mnt/flux2-klein-4b-assets/flux2-klein-4b",
    prequantized_repo_id: str = PREQUANTIZED_REPO_ID,
    prequantized_revision: str = PREQUANTIZED_REVISION,
    image_path: str = "/root/klein4B/blue_car_resize.jpeg",
    height: int = 384,
    width: int = 576,
    num_inference_steps: int = 4,
    guidance_scale: float = 1.0,
    generator_seed: int = 0,
    warmup_runs: int = 5,
    prompts: list[str] | None = None,
    taef2_cache_dir: str = "/root/klein4B/.cache/taef2",
    save_outputs_dir: str | None = "/mnt/flux2-klein-4b-assets/bench_outputs_progressive",
    local_files_only: bool = True,
    use_taef2_for_selflift: bool = False,
    optimization_profile: str = "baseline",
    use_fp8_attention: bool = False,
    use_sage_attention: bool = False,
    use_sage3_attention: bool = False,
    use_static_act_scales: bool = False,
    low_res_ref_for_low_steps: bool = False,
    max_sequence_length: int = 512,
    reuse_step2_blocks: int = 0,
    reuse_step3_blocks: int = 0,
    use_kv_cache: bool = False,
) -> dict:
    import torch

    if mode not in {"dct_rewind", "selflift_zero"}:
        raise ValueError("mode must be dct_rewind or selflift_zero")
    profile_config = _optimization_profile_config(optimization_profile)
    if num_inference_steps != 4:
        raise ValueError("this benchmark is intentionally limited to four denoising steps")
    if height != 384 or width != 576:
        raise ValueError("the active Klein benchmark dimensions are fixed at 576x384 width×height")

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    _prepare_modal_runtime()
    from progressive_klein import run_progressive_request

    prompt_list = list(prompts) if prompts is not None else list(DEFAULT_BENCHMARK_PROMPTS)
    if len(prompt_list) != 24 or len(set(prompt_list)) != 20:
        raise ValueError("benchmark requires 20 unique prompts followed by four repeats")

    pipe, prepared_image, prequantized_report = _load_pipeline_and_inputs(
        model_dir=model_dir,
        prequantized_repo_id=prequantized_repo_id,
        prequantized_revision=prequantized_revision,
        image_path=image_path,
        height=height,
        width=width,
        taef2_cache_dir=taef2_cache_dir,
        local_files_only=local_files_only,
        compile_graphs=True,
        use_taef2=mode == "dct_rewind" or use_taef2_for_selflift,
        optimization_profile=optimization_profile,
        use_fp8_attention=use_fp8_attention,
        use_sage_attention=use_sage_attention,
        use_sage3_attention=use_sage3_attention,
        use_static_act_scales=use_static_act_scales,
        low_res_ref_for_low_steps=low_res_ref_for_low_steps,
        max_sequence_length=max_sequence_length,
        reuse_step2_blocks=reuse_step2_blocks,
        reuse_step3_blocks=reuse_step3_blocks,
    )

    # Validate the untouched production path before measuring the experiment.
    validation = pipe(
        prompt="four-step validation prompt",
        image=prepared_image,
        height=height,
        width=width,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        generator=torch.Generator(device="cuda").manual_seed(generator_seed),
        output_type="pil",
    )
    del validation
    torch.cuda.synchronize()

    def progressive_call(prompt: str):
        return run_progressive_request(
            pipe,
            prompt=prompt,
            full_image=prepared_image,
            full_height=height,
            full_width=width,
            low_height=LOW_HEIGHT,
            low_width=LOW_WIDTH,
            generator_seed=generator_seed,
            mode=mode,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            allow_taef2_selflift=use_taef2_for_selflift,
            overlap_preparation=profile_config["overlap_preparation"],
            low_res_ref_image=getattr(pipe, "_klein_low_prepared_image", None),
            max_sequence_length=getattr(pipe, "_klein_max_sequence_length", 512),
        )

    warmup_times: list[float] = []
    for index in range(warmup_runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        progressive_call(f"progressive compilation warmup prompt {index + 1}")
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000.0
        warmup_times.append(elapsed)
        print(f"Progressive warmup {index + 1}: {elapsed:.1f} ms")
    print(f"Progressive warmup avg: {statistics.fmean(warmup_times):.1f} ms")

    # Warmups populate prompt cache entries for their own prompts. Keep graph,
    # timestep, RoPE, and VAE constant caches resident, but make measured prompt
    # behavior match the normal new-prompt/cached-prompt contract.
    pipe._prompt_cache.clear()

    progressive_wall: list[float] = []
    progressive_cuda: list[float] = []
    progressive_outputs = []
    progressive_metadata = []
    for index, prompt in enumerate(prompt_list):
        output, metadata, wall_ms, cuda_ms = _timed_call(
            torch, lambda prompt=prompt: progressive_call(prompt)
        )
        progressive_wall.append(wall_ms)
        progressive_cuda.append(cuda_ms)
        progressive_outputs.append(output)
        progressive_metadata.append(metadata)
        print(
            f"[{index + 1:02d}/{len(prompt_list):02d}] progressive "
            f"wall={wall_ms:.3f} ms cuda={cuda_ms:.3f} ms | {prompt}"
        )

    # Run a separate control section after clearing only prompt cache. The
    # compiled full-resolution graph is already warm, so this measures the
    # unchanged production path without compilation or prompt-cache leakage.
    pipe._prompt_cache.clear()
    # Progressive requests may have allocated these reusable buffers under the
    # progressive helper's execution context. Rebuild them in the production
    # pipeline's normal no-grad context before the control path writes in-place.
    pipe._denoiser_input_buffer = None
    pipe._denoiser_image_ids_buffer = None
    pipe._denoiser_static_suffix_key = None
    pipe._denoiser_static_ids_key = None
    control_wall: list[float] = []
    control_cuda: list[float] = []
    control_outputs = []
    for index, prompt in enumerate(prompt_list):
        output, _, wall_ms, cuda_ms = _timed_call(
            torch,
            lambda prompt=prompt: _run_standard_request(
                pipe,
                prompt=prompt,
                prepared_image=prepared_image,
                height=height,
                width=width,
                seed=generator_seed,
                steps=num_inference_steps,
                guidance=guidance_scale,
            ),
        )
        control_wall.append(wall_ms)
        control_cuda.append(cuda_ms)
        control_outputs.append(output)
        print(
            f"[{index + 1:02d}/{len(prompt_list):02d}] control "
            f"wall={wall_ms:.3f} ms cuda={cuda_ms:.3f} ms | {prompt}"
        )

    result = {
        "experiment": "flux2_klein_four_step_progressive_resolution",
        "mode": mode,
        "optimization_profile": optimization_profile,
        "resolution": [height, width],
        "low_resolution": [LOW_HEIGHT, LOW_WIDTH],
        "num_inference_steps": num_inference_steps,
        "transition": "3 low-resolution denoiser forwards + 1 full-resolution denoiser forward",
        "guidance_scale": guidance_scale,
        "output_type": "pil",
        "vae": (
            "taef2"
            if mode == "dct_rewind"
            else (
                "taef2_approximate_selflift"
                if use_taef2_for_selflift
                else "native_flux2_encoder_decoder"
            )
        ),
        "selflift_vae_contract": (
            "taef2_approximation"
            if mode == "selflift_zero" and use_taef2_for_selflift
            else "native_reference"
        ),
        "attention": "native",
        "preparation_overlap": profile_config["overlap_preparation"],
        "transformer_compile": "max-autotune dynamic=False; separate cached specializations for low/full sequence lengths",
        "prequantized_artifact": prequantized_report,
        "backend_report": getattr(pipe, "_klein_progressive_backend_report", None),
        "selflift_zero_parameters": {
            "rho": 0.4,
            "w_min": 0.7,
            "w_max": 1.0,
            "noise_shift": 0.97,
        },
        "timing_boundary": {
            "input_preprocessing_outside_timing": True,
            "prompt_encoding_inside_timing": True,
            "full_resolution_reference_image_vae_encoding_once_inside_timing": True,
            "selflift_decode_resize_encode_inside_timing": mode == "selflift_zero",
            "four_denoiser_forwards_inside_timing": True,
            "final_vae_decode_inside_timing": True,
            "compilation_and_autotuning_excluded": True,
        },
        "warmup_ms": warmup_times,
        "progressive": {
            "wall_ms": progressive_wall,
            "cuda_event_ms": progressive_cuda,
            "wall_summary_ms": _summary(progressive_wall),
            "cuda_summary_ms": _summary(progressive_cuda),
            "new_prompt_wall_summary_ms": _summary(progressive_wall[:20]),
            "cached_prompt_wall_summary_ms": _summary(progressive_wall[20:]),
            "sample_metadata": progressive_metadata[0],
        },
        "full_resolution_control": {
            "wall_ms": control_wall,
            "cuda_event_ms": control_cuda,
            "wall_summary_ms": _summary(control_wall),
            "cuda_summary_ms": _summary(control_cuda),
            "new_prompt_wall_summary_ms": _summary(control_wall[:20]),
            "cached_prompt_wall_summary_ms": _summary(control_wall[20:]),
        },
        "measured_prompt_count": len(prompt_list),
        "unique_prompt_count": len(set(prompt_list)),
    }
    print(json.dumps(result, indent=2, sort_keys=True))

    # Post-benchmark stage-by-stage CUDA timing breakdown (zero impact on measured runs).
    stage_timings_new: dict[str, float] = {}
    pipe._prompt_cache.clear()
    run_progressive_request(
        pipe,
        prompt=prompt_list[0],
        full_image=prepared_image,
        full_height=height,
        full_width=width,
        low_height=LOW_HEIGHT,
        low_width=LOW_WIDTH,
        generator_seed=generator_seed,
        mode=mode,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        allow_taef2_selflift=use_taef2_for_selflift,
        overlap_preparation=profile_config["overlap_preparation"],
        low_res_ref_image=getattr(pipe, "_klein_low_prepared_image", None),
        max_sequence_length=getattr(pipe, "_klein_max_sequence_length", 512),
        use_kv_cache=use_kv_cache,
        stage_timings=stage_timings_new,
    )
    print(f"STAGE_BREAKDOWN_NEW={json.dumps(stage_timings_new, sort_keys=True)}")

    if save_outputs_dir:
        progressive_dir = _save_benchmark_images_after_timing(
            images=progressive_outputs,
            prompts=prompt_list,
            base_dir=Path(save_outputs_dir) / mode / "progressive",
            volume=MODEL_VOLUME,
            volume_mount=VOLUME_MOUNT,
            benchmark_result=result,
        )
        control_dir = _save_benchmark_images_after_timing(
            images=control_outputs,
            prompts=prompt_list,
            base_dir=Path(save_outputs_dir) / mode / "control",
            volume=MODEL_VOLUME,
            volume_mount=VOLUME_MOUNT,
            benchmark_result={"control": result["full_resolution_control"]},
        )
        print(f"Saved progressive outputs to {progressive_dir} (post-timed)")
        print(f"Saved control outputs to {control_dir} (post-timed)")
    return result


@PROGRESSIVE_APP.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=60 * 60,
    volumes={VOLUME_MOUNT: MODEL_VOLUME},
    secrets=[HF_SECRET],
)
def render_eager_visuals(
    *,
    mode: str = "dct_rewind",
    model_dir: str = "/mnt/flux2-klein-4b-assets/flux2-klein-4b",
    prequantized_repo_id: str = PREQUANTIZED_REPO_ID,
    prequantized_revision: str = PREQUANTIZED_REVISION,
    image_path: str = "/root/klein4B/blue_car_resize.jpeg",
    height: int = 384,
    width: int = 576,
    num_inference_steps: int = 4,
    guidance_scale: float = 1.0,
    generator_seed: int = 0,
    prompts: list[str] | None = None,
    taef2_cache_dir: str = "/root/klein4B/.cache/taef2",
    save_outputs_dir: str | None = "/mnt/flux2-klein-4b-assets/bench_outputs_progressive",
    local_files_only: bool = True,
    use_taef2_for_selflift: bool = False,
    optimization_profile: str = "baseline",
    use_fp8_attention: bool = False,
    use_sage_attention: bool = False,
    use_sage3_attention: bool = False,
    use_static_act_scales: bool = False,
    low_res_ref_for_low_steps: bool = False,
    max_sequence_length: int = 512,
    reuse_step2_blocks: int = 0,
    reuse_step3_blocks: int = 0,
    use_kv_cache: bool = False,
) -> dict:
    """Render visual samples without torch.compile or autotuning."""

    import torch

    if mode not in {"dct_rewind", "selflift_zero"}:
        raise ValueError("mode must be dct_rewind or selflift_zero")
    profile_config = _optimization_profile_config(optimization_profile)
    if num_inference_steps != 4:
        raise ValueError("this visual experiment is intentionally limited to four denoising steps")
    if height != 384 or width != 576:
        raise ValueError("the active Klein visual dimensions are fixed at 576x384 width×height")

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    _prepare_modal_runtime()
    from progressive_klein import run_progressive_request

    prompt_list = list(prompts) if prompts is not None else list(EAGER_VISUAL_PROMPTS)
    if not prompt_list or len(prompt_list) != len(set(prompt_list)):
        raise ValueError("visual rendering requires a non-empty list of unique prompts")

    pipe, prepared_image, prequantized_report = _load_pipeline_and_inputs(
        model_dir=model_dir,
        prequantized_repo_id=prequantized_repo_id,
        prequantized_revision=prequantized_revision,
        image_path=image_path,
        height=height,
        width=width,
        taef2_cache_dir=taef2_cache_dir,
        local_files_only=local_files_only,
        compile_graphs=False,
        use_taef2=mode == "dct_rewind" or use_taef2_for_selflift,
        optimization_profile=optimization_profile,
        use_fp8_attention=use_fp8_attention,
        use_sage_attention=use_sage_attention,
        use_sage3_attention=use_sage3_attention,
        use_static_act_scales=use_static_act_scales,
        low_res_ref_for_low_steps=low_res_ref_for_low_steps,
        max_sequence_length=max_sequence_length,
        reuse_step2_blocks=reuse_step2_blocks,
        reuse_step3_blocks=reuse_step3_blocks,
    )

    def _eager_call(prompt_text: str):
        return run_progressive_request(
            pipe,
            prompt=prompt_text,
            full_image=prepared_image,
            full_height=height,
            full_width=width,
            low_height=LOW_HEIGHT,
            low_width=LOW_WIDTH,
            generator_seed=generator_seed,
            mode=mode,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            allow_taef2_selflift=use_taef2_for_selflift,
            overlap_preparation=profile_config["overlap_preparation"],
            low_res_ref_image=getattr(pipe, "_klein_low_prepared_image", None),
            max_sequence_length=getattr(pipe, "_klein_max_sequence_length", 512),
            use_kv_cache=use_kv_cache,
        )

    # Warm up CUDA context, Triton JIT kernels, and cuDNN algorithms outside
    # measured samples (compile_graphs=False, autotuning=False).
    warmup_ms: list[float] = []
    for warmup_idx in range(3):
        pipe._prompt_cache.clear()
        _, _, w_wall_ms, w_cuda_ms = _timed_call(
            torch, lambda idx=warmup_idx: _eager_call(f"eager warmup prompt {idx + 1}")
        )
        warmup_ms.append(w_wall_ms)
        print(f"Eager warmup {warmup_idx + 1}: wall={w_wall_ms:.3f} ms cuda={w_cuda_ms:.3f} ms")

    outputs = []
    metadata = []
    eager_wall_ms: list[float] = []
    eager_cuda_ms: list[float] = []
    for index, prompt in enumerate(prompt_list, start=1):
        pipe._prompt_cache.clear()
        output, sample_metadata, wall_ms, cuda_ms = _timed_call(
            torch, lambda p=prompt: _eager_call(p)
        )
        outputs.append(output)
        metadata.append(sample_metadata)
        eager_wall_ms.append(wall_ms)
        eager_cuda_ms.append(cuda_ms)
        print(
            f"[{index:02d}/{len(prompt_list):02d}] eager {mode} "
            f"wall={wall_ms:.3f} ms cuda={cuda_ms:.3f} ms | {prompt}"
        )

    # Measure cached-prompt eager steady-state latency (prompt_list[-1] is now cached).
    cached_wall_ms: list[float] = []
    cached_cuda_ms: list[float] = []
    cached_prompt = prompt_list[-1]
    for rep in range(3):
        _, _, c_wall_ms, c_cuda_ms = _timed_call(
            torch, lambda p=cached_prompt: _eager_call(p)
        )
        cached_wall_ms.append(c_wall_ms)
        cached_cuda_ms.append(c_cuda_ms)
        print(
            f"[cached {rep + 1:02d}/03] eager {mode} "
            f"wall={c_wall_ms:.3f} ms cuda={c_cuda_ms:.3f} ms | {cached_prompt}"
        )

    result = {
        "experiment": "flux2_klein_four_step_progressive_visuals",
        "mode": mode,
        "optimization_profile": optimization_profile,
        "resolution": [height, width],
        "low_resolution": [LOW_HEIGHT, LOW_WIDTH],
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "seed": generator_seed,
        "image_path": image_path,
        "compile_graphs": False,
        "autotuning": False,
        "vae": (
            "taef2"
            if mode == "dct_rewind"
            else (
                "taef2_approximate_selflift"
                if use_taef2_for_selflift
                else "native_flux2_encoder_decoder"
            )
        ),
        "selflift_vae_contract": (
            "taef2_approximation"
            if mode == "selflift_zero" and use_taef2_for_selflift
            else "native_reference"
        ),
        "attention": "native",
        "preparation_overlap": profile_config["overlap_preparation"],
        "prequantized_artifact": prequantized_report,
        "backend_report": getattr(pipe, "_klein_progressive_backend_report", None),
        "prompts": prompt_list,
        "warmup_ms": warmup_ms,
        "eager_new_prompt": {
            "wall_ms": eager_wall_ms,
            "cuda_event_ms": eager_cuda_ms,
            "wall_summary_ms": _summary(eager_wall_ms),
            "cuda_summary_ms": _summary(eager_cuda_ms),
        },
        "eager_cached_prompt": {
            "wall_ms": cached_wall_ms,
            "cuda_event_ms": cached_cuda_ms,
            "wall_summary_ms": _summary(cached_wall_ms),
            "cuda_summary_ms": _summary(cached_cuda_ms),
        },
        "samples": metadata,
    }
    print(
        f"EAGER SUMMARY new_prompt wall={result['eager_new_prompt']['wall_summary_ms']['mean']:.3f} ms "
        f"(median={result['eager_new_prompt']['wall_summary_ms']['median']:.3f} ms) | "
        f"cached_prompt wall={result['eager_cached_prompt']['wall_summary_ms']['mean']:.3f} ms "
        f"(median={result['eager_cached_prompt']['wall_summary_ms']['median']:.3f} ms)"
    )
    print(json.dumps(result, indent=2, sort_keys=True))

    # Post-benchmark stage-by-stage CUDA timing breakdown (zero impact on measured runs).
    stage_timings_new: dict[str, float] = {}
    pipe._prompt_cache.clear()
    run_progressive_request(
        pipe,
        prompt=prompt_list[0],
        full_image=prepared_image,
        full_height=height,
        full_width=width,
        low_height=LOW_HEIGHT,
        low_width=LOW_WIDTH,
        generator_seed=generator_seed,
        mode=mode,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        allow_taef2_selflift=use_taef2_for_selflift,
        overlap_preparation=profile_config["overlap_preparation"],
        low_res_ref_image=getattr(pipe, "_klein_low_prepared_image", None),
        max_sequence_length=getattr(pipe, "_klein_max_sequence_length", 512),
        use_kv_cache=use_kv_cache,
        stage_timings=stage_timings_new,
    )
    print(f"STAGE_BREAKDOWN_NEW={json.dumps(stage_timings_new, sort_keys=True)}")

    if save_outputs_dir:
        output_dir = _save_benchmark_images_after_timing(
            images=outputs,
            prompts=prompt_list,
            base_dir=Path(save_outputs_dir) / "eager_visuals" / mode,
            volume=MODEL_VOLUME,
            volume_mount=VOLUME_MOUNT,
            benchmark_result=result,
        )
        print(f"Saved eager visual outputs to {output_dir}")
    return result


@PROGRESSIVE_APP.local_entrypoint()
def main(
    mode: str = "dct_rewind",
    eager_visual: bool = False,
    use_taef2_for_selflift: bool = False,
    optimization_profile: str = "baseline",
    use_fp8_attention: bool = False,
    use_sage_attention: bool = False,
    use_sage3_attention: bool = False,
    use_static_act_scales: bool = False,
    low_res_ref_for_low_steps: bool = False,
    max_sequence_length: int = 512,
    reuse_step2_blocks: int = 0,
    reuse_step3_blocks: int = 0,
    use_kv_cache: bool = False,
) -> None:
    if eager_visual:
        render_eager_visuals.remote(
            mode=mode,
            use_taef2_for_selflift=use_taef2_for_selflift,
            optimization_profile=optimization_profile,
            use_fp8_attention=use_fp8_attention,
            use_sage_attention=use_sage_attention,
            use_sage3_attention=use_sage3_attention,
            use_static_act_scales=use_static_act_scales,
            low_res_ref_for_low_steps=low_res_ref_for_low_steps,
            max_sequence_length=max_sequence_length,
            reuse_step2_blocks=reuse_step2_blocks,
            reuse_step3_blocks=reuse_step3_blocks,
            use_kv_cache=use_kv_cache,
        )
    else:
        benchmark_progressive.remote(
            mode=mode,
            use_taef2_for_selflift=use_taef2_for_selflift,
            optimization_profile=optimization_profile,
            use_fp8_attention=use_fp8_attention,
            use_sage_attention=use_sage_attention,
            use_sage3_attention=use_sage3_attention,
            use_static_act_scales=use_static_act_scales,
            low_res_ref_for_low_steps=low_res_ref_for_low_steps,
            max_sequence_length=max_sequence_length,
            reuse_step2_blocks=reuse_step2_blocks,
            reuse_step3_blocks=reuse_step3_blocks,
            use_kv_cache=use_kv_cache,
        )
