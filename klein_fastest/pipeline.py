"""Environment-agnostic standalone runner for Klein Fastest (~65 ms) FLUX.2 Klein 4B (576x384, 4-step eager).

Runs on any Linux + CUDA 13.0+ NVIDIA RTX PRO 6000 Blackwell (SM120) environment
without requiring Modal.

Usage:
    python3 -m klein_fastest.pipeline \\
        --model-dir /path/to/flux2-klein-4b \\
        --image inputs/blue_car_resize.jpeg \\
        --prompt "make the blue car black" \\
        --output out.png
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DIFFUSERS_SRC = REPO_ROOT / "vendor" / "diffusers" / "src"
if DIFFUSERS_SRC.is_dir() and str(DIFFUSERS_SRC) not in sys.path:
    sys.path.insert(0, str(DIFFUSERS_SRC))

PREQUANTIZED_REPO_ID = "Yuvrajxms09/klein-torchao-artifacts"
PREQUANTIZED_REVISION = "7fd5321202831de6c833bd55f318c2f5e92a1bdd"


def build_sm120_extensions(
    *,
    cutlass_dir: Path,
    cache_dir: Path | None = None,
) -> None:
    """Compile and register sm120_nvfp4 and sm120_fast_ops for SM120 Blackwell."""
    import hashlib
    import importlib.util
    import shutil
    import torch
    from torch.utils.cpp_extension import load

    source_dir = REPO_ROOT / "cuda_kernels"
    cutlass_include = cutlass_dir / "include"
    cutlass_util_include = cutlass_dir / "tools" / "util" / "include"
    if not (cutlass_include / "cutlass" / "version.h").is_file():
        raise FileNotFoundError(f"CUTLASS v4.5.2 headers not found at {cutlass_include}")

    cache_root = cache_dir or (REPO_ROOT / ".cache" / "sm120_ext")
    cache_root.mkdir(parents=True, exist_ok=True)

    # 1. sm120_nvfp4
    nvfp4_sources = [source_dir / "sm120_nvfp4.cpp", source_dir / "sm120_nvfp4.cu"]
    h = hashlib.sha256()
    for p in nvfp4_sources:
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    nvfp4_hash = h.hexdigest()[:16]
    nvfp4_so = cache_root / f"klein_sm120_nvfp4_ext_{nvfp4_hash}.so"
    if nvfp4_so.is_file():
        spec = importlib.util.spec_from_file_location("klein_sm120_nvfp4_ext", str(nvfp4_so))
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
    else:
        build_dir = cache_root / f"build_nvfp4_{nvfp4_hash}"
        build_dir.mkdir(parents=True, exist_ok=True)
        ext = load(
            name="klein_sm120_nvfp4_ext",
            sources=[str(p) for p in nvfp4_sources],
            build_directory=str(build_dir),
            extra_include_paths=[str(cutlass_include), str(cutlass_util_include)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=["-O3", "-std=c++17", "-arch=sm_120f"],
            with_cuda=True,
            verbose=False,
        )
        built = build_dir / "klein_sm120_nvfp4_ext.so"
        if built.is_file():
            shutil.copy2(built, nvfp4_so)
    from cuda_kernels.sm120_nvfp4 import register_extension

    register_extension(ext)

    # 2. sm120_fast_ops
    fast_src = source_dir / "sm120_fast_ops.cu"
    fast_hash = hashlib.sha256(fast_src.read_bytes()).hexdigest()[:16]
    fast_so = cache_root / f"klein_sm120_fast_ops_ext_{fast_hash}.so"
    if fast_so.is_file():
        spec = importlib.util.spec_from_file_location("klein_sm120_fast_ops_ext", str(fast_so))
        fext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fext)
    else:
        build_dir = cache_root / f"build_fast_{fast_hash}"
        build_dir.mkdir(parents=True, exist_ok=True)
        fext = load(
            name="klein_sm120_fast_ops_ext",
            sources=[str(fast_src)],
            build_directory=str(build_dir),
            extra_cuda_cflags=["-O3", "-std=c++17", "-arch=sm_120f"],
            with_cuda=True,
            verbose=False,
        )
        built = build_dir / "klein_sm120_fast_ops_ext.so"
        if built.is_file():
            shutil.copy2(built, fast_so)
    return ext


def load_klein_fastest_pipeline(
    *,
    model_dir: str,
    cutlass_dir: str = "/root/cutlass",
    taef2_cache_dir: str | None = None,
    hf_token: str | None = None,
):
    """Load and initialize the finalized Klein Fastest (~65 ms) pipeline."""
    import torch
    from klein_fastest.optimizations import (
        calibrate_torchao_nvfp4_activation_scales,
        fuse_qwen3_qkv_and_gate_up,
        install_fused_double_block_adaln,
        install_fused_qwen_rmsnorm_nvfp4,
        install_qwen_eager_cudagraph,
        install_taef2_eager_cudagraph,
        install_transformer_eager_cudagraph,
        load_calibrated_static_nvfp4_scales,
        patch_qwen_text_encoder_for_speed,
        prepare_transformer_for_speed,
    )
    from cuda_kernels.triton_qkv import SAGE_ATTENTION_BACKEND
    from klein_fastest.flux_pipeline import Flux2KleinPipeline
    from klein_fastest.step_reuse import (
        _install_multistep_reuse,
        _load_prequantized_components,
        _load_runtime_quantized_transformer,
        _run_4step_multistep,
    )
    from klein_fastest.vae import replace_pipeline_vae_with_taef2

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dtype = torch.bfloat16
    _, text_encoder, _ = _load_prequantized_components(
        repo_id=PREQUANTIZED_REPO_ID,
        revision=PREQUANTIZED_REVISION,
        dtype=dtype,
        token=hf_token or os.environ.get("HF_TOKEN"),
        load_transformer=False,
    )
    transformer = _load_runtime_quantized_transformer(
        model_dir=model_dir,
        dtype=dtype,
        local_files_only=True,
        fuse_qkv_before_quantization=True,
    )
    pipe = Flux2KleinPipeline.from_pretrained(
        model_dir,
        transformer=transformer,
        text_encoder=text_encoder,
        torch_dtype=dtype,
        local_files_only=True,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe._cache_image_latent_ids = True
    pipe._cache_timesteps = True
    pipe = pipe.to("cuda")
    replace_pipeline_vae_with_taef2(pipe, cache_dir=taef2_cache_dir or str(REPO_ROOT / ".cache" / "taef2"))
    if hasattr(pipe.vae, "taesd") and hasattr(pipe.vae.taesd, "decoder"):
        pipe.vae.taesd.decoder.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
    pipe._get_vae_bn_constants(torch.empty((), device=pipe.vae.bn.running_mean.device, dtype=pipe.vae.dtype))
    pipe.transformer.set_attention_backend("native")

    fuse_qwen3_qkv_and_gate_up(pipe.text_encoder.model)
    build_sm120_extensions(cutlass_dir=Path(cutlass_dir))

    # Load offline 17-image/34-prompt calibrated static NVFP4 activation scales (1.15x headroom).
    # Falls back to live calibration only if the JSON file is absent or topology mismatches.
    static_scales, qwen_scales, _ = load_calibrated_static_nvfp4_scales(
        pipe.transformer,
        pipe.text_encoder.model,
        device="cuda",
    )
    if static_scales is None:
        cal_tensor = torch.zeros((1, 3, 384, 576), dtype=dtype).pin_memory()

        def _cal_tf():
            pipe._prompt_cache.clear()
            _run_4step_multistep(pipe, prompt="make the subject dark at night", full_image=cal_tensor)

        raw_tf, _ = calibrate_torchao_nvfp4_activation_scales(pipe.transformer, _cal_tf)
        static_scales = {k: v * 1.15 for k, v in raw_tf.items()}

    if qwen_scales is None:
        def _cal_qwen():
            for p in (
                "make the blue car black",
                "put the blue car in a night scene",
                "change the color of the bird to pink",
                "make him wear black sunglasses",
            ):
                pipe._prompt_cache.clear()
                pipe.encode_prompt(prompt=p, device="cuda", num_images_per_prompt=1, max_sequence_length=256)

        raw_qw, _ = calibrate_torchao_nvfp4_activation_scales(pipe.text_encoder.model, _cal_qwen)
        qwen_scales = {k: v * 1.15 for k, v in raw_qw.items()}
    pipe._prompt_cache.clear()
    pipe._denoiser_input_buffer = None
    pipe._denoiser_image_ids_buffer = None
    pipe._denoiser_static_suffix_key = None
    pipe._denoiser_static_ids_key = None

    prepare_transformer_for_speed(
        pipe,
        backend="native",
        fuse_qkv=False,
        direct_nvfp4_dispatch=True,
        fused_qkv_packing=True,
        nvfp4_gemm_backend="cutlass-sm120",
        static_activation_scales=static_scales,
        max_sequence_length=256,
        low_res_ref_for_low_steps=False,
    )
    install_fused_double_block_adaln(pipe.transformer)
    for blk in (*pipe.transformer.transformer_blocks, *pipe.transformer.single_transformer_blocks):
        blk.attn.processor._attention_backend = SAGE_ATTENTION_BACKEND

    patch_qwen_text_encoder_for_speed(
        pipe.text_encoder.model,
        gemm_backend="cutlass-sm120",
        validate=True,
        sequence_length=256,
        static_activation_scales=qwen_scales,
    )
    install_fused_qwen_rmsnorm_nvfp4(pipe.text_encoder.model, validate=True)

    # Klein Fastest: Step 1 Full | Step 2 Full (s2_skip=0) | Step 3 Reused | Step 4 Full (s4_skip=0)
    _install_multistep_reuse(pipe.transformer, s2_skip=0, s4_skip=0)

    install_qwen_eager_cudagraph(pipe.text_encoder)
    install_transformer_eager_cudagraph(pipe.transformer)
    install_taef2_eager_cudagraph(pipe.vae)
    return pipe


def warmup_bucket_pairs(
    pipe,
    pairs: list[tuple[tuple[int, int], tuple[int, int]]] | None = None,
) -> dict[str, object]:
    """Pre-capture CUDA graphs for a list of ((ref_w, ref_h), (out_w, out_h)) pairs.

    If ``pairs`` is omitted, pre-warms all 9 matched buckets in ``DEFAULT_BUCKETS``.
    Because orientation pairs share the same total token count, this captures only
    4 unique transformer graph sets while covering all 9 aspect ratios.
    """
    import torch
    from klein_fastest.buckets import DEFAULT_BUCKETS
    from klein_fastest.step_reuse import _run_4step_multistep

    if pairs is None:
        pairs = [((b.width, b.height), (b.width, b.height)) for b in DEFAULT_BUCKETS]

    for idx, ((ref_w, ref_h), (out_w, out_h)) in enumerate(pairs):
        dummy = torch.zeros((1, 3, ref_h, ref_w), dtype=pipe.vae.dtype).pin_memory()
        pipe._prompt_cache.clear()
        _run_4step_multistep(
            pipe,
            prompt=f"warmup bucket {idx}",
            full_image=dummy,
            output_height=out_h,
            output_width=out_w,
        )
    torch.cuda.synchronize()
    stats = getattr(pipe.transformer, "_klein_cudagraph_stats", {})
    return {
        "warmed_pairs": len(pairs),
        "transformer_graphs_cached": len(getattr(pipe.transformer, "_klein_cudagraph_cache", {})),
        "rope_cache_entries": len(getattr(pipe, "_rotary_embeddings_cache", {})),
        "cudagraph_stats": dict(stats) if isinstance(stats, dict) else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Klein Fastest (~65 ms) FLUX.2 Klein 4B (4-step eager)")
    parser.add_argument("--model-dir", required=True, help="Local path to flux2-klein-4b model directory")
    parser.add_argument("--image", default=str(REPO_ROOT / "inputs" / "blue_car_resize.jpeg"))
    parser.add_argument("--prompt", default="make the blue car black")
    parser.add_argument("--output", default="klein_fastest_output.png")
    parser.add_argument("--cutlass-dir", default="/root/cutlass", help="Path to CUTLASS v4.5.2 checkout")
    parser.add_argument(
        "--preprocess-mode",
        choices=("decoupled", "center_crop"),
        default="decoupled",
        help="decoupled: aspect-matched reference + independent output size; center_crop: legacy 576x384 crop",
    )
    parser.add_argument(
        "--output-size",
        default="576x384",
        help="Target output resolution: '576x384' (default), 'match_input' (preserve input aspect ratio), bucket name ('3:2', '1:1', '16:9', '4:5', '2:3'), or 'WxH'",
    )
    parser.add_argument(
        "--ref-tier",
        choices=("384p", "480p", "720p"),
        default="384p",
        help="Reference image resolution tier (use 384p/480p ref with 480p/720p output for 1.20x-1.62x speedup)",
    )
    parser.add_argument(
        "--output-tier",
        choices=("384p", "480p", "720p"),
        default="384p",
        help="Output resolution tier when --output-size is 'match_input' or a named aspect ratio ('3:2', '16:9', etc.)",
    )
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    import torch
    from PIL import Image
    from klein_fastest.buckets import prepare_decoupled_for_klein
    from klein_fastest.preprocess import prepare_pil_for_klein
    from klein_fastest.step_reuse import _run_4step_multistep

    pipe = load_klein_fastest_pipeline(model_dir=args.model_dir, cutlass_dir=args.cutlass_dir)
    raw_pil = Image.open(args.image).convert("RGB")
    if args.preprocess_mode == "decoupled":
        plan = prepare_decoupled_for_klein(
            raw_pil,
            output_spec=args.output_size,
            ref_tier=args.ref_tier,
            output_tier=args.output_tier,
        )
        pil_img = plan.ref_pil
        ref_h, ref_w = plan.ref_bucket.hw
        out_h, out_w = plan.out_bucket.hw
    else:
        pil_img = prepare_pil_for_klein(raw_pil, width=576, height=384, mode="center_crop", upscale_method="lanczos")
        ref_h, ref_w = 384, 576
        out_h, out_w = 384, 576

    prep = pipe.image_processor.preprocess(pil_img, height=ref_h, width=ref_w, resize_mode="crop")
    if prep.device.type == "cpu" and not prep.is_pinned():
        prep = prep.pin_memory()

    for w in range(args.warmup):
        pipe._prompt_cache.clear()
        _run_4step_multistep(
            pipe,
            prompt=f"warmup prompt {w}",
            full_image=prep,
            output_height=out_h,
            output_width=out_w,
        )

    pipe._prompt_cache.clear()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    img, _ = _run_4step_multistep(
        pipe,
        prompt=args.prompt,
        full_image=prep,
        output_height=out_h,
        output_width=out_w,
    )
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    img.save(args.output)
    print(
        f"Klein Fastest inference time: {elapsed_ms:.2f} ms "
        f"(ref={ref_w}x{ref_h}, out={out_w}x{out_h}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
