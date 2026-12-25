"""Single Modal app running 3-way 20-prompt visual quality & speed comparison in parallel:
1. baseline_full4step: Zero-compromise full-res 4-step eager (all Tier A+B kernels, reuse=0, ~81 ms)
2. fullres_65ms_s2_20_d4: Best full-res 4-step speed/quality balance (~65.5 ms)
3. selflift_62ms_s256: Best SelfLift-zero + TAEF2 speed/quality balance (seq=256, ~62.3 ms)

Evaluates 5 varied prompts per image across all 4 images (20 total results):
color/attribute edit, addition, removal, background/lighting replacement, restyling.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import modal

if Path("/root/klein4B").is_dir() and "/root/klein4B" not in sys.path:
    sys.path.insert(0, "/root/klein4B")

from fullres_eager_benchmark import (
    _run_fullres_4step_request,
    image as FULLRES_IMAGE,
)
from progressive_resolution_benchmark import (
    HF_SECRET,
    LOW_HEIGHT,
    LOW_WIDTH,
    MODEL_VOLUME,
    PREQUANTIZED_REPO_ID,
    PREQUANTIZED_REVISION,
    VOLUME_MOUNT,
    _build_sm120_nvfp4_extension,
    _load_prequantized_components,
    _load_runtime_quantized_transformer,
    _optimization_profile_config,
    _prepare_modal_runtime,
    _summary,
    _timed_call,
)

COMPARE_APP = modal.App("klein4b-20prompt-3way-compare")

EVAL_20_SUITE: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    (
        "blue_car",
        "/root/eval_inputs/blue_car_resize.jpeg",
        (
            ("color_edit", "make the blue car black"),
            ("lighting_scene", "put the blue car in a night scene"),
            ("addition", "add a red surfboard on top of the car roof"),
            ("removal", "remove the black SUV parked behind the blue car"),
            ("restyle", "turn the image into a watercolor painting"),
        ),
    ),
    (
        "bird",
        "/root/eval_inputs/bird_reference.jpg",
        (
            ("color_edit", "change the color of the bird to pink"),
            ("lighting_scene", "make it night time in the image"),
            ("addition", "add a tiny golden crown on the bird's head"),
            ("replacement", "put the bird on a snowy pine branch in winter"),
            ("restyle", "turn the image into a Japanese anime illustration"),
        ),
    ),
    (
        "deadpool",
        "/root/eval_inputs/deadpool_reference.jpg",
        (
            ("color_edit", "change the red suit to blue"),
            ("lighting_scene", "make it night time in the image"),
            ("addition", "make him hold a glowing blue lightsaber"),
            ("removal", "remove the swords from his back"),
            ("replacement", "put him walking in a cyberpunk neon city street"),
        ),
    ),
    (
        "portrait",
        "/root/eval_inputs/portrait_reference.jpg",
        (
            ("addition", "make him wear black sunglasses"),
            ("removal_edit", "make him bald"),
            ("attribute_edit", "add a full brown beard and mustache"),
            ("replacement", "put him on a sunny tropical beach background"),
            ("restyle", "turn the portrait into a classic oil painting"),
        ),
    ),
)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48]


@COMPARE_APP.function(
    image=FULLRES_IMAGE,
    gpu="RTX-PRO-6000",
    timeout=45 * 60,
    volumes={VOLUME_MOUNT: MODEL_VOLUME},
    secrets=[HF_SECRET],
)
def run_config_20prompts(config_name: str) -> dict:
    import torch
    from PIL import Image

    if config_name not in {"baseline_full4step", "fullres_65ms_s2_20_d4", "selflift_62ms_s256"}:
        raise ValueError(f"unknown config_name: {config_name}")

    height, width = 384, 576
    max_sequence_length = 256
    guidance_scale = 1.0
    generator_seed = 0
    num_inference_steps = 4
    model_dir = "/mnt/flux2-klein-4b-assets/flux2-klein-4b"
    taef2_cache_dir = "/root/klein4B/.cache/taef2"
    save_root = Path("/mnt/flux2-klein-4b-assets/bench_outputs_compare_20") / config_name

    is_selflift = config_name == "selflift_62ms_s256"
    reuse_s2 = 20 if config_name == "fullres_65ms_s2_20_d4" else 0
    reuse_d2 = 4 if config_name == "fullres_65ms_s2_20_d4" else 0

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    _prepare_modal_runtime()
    from klein_pipeline import Flux2KleinPipeline
    from progressive_klein import run_progressive_request
    from cache_dit_klein import (
        calibrate_torchao_nvfp4_activation_scales,
        fuse_qwen3_qkv_and_gate_up,
        install_fused_double_block_adaln,
        install_fused_qwen_rmsnorm_nvfp4,
        install_qwen_eager_cudagraph,
        install_single_block_residual_reuse,
        install_taef2_eager_cudagraph,
        install_transformer_eager_cudagraph,
        patch_qwen_text_encoder_for_speed,
        prepare_transformer_for_speed,
    )
    from taef2_vae import replace_pipeline_vae_with_taef2

    dtype = torch.bfloat16
    profile = _optimization_profile_config("cutlass-final")
    transformer, text_encoder, _ = _load_prequantized_components(
        repo_id=PREQUANTIZED_REPO_ID,
        revision=PREQUANTIZED_REVISION,
        dtype=dtype,
        token=os.environ.get("HF_TOKEN"),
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

    replace_pipeline_vae_with_taef2(pipe, cache_dir=taef2_cache_dir)
    if hasattr(pipe.vae, "taesd") and hasattr(pipe.vae.taesd, "decoder"):
        pipe.vae.taesd.decoder.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
    vae_constant_ref = torch.empty((), device=pipe.vae.bn.running_mean.device, dtype=pipe.vae.dtype)
    pipe._get_vae_bn_constants(vae_constant_ref)
    pipe.transformer.set_attention_backend("native")

    prepared_images: dict[str, torch.Tensor] = {}
    low_prepared_images: dict[str, torch.Tensor] = {}
    for img_key, img_path, _ in EVAL_20_SUITE:
        pil_img = Image.open(img_path).convert("RGB").resize((width, height))
        prep = pipe.image_processor.preprocess(pil_img, height=height, width=width, resize_mode="crop")
        if prep.device.type == "cpu" and not prep.is_pinned():
            prep = prep.pin_memory()
        prepared_images[img_key] = prep
        if is_selflift:
            low_pil = pil_img.resize((LOW_WIDTH, LOW_HEIGHT))
            low_prep = pipe.image_processor.preprocess(
                low_pil, height=LOW_HEIGHT, width=LOW_WIDTH, resize_mode="crop"
            )
            if low_prep.device.type == "cpu" and not low_prep.is_pinned():
                low_prep = low_prep.pin_memory()
            low_prepared_images[img_key] = low_prep

    fuse_qwen3_qkv_and_gate_up(pipe.text_encoder.model)
    _build_sm120_nvfp4_extension()

    def _run_one(img_key: str, prompt: str):
        if is_selflift:
            return run_progressive_request(
                pipe,
                prompt=prompt,
                full_image=prepared_images[img_key],
                full_height=height,
                full_width=width,
                low_height=LOW_HEIGHT,
                low_width=LOW_WIDTH,
                generator_seed=generator_seed,
                mode="selflift_zero",
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                allow_taef2_selflift=True,
                overlap_preparation=True,
                low_res_ref_image=low_prepared_images[img_key],
                max_sequence_length=max_sequence_length,
            )
        return _run_fullres_4step_request(
            pipe,
            prompt=prompt,
            full_image=prepared_images[img_key],
            height=height,
            width=width,
            generator_seed=generator_seed,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            overlap_preparation=True,
            max_sequence_length=max_sequence_length,
        )

    def _calibrate_tf():
        for img_key, cal_prompt in (
            ("blue_car", "make the blue car black"),
            ("portrait", "make him wear black sunglasses"),
        ):
            pipe._prompt_cache.clear()
            _run_one(img_key, cal_prompt)

    raw_tf_scales, _ = calibrate_torchao_nvfp4_activation_scales(pipe.transformer, _calibrate_tf)
    static_scales = {k: v * 1.05 for k, v in raw_tf_scales.items()}

    def _calibrate_qwen():
        for cal_prompt in (
            "make the blue car black",
            "put the blue car in a night scene",
            "change the color of the bird to pink",
            "make him wear black sunglasses",
        ):
            pipe._prompt_cache.clear()
            pipe.encode_prompt(
                prompt=cal_prompt,
                device="cuda",
                num_images_per_prompt=1,
                max_sequence_length=max_sequence_length,
            )

    raw_qwen_scales, _ = calibrate_torchao_nvfp4_activation_scales(pipe.text_encoder.model, _calibrate_qwen)
    qwen_static_scales = {k: v * 1.10 for k, v in raw_qwen_scales.items()}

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
        max_sequence_length=max_sequence_length,
        low_res_ref_for_low_steps=is_selflift,
    )
    install_fused_double_block_adaln(pipe.transformer)

    from cuda_kernels.triton_qkv import SAGE_ATTENTION_BACKEND
    for block in (*pipe.transformer.transformer_blocks, *pipe.transformer.single_transformer_blocks):
        block.attn.processor._attention_backend = SAGE_ATTENTION_BACKEND

    patch_qwen_text_encoder_for_speed(
        pipe.text_encoder.model,
        gemm_backend="cutlass-sm120",
        validate=True,
        sequence_length=max_sequence_length,
        static_activation_scales=qwen_static_scales,
    )
    install_fused_qwen_rmsnorm_nvfp4(pipe.text_encoder.model, validate=True)

    if reuse_s2 > 0 or reuse_d2 > 0:
        install_single_block_residual_reuse(
            pipe.transformer,
            step2_skip=reuse_s2,
            step3_skip=0,
            step2_double_skip=reuse_d2,
        )

    install_qwen_eager_cudagraph(pipe.text_encoder)
    install_transformer_eager_cudagraph(pipe.transformer)
    install_taef2_eager_cudagraph(pipe.vae)

    # Warmup (3 runs, captures CUDA Graphs outside measured timing)
    for w_idx in range(3):
        pipe._prompt_cache.clear()
        _, _, w_wall, _ = _timed_call(torch, lambda idx=w_idx: _run_one("blue_car", f"warmup prompt {idx + 1}"))
        print(f"[{config_name}] warmup {w_idx + 1}: {w_wall:.2f} ms")

    save_root.mkdir(parents=True, exist_ok=True)
    new_wall_ms: list[float] = []
    new_cuda_ms: list[float] = []
    sample_records: list[dict[str, Any]] = []
    saved_images: list[tuple[str, Any]] = []

    idx = 0
    for img_key, _, prompt_pairs in EVAL_20_SUITE:
        for category, prompt in prompt_pairs:
            idx += 1
            pipe._prompt_cache.clear()
            out_img, _, w_ms, c_ms = _timed_call(
                torch, lambda k=img_key, p=prompt: _run_one(k, p)
            )
            fname = f"{idx:02d}_{img_key}_{category}_{_slug(prompt)}.png"
            saved_images.append((fname, out_img))
            new_wall_ms.append(w_ms)
            new_cuda_ms.append(c_ms)
            sample_records.append(
                {
                    "index": idx,
                    "image_key": img_key,
                    "category": category,
                    "prompt": prompt,
                    "filename": fname,
                    "wall_ms": round(w_ms, 3),
                    "cuda_ms": round(c_ms, 3),
                }
            )
            print(f"[{config_name}] [{idx:02d}/20] {img_key:8s} ({category:14s}) {w_ms:.2f} ms | {prompt}")

    result = {
        "config_name": config_name,
        "gpu": torch.cuda.get_device_name(0),
        "compile_graphs": False,
        "max_sequence_length": max_sequence_length,
        "is_selflift": is_selflift,
        "reuse_step2_blocks": reuse_s2,
        "reuse_step2_double_blocks": reuse_d2,
        "new_prompt": {
            "wall_ms": new_wall_ms,
            "cuda_ms": new_cuda_ms,
            "wall_summary_ms": _summary(new_wall_ms),
            "cuda_summary_ms": _summary(new_cuda_ms),
        },
        "samples": sample_records,
    }
    for fname, pil_img in saved_images:
        pil_img.save(save_root / fname)
    (save_root / "benchmark.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    MODEL_VOLUME.commit()
    print(
        f"COMPARE20_SUMMARY [{config_name}] "
        f"new_wall_mean={result['new_prompt']['wall_summary_ms']['mean']:.3f} ms "
        f"median={result['new_prompt']['wall_summary_ms']['median']:.3f} ms "
        f"p95={result['new_prompt']['wall_summary_ms']['p95']:.3f} ms"
    )
    return result


@COMPARE_APP.local_entrypoint()
def main() -> None:
    configs = ["baseline_full4step", "fullres_65ms_s2_20_d4", "selflift_62ms_s256"]
    results = list(run_config_20prompts.map(configs))
    for r in results:
        s = r["new_prompt"]["wall_summary_ms"]
        print(
            f"FINAL [{r['config_name']}] mean={s['mean']:.3f} ms "
            f"median={s['median']:.3f} ms p95={s['p95']:.3f} ms min={s['min']:.3f} ms"
        )
