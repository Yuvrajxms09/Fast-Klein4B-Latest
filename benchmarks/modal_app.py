"""Modal app and benchmark runner for Klein Fastest (~65 ms) FLUX.2 Klein 4B (576x384, 4-step eager).

Usage:
    # Run on default 4-image x 2-prompt suite:
    modal run --detach benchmarks/modal_app.py --run-tag klein_fastest_verify

    # Deploy to Modal workspace:
    modal deploy benchmarks/modal_app.py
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
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.modal_runtime import (
    HF_SECRET,
    MODEL_VOLUME,
    PREQUANTIZED_REPO_ID,
    PREQUANTIZED_REVISION,
    VOLUME_MOUNT,
    _build_sm120_nvfp4_extension,
    _load_prequantized_components,
    _load_runtime_quantized_transformer,
    _prepare_modal_runtime,
    _summary,
    _timed_call,
    image as MODAL_IMAGE,
)

app = modal.App("klein-fastest-65ms")

EVAL_SUITE: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "blue_car",
        "/root/eval_inputs/blue_car_resize.jpeg",
        (
            "make the blue car black",
            "put the blue car in a night scene",
        ),
    ),
    (
        "bird",
        "/root/eval_inputs/bird_reference.jpg",
        (
            "change the color of the bird to pink",
            "make it night time in the image",
        ),
    ),
    (
        "deadpool",
        "/root/eval_inputs/deadpool_reference.jpg",
        (
            "change the red suit to blue",
            "make it night time in the image",
        ),
    ),
    (
        "portrait",
        "/root/eval_inputs/portrait_reference.jpg",
        (
            "make him wear black sunglasses",
            "make him bald",
        ),
    ),
)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48]


def _default_spec() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for img_key, img_path, prompts in EVAL_SUITE:
        for p in prompts:
            items.append({"image_key": img_key, "image_path": img_path, "prompt": p})
    return items


@app.function(
    image=MODAL_IMAGE,
    gpu="RTX-PRO-6000",
    timeout=45 * 60,
    volumes={VOLUME_MOUNT: MODEL_VOLUME},
    secrets=[HF_SECRET],
)
def run_inference(
    run_tag: str = "klein_fastest_verify",
    spec_items: list[dict[str, str]] | None = None,
    preprocess_mode: str = "center_crop",
) -> dict[str, Any]:
    import torch
    from PIL import Image

    if not spec_items:
        spec_items = _default_spec()

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    _prepare_modal_runtime()
    from cuda_kernels.triton_qkv import SAGE_ATTENTION_BACKEND
    from klein_fastest.flux_pipeline import Flux2KleinPipeline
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
    from klein_fastest.preprocess import prepare_pil_for_klein
    from klein_fastest.step_reuse import _install_multistep_reuse, _run_4step_multistep
    from klein_fastest.vae import replace_pipeline_vae_with_taef2

    dtype = torch.bfloat16
    model_dir = "/mnt/flux2-klein-4b-assets/flux2-klein-4b"
    _, text_encoder, _ = _load_prequantized_components(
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
    replace_pipeline_vae_with_taef2(pipe, cache_dir="/root/klein4B/.cache/taef2")
    if hasattr(pipe.vae, "taesd") and hasattr(pipe.vae.taesd, "decoder"):
        pipe.vae.taesd.decoder.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
    pipe._get_vae_bn_constants(torch.empty((), device=pipe.vae.bn.running_mean.device, dtype=pipe.vae.dtype))
    pipe.transformer.set_attention_backend("native")

    prepared_images: dict[str, torch.Tensor] = {}
    for item in spec_items:
        img_key = item["image_key"]
        if img_key in prepared_images:
            continue
        raw_pil = Image.open(item["image_path"]).convert("RGB")
        if preprocess_mode == "center_crop":
            pil_img = prepare_pil_for_klein(raw_pil, width=576, height=384, mode="center_crop", upscale_method="lanczos")
        else:
            pil_img = raw_pil.resize((576, 384))
        prep = pipe.image_processor.preprocess(pil_img, height=384, width=576, resize_mode="crop")
        if prep.device.type == "cpu" and not prep.is_pinned():
            prep = prep.pin_memory()
        prepared_images[img_key] = prep

    fuse_qwen3_qkv_and_gate_up(pipe.text_encoder.model)
    _build_sm120_nvfp4_extension()

    first_key = spec_items[0]["image_key"]
    static_scales, qwen_scales, _ = load_calibrated_static_nvfp4_scales(
        pipe.transformer,
        pipe.text_encoder.model,
        device="cuda",
    )
    if static_scales is None:
        cal_keys = list(prepared_images.keys())[:2]

        def _cal_tf():
            for k in cal_keys:
                pipe._prompt_cache.clear()
                _run_4step_multistep(pipe, prompt="make the subject dark at night", full_image=prepared_images[k])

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
    _install_multistep_reuse(pipe.transformer, s2_skip=0, s4_skip=0)

    install_qwen_eager_cudagraph(pipe.text_encoder)
    install_transformer_eager_cudagraph(pipe.transformer)
    install_taef2_eager_cudagraph(pipe.vae)

    for w in range(3):
        pipe._prompt_cache.clear()
        _run_4step_multistep(pipe, prompt=f"warmup prompt {w}", full_image=prepared_images[first_key])

    out_dir = Path("/mnt/flux2-klein-4b-assets/bench_outputs_klein_fastest") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    wall_ms: list[float] = []
    records: list[dict[str, Any]] = []
    saved = []

    for idx, item in enumerate(spec_items, start=1):
        img_key = item["image_key"]
        prompt = item["prompt"]
        pipe._prompt_cache.clear()
        img, _, w_ms, _ = _timed_call(
            torch,
            lambda k=img_key, pr=prompt: _run_4step_multistep(pipe, prompt=pr, full_image=prepared_images[k]),
        )
        fname = f"{idx:02d}_{img_key}_{_slug(prompt)}.png"
        saved.append((fname, img))
        wall_ms.append(w_ms)
        records.append(
            {
                "index": idx,
                "image_key": img_key,
                "prompt": prompt,
                "filename": fname,
                "inference_ms": round(w_ms, 2),
            }
        )
        print(f"[klein_fastest] [{idx:02d}/{len(spec_items):02d}] {w_ms:.2f} ms | {img_key} | {prompt}")

    for fn, im in saved:
        im.save(out_dir / fn)

    summary = _summary(wall_ms)
    res = {
        "config": "klein_fastest",
        "run_tag": run_tag,
        "preprocess_mode": preprocess_mode,
        "inference_summary_ms": summary,
        "samples": records,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    MODEL_VOLUME.commit()
    print(
        f"DONE [klein_fastest] mean={summary['mean']:.2f} ms "
        f"median={summary['median']:.2f} ms min={summary['min']:.2f} ms"
    )
    return res


@app.local_entrypoint()
def main(
    run_tag: str = "klein_fastest_verify",
    spec_json: str = "",
    preprocess_mode: str = "center_crop",
) -> None:
    spec_items = json.loads(Path(spec_json).read_text(encoding="utf-8")) if spec_json else _default_spec()
    res = run_inference.remote(run_tag=run_tag, spec_items=spec_items, preprocess_mode=preprocess_mode)
    s = res["inference_summary_ms"]
    print(f"Inference time: mean={s['mean']:.2f} ms, median={s['median']:.2f} ms, min={s['min']:.2f} ms")
