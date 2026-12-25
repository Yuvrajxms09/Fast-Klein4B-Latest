"""Production 4-preset parallel Modal evaluation runner for FLUX.2 Klein 4B (576x384, 4-step eager, seq=256).

Finalized Presets (all full-res 576x384, compile_graphs=False, 0s compile, NO SelfLift,
CUTLASS SM120 NVFP4 + 1.15x pin + fused single/double AdaLN/SwiGLU + fused Qwen3 RMSNorm + SageAttention2):

- V1_57ms          (~57.65 ms): Step 1 Full | Step 2 40% single skip (8/20)  | Step 3 Reused (1.35ms) | Step 4 10% single skip (2/20)
- V2_61ms          (~60.94 ms): Step 1 Full | Step 2 30% single skip (6/20)  | Step 3 Reused (1.35ms) | Step 4 100% Full
- V3_65ms          (~64.71 ms): Step 1 Full | Step 2 100% Full               | Step 3 Reused (1.35ms) | Step 4 100% Full
- V0_baseline_82ms (~82.25 ms): Steps 1, 2, 3, 4 100% Full (zero-skip highest-quality reference)

Usage:
    # Run default 4-image x 2-prompt suite across all 4 presets in parallel:
    modal run --detach eval_4presets_runner.py --run-tag default_eval

    # Run custom image/prompt list (paths relative to inputs/ or /root/eval_inputs/):
    modal run --detach eval_4presets_runner.py --run-tag my_batch --spec-json /path/to/spec.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import modal

if Path("/root/klein4B").is_dir() and "/root/klein4B" not in sys.path:
    sys.path.insert(0, "/root/klein4B")

from fullres_eager_benchmark import EVAL_SUITE, _slug, image as FULLRES_IMAGE
from progressive_resolution_benchmark import (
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
)
from sweep_6configs_step_skip import _install_multistep_reuse, _run_4step_multistep

PRESETS_APP = modal.App("klein4b-4presets-eval-runner")

# (preset_name, s2_single_skip, s4_single_skip, reuse_step3)
PRESET_DEFS: dict[str, tuple[int, int, bool]] = {
    "V1_57ms": (8, 2, True),
    "V2_61ms": (6, 0, True),
    "V3_65ms": (0, 0, True),
    "V0_baseline_82ms": (0, 0, False),
    "prev_best_step2_65ms": (20, 4, False),
}


def _default_spec() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for img_key, img_path, prompts in EVAL_SUITE:
        for p in prompts:
            items.append({"image_key": img_key, "image_path": img_path, "prompt": p})
    return items


@PRESETS_APP.function(
    image=FULLRES_IMAGE,
    gpu="RTX-PRO-6000",
    timeout=45 * 60,
    volumes={VOLUME_MOUNT: MODEL_VOLUME},
    secrets=[HF_SECRET],
)
def run_preset_eval(
    preset_name: str,
    run_tag: str,
    spec_items: list[dict[str, str]],
    preprocess_mode: str = "center_crop",
) -> dict:
    import torch
    from PIL import Image

    if preset_name not in PRESET_DEFS:
        raise ValueError(f"unknown preset {preset_name!r}; expected one of {sorted(PRESET_DEFS)}")
    s2_skip, s4_skip, reuse_step3 = PRESET_DEFS[preset_name]

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    _prepare_modal_runtime()
    from comfy_image_preprocess import prepare_pil_for_klein
    from klein_pipeline import Flux2KleinPipeline
    from cache_dit_klein import (
        calibrate_torchao_nvfp4_activation_scales,
        fuse_qwen3_qkv_and_gate_up,
        install_fused_double_block_adaln,
        install_fused_qwen_rmsnorm_nvfp4,
        install_qwen_eager_cudagraph,
        install_taef2_eager_cudagraph,
        install_transformer_eager_cudagraph,
        patch_qwen_text_encoder_for_speed,
        prepare_transformer_for_speed,
    )
    from taef2_vae import replace_pipeline_vae_with_taef2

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
        img_path = item["image_path"]
        raw_pil = Image.open(img_path).convert("RGB")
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
    cal_keys = list(prepared_images.keys())[:2]

    def _cal_tf():
        for k in cal_keys:
            pipe._prompt_cache.clear()
            _run_4step_multistep(pipe, prompt="make the subject dark at night", full_image=prepared_images[k])

    raw_tf, _ = calibrate_torchao_nvfp4_activation_scales(pipe.transformer, _cal_tf)
    static_scales = {k: v * 1.05 for k, v in raw_tf.items()}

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
    qwen_scales = {k: v * 1.10 for k, v in raw_qw.items()}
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
    from cuda_kernels.triton_qkv import SAGE_ATTENTION_BACKEND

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

    if reuse_step3:
        _install_multistep_reuse(pipe.transformer, s2_skip=s2_skip, s4_skip=s4_skip)
    elif s2_skip > 0:
        from cache_dit_klein import install_single_block_residual_reuse

        install_single_block_residual_reuse(
            pipe.transformer,
            step2_skip=s2_skip,
            step3_skip=0,
            step2_double_skip=s4_skip,
        )
    else:
        pipe.transformer._klein_reuse_mode = "full"

    install_qwen_eager_cudagraph(pipe.text_encoder)
    install_transformer_eager_cudagraph(pipe.transformer)
    install_taef2_eager_cudagraph(pipe.vae)

    def _exec(k: str, p: str, st: dict | None = None):
        if reuse_step3:
            return _run_4step_multistep(pipe, prompt=p, full_image=prepared_images[k], stage_timings=st)
        from fullres_eager_benchmark import _run_fullres_4step_request

        return _run_fullres_4step_request(
            pipe,
            prompt=p,
            full_image=prepared_images[k],
            height=384,
            width=576,
            generator_seed=0,
            num_inference_steps=4,
            guidance_scale=1.0,
            overlap_preparation=True,
            max_sequence_length=256,
            stage_timings=st,
            reuse_step_target=2,
        )

    for w in range(3):
        pipe._prompt_cache.clear()
        _exec(first_key, f"warmup prompt {w}")

    out_dir = Path("/mnt/flux2-klein-4b-assets/bench_outputs_4presets") / run_tag / preset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    wall_ms: list[float] = []
    records: list[dict[str, Any]] = []
    saved = []

    for idx, item in enumerate(spec_items, start=1):
        img_key = item["image_key"]
        prompt = item["prompt"]
        pipe._prompt_cache.clear()
        img, _, w_ms, c_ms = _timed_call(torch, lambda k=img_key, pr=prompt: _exec(k, pr))
        fname = f"{idx:02d}_{img_key}_{_slug(prompt)}.png"
        saved.append((fname, img))
        wall_ms.append(w_ms)
        records.append(
            {
                "index": idx,
                "image_key": img_key,
                "prompt": prompt,
                "filename": fname,
                "wall_ms": round(w_ms, 3),
                "cuda_ms": round(c_ms, 3),
            }
        )
        print(f"[{preset_name}] [{idx:02d}/{len(spec_items):02d}] {w_ms:.2f} ms | {img_key} | {prompt}")

    stage: dict[str, float] = {}
    pipe._prompt_cache.clear()
    _exec(first_key, spec_items[0]["prompt"], st=stage)
    for fn, im in saved:
        im.save(out_dir / fn)
    res = {
        "preset": preset_name,
        "run_tag": run_tag,
        "preprocess_mode": preprocess_mode,
        "s2_skip": s2_skip,
        "s4_skip": s4_skip,
        "reuse_step3": reuse_step3,
        "wall_summary_ms": _summary(wall_ms),
        "stage_ms": stage,
        "samples": records,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    MODEL_VOLUME.commit()
    print(
        f"PRESET_DONE [{preset_name}] mean={res['wall_summary_ms']['mean']:.2f}ms "
        f"median={res['wall_summary_ms']['median']:.2f}ms min={res['wall_summary_ms']['min']:.2f}ms"
    )
    return res


@PRESETS_APP.local_entrypoint()
def main(
    run_tag: str = "default_eval",
    spec_json: str = "",
    preprocess_mode: str = "center_crop",
    presets: str = "V1_57ms,V2_61ms,V3_65ms,V0_baseline_82ms",
) -> None:
    spec_items = json.loads(Path(spec_json).read_text(encoding="utf-8")) if spec_json else _default_spec()
    preset_list = [p.strip() for p in presets.split(",") if p.strip()]
    args = [(p, run_tag, spec_items, preprocess_mode) for p in preset_list]
    results = list(run_preset_eval.starmap(args))
    for r in results:
        s = r["wall_summary_ms"]
        print(f"FINAL [{r['preset']:16s}] mean={s['mean']:.2f}ms median={s['median']:.2f}ms min={s['min']:.2f}ms")
