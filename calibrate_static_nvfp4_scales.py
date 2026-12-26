"""Offline multi-image, multi-prompt NVFP4 static activation scale calibration.

Calibrates static global per-tensor activation scales (`per_tensor_amax_to_scale`)
for the fused 89-linear FLUX.2 Klein 4B transformer and fused 108-linear Qwen3-4B
text encoder across all 17 diverse images in `inputs/` (34 diverse prompts, 136
full-resolution 576x384 denoiser passes), with configurable safety headroom.

Also validates dynamic-vs-static NVFP4 parity on held-out unseen prompts.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

for _p in ("/root/klein4B", str(Path(__file__).resolve().parent)):
    if _p not in sys.path and Path(_p).is_dir():
        sys.path.insert(0, _p)

from progressive_resolution_benchmark import (
    HF_SECRET,
    MODEL_VOLUME,
    PREQUANTIZED_REVISION,
    PREQUANTIZED_REPO_ID,
    VOLUME_MOUNT,
    _load_prequantized_components,
    _load_runtime_quantized_transformer,
    _prepare_modal_runtime,
    image as BASE_IMAGE,
)

CALIBRATION_APP = modal.App("klein4b-nvfp4-static-scale-calibration")

_resolved_parents = Path(__file__).resolve().parents
INPUTS_LOCAL_DIR = (_resolved_parents[2] / "inputs") if len(_resolved_parents) > 2 else Path("/root/cal_inputs")

if INPUTS_LOCAL_DIR.is_dir() and INPUTS_LOCAL_DIR != Path("/root/cal_inputs"):
    cal_image = BASE_IMAGE.add_local_dir(
        str(INPUTS_LOCAL_DIR),
        remote_path="/root/cal_inputs",
        copy=True,
    )
else:
    cal_image = BASE_IMAGE

# 34 diverse prompts covering color edits, lighting/night/sunset, weather,
# portraits (sunglasses/bald/hair/clothing), styles, and background changes.
CALIBRATION_PROMPTS: tuple[str, ...] = (
    "make the blue car black",
    "put the blue car in a night scene",
    "change the color of the bird to pink",
    "make it night time in the image",
    "change the red suit to dark metallic blue",
    "put the character in a rainy neon cyberpunk street at night",
    "make him wear black sunglasses",
    "make him bald",
    "add warm golden hour sunset lighting and long dramatic shadows",
    "make it a heavy snowstorm winter scene with falling snow",
    "turn this into a dramatic high-contrast black and white studio photograph",
    "change the background to a bright sunny tropical beach",
    "make the clothing bright emerald green",
    "add soft pastel morning fog and misty sunlight",
    "make the scene a rainy season street with wet reflections",
    "put the subject under bright neon magenta and cyan club lights",
    "make it look like a vintage 1970s 35mm film photograph with warm grain",
    "change the sky to a vivid purple and orange twilight sunset",
    "add bright white studio rim lighting against a pure white background",
    "turn the scene into a dark moody stormy overcast afternoon",
    "make the hair bright platinum blonde",
    "add round gold-rimmed eyeglasses",
    "change the jacket to a distressed brown leather jacket",
    "place the subject inside a cozy warmly lit wooden library",
    "make the vehicle bright glossy canary yellow",
    "add glowing stadium floodlights at night with lens flare",
    "turn the architecture into a snowy alpine twilight scene",
    "add dramatic fireworks exploding in the dark night sky behind",
    "make the water and ground covered in reflective rain puddles",
    "render with crisp midday desert sunlight and harsh shadows",
    "add autumn orange and red falling leaves everywhere",
    "make the lighting cool blue moonlight at midnight",
    "add cinematic teal and orange movie color grading",
    "change the outfit to a formal black tuxedo with a red bow tie",
)


@CALIBRATION_APP.function(
    image=cal_image,
    gpu="RTX-PRO-6000",
    timeout=30 * 60,
    volumes={VOLUME_MOUNT: MODEL_VOLUME},
    secrets=[HF_SECRET],
)
def run_calibration(
    *,
    model_dir: str = "/mnt/flux2-klein-4b-assets/flux2-klein-4b",
    taef2_cache_dir: str = "/root/klein4B/.cache/taef2",
    height: int = 384,
    width: int = 576,
    max_sequence_length: int = 256,
    transformer_headroom: float = 1.15,
    qwen_headroom: float = 1.15,
    output_rel_path: str = "compiled_caches/calibrated_static_nvfp4_scales_v1.json",
) -> dict:
    import numpy as np
    import torch
    from PIL import Image
    from cache_dit_klein import fuse_qwen3_qkv_and_gate_up
    from klein_pipeline import Flux2KleinPipeline
    from taef2_vae import replace_pipeline_vae_with_taef2
    from torchao.prototype.mx_formats.nvfp4_tensor import (
        NVFP4Tensor,
        per_tensor_amax_to_scale,
    )

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    _prepare_modal_runtime()

    cal_root = Path("/root/cal_inputs")
    image_paths = sorted(
        p
        for p in cal_root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not image_paths:
        raise RuntimeError(f"No calibration images found under {cal_root}")
    print(f"Found {len(image_paths)} calibration images: {[p.relative_to(cal_root).as_posix() for p in image_paths]}")

    dtype = torch.bfloat16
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
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    replace_pipeline_vae_with_taef2(pipe, cache_dir=taef2_cache_dir)
    if hasattr(pipe.vae, "taesd") and hasattr(pipe.vae.taesd, "decoder"):
        pipe.vae.taesd.decoder.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)

    # Fuse Qwen3 [q,k,v] and [gate,up] to match production 108-linear topology.
    fuse_qwen3_qkv_and_gate_up(pipe.text_encoder.model)

    def _collect_nvfp4_modules(root_mod: torch.nn.Module) -> dict[str, torch.nn.Linear]:
        return {
            name: mod
            for name, mod in root_mod.named_modules()
            if isinstance(mod, torch.nn.Linear) and isinstance(mod.weight, NVFP4Tensor)
        }

    tr_modules = _collect_nvfp4_modules(pipe.transformer)
    qw_modules = _collect_nvfp4_modules(pipe.text_encoder.model)
    print(f"Tracking NVFP4 modules: transformer={len(tr_modules)}, qwen3={len(qw_modules)}")

    tr_max: dict[str, torch.Tensor] = {}
    qw_max: dict[str, torch.Tensor] = {}
    tr_samples: dict[str, list[float]] = {k: [] for k in tr_modules}
    qw_samples: dict[str, list[float]] = {k: [] for k in qw_modules}
    handles = []

    def _make_hook(store_max: dict[str, torch.Tensor], store_list: dict[str, list[float]], name: str):
        def _hook(_mod, args):
            obs = args[0].detach().abs().amax().to(torch.float32)
            store_max[name] = obs if name not in store_max else torch.maximum(store_max[name], obs)
            store_list[name].append(float(obs.item()))

        return _hook

    for name, mod in tr_modules.items():
        handles.append(mod.register_forward_pre_hook(_make_hook(tr_max, tr_samples, name)))
    for name, mod in qw_modules.items():
        handles.append(mod.register_forward_pre_hook(_make_hook(qw_max, qw_samples, name)))

    cal_pairs: list[tuple[Path, str]] = []
    for idx, img_path in enumerate(image_paths):
        p1 = CALIBRATION_PROMPTS[(2 * idx) % len(CALIBRATION_PROMPTS)]
        p2 = CALIBRATION_PROMPTS[(2 * idx + 1) % len(CALIBRATION_PROMPTS)]
        cal_pairs.append((img_path, p1))
        cal_pairs.append((img_path, p2))

    try:
        with torch.inference_mode():
            for run_idx, (img_path, prompt) in enumerate(cal_pairs, start=1):
                pil_img = Image.open(img_path).convert("RGB").resize((width, height))
                pipe._prompt_cache.clear()
                _ = pipe(
                    prompt=prompt,
                    image=pil_img,
                    height=height,
                    width=width,
                    guidance_scale=1.0,
                    num_inference_steps=4,
                    max_sequence_length=max_sequence_length,
                    generator=torch.Generator(device="cuda").manual_seed(run_idx % 4),
                    output_type="pil",
                )
                if run_idx % 6 == 0 or run_idx == len(cal_pairs):
                    print(f"Calibration progress: {run_idx}/{len(cal_pairs)} full-res 4-step runs complete")
    finally:
        for h in handles:
            h.remove()

    missing_tr = set(tr_modules) - set(tr_max)
    missing_qw = set(qw_modules) - set(qw_max)
    if missing_tr or missing_qw:
        raise RuntimeError(f"Calibration missed modules: tr={sorted(missing_tr)}, qw={sorted(missing_qw)}")

    def _summarize(
        max_map: dict[str, torch.Tensor],
        sample_map: dict[str, list[float]],
        headroom: float,
    ) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        scales_out: dict[str, float] = {}
        stats_out: dict[str, dict[str, float]] = {}
        for name, amax_t in sorted(max_map.items()):
            obs_max = float(amax_t.item())
            arr = np.asarray(sample_map[name], dtype=np.float64)
            eff_amax = obs_max * float(headroom)
            scale_val = float(per_tensor_amax_to_scale(torch.tensor(eff_amax, dtype=torch.float32)).item())
            scales_out[name] = scale_val
            stats_out[name] = {
                "observed_max_amax": obs_max,
                "p99_amax": float(np.percentile(arr, 99)),
                "mean_amax": float(arr.mean()),
                "min_amax": float(arr.min()),
                "effective_amax": eff_amax,
                "scale": scale_val,
                "calls": int(arr.size),
            }
        return scales_out, stats_out

    tr_scales, tr_stats = _summarize(tr_max, tr_samples, transformer_headroom)
    qw_scales, qw_stats = _summarize(qw_max, qw_samples, qwen_headroom)

    # Hold-out parity check: compare dynamic NVFP4 vs calibrated static NVFP4 on 2 unseen prompts.
    pipe._prompt_cache.clear()
    pipe._denoiser_input_buffer = None
    pipe._denoiser_image_ids_buffer = None
    pipe._denoiser_static_suffix_key = None
    pipe._denoiser_static_ids_key = None

    holdout_cases = [
        (cal_root / "bird_reference.jpg", "turn the bird feathers bright neon pink with sparkling water droplets"),
        (cal_root / "portrait_reference.jpg", "make him wear dark aviator sunglasses in a sunlit park"),
    ]
    dyn_images: list[np.ndarray] = []
    with torch.inference_mode():
        for img_path, prompt in holdout_cases:
            pil_img = Image.open(img_path).convert("RGB").resize((width, height))
            pipe._prompt_cache.clear()
            out = pipe(
                prompt=prompt,
                image=pil_img,
                height=height,
                width=width,
                guidance_scale=1.0,
                num_inference_steps=4,
                max_sequence_length=max_sequence_length,
                generator=torch.Generator(device="cuda").manual_seed(0),
                output_type="pil",
            ).images[0]
            dyn_images.append(np.asarray(out, dtype=np.float32))

    # Apply calibrated static activation scales via our production direct dispatch path.
    from cache_dit_klein import patch_torchao_nvfp4_linear_dispatch

    tr_scale_tensors = {
        k: torch.tensor(v, device="cuda", dtype=torch.float32) for k, v in tr_scales.items()
    }
    qw_scale_tensors = {
        k: torch.tensor(v, device="cuda", dtype=torch.float32) for k, v in qw_scales.items()
    }
    patch_torchao_nvfp4_linear_dispatch(
        pipe.transformer,
        strict=True,
        validate=False,
        gemm_backend="torch-scaled-mm",
        static_activation_scales=tr_scale_tensors,
    )
    patch_torchao_nvfp4_linear_dispatch(
        pipe.text_encoder.model,
        strict=True,
        validate=False,
        gemm_backend="torch-scaled-mm",
        static_activation_scales=qw_scale_tensors,
    )

    holdout_parity = []
    with torch.inference_mode():
        for (img_path, prompt), dyn_arr in zip(holdout_cases, dyn_images):
            pil_img = Image.open(img_path).convert("RGB").resize((width, height))
            pipe._prompt_cache.clear()
            out = pipe(
                prompt=prompt,
                image=pil_img,
                height=height,
                width=width,
                guidance_scale=1.0,
                num_inference_steps=4,
                max_sequence_length=max_sequence_length,
                generator=torch.Generator(device="cuda").manual_seed(0),
                output_type="pil",
            ).images[0]
            st_arr = np.asarray(out, dtype=np.float32)
            mse = float(np.mean((dyn_arr - st_arr) ** 2))
            psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))
            mae = float(np.mean(np.abs(dyn_arr - st_arr)))
            cos = float(
                np.dot(dyn_arr.ravel(), st_arr.ravel())
                / (np.linalg.norm(dyn_arr.ravel()) * np.linalg.norm(st_arr.ravel()) + 1e-12)
            )
            holdout_parity.append(
                {
                    "image": img_path.name,
                    "prompt": prompt,
                    "psnr_db": round(psnr, 3),
                    "mae_255": round(mae, 3),
                    "cosine": round(cos, 6),
                }
            )
    print(f"HOLDOUT_PARITY={json.dumps(holdout_parity, sort_keys=True)}")

    payload = {
        "schema_version": 1,
        "model": "black-forest-labs/FLUX.2-klein-4B",
        "topology": {
            "transformer_nvfp4_linears": len(tr_modules),
            "qwen3_nvfp4_linears": len(qw_modules),
            "resolution": [height, width],
            "num_inference_steps": 4,
            "max_sequence_length": max_sequence_length,
            "vae": "taef2",
        },
        "calibration_summary": {
            "num_images": len(image_paths),
            "num_runs": len(cal_pairs),
            "images": [p.relative_to(cal_root).as_posix() for p in image_paths],
            "transformer_headroom": transformer_headroom,
            "qwen_headroom": qwen_headroom,
        },
        "holdout_dynamic_vs_static_parity": holdout_parity,
        "transformer_scales": tr_scales,
        "qwen3_scales": qw_scales,
        "transformer_stats": tr_stats,
        "qwen3_stats": qw_stats,
    }

    out_path = Path(VOLUME_MOUNT) / output_rel_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    MODEL_VOLUME.commit()
    print(f"Saved calibrated static NVFP4 scales to {out_path}")
    return {
        "volume_path": output_rel_path,
        "transformer_modules": len(tr_scales),
        "qwen3_modules": len(qw_scales),
        "num_images": len(image_paths),
        "num_runs": len(cal_pairs),
        "holdout_parity": holdout_parity,
    }


@CALIBRATION_APP.local_entrypoint()
def main() -> None:
    res = run_calibration.remote()
    print(json.dumps(res, indent=2, sort_keys=True))
