"""Modal benchmark & multi-image visual eval for REAL full-resolution 4-step eager FLUX.2 Klein 4B.

Contract:
- compile_graphs=False (0s compile, pure eager + torch.cuda.CUDAGraph replay)
- NO SelfLift, NO low-resolution steps 1-3, NO DCT rewind
- 576x384 width x height, 4 full-res denoising steps, guidance_scale=1.0, seed=0
- max_sequence_length >= 256 (default 256)
- Evaluates 2 prompts per image across all 4 images in inputs/ (8 visual outputs)
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import modal

if Path("/root/klein4B").is_dir() and "/root/klein4B" not in sys.path:
    sys.path.insert(0, "/root/klein4B")

from progressive_resolution_benchmark import (
    HF_SECRET,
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
    image as BASE_PROGRESSIVE_IMAGE,
)

FULLRES_APP = modal.App("klein4b-fullres-4step-eager")


def _inputs_root() -> Path:
    local_inputs = Path(__file__).resolve().parent / "inputs"
    if local_inputs.is_dir():
        return local_inputs
    return Path(__file__).resolve().parent.parent.parent / "inputs"


image = (
    BASE_PROGRESSIVE_IMAGE.add_local_dir(
        str(_inputs_root()),
        remote_path="/root/eval_inputs",
        copy=True,
    )
    if _inputs_root().is_dir()
    else BASE_PROGRESSIVE_IMAGE
)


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


LANDSCAPE_8_SUITE: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "blue_car",
        "/root/eval_inputs/blue_car_resize.jpeg",
        (
            "make the blue car black",
            "put the blue car in a night scene",
            "add a red surfboard on top of the car roof",
            "remove the black SUV parked behind the blue car",
        ),
    ),
    (
        "bird",
        "/root/eval_inputs/bird_reference.jpg",
        (
            "change the color of the bird to pink",
            "make it night time in the image",
            "add a tiny golden crown on the bird's head",
            "put the bird on a snowy pine branch in winter",
        ),
    ),
)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48]


def _run_fullres_4step_request(
    pipe: Any,
    *,
    prompt: str,
    full_image: Any,
    height: int = 384,
    width: int = 576,
    generator_seed: int = 0,
    num_inference_steps: int = 4,
    guidance_scale: float = 1.0,
    overlap_preparation: bool = True,
    max_sequence_length: int = 256,
    stage_timings: dict[str, float] | None = None,
    reuse_step_target: int = 3,
    fbcache_gate_thresh: float = 0.0,
) -> tuple[Any, dict[str, Any]]:
    import torch
    from PIL import Image
    from progressive_klein import _decode, _denoise_one, _prepare_prompt_and_condition, _to_vae_latents

    if num_inference_steps != 4:
        raise ValueError("full-resolution benchmark requires exactly 4 denoising steps")
    if max_sequence_length < 256:
        raise ValueError(f"max_sequence_length must be >= 256, got {max_sequence_length}")

    device = pipe._execution_device
    _t_events: list[tuple[str, torch.cuda.Event]] = []

    def _mark(label: str) -> None:
        if stage_timings is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            _t_events.append((label, ev))

    with torch.no_grad():
        _mark("start")
        pipe._guidance_scale = guidance_scale
        pipe._attention_kwargs = None
        pipe._current_timestep = None
        pipe._interrupt = False
        generator = torch.Generator(device=device).manual_seed(int(generator_seed))

        (
            prompt_embeds,
            text_ids,
            condition_image_latents,
            condition_image_ids,
            _,
            _,
        ) = _prepare_prompt_and_condition(
            pipe,
            prompt=prompt,
            full_image=full_image,
            generator=generator,
            device=device,
            overlap_preparation=overlap_preparation,
            low_image=None,
            max_sequence_length=max_sequence_length,
        )
        dtype = prompt_embeds.dtype
        _mark("prepare_prompt_and_condition")

        num_channels_latents = pipe.transformer.config.in_channels // 4
        latents, latent_ids = pipe.prepare_latents(
            batch_size=1,
            num_latents_channels=num_channels_latents,
            height=height,
            width=width,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        grid_height = height // (pipe.vae_scale_factor * 2)
        grid_width = width // (pipe.vae_scale_factor * 2)
        seq_len = grid_height * grid_width

        timesteps, actual_steps = pipe._get_timesteps_cached(seq_len, num_inference_steps, device)
        if actual_steps != num_inference_steps:
            raise RuntimeError(f"scheduler returned {actual_steps} steps, expected {num_inference_steps}")
        pipe._num_timesteps = len(timesteps)
        pipe.scheduler.set_begin_index(0)
        pipe.scheduler._step_index = 0

        if latents.dtype != pipe.transformer.dtype:
            latents = latents.to(pipe.transformer.dtype)
        condition_image_latents = condition_image_latents.to(pipe.transformer.dtype)
        pipe._denoiser_request_generation = getattr(pipe, "_denoiser_request_generation", 0) + 1
        pipe._denoiser_static_suffix_key = None
        pipe._denoiser_static_ids_key = None

        reuse_state = getattr(pipe.transformer, "_klein_reuse_state", None)
        _mark("setup_before_loop")

        fbcache_skip_step2 = True
        fbcache_metric: float | None = None
        for step_index in range(num_inference_steps):
            if reuse_state is not None:
                has_s2 = reuse_state.get("s2_range") is not None or reuse_state.get("d2_range") is not None
                if reuse_step_target == 3 and has_s2:
                    if step_index == 1:
                        pipe.transformer._klein_reuse_mode = "record"
                    elif step_index == 2:
                        pipe.transformer._klein_reuse_mode = "reuse_s2"
                    else:
                        pipe.transformer._klein_reuse_mode = "full"
                else:
                    if step_index == 0:
                        pipe.transformer._klein_reuse_mode = "record"
                    elif step_index == 1 and has_s2 and fbcache_skip_step2:
                        pipe.transformer._klein_reuse_mode = "reuse_s2"
                    elif step_index == 2 and reuse_state.get("s3_range") is not None:
                        pipe.transformer._klein_reuse_mode = "reuse_s3"
                    else:
                        pipe.transformer._klein_reuse_mode = "full"

            pipe._current_timestep = timesteps[step_index]
            noise_prediction, _ = _denoise_one(
                pipe,
                latents=latents,
                latent_ids=latent_ids,
                image_latents=condition_image_latents,
                image_latent_ids=condition_image_ids,
                prompt_embeds=prompt_embeds,
                text_ids=text_ids,
                timestep=timesteps[step_index],
            )
            if step_index == 0 and fbcache_gate_thresh > 0.0:
                np_f = noise_prediction.float()
                fbcache_metric = float(
                    (np_f.mean(dim=1).abs().mean() / np_f.abs().mean().clamp_min(1e-6)).item()
                )
                fbcache_skip_step2 = fbcache_metric < fbcache_gate_thresh
            latents = pipe.scheduler.step(
                noise_prediction,
                timesteps[step_index],
                latents,
                return_dict=False,
            )[0]
            _mark(f"denoise_step_{step_index + 1}")

        pipe._current_timestep = None
        final_vae_latents = _to_vae_latents(
            pipe,
            latents,
            latent_ids,
            grid_height,
            grid_width,
        )
        decoded = _decode(pipe, final_vae_latents)
        image_u8 = (
            decoded.float()
            .mul_(0.5)
            .add_(0.5)
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .round_()
            .to(torch.uint8)[0]
            .permute(1, 2, 0)
            .contiguous()
            .cpu()
            .numpy()
        )
        image = Image.fromarray(image_u8)
        _mark("final_decode_and_postprocess")

    if stage_timings is not None and len(_t_events) >= 2:
        torch.cuda.synchronize()
        for (_, e0), (l1, e1) in zip(_t_events[:-1], _t_events[1:]):
            stage_timings[l1] = round(float(e0.elapsed_time(e1)), 3)
        stage_timings["total"] = round(float(_t_events[0][1].elapsed_time(_t_events[-1][1])), 3)

    return image, {
        "mode": "fullres_4step_eager",
        "resolution": [height, width],
        "num_inference_steps": num_inference_steps,
        "max_sequence_length": max_sequence_length,
        "fbcache_metric": fbcache_metric,
        "fbcache_skip_step2": fbcache_skip_step2,
    }


@FULLRES_APP.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=90 * 60,
    volumes={VOLUME_MOUNT: MODEL_VOLUME},
    secrets=[HF_SECRET],
)
def run_fullres_eager_eval(
    *,
    output_tag: str = "baseline",
    model_dir: str = "/mnt/flux2-klein-4b-assets/flux2-klein-4b",
    prequantized_repo_id: str = PREQUANTIZED_REPO_ID,
    prequantized_revision: str = PREQUANTIZED_REVISION,
    height: int = 384,
    width: int = 576,
    num_inference_steps: int = 4,
    guidance_scale: float = 1.0,
    generator_seed: int = 0,
    taef2_cache_dir: str = "/root/klein4B/.cache/taef2",
    save_outputs_root: str = "/mnt/flux2-klein-4b-assets/bench_outputs_fullres_eager",
    local_files_only: bool = True,
    optimization_profile: str = "cutlass-final",
    use_sage_attention: bool = True,
    use_static_act_scales: bool = True,
    max_sequence_length: int = 256,
    reuse_step2_blocks: int = 0,
    reuse_step2_double_blocks: int = 0,
    step2_residual_scale: float = 1.0,
    mdd_dc_damp: float = 1.0,
    reuse_step_target: int = 3,
    fbcache_gate_thresh: float = 0.0,
    fuse_double_adaln: bool = False,
    fuse_qwen_rmsnorm: bool = False,
    compile_graphs: bool = False,
    skip_cached: bool = False,
    landscape_only: bool = False,
    include_preprocess: bool = False,
) -> dict:
    import torch
    from PIL import Image

    if max_sequence_length < 256:
        raise ValueError(f"max_sequence_length must be >= 256, got {max_sequence_length}")
    if height != 384 or width != 576 or num_inference_steps != 4:
        raise ValueError("fixed to 576x384, 4 full-res steps")

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    _prepare_modal_runtime()
    from klein_pipeline import Flux2KleinPipeline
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

    pipe = Flux2KleinPipeline.from_pretrained(
        model_dir,
        transformer=transformer,
        text_encoder=text_encoder,
        torch_dtype=dtype,
        local_files_only=local_files_only,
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

    from comfy_image_preprocess import prepare_pil_for_klein

    active_suite = LANDSCAPE_8_SUITE if landscape_only else EVAL_SUITE
    raw_images: dict[str, Image.Image] = {}
    prepared_images: dict[str, torch.Tensor] = {}
    for img_key, img_path, _ in active_suite:
        raw_pil = Image.open(img_path).convert("RGB")
        raw_images[img_key] = raw_pil
        pil_img = prepare_pil_for_klein(raw_pil, width=width, height=height, mode="center_crop", upscale_method="lanczos")
        prep = pipe.image_processor.preprocess(pil_img, height=height, width=width, resize_mode="crop")
        if prep.device.type == "cpu" and not prep.is_pinned():
            prep = prep.pin_memory()
        prepared_images[img_key] = prep

    # Fuse Qwen3 QKV + Gate/Up (189 -> 108 GEMMs) before calibration.
    qwen_fusion_report = fuse_qwen3_qkv_and_gate_up(pipe.text_encoder.model)

    # Build/load cached SM120 CUTLASS + fast_ops CUDA extensions.
    _build_sm120_nvfp4_extension()

    static_scales = None
    qwen_static_scales = None
    if use_static_act_scales:
        def _calibrate_transformer():
            cal_pairs = (
                (("blue_car", "make the blue car black"), ("bird", "change the color of the bird to pink"))
                if landscape_only
                else (("blue_car", "make the blue car black"), ("portrait", "make him wear black sunglasses"))
            )
            for img_key, cal_prompt in cal_pairs:
                pipe._prompt_cache.clear()
                _run_fullres_4step_request(
                    pipe,
                    prompt=cal_prompt,
                    full_image=prepared_images[img_key],
                    height=height,
                    width=width,
                    generator_seed=0,
                    num_inference_steps=4,
                    guidance_scale=1.0,
                    overlap_preparation=False,
                    max_sequence_length=max_sequence_length,
                )

        raw_tf_scales, tf_cal_report = calibrate_torchao_nvfp4_activation_scales(
            pipe.transformer,
            _calibrate_transformer,
        )
        # Small 1.05x headroom across diverse subjects/prompts.
        static_scales = {k: v * 1.05 for k, v in raw_tf_scales.items()}
        print(f"transformer_static_nvfp4_calibration={json.dumps(tf_cal_report, sort_keys=True)}")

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

        raw_qwen_scales, qwen_cal_report = calibrate_torchao_nvfp4_activation_scales(
            pipe.text_encoder.model,
            _calibrate_qwen,
        )
        qwen_static_scales = {k: v * 1.10 for k, v in raw_qwen_scales.items()}
        print(f"qwen_static_nvfp4_calibration={json.dumps(qwen_cal_report, sort_keys=True)}")

        pipe._prompt_cache.clear()
        pipe._denoiser_input_buffer = None
        pipe._denoiser_image_ids_buffer = None
        pipe._denoiser_static_suffix_key = None
        pipe._denoiser_static_ids_key = None

    backend_report: dict[str, Any] = {
        "qwen_fusion": qwen_fusion_report,
        "fuse_double_adaln": fuse_double_adaln,
        "fuse_qwen_rmsnorm": fuse_qwen_rmsnorm,
        "reuse_step2_blocks": reuse_step2_blocks,
        "reuse_step2_double_blocks": reuse_step2_double_blocks,
        "use_sage_attention": use_sage_attention,
        "max_sequence_length": max_sequence_length,
    }
    prepare_transformer_for_speed(
        pipe,
        backend="native",
        fuse_qkv=False,
        direct_nvfp4_dispatch=profile["direct_nvfp4_dispatch"],
        fused_qkv_packing=profile["fused_qkv_packing"],
        nvfp4_gemm_backend=profile["nvfp4_gemm_backend"],
        static_activation_scales=static_scales,
        max_sequence_length=max_sequence_length,
        low_res_ref_for_low_steps=False,
    )
    backend_report["direct_nvfp4_dispatch"] = getattr(pipe.transformer, "_klein_nvfp4_dispatch_report", None)

    if fuse_double_adaln:
        backend_report["fused_double_block_adaln"] = install_fused_double_block_adaln(pipe.transformer)

    if use_sage_attention:
        from cuda_kernels.triton_qkv import SAGE_ATTENTION_BACKEND

        for block in (*pipe.transformer.transformer_blocks, *pipe.transformer.single_transformer_blocks):
            block.attn.processor._attention_backend = SAGE_ATTENTION_BACKEND
        backend_report["attention_backend"] = SAGE_ATTENTION_BACKEND

    backend_report["text_encoder_nvfp4_dispatch"] = patch_qwen_text_encoder_for_speed(
        pipe.text_encoder.model,
        gemm_backend=profile["nvfp4_gemm_backend"],
        validate=True,
        sequence_length=max_sequence_length,
        static_activation_scales=qwen_static_scales,
    )

    if fuse_qwen_rmsnorm:
        backend_report["qwen_fused_rmsnorm_nvfp4"] = install_fused_qwen_rmsnorm_nvfp4(
            pipe.text_encoder.model,
            validate=True,
        )

    if reuse_step2_blocks > 0 or reuse_step2_double_blocks > 0:
        backend_report["single_block_residual_reuse"] = install_single_block_residual_reuse(
            pipe.transformer,
            step2_skip=reuse_step2_blocks,
            step3_skip=0,
            step2_double_skip=reuse_step2_double_blocks,
            step2_residual_scale=step2_residual_scale,
            mdd_dc_damp=mdd_dc_damp,
        )

    if compile_graphs:
        torch._inductor.config.conv_1x1_as_mm = True
        torch._inductor.config.coordinate_descent_tuning = True
        torch._inductor.config.coordinate_descent_check_all_directions = True
        torch._inductor.config.epilogue_fusion = False
        pipe.text_encoder.model = torch.compile(
            pipe.text_encoder.model,
            mode="max-autotune",
            fullgraph=False,
            dynamic=False,
        )
        pipe.transformer = torch.compile(
            pipe.transformer,
            mode="max-autotune",
            fullgraph=False,
            dynamic=False,
        )
        pipe._vae_encode_fn = torch.compile(
            lambda image, generator: pipe._encode_vae_image(image=image, generator=generator),
            mode="max-autotune-no-cudagraphs",
            fullgraph=False,
            dynamic=False,
        )
        pipe._vae_decode_fn = torch.compile(
            lambda latents: pipe.vae.decode(latents, return_dict=False)[0],
            mode="max-autotune",
            fullgraph=False,
            dynamic=False,
        )
    else:
        # Pure CUDA Graph replay wrappers (compile_graphs=False, 0s compile).
        install_qwen_eager_cudagraph(pipe.text_encoder)
        install_transformer_eager_cudagraph(pipe.transformer)
        install_taef2_eager_cudagraph(pipe.vae)

    # Warmup (captures CUDA Graphs outside measured samples).
    warmup_ms: list[float] = []
    for w_idx in range(3):
        pipe._prompt_cache.clear()
        _, _, w_wall, w_cuda = _timed_call(
            torch,
            lambda idx=w_idx: _run_fullres_4step_request(
                pipe,
                prompt=f"fullres eager warmup prompt {idx + 1}",
                full_image=prepared_images["blue_car"],
                height=height,
                width=width,
                generator_seed=generator_seed,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                overlap_preparation=profile["overlap_preparation"],
                max_sequence_length=max_sequence_length,
                reuse_step_target=reuse_step_target,
                fbcache_gate_thresh=fbcache_gate_thresh,
            ),
        )
        warmup_ms.append(w_wall)
        print(f"Warmup {w_idx + 1}: wall={w_wall:.3f} ms cuda={w_cuda:.3f} ms")

    # Measure 8 new-prompt eager samples (4 images x 2 prompts).
    out_dir = Path(save_outputs_root) / output_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    new_wall_ms: list[float] = []
    new_cuda_ms: list[float] = []
    sample_records: list[dict[str, Any]] = []
    saved_images: list[tuple[str, Any]] = []

    sample_idx = 0
    for img_key, _, prompts in active_suite:
        prep_img = prepared_images[img_key]
        raw_pil = raw_images[img_key]
        for prompt in prompts:
            sample_idx += 1
            pipe._prompt_cache.clear()
            def _do_req(p=prompt, im=prep_img, rpil=raw_pil):
                if include_preprocess:
                    pil_fit = prepare_pil_for_klein(
                        rpil, width=width, height=height, mode="center_crop", upscale_method="lanczos"
                    )
                    im_in = pipe.image_processor.preprocess(
                        pil_fit, height=height, width=width, resize_mode="crop"
                    )
                else:
                    im_in = im
                return _run_fullres_4step_request(
                    pipe,
                    prompt=p,
                    full_image=im_in,
                    height=height,
                    width=width,
                    generator_seed=generator_seed,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    overlap_preparation=profile["overlap_preparation"],
                    max_sequence_length=max_sequence_length,
                    reuse_step_target=reuse_step_target,
                    fbcache_gate_thresh=fbcache_gate_thresh,
                )
            out_img, meta, w_ms, c_ms = _timed_call(torch, _do_req)
            fname = f"{sample_idx:02d}_{img_key}_{_slug(prompt)}.png"
            saved_images.append((fname, out_img))
            new_wall_ms.append(w_ms)
            new_cuda_ms.append(c_ms)
            sample_records.append(
                {
                    "index": sample_idx,
                    "image_key": img_key,
                    "prompt": prompt,
                    "filename": fname,
                    "wall_ms": round(w_ms, 3),
                    "cuda_ms": round(c_ms, 3),
                    "fbcache_metric": meta.get("fbcache_metric"),
                    "fbcache_skip_step2": meta.get("fbcache_skip_step2"),
                }
            )
            extra = (
                f" fb_m={meta['fbcache_metric']:.4f} skip_s2={meta['fbcache_skip_step2']}"
                if meta.get("fbcache_metric") is not None
                else ""
            )
            print(
                f"[{sample_idx:02d}/08] {img_key:8s} wall={w_ms:.3f} ms cuda={c_ms:.3f} ms{extra} | {prompt}"
            )

    # Measure 4 cached-prompt samples (optional).
    cached_wall_ms: list[float] = []
    cached_cuda_ms: list[float] = []
    cached_prompt = EVAL_SUITE[0][2][0]
    if not skip_cached:
        pipe._prompt_cache.clear()
        _run_fullres_4step_request(
            pipe,
            prompt=cached_prompt,
            full_image=prepared_images["blue_car"],
            height=height,
            width=width,
            generator_seed=generator_seed,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            overlap_preparation=profile["overlap_preparation"],
            max_sequence_length=max_sequence_length,
        )
        for rep in range(4):
            _, _, c_wall, c_cuda = _timed_call(
                torch,
                lambda: _run_fullres_4step_request(
                    pipe,
                    prompt=cached_prompt,
                    full_image=prepared_images["blue_car"],
                    height=height,
                    width=width,
                    generator_seed=generator_seed,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    overlap_preparation=profile["overlap_preparation"],
                    max_sequence_length=max_sequence_length,
                ),
            )
            cached_wall_ms.append(c_wall)
            cached_cuda_ms.append(c_cuda)
            print(f"[cached {rep + 1:02d}/04] wall={c_wall:.3f} ms cuda={c_cuda:.3f} ms")

    # Stage-by-stage CUDA timing breakdown (post-timed).
    stage_new: dict[str, float] = {}
    pipe._prompt_cache.clear()
    _run_fullres_4step_request(
        pipe,
        prompt=cached_prompt,
        full_image=prepared_images["blue_car"],
        height=height,
        width=width,
        generator_seed=generator_seed,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        overlap_preparation=profile["overlap_preparation"],
        max_sequence_length=max_sequence_length,
        stage_timings=stage_new,
    )
    stage_cached: dict[str, float] = {}
    if not skip_cached:
        _run_fullres_4step_request(
            pipe,
            prompt=cached_prompt,
            full_image=prepared_images["blue_car"],
            height=height,
            width=width,
            generator_seed=generator_seed,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            overlap_preparation=profile["overlap_preparation"],
            max_sequence_length=max_sequence_length,
            stage_timings=stage_cached,
        )

    result = {
        "experiment": "flux2_klein_fullres_4step_compiled" if compile_graphs else "flux2_klein_fullres_4step_eager",
        "output_tag": output_tag,
        "gpu": torch.cuda.get_device_name(0),
        "compile_graphs": compile_graphs,
        "resolution": [height, width],
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "seed": generator_seed,
        "max_sequence_length": max_sequence_length,
        "reuse_step2_blocks": reuse_step2_blocks,
        "fuse_double_adaln": fuse_double_adaln,
        "use_sage_attention": use_sage_attention,
        "use_static_act_scales": use_static_act_scales,
        "warmup_ms": warmup_ms,
        "new_prompt": {
            "wall_ms": new_wall_ms,
            "cuda_ms": new_cuda_ms,
            "wall_summary_ms": _summary(new_wall_ms),
            "cuda_summary_ms": _summary(new_cuda_ms),
        },
        "cached_prompt": (
            {
                "wall_ms": cached_wall_ms,
                "cuda_ms": cached_cuda_ms,
                "wall_summary_ms": _summary(cached_wall_ms),
                "cuda_summary_ms": _summary(cached_cuda_ms),
            }
            if cached_wall_ms
            else None
        ),
        "stage_breakdown_new_ms": stage_new,
        "stage_breakdown_cached_ms": stage_cached,
        "samples": sample_records,
        "backend_report": backend_report,
        "prequantized_artifact": prequantized_report,
    }

    for fname, pil_img in saved_images:
        pil_img.save(out_dir / fname)
    (out_dir / "benchmark.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    MODEL_VOLUME.commit()

    cached_str = (
        f"cached_wall={result['cached_prompt']['wall_summary_ms']['mean']:.3f} ms "
        f"(median={result['cached_prompt']['wall_summary_ms']['median']:.3f} ms)"
        if result["cached_prompt"]
        else "cached=skipped"
    )
    print(
        f"FULLRES_SUMMARY [{output_tag}] compile={compile_graphs} "
        f"new_wall={result['new_prompt']['wall_summary_ms']['mean']:.3f} ms "
        f"(median={result['new_prompt']['wall_summary_ms']['median']:.3f} ms) | {cached_str}"
    )
    print(f"STAGE_BREAKDOWN_NEW={json.dumps(stage_new, sort_keys=True)}")
    print(f"STAGE_BREAKDOWN_CACHED={json.dumps(stage_cached, sort_keys=True)}")
    print(f"Saved outputs to {out_dir}")
    return result


@FULLRES_APP.local_entrypoint()
def main(
    output_tag: str = "baseline",
    max_sequence_length: int = 256,
    reuse_step2_blocks: int = 0,
    reuse_step2_double_blocks: int = 0,
    step2_residual_scale: float = 1.0,
    mdd_dc_damp: float = 1.0,
    reuse_step_target: int = 3,
    fbcache_gate_thresh: float = 0.0,
    fuse_double_adaln: bool = False,
    fuse_qwen_rmsnorm: bool = False,
    use_sage_attention: bool = True,
    use_static_act_scales: bool = True,
    compile_graphs: bool = False,
    skip_cached: bool = False,
    landscape_only: bool = False,
    include_preprocess: bool = False,
) -> None:
    run_fullres_eager_eval.remote(
        output_tag=output_tag,
        max_sequence_length=max_sequence_length,
        reuse_step2_blocks=reuse_step2_blocks,
        reuse_step2_double_blocks=reuse_step2_double_blocks,
        step2_residual_scale=step2_residual_scale,
        mdd_dc_damp=mdd_dc_damp,
        reuse_step_target=reuse_step_target,
        fbcache_gate_thresh=fbcache_gate_thresh,
        fuse_double_adaln=fuse_double_adaln,
        fuse_qwen_rmsnorm=fuse_qwen_rmsnorm,
        use_sage_attention=use_sage_attention,
        use_static_act_scales=use_static_act_scales,
        compile_graphs=compile_graphs,
        skip_cached=skip_cached,
        landscape_only=landscape_only,
        include_preprocess=include_preprocess,
    )
