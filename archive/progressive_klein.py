"""Four-step progressive-resolution inference helpers for FLUX.2 Klein.

This module keeps the production Klein pipeline as the source of model math.
It only provides the resolution transition and calls the pipeline's existing
prompt, VAE, denoiser, scheduler, and decode helpers.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from diffusers.utils.torch_utils import randn_tensor


@contextmanager
def _profile_scope(name: str, enabled: bool):
    """Emit a balanced PyTorch/NVTX range without changing the request path."""
    if not enabled:
        yield
        return
    import torch.profiler

    with torch.profiler.record_function(name):
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()


def _dct_1d(x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    n = shape[-1]
    flat = x.reshape(-1, n)
    reordered = torch.cat([flat[:, ::2], flat[:, 1::2].flip(dims=[1])], dim=1)
    spectrum = torch.fft.fft(reordered, dim=1)
    k = torch.arange(n, dtype=flat.dtype, device=flat.device) * (-math.pi / (2 * n))
    twiddle = torch.exp(torch.complex(torch.zeros_like(k), k))
    result = (spectrum * twiddle).real
    result[:, 0] /= math.sqrt(n) * 2
    result[:, 1:] /= math.sqrt(n / 2) * 2
    return (2 * result).reshape(shape)


def _idct_1d(x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    n = shape[-1]
    scaled = x.reshape(-1, n) / 2
    scaled = scaled.clone()
    scaled[:, 0] *= math.sqrt(n) * 2
    scaled[:, 1:] *= math.sqrt(n / 2) * 2
    k = torch.arange(n, dtype=scaled.dtype, device=scaled.device) * (math.pi / (2 * n))
    twiddle = torch.exp(torch.complex(torch.zeros_like(k), k))
    imag = torch.cat([scaled[:, :1] * 0, -scaled.flip(dims=[1])[:, :-1]], dim=1)
    spectrum = torch.complex(scaled, imag) * twiddle
    reordered = torch.fft.ifft(spectrum, dim=1).real
    result = torch.zeros_like(reordered)
    result[:, ::2] = reordered[:, : n - (n // 2)]
    result[:, 1::2] = reordered.flip(dims=[1])[:, : n // 2]
    return result.reshape(shape)


def _dct_2d(x: torch.Tensor) -> torch.Tensor:
    return _dct_1d(_dct_1d(x).transpose(-1, -2)).transpose(-1, -2)


def _idct_2d(x: torch.Tensor) -> torch.Tensor:
    return _idct_1d(_idct_1d(x).transpose(-1, -2)).transpose(-1, -2)


def dct_upsample_2x(
    x: torch.Tensor,
    sigma: torch.Tensor | float,
    seed: int,
    *,
    rewind: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """GPU-native 2x DCT lift matching SGLang's dct_rewind operator."""

    *leading, height, width = x.shape
    generator = torch.Generator(device=x.device).manual_seed(int(seed))
    spectrum = _dct_2d(x.float())
    upsampled = torch.randn(
        *leading,
        height * 2,
        width * 2,
        generator=generator,
        dtype=torch.float32,
        device=x.device,
    )
    upsampled = upsampled * sigma
    upsampled[..., :height, :width] = spectrum
    result = _idct_2d(upsampled).to(x.dtype)
    if not rewind:
        return result, None

    sigma_tensor = torch.as_tensor(sigma, device=x.device, dtype=torch.float32)
    gamma = 1.0 + sigma_tensor
    result = result * (2.0 / gamma).to(result.dtype)
    return result, 2.0 * sigma_tensor / gamma


def _unpack(
    pipe: Any, packed: torch.Tensor, ids: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    return pipe._unpack_latents_with_ids(packed, ids, height, width)


def _pack(pipe: Any, spatial: torch.Tensor) -> torch.Tensor:
    return pipe._pack_latents(spatial)


def _to_vae_latents(
    pipe: Any, packed: torch.Tensor, ids: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    spatial = _unpack(pipe, packed, ids, height, width)
    mean, std = pipe._get_vae_bn_constants(spatial)
    return pipe._unpatchify_latents(spatial * std + mean)


def _to_model_spatial_latents(pipe: Any, vae_latents: torch.Tensor) -> torch.Tensor:
    spatial = pipe._patchify_latents(vae_latents)
    mean, std = pipe._get_vae_bn_constants(spatial)
    return (spatial - mean) / std


def _vae_mode(output: Any) -> torch.Tensor:
    latent_dist = getattr(output, "latent_dist", output)
    if isinstance(latent_dist, (tuple, list)) and latent_dist:
        latent_dist = latent_dist[0]
    mode = getattr(latent_dist, "mode", None)
    if callable(mode):
        return mode()
    if isinstance(latent_dist, torch.Tensor):
        return latent_dist
    mean = getattr(latent_dist, "mean", None)
    if isinstance(mean, torch.Tensor):
        return mean
    raise TypeError(f"Unsupported VAE encode output: {type(output)!r}")


def _encode_native_vae(
    pipe: Any, image: torch.Tensor, *, allow_taef2_selflift: bool = False
) -> torch.Tensor:
    if getattr(pipe.vae, "_is_taef2", False) and not allow_taef2_selflift:
        raise RuntimeError(
            "SelfLift requires the standard encoder-decoder FLUX.2 VAE; "
            "TAEF2 is not a compatible transition VAE."
        )
    if not callable(getattr(pipe.vae, "encode", None)):
        raise RuntimeError("SelfLift requires an encoder-capable FLUX.2 VAE")
    return _vae_mode(pipe.vae.encode(image))


def _decode(pipe: Any, vae_latents: torch.Tensor) -> torch.Tensor:
    vae_dtype = getattr(pipe.vae, "dtype", vae_latents.dtype)
    vae_latents = vae_latents.to(dtype=vae_dtype)
    decoder = getattr(pipe, "_vae_decode_fn", None)
    if decoder is not None:
        return decoder(vae_latents)
    return pipe.vae.decode(vae_latents, return_dict=False)[0]


def _reset_scheduler_state(scheduler: Any, step_index: int) -> None:
    if hasattr(scheduler, "model_outputs"):
        order = getattr(scheduler.config, "solver_order", 1)
        scheduler.model_outputs = [None] * order
    if hasattr(scheduler, "lower_order_nums"):
        scheduler.lower_order_nums = 0
    if hasattr(scheduler, "last_sample"):
        scheduler.last_sample = None
    scheduler._step_index = step_index


def _snapshot_scheduler_state(scheduler: Any) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for name in ("sigmas", "timesteps", "_begin_index"):
        if not hasattr(scheduler, name):
            continue
        value = getattr(scheduler, name, None)
        state[name] = value.clone() if isinstance(value, torch.Tensor) else value
    for name in ("_step_index", "lower_order_nums", "last_sample"):
        if not hasattr(scheduler, name):
            continue
        value = getattr(scheduler, name, None)
        state[name] = value.clone() if isinstance(value, torch.Tensor) else value
    if hasattr(scheduler, "model_outputs"):
        model_outputs = scheduler.model_outputs
        state["model_outputs"] = (
            list(model_outputs) if isinstance(model_outputs, list) else model_outputs
        )
    return state


def _restore_scheduler_state(scheduler: Any, state: dict[str, Any]) -> None:
    for name, value in state.items():
        setattr(scheduler, name, value)


def _patch_scheduler_transition(
    scheduler: Any,
    timesteps: torch.Tensor,
    step_index: int,
    effective_sigma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    timestep_scale = float(
        getattr(getattr(scheduler, "config", None), "num_train_timesteps", 1000)
    )
    scheduler.sigmas = scheduler.sigmas.clone()
    scheduler.timesteps = scheduler.timesteps.clone()
    scheduler.sigmas[step_index] = effective_sigma
    scheduler.timesteps[step_index] = effective_sigma * timestep_scale
    timesteps = timesteps.clone()
    timesteps[step_index] = effective_sigma * timestep_scale
    _reset_scheduler_state(scheduler, step_index)
    return timesteps, timesteps[step_index]


def _denoise_one(
    pipe: Any,
    *,
    latents: torch.Tensor,
    latent_ids: torch.Tensor,
    image_latents: torch.Tensor,
    image_latent_ids: torch.Tensor,
    prompt_embeds: torch.Tensor,
    text_ids: torch.Tensor,
    timestep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    latent_model_input, combined_ids = pipe._prepare_denoiser_inputs(
        latents=latents,
        image_latents=image_latents,
        latent_ids=latent_ids,
        image_latent_ids=image_latent_ids,
    )
    if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
        torch.compiler.cudagraph_mark_step_begin()
    noise_pred = pipe._run_denoiser(
        hidden_states=latent_model_input,
        timestep=timestep.expand(latents.shape[0]).to(latents.dtype),
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=combined_ids,
        joint_attention_kwargs=getattr(pipe, "_attention_kwargs", None),
        context="cond",
        rotary_embeddings=pipe._get_rotary_embeddings_cached(combined_ids, text_ids),
    )
    return noise_pred[:, : latents.size(1)], combined_ids


def _prepare_prompt_and_condition(
    pipe: Any,
    *,
    prompt: str,
    full_image: torch.Tensor,
    generator: torch.Generator,
    device: torch.device,
    overlap_preparation: bool,
    low_image: torch.Tensor | None = None,
    max_sequence_length: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Prepare prompt and image conditioning, optionally overlapping streams."""
    def _encode_images():
        cond_latents, cond_ids = pipe.prepare_image_latents(
            images=[full_image],
            batch_size=1,
            generator=generator,
            device=device,
            dtype=pipe.vae.dtype,
            non_blocking_h2d=True,
        )
        low_cond_latents, low_cond_ids = None, None
        if low_image is not None:
            low_cond_latents, low_cond_ids = pipe.prepare_image_latents(
                images=[low_image],
                batch_size=1,
                generator=generator,
                device=device,
                dtype=pipe.vae.dtype,
                non_blocking_h2d=True,
            )
        return cond_latents, cond_ids, low_cond_latents, low_cond_ids

    if not overlap_preparation:
        prompt_embeds, text_ids = pipe.encode_prompt(
            prompt=prompt, device=device, max_sequence_length=max_sequence_length
        )
        cond_latents, cond_ids, low_cond_latents, low_cond_ids = _encode_images()
        return prompt_embeds, text_ids, cond_latents, cond_ids, low_cond_latents, low_cond_ids

    # This mirrors the reference benchmark's preparation overlap: prompt
    # encoding and reference-image VAE encode(s) run on separate streams,
    # then the denoising stream waits on both events.
    prompt_stream = getattr(pipe, "_progressive_prompt_stream", None)
    image_stream = getattr(pipe, "_progressive_image_stream", None)
    if prompt_stream is None or image_stream is None:
        prompt_stream = torch.cuda.Stream(device=device)
        image_stream = torch.cuda.Stream(device=device)
        pipe._progressive_prompt_stream = prompt_stream
        pipe._progressive_image_stream = image_stream

    current_stream = torch.cuda.current_stream(device=device)
    preparation_start = torch.cuda.Event()
    prompt_ready = torch.cuda.Event()
    image_ready = torch.cuda.Event()
    preparation_start.record(current_stream)
    prompt_stream.wait_event(preparation_start)
    image_stream.wait_event(preparation_start)

    # Launch image encoding first on image_stream (only ~140 kernels, ~1 ms CPU)
    # so TAEF2 executes concurrently with Qwen3's layers on prompt_stream.
    with torch.cuda.stream(image_stream):
        cond_latents, cond_ids, low_cond_latents, low_cond_ids = _encode_images()
        image_ready.record(image_stream)
    with torch.cuda.stream(prompt_stream):
        prompt_embeds, text_ids = pipe.encode_prompt(
            prompt=prompt, device=device, max_sequence_length=max_sequence_length
        )
        prompt_ready.record(prompt_stream)

    current_stream.wait_event(prompt_ready)
    current_stream.wait_event(image_ready)
    return prompt_embeds, text_ids, cond_latents, cond_ids, low_cond_latents, low_cond_ids


def _mix_selflift_latents(
    latent_upsample: torch.Tensor,
    pixel_upsample: torch.Tensor,
    *,
    mix_ratio: float,
    pixel_min: float,
    pixel_max: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if latent_upsample.shape != pixel_upsample.shape:
        raise RuntimeError(
            "SelfLift VAE branches must have identical shapes, got "
            f"{tuple(latent_upsample.shape)} and {tuple(pixel_upsample.shape)}"
        )
    difference = (latent_upsample - pixel_upsample).abs().mean(dim=1, keepdim=True)
    threshold = torch.quantile(difference.flatten(1).float(), 1.0 - mix_ratio, dim=1)
    broadcast_shape = (-1,) + (1,) * (difference.ndim - 1)
    threshold = threshold.view(broadcast_shape).to(difference.dtype)
    selected = torch.where(
        difference >= threshold, difference, torch.zeros_like(difference)
    )
    selected_flat = selected.flatten(1)
    selected_min = (
        selected_flat.masked_fill(selected_flat == 0, float("inf"))
        .amin(dim=1)
        .view(broadcast_shape)
    )
    selected_max = selected.amax(dim=tuple(range(2, selected.ndim)), keepdim=True)
    normalized = torch.where(
        selected > 0,
        (selected - selected_min) / (selected_max - selected_min + 1e-6),
        selected,
    )
    pixel_weight = torch.where(
        normalized > 0,
        pixel_min + (pixel_max - pixel_min) * normalized,
        normalized,
    )
    mixed = (1.0 - pixel_weight) * latent_upsample + pixel_weight * pixel_upsample
    return mixed, pixel_weight


def _selflift_zero_transition(
    pipe: Any,
    *,
    clean_sample: torch.Tensor,
    low_latent_ids: torch.Tensor,
    low_height: int,
    low_width: int,
    full_height: int,
    full_width: int,
    low_noise_prediction: torch.Tensor,
    clean_sigma: torch.Tensor,
    transition_sigma: torch.Tensor,
    generator: torch.Generator,
    rho: float,
    w_min: float,
    w_max: float,
    noise_shift: float,
    allow_taef2_selflift: bool,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    """Apply the training-free SelfLift-zero artifact-aware consistency lift."""

    if getattr(pipe.vae, "_is_taef2", False) and not allow_taef2_selflift:
        raise RuntimeError(
            "SelfLift requires the standard encoder-decoder FLUX.2 VAE; "
            "use the native VAE instead of TAEF2."
        )

    low_clean = clean_sample - clean_sigma.to(clean_sample.dtype) * low_noise_prediction
    high_grid_height = full_height // (pipe.vae_scale_factor * 2)
    high_grid_width = full_width // (pipe.vae_scale_factor * 2)

    clean_vae_latents = _to_vae_latents(
        pipe, low_clean, low_latent_ids, low_height, low_width
    )
    direct_high = F.interpolate(
        clean_vae_latents,
        size=(high_grid_height * 2, high_grid_width * 2),
        mode="nearest",
    )
    low_pixels = _decode(pipe, clean_vae_latents)
    high_pixels = F.interpolate(
        low_pixels.float(),
        size=(full_height, full_width),
        mode="bicubic",
        align_corners=False,
    ).to(dtype=pipe.vae.dtype)
    pixel_high = _encode_native_vae(
        pipe, high_pixels, allow_taef2_selflift=allow_taef2_selflift
    ).to(direct_high.dtype)

    target_vae_size = (high_grid_height * 2, high_grid_width * 2)
    if tuple(direct_high.shape[-2:]) != target_vae_size:
        raise RuntimeError(
            "SelfLift direct lift produced an unexpected grid: "
            f"{tuple(direct_high.shape[-2:])} != {target_vae_size}"
        )
    if pixel_high.shape != direct_high.shape:
        raise RuntimeError(
            "SelfLift VAE branches must have identical shapes, got "
            f"{tuple(pixel_high.shape)} and {tuple(direct_high.shape)}"
        )

    corrected_clean, pixel_weight = _mix_selflift_latents(
        direct_high,
        pixel_high,
        mix_ratio=rho,
        pixel_min=w_min,
        pixel_max=w_max,
    )
    residual = pixel_high - direct_high
    locations = pixel_weight.shape[-2] * pixel_weight.shape[-1]
    corrected_clean = _to_model_spatial_latents(pipe, corrected_clean)

    high_noise = randn_tensor(
        corrected_clean.shape,
        generator=generator,
        device=corrected_clean.device,
        dtype=corrected_clean.dtype,
    )
    shifted_sigma = (
        transition_sigma * float(noise_shift) if noise_shift > 0 else transition_sigma
    )
    high_noisy = (1.0 - shifted_sigma).to(
        corrected_clean.dtype
    ) * corrected_clean + shifted_sigma.to(corrected_clean.dtype) * high_noise
    stats: dict[str, Any] = {
        "rho": float(rho),
        "w_min": float(w_min),
        "w_max": float(w_max),
        "noise_shift": float(noise_shift),
        "clean_sigma": clean_sigma.detach(),
        "transition_sigma": transition_sigma.detach(),
        "effective_sigma": shifted_sigma.detach(),
        "selected_locations": torch.count_nonzero(pixel_weight).detach(),
        "total_locations": float(locations),
        "mean_residual_abs": residual.float().abs().mean().detach(),
    }
    return _pack(pipe, high_noisy), stats, shifted_sigma


@torch.no_grad()
def run_progressive_request(
    pipe: Any,
    *,
    prompt: str,
    full_image: torch.Tensor,
    full_height: int,
    full_width: int,
    low_height: int,
    low_width: int,
    generator_seed: int,
    mode: str,
    num_inference_steps: int = 4,
    guidance_scale: float = 1.0,
    transition_step: int = 3,
    rho: float = 0.4,
    w_min: float = 0.7,
    w_max: float = 1.0,
    noise_shift: float = 0.97,
    allow_taef2_selflift: bool = False,
    overlap_preparation: bool = False,
    profile_annotations: bool = False,
    low_res_ref_image: torch.Tensor | None = None,
    max_sequence_length: int = 512,
    use_kv_cache: bool = False,
    stage_timings: dict[str, float] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run one four-step progressive Klein request.

    ``transition_step=3`` means denoiser evaluations 0, 1, and 2 run on the
    low grid and evaluation 3 runs on the full grid. This is intentionally
    fixed to the distilled four-step path; the function rejects other counts.
    """

    if mode not in {"dct_rewind", "selflift_zero"}:
        raise ValueError(f"unsupported progressive mode: {mode!r}")
    if num_inference_steps != 4:
        raise ValueError(
            "progressive Klein experiments require exactly four denoising steps"
        )
    if transition_step != 3:
        raise ValueError(
            "the current experiment requires three low-resolution steps and "
            "one high-resolution step"
        )
    if (
        mode == "selflift_zero"
        and getattr(pipe.vae, "_is_taef2", False)
        and not allow_taef2_selflift
    ):
        raise RuntimeError(
            "SelfLift requires the standard encoder-decoder FLUX.2 VAE; "
            "configure the request with use_taef2=False, or explicitly enable "
            "the documented TAEF2 approximation."
        )
    if not 0.0 < rho <= 1.0:
        raise ValueError(f"rho must be in (0, 1], got {rho}")
    if not 0.0 <= w_min <= w_max <= 1.0:
        raise ValueError(
            "SelfLift weights must satisfy 0 <= w_min <= w_max <= 1, "
            f"got {w_min}, {w_max}"
        )
    if not math.isfinite(noise_shift) or noise_shift < 0.0:
        raise ValueError(
            f"noise_shift must be finite and non-negative, got {noise_shift}"
        )

    device = pipe._execution_device
    _t_events: list[tuple[str, torch.cuda.Event]] = []

    def _mark(label: str) -> None:
        if stage_timings is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            _t_events.append((label, ev))

    _mark("start")
    pipe._guidance_scale = guidance_scale
    pipe._attention_kwargs = None
    pipe._current_timestep = None
    pipe._interrupt = False
    generator = torch.Generator(device=device).manual_seed(int(generator_seed))
    with _profile_scope("flux_clean.prepare_prompt_and_condition", profile_annotations):
        (
            prompt_embeds,
            text_ids,
            condition_image_latents,
            condition_image_ids,
            low_condition_image_latents,
            low_condition_image_ids,
        ) = _prepare_prompt_and_condition(
            pipe,
            prompt=prompt,
            full_image=full_image,
            generator=generator,
            device=device,
            overlap_preparation=overlap_preparation,
            low_image=low_res_ref_image,
            max_sequence_length=max_sequence_length,
        )

    dtype = prompt_embeds.dtype
    _mark("prepare_prompt_and_condition")
    num_channels_latents = pipe.transformer.config.in_channels // 4
    low_latents, low_latent_ids = pipe.prepare_latents(
        batch_size=1,
        num_latents_channels=num_channels_latents,
        height=low_height,
        width=low_width,
        dtype=dtype,
        device=device,
        generator=generator,
    )

    full_grid_height = full_height // (pipe.vae_scale_factor * 2)
    full_grid_width = full_width // (pipe.vae_scale_factor * 2)
    full_latent_ids_key = (1, full_grid_height, full_grid_width, str(device))
    latent_ids_cache = getattr(pipe, "_latent_ids_cache", None)
    if latent_ids_cache is not None and full_latent_ids_key in latent_ids_cache:
        full_latent_ids = latent_ids_cache[full_latent_ids_key]
    else:
        empty_full_latents = torch.empty(
            1,
            num_channels_latents * 4,
            full_grid_height,
            full_grid_width,
            device=device,
            dtype=dtype,
        )
        full_latent_ids = pipe._prepare_latent_ids(empty_full_latents).to(device)
        if latent_ids_cache is not None and getattr(pipe, "_cache_image_latent_ids", False):
            latent_ids_cache[full_latent_ids_key] = full_latent_ids
    full_seq_len = full_grid_height * full_grid_width
    timesteps, actual_steps = pipe._get_timesteps_cached(
        full_seq_len, num_inference_steps, device
    )
    if actual_steps != num_inference_steps:
        raise RuntimeError(
            f"scheduler returned {actual_steps} steps, expected {num_inference_steps}"
        )
    pipe._num_timesteps = len(timesteps)
    pipe.scheduler.set_begin_index(0)
    pipe.scheduler._step_index = None
    if getattr(pipe, "_cache_dit_mod", None) is not None:
        pipe._cache_dit_mod.refresh_context(
            pipe.transformer, num_inference_steps=num_inference_steps, verbose=False
        )

    if low_latents.dtype != pipe.transformer.dtype:
        low_latents = low_latents.to(pipe.transformer.dtype)
    condition_image_latents = condition_image_latents.to(pipe.transformer.dtype)
    if low_condition_image_latents is not None:
        low_condition_image_latents = low_condition_image_latents.to(pipe.transformer.dtype)
        step_low_cond_latents = low_condition_image_latents
        step_low_cond_ids = low_condition_image_ids
    else:
        step_low_cond_latents = condition_image_latents
        step_low_cond_ids = condition_image_ids
    pipe._denoiser_request_generation = (
        getattr(pipe, "_denoiser_request_generation", 0) + 1
    )
    pipe._denoiser_static_suffix_key = None
    pipe._denoiser_static_ids_key = None

    last_noise_prediction = None
    last_sample = None
    last_sigma = None
    timestep_scale = float(
        getattr(getattr(pipe.scheduler, "config", None), "num_train_timesteps", 1000)
    )
    reuse_state = getattr(pipe.transformer, "_klein_reuse_state", None)
    kv_cache_low = None
    _mark("setup_before_loop")
    for step_index in range(transition_step):
        with _profile_scope(
            f"flux_clean.denoise_step_{step_index + 1}", profile_annotations
        ):
            if reuse_state is not None:
                if step_index == 0:
                    pipe.transformer._klein_reuse_mode = "record"
                elif step_index == 1 and reuse_state.get("s2_range") is not None:
                    pipe.transformer._klein_reuse_mode = "reuse_s2"
                elif step_index == 2 and reuse_state.get("s3_range") is not None:
                    pipe.transformer._klein_reuse_mode = "reuse_s3"
                else:
                    pipe.transformer._klein_reuse_mode = "full"
            if step_index == transition_step - 1:
                last_sample = low_latents.clone()
                last_sigma = (timesteps[step_index] / timestep_scale).detach()
            pipe._current_timestep = timesteps[step_index]
            if use_kv_cache:
                t_scaled = (timesteps[step_index] / timestep_scale).expand(low_latents.shape[0]).to(low_latents.dtype)
                if step_index == 0:
                    num_ref_low = int(step_low_cond_latents.shape[1])
                    kv_hidden = torch.cat([step_low_cond_latents, low_latents], dim=1)
                    kv_ids = torch.cat([step_low_cond_ids, low_latent_ids], dim=1)
                    noise_prediction, kv_cache_low = pipe.transformer(
                        hidden_states=kv_hidden,
                        timestep=t_scaled,
                        guidance=None,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=kv_ids,
                        joint_attention_kwargs=None,
                        return_dict=False,
                        kv_cache_mode="extract",
                        num_ref_tokens=num_ref_low,
                        ref_fixed_timestep=0.0,
                    )
                else:
                    noise_prediction = pipe.transformer(
                        hidden_states=low_latents,
                        timestep=t_scaled,
                        guidance=None,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=low_latent_ids,
                        joint_attention_kwargs=None,
                        return_dict=False,
                        kv_cache=kv_cache_low,
                        kv_cache_mode="cached",
                    )[0]
            else:
                noise_prediction, _ = _denoise_one(
                    pipe,
                    latents=low_latents,
                    latent_ids=low_latent_ids,
                    image_latents=step_low_cond_latents,
                    image_latent_ids=step_low_cond_ids,
                    prompt_embeds=prompt_embeds,
                    text_ids=text_ids,
                    timestep=timesteps[step_index],
                )
            if step_index == transition_step - 1:
                last_noise_prediction = noise_prediction
            low_latents = pipe.scheduler.step(
                noise_prediction,
                timesteps[step_index],
                low_latents,
                return_dict=False,
            )[0]
            _mark(f"denoise_step_{step_index + 1}")

    transition_sigma = pipe.scheduler.sigmas[transition_step]
    transition_stats: dict[str, Any] = {
        "transition_step": transition_step,
        "low_resolution": [low_height, low_width],
        "full_resolution": [full_height, full_width],
        "low_tokens": int(low_latents.shape[1]),
        "full_tokens": full_seq_len,
        "transition_sigma": transition_sigma.detach(),
    }

    scheduler_state_before = _snapshot_scheduler_state(pipe.scheduler)
    transition_timestep = timesteps[transition_step]
    with _profile_scope(
        f"flux_clean.transition_{mode}", profile_annotations
    ):
        if mode == "dct_rewind":
            low_spatial = _unpack(
                pipe,
                low_latents,
                low_latent_ids,
                low_height // (pipe.vae_scale_factor * 2),
                low_width // (pipe.vae_scale_factor * 2),
            )
            full_spatial, effective_sigma = dct_upsample_2x(
                low_spatial,
                transition_sigma,
                int(generator_seed) + 10_000,
                rewind=True,
            )
            timesteps, transition_timestep = _patch_scheduler_transition(
                pipe.scheduler, timesteps, transition_step, effective_sigma
            )
            low_latents = _pack(pipe, full_spatial)
            transition_stats["effective_sigma"] = float(effective_sigma.detach().cpu())
            transition_stats["correction"] = "sglang_dct_rewind"
        else:
            if last_noise_prediction is None or last_sample is None or last_sigma is None:
                raise RuntimeError(
                    "SelfLift transition is missing the final low-resolution pre-step state"
                )
            full_condition_seed = torch.Generator(device=device).manual_seed(
                int(generator_seed) + 10_000
            )
            low_latent_h = low_height // (pipe.vae_scale_factor * 2)
            low_latent_w = low_width // (pipe.vae_scale_factor * 2)
            low_latents, correction_stats, effective_sigma = _selflift_zero_transition(
                pipe,
                clean_sample=last_sample,
                low_latent_ids=low_latent_ids,
                low_height=low_latent_h,
                low_width=low_latent_w,
                full_height=full_height,
                full_width=full_width,
                low_noise_prediction=last_noise_prediction,
                clean_sigma=last_sigma,
                transition_sigma=transition_sigma,
                generator=full_condition_seed,
                rho=rho,
                w_min=w_min,
                w_max=w_max,
                noise_shift=noise_shift,
                allow_taef2_selflift=allow_taef2_selflift,
            )
            transition_stats.update(correction_stats)
            transition_stats["correction"] = "selflift_zero"
            if allow_taef2_selflift:
                transition_stats["vae_contract"] = "taef2_approximation"
            timesteps, transition_timestep = _patch_scheduler_transition(
                pipe.scheduler, timesteps, transition_step, effective_sigma
            )

    # The reference image conditioning is encoded once at the requested output
    # resolution and reused at both progressive resolutions, matching SGLang's
    # ImageVAEEncodingStage placement before denoising.
    pipe._denoiser_request_generation += 1
    pipe._denoiser_static_suffix_key = None
    pipe._denoiser_static_ids_key = None
    pipe._current_timestep = transition_timestep
    _mark("transition_selflift")
    if reuse_state is not None:
        pipe.transformer._klein_reuse_mode = "full"
    try:
        with _profile_scope(
            f"flux_clean.denoise_step_{transition_step + 1}", profile_annotations
        ):
            noise_prediction, _ = _denoise_one(
                pipe,
                latents=low_latents,
                latent_ids=full_latent_ids,
                image_latents=condition_image_latents,
                image_latent_ids=condition_image_ids,
                prompt_embeds=prompt_embeds,
                text_ids=text_ids,
                timestep=transition_timestep,
            )
            full_latents = pipe.scheduler.step(
                noise_prediction,
                transition_timestep,
                low_latents,
                return_dict=False,
            )[0]
    finally:
        _restore_scheduler_state(pipe.scheduler, scheduler_state_before)
        pipe._current_timestep = None
    _mark("denoise_step_4")

    final_vae_latents = _to_vae_latents(
        pipe,
        full_latents,
        full_latent_ids,
        full_grid_height,
        full_grid_width,
    )
    with _profile_scope("flux_clean.final_vae_decode", profile_annotations):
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
        for (l0, e0), (l1, e1) in zip(_t_events[:-1], _t_events[1:]):
            stage_timings[l1] = round(float(e0.elapsed_time(e1)), 3)
        stage_timings["total"] = round(float(_t_events[0][1].elapsed_time(_t_events[-1][1])), 3)
    for key, value in list(transition_stats.items()):
        if isinstance(value, torch.Tensor):
            transition_stats[key] = float(value.item())
    return image, {
        "mode": mode,
        "num_inference_steps": num_inference_steps,
        "denoiser_forwards": num_inference_steps,
        "preparation_overlap": overlap_preparation,
        "transition": transition_stats,
    }
