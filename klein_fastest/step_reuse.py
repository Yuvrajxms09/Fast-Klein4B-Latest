"""Modal-free runtime helpers, model loaders, and Step-3 reuse for Klein Fastest (~65 ms)."""

from __future__ import annotations

import json
from pathlib import Path
from types import MethodType
from typing import Any

import torch


def _unpack(pipe: Any, packed: torch.Tensor, ids: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return pipe._unpack_latents_with_ids(packed, ids, height, width)


def _to_vae_latents(
    pipe: Any, packed: torch.Tensor, ids: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    spatial = _unpack(pipe, packed, ids, height, width)
    mean, std = pipe._get_vae_bn_constants(spatial)
    return pipe._unpatchify_latents(spatial * std + mean)


def _decode(pipe: Any, vae_latents: torch.Tensor) -> torch.Tensor:
    vae_dtype = getattr(pipe.vae, "dtype", vae_latents.dtype)
    vae_latents = vae_latents.to(dtype=vae_dtype)
    decoder = getattr(pipe, "_vae_decode_fn", None)
    if decoder is not None:
        return decoder(vae_latents)
    return pipe.vae.decode(vae_latents, return_dict=False)[0]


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
    layout_tag: tuple[int, int, int, int] | None = None,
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
        rotary_embeddings=pipe._get_rotary_embeddings_cached(
            combined_ids, text_ids, cache_tag=layout_tag
        ),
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


def _require_nvfp4_linears(module, *, expected: int, component: str) -> int:
    import torchao.prototype.mx_formats  # noqa: F401
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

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


def _load_runtime_quantized_transformer(
    *, model_dir: str, dtype, local_files_only: bool, fuse_qkv_before_quantization: bool
):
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

    transformer._klein_prequant_qkv_fusion_report = {
        "requested": True,
        "enabled": True,
        "fused_double_blocks": len(fused_modules),
        "nvfp4_linear_modules": count,
        "inactive_bf16_fallback_projections": len(inactive_projection_ids),
        "expected_nvfp4_gemms_per_step": count,
    }
    return transformer


def _install_multistep_reuse(transformer: Any, *, s2_skip: int, s4_skip: int) -> dict[str, Any]:
    single_blocks = list(transformer.single_transformer_blocks)
    double_blocks = list(transformer.transformer_blocks)
    n_s = len(single_blocks)
    n_d = len(double_blocks)

    def _centered(total: int, skip: int) -> tuple[int, int] | None:
        if skip <= 0:
            return None
        start = (total - skip) // 2
        return (start, start + skip)

    s2_rng = _centered(n_s, s2_skip)
    s4_rng = _centered(n_s, s4_skip)
    s3_d_rng = (1, n_d)
    s3_s_rng = (0, n_s)

    state: dict[str, Any] = {
        "s2_rng": s2_rng,
        "s4_rng": s4_rng,
        "s3_d_rng": s3_d_rng,
        "s3_s_rng": s3_s_rng,
        "h_in_s1": None,
        "dbl_enc_in": None,
        "dbl_img_in": None,
        "h_in_s2_full": None,
        "h_in_s2_sub": None,
        # Shape-keyed persistent delta buffers so switching across multi-aspect
        # buckets NEVER frees or overwrites a buffer owned by another CUDA graph.
        "buffers": {},
    }
    transformer._klein_reuse_state = state
    transformer._klein_reuse_mode = "step1"

    def _buf(key: str, ref: torch.Tensor) -> torch.Tensor:
        bkey = (key, tuple(ref.shape), ref.dtype, ref.device)
        b = state["buffers"].get(bkey)
        if b is None:
            b = torch.empty_like(ref)
            state["buffers"][bkey] = b
        return b

    for idx in range(s3_d_rng[0], s3_d_rng[1]):
        blk = double_blocks[idx]
        orig_fwd = blk.forward

        def _make_d(b_idx: int, inner):
            def _fwd(self_blk, hidden_states, encoder_hidden_states, temb_mod_img, temb_mod_txt,
                     image_rotary_emb=None, joint_attention_kwargs=None):
                mode = transformer._klein_reuse_mode
                if mode == "step3":
                    if b_idx == s3_d_rng[0]:
                        return (
                            encoder_hidden_states + _buf("delta_dbl_enc", encoder_hidden_states),
                            hidden_states + _buf("delta_dbl_img", hidden_states),
                        )
                    return encoder_hidden_states, hidden_states
                if mode == "step2" and b_idx == s3_d_rng[0]:
                    state["dbl_enc_in"] = encoder_hidden_states
                    state["dbl_img_in"] = hidden_states
                enc_out, img_out = inner(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb_mod_img=temb_mod_img,
                    temb_mod_txt=temb_mod_txt,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=joint_attention_kwargs,
                )
                if mode == "step2" and b_idx == s3_d_rng[1] - 1:
                    _buf("delta_dbl_enc", enc_out).copy_(enc_out - state["dbl_enc_in"])
                    _buf("delta_dbl_img", img_out).copy_(img_out - state["dbl_img_in"])
                return enc_out, img_out
            return _fwd

        blk.forward = MethodType(_make_d(idx, orig_fwd), blk)

    for idx, blk in enumerate(single_blocks):
        orig_fwd = blk.forward

        def _make_s(b_idx: int, inner):
            def _fwd(self_blk, hidden_states, encoder_hidden_states, temb_mod,
                     image_rotary_emb=None, joint_attention_kwargs=None,
                     split_hidden_states=False, text_seq_len=None):
                mode = transformer._klein_reuse_mode

                if mode == "step3":
                    if b_idx == s3_s_rng[0]:
                        return hidden_states + _buf("delta_s2_for_s3", hidden_states)
                    return hidden_states

                if mode == "step2":
                    if b_idx == s3_s_rng[0]:
                        state["h_in_s2_full"] = hidden_states
                    if s4_rng is not None and b_idx == s4_rng[0]:
                        state["h_in_s2_sub"] = hidden_states
                    if s2_rng is not None and s2_rng[0] <= b_idx < s2_rng[1]:
                        out = (
                            (hidden_states + _buf("delta_s1_for_s2", hidden_states))
                            if b_idx == s2_rng[0]
                            else hidden_states
                        )
                        if s4_rng is not None and b_idx == s4_rng[1] - 1:
                            _buf("delta_s2_for_s4", out).copy_(out - state["h_in_s2_sub"])
                        if b_idx == s3_s_rng[1] - 1:
                            _buf("delta_s2_for_s3", out).copy_(out - state["h_in_s2_full"])
                        return out

                if mode == "step4" and s4_rng is not None and s4_rng[0] <= b_idx < s4_rng[1]:
                    if b_idx == s4_rng[0]:
                        return hidden_states + _buf("delta_s2_for_s4", hidden_states)
                    return hidden_states

                if mode == "step1" and s2_rng is not None and b_idx == s2_rng[0]:
                    state["h_in_s1"] = hidden_states

                out = inner(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb_mod=temb_mod,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=joint_attention_kwargs,
                    split_hidden_states=split_hidden_states,
                    text_seq_len=text_seq_len,
                )

                if mode == "step1" and s2_rng is not None and b_idx == s2_rng[1] - 1:
                    _buf("delta_s1_for_s2", out).copy_(out - state["h_in_s1"])
                if mode == "step2":
                    if s4_rng is not None and b_idx == s4_rng[1] - 1:
                        _buf("delta_s2_for_s4", out).copy_(out - state["h_in_s2_sub"])
                    if b_idx == s3_s_rng[1] - 1:
                        _buf("delta_s2_for_s3", out).copy_(out - state["h_in_s2_full"])
                return out
            return _fwd

        blk.forward = MethodType(_make_s(idx, orig_fwd), blk)

    return {"s2_rng": s2_rng, "s4_rng": s4_rng, "s3_d_rng": s3_d_rng, "s3_s_rng": s3_s_rng}


def _run_4step_multistep(
    pipe: Any,
    *,
    prompt: str,
    full_image: Any,
    output_height: int | None = None,
    output_width: int | None = None,
    seed: int = 0,
    stage_timings: dict | None = None,
    trace_info: dict | None = None,
):
    from PIL import Image

    ref_h, ref_w = int(full_image.shape[-2]), int(full_image.shape[-1])
    height = ref_h if output_height is None else int(output_height)
    width = ref_w if output_width is None else int(output_width)
    stride = pipe.vae_scale_factor * 2
    if ref_h % stride != 0 or ref_w % stride != 0:
        raise ValueError(f"Reference image shape {(ref_h, ref_w)} must be divisible by {stride}")
    if height % stride != 0 or width % stride != 0:
        raise ValueError(f"Output shape {(height, width)} must be divisible by {stride}")

    gh_out, gw_out = height // stride, width // stride
    gh_ref, gw_ref = ref_h // stride, ref_w // stride
    layout_tag = (gh_out, gw_out, gh_ref, gw_ref)

    device = pipe._execution_device
    _ev = []

    def _mark(lbl: str):
        if stage_timings is not None:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            _ev.append((lbl, e))

    cg_stats = getattr(pipe.transformer, "_klein_cudagraph_stats", None)
    cg_before = dict(cg_stats) if isinstance(cg_stats, dict) else None

    with torch.no_grad():
        _mark("start")
        pipe._guidance_scale = 1.0
        pipe._attention_kwargs = None
        pipe._current_timestep = None
        pipe._interrupt = False
        gen = torch.Generator(device=device).manual_seed(seed)
        prompt_embeds, text_ids, cond_lat, cond_ids, _, _ = _prepare_prompt_and_condition(
            pipe, prompt=prompt, full_image=full_image, generator=gen, device=device,
            overlap_preparation=True, low_image=None, max_sequence_length=256,
        )
        _mark("prepare")
        latents, latent_ids = pipe.prepare_latents(
            batch_size=1, num_latents_channels=pipe.transformer.config.in_channels // 4,
            height=height, width=width, dtype=prompt_embeds.dtype, device=device, generator=gen,
        )
        timesteps, _ = pipe._get_timesteps_cached(gh_out * gw_out, 4, device)
        pipe._num_timesteps = 4
        pipe.scheduler.set_begin_index(0)
        pipe.scheduler._step_index = 0
        if latents.dtype != pipe.transformer.dtype:
            latents = latents.to(pipe.transformer.dtype)
        cond_lat = cond_lat.to(pipe.transformer.dtype)
        pipe._denoiser_request_generation = getattr(pipe, "_denoiser_request_generation", 0) + 1
        pipe._denoiser_static_suffix_key = None
        pipe._denoiser_static_ids_key = None
        pipe.transformer._klein_layout_tag = layout_tag

        modes = ("step1", "step2", "step3", "step4")
        for s_idx in range(4):
            pipe.transformer._klein_reuse_mode = modes[s_idx]
            pipe._current_timestep = timesteps[s_idx]
            noise_pred, _ = _denoise_one(
                pipe, latents=latents, latent_ids=latent_ids,
                image_latents=cond_lat, image_latent_ids=cond_ids,
                prompt_embeds=prompt_embeds, text_ids=text_ids, timestep=timesteps[s_idx],
                layout_tag=layout_tag,
            )
            latents = pipe.scheduler.step(noise_pred, timesteps[s_idx], latents, return_dict=False)[0]
            _mark(f"step_{s_idx + 1}")

        pipe._current_timestep = None
        vae_lat = _to_vae_latents(pipe, latents, latent_ids, gh_out, gw_out)
        decoded = _decode(pipe, vae_lat)
        u8 = (
            decoded.float().mul_(0.5).add_(0.5).clamp_(0.0, 1.0).mul_(255.0).round_()
            .to(torch.uint8)[0].permute(1, 2, 0).contiguous().cpu().numpy()
        )
        img = Image.fromarray(u8)
        _mark("decode")

    if stage_timings is not None and len(_ev) >= 2:
        torch.cuda.synchronize()
        for (_, e0), (l1, e1) in zip(_ev[:-1], _ev[1:]):
            stage_timings[l1] = round(float(e0.elapsed_time(e1)), 3)
        stage_timings["total"] = round(float(_ev[0][1].elapsed_time(_ev[-1][1])), 3)

    if trace_info is not None:
        trace_info.update(
            {
                "ref_hw": [ref_h, ref_w],
                "out_hw": [height, width],
                "actual_pil_wh": list(img.size),
                "layout_tag": list(layout_tag),
                "ref_tokens": int(cond_lat.shape[1]),
                "out_tokens": int(latents.shape[1]),
                "total_image_tokens": int(cond_lat.shape[1] + latents.shape[1]),
                "rope_cache_entries": len(getattr(pipe, "_rotary_embeddings_cache", {})),
            }
        )
        if cg_before is not None and isinstance(cg_stats, dict):
            trace_info["cudagraph_delta"] = {
                "captures": int(cg_stats["captures"]) - int(cg_before["captures"]),
                "replays": int(cg_stats["replays"]) - int(cg_before["replays"]),
                "layout_switches": int(cg_stats["layout_switches"]) - int(cg_before["layout_switches"]),
                "total_graphs_cached": len(getattr(pipe.transformer, "_klein_cudagraph_cache", {})),
            }
    return img, {}
