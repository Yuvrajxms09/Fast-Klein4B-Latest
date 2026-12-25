"""Logical 6-config multi-step block-skipping Pareto sweep (60.5ms -> 46.8ms) on RTX-PRO-6000.

All 6 configs build on the validated full-res 4-step eager foundation:
- 576x384, seq=256, compile_graphs=False, SageAttention2, static NVFP4 scales,
  fused single/double AdaLN+SwiGLU-NVFP4, chained gated_residual_adaln, fused Qwen3 RMSNorm-NVFP4.
- Step 1: 100% full (records Step-1 centered single-block delta for Step 2).
- Step 2: All 5 double blocks 100% full; skips centered s2_skip/20 single blocks; records Step-2
  double [1,5) + single [0,20) deltas for Step 3 (and centered s4_skip/20 single delta for Step 4).
- Step 3: Reuses Step-2 deltas (d=[1,5), s=[0,20) -> ~1.35ms).
- Step 4: All 5 double blocks 100% full; skips centered s4_skip/20 single blocks (reusing Step-2 delta).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from types import MethodType
from typing import Any

import modal

if Path("/root/klein4B").is_dir() and "/root/klein4B" not in sys.path:
    sys.path.insert(0, "/root/klein4B")

from fullres_eager_benchmark import (
    EVAL_SUITE,
    _slug,
    image as FULLRES_IMAGE,
)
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

SWEEP6_APP = modal.App("klein4b-6config-logical-skip-sweep")

CONFIGS: tuple[tuple[str, int, int], ...] = (
    ("c1_s2_6_s4_0", 6, 0),      # ~60.5 ms: 30% S2, 0% S4 (Step 4 untouched)
    ("c2_s2_8_s4_2", 8, 2),      # ~57.8 ms: 40% S2, 10% S4 (flipped ratio)
    ("c3_s2_4_s4_6", 4, 6),      # ~57.8 ms: 20% S2, 30% S4 (direct A/B vs c2)
    ("c4_s2_10_s4_4", 10, 4),    # ~55.0 ms: 50% S2, 20% S4
    ("c5_s2_12_s4_8", 12, 8),    # ~50.9 ms: 60% S2, 40% S4
    ("c6_s2_14_s4_12", 14, 12),  # ~46.8 ms: 70% S2, 60% S4
)


def _install_multistep_reuse(transformer: Any, *, s2_skip: int, s4_skip: int) -> dict[str, Any]:
    import torch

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
    s3_d_rng = (1, n_d)      # double blocks [1, 5) reused on Step 3
    s3_s_rng = (0, n_s)      # single blocks [0, 20) reused on Step 3

    state: dict[str, Any] = {
        "s2_rng": s2_rng,
        "s4_rng": s4_rng,
        "s3_d_rng": s3_d_rng,
        "s3_s_rng": s3_s_rng,
        "h_in_s1": None,
        "delta_s1_for_s2": None,
        "dbl_enc_in": None,
        "dbl_img_in": None,
        "delta_dbl_enc": None,
        "delta_dbl_img": None,
        "h_in_s2_full": None,
        "delta_s2_for_s3": None,
        "h_in_s2_sub": None,
        "delta_s2_for_s4": None,
    }
    transformer._klein_reuse_state = state
    transformer._klein_reuse_mode = "step1"

    def _buf(key: str, ref: torch.Tensor) -> torch.Tensor:
        b = state[key]
        if b is None or b.shape != ref.shape or b.dtype != ref.dtype or b.device != ref.device:
            b = torch.empty_like(ref)
            state[key] = b
        return b

    # Patch double blocks [1..4] for Step-2 record -> Step-3 reuse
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
                            encoder_hidden_states + state["delta_dbl_enc"],
                            hidden_states + state["delta_dbl_img"],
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

    # Patch all 20 single blocks
    for idx, blk in enumerate(single_blocks):
        orig_fwd = blk.forward

        def _make_s(b_idx: int, inner):
            def _fwd(self_blk, hidden_states, encoder_hidden_states, temb_mod,
                     image_rotary_emb=None, joint_attention_kwargs=None,
                     split_hidden_states=False, text_seq_len=None):
                mode = transformer._klein_reuse_mode

                # Flush any pending chained residual before reuse/record boundaries
                if mode == "step3":
                    if b_idx == s3_s_rng[0]:
                        return hidden_states + state["delta_s2_for_s3"]
                    return hidden_states

                if mode == "step2":
                    if b_idx == s3_s_rng[0]:
                        state["h_in_s2_full"] = hidden_states
                    if s4_rng is not None and b_idx == s4_rng[0]:
                        state["h_in_s2_sub"] = hidden_states
                    if s2_rng is not None and s2_rng[0] <= b_idx < s2_rng[1]:
                        out = (hidden_states + state["delta_s1_for_s2"]) if b_idx == s2_rng[0] else hidden_states
                        if s4_rng is not None and b_idx == s4_rng[1] - 1:
                            _buf("delta_s2_for_s4", out).copy_(out - state["h_in_s2_sub"])
                        if b_idx == s3_s_rng[1] - 1:
                            _buf("delta_s2_for_s3", out).copy_(out - state["h_in_s2_full"])
                        return out

                if mode == "step4" and s4_rng is not None and s4_rng[0] <= b_idx < s4_rng[1]:
                    if b_idx == s4_rng[0]:
                        return hidden_states + state["delta_s2_for_s4"]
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


def _run_4step_multistep(pipe: Any, *, prompt: str, full_image: Any, stage_timings: dict | None = None):
    import torch
    from PIL import Image
    from progressive_klein import _decode, _denoise_one, _prepare_prompt_and_condition, _to_vae_latents

    height, width = 384, 576
    device = pipe._execution_device
    _ev = []
    def _mark(lbl: str):
        if stage_timings is not None:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            _ev.append((lbl, e))

    with torch.no_grad():
        _mark("start")
        pipe._guidance_scale = 1.0
        pipe._attention_kwargs = None
        pipe._current_timestep = None
        pipe._interrupt = False
        gen = torch.Generator(device=device).manual_seed(0)
        prompt_embeds, text_ids, cond_lat, cond_ids, _, _ = _prepare_prompt_and_condition(
            pipe, prompt=prompt, full_image=full_image, generator=gen, device=device,
            overlap_preparation=True, low_image=None, max_sequence_length=256,
        )
        _mark("prepare")
        latents, latent_ids = pipe.prepare_latents(
            batch_size=1, num_latents_channels=pipe.transformer.config.in_channels // 4,
            height=height, width=width, dtype=prompt_embeds.dtype, device=device, generator=gen,
        )
        gh, gw = height // (pipe.vae_scale_factor * 2), width // (pipe.vae_scale_factor * 2)
        timesteps, _ = pipe._get_timesteps_cached(gh * gw, 4, device)
        pipe._num_timesteps = 4
        pipe.scheduler.set_begin_index(0)
        pipe.scheduler._step_index = 0
        if latents.dtype != pipe.transformer.dtype:
            latents = latents.to(pipe.transformer.dtype)
        cond_lat = cond_lat.to(pipe.transformer.dtype)
        pipe._denoiser_request_generation = getattr(pipe, "_denoiser_request_generation", 0) + 1
        pipe._denoiser_static_suffix_key = None
        pipe._denoiser_static_ids_key = None

        modes = ("step1", "step2", "step3", "step4")
        for s_idx in range(4):
            pipe.transformer._klein_reuse_mode = modes[s_idx]
            pipe._current_timestep = timesteps[s_idx]
            noise_pred, _ = _denoise_one(
                pipe, latents=latents, latent_ids=latent_ids,
                image_latents=cond_lat, image_latent_ids=cond_ids,
                prompt_embeds=prompt_embeds, text_ids=text_ids, timestep=timesteps[s_idx],
            )
            latents = pipe.scheduler.step(noise_pred, timesteps[s_idx], latents, return_dict=False)[0]
            _mark(f"step_{s_idx + 1}")

        pipe._current_timestep = None
        vae_lat = _to_vae_latents(pipe, latents, latent_ids, gh, gw)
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
    return img, {}


@SWEEP6_APP.function(
    image=FULLRES_IMAGE,
    gpu="RTX-PRO-6000",
    timeout=45 * 60,
    volumes={VOLUME_MOUNT: MODEL_VOLUME},
    secrets=[HF_SECRET],
)
def run_one_config(cfg: tuple[str, int, int]) -> dict:
    import torch
    from PIL import Image

    tag, s2_skip, s4_skip = cfg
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
        install_taef2_eager_cudagraph,
        install_transformer_eager_cudagraph,
        patch_qwen_text_encoder_for_speed,
        prepare_transformer_for_speed,
    )
    from taef2_vae import replace_pipeline_vae_with_taef2

    dtype = torch.bfloat16
    model_dir = "/mnt/flux2-klein-4b-assets/flux2-klein-4b"
    _, text_encoder, _ = _load_prequantized_components(
        repo_id=PREQUANTIZED_REPO_ID, revision=PREQUANTIZED_REVISION,
        dtype=dtype, token=os.environ.get("HF_TOKEN"), load_transformer=False,
    )
    transformer = _load_runtime_quantized_transformer(
        model_dir=model_dir, dtype=dtype, local_files_only=True, fuse_qkv_before_quantization=True,
    )
    pipe = Flux2KleinPipeline.from_pretrained(
        model_dir, transformer=transformer, text_encoder=text_encoder,
        torch_dtype=dtype, local_files_only=True,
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

    # Use same resize as baseline_s256 so PSNRs across all 4 images are 100% apples-to-apples
    prepared_images: dict[str, torch.Tensor] = {}
    for img_key, img_path, _ in EVAL_SUITE:
        pil_img = Image.open(img_path).convert("RGB").resize((576, 384))
        prep = pipe.image_processor.preprocess(pil_img, height=384, width=576, resize_mode="crop")
        if prep.device.type == "cpu" and not prep.is_pinned():
            prep = prep.pin_memory()
        prepared_images[img_key] = prep

    fuse_qwen3_qkv_and_gate_up(pipe.text_encoder.model)
    _build_sm120_nvfp4_extension()

    def _cal_tf():
        for k, p in (("blue_car", "make the blue car black"), ("portrait", "make him wear black sunglasses")):
            pipe._prompt_cache.clear()
            _run_4step_multistep(pipe, prompt=p, full_image=prepared_images[k])

    raw_tf, _ = calibrate_torchao_nvfp4_activation_scales(pipe.transformer, _cal_tf)
    static_scales = {k: v * 1.05 for k, v in raw_tf.items()}

    def _cal_qwen():
        for p in ("make the blue car black", "put the blue car in a night scene", "change the color of the bird to pink", "make him wear black sunglasses"):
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
        pipe, backend="native", fuse_qkv=False, direct_nvfp4_dispatch=True,
        fused_qkv_packing=True, nvfp4_gemm_backend="cutlass-sm120",
        static_activation_scales=static_scales, max_sequence_length=256, low_res_ref_for_low_steps=False,
    )
    install_fused_double_block_adaln(pipe.transformer)
    from cuda_kernels.triton_qkv import SAGE_ATTENTION_BACKEND
    for blk in (*pipe.transformer.transformer_blocks, *pipe.transformer.single_transformer_blocks):
        blk.attn.processor._attention_backend = SAGE_ATTENTION_BACKEND
    patch_qwen_text_encoder_for_speed(
        pipe.text_encoder.model, gemm_backend="cutlass-sm120", validate=True,
        sequence_length=256, static_activation_scales=qwen_scales,
    )
    install_fused_qwen_rmsnorm_nvfp4(pipe.text_encoder.model, validate=True)

    # Note: disable chained single-block deferral during multi-step boundary recording
    # (our _install_multistep_reuse wraps single blocks cleanly with mode="step1".."step4")
    _install_multistep_reuse(pipe.transformer, s2_skip=s2_skip, s4_skip=s4_skip)
    install_qwen_eager_cudagraph(pipe.text_encoder)
    install_transformer_eager_cudagraph(pipe.transformer)
    install_taef2_eager_cudagraph(pipe.vae)

    for w in range(3):
        pipe._prompt_cache.clear()
        _run_4step_multistep(pipe, prompt=f"warmup {w}", full_image=prepared_images["blue_car"])

    out_dir = Path("/mnt/flux2-klein-4b-assets/bench_outputs_sweep6") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    wall_ms: list[float] = []
    saved = []
    idx = 0
    for img_key, _, prompts in EVAL_SUITE:
        for p in prompts:
            idx += 1
            pipe._prompt_cache.clear()
            img, _, w_ms, _ = _timed_call(torch, lambda k=img_key, pr=p: _run_4step_multistep(pipe, prompt=pr, full_image=prepared_images[k]))
            wall_ms.append(w_ms)
            saved.append((f"{idx:02d}_{img_key}_{_slug(p)}.png", img))
            print(f"[{tag}] [{idx:02d}/08] {w_ms:.2f} ms | {p}")

    stage: dict[str, float] = {}
    pipe._prompt_cache.clear()
    _run_4step_multistep(pipe, prompt="make the blue car black", full_image=prepared_images["blue_car"], stage_timings=stage)
    for fn, im in saved:
        im.save(out_dir / fn)
    res = {"tag": tag, "s2_skip": s2_skip, "s4_skip": s4_skip, "wall_summary_ms": _summary(wall_ms), "stage_ms": stage}
    (out_dir / "benchmark.json").write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    MODEL_VOLUME.commit()
    print(f"SWEEP6_DONE [{tag}] mean={res['wall_summary_ms']['mean']:.2f}ms median={res['wall_summary_ms']['median']:.2f}ms stage={json.dumps(stage, sort_keys=True)}")
    return res


@SWEEP6_APP.local_entrypoint()
def main() -> None:
    results = list(run_one_config.map(CONFIGS))
    for r in results:
        s = r["wall_summary_ms"]
        print(f"FINAL [{r['tag']:15s}] s2={r['s2_skip']:2d} s4={r['s4_skip']:2d} | mean={s['mean']:.2f}ms median={s['median']:.2f}ms min={s['min']:.2f}ms")
