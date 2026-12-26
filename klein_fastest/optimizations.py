"""
Pipeline optimizations for FLUX.2 Klein 4B: cache-dit, attention backend, transformer compile.

- enable_cache_dit(pipe): DBCache on transformer (defaults match flux-stream-editor).
- apply_attention_backend(pipe, backend): Set transformer attention backend (works without cache-dit/compile).
- apply_transformer_compile(pipe, ...): torch.compile the transformer (works without cache-dit; if cache-dit
  is enabled, set_compile_configs() is called first).

All three are independent; use any subset. Biggest inference speedups: TAEF2 (VAE) > cache-dit > attention
backend > transformer compile (after warmup).
"""

from __future__ import annotations

import json
import logging
import statistics
import torch
from collections import Counter
from types import MethodType
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from PIL import Image

try:
    from einops import rearrange
except Exception:  # pragma: no cover - optional dependency in some envs
    rearrange = None


logger = logging.getLogger(__name__)


class _FixedKleinDenoiseLoop(torch.nn.Module):
    """Static four-step Klein denoiser suitable for one torch.compile/CUDA graph."""

    def __init__(self, transformer: torch.nn.Module, num_inference_steps: int):
        super().__init__()
        self.transformer = transformer
        self.num_inference_steps = int(num_inference_steps)

    def forward(
        self,
        latents: torch.Tensor,
        image_latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
        latent_image_ids: torch.Tensor,
        timesteps: torch.Tensor,
        scheduler_dts: torch.Tensor,
        rotary_embeddings: tuple[Any, ...],
    ) -> torch.Tensor:
        latent_length = latents.shape[1]
        for step in range(self.num_inference_steps):
            latent_model_input = torch.cat((latents, image_latents), dim=1)
            timestep = timesteps[step].expand(latents.shape[0]).to(latents.dtype)
            noise_pred = self.transformer(
                hidden_states=latent_model_input,
                timestep=timestep / 1000,
                guidance=None,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_image_ids,
                joint_attention_kwargs=None,
                rotary_embeddings=rotary_embeddings,
                return_dict=False,
            )[0]
            noise_pred = noise_pred[:, :latent_length]
            latents = (latents.to(torch.float32) + scheduler_dts[step] * noise_pred.to(torch.float32)).to(
                noise_pred.dtype
            )
        return latents


def enable_compiled_denoise_loop(
    pipe: Any,
    *,
    num_inference_steps: int = 4,
    mode: str = "max-autotune",
) -> torch.nn.Module:
    """Compile the complete fixed-step denoiser instead of compiling each transformer call separately."""
    if num_inference_steps <= 0:
        raise ValueError("num_inference_steps must be positive")
    if getattr(pipe, "_cache_dit_mod", None) is not None:
        raise ValueError("whole-loop compile and Cache-DiT are separate benchmark tracks")
    loop = _FixedKleinDenoiseLoop(pipe.transformer, num_inference_steps).eval()
    compiled = torch.compile(loop, mode=mode, fullgraph=False, dynamic=False)
    pipe._compiled_denoise_loop = compiled
    pipe._compiled_denoise_loop_steps = int(num_inference_steps)
    logger.info("compiled resident Klein denoise loop steps=%d mode=%s", num_inference_steps, mode)
    return compiled


def latent_token_count_for_resolution(pipe: Any, height: int, width: int) -> int:
    """
    Compute packed latent token length (H*W in packed latent space) used by the denoiser.
    """
    multiple_of = int(pipe.vae_scale_factor) * 2
    h = 2 * (int(height) // multiple_of)
    w = 2 * (int(width) // multiple_of)
    return (h // 2) * (w // 2)


def load_ported_cuda_kernels(module_name: str = "klein_cuda_ext") -> Any:
    """
    Load compiled CUDA kernel extension module and return torch.ops namespace.
    """
    __import__(module_name)
    ns = getattr(torch.ops, "klein_cuda", None)
    if ns is None:
        raise RuntimeError(f"Loaded {module_name} but torch.ops.klein_cuda is unavailable")
    return ns


def apply_flux2_transformer_klein_ops(transformer: Any, *, verbose: bool = False) -> Any:
    """
    Patch an in-memory Flux2 transformer instance to use the local CUDA-backed
    optimization helpers where possible.

    This is intentionally conservative: it only patches block methods when the
    expected Flux2 block attributes exist. It can be called immediately after
    loading the transformer and before torch.compile().
    """
    if rearrange is None:
        raise RuntimeError("einops is required for Flux2 transformer patching")

    ns = getattr(torch.ops, "klein_cuda", None)
    if ns is None:
        try:
            from cuda_kernels import load_compiled_extension

            load_compiled_extension()
            ns = getattr(torch.ops, "klein_cuda", None)
        except Exception as exc:
            raise RuntimeError("torch.ops.klein_cuda is unavailable; load the extension first") from exc
    if ns is None:
        raise RuntimeError("torch.ops.klein_cuda is unavailable; load the extension first")

    def _has_op(name: str) -> bool:
        return hasattr(ns, name)

    # Prefer flash/mem-efficient SDPA globally so the hot path doesn't need a
    # per-call context manager. This keeps the live block wrapper lighter.
    try:
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(False)
    except Exception:
        pass

    def _split_qkv_heads(qkv: torch.Tensor, num_heads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, sequence, _ = qkv.shape
        head_dim = qkv.shape[-1] // (3 * num_heads)
        qkv = qkv.view(batch, sequence, 3, num_heads, head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        if not qkv.is_contiguous():
            qkv = qkv.contiguous()
        return qkv[0], qkv[1], qkv[2]

    def _split_modulation(
        mod: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        parts = mod.chunk(6, dim=-1)
        first = parts[:3]
        second = parts[3:]
        if first[0].ndim == 2:
            first = tuple(t.unsqueeze(1) for t in first)
            second = tuple(t.unsqueeze(1) for t in second)
        return first, second

    def _apply_rope(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            xq.is_cuda
            and xk.is_cuda
            and xq.dtype == torch.float32
            and xk.dtype == torch.float32
            and xq.ndim == 4
            and xq.shape == xk.shape
            and freqs_cis.ndim == 6
            and xq.shape[0] == 1
            and freqs_cis.shape[0] == 1
        ):
            q3 = xq.squeeze(0).permute(1, 0, 2).contiguous()
            k3 = xk.squeeze(0).permute(1, 0, 2).contiguous()
            cos = freqs_cis[0, 0, :, :, 0, 0].contiguous()
            sin = freqs_cis[0, 0, :, :, 1, 0].contiguous()
            q3 = ns.rope_2d_offset_(q3, cos, sin, 0, q3.shape[0])
            k3 = ns.rope_2d_offset_(k3, cos, sin, 0, k3.shape[0])
            return q3.permute(1, 0, 2).unsqueeze(0), k3.permute(1, 0, 2).unsqueeze(0)
        xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
        xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
        xq_out = freqs_cis[..., 0] * xq_[..., 0] + freqs_cis[..., 1] * xq_[..., 1]
        xk_out = freqs_cis[..., 0] * xk_[..., 0] + freqs_cis[..., 1] * xk_[..., 1]
        return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)

    def _get_work_buffer(module: Any, name: str, shape: tuple[int, ...], ref: torch.Tensor) -> torch.Tensor:
        key = f"_klein_{name}"
        buf = getattr(module, key, None)
        if buf is None or tuple(buf.shape) != tuple(shape) or buf.device != ref.device or buf.dtype != ref.dtype:
            buf = torch.empty(shape, device=ref.device, dtype=ref.dtype)
            setattr(module, key, buf)
        return buf

    def _cat_into_buffer(parts: tuple[torch.Tensor, ...], module: Any, name: str, dim: int = -1) -> torch.Tensor:
        out_shape = list(parts[0].shape)
        out_shape[dim] = sum(p.shape[dim] for p in parts)
        out = _get_work_buffer(module, name, tuple(out_shape), parts[0])
        offset = 0
        for part in parts:
            width = part.shape[dim]
            out.narrow(dim, offset, width).copy_(part)
            offset += width
        return out

    def _packed_attention_call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
        if not _has_op("packed_attention_"):
            return None
        if not (q.is_cuda and k.is_cuda and v.is_cuda):
            return None
        if q.dtype != torch.float32 or k.dtype != torch.float32 or v.dtype != torch.float32:
            return None
        if q.shape != k.shape or q.shape != v.shape:
            return None
        if q.ndim == 4 and q.shape[0] == 1:
            q = q.squeeze(0).permute(1, 0, 2).contiguous()
            k = k.squeeze(0).permute(1, 0, 2).contiguous()
            v = v.squeeze(0).permute(1, 0, 2).contiguous()
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            return None
        if q.shape[-1] > 128:
            return None
        return ns.packed_attention_(q, k, v, 1.0 / (q.shape[-1] ** 0.5))

    def _seq_major_from_batched_qkv(qkv: torch.Tensor) -> torch.Tensor:
        if qkv.ndim != 5 or qkv.shape[2] != 3:
            raise ValueError(f"expected [batch, seq, 3, heads, head_dim], got {tuple(qkv.shape)}")
        if qkv.shape[0] != 1:
            raise ValueError(f"packed fused attention only supports batch=1, got {qkv.shape[0]}")
        qkv = qkv.squeeze(0).permute(0, 2, 1, 3)
        if not qkv.is_contiguous():
            qkv = qkv.contiguous()
        return qkv

    def _seq_major_from_bhq(x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected [batch, heads, seq, head_dim], got {tuple(x.shape)}")
        if x.shape[0] != 1:
            raise ValueError(f"packed attention only supports batch=1, got {x.shape[0]}")
        x = x.squeeze(0).permute(1, 0, 2)
        if not x.is_contiguous():
            x = x.contiguous()
        return x

    def _bhq_from_seq_major(x: torch.Tensor, batch: int, seq: int) -> torch.Tensor:
        return x.reshape(batch, seq, x.shape[1], x.shape[2]).contiguous()

    def _flatten_attention_output(x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.reshape(1, x.shape[0], -1)
            return x.contiguous() if not x.is_contiguous() else x
        if x.ndim == 4:
            x = x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)
            return x.contiguous() if not x.is_contiguous() else x
        raise ValueError(f"unexpected attention output rank: {x.ndim}")

    def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        packed = _packed_attention_call(q, k, v)
        if packed is not None:
            return packed
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    def _qk_norm(module: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            q.is_cuda
            and k.is_cuda
            and q.dtype == torch.float32
            and k.dtype == torch.float32
            and q.shape == k.shape
            and q.ndim == 4
        ):
            qn = q.permute(0, 2, 1, 3).reshape(-1, q.shape[1], q.shape[3]).contiguous()
            kn = k.permute(0, 2, 1, 3).reshape(-1, k.shape[1], k.shape[3]).contiguous()
            qw = module.query_norm.scale.to(dtype=torch.float32, copy=False)
            kw = module.key_norm.scale.to(dtype=torch.float32, copy=False)
            qn = ns.qk_rms_norm_(qn, kn, qw, kw)
            q = qn.reshape(q.shape[0], q.shape[2], q.shape[1], q.shape[3]).permute(0, 2, 1, 3)
            k = kn.reshape(k.shape[0], k.shape[2], k.shape[1], k.shape[3]).permute(0, 2, 1, 3)
            if q.dtype != v.dtype:
                q = q.to(v)
            if k.dtype != v.dtype:
                k = k.to(v)
            return q, k
        q = module.query_norm(q)
        k = module.key_norm(k)
        if q.dtype != v.dtype:
            q = q.to(v)
        if k.dtype != v.dtype:
            k = k.to(v)
        return q, k

    def _fused_qkv_rope_qk_norm(
        qkv: torch.Tensor,
        module: Any,
        pe: torch.Tensor,
        seq_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if not hasattr(ns, "fused_qkv_rope_qk_norm_"):
            return None
        if not (
            qkv.is_cuda
            and qkv.dtype in (torch.float32, torch.bfloat16)
            and qkv.ndim == 5
            and qkv.shape[2] == 3
        ):
            return None
        try:
            qw = module.query_norm.scale.to(dtype=torch.float32, copy=False)
            kw = module.key_norm.scale.to(dtype=torch.float32, copy=False)
            qkv3 = _seq_major_from_batched_qkv(qkv)
            q, k, v = ns.fused_qkv_rope_qk_norm_(
                qkv3,
                qw,
                kw,
                pe[0, 0, :, :, 0, 0].contiguous(),
                pe[0, 0, :, :, 1, 0].contiguous(),
                seq_offset,
                qkv3.shape[0],
            )
            # The CUDA op works in sequence-major storage; expose the same
            # [B, H, L, D] contract as Diffusers' attention fallback so BF16
            # continues through exact SDPA instead of the FP32-only custom op.
            return (
                q.unsqueeze(0).permute(0, 2, 1, 3),
                k.unsqueeze(0).permute(0, 2, 1, 3),
                v.unsqueeze(0).permute(0, 2, 1, 3),
            )
        except Exception as exc:
            if not getattr(transformer, "_klein_qkv_fallback_logged", False):
                logger.warning("fused QKV norm/RoPE op fell back to PyTorch attention path: %s", exc)
                setattr(transformer, "_klein_qkv_fallback_logged", True)
            return None

    def _fused_qkv_attention(
        qkv: torch.Tensor,
        module: Any,
        pe: torch.Tensor,
        seq_offset: int = 0,
    ) -> torch.Tensor | None:
        if not hasattr(ns, "fused_qkv_attention_"):
            return None
        if not (qkv.is_cuda and qkv.dtype == torch.float32 and qkv.ndim == 5 and qkv.shape[2] == 3):
            return None
        if qkv.shape[0] != 1:
            return None
        try:
            qw = module.query_norm.scale.to(dtype=torch.float32, copy=False)
            kw = module.key_norm.scale.to(dtype=torch.float32, copy=False)
            qkv3 = _seq_major_from_batched_qkv(qkv)
            return ns.fused_qkv_attention_(
                qkv3,
                qw,
                kw,
                pe[0, 0, :, :, 0, 0].contiguous(),
                pe[0, 0, :, :, 1, 0].contiguous(),
                seq_offset,
                qkv3.shape[0],
                1.0 / (qkv3.shape[-1] ** 0.5),
            )
        except Exception:
            return None

    def _maybe_run_fused_qkv_attention(
        qkv: torch.Tensor,
        module: Any,
        pe: torch.Tensor,
        seq_offset: int = 0,
    ) -> torch.Tensor | None:
        attn = _fused_qkv_attention(qkv, module, pe, seq_offset=seq_offset)
        if attn is not None:
            return _flatten_attention_output(attn)
        return None

    def _maybe_run_single_fused_qkv_attention(
        qkv: torch.Tensor,
        module: Any,
        pe: torch.Tensor,
        seq_offset: int = 0,
    ) -> torch.Tensor | None:
        if not (qkv.is_cuda and qkv.dtype == torch.float32 and qkv.ndim == 4 and qkv.shape[2] == 3):
            return None
        try:
            qkv3 = _seq_major_from_batched_qkv(qkv)
            attn = ns.fused_qkv_attention_(
                qkv3,
                module.query_norm.scale.to(dtype=torch.float32, copy=False),
                module.key_norm.scale.to(dtype=torch.float32, copy=False),
                pe[0, 0, :, :, 0, 0].contiguous(),
                pe[0, 0, :, :, 1, 0].contiguous(),
                seq_offset,
                qkv3.shape[0],
                1.0 / (qkv3.shape[-1] ** 0.5),
            )
            return _flatten_attention_output(attn)
        except Exception:
            return None

    def _silu_mul(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        if x1.is_cuda and x1.dtype == torch.float32 and x1.shape == x2.shape:
            return ns.silu_mul_(x1, x2)
        return torch.nn.functional.silu(x1) * x2

    def _adaln(module: Any, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        if (
            _has_op("adaln_norm")
            and x.is_cuda
            and x.dtype == torch.float32
            and shift.is_cuda
            and scale.is_cuda
            and shift.dtype == torch.float32
            and scale.dtype == torch.float32
            and shift.ndim == 1
            and scale.ndim == 1
            and x.shape[-1] == shift.shape[0]
            and x.shape[-1] == scale.shape[0]
        ):
            return ns.adaln_norm(x, shift, scale, 1e-6)
        return module(x).mul_(1 + scale).add_(shift)

    def _single_forward(self, x: torch.Tensor, pe: torch.Tensor, mod: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        mod_shift, mod_scale, mod_gate = mod
        x_mod = _adaln(self.pre_norm, x, mod_shift, mod_scale)
        fused = self.linear1(x_mod)
        qkv = fused[..., : 3 * self.hidden_size]
        mlp = fused[..., 3 * self.hidden_size :]
        fused_qkv = qkv.view(qkv.shape[0], qkv.shape[1], 3, self.num_heads, qkv.shape[-1] // (3 * self.num_heads)).contiguous()
        attn = None
        if fused_qkv.shape[0] == 1:
            attn = _maybe_run_single_fused_qkv_attention(
                fused_qkv,
                self.norm,
                pe,
                seq_offset=0,
            )
        if attn is None:
            fused = _fused_qkv_rope_qk_norm(fused_qkv, self.norm, pe)
            if fused is not None:
                q, k, v = fused
            else:
                q, k, v = _split_qkv_heads(qkv, self.num_heads)
                q, k = _qk_norm(self.norm, q, k, v)
                q, k = _apply_rope(q, k, pe)
            attn = _packed_attention_call(q, k, v)
            if attn is None:
                attn = _attention(q, k, v)
            if attn is None:
                raise RuntimeError("attention path unexpectedly failed")
            attn = _flatten_attention_output(attn)
        mlp_act = _silu_mul(mlp)
        fused = _cat_into_buffer((attn, mlp_act), self, "single_concat", dim=-1)
        output = self.linear2(fused)
        return x + mod_gate * output

    def _single_forward_diffusers(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        temb_mod: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        joint_attention_kwargs: dict[str, Any] | None = None,
        split_hidden_states: bool = False,
        text_seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        joint_attention_kwargs = joint_attention_kwargs or {}
        attn = self.attn
        norm = self.norm
        if verbose:
            print("[klein] single block", type(self).__name__, "hidden", tuple(hidden_states.shape))
        if encoder_hidden_states is not None:
            text_seq_len = encoder_hidden_states.shape[1]
            hidden_states = _cat_into_buffer((encoder_hidden_states, hidden_states), self, "single_hidden_states", dim=1)
        mod_shift, mod_scale, mod_gate = temb_mod.chunk(3, dim=-1)
        if mod_shift.ndim == 2:
            mod_shift = mod_shift.unsqueeze(1)
            mod_scale = mod_scale.unsqueeze(1)
            mod_gate = mod_gate.unsqueeze(1)
        norm_hidden_states = _adaln(norm, hidden_states, mod_shift, mod_scale)
        attn_output = attn(
            hidden_states=norm_hidden_states,
            image_rotary_emb=image_rotary_emb,
            **joint_attention_kwargs,
        )
        hidden_states = hidden_states + mod_gate * attn_output
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        if split_hidden_states:
            encoder_hidden_states, hidden_states = hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]
            return encoder_hidden_states, hidden_states
        return hidden_states

    def _double_forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        pe: torch.Tensor,
        pe_ctx: torch.Tensor,
        mod_img: tuple[torch.Tensor, torch.Tensor],
        mod_txt: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        img_mod1, img_mod2 = mod_img
        txt_mod1, txt_mod2 = mod_txt
        img_mod1_shift, img_mod1_scale, img_mod1_gate = img_mod1
        img_mod2_shift, img_mod2_scale, img_mod2_gate = img_mod2
        txt_mod1_shift, txt_mod1_scale, txt_mod1_gate = txt_mod1
        txt_mod2_shift, txt_mod2_scale, txt_mod2_gate = txt_mod2

        img_modulated = self.img_norm1(img)
        img_modulated = img_modulated.mul_(1 + img_mod1_scale).add_(img_mod1_shift)
        img_qkv = self.img_attn.qkv(img_modulated).view(
            img_modulated.shape[0], img_modulated.shape[1], 3, self.num_heads, self.img_attn.qkv.out_features // (3 * self.num_heads)
        ).contiguous()
        fused_img = _fused_qkv_rope_qk_norm(img_qkv, self.img_attn.norm, pe)
        if fused_img is None:
            img_q, img_k, img_v = _split_qkv_heads(img_qkv, self.num_heads)
            img_q, img_k = _qk_norm(self.img_attn.norm, img_q, img_k, img_v)
            img_q, img_k = _apply_rope(img_q, img_k, pe)
        else:
            img_q, img_k, img_v = fused_img

        txt_modulated = self.txt_norm1(txt)
        txt_modulated = txt_modulated.mul_(1 + txt_mod1_scale).add_(txt_mod1_shift)
        txt_qkv = self.txt_attn.qkv(txt_modulated).view(
            txt_modulated.shape[0], txt_modulated.shape[1], 3, self.num_heads, self.txt_attn.qkv.out_features // (3 * self.num_heads)
        ).contiguous()
        fused_txt = _fused_qkv_rope_qk_norm(txt_qkv, self.txt_attn.norm, pe_ctx)
        if fused_txt is None:
            txt_q, txt_k, txt_v = _split_qkv_heads(txt_qkv, self.num_heads)
            txt_q, txt_k = _qk_norm(self.txt_attn.norm, txt_q, txt_k, txt_v)
            txt_q, txt_k = _apply_rope(txt_q, txt_k, pe_ctx)
        else:
            txt_q, txt_k, txt_v = fused_txt

        q = _cat_into_buffer((txt_q, img_q), self, "double_q", dim=2)
        k = _cat_into_buffer((txt_k, img_k), self, "double_k", dim=2)
        v = _cat_into_buffer((txt_v, img_v), self, "double_v", dim=2)
        attn = _flatten_attention_output(_attention(q, k, v))
        txt_attn = attn[:, : txt_q.shape[2]]
        img_attn = attn[:, txt_q.shape[2] :]

        img = img + img_mod1_gate * self.img_attn.proj(img_attn)
        img = img + img_mod2_gate * self.img_mlp(self.img_norm2(img).mul_(1 + img_mod2_scale).add_(img_mod2_shift))
        txt = txt + txt_mod1_gate * self.txt_attn.proj(txt_attn)
        txt = txt + txt_mod2_gate * self.txt_mlp(self.txt_norm2(txt).mul_(1 + txt_mod2_scale).add_(txt_mod2_shift))
        return img, txt

    def _double_forward_diffusers(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb_mod_img: torch.Tensor,
        temb_mod_txt: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        joint_attention_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        joint_attention_kwargs = joint_attention_kwargs or {}
        if verbose:
            print("[klein] double block", type(self).__name__, "img", tuple(hidden_states.shape), "txt", tuple(encoder_hidden_states.shape))
        (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = _split_modulation(temb_mod_img)
        (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = _split_modulation(temb_mod_txt)

        norm_hidden_states = _adaln(self.norm1, hidden_states, shift_msa, scale_msa)
        norm_encoder_hidden_states = _adaln(self.norm1_context, encoder_hidden_states, c_shift_msa, c_scale_msa)

        # Use packed attention when the Flux block exposes qkv modules; otherwise fall back.
        attn_hidden = None
        attn_context = None
        if all(
            hasattr(self, name)
            for name in ("qkv", "qkv_context", "proj", "img_attn", "txt_attn", "ff", "ff_context")
        ):
            try:
                qkv_hidden = self.qkv(norm_hidden_states)
                qkv_context = self.qkv_context(norm_encoder_hidden_states)
                q_hidden, k_hidden, v_hidden = _split_qkv_heads(qkv_hidden, self.num_heads)
                q_context, k_context, v_context = _split_qkv_heads(qkv_context, self.num_heads)
                q_hidden, k_hidden = _qk_norm(self.img_attn.norm, q_hidden, k_hidden, v_hidden)
                q_context, k_context = _qk_norm(self.txt_attn.norm, q_context, k_context, v_context)
                if image_rotary_emb is not None:
                    pe = image_rotary_emb[0]
                    q_hidden, k_hidden = _apply_rope(q_hidden, k_hidden, pe)
                    q_context, k_context = _apply_rope(q_context, k_context, pe)
                if hasattr(ns, "joint_packed_attention_"):
                    try:
                        q_hidden_3d = _seq_major_from_bhq(q_hidden)
                        k_hidden_3d = _seq_major_from_bhq(k_hidden)
                        v_hidden_3d = _seq_major_from_bhq(v_hidden)
                        q_context_3d = _seq_major_from_bhq(q_context)
                        k_context_3d = _seq_major_from_bhq(k_context)
                        v_context_3d = _seq_major_from_bhq(v_context)
                        if verbose:
                            logger.info(
                                "double_stream_joint_packed_attention seq_hidden=%s seq_context=%s heads=%s head_dim=%s",
                                q_hidden_3d.shape[0],
                                q_context_3d.shape[0],
                                q_hidden_3d.shape[1],
                                q_hidden_3d.shape[2],
                            )
                        attn_hidden, attn_context = ns.joint_packed_attention_(
                            q_hidden_3d,
                            k_hidden_3d,
                            v_hidden_3d,
                            q_context_3d,
                            k_context_3d,
                            v_context_3d,
                            1.0 / (q_hidden_3d.shape[-1] ** 0.5),
                        )
                        attn_hidden = _flatten_attention_output(attn_hidden)
                        attn_context = _flatten_attention_output(attn_context)
                    except Exception:
                        attn_hidden = None
                        attn_context = None
                if attn_hidden is None or attn_context is None:
                    hidden_attn = _packed_attention_call(q_hidden, k_hidden, v_hidden)
                    context_attn = _packed_attention_call(q_context, k_context, v_context)
                    if attn_hidden is None and hidden_attn is not None:
                        attn_hidden = _flatten_attention_output(hidden_attn)
                    if attn_context is None and context_attn is not None:
                        attn_context = _flatten_attention_output(context_attn)
                if attn_hidden is None or attn_context is None:
                    q = _cat_into_buffer((q_context, q_hidden), self, "double_q", dim=2)
                    k = _cat_into_buffer((k_context, k_hidden), self, "double_k", dim=2)
                    v = _cat_into_buffer((v_context, v_hidden), self, "double_v", dim=2)
                    if image_rotary_emb is not None:
                        pe = image_rotary_emb[0]
                        q, k = _apply_rope(q, k, pe)
                    attn = _flatten_attention_output(_attention(q, k, v))
                    attn_context = attn[:, : q_context.shape[2]]
                    attn_hidden = attn[:, q_context.shape[2] :]
            except Exception:
                attn_hidden = None
                attn_context = None

        if attn_hidden is None or attn_context is None:
            # Use the existing attention module, but keep the block math and projections in-place.
            attn_hidden, attn_context = self.attn(
                hidden_states=norm_hidden_states,
                encoder_hidden_states=norm_encoder_hidden_states,
                image_rotary_emb=image_rotary_emb,
                **joint_attention_kwargs,
            )

        hidden_states = hidden_states + gate_msa * attn_hidden
        norm_hidden_states = _adaln(self.norm2, hidden_states, shift_mlp, scale_mlp)
        ff_output = self.ff(norm_hidden_states)
        hidden_states = hidden_states + gate_mlp * ff_output

        encoder_hidden_states = encoder_hidden_states + c_gate_msa * attn_context
        norm_encoder_hidden_states = _adaln(self.norm2_context, encoder_hidden_states, c_shift_mlp, c_scale_mlp)
        context_ff_output = self.ff_context(norm_encoder_hidden_states)
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp * context_ff_output
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
        return encoder_hidden_states, hidden_states

    patched = 0
    for block in getattr(transformer, "transformer_blocks", []):
        if hasattr(block, "attn") and hasattr(block, "ff") and hasattr(block, "ff_context"):
            block.forward = MethodType(_double_forward_diffusers, block)
            patched += 1
    for block in getattr(transformer, "single_transformer_blocks", []):
        if hasattr(block, "attn") and hasattr(block, "norm"):
            block.forward = MethodType(_single_forward_diffusers, block)
            patched += 1

    if patched == 0:
        raise RuntimeError("No Flux2 blocks were patched; transformer structure did not match expectations")
    setattr(transformer, "_klein_cuda_ops_patched", True)
    logger.info(
        "Klein CUDA block patches active: double_blocks=%d single_blocks=%d fused_qkv_norm_rope=%s",
        len(getattr(transformer, "transformer_blocks", [])),
        len(getattr(transformer, "single_transformer_blocks", [])),
        _has_op("fused_qkv_rope_qk_norm_"),
    )
    return transformer


def enable_klein_c_cuda_backend(
    pipe: Any,
    *,
    model_dir: str,
    bridge_lib_path: str | None = None,
    enforce_single_ref: bool = False,
) -> None:
    """
    Use klein-cuda-c backend (Option A) for transformer denoising via ctypes bridge.

    This delegates denoising to klein-cuda-c runtime and keeps scheduler/VAE/text flow in Python.
    """
    if not hasattr(pipe, "set_cuda_denoiser"):
        raise AttributeError("Pipeline does not support custom CUDA denoiser registration")

    from klein_c_bridge import make_klein_c_denoiser

    denoiser = make_klein_c_denoiser(
        pipe,
        model_dir=model_dir,
        bridge_lib_path=bridge_lib_path,
        enforce_single_ref=enforce_single_ref,
    )
    pipe.set_cuda_denoiser(denoiser, name="klein-cuda-c-bridge")


def build_klein_c_full_backend(
    *,
    model_dir: str,
    lib_path: str | None = None,
    use_mmap: bool = True,
) -> Any:
    """
    Build full native klein-cuda-c backend for end-to-end C/CUDA img2img and multiref.
    """
    from klein_c_full_backend import KleinCFullBackend

    return KleinCFullBackend(model_dir=model_dir, lib_path=lib_path, use_mmap=use_mmap)


def enable_klein_c_full_backend(
    pipe: Any,
    *,
    model_dir: str,
    lib_path: str | None = None,
    use_mmap: bool = True,
) -> Any:
    """
    Attach the native klein-cuda-c backend to the pipeline for direct img2img execution.

    This bypasses the Python denoising loop entirely for image-conditioned generation.
    """
    backend = build_klein_c_full_backend(
        model_dir=model_dir,
        lib_path=lib_path,
        use_mmap=use_mmap,
    )
    pipe._klein_c_full_backend = backend
    return backend


class NunchakuKleinFullBackend:
    """
    Nunchaku-style end-to-end img2img backend for Klein4B.

    This keeps the denoising loop outside Diffusers' transformer call path and uses
    the Nunchaku Flux2 transformer implementation directly.
    """

    def __init__(self, *, model_dir: str, pipe: Any | None = None):
        self.model_dir = str(model_dir)
        self.pipe = pipe
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from nunchaku.models.transformers import NunchakuFlux2Transformer2DModel
        except Exception as exc:
            raise RuntimeError("nunchaku Flux2 transformer is not importable") from exc

        model_path = Path(self.model_dir)
        if not model_path.exists():
            raise FileNotFoundError(f"model_dir does not exist: {self.model_dir}")
        self._model = NunchakuFlux2Transformer2DModel.from_pretrained(
            model_path,
            device="cuda",
            torch_dtype=torch.float16,
            offload=False,
        )
        return self._model

    def _prepare_latents(self, image: torch.Tensor, generator: Optional[torch.Generator], dtype: torch.dtype):
        if self.pipe is None:
            raise RuntimeError("pipe is required for latent preprocessing")
        return self.pipe.prepare_latents(
            batch_size=1,
            num_latents_channels=self.pipe.transformer.config.in_channels // 4,
            height=image.shape[-2],
            width=image.shape[-1],
            dtype=dtype,
            device=self.pipe._execution_device,
            generator=generator,
            latents=None,
        )

    def img2img(self, prompt: str, image: Image.Image, config: Any):
        if self.pipe is None:
            raise RuntimeError("NunchakuKleinFullBackend requires an attached pipe")
        model = self._load_model()
        pipe = self.pipe

        device = pipe._execution_device
        prompt_embeds, text_ids = pipe.encode_prompt(
            prompt=prompt,
            device=device,
            num_images_per_prompt=1,
            max_sequence_length=getattr(config, "max_sequence_length", 512),
            text_encoder_out_layers=getattr(config, "text_encoder_out_layers", (9, 18, 27)),
        )
        if image.mode != "RGB":
            image = image.convert("RGB")
        image = pipe.image_processor.preprocess(image, height=config.height, width=config.width, resize_mode="crop")
        image_latents, image_latent_ids = pipe.prepare_image_latents(
            images=[image],
            batch_size=1,
            generator=None if config.seed < 0 else torch.Generator(device=device).manual_seed(int(config.seed)),
            device=device,
            dtype=pipe.vae.dtype,
            non_blocking_h2d=True,
        )
        latents, latent_ids = pipe.prepare_latents(
            batch_size=1,
            num_latents_channels=pipe.transformer.config.in_channels // 4,
            height=config.height,
            width=config.width,
            dtype=prompt_embeds.dtype,
            device=device,
            generator=None if config.seed < 0 else torch.Generator(device=device).manual_seed(int(config.seed)),
            latents=None,
        )
        latents = latents.to(model.dtype)
        image_latents = image_latents.to(model.dtype)
        latent_ids = latent_ids.to(device)
        image_latent_ids = image_latent_ids.to(device)
        timesteps, _ = pipe._get_timesteps_cached(latents.shape[1], int(config.num_steps), device)
        guidance = torch.tensor([float(config.guidance)], device=device, dtype=latents.dtype)
        for t in timesteps:
            timestep = t.expand(latents.shape[0]).to(latents.dtype)
            latent_model_input, latent_image_ids = pipe._prepare_denoiser_inputs(
                latents=latents,
                image_latents=image_latents,
                latent_ids=latent_ids,
                image_latent_ids=image_latent_ids,
            )
            noise_pred = model(
                hidden_states=latent_model_input,
                encoder_hidden_states=prompt_embeds,
                timestep=timestep,
                img_ids=latent_image_ids,
                txt_ids=text_ids,
                guidance=guidance,
                joint_attention_kwargs=None,
                return_dict=False,
            )[0]
            noise_pred = noise_pred[:, : latents.size(1)]
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        latent_height = int(config.height) // (pipe.vae_scale_factor * 2)
        latent_width = int(config.width) // (pipe.vae_scale_factor * 2)
        latents = pipe._unpack_latents_with_ids(
            latents,
            latent_ids,
            latent_height,
            latent_width,
        )
        latents_bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        latents_bn_std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(
            latents.device, latents.dtype
        )
        latents = latents * latents_bn_std + latents_bn_mean
        latents = pipe._unpatchify_latents(latents)
        image = pipe.vae.decode(latents, return_dict=False)[0]
        image = pipe.image_processor.postprocess(image, output_type="pil")[0]
        return image


def enable_nunchaku_full_backend(pipe: Any, *, model_dir: str) -> Any:
    backend = NunchakuKleinFullBackend(model_dir=model_dir, pipe=pipe)
    pipe._klein_c_full_backend = backend
    return backend


def enable_nunchaku_transformer(pipe: Any, *, model_dir: str) -> Any:
    """
    Replace the Diffusers transformer with a Nunchaku Flux2 transformer.

    This is the closest match to the nunchaku runtime style: the pipeline keeps
    its scheduler/VAE/prompt code, but the denoiser module itself becomes the
    Nunchaku implementation.
    """
    try:
        from nunchaku.models.transformers import NunchakuFlux2Transformer2DModel
    except Exception as exc:
        raise RuntimeError("nunchaku Flux2 transformer is not importable") from exc

    model = NunchakuFlux2Transformer2DModel.from_pretrained(
        model_dir,
        device="cuda",
        torch_dtype=torch.float16,
        offload=False,
    )
    pipe.transformer = model
    return model


def _parse_steps_mask(mask_text: str, expected_steps: int) -> list[int]:
    cleaned = mask_text.replace(",", "").replace(" ", "")
    if not cleaned:
        raise ValueError("steps mask cannot be empty")
    if any(ch not in ("0", "1") for ch in cleaned):
        raise ValueError(f"steps mask must only contain 0/1, got: {mask_text}")
    mask = [int(ch) for ch in cleaned]
    if len(mask) != expected_steps:
        raise ValueError(
            f"steps mask length mismatch: got {len(mask)}, expected {expected_steps} (num_inference_steps)",
        )
    return mask


def _default_steps_mask(num_inference_steps: int) -> str:
    """Same logic as flux-stream-editor build_default_config."""
    if num_inference_steps == 2:
        return "10"
    return "1" * num_inference_steps


def enable_cache_dit(
    pipe: Any,
    *,
    num_inference_steps: int = 4,
    steps_mask: str | None = None,
    cache_fn: int = 1,
    cache_bn: int = 0,
    residual_diff_threshold: float = 0.8,
    single_block_rdt_scale: float = 3.0,
    max_warmup_steps: int = 0,
    warmup_interval: int = 1,
    max_cached_steps: int = -1,
    max_continuous_cached_steps: int = -1,
    cache_enable_separate_cfg: bool = False,
    steps_computation_policy: str = "dynamic",
    enable_taylorseer: bool = True,
    taylorseer_order: int = 1,
    require_reuse_candidate: bool = False,
) -> dict[str, Any]:
    """
    Enable cache-dit (DBCache) on the pipeline's transformer. Call once after
    loading (e.g. after from_pretrained).

    Defaults match flux-stream-editor (FastFlux2Config): cache_fn=1, cache_bn=0,
    residual_diff_threshold=0.8, single_block_rdt_scale=3.0, max_warmup_steps=0.
    steps_mask: if None, uses "10" for 2 steps else "1"*num_inference_steps (same as
    flux-stream-editor build_default_config). Pipeline __call__ will call
    refresh_context(transformer, num_inference_steps=...) before each run.

    Requires: pip install cache-dit
    """
    try:
        import cache_dit as cache_dit_mod
        from cache_dit import (
            BlockAdapter,
            DBCacheConfig,
            ForwardPattern,
            ParamsModifier,
            TaylorSeerCalibratorConfig,
        )
    except ImportError as exc:
        raise RuntimeError(
            "cache-dit is not available. Install it first, e.g. pip install cache-dit",
        ) from exc

    if steps_mask is None:
        steps_mask = _default_steps_mask(num_inference_steps)
    steps_computation_mask = _parse_steps_mask(steps_mask, num_inference_steps)
    if require_reuse_candidate and all(steps_computation_mask):
        raise ValueError("cache reuse benchmark cannot use an all-compute steps mask")

    cache_config = DBCacheConfig(
        Fn_compute_blocks=cache_fn,
        Bn_compute_blocks=cache_bn,
        residual_diff_threshold=residual_diff_threshold,
        max_warmup_steps=max_warmup_steps,
        warmup_interval=warmup_interval,
        max_cached_steps=max_cached_steps,
        max_continuous_cached_steps=max_continuous_cached_steps,
        enable_separate_cfg=cache_enable_separate_cfg,
        num_inference_steps=num_inference_steps,
        steps_computation_mask=steps_computation_mask,
        steps_computation_policy=steps_computation_policy,
    )

    cache_config_cls = cache_config.__class__
    params_modifiers = [
        ParamsModifier(
            cache_config=cache_config_cls().reset(
                residual_diff_threshold=residual_diff_threshold,
            ),
        ),
        ParamsModifier(
            cache_config=cache_config_cls().reset(
                residual_diff_threshold=residual_diff_threshold * single_block_rdt_scale,
            ),
        ),
    ]

    calibrator_config = (
        TaylorSeerCalibratorConfig(taylorseer_order=taylorseer_order)
        if enable_taylorseer
        else None
    )

    cache_adapter = BlockAdapter(
        pipe=None,
        transformer=pipe.transformer,
        blocks=[
            pipe.transformer.transformer_blocks,
            pipe.transformer.single_transformer_blocks,
        ],
        forward_pattern=[
            ForwardPattern.Pattern_1,
            ForwardPattern.Pattern_3,
        ],
    )

    cache_dit_mod.enable_cache(
        cache_adapter,
        cache_config=cache_config,
        calibrator_config=calibrator_config,
        params_modifiers=params_modifiers,
    )
    pipe._cache_dit_mod = cache_dit_mod
    report = {
        "num_inference_steps": num_inference_steps,
        "steps_mask": "".join(str(v) for v in steps_computation_mask),
        "forced_compute_steps": sum(steps_computation_mask),
        "reuse_candidate_steps": len(steps_computation_mask) - sum(steps_computation_mask),
        "cache_fn": cache_fn,
        "cache_bn": cache_bn,
        "residual_diff_threshold": residual_diff_threshold,
        "single_block_rdt_scale": single_block_rdt_scale,
        "max_warmup_steps": max_warmup_steps,
        "max_cached_steps": max_cached_steps,
        "max_continuous_cached_steps": max_continuous_cached_steps,
        "steps_computation_policy": steps_computation_policy,
        "enable_taylorseer": enable_taylorseer,
        "taylorseer_order": taylorseer_order,
    }
    pipe._cache_dit_policy = report
    return report


# Aliases for apply_attention_backend (same names as flux-stream-editor).
ATTENTION_BACKEND_ALIASES = {
    "fa3": "_flash_3",
    "flash3": "_flash_3",
    "flash_attn_3": "_flash_3",
    "flash-attn-3": "_flash_3",
    "flash_attention_3": "_flash_3",
    "default": "auto",
}
def prepare_transformer_for_speed(
    pipe: Any,
    *,
    backend: str = "sage",
    fuse_qkv: bool = True,
    patch_klein_ops: bool = True,
    direct_nvfp4_dispatch: bool = False,
    fused_qkv_packing: bool = False,
    nvfp4_gemm_backend: str = "torch-scaled-mm",
    static_activation_scales: dict[str, torch.Tensor] | None = None,
    allow_approximate_attention: bool = False,
    max_sequence_length: int = 512,
    low_res_ref_for_low_steps: bool = False,
) -> str | None:
    """
    Apply the stable hot-path configuration once, before cache-dit / compile.

    This keeps the attention processor identity stable while still enabling the
    best available fused QKV path and backend for the current model.
    """
    if patch_klein_ops:
        try:
            from cuda_kernels import is_loaded, load_compiled_extension

            if not is_loaded():
                logger.info("loading klein CUDA extension")
                load_compiled_extension()
            logger.info("applying klein CUDA block patches")
            apply_flux2_transformer_klein_ops(pipe.transformer, verbose=False)
        except Exception as exc:
            logger.warning("klein CUDA block patch unavailable, using diffusers path: %s", exc)
    if (
        fuse_qkv
        and hasattr(pipe.transformer, "fuse_qkv_projections")
        and not getattr(pipe.transformer, "_is_qkv_fused", False)
    ):
        try:
            logger.info("fusing transformer qkv projections")
            pipe.transformer.fuse_qkv_projections()
            setattr(pipe.transformer, "_is_qkv_fused", True)
        except Exception as exc:
            logger.warning("transformer qkv fusion failed, continuing without it: %s", exc)
    elif fuse_qkv and getattr(pipe.transformer, "_is_qkv_fused", False):
        logger.info("transformer qkv projections already fused; preserving existing weights")
    if fuse_qkv:
        try:
            logger.info("fusing double-stream projection stacks")
            fused_blocks = fuse_flux2_double_stream_attention_projections(pipe.transformer)
            if fused_blocks == 0:
                logger.info("no flux2 double-stream projections were fused")
        except Exception as exc:
            logger.warning("double-stream projection fusion failed, continuing without it: %s", exc)
    if direct_nvfp4_dispatch:
        report = patch_torchao_nvfp4_linear_dispatch(
            pipe.transformer,
            gemm_backend=nvfp4_gemm_backend,
            static_activation_scales=static_activation_scales,
            max_sequence_length=max_sequence_length,
            low_res_ref_for_low_steps=low_res_ref_for_low_steps,
        )
        if report["patched"] == 0:
            raise RuntimeError(f"direct TorchAO NVFP4 dispatch requested but no linears were patched: {report}")
    if fused_qkv_packing:
        from cuda_kernels.triton_qkv import install_fused_qkv_packing

        report = install_fused_qkv_packing(pipe.transformer, validate=True)
        if report["patched_double_blocks"] != 5 or report["patched_single_blocks"] != 20:
            raise RuntimeError(f"fused QKV packing did not patch the complete 5+20 block topology: {report}")
        if (
            nvfp4_gemm_backend == "cutlass-sm120"
            and static_activation_scales is not None
            and hasattr(torch.ops, "klein_fast")
            and hasattr(torch.ops.klein_fast, "fused_adaln_to_nvfp4")
            and hasattr(torch.ops.klein_fast, "fused_gated_residual_add")
        ):
            install_fused_single_block_adaln(pipe.transformer, validate=True)
    logger.info("selecting attention backend backend=%s", backend)
    return apply_attention_backend(
        pipe,
        backend,
        allow_approximate_attention=allow_approximate_attention,
    )


def _make_fused_linear_from_linears(linears: list[torch.nn.Linear]) -> torch.nn.Linear:
    if not linears:
        raise ValueError("expected at least one linear module")
    first = linears[0]
    if any(linear.in_features != first.in_features for linear in linears):
        raise ValueError("all fused linears must share input features")
    if any(linear.bias is not None for linear in linears) and any(
        linear.bias is None for linear in linears
    ):
        raise ValueError("all fused linears must either all have bias or all omit bias")
    fused = torch.nn.Linear(
        first.in_features,
        sum(linear.out_features for linear in linears),
        bias=first.bias is not None,
        device=first.weight.device,
        dtype=first.weight.dtype,
    )
    with torch.no_grad():
        fused.weight.copy_(torch.cat([linear.weight.detach() for linear in linears], dim=0))
        if fused.bias is not None:
            fused.bias.copy_(torch.cat([linear.bias.detach() for linear in linears], dim=0))
    return fused


def load_calibrated_static_nvfp4_scales(
    transformer: Any,
    text_encoder_model: Any | None = None,
    *,
    scales_path: str | Path | None = None,
    device: str | torch.device = "cuda",
) -> tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor] | None, dict[str, Any] | None]:
    """Load offline 17-image/34-prompt calibrated static NVFP4 activation scales if topology matches."""
    import math
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

    candidates: list[Path] = []
    if scales_path is not None:
        candidates.append(Path(scales_path))
    candidates.append(Path(__file__).resolve().parent / "calibrated_static_nvfp4_scales.json")
    candidates.append(Path("/mnt/flux2-klein-4b-assets/compiled_caches/calibrated_static_nvfp4_scales_v1.json"))

    chosen = next((p for p in candidates if p.is_file()), None)
    if chosen is None:
        return None, None, None

    payload = json.loads(chosen.read_text(encoding="utf-8"))
    tr_raw = payload.get("transformer_scales") or {}
    qw_raw = payload.get("qwen3_scales") or {}

    tr_expected = {
        name
        for name, mod in transformer.named_modules()
        if isinstance(mod, torch.nn.Linear) and isinstance(mod.weight, NVFP4Tensor)
    }
    if set(tr_raw.keys()) != tr_expected:
        logger.warning(
            "offline static NVFP4 transformer scale keys mismatch (%d vs %d); skipping %s",
            len(tr_raw),
            len(tr_expected),
            chosen,
        )
        return None, None, None
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in tr_raw.values()):
        raise RuntimeError(f"invalid non-finite/non-positive transformer scale in {chosen}")

    tr_scales = {
        k: torch.tensor(float(v), device=device, dtype=torch.float32)
        for k, v in tr_raw.items()
    }

    qw_scales = None
    if text_encoder_model is not None:
        qw_expected = {
            name
            for name, mod in text_encoder_model.named_modules()
            if isinstance(mod, torch.nn.Linear) and isinstance(mod.weight, NVFP4Tensor)
        }
        if set(qw_raw.keys()) == qw_expected and all(
            isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in qw_raw.values()
        ):
            qw_scales = {
                k: torch.tensor(float(v), device=device, dtype=torch.float32)
                for k, v in qw_raw.items()
            }

    report = {
        "source": str(chosen),
        "transformer_modules": len(tr_scales),
        "qwen3_modules": len(qw_scales) if qw_scales is not None else 0,
        "calibration_summary": payload.get("calibration_summary"),
    }
    print(f"loaded_offline_static_nvfp4_scales={json.dumps(report, sort_keys=True)}")
    return tr_scales, qw_scales, report


def calibrate_torchao_nvfp4_activation_scales(
    transformer: Any,
    calibration_fn: Callable[[], None],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Collect static NVFP4 activation scales from representative transformer calls."""
    from torchao.prototype.mx_formats.nvfp4_tensor import (
        NVFP4Tensor,
        per_tensor_amax_to_scale,
    )

    modules = {
        name: module
        for name, module in transformer.named_modules()
        if isinstance(module, torch.nn.Linear) and isinstance(module.weight, NVFP4Tensor)
    }
    if not modules:
        raise RuntimeError("static NVFP4 calibration found no quantized linear modules")

    maxima: dict[str, torch.Tensor] = {}
    call_counts: Counter[str] = Counter()
    handles = []

    def make_hook(name: str):
        def observe(_module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                raise RuntimeError(f"NVFP4 calibration received invalid input for {name}")
            observed = args[0].detach().abs().amax().to(torch.float32)
            maxima[name] = (
                observed if name not in maxima else torch.maximum(maxima[name], observed)
            )
            call_counts[name] += 1

        return observe

    try:
        for name, module in modules.items():
            handles.append(module.register_forward_pre_hook(make_hook(name)))
        with torch.inference_mode():
            calibration_fn()
    finally:
        for handle in handles:
            handle.remove()

    missing = set(modules).difference(maxima)
    if missing:
        raise RuntimeError(
            "static NVFP4 calibration did not execute every quantized linear: "
            f"{sorted(missing)}"
        )
    scales = {
        name: per_tensor_amax_to_scale(amax).detach()
        for name, amax in maxima.items()
    }
    zero_or_invalid = [
        name
        for name, scale in scales.items()
        if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all())
    ]
    if zero_or_invalid:
        raise RuntimeError(
            "static NVFP4 calibration produced invalid scales: "
            f"{zero_or_invalid}"
        )
    amax_values = torch.stack(list(maxima.values()))
    report = {
        "module_count": len(modules),
        "total_linear_calls": sum(call_counts.values()),
        "minimum_calls_per_module": min(call_counts.values()),
        "maximum_calls_per_module": max(call_counts.values()),
        "minimum_amax": float(amax_values.min().item()),
        "maximum_amax": float(amax_values.max().item()),
    }
    logger.info("static TorchAO NVFP4 activation calibration complete: %s", report)
    return scales, report


def _direct_torchao_nvfp4_linear_forward(self: torch.nn.Linear, input_tensor: torch.Tensor) -> torch.Tensor:
    """TorchAO-equivalent NVFP4 linear without the Tensor-subclass dispatch layer."""
    if self._klein_nvfp4_gemm_backend == "cutlass-sm120":
        from cuda_kernels.sm120_nvfp4 import linear_forward

        return linear_forward(self, input_tensor)
    if self._klein_nvfp4_dynamic_activation_scale:
        activation_scale = torch.max(torch.abs(input_tensor)).to(torch.float32) / 2688.0
    else:
        activation_scale = self._klein_nvfp4_activation_scale

    input_2d = input_tensor.reshape(-1, input_tensor.shape[-1])
    global_scale = activation_scale.reciprocal() if activation_scale is not None else None
    activation_block_scales, activation_qdata = torch.ops.ao.mslk_quantize_nvfp4(
        input_2d,
        global_scale,
    )

    weight_scale = self._klein_nvfp4_weight_scale
    if activation_scale is not None and weight_scale is not None:
        output_scale = activation_scale * weight_scale
    elif activation_scale is not None:
        output_scale = activation_scale
    else:
        output_scale = weight_scale

    add_bias_separately = (output_scale is not None or input_tensor.dtype == torch.float32) and self.bias is not None
    if self._klein_nvfp4_gemm_backend == "flashinfer-cudnn":
        if output_scale is None:
            raise RuntimeError("FlashInfer cuDNN NVFP4 requires a global output scale")
        from cuda_kernels.flashinfer_nvfp4 import flashinfer_cudnn_fp4_mm

        result = flashinfer_cudnn_fp4_mm(
            activation_qdata,
            self._klein_nvfp4_weight_qdata_t,
            activation_block_scales.view(torch.float8_e4m3fn),
            self._klein_nvfp4_weight_block_scales.view(torch.float8_e4m3fn).t(),
            output_scale.to(torch.float32),
            input_tensor.dtype,
            int(self.out_features),
        )
        output_scale = None  # FlashInfer applies alpha inside the GEMM.
    else:
        result = torch._scaled_mm(
            activation_qdata.view(torch.float4_e2m1fn_x2),
            self._klein_nvfp4_weight_qdata_t.view(torch.float4_e2m1fn_x2),
            activation_block_scales.view(torch.float8_e4m3fn),
            self._klein_nvfp4_weight_block_scales.view(torch.float8_e4m3fn),
            bias=None if add_bias_separately else self.bias,
            out_dtype=input_tensor.dtype,
        )
    if output_scale is not None:
        result = result * output_scale.to(input_tensor.dtype)
    if add_bias_separately:
        result = result + self.bias.to(input_tensor.dtype)
    return result.reshape(*input_tensor.shape[:-1], result.shape[-1])


def patch_torchao_nvfp4_linear_dispatch(
    transformer: Any,
    *,
    strict: bool = True,
    validate: bool = True,
    gemm_backend: str = "torch-scaled-mm",
    static_activation_scales: dict[str, torch.Tensor] | None = None,
    default_production_rows: int | None = None,
    max_sequence_length: int = 512,
    low_res_ref_for_low_steps: bool = False,
) -> dict[str, Any]:
    """
    Replace TorchAO NVFP4 Tensor-subclass linear dispatch with the equivalent
    raw-tensor MSLK quantize + scaled-mm path before torch.compile().

    Packed weights and scale tables are borrowed directly from NVFP4Tensor.
    No weight conversion, host transfer, or native-owned allocation is
    performed.
    """
    if gemm_backend not in {"torch-scaled-mm", "flashinfer-cudnn", "cutlass-sm120"}:
        raise ValueError(f"unsupported NVFP4 GEMM backend: {gemm_backend}")
    if gemm_backend == "flashinfer-cudnn":
        try:
            import flashinfer
        except Exception as exc:
            raise RuntimeError("FlashInfer cuDNN backend requested but flashinfer is unavailable") from exc
        cuda_version = torch.version.cuda or "0"
        cudnn_version = torch.backends.cudnn.version() or 0
        if int(cuda_version.split(".", maxsplit=1)[0]) < 13 or cudnn_version < 91500:
            raise RuntimeError(
                "FlashInfer cuDNN NVFP4 requires CUDA 13+ and cuDNN 9.15+: "
                f"torch_cuda={cuda_version} cudnn={cudnn_version} flashinfer={flashinfer.__version__}"
            )

    try:
        from torchao.prototype.mx_formats.kernels import mslk_quantize_nvfp4  # noqa: F401
        from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
    except Exception as exc:
        raise RuntimeError("TorchAO NVFP4 internals are unavailable") from exc
    kernel_variants: dict[int, str] = {}
    if gemm_backend == "cutlass-sm120":
        if not hasattr(torch.ops, "klein_sm120") or not hasattr(torch.ops.klein_sm120, "nvfp4_gemm_out"):
            raise RuntimeError("SM120 CUTLASS NVFP4 extension is not loaded")
        if not validate:
            raise ValueError("cutlass-sm120 requires setup validation and performance gating")
        from cuda_kernels.sm120_nvfp4 import KERNEL_VARIANTS, prepare_linear, release_linear

        kernel_variants = KERNEL_VARIANTS

    patched = 0
    candidates = 0
    skipped: dict[str, int] = {}
    validated_shapes: set[tuple[int, int, int, bool]] = set()
    validation: list[dict[str, Any]] = []
    shape_backend_choices: dict[tuple[int, int, int, bool], str] = {}
    shape_kernel_variants: dict[tuple[int, int, int, bool], int] = {}
    shape_low_kernel_variants: dict[tuple[int, int, int, bool], int] = {}
    native_compile_probe: dict[str, Any] | None = None
    native_compile_compatible: bool | None = None
    production_row_counts: Counter[int] = Counter()
    static_scale_names = set(static_activation_scales or {})

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    def production_rows(module_fqn: str) -> int:
        if default_production_rows is not None:
            return int(default_production_rows)
        seq_len = int(max_sequence_length)
        if "single_transformer_blocks" in module_fqn:
            return 1728 + seq_len
        if module_fqn.startswith(
            (
                "time_guidance_embed.",
                "double_stream_modulation_img.",
                "double_stream_modulation_txt.",
                "single_stream_modulation.",
                "norm_out.linear",
            )
        ):
            return 1
        if module_fqn == "context_embedder":
            return seq_len
        if module_fqn in {"x_embedder", "proj_out"}:
            return 1728
        if module_fqn.startswith("transformer_blocks."):
            if any(
                fragment in module_fqn
                for fragment in (
                    "to_added_qkv",
                    "add_q_proj",
                    "add_k_proj",
                    "add_v_proj",
                    "to_add_out",
                    "ff_context",
                )
            ):
                return seq_len
            return 1728
        raise RuntimeError(
            "unclassified Klein NVFP4 production shape for native SM120 dispatch: "
            f"module={module_fqn}"
        )

    for module_fqn, module in transformer.named_modules():
        if not isinstance(module, torch.nn.Linear) or not isinstance(module.weight, NVFP4Tensor):
            continue
        candidates += 1
        weight = module.weight
        quant_kwargs = weight.act_quant_kwargs
        if quant_kwargs is None:
            skip("weight_only")
            continue
        if weight.block_size != 16:
            skip("block_size")
            continue
        if not weight.is_swizzled_scales:
            skip("unblocked_scales")
            continue
        if not quant_kwargs.use_triton_kernel:
            skip("non_mslk_activation_quantizer")
            continue
        if not weight.qdata.is_cuda or not weight.scale.is_cuda:
            skip("non_cuda_weight")
            continue
        if weight.qdata.dtype != torch.uint8:
            skip("qdata_dtype")
            continue
        if weight.scale.dtype != torch.float8_e4m3fn:
            skip("scale_dtype")
            continue
        if not weight.qdata.is_contiguous() or not weight.scale.is_contiguous():
            skip("non_contiguous_weight")
            continue

        act_scale_val = (
            static_activation_scales[module_fqn]
            if static_activation_scales is not None
            else weight.act_per_tensor_scale
        )
        buffers = {
            "_klein_nvfp4_weight_qdata_t": weight.qdata.t(),
            "_klein_nvfp4_weight_block_scales": weight.scale,
            "_klein_nvfp4_weight_scale": weight.per_tensor_scale,
            "_klein_nvfp4_activation_scale": act_scale_val,
        }
        if static_activation_scales is not None and act_scale_val is not None and weight.per_tensor_scale is not None:
            buffers["_klein_nvfp4_inv_act_scale"] = act_scale_val.reciprocal().to(torch.float32)
            buffers["_klein_nvfp4_static_output_scale"] = (
                act_scale_val * weight.per_tensor_scale
            ).to(torch.float32)
        for name, tensor in buffers.items():
            if name in module._buffers:
                module._buffers[name] = tensor
            else:
                module.register_buffer(name, tensor, persistent=False)

        module._klein_nvfp4_dynamic_activation_scale = (
            False
            if static_activation_scales is not None
            else bool(quant_kwargs.use_dynamic_per_tensor_scale)
        )
        validation_rows = 128
        if gemm_backend == "cutlass-sm120":
            validation_rows = production_rows(module_fqn)
            production_row_counts[validation_rows] += 1
        shape_key = (validation_rows, module.in_features, module.out_features, module.bias is not None)
        module._klein_nvfp4_gemm_backend = gemm_backend
        if gemm_backend == "cutlass-sm120":
            selected_for_shape = (
                "torch-scaled-mm"
                if native_compile_compatible is False or module.bias is not None
                else shape_backend_choices.get(shape_key)
            )
            if selected_for_shape == "torch-scaled-mm":
                module._klein_nvfp4_gemm_backend = selected_for_shape
                shape_backend_choices.setdefault(shape_key, selected_for_shape)
            else:
                prepare_linear(module, weight)
                if selected_for_shape == "cutlass-sm120":
                    module._klein_sm120_kernel_variant = shape_kernel_variants[shape_key]
                    if shape_key in shape_low_kernel_variants:
                        module._klein_sm120_kernel_variant_low = shape_low_kernel_variants[shape_key]
        validate_shape = gemm_backend in {"flashinfer-cudnn", "cutlass-sm120"} or len(validated_shapes) < 3
        if validate and shape_key not in validated_shapes and validate_shape:
            generator = torch.Generator(device=weight.device).manual_seed(0)
            sample = torch.randn(
                (validation_rows, module.in_features),
                generator=generator,
                device=weight.device,
                dtype=weight.orig_dtype,
            )
            with torch.inference_mode():
                dynamic_reference = module(sample)
                if static_activation_scales is not None:
                    requested_backend = module._klein_nvfp4_gemm_backend
                    module._klein_nvfp4_gemm_backend = "torch-scaled-mm"
                    reference = _direct_torchao_nvfp4_linear_forward(module, sample)
                    module._klein_nvfp4_gemm_backend = requested_backend
                else:
                    reference = dynamic_reference
            static_vs_dynamic_max_abs = (
                float((dynamic_reference - reference).abs().max().item())
                if static_activation_scales is not None
                else 0.0
            )
            max_abs = None
            torchao_ms = None
            torchao_samples_ms: list[float] = []
            native_ms = None
            native_speedup = None
            selected_backend = module._klein_nvfp4_gemm_backend
            selected_kernel_variant = None
            kernel_variant_results: list[dict[str, Any]] = []
            if gemm_backend == "cutlass-sm120":
                def benchmark_call(callable_fn: Callable[[], torch.Tensor]) -> tuple[float, list[float]]:
                    for _ in range(5):
                        callable_fn()
                    samples = []
                    for _ in range(5):
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(20):
                            callable_fn()
                        end.record()
                        end.synchronize()
                        samples.append(float(start.elapsed_time(end) / 20.0))
                    return statistics.median(samples), samples

                if static_activation_scales is not None:
                    def torch_scaled_reference_call() -> torch.Tensor:
                        active_backend = module._klein_nvfp4_gemm_backend
                        module._klein_nvfp4_gemm_backend = "torch-scaled-mm"
                        try:
                            return _direct_torchao_nvfp4_linear_forward(module, sample)
                        finally:
                            module._klein_nvfp4_gemm_backend = active_backend

                    torchao_benchmark_call = torch_scaled_reference_call
                else:
                    def dynamic_torchao_reference_call() -> torch.Tensor:
                        return module(sample)

                    torchao_benchmark_call = dynamic_torchao_reference_call
                torchao_ms, torchao_samples_ms = benchmark_call(torchao_benchmark_call)
                valid_variants: list[tuple[float, int, float]] = []
                variants_to_test = (
                    {} if native_compile_compatible is False or module.bias is not None else kernel_variants
                )
                for kernel_variant, tile in variants_to_test.items():
                    module._klein_nvfp4_gemm_backend = "cutlass-sm120"
                    module._klein_sm120_kernel_variant = kernel_variant
                    try:
                        with torch.inference_mode():
                            direct = _direct_torchao_nvfp4_linear_forward(module, sample)
                        variant_max_abs = float((reference - direct).abs().max().item())
                        parity = bool(torch.allclose(reference, direct, rtol=1e-2, atol=1e-2))
                        variant_ms, variant_samples_ms = benchmark_call(
                            lambda: _direct_torchao_nvfp4_linear_forward(module, sample)
                        )
                        if parity:
                            valid_variants.append((variant_ms, kernel_variant, variant_max_abs))
                        kernel_variant_results.append(
                            {
                                "variant": kernel_variant,
                                "tile": tile,
                                "max_abs": variant_max_abs,
                                "parity": parity,
                                "ms": variant_ms,
                                "samples_ms": variant_samples_ms,
                                "error": None,
                            }
                        )
                    except Exception as exc:
                        kernel_variant_results.append(
                            {
                                "variant": kernel_variant,
                                "tile": tile,
                                "max_abs": None,
                                "parity": False,
                                "ms": None,
                                "samples_ms": [],
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                if valid_variants:
                    native_ms, selected_kernel_variant, max_abs = min(valid_variants)
                    native_speedup = torchao_ms / native_ms
                # Keep a 1.15x margin for CUTLASS SM120 so startup microbench jitter never
                # drops a linear to torch-scaled-mm and disables fused_double_block_adaln (+4ms).
                selected_backend = "cutlass-sm120" if (
                    native_ms is not None and native_ms <= torchao_ms * 1.15
                ) else "torch-scaled-mm"
                module._klein_nvfp4_gemm_backend = selected_backend
                shape_backend_choices[shape_key] = selected_backend
                if selected_backend == "cutlass-sm120":
                    module._klein_sm120_kernel_variant = selected_kernel_variant
                    if native_compile_probe is None:
                        try:
                            compiled_probe = torch.compile(
                                lambda tensor: _direct_torchao_nvfp4_linear_forward(module, tensor),
                                mode="reduce-overhead",
                                fullgraph=True,
                                dynamic=False,
                            )
                            with torch.inference_mode():
                                probe_output = compiled_probe(sample).detach().clone()
                                compiled_probe(sample)
                            probe_max_abs = float((reference - probe_output).abs().max().item())
                            probe_parity = bool(
                                torch.allclose(reference, probe_output, rtol=1e-2, atol=1e-2)
                            )
                            if not probe_parity:
                                raise RuntimeError(
                                    f"compiled native parity failed, max_abs={probe_max_abs}"
                                )
                            native_compile_compatible = True
                            native_compile_probe = {
                                "accepted": True,
                                "shape": shape_key,
                                "max_abs": probe_max_abs,
                                "error": None,
                            }
                            logger.info("SM120 compile probe accepted: %s", native_compile_probe)
                        except Exception as exc:
                            native_compile_compatible = False
                            native_compile_probe = {
                                "accepted": False,
                                "shape": shape_key,
                                "max_abs": None,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                            logger.warning(
                                "SM120 compile probe rejected; retaining TorchAO: %s",
                                native_compile_probe,
                            )
                            selected_backend = "torch-scaled-mm"
                            selected_kernel_variant = None
                            module._klein_nvfp4_gemm_backend = selected_backend
                            shape_backend_choices[shape_key] = selected_backend
                            release_linear(module)
                    if selected_backend == "cutlass-sm120":
                        shape_kernel_variants[shape_key] = selected_kernel_variant
                        # Also benchmark progressive low-res row counts (432 / 432+seq or 1080 / 1080+seq)
                        seq_len = int(max_sequence_length)
                        low_img_rows = 432 if low_res_ref_for_low_steps else 1080
                        low_rows = {
                            1728: low_img_rows,
                            1728 + seq_len: low_img_rows + seq_len,
                        }.get(validation_rows)
                        if low_rows is not None:
                            low_sample = torch.randn(
                                (low_rows, module.in_features),
                                generator=generator,
                                device=weight.device,
                                dtype=weight.orig_dtype,
                            )
                            best_low_ms = float("inf")
                            best_low_var = selected_kernel_variant
                            for kv in kernel_variants:
                                module._klein_sm120_kernel_variant = kv
                                try:
                                    v_ms, _ = benchmark_call(
                                        lambda: _direct_torchao_nvfp4_linear_forward(module, low_sample)
                                    )
                                    if v_ms < best_low_ms:
                                        best_low_ms = v_ms
                                        best_low_var = kv
                                except Exception:
                                    pass
                            module._klein_sm120_kernel_variant = selected_kernel_variant
                            module._klein_sm120_kernel_variant_low = best_low_var
                            shape_low_kernel_variants[shape_key] = best_low_var
                else:
                    release_linear(module)
            else:
                try:
                    direct = _direct_torchao_nvfp4_linear_forward(module, sample)
                except Exception as exc:
                    raise RuntimeError(
                        "NVFP4 backend validation failed "
                        f"backend={gemm_backend} shape={shape_key} "
                        f"error={type(exc).__name__}: {exc}"
                    ) from None
                max_abs = float((reference - direct).abs().max().item())
                if not torch.allclose(reference, direct, rtol=1e-2, atol=1e-2):
                    raise RuntimeError(
                        f"direct NVFP4 dispatch parity failed for shape={shape_key}, max_abs={max_abs}"
                    )
            validation.append(
                {
                    "shape": shape_key,
                    "max_abs": max_abs,
                    "static_vs_dynamic_max_abs": static_vs_dynamic_max_abs,
                    "module": module_fqn,
                    "torchao_ms": torchao_ms,
                    "torchao_samples_ms": torchao_samples_ms,
                    "native_ms": native_ms,
                    "native_speedup": native_speedup,
                    "selected_backend": selected_backend,
                    "selected_kernel_variant": selected_kernel_variant,
                    "kernel_variants": kernel_variant_results,
                }
            )
            logger.info(
                "NVFP4 shape selection shape=%s torchao_ms=%s native_ms=%s "
                "backend=%s tile_variant=%s",
                shape_key,
                torchao_ms,
                native_ms,
                selected_backend,
                selected_kernel_variant,
            )
            validated_shapes.add(shape_key)
        module.forward = MethodType(_direct_torchao_nvfp4_linear_forward, module)
        patched += 1

    if static_activation_scales is not None:
        missing = static_scale_names.difference(name for name, _ in transformer.named_modules())
        if missing:
            raise RuntimeError(
                "static NVFP4 activation scales reference unknown modules: "
                f"{sorted(missing)}"
            )
        if len(static_activation_scales) != patched:
            raise RuntimeError(
                "static NVFP4 activation scale coverage mismatch: "
                f"scales={len(static_activation_scales)} patched={patched}"
            )

    report = {
        "gemm_backend": gemm_backend,
        "candidates": candidates,
        "patched": patched,
        "static_activation_scale_count": (
            len(static_activation_scales) if static_activation_scales is not None else 0
        ),
        "skipped": skipped,
        "validation": validation,
        "shape_backend_choices": {str(key): value for key, value in shape_backend_choices.items()},
        "shape_kernel_variants": {
            str(key): {"variant": value, "tile": kernel_variants[value]}
            for key, value in shape_kernel_variants.items()
        },
        "native_compile_probe": native_compile_probe,
        "production_row_counts": dict(production_row_counts),
        "selected_backend_counts": dict(
            Counter(
                getattr(module, "_klein_nvfp4_gemm_backend", "unpatched")
                for module in transformer.modules()
                if isinstance(module, torch.nn.Linear) and isinstance(module.weight, NVFP4Tensor)
            )
        ),
    }
    transformer._klein_nvfp4_dispatch_report = report
    logger.info("direct TorchAO NVFP4 dispatch patch: %s", report)
    if strict and patched != candidates:
        raise RuntimeError(f"direct NVFP4 dispatch did not patch every candidate: {report}")
    return report


def install_fused_single_block_adaln(
    transformer: Any,
    *,
    validate: bool = True,
) -> dict[str, Any]:
    """Fuse LayerNorm + AdaLN + NVFP4 quant + gated residual add across all 20 single blocks."""
    from cuda_kernels.sm120_nvfp4 import linear_forward_nvfp4_prequantized
    from diffusers.models.transformers.transformer_flux2 import Flux2Modulation, _cat_into_buffer

    single_blocks = list(getattr(transformer, "single_transformer_blocks", ()))
    if not single_blocks:
        return {"patched_blocks": 0}

    validation_report = None
    if validate:
        b0 = single_blocks[0]
        proj0 = b0.attn.to_qkv_mlp_proj
        if (
            getattr(proj0, "_klein_nvfp4_gemm_backend", None) == "cutlass-sm120"
            and hasattr(proj0, "_klein_nvfp4_inv_act_scale")
            and hasattr(proj0, "_klein_nvfp4_static_output_scale")
        ):
            device = proj0._klein_nvfp4_inv_act_scale.device
            gen = torch.Generator(device=device).manual_seed(7)
            h_test = torch.randn((1, 688, 3072), generator=gen, device=device, dtype=torch.bfloat16)
            sh_test = torch.randn((1, 1, 3072), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
            sc_test = torch.randn((1, 1, 3072), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
            gt_test = torch.randn((1, 1, 3072), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
            att_test = torch.randn((1, 688, 3072), generator=gen, device=device, dtype=torch.bfloat16)
            with torch.inference_mode():
                ref_norm = (1 + sc_test) * b0.norm(h_test) + sh_test
                ref_proj = proj0(ref_norm)
                bs, qd = torch.ops.klein_fast.fused_adaln_to_nvfp4(
                    h_test, sh_test, sc_test, proj0._klein_nvfp4_inv_act_scale, float(b0.norm.eps)
                )
                cand_proj = linear_forward_nvfp4_prequantized(
                    proj0, qd, bs, proj0._klein_nvfp4_static_output_scale, (1, 688)
                )
                proj_rel_l2 = float(
                    (cand_proj.float() - ref_proj.float()).norm()
                    / ref_proj.float().norm().clamp_min(1e-12)
                )
                proj_cos = float(
                    torch.nn.functional.cosine_similarity(
                        cand_proj.float().flatten(), ref_proj.float().flatten(), dim=0
                    )
                )
                ref_res = h_test + gt_test * att_test
                cand_res = torch.ops.klein_fast.fused_gated_residual_add(h_test, att_test, gt_test)
                res_max_abs = float((cand_res.float() - ref_res.float()).abs().max())
            validation_report = {
                "proj_rel_l2": proj_rel_l2,
                "proj_cos": proj_cos,
                "res_max_abs": res_max_abs,
            }
            if proj_cos < 0.995 or res_max_abs > 0.05:
                raise RuntimeError(
                    f"fused single-block AdaLN/residual validation failed: {validation_report}"
                )

    has_chained_res_adaln = hasattr(torch.ops, "klein_fast") and hasattr(
        torch.ops.klein_fast, "fused_gated_residual_adaln_to_nvfp4"
    )
    transformer._klein_pending_single_res = None
    n_single = len(single_blocks)
    patched = 0
    for block_idx, block in enumerate(single_blocks):
        proj = getattr(block.attn, "to_qkv_mlp_proj", None)
        proc = getattr(block.attn, "processor", None)
        if (
            proj is None
            or proc is None
            or not hasattr(proc, "forward_from_projected")
            or getattr(proj, "_klein_nvfp4_gemm_backend", None) != "cutlass-sm120"
            or getattr(proj, "_klein_nvfp4_dynamic_activation_scale", True)
            or not hasattr(proj, "_klein_nvfp4_inv_act_scale")
            or not hasattr(proj, "_klein_nvfp4_static_output_scale")
        ):
            continue
        orig_forward = block.forward
        is_last_single = block_idx == n_single - 1

        def _make_fused_single_forward(fallback_fn, b_idx: int, is_last: bool):
            def _fused_single_forward(
                self_blk,
                hidden_states: torch.Tensor,
                encoder_hidden_states: torch.Tensor | None,
                temb_mod: torch.Tensor,
                image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
                joint_attention_kwargs: dict[str, Any] | None = None,
                split_hidden_states: bool = False,
                text_seq_len: int | None = None,
            ):
                if image_rotary_emb is None or hidden_states.dtype != torch.bfloat16:
                    transformer._klein_pending_single_res = None
                    return fallback_fn(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb_mod=temb_mod,
                        image_rotary_emb=image_rotary_emb,
                        joint_attention_kwargs=joint_attention_kwargs,
                        split_hidden_states=split_hidden_states,
                        text_seq_len=text_seq_len,
                    )
                if encoder_hidden_states is not None:
                    text_seq_len = encoder_hidden_states.shape[1]
                    hidden_states = _cat_into_buffer(
                        self_blk, "_joint_hidden_buffer", (encoder_hidden_states, hidden_states), dim=1
                    )
                mod_shift, mod_scale, mod_gate = Flux2Modulation.split(temb_mod, 1)[0]
                if mod_shift.numel() != hidden_states.shape[-1]:
                    transformer._klein_pending_single_res = None
                    return fallback_fn(
                        hidden_states=hidden_states,
                        encoder_hidden_states=None,
                        temb_mod=temb_mod,
                        image_rotary_emb=image_rotary_emb,
                        joint_attention_kwargs=joint_attention_kwargs,
                        split_hidden_states=split_hidden_states,
                        text_seq_len=text_seq_len,
                    )
                if not hidden_states.is_contiguous():
                    hidden_states = hidden_states.contiguous()
                p_lin = self_blk.attn.to_qkv_mlp_proj
                pending = getattr(transformer, "_klein_pending_single_res", None)
                if pending is not None and has_chained_res_adaln:
                    transformer._klein_pending_single_res = None
                    h_prev, attn_prev, gate_prev = pending
                    hidden_states, block_scales, qdata = torch.ops.klein_fast.fused_gated_residual_adaln_to_nvfp4(
                        h_prev,
                        attn_prev,
                        gate_prev,
                        mod_shift,
                        mod_scale,
                        p_lin._klein_nvfp4_inv_act_scale,
                        float(self_blk.norm.eps),
                    )
                else:
                    block_scales, qdata = torch.ops.klein_fast.fused_adaln_to_nvfp4(
                        hidden_states,
                        mod_shift,
                        mod_scale,
                        p_lin._klein_nvfp4_inv_act_scale,
                        float(self_blk.norm.eps),
                    )
                projected = linear_forward_nvfp4_prequantized(
                    p_lin,
                    qdata,
                    block_scales,
                    p_lin._klein_nvfp4_static_output_scale,
                    tuple(hidden_states.shape[:2]),
                )
                kv_kw = joint_attention_kwargs or {}
                attn_output = self_blk.attn.processor.forward_from_projected(
                    self_blk.attn,
                    projected,
                    attention_mask=None,
                    image_rotary_emb=image_rotary_emb,
                    kv_cache=kv_kw.get("kv_cache"),
                    kv_cache_mode=kv_kw.get("kv_cache_mode"),
                    num_ref_tokens=int(kv_kw.get("num_ref_tokens", 0)),
                    num_txt_tokens=int(kv_kw.get("num_txt_tokens", 0)),
                )
                reuse_mode = getattr(transformer, "_klein_reuse_mode", "full")
                s2_rng = (getattr(transformer, "_klein_reuse_state", None) or {}).get("s2_range")
                can_defer_record = reuse_mode == "record" and (
                    s2_rng is None or (b_idx + 1 != s2_rng[0] and b_idx != s2_rng[1] - 1)
                )
                if (
                    has_chained_res_adaln
                    and not is_last
                    and not split_hidden_states
                    and (reuse_mode == "full" or can_defer_record)
                ):
                    transformer._klein_pending_single_res = (hidden_states, attn_output, mod_gate)
                    return hidden_states
                hidden_states = torch.ops.klein_fast.fused_gated_residual_add(
                    hidden_states,
                    attn_output,
                    mod_gate,
                )
                if split_hidden_states:
                    return hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]
                return hidden_states

            return _fused_single_forward

        block.forward = MethodType(_make_fused_single_forward(orig_forward, block_idx, is_last_single), block)
        patched += 1

    report = {"patched_blocks": patched, "validation": validation_report}
    transformer._klein_fused_single_adaln_report = report
    print(f"fused_single_block_adaln={json.dumps(report, sort_keys=True)}")
    return report


def install_single_block_residual_reuse(
    transformer: Any,
    *,
    step2_skip: int = 0,
    step3_skip: int = 0,
    step2_double_skip: int = 0,
    step2_residual_scale: float = 1.0,
    mdd_dc_damp: float = 1.0,
) -> dict[str, Any]:
    """Install CUDA-Graph-safe static block residual reuse for Steps 2 and/or 3.

    Step 1 records the centered block residual delta(s) into static GPU buffer(s).
    Step 2 / Step 3 reuse those delta(s) while keeping 100% of Step 1 and Step 4 untouched.
    """
    single_blocks = list(getattr(transformer, "single_transformer_blocks", ()))
    double_blocks = list(getattr(transformer, "transformer_blocks", ()))
    n_blocks = len(single_blocks)
    n_double = len(double_blocks)
    if (n_blocks == 0 and n_double == 0) or (step2_skip <= 0 and step3_skip <= 0 and step2_double_skip <= 0):
        return {"enabled": False, "step2_skip": 0, "step3_skip": 0, "step2_double_skip": 0}
    if step2_skip > n_blocks or step3_skip > n_blocks:
        raise ValueError(f"skip counts ({step2_skip}, {step3_skip}) exceed single blocks ({n_blocks})")
    if step2_double_skip > n_double:
        raise ValueError(f"step2_double_skip ({step2_double_skip}) exceeds double blocks ({n_double})")

    def _centered_range(total: int, skip: int) -> tuple[int, int] | None:
        if skip <= 0:
            return None
        start = (total - skip) // 2
        return (start, start + skip)

    s2_range = _centered_range(n_blocks, int(step2_skip))
    s3_range = _centered_range(n_blocks, int(step3_skip))
    # For double blocks, keep block 0 (first joint conditioning) and skip trailing/centered blocks.
    d2_range = (n_double - int(step2_double_skip), n_double) if step2_double_skip > 0 else None
    state: dict[str, Any] = {
        "s2_range": s2_range,
        "s3_range": s3_range,
        "d2_range": d2_range,
        "h_in_s2": None,
        "h_in_s3": None,
        "delta_s2": None,
        "delta_s3": None,
        "dbl_img_in": None,
        "dbl_enc_in": None,
        "delta_dbl_img": None,
        "delta_dbl_enc": None,
    }
    transformer._klein_reuse_state = state
    transformer._klein_reuse_mode = "full"

    def _ensure_buf(key: str, ref: torch.Tensor) -> torch.Tensor:
        buf = state[key]
        if buf is None or buf.shape != ref.shape or buf.dtype != ref.dtype or buf.device != ref.device:
            buf = torch.empty_like(ref)
            state[key] = buf
        return buf

    if d2_range is not None:
        for idx, block in enumerate(double_blocks):
            if not (d2_range[0] <= idx < d2_range[1]):
                continue
            orig_dbl_fwd = block.forward

            def _make_dbl_reuse_fwd(block_idx: int, inner_fwd: Callable):
                def _dbl_reuse_fwd(
                    self_blk,
                    hidden_states: torch.Tensor,
                    encoder_hidden_states: torch.Tensor,
                    temb_mod_img: torch.Tensor,
                    temb_mod_txt: torch.Tensor,
                    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
                    joint_attention_kwargs: dict[str, Any] | None = None,
                ):
                    mode = getattr(transformer, "_klein_reuse_mode", "full")
                    if mode == "reuse_s2":
                        if block_idx == d2_range[0]:
                            return (
                                encoder_hidden_states + state["delta_dbl_enc"],
                                hidden_states + state["delta_dbl_img"],
                            )
                        return encoder_hidden_states, hidden_states
                    if mode == "record" and block_idx == d2_range[0]:
                        state["dbl_enc_in"] = encoder_hidden_states
                        state["dbl_img_in"] = hidden_states
                    enc_out, img_out = inner_fwd(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb_mod_img=temb_mod_img,
                        temb_mod_txt=temb_mod_txt,
                        image_rotary_emb=image_rotary_emb,
                        joint_attention_kwargs=joint_attention_kwargs,
                    )
                    if mode == "record" and block_idx == d2_range[1] - 1:
                        d_enc = enc_out - state["dbl_enc_in"]
                        d_img = img_out - state["dbl_img_in"]
                        if mdd_dc_damp != 1.0:
                            d_img_mean = d_img.mean(dim=1, keepdim=True)
                            d_img = (d_img - d_img_mean) + mdd_dc_damp * d_img_mean
                        if step2_residual_scale != 1.0:
                            d_enc = d_enc * step2_residual_scale
                            d_img = d_img * step2_residual_scale
                        _ensure_buf("delta_dbl_enc", enc_out).copy_(d_enc)
                        _ensure_buf("delta_dbl_img", img_out).copy_(d_img)
                    return enc_out, img_out

                return _dbl_reuse_fwd

            block.forward = MethodType(_make_dbl_reuse_fwd(idx, orig_dbl_fwd), block)

    for idx, block in enumerate(single_blocks):
        in_s2 = s2_range is not None and s2_range[0] <= idx < s2_range[1]
        in_s3 = s3_range is not None and s3_range[0] <= idx < s3_range[1]
        if not in_s2 and not in_s3:
            continue
        orig_fwd = block.forward

        def _make_reuse_fwd(block_idx: int, inner_fwd: Callable):
            def _reuse_fwd(
                self_blk,
                hidden_states: torch.Tensor,
                encoder_hidden_states: torch.Tensor | None,
                temb_mod: torch.Tensor,
                image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
                joint_attention_kwargs: dict[str, Any] | None = None,
                split_hidden_states: bool = False,
                text_seq_len: int | None = None,
            ):
                mode = getattr(transformer, "_klein_reuse_mode", "full")
                if mode == "reuse_s2" and s2_range is not None and s2_range[0] <= block_idx < s2_range[1]:
                    if block_idx == s2_range[0]:
                        return hidden_states + state["delta_s2"]
                    return hidden_states
                if mode == "reuse_s3" and s3_range is not None and s3_range[0] <= block_idx < s3_range[1]:
                    if block_idx == s3_range[0]:
                        return hidden_states + state["delta_s3"]
                    return hidden_states

                if mode == "record":
                    if s2_range is not None and block_idx == s2_range[0]:
                        state["h_in_s2"] = hidden_states
                    if s3_range is not None and block_idx == s3_range[0]:
                        state["h_in_s3"] = hidden_states

                out = inner_fwd(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb_mod=temb_mod,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=joint_attention_kwargs,
                    split_hidden_states=split_hidden_states,
                    text_seq_len=text_seq_len,
                )

                if mode == "record":
                    if s2_range is not None and block_idx == s2_range[1] - 1:
                        buf = _ensure_buf("delta_s2", out)
                        d_s2 = out - state["h_in_s2"]
                        if mdd_dc_damp != 1.0:
                            d_s2_mean = d_s2.mean(dim=1, keepdim=True)
                            d_s2 = (d_s2 - d_s2_mean) + mdd_dc_damp * d_s2_mean
                        if step2_residual_scale != 1.0:
                            d_s2 = d_s2 * step2_residual_scale
                        buf.copy_(d_s2)
                    if s3_range is not None and block_idx == s3_range[1] - 1:
                        buf = _ensure_buf("delta_s3", out)
                        buf.copy_(out - state["h_in_s3"])
                return out

            return _reuse_fwd

        block.forward = MethodType(_make_reuse_fwd(idx, orig_fwd), block)

    report = {
        "enabled": True,
        "step2_skip": int(step2_skip),
        "step3_skip": int(step3_skip),
        "step2_double_skip": int(step2_double_skip),
        "step2_residual_scale": float(step2_residual_scale),
        "mdd_dc_damp": float(mdd_dc_damp),
        "s2_range": list(s2_range) if s2_range is not None else None,
        "s3_range": list(s3_range) if s3_range is not None else None,
        "d2_range": list(d2_range) if d2_range is not None else None,
    }
    transformer._klein_single_reuse_report = report
    print(f"single_block_residual_reuse={json.dumps(report, sort_keys=True)}")
    return report


def install_fused_double_block_adaln(transformer: Any) -> dict[str, Any]:
    """Fuse LayerNorm + AdaLN + NVFP4 quant + gated residual add across all 5 double blocks."""
    from cuda_kernels.sm120_nvfp4 import linear_forward_nvfp4_prequantized
    from diffusers.models.transformers.transformer_flux2 import Flux2Modulation

    double_blocks = list(getattr(transformer, "transformer_blocks", ()))
    patched = 0
    for block in double_blocks:
        attn = getattr(block, "attn", None)
        proc = getattr(attn, "processor", None)
        ff = getattr(block, "ff", None)
        ff_ctx = getattr(block, "ff_context", None)
        if attn is None or proc is None or ff is None or ff_ctx is None or not hasattr(proc, "forward_from_qkv"):
            continue
        req_linears = (
            getattr(attn, "to_qkv", None),
            getattr(attn, "to_added_qkv", None),
            getattr(ff, "linear_in", None),
            getattr(ff_ctx, "linear_in", None),
        )
        if any(
            lin is None
            or getattr(lin, "_klein_nvfp4_gemm_backend", None) != "cutlass-sm120"
            or getattr(lin, "_klein_nvfp4_dynamic_activation_scale", True)
            or not hasattr(lin, "_klein_nvfp4_inv_act_scale")
            or not hasattr(lin, "_klein_nvfp4_static_output_scale")
            for lin in req_linears
        ):
            continue

        orig_forward = block.forward

        def _make_fused_double_forward(fallback_fn):
            def _fused_double_forward(
                self_blk,
                hidden_states: torch.Tensor,
                encoder_hidden_states: torch.Tensor,
                temb_mod_img: torch.Tensor,
                temb_mod_txt: torch.Tensor,
                image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
                joint_attention_kwargs: dict[str, Any] | None = None,
            ):
                if (
                    image_rotary_emb is None
                    or joint_attention_kwargs
                    or hidden_states.dtype != torch.bfloat16
                    or encoder_hidden_states.dtype != torch.bfloat16
                ):
                    return fallback_fn(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb_mod_img=temb_mod_img,
                        temb_mod_txt=temb_mod_txt,
                        image_rotary_emb=image_rotary_emb,
                        joint_attention_kwargs=joint_attention_kwargs,
                    )
                (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Flux2Modulation.split(
                    temb_mod_img, 2
                )
                (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = Flux2Modulation.split(
                    temb_mod_txt, 2
                )
                if not hidden_states.is_contiguous():
                    hidden_states = hidden_states.contiguous()
                if not encoder_hidden_states.is_contiguous():
                    encoder_hidden_states = encoder_hidden_states.contiguous()

                eps_img = float(self_blk.norm1.eps)
                eps_txt = float(self_blk.norm1_context.eps)

                qkv_lin = self_blk.attn.to_qkv
                img_bs, img_qd = torch.ops.klein_fast.fused_adaln_to_nvfp4(
                    hidden_states, shift_msa, scale_msa, qkv_lin._klein_nvfp4_inv_act_scale, eps_img
                )
                image_qkv = linear_forward_nvfp4_prequantized(
                    qkv_lin, img_qd, img_bs, qkv_lin._klein_nvfp4_static_output_scale, tuple(hidden_states.shape[:2])
                )

                aqkv_lin = self_blk.attn.to_added_qkv
                txt_bs, txt_qd = torch.ops.klein_fast.fused_adaln_to_nvfp4(
                    encoder_hidden_states, c_shift_msa, c_scale_msa, aqkv_lin._klein_nvfp4_inv_act_scale, eps_txt
                )
                text_qkv = linear_forward_nvfp4_prequantized(
                    aqkv_lin,
                    txt_qd,
                    txt_bs,
                    aqkv_lin._klein_nvfp4_static_output_scale,
                    tuple(encoder_hidden_states.shape[:2]),
                )

                attn_output, context_attn_output = self_blk.attn.processor.forward_from_qkv(
                    self_blk.attn,
                    image_qkv,
                    text_qkv,
                    attention_mask=None,
                    image_rotary_emb=image_rotary_emb,
                )

                hidden_states = torch.ops.klein_fast.fused_gated_residual_add(
                    hidden_states, attn_output, gate_msa
                )
                ff_lin = self_blk.ff.linear_in
                ff_bs, ff_qd = torch.ops.klein_fast.fused_adaln_to_nvfp4(
                    hidden_states, shift_mlp, scale_mlp, ff_lin._klein_nvfp4_inv_act_scale, float(self_blk.norm2.eps)
                )
                ff_in = linear_forward_nvfp4_prequantized(
                    ff_lin, ff_qd, ff_bs, ff_lin._klein_nvfp4_static_output_scale, tuple(hidden_states.shape[:2])
                )
                ff_out_lin = self_blk.ff.linear_out
                if (
                    getattr(ff_out_lin, "_klein_nvfp4_gemm_backend", None) == "cutlass-sm120"
                    and not getattr(ff_out_lin, "_klein_nvfp4_dynamic_activation_scale", True)
                    and hasattr(ff_out_lin, "_klein_nvfp4_inv_act_scale")
                    and hasattr(ff_out_lin, "_klein_nvfp4_static_output_scale")
                    and hasattr(torch.ops, "klein_fast")
                    and hasattr(torch.ops.klein_fast, "fused_qwen_swiglu_to_nvfp4")
                ):
                    ffo_bs, ffo_qd = torch.ops.klein_fast.fused_qwen_swiglu_to_nvfp4(
                        ff_in, ff_out_lin._klein_nvfp4_inv_act_scale
                    )
                    ff_output = linear_forward_nvfp4_prequantized(
                        ff_out_lin, ffo_qd, ffo_bs, ff_out_lin._klein_nvfp4_static_output_scale, tuple(ff_in.shape[:-1])
                    )
                else:
                    ff_output = ff_out_lin(self_blk.ff.act_fn(ff_in))
                hidden_states = torch.ops.klein_fast.fused_gated_residual_add(
                    hidden_states, ff_output, gate_mlp
                )

                encoder_hidden_states = torch.ops.klein_fast.fused_gated_residual_add(
                    encoder_hidden_states, context_attn_output, c_gate_msa
                )
                cff_lin = self_blk.ff_context.linear_in
                cff_bs, cff_qd = torch.ops.klein_fast.fused_adaln_to_nvfp4(
                    encoder_hidden_states,
                    c_shift_mlp,
                    c_scale_mlp,
                    cff_lin._klein_nvfp4_inv_act_scale,
                    float(self_blk.norm2_context.eps),
                )
                cff_in = linear_forward_nvfp4_prequantized(
                    cff_lin,
                    cff_qd,
                    cff_bs,
                    cff_lin._klein_nvfp4_static_output_scale,
                    tuple(encoder_hidden_states.shape[:2]),
                )
                cff_out_lin = self_blk.ff_context.linear_out
                if (
                    getattr(cff_out_lin, "_klein_nvfp4_gemm_backend", None) == "cutlass-sm120"
                    and not getattr(cff_out_lin, "_klein_nvfp4_dynamic_activation_scale", True)
                    and hasattr(cff_out_lin, "_klein_nvfp4_inv_act_scale")
                    and hasattr(cff_out_lin, "_klein_nvfp4_static_output_scale")
                    and hasattr(torch.ops, "klein_fast")
                    and hasattr(torch.ops.klein_fast, "fused_qwen_swiglu_to_nvfp4")
                ):
                    cffo_bs, cffo_qd = torch.ops.klein_fast.fused_qwen_swiglu_to_nvfp4(
                        cff_in, cff_out_lin._klein_nvfp4_inv_act_scale
                    )
                    context_ff_output = linear_forward_nvfp4_prequantized(
                        cff_out_lin,
                        cffo_qd,
                        cffo_bs,
                        cff_out_lin._klein_nvfp4_static_output_scale,
                        tuple(cff_in.shape[:-1]),
                    )
                else:
                    context_ff_output = cff_out_lin(self_blk.ff_context.act_fn(cff_in))
                encoder_hidden_states = torch.ops.klein_fast.fused_gated_residual_add(
                    encoder_hidden_states, context_ff_output, c_gate_mlp
                )
                return encoder_hidden_states, hidden_states

            return _fused_double_forward

        block.forward = MethodType(_make_fused_double_forward(orig_forward), block)
        patched += 1

    report = {"patched_blocks": patched}
    transformer._klein_fused_double_adaln_report = report
    print(f"fused_double_block_adaln={json.dumps(report, sort_keys=True)}")
    return report


class _QwenFusedQKVSlice(torch.nn.Module):
    """Lightweight slice view over a shared fused QKV projection."""

    def __init__(self, parent_attn: Any, slot: dict[str, Any], start: int, end: int, is_first: bool, is_last: bool):
        super().__init__()
        self._parent_ref = [parent_attn]  # avoid registering cycle in nn.Module
        self._slot = slot
        self._start = int(start)
        self._end = int(end)
        self._is_first = bool(is_first)
        self._is_last = bool(is_last)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ptr = x.data_ptr()
        if not self._is_first and self._slot["key"] == ptr:
            qkv = self._slot["val"]
            if self._is_last:
                self._slot["key"] = None
                self._slot["val"] = None
        else:
            qkv = self._parent_ref[0].qkv_proj(x)
            if not self._is_last:
                self._slot["key"] = ptr
                self._slot["val"] = qkv
        return qkv[..., self._start : self._end]


def fuse_qwen3_qkv_and_gate_up(text_encoder_model: Any) -> dict[str, Any]:
    """Fuse Qwen3 [q,k,v] -> qkv_proj and [gate,up] -> gate_up_proj in NVFP4 (189 -> 108 GEMMs)."""
    from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
    from torchao.quantization import quantize_

    config = NVFP4DynamicActivationNVFP4WeightConfig(
        use_triton_kernel=True,
        use_dynamic_per_tensor_scale=True,
    )
    fused_qkv = 0
    fused_mlp = 0
    with torch.no_grad():
        for layer in getattr(text_encoder_model, "layers", ()):
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is not None and not hasattr(self_attn, "qkv_proj"):
                q_p = getattr(self_attn, "q_proj", None)
                k_p = getattr(self_attn, "k_proj", None)
                v_p = getattr(self_attn, "v_proj", None)
                if (
                    isinstance(q_p, torch.nn.Linear)
                    and isinstance(k_p, torch.nn.Linear)
                    and isinstance(v_p, torch.nn.Linear)
                    and isinstance(q_p.weight, NVFP4Tensor)
                    and isinstance(k_p.weight, NVFP4Tensor)
                    and isinstance(v_p.weight, NVFP4Tensor)
                    and q_p.bias is None
                    and k_p.bias is None
                    and v_p.bias is None
                ):
                    wq = q_p.weight.dequantize()
                    wk = k_p.weight.dequantize()
                    wv = v_p.weight.dequantize()
                    q_out, k_out, v_out = wq.shape[0], wk.shape[0], wv.shape[0]
                    fused = torch.nn.Linear(
                        q_p.in_features,
                        q_out + k_out + v_out,
                        bias=False,
                        device=wq.device,
                        dtype=wq.dtype,
                    )
                    fused.weight.copy_(torch.cat([wq, wk, wv], dim=0))
                    quantize_(fused, config)
                    self_attn.qkv_proj = fused
                    slot: dict[str, Any] = {"key": None, "val": None}
                    self_attn.q_proj = _QwenFusedQKVSlice(self_attn, slot, 0, q_out, True, False)
                    self_attn.k_proj = _QwenFusedQKVSlice(self_attn, slot, q_out, q_out + k_out, False, False)
                    self_attn.v_proj = _QwenFusedQKVSlice(
                        self_attn, slot, q_out + k_out, q_out + k_out + v_out, False, True
                    )
                    fused_qkv += 1

            mlp = getattr(layer, "mlp", None)
            if mlp is not None and not hasattr(mlp, "gate_up_proj"):
                g_p = getattr(mlp, "gate_proj", None)
                u_p = getattr(mlp, "up_proj", None)
                if (
                    isinstance(g_p, torch.nn.Linear)
                    and isinstance(u_p, torch.nn.Linear)
                    and isinstance(g_p.weight, NVFP4Tensor)
                    and isinstance(u_p.weight, NVFP4Tensor)
                    and g_p.bias is None
                    and u_p.bias is None
                ):
                    wg = g_p.weight.dequantize()
                    wu = u_p.weight.dequantize()
                    fused_gu = torch.nn.Linear(
                        g_p.in_features,
                        wg.shape[0] + wu.shape[0],
                        bias=False,
                        device=wg.device,
                        dtype=wg.dtype,
                    )
                    fused_gu.weight.copy_(torch.cat([wg, wu], dim=0))
                    quantize_(fused_gu, config)
                    mlp.gate_up_proj = fused_gu
                    del mlp.gate_proj
                    del mlp.up_proj

                    def _fused_gu_mlp_forward(self_mlp, x: torch.Tensor) -> torch.Tensor:
                        gu = self_mlp.gate_up_proj(x)
                        down_proj = self_mlp.down_proj
                        if (
                            getattr(down_proj, "_klein_nvfp4_gemm_backend", None) == "cutlass-sm120"
                            and not getattr(down_proj, "_klein_nvfp4_dynamic_activation_scale", True)
                            and hasattr(down_proj, "_klein_nvfp4_inv_act_scale")
                            and hasattr(down_proj, "_klein_nvfp4_static_output_scale")
                            and hasattr(torch.ops, "klein_fast")
                            and hasattr(torch.ops.klein_fast, "fused_qwen_swiglu_to_nvfp4")
                        ):
                            from cuda_kernels.sm120_nvfp4 import linear_forward_nvfp4_prequantized

                            bs, qd = torch.ops.klein_fast.fused_qwen_swiglu_to_nvfp4(
                                gu, down_proj._klein_nvfp4_inv_act_scale
                            )
                            return linear_forward_nvfp4_prequantized(
                                down_proj,
                                qd,
                                bs,
                                down_proj._klein_nvfp4_static_output_scale,
                                tuple(gu.shape[:-1]),
                            )
                        gate, up = gu.chunk(2, dim=-1)
                        return down_proj(self_mlp.act_fn(gate) * up)

                    mlp.forward = MethodType(_fused_gu_mlp_forward, mlp)
                    fused_mlp += 1

    report = {"fused_qkv_layers": fused_qkv, "fused_mlp_layers": fused_mlp}
    print(f"qwen3_weight_fusion={json.dumps(report, sort_keys=True)}")
    return report


def patch_qwen_text_encoder_for_speed(
    text_encoder_model: Any,
    *,
    gemm_backend: str = "cutlass-sm120",
    validate: bool = True,
    sequence_length: int = 512,
    static_activation_scales: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Patch Qwen3 NVFP4 linears with direct dispatch and shared QKV + MLP activation quantization."""
    report = patch_torchao_nvfp4_linear_dispatch(
        text_encoder_model,
        strict=True,
        validate=validate,
        gemm_backend=gemm_backend,
        static_activation_scales=static_activation_scales,
        default_production_rows=sequence_length,
    )
    from cuda_kernels.sm120_nvfp4 import (
        linear_forward_nvfp4_prequantized,
        linear_forward_prequantized,
        quantize_activation,
    )

    shared_mlp_layers = 0
    shared_qkv_layers = 0
    for layer in getattr(text_encoder_model, "layers", ()):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            gate_proj = getattr(mlp, "gate_proj", None)
            up_proj = getattr(mlp, "up_proj", None)
            down_proj = getattr(mlp, "down_proj", None)
            if (
                gate_proj is not None
                and up_proj is not None
                and down_proj is not None
                and gate_proj.bias is None
                and up_proj.bias is None
                and hasattr(gate_proj, "_klein_nvfp4_gemm_backend")
                and hasattr(up_proj, "_klein_nvfp4_gemm_backend")
            ):
                is_static_cutlass = (
                    not getattr(gate_proj, "_klein_nvfp4_dynamic_activation_scale", True)
                    and not getattr(up_proj, "_klein_nvfp4_dynamic_activation_scale", True)
                    and getattr(gate_proj, "_klein_nvfp4_gemm_backend", None) == "cutlass-sm120"
                    and getattr(up_proj, "_klein_nvfp4_gemm_backend", None) == "cutlass-sm120"
                    and hasattr(gate_proj, "_klein_nvfp4_inv_act_scale")
                    and hasattr(gate_proj, "_klein_nvfp4_static_output_scale")
                    and hasattr(up_proj, "_klein_nvfp4_static_output_scale")
                )
                if is_static_cutlass:
                    def _shared_mlp_forward_static(self_mlp, x: torch.Tensor) -> torch.Tensor:
                        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
                        leading = tuple(x.shape[:-1])
                        block_scales, qdata = torch.ops.ao.mslk_quantize_nvfp4(
                            x_2d, self_mlp.gate_proj._klein_nvfp4_inv_act_scale
                        )
                        gate = linear_forward_nvfp4_prequantized(
                            self_mlp.gate_proj,
                            qdata,
                            block_scales,
                            self_mlp.gate_proj._klein_nvfp4_static_output_scale,
                            leading,
                        )
                        up = linear_forward_nvfp4_prequantized(
                            self_mlp.up_proj,
                            qdata,
                            block_scales,
                            self_mlp.up_proj._klein_nvfp4_static_output_scale,
                            leading,
                        )
                        return self_mlp.down_proj(self_mlp.act_fn(gate) * up)

                    mlp.forward = MethodType(_shared_mlp_forward_static, mlp)
                    shared_mlp_layers += 1
                elif (
                    getattr(gate_proj, "_klein_nvfp4_dynamic_activation_scale", False)
                    and getattr(up_proj, "_klein_nvfp4_dynamic_activation_scale", False)
                ):
                    def _shared_mlp_forward_dyn(self_mlp, x: torch.Tensor) -> torch.Tensor:
                        qdata, block_scales, act_scale, leading = quantize_activation(x, dynamic_scale=True)
                        gate = linear_forward_prequantized(
                            self_mlp.gate_proj, qdata, block_scales, act_scale, leading
                        )
                        up = linear_forward_prequantized(
                            self_mlp.up_proj, qdata, block_scales, act_scale, leading
                        )
                        return self_mlp.down_proj(self_mlp.act_fn(gate) * up)

                    mlp.forward = MethodType(_shared_mlp_forward_dyn, mlp)
                    shared_mlp_layers += 1

        self_attn = getattr(layer, "self_attn", None)
        if self_attn is not None:
            q_proj = getattr(self_attn, "q_proj", None)
            k_proj = getattr(self_attn, "k_proj", None)
            v_proj = getattr(self_attn, "v_proj", None)
            if (
                isinstance(q_proj, torch.nn.Linear)
                and isinstance(k_proj, torch.nn.Linear)
                and isinstance(v_proj, torch.nn.Linear)
                and q_proj.bias is None
                and k_proj.bias is None
                and v_proj.bias is None
                and all(
                    getattr(m, "_klein_nvfp4_gemm_backend", None) == "cutlass-sm120"
                    for m in (q_proj, k_proj, v_proj)
                )
            ):
                is_static_qkv = all(
                    not getattr(m, "_klein_nvfp4_dynamic_activation_scale", True)
                    and hasattr(m, "_klein_nvfp4_inv_act_scale")
                    and hasattr(m, "_klein_nvfp4_static_output_scale")
                    for m in (q_proj, k_proj, v_proj)
                )
                cache_slot: dict[str, Any] = {"key": None}

                if is_static_qkv:
                    def _make_qkv_static_fwd(slot, is_first, is_last):
                        def _fwd(self_lin, x: torch.Tensor) -> torch.Tensor:
                            ptr = x.data_ptr()
                            if not is_first and slot["key"] == ptr:
                                qdata, block_scales, leading = slot["val"]
                                if is_last:
                                    slot["key"] = None
                                    slot["val"] = None
                            else:
                                x_2d = x.reshape(-1, x.shape[-1]).contiguous()
                                leading = tuple(x.shape[:-1])
                                block_scales, qdata = torch.ops.ao.mslk_quantize_nvfp4(
                                    x_2d, self_lin._klein_nvfp4_inv_act_scale
                                )
                                if not is_last:
                                    slot["key"] = ptr
                                    slot["val"] = (qdata, block_scales, leading)
                            return linear_forward_nvfp4_prequantized(
                                self_lin,
                                qdata,
                                block_scales,
                                self_lin._klein_nvfp4_static_output_scale,
                                leading,
                            )

                        return _fwd

                    q_proj.forward = MethodType(_make_qkv_static_fwd(cache_slot, True, False), q_proj)
                    k_proj.forward = MethodType(_make_qkv_static_fwd(cache_slot, False, False), k_proj)
                    v_proj.forward = MethodType(_make_qkv_static_fwd(cache_slot, False, True), v_proj)
                    shared_qkv_layers += 1
                elif all(
                    getattr(m, "_klein_nvfp4_dynamic_activation_scale", False)
                    for m in (q_proj, k_proj, v_proj)
                ):
                    def _make_qkv_dyn_fwd(slot, is_first, is_last):
                        def _fwd(self_lin, x: torch.Tensor) -> torch.Tensor:
                            ptr = x.data_ptr()
                            if not is_first and slot["key"] == ptr:
                                qdata, block_scales, act_scale, leading = slot["val"]
                                if is_last:
                                    slot["key"] = None
                                    slot["val"] = None
                            else:
                                qdata, block_scales, act_scale, leading = quantize_activation(
                                    x, dynamic_scale=True
                                )
                                if not is_last:
                                    slot["key"] = ptr
                                    slot["val"] = (qdata, block_scales, act_scale, leading)
                            return linear_forward_prequantized(
                                self_lin, qdata, block_scales, act_scale, leading
                            )

                        return _fwd

                    q_proj.forward = MethodType(_make_qkv_dyn_fwd(cache_slot, True, False), q_proj)
                    k_proj.forward = MethodType(_make_qkv_dyn_fwd(cache_slot, False, False), k_proj)
                    v_proj.forward = MethodType(_make_qkv_dyn_fwd(cache_slot, False, True), v_proj)
                    shared_qkv_layers += 1

    report["shared_mlp_act_quant_layers"] = shared_mlp_layers
    report["shared_qkv_act_quant_layers"] = shared_qkv_layers
    text_encoder_model._klein_nvfp4_dispatch_report = report
    return report


def install_fused_qwen_rmsnorm_nvfp4(text_encoder_model: Any, *, validate: bool = True) -> dict[str, Any]:
    """Fuse Qwen3 input_layernorm->qkv_proj and post_attention_layernorm->gate_up_proj NVFP4 quant (54 fusions)."""
    if not (hasattr(torch.ops, "klein_fast") and hasattr(torch.ops.klein_fast, "fused_rmsnorm_to_nvfp4")):
        return {"enabled": False, "reason": "klein_fast.fused_rmsnorm_to_nvfp4 unavailable"}
    from cuda_kernels.sm120_nvfp4 import linear_forward_nvfp4_prequantized

    patched_qkv = 0
    patched_mlp = 0
    val_report: dict[str, float] | None = None

    for idx, layer in enumerate(getattr(text_encoder_model, "layers", ())):
        in_ln = getattr(layer, "input_layernorm", None)
        self_attn = getattr(layer, "self_attn", None)
        qkv_proj = getattr(self_attn, "qkv_proj", None) if self_attn is not None else None
        if (
            in_ln is not None
            and qkv_proj is not None
            and hasattr(in_ln, "weight")
            and getattr(qkv_proj, "_klein_nvfp4_gemm_backend", None) == "cutlass-sm120"
            and not getattr(qkv_proj, "_klein_nvfp4_dynamic_activation_scale", True)
            and hasattr(qkv_proj, "_klein_nvfp4_inv_act_scale")
            and hasattr(qkv_proj, "_klein_nvfp4_static_output_scale")
        ):
            ln_w = in_ln.weight.detach().contiguous()
            ln_eps = float(getattr(in_ln, "variance_epsilon", getattr(in_ln, "eps", 1e-6)))
            if validate and val_report is None:
                with torch.no_grad():
                    x_test = torch.randn((1, 256, ln_w.shape[0]), device=ln_w.device, dtype=torch.bfloat16)
                    ref_y = qkv_proj(in_ln(x_test))
                    bs_t, qd_t = torch.ops.klein_fast.fused_rmsnorm_to_nvfp4(
                        x_test, ln_w, qkv_proj._klein_nvfp4_inv_act_scale, ln_eps
                    )
                    fused_y = linear_forward_nvfp4_prequantized(
                        qkv_proj, qd_t, bs_t, qkv_proj._klein_nvfp4_static_output_scale, (1, 256)
                    )
                    cos_v = float(
                        torch.nn.functional.cosine_similarity(
                            ref_y.float().flatten(), fused_y.float().flatten(), dim=0
                        ).item()
                    )
                    val_report = {"qkv_cos": round(cos_v, 6)}

            in_ln.forward = MethodType(lambda _self, x: x, in_ln)

            def _make_fused_qkv_fwd(w_buf: torch.Tensor, eps_val: float):
                def _fused_qkv_fwd(self_lin, x: torch.Tensor) -> torch.Tensor:
                    if not x.is_contiguous():
                        x = x.contiguous()
                    bs, qd = torch.ops.klein_fast.fused_rmsnorm_to_nvfp4(
                        x, w_buf, self_lin._klein_nvfp4_inv_act_scale, eps_val
                    )
                    return linear_forward_nvfp4_prequantized(
                        self_lin, qd, bs, self_lin._klein_nvfp4_static_output_scale, tuple(x.shape[:-1])
                    )

                return _fused_qkv_fwd

            qkv_proj.forward = MethodType(_make_fused_qkv_fwd(ln_w, ln_eps), qkv_proj)
            patched_qkv += 1

        post_ln = getattr(layer, "post_attention_layernorm", None)
        mlp = getattr(layer, "mlp", None)
        gu_proj = getattr(mlp, "gate_up_proj", None) if mlp is not None else None
        if (
            post_ln is not None
            and gu_proj is not None
            and hasattr(post_ln, "weight")
            and getattr(gu_proj, "_klein_nvfp4_gemm_backend", None) == "cutlass-sm120"
            and not getattr(gu_proj, "_klein_nvfp4_dynamic_activation_scale", True)
            and hasattr(gu_proj, "_klein_nvfp4_inv_act_scale")
            and hasattr(gu_proj, "_klein_nvfp4_static_output_scale")
        ):
            post_w = post_ln.weight.detach().contiguous()
            post_eps = float(getattr(post_ln, "variance_epsilon", getattr(post_ln, "eps", 1e-6)))
            post_ln.forward = MethodType(lambda _self, x: x, post_ln)

            def _make_fused_gu_fwd(w_buf: torch.Tensor, eps_val: float):
                def _fused_gu_fwd(self_lin, x: torch.Tensor) -> torch.Tensor:
                    if not x.is_contiguous():
                        x = x.contiguous()
                    bs, qd = torch.ops.klein_fast.fused_rmsnorm_to_nvfp4(
                        x, w_buf, self_lin._klein_nvfp4_inv_act_scale, eps_val
                    )
                    return linear_forward_nvfp4_prequantized(
                        self_lin, qd, bs, self_lin._klein_nvfp4_static_output_scale, tuple(x.shape[:-1])
                    )

                return _fused_gu_fwd

            gu_proj.forward = MethodType(_make_fused_gu_fwd(post_w, post_eps), gu_proj)
            patched_mlp += 1

    report = {
        "enabled": True,
        "patched_qkv_rmsnorm": patched_qkv,
        "patched_mlp_rmsnorm": patched_mlp,
        "validation": val_report,
    }
    print(f"qwen3_fused_rmsnorm_nvfp4={json.dumps(report, sort_keys=True)}")
    return report


def install_qwen_eager_cudagraph(text_encoder: Any) -> None:
    """Install a pure-CUDA-Graph replay wrapper for eager Qwen3 prompt encoding (no torch.compile)."""
    encoder = getattr(text_encoder, "model", text_encoder)
    cache: dict[tuple[int, int, tuple[int, ...]], dict[str, Any]] = {}
    disabled = {"flag": False}

    def _run_eager(input_ids, attention_mask, dtype, hidden_states_layers):
        output = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        out = torch.stack([output.hidden_states[k] for k in hidden_states_layers], dim=1)
        out = out.to(dtype=dtype)
        batch_size, num_channels, seq_len, hidden_dim = out.shape
        return out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)

    def _cg_forward(
        input_ids_cpu: torch.Tensor,
        attention_mask_cpu: torch.Tensor,
        *,
        dtype: torch.dtype,
        hidden_states_layers: tuple[int, ...] = (9, 18, 27),
    ) -> torch.Tensor:
        device = next(encoder.parameters()).device
        if disabled["flag"] or device.type != "cuda":
            return _run_eager(
                input_ids_cpu.to(device),
                attention_mask_cpu.to(device),
                dtype,
                hidden_states_layers,
            )

        key = (int(input_ids_cpu.shape[0]), int(input_ids_cpu.shape[1]), tuple(hidden_states_layers))
        entry = cache.get(key)
        if entry is None:
            static_ids = input_ids_cpu.to(device=device).clone()
            static_mask = attention_mask_cpu.to(device=device).clone()
            capture_stream = torch.cuda.Stream(device=device)
            current_stream = torch.cuda.current_stream(device=device)
            capture_stream.wait_stream(current_stream)
            try:
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        _ = _run_eager(static_ids, static_mask, dtype, hidden_states_layers)
                capture_stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture_stream):
                    static_out = _run_eager(static_ids, static_mask, dtype, hidden_states_layers)
                current_stream.wait_stream(capture_stream)
                entry = {
                    "graph": graph,
                    "static_ids": static_ids,
                    "static_mask": static_mask,
                    "pinned_ids": torch.empty_like(input_ids_cpu, pin_memory=True),
                    "pinned_mask": torch.empty_like(attention_mask_cpu, pin_memory=True),
                    "static_out": static_out,
                }
                cache[key] = entry
                print(f"qwen_eager_cudagraph=captured shape={key}")
                return static_out.clone()
            except Exception as exc:
                logger.warning("Qwen eager CUDA graph capture failed; falling back to eager: %s", exc)
                disabled["flag"] = True
                return _run_eager(static_ids, static_mask, dtype, hidden_states_layers)

        entry["pinned_ids"].copy_(input_ids_cpu)
        entry["pinned_mask"].copy_(attention_mask_cpu)
        entry["static_ids"].copy_(entry["pinned_ids"], non_blocking=True)
        entry["static_mask"].copy_(entry["pinned_mask"], non_blocking=True)
        entry["graph"].replay()
        return entry["static_out"].clone()

    text_encoder._klein_eager_cudagraph_fn = _cg_forward


def install_transformer_eager_cudagraph(transformer: Any) -> None:
    """Install a pure-CUDA-Graph replay wrapper for eager Flux2 transformer (no torch.compile).

    Supports decoupled multi-aspect bucketing:
    - Graphs are keyed by tensor shapes + reuse_mode so orientation pairs with the same
      total token count (e.g. 576x384 and 384x576, both 1728 image tokens) share one graph.
    - When ``transformer._klein_layout_tag`` changes on a shared graph, ``static_img_ids``
      and ``static_rope`` are refreshed in-place before replay (< 2 us) so 2D RoPE is
      always exact for every spatial layout.
    """
    orig_forward = transformer.forward
    transformer._klein_orig_forward = orig_forward
    cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    disabled = {"flag": False}
    stats: dict[str, Any] = {
        "captures": 0,
        "replays": 0,
        "layout_switches": 0,
        "captured_keys": [],
    }
    transformer._klein_cudagraph_cache = cache
    transformer._klein_cudagraph_stats = stats

    def _clone_nested(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.clone()
        if isinstance(obj, tuple):
            return tuple(_clone_nested(x) for x in obj)
        if isinstance(obj, list):
            return [_clone_nested(x) for x in obj]
        return obj

    def _copy_nested(dst: Any, src: Any) -> None:
        if isinstance(dst, torch.Tensor):
            dst.copy_(src)
        elif isinstance(dst, (tuple, list)):
            for d_item, s_item in zip(dst, src):
                _copy_nested(d_item, s_item)

    def _cg_transformer_forward(
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        guidance: Any = None,
        encoder_hidden_states: torch.Tensor | None = None,
        txt_ids: torch.Tensor | None = None,
        img_ids: torch.Tensor | None = None,
        joint_attention_kwargs: Any = None,
        return_dict: bool = False,
        rotary_embeddings: Any = None,
        kv_cache: Any = None,
        kv_cache_mode: str | None = None,
        num_ref_tokens: int = 0,
        ref_fixed_timestep: float = 0.0,
        **kwargs: Any,
    ):
        if (
            disabled["flag"]
            or guidance is not None
            or joint_attention_kwargs is not None
            or return_dict
            or encoder_hidden_states is None
            or txt_ids is None
            or img_ids is None
            or kwargs
            or hidden_states.device.type != "cuda"
        ):
            call_kwargs = dict(
                hidden_states=hidden_states,
                timestep=timestep,
                guidance=guidance,
                encoder_hidden_states=encoder_hidden_states,
                txt_ids=txt_ids,
                img_ids=img_ids,
                joint_attention_kwargs=joint_attention_kwargs,
                return_dict=return_dict,
                **kwargs,
            )
            if rotary_embeddings is not None:
                call_kwargs["rotary_embeddings"] = rotary_embeddings
            if kv_cache_mode is not None:
                call_kwargs["kv_cache"] = kv_cache
                call_kwargs["kv_cache_mode"] = kv_cache_mode
                call_kwargs["num_ref_tokens"] = num_ref_tokens
                call_kwargs["ref_fixed_timestep"] = ref_fixed_timestep
            return orig_forward(**call_kwargs)

        reuse_mode = getattr(transformer, "_klein_reuse_mode", "full")
        layout_tag = getattr(transformer, "_klein_layout_tag", None)
        key = (
            tuple(hidden_states.shape),
            tuple(encoder_hidden_states.shape),
            reuse_mode,
            kv_cache_mode,
            int(num_ref_tokens),
            rotary_embeddings is not None,
        )
        entry = cache.get(key)
        if entry is None:
            device = hidden_states.device
            static_hidden = hidden_states.clone()
            static_timestep = timestep.clone()
            static_enc = encoder_hidden_states.clone()
            static_txt_ids = txt_ids.clone()
            static_img_ids = img_ids.clone()
            static_rope = _clone_nested(rotary_embeddings) if rotary_embeddings is not None else None

            def _call_static():
                call_kwargs = dict(
                    hidden_states=static_hidden,
                    timestep=static_timestep,
                    guidance=None,
                    encoder_hidden_states=static_enc,
                    txt_ids=static_txt_ids,
                    img_ids=static_img_ids,
                    joint_attention_kwargs=None,
                    return_dict=False,
                )
                if static_rope is not None:
                    call_kwargs["rotary_embeddings"] = static_rope
                if kv_cache_mode is not None:
                    call_kwargs["kv_cache"] = kv_cache
                    call_kwargs["kv_cache_mode"] = kv_cache_mode
                    call_kwargs["num_ref_tokens"] = num_ref_tokens
                    call_kwargs["ref_fixed_timestep"] = ref_fixed_timestep
                return orig_forward(**call_kwargs)

            capture_stream = torch.cuda.Stream(device=device)
            current_stream = torch.cuda.current_stream(device=device)
            capture_stream.wait_stream(current_stream)
            try:
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        _ = _call_static()
                capture_stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture_stream):
                    out_tuple = _call_static()
                current_stream.wait_stream(capture_stream)
                static_out = out_tuple[0]
                static_kv_out = out_tuple[1] if len(out_tuple) > 1 else None
                entry = {
                    "graph": graph,
                    "static_hidden": static_hidden,
                    "static_timestep": static_timestep,
                    "static_enc": static_enc,
                    "static_txt_ids": static_txt_ids,
                    "static_img_ids": static_img_ids,
                    "static_rope": static_rope,
                    "last_layout_tag": layout_tag,
                    "static_out": static_out,
                    "static_kv_out": static_kv_out,
                }
                cache[key] = entry
                stats["captures"] += 1
                stats["captured_keys"].append(str(key))
                print(f"transformer_eager_cudagraph=captured shape={key} layout={layout_tag}")
                return (static_out, static_kv_out) if static_kv_out is not None else (static_out,)
            except Exception as exc:
                logger.warning("Transformer eager CUDA graph capture failed; falling back to eager: %s", exc)
                disabled["flag"] = True
                return _call_static()

        entry["static_hidden"].copy_(hidden_states)
        entry["static_timestep"].copy_(timestep)
        entry["static_enc"].copy_(encoder_hidden_states)
        if layout_tag is None or entry["last_layout_tag"] != layout_tag:
            entry["static_img_ids"].copy_(img_ids)
            if entry["static_rope"] is not None and rotary_embeddings is not None:
                _copy_nested(entry["static_rope"], rotary_embeddings)
            entry["last_layout_tag"] = layout_tag
            stats["layout_switches"] += 1
        entry["graph"].replay()
        stats["replays"] += 1
        if entry["static_kv_out"] is not None:
            return (entry["static_out"], entry["static_kv_out"])
        return (entry["static_out"],)

    transformer.forward = _cg_transformer_forward


def install_taef2_eager_cudagraph(vae: Any) -> None:
    """Capture pure CUDA graphs per shape for TAEF2 encoder/decoder in eager mode."""
    taesd = getattr(vae, "taesd", None)
    if taesd is None:
        return

    for sub_name in ("encoder", "decoder"):
        submod = getattr(taesd, sub_name, None)
        if submod is None:
            continue
        orig_fwd = submod.forward
        cache: dict[tuple[tuple[int, ...], torch.dtype], dict[str, Any]] = {}
        disabled = {"flag": False}

        def _make_wrapper(orig_fn, cg_cache, dis_flag, label):
            def _cg_fwd(x: torch.Tensor) -> torch.Tensor:
                if dis_flag["flag"] or x.device.type != "cuda":
                    return orig_fn(x)
                key = (tuple(x.shape), x.dtype)
                entry = cg_cache.get(key)
                if entry is None:
                    static_x = x.clone()
                    capture_stream = torch.cuda.Stream(device=x.device)
                    current_stream = torch.cuda.current_stream(device=x.device)
                    capture_stream.wait_stream(current_stream)
                    try:
                        with torch.cuda.stream(capture_stream):
                            for _ in range(2):
                                _ = orig_fn(static_x)
                        capture_stream.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=capture_stream):
                            static_out = orig_fn(static_x)
                        current_stream.wait_stream(capture_stream)
                        entry = {"graph": graph, "static_x": static_x, "static_out": static_out}
                        cg_cache[key] = entry
                        print(f"taef2_{label}_eager_cudagraph=captured shape={key[0]}")
                        return static_out.clone()
                    except Exception as exc:
                        logger.warning("TAEF2 %s CUDA graph capture failed: %s", label, exc)
                        dis_flag["flag"] = True
                        return orig_fn(x)
                entry["static_x"].copy_(x)
                entry["graph"].replay()
                return entry["static_out"].clone()

            return _cg_fwd

        submod.forward = _make_wrapper(orig_fwd, cache, disabled, sub_name)


def fuse_flux2_double_stream_attention_projections(transformer: Any) -> int:
    """
    Replace the double-stream Flux2Attention projection stacks with fused qkv / added-qkv
    modules when the block shape matches Diffusers Flux2Attention.

    This keeps the model semantics unchanged but collapses 6 GEMMs into 2 GEMMs per
    double-stream attention block, which is the biggest remaining linear overhead in the
    current checkpoint.
    """
    fused_blocks = 0
    for module in transformer.modules():
        if module.__class__.__name__ != "Flux2Attention":
            continue
        if not all(hasattr(module, name) for name in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj")):
            continue
        if getattr(module, "fused_projections", False):
            continue
        try:
            module.to_qkv = _make_fused_linear_from_linears([module.to_q, module.to_k, module.to_v])
            module.to_added_qkv = _make_fused_linear_from_linears(
                [module.add_q_proj, module.add_k_proj, module.add_v_proj]
            )
            module.fused_projections = True
            # Keep the original modules attached for state_dict compatibility but stop
            # the hot path from touching them through the fused projection branch.
            fused_blocks += 1
        except Exception:
            continue
    if fused_blocks:
        print(f"flux2_double_stream_attention_fused_blocks={fused_blocks}")
    return fused_blocks


def _benchmark_attention_backends(
    transformer: Any,
    *,
    allow_approximate_attention: bool,
) -> tuple[str, dict[str, Any]]:
    import flashinfer

    from cuda_kernels.flashinfer_attention import (
        FLASHINFER_ATTENTION_BACKEND,
        FLASHINFER_FP16_REDUCTION_ATTENTION_BACKEND,
        FLASHINFER_NVFP4_ATTENTION_BACKEND,
        flashinfer_exact_attention,
        flashinfer_fp16_reduction_attention,
        flashinfer_nvfp4_attention,
    )
    from diffusers.models.attention_dispatch import dispatch_attention_fn

    sequence = 2240
    heads = 24
    head_dim = 128
    device = next(transformer.parameters()).device
    generator = torch.Generator(device=device).manual_seed(0)
    query = torch.randn(
        (1, sequence, heads, head_dim),
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    key = torch.randn(
        query.shape,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    value = torch.randn(
        query.shape,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )

    def benchmark_call(callable_fn: Callable[[], torch.Tensor]) -> tuple[float, list[float]]:
        for _ in range(5):
            callable_fn()
        samples = []
        for _ in range(5):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                callable_fn()
            end.record()
            end.synchronize()
            samples.append(float(start.elapsed_time(end) / 20.0))
        return statistics.median(samples), samples

    with torch.inference_mode():
        reference = dispatch_attention_fn(query, key, value, backend="native").detach().clone()
    results: list[dict[str, Any]] = []
    valid: list[tuple[float, str]] = []
    flashinfer_processor_types = {
        "KleinFusedQKVPackingProcessor",
        "KleinFusedSingleQKVPackingProcessor",
    }
    flashinfer_processor_count = sum(
        1
        for module in transformer.modules()
        if getattr(module, "processor", None).__class__.__name__
        in flashinfer_processor_types
    )
    candidate_calls: list[tuple[str, Callable[[], torch.Tensor]]] = [
        ("native", lambda: dispatch_attention_fn(query, key, value, backend="native")),
        ("_flash_3", lambda: dispatch_attention_fn(query, key, value, backend="_flash_3")),
    ]
    if flashinfer_processor_count == 25:
        candidate_calls.append(
            (
                FLASHINFER_ATTENTION_BACKEND,
                lambda: flashinfer_exact_attention(query, key, value),
            )
        )
    if allow_approximate_attention and flashinfer_processor_count == 25:
        candidate_calls.extend(
            [
                (
                    FLASHINFER_FP16_REDUCTION_ATTENTION_BACKEND,
                    lambda: flashinfer_fp16_reduction_attention(query, key, value),
                ),
                (
                    FLASHINFER_NVFP4_ATTENTION_BACKEND,
                    lambda: flashinfer_nvfp4_attention(query, key, value),
                ),
            ]
        )

    approximate_limits = {
        FLASHINFER_FP16_REDUCTION_ATTENTION_BACKEND: (0.05, 0.995),
        FLASHINFER_NVFP4_ATTENTION_BACKEND: (0.15, 0.98),
    }
    for candidate, callable_fn in candidate_calls:
        try:
            with torch.inference_mode():
                output = callable_fn().detach().clone()
            output_f32 = output.float()
            reference_f32 = reference.float()
            relative_l2 = float(
                torch.linalg.vector_norm(output_f32 - reference_f32)
                / torch.linalg.vector_norm(reference_f32).clamp_min(1e-12)
            )
            cosine = float(
                torch.nn.functional.cosine_similarity(
                    output_f32.flatten(), reference_f32.flatten(), dim=0
                )
            )
            is_approximate = candidate in approximate_limits
            relative_l2_limit, cosine_limit = approximate_limits.get(candidate, (0.01, 0.999))
            parity = bool(
                torch.isfinite(output_f32).all()
                and relative_l2 <= relative_l2_limit
                and cosine >= cosine_limit
            )
            median_ms, samples_ms = benchmark_call(callable_fn)
            if parity:
                valid.append((median_ms, candidate))
            results.append(
                {
                    "backend": candidate,
                    "median_ms": median_ms,
                    "samples_ms": samples_ms,
                    "relative_l2": relative_l2,
                    "cosine": cosine,
                    "parity": parity,
                    "approximate": is_approximate,
                    "relative_l2_limit": relative_l2_limit,
                    "cosine_limit": cosine_limit,
                    "error": None,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "backend": candidate,
                    "median_ms": None,
                    "samples_ms": [],
                    "relative_l2": None,
                    "cosine": None,
                    "parity": False,
                    "approximate": candidate in approximate_limits,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    native_result = next(item for item in results if item["backend"] == "native")
    if native_result["median_ms"] is None:
        raise RuntimeError(f"native attention benchmark failed: {native_result}")
    fastest_ms, fastest_backend = min(valid)
    selected = (
        fastest_backend
        if fastest_backend != "native" and fastest_ms <= native_result["median_ms"] * 0.95
        else "native"
    )
    compile_probe = None
    flashinfer_backends = {
        FLASHINFER_ATTENTION_BACKEND: flashinfer_exact_attention,
        FLASHINFER_FP16_REDUCTION_ATTENTION_BACKEND: flashinfer_fp16_reduction_attention,
        FLASHINFER_NVFP4_ATTENTION_BACKEND: flashinfer_nvfp4_attention,
    }
    if selected in flashinfer_backends:
        try:
            selected_attention_fn = flashinfer_backends[selected]
            compiled = torch.compile(
                selected_attention_fn,
                mode="reduce-overhead",
                fullgraph=True,
                dynamic=False,
            )
            with torch.inference_mode():
                compiled_output = compiled(query, key, value).detach().clone()
                compiled(query, key, value)
            compiled_f32 = compiled_output.float()
            relative_l2 = float(
                torch.linalg.vector_norm(compiled_f32 - reference.float())
                / torch.linalg.vector_norm(reference.float()).clamp_min(1e-12)
            )
            cosine = float(
                torch.nn.functional.cosine_similarity(
                    compiled_f32.flatten(), reference.float().flatten(), dim=0
                )
            )
            relative_l2_limit, cosine_limit = approximate_limits.get(selected, (0.01, 0.999))
            if relative_l2 > relative_l2_limit or cosine < cosine_limit:
                raise RuntimeError(
                    f"compiled attention parity failed relative_l2={relative_l2} cosine={cosine}"
                )
            compile_probe = {
                "accepted": True,
                "relative_l2": relative_l2,
                "cosine": cosine,
                "error": None,
            }
        except Exception as exc:
            selected = "native"
            compile_probe = {
                "accepted": False,
                "relative_l2": None,
                "cosine": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    report = {
        "shape": [1, sequence, heads, head_dim],
        "results": results,
        "selected": selected,
        "minimum_required_speedup": 1.05,
        "allow_approximate_attention": allow_approximate_attention,
        "flashinfer_processor_count": flashinfer_processor_count,
        "flashinfer_version": str(getattr(flashinfer, "__version__", "unknown")),
        "compile_probe": compile_probe,
    }
    transformer._klein_attention_selection_report = report
    logger.info("attention backend selection: %s", report)
    return selected, report


def _set_flashinfer_attention_backend(transformer: Any, backend: str) -> int:
    patched = 0
    for module in transformer.modules():
        processor = getattr(module, "processor", None)
        if processor is not None and processor.__class__.__name__ in {
            "KleinFusedQKVPackingProcessor",
            "KleinFusedSingleQKVPackingProcessor",
        }:
            processor._attention_backend = backend
            patched += 1
    if patched != 25:
        raise RuntimeError(f"expected 25 Klein attention processors, patched {patched}")
    return patched


def apply_attention_backend(
    pipe: Any,
    backend: str = "sage",
    *,
    allow_approximate_attention: bool = False,
) -> str | None:
    """
    Set the transformer attention backend. Nothing is automatic: you must call this
    after loading the pipeline; installing flash-attn or sage alone is not enough.

    backend: "sage" | "native" | "_flash_3" | "fa3" (alias for _flash_3) | "auto".
    - "auto": benchmark backends at Klein's production attention shape and
      select a numerically valid candidate only when it is at least 5% faster.
      Approximate candidates participate only when explicitly allowed.
    - Otherwise set the given backend (after resolving aliases).

    Returns the backend name that was set, or None if the transformer does not
    support set_attention_backend or all candidates failed (auto).
    """
    if not hasattr(pipe.transformer, "set_attention_backend"):
        return None
    resolved = (backend or "").strip().lower()
    if resolved in {"cudnn", "cudnn-sdpa", "cudnn_attention"}:
        try:
            torch.backends.cuda.enable_cudnn_sdp(True)
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(False)
            pipe.transformer.set_attention_backend("native")
            logger.info("forced exact cuDNN SDPA attention backend")
            return "cudnn-sdpa"
        except Exception as exc:
            logger.warning("cuDNN SDPA attention backend unavailable: %s", exc)
            return None
    resolved = ATTENTION_BACKEND_ALIASES.get(resolved, resolved)
    if resolved == "auto":
        selected, report = _benchmark_attention_backends(
            pipe.transformer,
            allow_approximate_attention=allow_approximate_attention,
        )
        if selected.startswith("flashinfer-"):
            patched = _set_flashinfer_attention_backend(pipe.transformer, selected)
            report["patched_processors"] = patched
        else:
            pipe.transformer.set_attention_backend(selected)
        print(f"attention_backend_selection={json.dumps(report, sort_keys=True)}")
        return selected
    try:
        pipe.transformer.set_attention_backend(resolved)
        return resolved
    except Exception:
        return None


def apply_transformer_compile(
    pipe: Any,
    *,
    disable_cudagraphs: bool = True,
    mode: str = "reduce-overhead",
) -> None:
    """
    Compile the pipeline transformer with torch.compile. Works with or without cache-dit.
    If cache-dit is enabled (pipe._cache_dit_mod), calls set_compile_configs() first so
    cache and compile interoperate correctly. First run after this will be slow (compilation).

    Defaults mirror flux-stream-editor: disable_cudagraphs=True (options triton.cudagraphs=False),
    mode="reduce-overhead" when cudagraphs are enabled. PyTorch recommends "reduce-overhead" for
    inference (reduces Python overhead; "max-autotune" compiles longer for marginal gain).
    """
    if getattr(pipe, "_cache_dit_mod", None) is not None:
        pipe._cache_dit_mod.set_compile_configs()
    kwargs = {"fullgraph": False}
    if disable_cudagraphs:
        kwargs["options"] = {"triton.cudagraphs": False}
    else:
        kwargs["mode"] = mode
    pipe.transformer = torch.compile(pipe.transformer, **kwargs)


def enable_cuda_denoiser_op(
    pipe: Any,
    op_path: str = "klein_cuda.denoise_step",
    *,
    expected_hidden_tokens: int | None = None,
    enforce_cfg1: bool = False,
) -> None:
    """
    Register a torch.ops-backed CUDA denoiser callback for pipeline denoising.

    Expected op signature:
      denoise_step(hidden_states, timestep, encoder_hidden_states, txt_ids, img_ids) -> noise_pred

    Args:
      expected_hidden_tokens: Optional sequence-length guard for fixed-shape inference.
      enforce_cfg1: If True, reject the "uncond" path (requires guidance_scale == 1.0).
    """
    if not hasattr(pipe, "set_cuda_denoiser"):
        raise AttributeError("Pipeline does not support custom CUDA denoiser registration")
    namespace, op_name = op_path.rsplit(".", 1)
    op_ns = getattr(torch.ops, namespace, None)
    if op_ns is None:
        raise RuntimeError(f"torch.ops namespace not found: {namespace}")
    op = getattr(op_ns, op_name, None)
    if op is None:
        raise RuntimeError(f"torch.ops op not found: {op_path}")

    def _denoiser(
        *,
        transformer: Any,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        txt_ids: torch.Tensor,
        img_ids: torch.Tensor,
        joint_attention_kwargs: dict[str, Any] | None,
        context: str,
    ) -> torch.Tensor:
        del transformer, joint_attention_kwargs
        if enforce_cfg1 and context == "uncond":
            raise RuntimeError("CUDA denoiser configured with enforce_cfg1=True but uncond path was requested")
        if expected_hidden_tokens is not None and hidden_states.shape[1] != expected_hidden_tokens:
            raise RuntimeError(
                f"CUDA denoiser expected hidden token length {expected_hidden_tokens}, got {hidden_states.shape[1]}",
            )
        out = op(hidden_states, timestep / 1000, encoder_hidden_states, txt_ids, img_ids)
        if out.shape != hidden_states.shape:
            raise RuntimeError(
                f"CUDA denoiser output shape mismatch: expected {tuple(hidden_states.shape)}, got {tuple(out.shape)}",
            )
        return out

    pipe.set_cuda_denoiser(_denoiser, name=op_path)
