# Repository Operating Instructions (`Yuvrajxms09/Fast-Klein4B-Latest` / `v3-65ms-clean`)

## 1. Production Scope

This repository (`https://github.com/Yuvrajxms09/Fast-Klein4B-Latest`) packages **Klein Fastest** (`klein_fastest/`): full-resolution, 4-step eager FLUX.2 Klein 4B image editing (**~64–65 ms** at `384p`, **~77 ms** at `480p` w/ `384p` ref, **~135–151 ms** at `720p` w/ `384p`/`480p` ref; uncached new-prompt end-to-end latency on NVIDIA RTX PRO 6000 Blackwell `SM120`, `compile_graphs=False`).

- **Approved production schedule (`v3-65ms-clean`):** Step 1 Full | Step 2 Full (`s2_skip=0`) | Step 3 Delta Reuse | Step 4 Full (`s4_skip=0`).
- **NVFP4 static scales:** Loaded in `0 ms` from `klein_fastest/calibrated_static_nvfp4_scales.json` (calibrated across 17 diverse images × 34 prompts = 136 full-res passes, `1.15×` headroom, per-tensor and shape-independent across all aspect buckets; `+10.64 ms` faster than runtime dynamic NVFP4 at `75.36 ms` with visually tied quality across 26 facial/darkness prompts).
- **Decoupled aspect-ratio & tier bucketing:** Defined in `klein_fastest/buckets.py` (`384p`, `480p`, `720p` tiers × `9` area-matched buckets each, default `output_spec="576x384"`, `ref_tier="384p"`, extensible via `BucketRegistry.register(...)`; `SM120_NVFP4_MAX_ROWS=8192`). See `docs/DECOUPLED_BUCKETING.md` and `docs/HIGHRES_BENCHMARKS.md`.
- **Attention backend:** `SageAttention 2.2.0` (`NHD`, `cos=0.9992`). Do **not** replace with `SageAttention 3` FP4 for image resolutions `≤ 720p` — verified slower (`+8.2` to `+17.7 ms`) and lower cosine (`0.9813`) even at `S=6,376` (`ap-orCnt3WHQFUhMRpt0y1fqC`).
- **Rejected / Out-of-Scope (Do Not Re-Test):** SelfLift / low-res steps 1–3 (`288×192`), SpotEdit, `max_sequence_length < 256`, Step-4 block skipping, `SageAttention 3` FP4 for `≤ 720p`, `torch.compile`, and 1-GPU speculative step parallelism (sequential 4-step dependency makes it slower on 1 GPU).

## 2. How to Add New Resolution Buckets (Agent Playbook)

1. **Register the bucket** in `DEFAULT_BUCKETS` (`klein_fastest/buckets.py`) or at runtime via `registry.register(name, width, height)` (both dimensions must be multiples of `16`).
2. **CUDA graph capture requires zero code changes:**
   - Buckets sharing an existing token count (`841`, `850`, `858`, `864`) automatically share existing transformer CUDA graphs via in-place `static_img_ids`/`static_rope` refresh (`< 2 µs`).
   - Buckets with a new token count automatically capture CUDA graphs on their first call (~200–300 ms one-time) and replay thereafter.
   - To eliminate first-request capture latency in production, pass the new `((ref_w, ref_h), (out_w, out_h))` pairs to `warmup_bucket_pairs(pipe, pairs)` in `klein_fastest/pipeline.py`.
3. **No NVFP4 re-calibration needed** (static scales are per-tensor and shape-independent).
4. **SM120 row ceiling (`8192`):** `validate_bucket_pair` enforces `256 + out_tokens + ref_tokens <= 8192` (covering all `384p`, `480p`, and `720p` matched & decoupled buckets). If adding `1080p` buckets exceeding `8192` total rows, raise `max_rows` in `cuda_kernels/sm120_nvfp4.py:prepare_linear` and pass the same `max_rows` to `prepare_decoupled_for_klein`.

## 3. Mandatory Guardrails (Do Not Break)

1. **Never reduce `max_sequence_length` below `256`** — shorter sequence lengths degrade background/scene fidelity.
2. **Never skip Step 4 blocks** — Step-4 skipping degrades faces and fine object geometry.
3. **Do not re-introduce SelfLift / low-res steps 1–3** — permanently rejected for production quality.
4. **Preserve multi-aspect CUDA graph & RoPE invariants:**
   - `_get_rotary_embeddings_cached` (`klein_fastest/flux_pipeline.py`) MUST keep `cache_tag=(gh_out, gw_out, gh_ref, gw_ref)`.
   - `install_transformer_eager_cudagraph` (`klein_fastest/optimizations.py`) MUST refresh `static_img_ids` and `static_rope` when `_klein_layout_tag` changes on a shared-shape graph, and key on `rotary_embeddings is not None`.
   - `_install_multistep_reuse` (`klein_fastest/step_reuse.py`) MUST keep delta buffers keyed by `(key, shape, dtype, device)` in `state["buffers"]`.
   - `_prepare_denoiser_inputs` / `_prepare_denoiser_ids` (`klein_fastest/flux_pipeline.py`) MUST keep buffers keyed by shape/dtype/device.
5. **Keep `klein_fastest/` zero-Modal and `klein_fastest/buckets.py` pure stdlib at import time** (use PEP 562 lazy exports in `klein_fastest/__init__.py` for heavy `torch`/`PIL` symbols).

## 4. Verification & Deployment Checklist

```bash
# 1. Fast CPU unit tests
python3 -m unittest discover -s tests -v

# 2. Live Modal RTX-PRO-6000 multi-aspect + decoupled verification
modal run --detach benchmarks/modal_app.py --decoupled-verify --run-tag decoupled_verify

# 3. Re-deploy Modal app whenever klein_fastest/ or benchmarks/modal_app.py changes
modal deploy benchmarks/modal_app.py
```

## 5. Repository Organization Rules

- **Core library (`klein_fastest/`):** Production runtime only — no Modal imports, no throwaway scripts.
- **Kernels (`cuda_kernels/`):** Custom SM120 Blackwell CUDA/Triton kernels.
- **Benchmarks & Deployment (`benchmarks/`):** Modal app (`modal_app.py`) and runtime image (`modal_runtime.py`).
- **Active docs (`docs/`):** Current production documentation only; move historical research/profiling logs to `archive/docs/`.
- **Unit tests (`tests/`):** Fast CPU-runnable tests covering bucketing, validation, and public API contracts.
- Never commit model weights, Modal Volumes, `.nsys-rep`/`.sqlite`/trace files, or secrets (`HF_TOKEN`).
- Stop any failing Modal app immediately (`modal app stop <APP_ID>`).
