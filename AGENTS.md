# Repository Operating Instructions (`klein4b-108ms-repro` / `v3-65ms-clean`)

## Production Scope

This repository packages **Klein Fastest** (`klein_fastest/`): full-resolution, 4-step eager FLUX.2 Klein 4B image editing (**~64–65 ms** uncached new-prompt end-to-end latency on NVIDIA RTX PRO 6000 Blackwell `SM120`, `compile_graphs=False`).

- **Approved production schedule (`v3-65ms-clean`):** Step 1 Full | Step 2 Full (`s2_skip=0`) | Step 3 Delta Reuse | Step 4 Full (`s4_skip=0`).
- **NVFP4 static scales:** Loaded in `0 ms` from `klein_fastest/calibrated_static_nvfp4_scales.json` (calibrated across 17 diverse images × 34 prompts = 136 full-res passes, `1.15×` headroom, per-tensor and shape-independent across all aspect buckets).
- **Decoupled aspect-ratio bucketing:** Defined in `klein_fastest/buckets.py` (`9` area-matched buckets collapsing into `4` token counts, extensible via `BucketRegistry.register(...)`). See `docs/DECOUPLED_BUCKETING.md`.

## Mandatory Guardrails

1. **Never reduce `max_sequence_length` below `256`** — shorter sequence lengths degrade background/scene fidelity.
2. **Never skip Step 4 blocks** — Step-4 skipping degrades faces and fine object geometry.
3. **Do not re-introduce SelfLift / low-res steps 1–3** — permanently rejected for production quality.
4. **Preserve multi-aspect CUDA graph & RoPE invariants:**
   - `_get_rotary_embeddings_cached` (`klein_fastest/flux_pipeline.py`) MUST keep `cache_tag=(gh_out, gw_out, gh_ref, gw_ref)`.
   - `install_transformer_eager_cudagraph` (`klein_fastest/optimizations.py`) MUST refresh `static_img_ids` and `static_rope` when `_klein_layout_tag` changes on a shared-shape graph.
   - `_install_multistep_reuse` (`klein_fastest/step_reuse.py`) MUST keep delta buffers keyed by `(key, shape, dtype, device)` in `state["buffers"]`.
5. **Keep `klein_fastest/buckets.py` pure stdlib at import time** so CPU services and unit tests work without importing PyTorch/PIL.

## Verification Commands

```bash
# Fast CPU unit tests
python3 -m unittest discover -s tests -v

# Live Modal RTX-PRO-6000 multi-aspect + decoupled verification
modal run --detach benchmarks/modal_app.py --decoupled-verify --run-tag decoupled_verify
```

## Hygiene Rules

- Keep active production docs in `docs/`; place historical experiment logs in `archive/docs/`.
- Never commit model weights, Modal Volumes, `.nsys-rep`/`.sqlite`/trace files, or secrets (`HF_TOKEN`).
- Stop any failing Modal app immediately (`modal app stop <APP_ID>`).
