# FLUX.2 Klein 4B — ~65 ms Full-Resolution 4-Step Eager Inference (`V3_65ms`)

Production-ready, full-resolution (`576×384`) **4-step eager** FLUX.2 Klein 4B editing pipeline running at **~65 ms uncached new-prompt E2E latency** on an NVIDIA **RTX PRO 6000 Blackwell (SM120)** GPU via Modal.

- **`compile_graphs=False`** (0 s compile, pure eager + manual `torch.cuda.CUDAGraph` replay)
- **No SelfLift, no low-resolution steps, no DCT rewind**
- **`576×384`, 4 steps, `guidance_scale=1.0`, `seed=0`, `max_sequence_length=256`**
- Primary metric: **uncached new-prompt E2E wall latency** (includes Qwen3 prompt encoding, TAEF2 image encoding, 4 denoiser/scheduler steps, TAEF2 decode, and PIL output; excludes startup, weight loading, warmup, and network transfer).

---

## Finalized Production Configurations

Verified across **83 prompts** on RTX PRO 6000 Blackwell:

| Preset | Status | Step Schedule | 29-Prompt (7-img) Mean / Median | 24-Prompt (6-face) Mean / Median | 30-Prompt (Rem/Rep/Add) Mean / Median | Avg PSNR vs Baseline |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **`V3_65ms`** (`fix2_step3_reuse`) | **Current Best (Default)** | Step 1 Full · Step 2 Full · Step 3 Reused (`1.35 ms`) · Step 4 Full | `65.89 / 65.55 ms` | `65.58 / 65.42 ms` | **`64.76 / 64.69 ms`** | **`25.46 dB`** |
| **`V2_61ms`** (`c1_s2_6_s4_0`) | **Second Best (Fast Alt)** | Step 1 Full · Step 2 `30%` single skip (`6/20`) · Step 3 Reused · Step 4 Full | `61.40 / 60.74 ms` | `61.27 / 61.20 ms` | `61.00 / 60.99 ms` | `23.32 dB` |
| **`V0_baseline_82ms`** | Zero-Skip Reference | Steps 1, 2, 3, 4 100% Full | `81.69 / 81.48 ms` | — | — | `ref` |

> **Rejected:** `V1_57ms` (`58.75 ms`, `21.75 dB`) and all `<60 ms` Step-4 skipping configs (degrade faces, blur edits, and weaken physics/geometry), `SelfLift` (`18.72 dB`), and `torch.compile` (causes 27 Dynamo graph breaks on fused Qwen3 slices).

Verified Modal App IDs:
- 29-prompt 7-image suite: `ap-idX4FQvlo6k26HQb7kLprP`
- 24-prompt 6-face suite: `ap-LiLDvUrWFA1YDS31LRdFxV`
- 30-prompt Removal/Replacement/Addition suite: `ap-7STayBrpWFOL1yoiqimcjE`

---

## Key Optimizations Included

1. **CUTLASS SM120 NVFP4 (`cuda_kernels/sm120_nvfp4.cu`, `cache_dit_klein.py`)**
   - 100% CUTLASS SM120 W4A4 NVFP4 linear dispatch (`1.15×` selection margin) across all 89 transformer NVFP4 linears and Qwen3 linears, with static activation scales (`1.05×` transformer, `1.10×` Qwen3).
2. **Custom Blackwell Fused CUDA Kernels (`cuda_kernels/sm120_fast_ops.cu`)**
   - `fused_rmsnorm_to_nvfp4` (54 Qwen3 RMSNorm → NVFP4 fusions)
   - `fused_qwen_swiglu_to_nvfp4` (Qwen3 SwiGLU → NVFP4)
   - `fused_double_block_adaln` (5/5 double blocks patched)
   - `fused_gated_residual_adaln_to_nvfp4` (chained single-block residual + AdaLN + NVFP4)
3. **Attention & Text Encoder (`cuda_kernels/triton_qkv.py`, `cache_dit_klein.py`, `klein_pipeline.py`)**
   - `SageAttention 2.2.0` (`SAGE_ATTENTION_BACKEND`) on transformer attention blocks
   - Fused Qwen3 QKV & gate-up projections (`fuse_qwen3_qkv_and_gate_up`), Qwen3 truncated to Klein layers with LM head bypassed, cached constant `text_ids`
4. **TAEF2 VAE & ComfyUI-Exact Preprocessing (`taef2_vae.py`, `comfy_image_preprocess.py`)**
   - TAEF2 VAE in `channels_last` memory format
   - Exact standalone port of ComfyUI `LoadImage` / `ImageScale` / `common_upscale` (`max_abs_diff=0.0`)
5. **Eager CUDAGraph Replay & Step-3 Reuse (`cache_dit_klein.py`, `sweep_6configs_step_skip.py`)**
   - Manual `torch.cuda.CUDAGraph` replay for Qwen3, Transformer, and TAEF2
   - Step-3 residual reuse (`d2=[1,5]`, `s2=[0,20]`, `1.35 ms`) while keeping Steps 1, 2, and 4 at 100% (`V3_65ms`) for full facial fidelity and night-scene lighting accuracy

---

## Quickstart on Modal (`RTX-PRO-6000`)

### Prerequisites
1. Install and authenticate Modal CLI:
   ```bash
   pip install modal
   modal setup
   ```
2. Ensure your Modal workspace has:
   - **Secret `huggingface-secret`** with `HF_TOKEN` (used to pull `Yuvrajxms09/klein-torchao-artifacts`)
   - **Volume `flux2-klein-4b-diffusers-assets`** containing the base `flux2-klein-4b` model directory at `/flux2-klein-4b` (the SM120 CUDA extension `.so` is compiled automatically on first run and cached on the volume).

### Run `V3_65ms` Benchmark & Evaluation
Run the finalized **`V3_65ms`** pipeline on the built-in 4-image × 2-prompt evaluation suite (`inputs/`):
```bash
modal run --detach eval_4presets_runner.py --presets V3_65ms --run-tag v3_65ms_eval
```

Compare **`V3_65ms`**, **`V2_61ms`**, and **`V0_baseline_82ms`** in parallel:
```bash
modal run --detach eval_4presets_runner.py --presets V3_65ms,V2_61ms,V0_baseline_82ms --run-tag compare_eval
```

Run with a custom JSON spec (`[{"image_key": "...", "image_path": "...", "prompt": "..."}]`):
```bash
modal run --detach eval_4presets_runner.py --presets V3_65ms --spec-json my_spec.json --run-tag custom_eval
```

Download output PNGs and `benchmark.json` from the Modal volume:
```bash
modal volume get flux2-klein-4b-diffusers-assets bench_outputs_4presets/v3_65ms_eval ./outputs/
```

---

## Repository Structure

### Active `V3_65ms` / `V2_61ms` Production & Benchmark Stack
- `eval_4presets_runner.py` — Main Modal runner (`RTX-PRO-6000`) for `V3_65ms`, `V2_61ms`, and `V0_baseline_82ms`
- `fullres_eager_benchmark.py` — Modal image definition (`CUDA 13.0`, `PyTorch 2.11.0`, `CUTLASS v4.5.2`, `SageAttention 2.2.0`, `mslk-cuda==1.1.0`), `EVAL_SUITE`, and full-res eager helpers
- `sweep_6configs_step_skip.py` — Multi-step residual reuse (`_install_multistep_reuse`, `_run_4step_multistep`)
- `cache_dit_klein.py` — CUTLASS SM120 NVFP4 dispatch, fused AdaLN/RMSNorm/residual hooks, Qwen3/Transformer/TAEF2 CUDAGraph wrappers
- `klein_pipeline.py` — Optimized `Flux2KleinPipeline`
- `taef2_vae.py` — TAEF2 VAE wrapper
- `comfy_image_preprocess.py` — Exact ComfyUI-compatible image preprocessing
- `cuda_kernels/` — Custom SM120 NVFP4 & fused ops (`sm120_fast_ops.cu`, `sm120_nvfp4.cu`, `triton_qkv.py`, `triton_fp8_attn.py`, etc.)
- `inputs/` — Default 4-image evaluation suite (`blue_car_resize.jpeg`, `bird_reference.jpg`, `deadpool_reference.jpg`, `portrait_reference.jpg`)
- `vendor/` — Pinned `diffusers`, `ao`, and `Model-Optimizer` snapshots
- `benchmark_results/fullres_eager_best_20261225.json` — Recorded `V3_65ms` & `V2_61ms` benchmark metadata

### Documentation & Historical Reference
- `AGENTS.md` — Full agent operating instructions and project history
- `docs/FLUX_4STEP_FULLRES_EAGER_RESULTS_20261225.md` — Complete full-res eager results and 83-prompt evaluation analysis
- `docs/FLUX_4STEP_FULLRES_EAGER_HANDOFF_20261225.md` — Engineering handoff and roofline notes
- `progressive_resolution_benchmark.py`, `progressive_klein.py`, `modal_bench_inference_nvfp4.py`, `benchmark_config_108ms.json` — Shared Modal base utilities and earlier 108.6 ms / progressive-resolution baselines
