# FLUX.2 Klein 4B — Approved `V3_65ms` (~65 ms) Full-Resolution 4-Step Eager Pipeline

> **Branch:** `v3-65ms-clean` (cleanly organized copy of `main` with all non-`V3_65ms` scripts moved to [`archive/`](archive/))
>
> **Approved Production Configuration:** **`V3_65ms`** (`fix2_step3_reuse` — **64.76–65.89 ms** uncached new-prompt E2E latency on NVIDIA **RTX PRO 6000 Blackwell (SM120)**, `25.46 dB` avg PSNR vs zero-skip baseline).

---

## Why `V3_65ms`?

`V3_65ms` is our finalized speed–quality production default for real-time `576×384` image editing:
- **Full-resolution 4-step eager** (`compile_graphs=False`, 0 s compile, manual `torch.cuda.CUDAGraph` replay)
- **Step 1 Full · Step 2 Full · Step 3 Reused (`1.35 ms`) · Step 4 Full** (`guidance_scale=1.0`, `seed=0`, `max_sequence_length=256`)
- **No SelfLift, no low-res steps, no DCT rewind, no `torch.compile`**
- **Verified across 83 prompts** (App IDs `ap-idX4FQvlo6k26HQb7kLprP`, `ap-LiLDvUrWFA1YDS31LRdFxV`, `ap-7STayBrpWFOL1yoiqimcjE`):
  - 30-prompt Removal/Replacement/Addition: **`64.76 ms` mean / `64.69 ms` median**
  - 24-prompt 6-face suite: **`65.58 ms` mean / `65.42 ms` median**
  - 29-prompt 7-image suite: **`65.89 ms` mean / `65.55 ms` median**, **`25.46 dB` avg PSNR** vs `V0_baseline_82ms` (`81.69 ms`)

> **Do not run** `V1_57ms`, `<60 ms` Step-4 skip configs, `SelfLift`, or `108ms` legacy scripts for production — they are archived in `archive/` due to facial distortion, blurred edits, or inferior latency.

---

## Option 1: Run `V3_65ms` on Modal (Recommended)

### 1. Modal Prerequisites
1. Install and authenticate Modal:
   ```bash
   pip install modal
   modal setup
   ```
2. Create the required Modal Secret (`huggingface-secret`) with your Hugging Face token (used to pull `Yuvrajxms09/klein-torchao-artifacts`):
   ```bash
   modal secret create huggingface-secret HF_TOKEN=hf_...
   ```
3. Ensure the Modal Volume `flux2-klein-4b-diffusers-assets` contains the base FLUX.2 Klein 4B weights at `/flux2-klein-4b` (the SM120 CUDA `.so` extensions compile automatically on first run and cache to `/compiled_caches/` on the volume).

### 2. Run `V3_65ms` (Default)
`eval_4presets_runner.py` defaults to **`--presets V3_65ms`** so you will not accidentally run deprecated configs:
```bash
modal run --detach eval_4presets_runner.py --run-tag v3_65ms_eval
```

Optional: run with a custom JSON spec (`[{"image_key": "...", "image_path": "...", "prompt": "..."}]`):
```bash
modal run --detach eval_4presets_runner.py --spec-json my_spec.json --run-tag custom_v3_eval
```

Download output PNGs and `benchmark.json`:
```bash
modal volume get flux2-klein-4b-diffusers-assets bench_outputs_4presets/v3_65ms_eval ./outputs/
```

---

## Option 2: Run `V3_65ms` in Any Environment (Non-Modal / Local or Cloud GPU)

You can run `V3_65ms` on **any Linux machine with an NVIDIA RTX PRO 6000 Blackwell (SM120)** GPU using [`v3_65ms_pipeline.py`](v3_65ms_pipeline.py):

### 1. Environment Requirements
- **GPU:** NVIDIA Blackwell SM120 (`RTX PRO 6000`)
- **CUDA:** `13.0+` (`nvcc` available via `CUDA_HOME`)
- **Python / PyTorch:** Python `3.11`, `torch==2.11.0+cu130`
- **Packages:** `transformers@63f32a8782cb70da3365acab16f2b67947737985`, `mslk-cuda==1.1.0`, `kernels==0.16.0`, `cache-dit`, `accelerate`, `safetensors`, `huggingface_hub`, `einops`, `pillow`, `ninja`, `SageAttention 2.2.0` (built for `TORCH_CUDA_ARCH_LIST=12.0`), `CUTLASS v4.5.2` headers, plus vendored `vendor/diffusers` and `vendor/ao`.

### 2. Run Standalone Inference
```bash
export HF_TOKEN=hf_...
python3 v3_65ms_pipeline.py \
  --model-dir /path/to/flux2-klein-4b \
  --cutlass-dir /path/to/cutlass-v4.5.2 \
  --image inputs/blue_car_resize.jpeg \
  --prompt "make the blue car black" \
  --output v3_65ms_output.png
```
`v3_65ms_pipeline.py` automatically compiles/caches `cuda_kernels/sm120_nvfp4.cu` and `cuda_kernels/sm120_fast_ops.cu`, loads the prequantized Qwen3 text encoder, runtime-quantizes the fused-QKV transformer to NVFP4, calibrates static scales (`1.05×` / `1.10×`), enables `SageAttention 2.2.0` + fused AdaLN/RMSNorm/residual kernels + Step-3 reuse + eager `CUDAGraph` replay, and runs `576×384` inference.

---

## Repository Layout (Root = `V3_65ms` Only)

### Core `V3_65ms` Files (Environment-Agnostic)
- `v3_65ms_pipeline.py` — Standalone non-Modal `V3_65ms` loader, CLI, and Python API (`load_v3_65ms_pipeline`)
- `cache_dit_klein.py` — CUTLASS SM120 NVFP4 dispatch (`1.15×` pin), fused AdaLN/RMSNorm/residual hooks, and eager `CUDAGraph` wrappers
- `klein_pipeline.py` — Optimized `Flux2KleinPipeline`
- `taef2_vae.py` — TAEF2 VAE wrapper (`channels_last`)
- `comfy_image_preprocess.py` — Exact ComfyUI-compatible image preprocessing (`max_abs_diff=0.0`)
- `cuda_kernels/` — Custom SM120 Blackwell CUDA/Triton kernels (`sm120_fast_ops.cu`, `sm120_nvfp4.cu`, `triton_qkv.py`, `triton_fp8_attn.py`)
- `vendor/` — Pinned `diffusers`, `ao`, and `Model-Optimizer` snapshots
- `inputs/` — 4 evaluation images (`blue_car_resize.jpeg`, `bird_reference.jpg`, `deadpool_reference.jpg`, `portrait_reference.jpg`)

### Modal Runner Files
- `eval_4presets_runner.py` — Primary Modal entrypoint (defaults to `--presets V3_65ms`)
- `modal_runtime.py` — Modal image definition, volume config, SM120 extension builder, and model loaders
- `fullres_eager_benchmark.py` — Full-res eager request runner & `EVAL_SUITE`
- `sweep_6configs_step_skip.py` — Step-3 residual reuse (`_install_multistep_reuse`, `_run_4step_multistep`)

### Archive & Docs
- `archive/` — Historical `108ms`, `progressive`, `SelfLift`, and earlier sweep scripts/docs (not needed for `V3_65ms`)
- `benchmark_results/fullres_eager_best_20261225.json` — Verified `V3_65ms` & `V2_61ms` metrics
- `docs/FLUX_4STEP_FULLRES_EAGER_RESULTS_20261225.md` — Full 83-prompt benchmark report
- `AGENTS.md` — Full engineering context and project history
