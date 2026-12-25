# FLUX.2 Klein 4B — `V3_65ms` Full-Resolution 4-Step Eager Inference

Low-latency, full-resolution (`576×384`) **4-step eager** inference stack for FLUX.2 Klein 4B image editing on NVIDIA **RTX PRO 6000 Blackwell (`SM120`)**, achieving **64.76–65.89 ms** uncached new-prompt end-to-end latency with **`compile_graphs=False`** (0 s compilation overhead).

> **Branch:** `v3-65ms-clean` — contains only the finalized `V3_65ms` production stack at the repository root. Legacy `108ms`, `SelfLift`, `DCT rewind`, and earlier sweep scripts are isolated under [`archive/`](archive/).

---

## Benchmarks

All measurements are **uncached new-prompt end-to-end wall latency** on Modal `RTX-PRO-6000` (`576×384`, 4 steps, `guidance_scale=1.0`, `seed=0`, `max_sequence_length=256`, `compile_graphs=False`). Timed requests cover Qwen3 prompt encoding, TAEF2 image encoding, 4 denoiser/scheduler steps, TAEF2 decoding, and PIL output; model loading, warmup, and network I/O are excluded.

| Configuration | Schedule | 30-Prompt (Rem/Rep/Add) | 24-Prompt (6-Face) | 29-Prompt (7-Image) | Avg PSNR vs Baseline |
| --- | --- | ---: | ---: | ---: | ---: |
| **`V3_65ms`** *(Approved Default)* | Step 1 Full · Step 2 Full · Step 3 Reused (`1.35 ms`) · Step 4 Full | **64.76 / 64.69 ms** | **65.58 / 65.42 ms** | **65.89 / 65.55 ms** | **25.46 dB** |
| **`V0_baseline_82ms`** *(Reference)* | Steps 1, 2, 3, 4 Full | — | — | 81.69 / 81.48 ms | ref |

*Format: `mean / median`. Verified Modal App IDs: `ap-7STayBrpWFOL1yoiqimcjE` (30-prompt), `ap-LiLDvUrWFA1YDS31LRdFxV` (24-face), `ap-idX4FQvlo6k26HQb7kLprP` (29-prompt).*

---

## Architecture & Optimizations

Each optimization stage is modular and mapped directly to its implementation files:

### 1. Quantization & CUTLASS SM120 NVFP4 Dispatch
- **Files:** `cuda_kernels/sm120_nvfp4.cu`, `cuda_kernels/sm120_nvfp4.cpp`, `cuda_kernels/sm120_nvfp4.py`, `cache_dit_klein.py`, `modal_runtime.py`
- **Implementation:**
  - Prequantized Qwen3 text encoder loaded from `Yuvrajxms09/klein-torchao-artifacts` (`_load_prequantized_components`).
  - Runtime BF16-first QKV fusion + TorchAO dynamic W4A4 NVFP4 quantization on the transformer (`_load_runtime_quantized_transformer`), yielding 89 active NVFP4 linear layers.
  - Direct raw-tensor dispatch via CUTLASS `v4.5.2` SM120 NVFP4 GEMM (`1.15×` selection margin) with calibrated static activation scales (`1.05×` transformer, `1.10×` Qwen3).

### 2. Custom Fused Blackwell CUDA Kernels
- **Files:** `cuda_kernels/sm120_fast_ops.cu`, `cache_dit_klein.py`
- **Implementation:**
  - `fused_rmsnorm_to_nvfp4`: Fuses RMSNorm + NVFP4 quantization across 54 Qwen3 norm sites (`install_fused_qwen_rmsnorm_nvfp4`).
  - `fused_qwen_swiglu_to_nvfp4`: Fuses Qwen3 MLP SwiGLU + NVFP4 quantization.
  - `install_fused_double_block_adaln`: Fuses AdaLN modulation + NVFP4 quantization across all 5 double-stream transformer blocks.
  - `fused_gated_residual_adaln_to_nvfp4`: Chains single-block gated residual add + next-block AdaLN + NVFP4 quantization, eliminating intermediate BF16 HBM round-trips.

### 3. Attention & Text Encoder
- **Files:** `cuda_kernels/triton_qkv.py`, `cache_dit_klein.py`, `klein_pipeline.py`
- **Implementation:**
  - `SageAttention 2.2.0` (`SAGE_ATTENTION_BACKEND`) on double-stream and single-stream transformer attention blocks.
  - Qwen3 truncated to the 27 layers used by Klein with LM head bypassed (`patch_qwen_text_encoder_for_speed`) and QKV/gate-up projections fused (`fuse_qwen3_qkv_and_gate_up`).
  - Constant `text_ids`, `image_latent_ids`, and `timesteps` cached across requests (`klein_pipeline.py`).

### 4. Denoiser Schedule & Execution
- **Files:** `sweep_6configs_step_skip.py`, `cache_dit_klein.py`
- **Implementation:**
  - **Step-3 Residual Reuse (`_install_multistep_reuse(s2_skip=0, s4_skip=0)`):** Reuses Step-3 residual updates (`1.35 ms`) while running Steps 1, 2, and 4 at 100%, preserving facial fidelity and night-scene lighting accuracy.
  - **Manual Eager CUDAGraph Replay:** `install_qwen_eager_cudagraph`, `install_transformer_eager_cudagraph`, and `install_taef2_eager_cudagraph` capture fixed-shape execution without `torch.compile` (which introduces 27 Dynamo graph breaks on fused Qwen3 slices).

### 5. VAE & Image Preprocessing
- **Files:** `taef2_vae.py`, `comfy_image_preprocess.py`
- **Implementation:**
  - `TAEF2` tiny autoencoder in `channels_last` memory format (`replace_pipeline_vae_with_taef2`).
  - Standalone ComfyUI-compatible preprocessing (`prepare_pil_for_klein`, `center_crop` + `lanczos`, bit-exact against `comfyanonymous/ComfyUI`).

---

## Repository Structure

```text
.
├── v3_65ms_pipeline.py         # Standalone non-Modal V3_65ms runner & Python API
├── eval_4presets_runner.py     # Modal entrypoint (defaults to V3_65ms)
├── modal_runtime.py            # Modal image, volume, SM120 extension builder, model loaders
├── fullres_eager_benchmark.py  # Full-res 4-step eager request runner & default EVAL_SUITE
├── sweep_6configs_step_skip.py # Step-3 residual reuse implementation (_install_multistep_reuse)
├── cache_dit_klein.py          # CUTLASS SM120 dispatch, fused kernel hooks, CUDAGraph wrappers
├── klein_pipeline.py           # Optimized Flux2KleinPipeline
├── taef2_vae.py                # TAEF2 VAE wrapper
├── comfy_image_preprocess.py   # ComfyUI-exact image preprocessing
├── cuda_kernels/               # Custom SM120 CUDA & Triton kernels
├── inputs/                     # Default 4-image evaluation suite
├── vendor/                     # Pinned diffusers, torchao, and Model-Optimizer snapshots
├── benchmark_results/          # Recorded V3_65ms & V2_61ms JSON metrics
├── docs/                       # Detailed engineering reports & handoff notes
└── archive/                    # Deprecated 108ms, progressive, SelfLift, and sweep scripts
```

---

## Quickstart

### Option A: Modal (`RTX-PRO-6000`)

#### 1. Prerequisites
- Modal CLI installed and authenticated (`pip install modal && modal setup`).
- Modal Secret `huggingface-secret` containing `HF_TOKEN` (for `Yuvrajxms09/klein-torchao-artifacts`).
- Modal Volume `flux2-klein-4b-diffusers-assets` containing the base FLUX.2 Klein 4B weights under `/flux2-klein-4b` (compiled SM120 `.so` extensions are cached automatically under `/compiled_caches/` on the volume).

#### 2. Run `V3_65ms`
`eval_4presets_runner.py` defaults to `--presets V3_65ms`:

```bash
# Default 4-image x 2-prompt evaluation suite (inputs/)
modal run --detach eval_4presets_runner.py --run-tag v3_65ms_eval

# Custom JSON spec: [{"image_key": "...", "image_path": "...", "prompt": "..."}]
modal run --detach eval_4presets_runner.py --spec-json my_spec.json --run-tag custom_v3_eval
```

#### 3. Retrieve Outputs
Outputs (`*.png` and `benchmark.json`) are written to `/mnt/flux2-klein-4b-assets/bench_outputs_4presets/<run-tag>/V3_65ms/`:

```bash
modal volume get flux2-klein-4b-diffusers-assets bench_outputs_4presets/v3_65ms_eval ./outputs/
```

---

### Option B: Standalone Linux / CUDA 13.0+ (Non-Modal)

Use [`v3_65ms_pipeline.py`](v3_65ms_pipeline.py) to run `V3_65ms` on any Linux host with an NVIDIA **RTX PRO 6000 Blackwell (`SM120`)** GPU.

#### 1. Environment Requirements
- **CUDA:** `13.0+` with `nvcc` (`CUDA_HOME` set)
- **Python / PyTorch:** Python `3.11`, `torch==2.11.0+cu130`
- **Dependencies:** `transformers@63f32a8782cb70da3365acab16f2b67947737985`, `mslk-cuda==1.1.0`, `kernels==0.16.0`, `cache-dit`, `accelerate`, `safetensors`, `huggingface_hub`, `einops`, `pillow`, `ninja`, `SageAttention 2.2.0` (`TORCH_CUDA_ARCH_LIST=12.0`), `CUTLASS v4.5.2` headers, plus `vendor/diffusers` and `vendor/ao`.

#### 2. CLI Usage
```bash
export HF_TOKEN=hf_...
python3 v3_65ms_pipeline.py \
  --model-dir /path/to/flux2-klein-4b \
  --cutlass-dir /path/to/cutlass-v4.5.2 \
  --image inputs/blue_car_resize.jpeg \
  --prompt "make the blue car black" \
  --output v3_65ms_output.png
```

#### 3. Python API Integration
```python
from PIL import Image
from comfy_image_preprocess import prepare_pil_for_klein
from sweep_6configs_step_skip import _run_4step_multistep
from v3_65ms_pipeline import load_v3_65ms_pipeline

pipe = load_v3_65ms_pipeline(
    model_dir="/path/to/flux2-klein-4b",
    cutlass_dir="/path/to/cutlass-v4.5.2",
)

pil_img = prepare_pil_for_klein(
    Image.open("inputs/blue_car_resize.jpeg").convert("RGB"),
    width=576,
    height=384,
    mode="center_crop",
    upscale_method="lanczos",
)
prep = pipe.image_processor.preprocess(pil_img, height=384, width=576, resize_mode="crop").pin_memory()

# Clear prompt cache for uncached new-prompt inference
pipe._prompt_cache.clear()
image_out, _ = _run_4step_multistep(pipe, prompt="make the blue car black", full_image=prep)
image_out.save("out.png")
```

---

## Documentation
- [`benchmark_results/fullres_eager_best_20261225.json`](benchmark_results/fullres_eager_best_20261225.json) — Verified `V3_65ms` benchmark metadata
- [`docs/FLUX_4STEP_FULLRES_EAGER_RESULTS_20261225.md`](docs/FLUX_4STEP_FULLRES_EAGER_RESULTS_20261225.md) — 83-prompt evaluation analysis and ablation results
- [`AGENTS.md`](AGENTS.md) — Full engineering constraints and historical log
