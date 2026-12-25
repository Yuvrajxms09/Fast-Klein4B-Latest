# FLUX.2 Klein 4B — ~65 ms Full-Resolution 4-Step Eager Inference (`V3_65ms`)

Full-resolution (`576×384`) **4-step eager** inference stack for FLUX.2 Klein 4B image editing on NVIDIA **RTX PRO 6000 Blackwell (`SM120`)**, achieving **~65 ms** (`64.76–65.89 ms` mean) uncached new-prompt end-to-end latency with **`compile_graphs=False`** (0 s compilation overhead).

---

## 1. Run & Verify the ~65 ms Result End-to-End

Measurements report **overall end-to-end inference time** for a new uncached prompt (`576×384`, 4 steps, `compile_graphs=False`), including text encoding, image encoding, denoising, and image decoding.

### Option A: Modal (`RTX-PRO-6000`)

#### Shared Team Workspace (Already Provisioned & Deployed)
If you are using the shared team Modal workspace (`support-13279`), the secrets, model weights, and deployed app **`klein4b-4presets-eval-runner`** (`run_preset_eval`, scales to 0 when idle) are already set up. You can run inference directly from Python without cloning the repo:

```python
import modal

spec = [
    {
        "image_key": "blue_car",
        "image_path": "/root/eval_inputs/blue_car_resize.jpeg",
        "prompt": "make the blue car black",
    },
]
fn = modal.Function.from_name("klein4b-4presets-eval-runner", "run_preset_eval")
result = fn.remote("V3_65ms", "team_verify", spec)
print(f"Inference time: {result['wall_summary_ms']['mean']:.2f} ms")
```

#### Fresh Modal Setup (Separate Workspace)
1. Install and authenticate Modal:
   ```bash
   pip install modal
   modal setup
   ```
2. Create the Modal Secret `huggingface-secret` with your Hugging Face token (used to pull `Yuvrajxms09/klein-torchao-artifacts`):
   ```bash
   modal secret create huggingface-secret HF_TOKEN=hf_...
   ```
3. Ensure the Modal Volume `flux2-klein-4b-diffusers-assets` contains the base FLUX.2 Klein 4B weights at `/flux2-klein-4b`. (SM120 CUDA `.so` extensions compile automatically on first run and cache under `/compiled_caches/` on the volume.)

#### Run End-to-End Benchmark & Verification
```bash
# Run on the built-in 4-image x 2-prompt evaluation suite (inputs/)
modal run --detach eval_4presets_runner.py --run-tag v3_65ms_verify

# Or run with your own JSON spec: [{"image_key": "...", "image_path": "...", "prompt": "..."}]
modal run --detach eval_4presets_runner.py --spec-json my_spec.json --run-tag v3_65ms_custom
```

#### Verify Latency & Outputs
1. Check the Modal logs for `PRESET_DONE [V3_65ms]`: you should see **mean/median ~64.7–65.9 ms** on `RTX-PRO-6000`.
2. Download the generated PNGs and per-prompt timing report (`benchmark.json`):
   ```bash
   modal volume get flux2-klein-4b-diffusers-assets bench_outputs_4presets/v3_65ms_verify ./outputs/
   ```

---

### Option B: Any Linux / CUDA 13.0+ Host (Non-Modal)

Use [`v3_65ms_pipeline.py`](v3_65ms_pipeline.py) to run and verify `V3_65ms` directly on any Linux machine with an NVIDIA **RTX PRO 6000 Blackwell (`SM120`)** GPU.

#### Environment Requirements
- **GPU:** NVIDIA Blackwell `SM120` (`RTX PRO 6000`)
- **CUDA:** `13.0+` with `nvcc` (`CUDA_HOME` set)
- **Python / PyTorch:** Python `3.11`, `torch==2.11.0+cu130`
- **Dependencies:** `transformers@63f32a8782cb70da3365acab16f2b67947737985`, `mslk-cuda==1.1.0`, `kernels==0.16.0`, `cache-dit`, `accelerate`, `safetensors`, `huggingface_hub`, `einops`, `pillow`, `ninja`, `SageAttention 2.2.0` (`TORCH_CUDA_ARCH_LIST=12.0`), `CUTLASS v4.5.2` headers, plus `vendor/diffusers` and `vendor/ao`.

#### Run CLI Verification
```bash
export HF_TOKEN=hf_...
python3 v3_65ms_pipeline.py \
  --model-dir /path/to/flux2-klein-4b \
  --cutlass-dir /path/to/cutlass-v4.5.2 \
  --image inputs/blue_car_resize.jpeg \
  --prompt "make the blue car black" \
  --output v3_65ms_output.png
```
The script prints the uncached end-to-end latency (`V3_65ms done in ... ms -> v3_65ms_output.png`) and saves the output image.

#### Embed in Your Own Python Service
```python
from PIL import Image
from comfy_image_preprocess import prepare_pil_for_klein
from klein_step_helpers import _run_4step_multistep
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

# Clear prompt cache before each uncached new-prompt request
pipe._prompt_cache.clear()
image_out, _ = _run_4step_multistep(pipe, prompt="make the blue car black", full_image=prep)
image_out.save("out.png")
```

---

## 2. Update 12/25: ~65 ms Summary

- **Model and precision:** FLUX.2 Klein 4B — Qwen3 text encoder (27 layers, pre-quantized W4A4 NVFP4 via `Yuvrajxms09/klein-torchao-artifacts`) + FLUX.2 transformer (89 active W4A4 NVFP4 linear layers via CUTLASS SM120 with BF16 activations/residuals) + TAEF2 VAE.
- **GPU:** 1× NVIDIA RTX PRO 6000 Blackwell (`SM120`, Modal `RTX-PRO-6000`).
- **Resolution and steps:** `576×384` (width × height), 4 denoising steps (`guidance_scale=1.0`, `seed=0`, `max_sequence_length=256`, `compile_graphs=False` pure eager + `CUDAGraph` replay; Steps 1, 2, and 4 full, Step 3 delta reuse).
- **What 65 ms covers (model only, or full request):** Full inference request inside the warm GPU worker — prompt encoding, reference image encoding, all 4 denoising/scheduler steps, VAE decoding, and PIL image output. Excludes one-time cold startup, model loading, warmup, and client network transfer.
- **End-to-end time per edit:** **~65 ms** per uncached new-prompt edit (`64.92 ms` mean / `64.99 ms` median on the 8-prompt suite; `65.66 ms` mean / `65.56 ms` median on the 6-prompt deployed warm run; `64.76 ms` mean on the 30-prompt suite).
- **Sample inputs and outputs:** Sample input images are in [`inputs/`](inputs/) (`blue_car_resize.jpeg`, `bird_reference.jpg`, `deadpool_reference.jpg`, `portrait_reference.jpg`). Output PNGs and `benchmark.json` are saved on the Modal volume under `/mnt/flux2-klein-4b-assets/bench_outputs_4presets/<run-tag>/V3_65ms/` and downloaded with `modal volume get flux2-klein-4b-diffusers-assets bench_outputs_4presets/<run-tag> ./outputs/`.

---

## 3. Verified `V3_65ms` Latency

Verified across **83 prompts** on Modal `RTX-PRO-6000` (`576×384`, `max_sequence_length=256`, `compile_graphs=False`):

| Evaluation Suite | Mean Latency | Median Latency | Modal App ID |
| --- | ---: | ---: | --- |
| 30-Prompt (Removal / Replacement / Addition) | **64.76 ms** | **64.69 ms** | `ap-7STayBrpWFOL1yoiqimcjE` |
| 24-Prompt (6-Face Portrait Suite) | **65.58 ms** | **65.42 ms** | `ap-LiLDvUrWFA1YDS31LRdFxV` |
| 29-Prompt (7-Image Mixed Suite) | **65.89 ms** | **65.55 ms** | `ap-idX4FQvlo6k26HQb7kLprP` |

---

## 4. How `V3_65ms` Works (Optimizations & File Mapping)

### 1. CUTLASS SM120 NVFP4 Dispatch & Calibration
- **Files:** `cuda_kernels/sm120_nvfp4.cu`, `cuda_kernels/sm120_nvfp4.cpp`, `cuda_kernels/sm120_nvfp4.py`, `cache_dit_klein.py`, `modal_runtime.py`
- **Details:**
  - Pre-quantized Qwen3 text encoder loaded from `Yuvrajxms09/klein-torchao-artifacts` (`_load_prequantized_components`).
  - Runtime BF16-first QKV fusion + TorchAO dynamic W4A4 NVFP4 quantization on the transformer (`_load_runtime_quantized_transformer`), producing 89 active NVFP4 linear layers.
  - Direct raw-tensor CUTLASS `v4.5.2` SM120 NVFP4 GEMM dispatch (`1.15×` selection margin) with calibrated static activation scales (`1.05×` transformer, `1.10×` Qwen3).

### 2. Custom Fused Blackwell CUDA Kernels
- **Files:** `cuda_kernels/sm120_fast_ops.cu`, `cache_dit_klein.py`
- **Details:**
  - `fused_rmsnorm_to_nvfp4`: Fuses RMSNorm + NVFP4 quantization across 54 Qwen3 norm sites (`install_fused_qwen_rmsnorm_nvfp4`).
  - `fused_qwen_swiglu_to_nvfp4`: Fuses Qwen3 MLP SwiGLU + NVFP4 quantization.
  - `install_fused_double_block_adaln`: Fuses AdaLN modulation + NVFP4 quantization across all 5 double-stream transformer blocks.
  - `fused_gated_residual_adaln_to_nvfp4`: Chains single-block gated residual add + next-block AdaLN + NVFP4 quantization to eliminate intermediate BF16 HBM round-trips.

### 3. Attention & Text Encoder
- **Files:** `cuda_kernels/triton_qkv.py`, `cache_dit_klein.py`, `klein_pipeline.py`
- **Details:**
  - `SageAttention 2.2.0` (`SAGE_ATTENTION_BACKEND`) on double-stream and single-stream transformer attention blocks.
  - Qwen3 truncated to the 27 layers used by Klein with LM head bypassed (`patch_qwen_text_encoder_for_speed`) and QKV/gate-up projections fused (`fuse_qwen3_qkv_and_gate_up`).
  - Constant `text_ids`, `image_latent_ids`, and `timesteps` cached across requests (`klein_pipeline.py`).

### 4. Step-3 Reuse & Eager CUDAGraph Replay
- **Files:** `sweep_6configs_step_skip.py`, `cache_dit_klein.py`
- **Details:**
  - **4-Step Schedule (`_install_multistep_reuse(s2_skip=0, s4_skip=0)`):** Runs Step 1 (100% Full), Step 2 (100% Full), Step 3 (Reused in `1.35 ms`), and Step 4 (100% Full).
  - **Manual Eager CUDAGraph Replay:** `install_qwen_eager_cudagraph`, `install_transformer_eager_cudagraph`, and `install_taef2_eager_cudagraph` capture fixed-shape execution without `torch.compile`.

### 5. VAE & Image Preprocessing
- **Files:** `taef2_vae.py`, `comfy_image_preprocess.py`
- **Details:**
  - `TAEF2` tiny autoencoder in `channels_last` memory format (`replace_pipeline_vae_with_taef2`).
  - Standalone ComfyUI-compatible image preprocessing (`prepare_pil_for_klein`, `center_crop` + `lanczos`).

---

## 5. Files to Use

```text
.
├── v3_65ms_pipeline.py         # Standalone non-Modal V3_65ms runner & Python API
├── eval_4presets_runner.py     # Modal entrypoint (defaults to V3_65ms)
├── modal_runtime.py            # Modal image, volume, SM120 extension builder, model loaders
├── fullres_eager_benchmark.py  # Full-res 4-step eager request runner & default EVAL_SUITE
├── sweep_6configs_step_skip.py # Step-3 residual reuse Modal sweep wrapper
├── klein_step_helpers.py       # Modal-free model loaders, denoiser helpers & Step-3 reuse
├── cache_dit_klein.py          # CUTLASS SM120 dispatch, fused kernel hooks, CUDAGraph wrappers
├── klein_pipeline.py           # Optimized Flux2KleinPipeline
├── taef2_vae.py                # TAEF2 VAE wrapper
├── comfy_image_preprocess.py   # ComfyUI-exact image preprocessing
├── cuda_kernels/               # Custom SM120 CUDA & Triton kernels
├── inputs/                     # Default 4-image evaluation suite
└── vendor/                     # Pinned diffusers, torchao, and Model-Optimizer snapshots
```
