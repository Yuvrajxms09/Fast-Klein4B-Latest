# FLUX.2 Klein 4B — Klein Fastest (~65 ms Full-Resolution 4-Step Eager Inference)

Full-resolution (`576×384`) **4-step eager** inference package for FLUX.2 Klein 4B image editing on NVIDIA **RTX PRO 6000 Blackwell (`SM120`)**, achieving **~65 ms** (`64.76–65.89 ms` mean) uncached new-prompt end-to-end inference latency with **`compile_graphs=False`** (0 s compilation overhead).

---

## 1. Run & Verify the ~65 ms Result End-to-End

Measurements report **overall end-to-end inference time** for a new uncached prompt (`576×384`, 4 steps, `compile_graphs=False`), covering prompt encoding, reference image encoding, denoising, VAE decoding, and creating the in-memory `PIL.Image` on the GPU server (excluding PNG disk save and client network download).

### Option A: Modal (`RTX-PRO-6000`)

#### Shared Team Workspace (Already Provisioned & Deployed)
If you are using the shared team Modal workspace (`support-13279`), the secrets, model weights, precompiled SM120 `.so` caches, and deployed app **`klein-fastest-65ms`** (`run_inference`, scales to 0 when idle) are already set up. You can run inference directly from Python without cloning the repository:

```python
import modal

spec = [
    {
        "image_key": "blue_car",
        "image_path": "/root/eval_inputs/blue_car_resize.jpeg",
        "prompt": "make the blue car black",
    },
]
fn = modal.Function.from_name("klein-fastest-65ms", "run_inference")
result = fn.remote(run_tag="team_verify", spec_items=spec)
print(f"Inference time: {result['inference_summary_ms']['mean']:.2f} ms")
```

#### Run from the Repository (Modal CLI)
```bash
# Run on the built-in 4-image x 2-prompt suite (inputs/)
modal run --detach benchmarks/modal_app.py --run-tag klein_fastest_verify

# Or run with a custom JSON spec: [{"image_key": "...", "image_path": "...", "prompt": "..."}]
modal run --detach benchmarks/modal_app.py --spec-json my_spec.json --run-tag klein_fastest_custom

# Download output PNGs and benchmark.json
modal volume get flux2-klein-4b-diffusers-assets bench_outputs_klein_fastest/klein_fastest_verify ./outputs/
```

#### Fresh Modal Setup (Separate Workspace)
1. Install and authenticate Modal: `pip install modal && modal setup`
2. Create the Modal Secret `huggingface-secret` with `HF_TOKEN`:
   ```bash
   modal secret create huggingface-secret HF_TOKEN=hf_...
   ```
3. Ensure the Modal Volume `flux2-klein-4b-diffusers-assets` contains the base FLUX.2 Klein 4B weights at `/flux2-klein-4b` (SM120 CUDA `.so` extensions compile automatically on first run and cache under `/compiled_caches/` on the volume).
4. Deploy to your workspace: `modal deploy benchmarks/modal_app.py`

---

### Option B: Any Linux / CUDA 13.0+ Host (Non-Modal)

The core **`klein_fastest`** package has **zero Modal dependency** and runs on any Linux host with an NVIDIA **RTX PRO 6000 Blackwell (`SM120`)** GPU.

#### Environment Requirements
- **GPU:** NVIDIA Blackwell `SM120` (`RTX PRO 6000`)
- **CUDA:** `13.0+` with `nvcc` (`CUDA_HOME` set)
- **Python / PyTorch:** Python `3.11`, `torch==2.11.0+cu130`
- **Dependencies:** `transformers@63f32a8782cb70da3365acab16f2b67947737985`, `mslk-cuda==1.1.0`, `kernels==0.16.0`, `cache-dit`, `accelerate`, `safetensors`, `huggingface_hub`, `einops`, `pillow`, `ninja`, `SageAttention 2.2.0` (`TORCH_CUDA_ARCH_LIST=12.0`), `CUTLASS v4.5.2` headers, plus `vendor/diffusers` and `vendor/ao`.

#### CLI Usage
```bash
export HF_TOKEN=hf_...
python3 -m klein_fastest.pipeline \
  --model-dir /path/to/flux2-klein-4b \
  --cutlass-dir /path/to/cutlass-v4.5.2 \
  --image inputs/blue_car_resize.jpeg \
  --prompt "make the blue car black" \
  --output klein_fastest_output.png
```

#### Python API Integration
```python
from PIL import Image
from klein_fastest import (
    load_klein_fastest_pipeline,
    prepare_pil_for_klein,
    run_klein_fastest_edit,
)

pipe = load_klein_fastest_pipeline(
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

# Clear prompt cache before each uncached new-prompt edit
pipe._prompt_cache.clear()
image_out, _ = run_klein_fastest_edit(pipe, prompt="make the blue car black", full_image=prep)
image_out.save("out.png")
```

---

## 2. Update 12/25: ~65 ms Summary

- **Model and precision:** FLUX.2 Klein 4B — Qwen3 text encoder (27 layers, pre-quantized W4A4 NVFP4 via `Yuvrajxms09/klein-torchao-artifacts`) + FLUX.2 transformer (89 active W4A4 NVFP4 linear layers via CUTLASS SM120 with BF16 activations/residuals) + TAEF2 VAE.
- **GPU:** 1× NVIDIA RTX PRO 6000 Blackwell (`SM120`, Modal `RTX-PRO-6000`).
- **Resolution and steps:** `576×384` (width × height), 4 denoising steps (`guidance_scale=1.0`, `seed=0`, `max_sequence_length=256`, `compile_graphs=False` pure eager + `CUDAGraph` replay; Steps 1, 2, and 4 full, Step 3 delta reuse).
- **What 65 ms covers (model only, or full request):** Full warm-worker inference request on the GPU server — prompt encoding, reference image encoding, all 4 denoising/scheduler steps, VAE decoding, and creating the in-memory `PIL.Image` object. Excludes one-time cold startup, model loading, warmup, PNG disk save, and client network download.
- **End-to-end time per edit:** **~65 ms** per uncached new-prompt edit (`64.92 ms` mean / `64.99 ms` median on the 8-prompt suite; `65.66 ms` mean / `65.56 ms` median on the 6-prompt deployed warm run; `64.76 ms` mean on the 30-prompt suite).
- **Sample inputs and outputs:** Sample input images are in [`inputs/`](inputs/) (`blue_car_resize.jpeg`, `bird_reference.jpg`, `deadpool_reference.jpg`, `portrait_reference.jpg`). Output PNGs and `benchmark.json` are saved on the Modal volume under `/mnt/flux2-klein-4b-assets/bench_outputs_klein_fastest/<run-tag>/` and downloaded via `modal volume get`.

---

## 3. Architecture & Optimizations

1. **CUTLASS SM120 NVFP4 Dispatch (`cuda_kernels/sm120_nvfp4.cu`, `klein_fastest/optimizations.py`, `klein_fastest/step_reuse.py`)**
   - Pre-quantized 27-layer Qwen3 text encoder + runtime BF16-first fused-QKV NVFP4 transformer (`89` active NVFP4 linears).
   - Direct raw-tensor CUTLASS `v4.5.2` SM120 NVFP4 GEMM dispatch (`1.15×` margin) with static activation scales (`1.05×` transformer, `1.10×` Qwen3).
2. **Custom Fused Blackwell CUDA Kernels (`cuda_kernels/sm120_fast_ops.cu`, `klein_fastest/optimizations.py`)**
   - `fused_rmsnorm_to_nvfp4` (54 Qwen3 norm sites), `fused_qwen_swiglu_to_nvfp4`, `install_fused_double_block_adaln` (5/5 double blocks), and `fused_gated_residual_adaln_to_nvfp4` (chained single-block residual + AdaLN + NVFP4).
3. **Attention & Text Encoder (`cuda_kernels/triton_qkv.py`, `klein_fastest/optimizations.py`, `klein_fastest/flux_pipeline.py`)**
   - `SageAttention 2.2.0` (`SAGE_ATTENTION_BACKEND`), Qwen3 truncated to 27 layers with LM head bypassed and QKV/gate-up fused, constant `text_ids`/`image_latent_ids`/`timesteps` cached.
4. **Step-3 Reuse & Eager CUDAGraph Replay (`klein_fastest/step_reuse.py`, `klein_fastest/optimizations.py`)**
   - 4-step schedule keeping Steps 1, 2, and 4 at 100% and reusing Step-2 deltas on Step 3 (`_install_multistep_reuse(s2_skip=0, s4_skip=0)`).
   - Manual `torch.cuda.CUDAGraph` replay for Qwen3, Transformer, and TAEF2 (`compile_graphs=False`).
5. **VAE & Preprocessing (`klein_fastest/vae.py`, `klein_fastest/preprocess.py`)**
   - TAEF2 VAE in `channels_last` memory format + standalone ComfyUI-compatible `center_crop`/`lanczos` preprocessing.

---

## 4. Repository Structure

```text
.
├── README.md
├── klein_fastest/              # Core inference package (zero Modal dependency)
│   ├── __init__.py             # Public API: load_klein_fastest_pipeline, run_klein_fastest_edit, prepare_pil_for_klein
│   ├── pipeline.py             # Standalone loader, CLI, and SM120 extension builder
│   ├── flux_pipeline.py        # Optimized Flux2KleinPipeline
│   ├── optimizations.py        # CUTLASS SM120 dispatch, fused kernel hooks, CUDAGraph wrappers
│   ├── step_reuse.py           # Model loaders, denoiser helpers, and Step-3 reuse
│   ├── vae.py                  # TAEF2 VAE wrapper
│   └── preprocess.py           # ComfyUI-exact image preprocessing
├── cuda_kernels/               # Custom SM120 Blackwell CUDA & Triton kernels
├── benchmarks/                 # Modal deployment & benchmark runner (separate from core library)
│   ├── modal_app.py            # Deployed Modal app (`klein-fastest-65ms`) & CLI entrypoint
│   └── modal_runtime.py        # Modal image, volume, and SM120 extension cache builder
├── inputs/                     # Default 4-image evaluation suite
├── vendor/                     # Pinned diffusers, torchao, and Model-Optimizer snapshots
└── archive/                    # Historical experiments (not used by klein_fastest)
```

## 5. Prompt-only realtime editor

The independent realtime service is under [`realtime/`](realtime/) and keeps
the V3 runner unchanged. It provides upload-once editing, latest-wins previews,
Enter commit, Escape discard, bounded undo history, lossless PNG download and
browser-side latency records. See [`docs/REALTIME_RUNBOOK.md`](docs/REALTIME_RUNBOOK.md)
for local simulation, browser benchmarking, CUDA-host setup and the isolated
`klein-test-realtime` Modal adapter.
