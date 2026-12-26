# Fast-Klein4B-Latest (FLUX.2 Klein 4B — 4-Step Eager Blackwell Inference)

Full-resolution **4-step eager** inference package for FLUX.2 Klein 4B image editing on NVIDIA **RTX PRO 6000 Blackwell (`SM120`)** with **`compile_graphs=False`** (0 s compilation overhead), **decoupled multi-aspect & multi-tier bucketing** (`ref_tier="384p"` by default), and verified latencies across **`384p` (`~64–65 ms`)**, **`480p` (`~77–80 ms`)**, and **`720p` (`~135–136 ms` w/ `384p` ref, `~151 ms` w/ `480p` ref)**.

---

## 1. Quick Start

### Option A: Modal (`RTX-PRO-6000`)

#### Shared Team Workspace (Provisioned & Deployed)
```python
import modal

spec = [
    {
        "image_key": "deadpool",
        "image_path": "/root/eval_inputs/deadpool_reference.jpg",
        "prompt": "change the red suit to blue",
        "output_spec": "576x384",  # default; pass "match_input" to preserve native aspect ratio (416x528)
    },
]
fn = modal.Function.from_name("klein-fastest-65ms", "run_inference")
result = fn.remote(run_tag="team_verify", spec_items=spec)
print(f"Inference time: {result['inference_summary_ms']['mean']:.2f} ms")
```

#### Benchmarking Across `384p`, `480p`, and `720p` (Modal CLI)
`ref_tier="384p"` is wired in as the default everywhere, so benchmarking higher output resolutions automatically applies the decoupled `384p` reference optimization:

```bash
# 1. Default 384p benchmark (~64-65 ms, 576x384 output, ref_tier="384p")
modal run --detach benchmarks/modal_app.py --run-tag bench_384p

# 2. Fast 480p benchmark (~77-80 ms, 1.20x vs 92-96 ms matched; uses default ref_tier="384p")
modal run --detach benchmarks/modal_app.py --output-tier 480p --output-spec match_input --run-tag bench_480p

# 3. Fast 720p benchmark (~135-136 ms, 1.62x vs 219 ms matched; uses default ref_tier="384p")
modal run --detach benchmarks/modal_app.py --output-tier 720p --output-spec match_input --run-tag bench_720p_ref384

# 4. Balanced 720p benchmark (~151 ms, 1.45x vs 219 ms matched; explicit ref_tier="480p")
modal run --detach benchmarks/modal_app.py --ref-tier 480p --output-tier 720p --output-spec match_input --run-tag bench_720p_ref480

# 5. 9-case multi-aspect + cross-aspect verification suite (384p)
modal run --detach benchmarks/modal_app.py --decoupled-verify --run-tag decoupled_verify

# Download output PNGs and benchmark.json
modal volume get flux2-klein-4b-diffusers-assets bench_outputs_klein_fastest/bench_720p_ref384 ./outputs/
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

### Option B: Standalone Linux / CUDA 13.0+ Host (Zero Modal Dependency)

The core **`klein_fastest`** package has zero Modal dependency and runs on any Linux host with an NVIDIA **RTX PRO 6000 Blackwell (`SM120`)** GPU.

#### Environment Requirements
- **GPU:** NVIDIA Blackwell `SM120` (`RTX PRO 6000`)
- **CUDA:** `13.0+` with `nvcc` (`CUDA_HOME` set)
- **Python / PyTorch:** Python `3.11`, `torch==2.11.0+cu130`
- **Dependencies:** `transformers@63f32a8782cb70da3365acab16f2b67947737985`, `mslk-cuda==1.1.0`, `kernels==0.16.0`, `cache-dit`, `accelerate`, `safetensors`, `huggingface_hub`, `einops`, `pillow`, `ninja`, `SageAttention 2.2.0` (`TORCH_CUDA_ARCH_LIST=12.0`), `CUTLASS v4.5.2` headers, plus `vendor/diffusers` and `vendor/ao`.

#### CLI Usage (`384p`, `480p`, `720p` — `ref_tier="384p"` by Default)
```bash
export HF_TOKEN=hf_...

# Default 384p (~64-65 ms, 576x384 output)
python3 -m klein_fastest.pipeline \
  --model-dir /path/to/flux2-klein-4b \
  --cutlass-dir /path/to/cutlass-v4.5.2 \
  --image inputs/deadpool_reference.jpg \
  --output-size 576x384 \
  --prompt "change the red suit to blue" \
  --output out_384p.png

# Fast 480p (~77-80 ms, uses default --ref-tier 384p)
python3 -m klein_fastest.pipeline \
  --model-dir /path/to/flux2-klein-4b \
  --cutlass-dir /path/to/cutlass-v4.5.2 \
  --image inputs/deadpool_reference.jpg \
  --output-tier 480p --output-size match_input \
  --prompt "change the red suit to blue" \
  --output out_480p.png

# Fast 720p (~135 ms w/ default --ref-tier 384p; add --ref-tier 480p for ~151 ms balanced 720p)
python3 -m klein_fastest.pipeline \
  --model-dir /path/to/flux2-klein-4b \
  --cutlass-dir /path/to/cutlass-v4.5.2 \
  --image inputs/deadpool_reference.jpg \
  --output-tier 720p --output-size match_input \
  --prompt "change the red suit to blue" \
  --output out_720p.png
```

#### Python API Integration (Decoupled Aspect-Ratio Bucketing)
```python
from PIL import Image
from klein_fastest import (
    load_klein_fastest_pipeline,
    prepare_decoupled_for_klein,
    run_klein_fastest_edit,
)

pipe = load_klein_fastest_pipeline(
    model_dir="/path/to/flux2-klein-4b",
    cutlass_dir="/path/to/cutlass-v4.5.2",
)

# Any input resolution -> uncropped native ref bucket + 576x384 output by default
# Pass output_spec="match_input" to preserve the input's native aspect ratio (e.g. 416x528 for 4:5)
plan = prepare_decoupled_for_klein(
    Image.open("inputs/deadpool_reference.jpg").convert("RGB"),
    output_spec="576x384",  # default; or "match_input", "1:1", "16:9", etc.
)
prep = pipe.image_processor.preprocess(
    plan.ref_pil,
    height=plan.ref_bucket.height,
    width=plan.ref_bucket.width,
    resize_mode="crop",
).pin_memory()

pipe._prompt_cache.clear()
image_out, _ = run_klein_fastest_edit(
    pipe,
    prompt="change the red suit to blue",
    full_image=prep,
    output_height=plan.out_bucket.height,
    output_width=plan.out_bucket.width,
)
image_out.save("out.png")
```

### How Resolution & Aspect Ratios Work (Plain-English Two-Canvas Guide)

FLUX.2 Klein treats the **input reference image** and the **generated output canvas** as two independent grids. That lets us do two things at once:
1. **Never crop subjects & never encode raw 4K/1024×1024 uploads:** Before VAE encoding, any upload is resized proportionally (preserving its native aspect ratio) into a small **`ref_tier`** bucket (`384p` or `480p`).
2. **Generate any output size independently:** Controlled by just 3 parameters:
   - **`ref_tier`** (`"384p"` default, `"480p"`, `"720p"`): Size tier used to encode the **input reference image**. Keeping `ref_tier="384p"` (or `"480p"`) while generating `480p`/`720p` output cuts `18–36%` of tokens for a **1.20×–1.62× speedup** with sharp facial identity.
   - **`output_spec`** (`"576x384"` default, `"match_input"`, `"3:2"`, `"1:1"`, `"16:9"`, or `"WxH"`): Target **output resolution or aspect ratio**. Pass `"match_input"` to preserve the uploaded image's exact aspect ratio.
   - **`output_tier`** (`"384p"` default, `"480p"`, `"720p"`): Resolution tier used when `output_spec` is `"match_input"` or a named ratio (`"3:2"`, `"16:9"`, etc.).

| Goal (for any uploaded photo, e.g. `1024×1024` or `4:5` portrait) | Parameters to Pass | Live Latency |
|---|---|---:|
| **Default real-time `576×384`** (uncropped ref → `576×384` out) | *(defaults)* `output_spec="576x384"` | **`~64–65 ms`** |
| **Native aspect ratio at `384p`** (e.g. `4:5` → `416×528`) | `output_spec="match_input"` | **`~64–65 ms`** |
| **Fast `480p` native aspect** (e.g. `3:2` → `720×480`) | `ref_tier="384p", output_tier="480p", output_spec="match_input"` | **`~77 ms`** |
| **Fast `720p` native aspect** (e.g. `3:2` → `1088×720`) | `ref_tier="384p", output_tier="720p", output_spec="match_input"` | **`~135 ms`** |
| **Extra-sharp `720p` native aspect** (`480p` ref → `720p` out) | `ref_tier="480p", output_tier="720p", output_spec="match_input"` | **`~151 ms`** |

See [`docs/DECOUPLED_BUCKETING.md`](docs/DECOUPLED_BUCKETING.md) and [`docs/HIGHRES_BENCHMARKS.md`](docs/HIGHRES_BENCHMARKS.md) for the full 9-bucket tables and instructions for adding custom buckets.

---

## 2. Verified Performance Summary & Timing Contract (`RTX-PRO-6000`)

- **Model & Precision:** FLUX.2 Klein 4B — pre-quantized 27-layer W4A4 NVFP4 Qwen3 (`Yuvrajxms09/klein-torchao-artifacts`) + BF16-first fused-QKV W4A4 NVFP4 FLUX.2 transformer (`89` active CUTLASS SM120 NVFP4 linears) + TAEF2 VAE.
- **Offline Calibrated Static NVFP4 Scales:** Bundled in `klein_fastest/calibrated_static_nvfp4_scales.json` (`17` diverse images × `34` prompts = `136` full-res passes, `1.15×` headroom, loaded in `0 ms`, per-tensor and shape-independent across all 9 aspect buckets).
- **Resolution & Schedule:** Default **`576×384`** (`3:2`) output with decoupled uncropped native reference bucketing (or `output_spec="match_input"` to match input aspect ratio); 4 full-resolution steps (`guidance_scale=1.0`, `max_sequence_length=256`, `compile_graphs=False` pure eager + layout-aware `CUDAGraph` replay; Steps 1, 2, 4 full, Step 3 delta reuse).
- **What `~65 ms` Covers (Full GPU-Server Inference, Not Denoiser-Only):**
  - **Included inside `~65 ms`:**
    1. **Encoding (`prepare`, `~6.4–7.0 ms`):** Uncached new-prompt Qwen3 27-layer NVFP4 text encoding (`seq=256`) overlapped on two CUDA streams with async H2D image transfer + TAEF2 VAE image encoding + latent/noise setup.
    2. **Sampling / Denoising (`step_1`–`step_4`, `~56.2 ms`):** All 4 FlowMatch denoising + scheduler steps (`step_1 ~18.25 ms`, `step_2 ~18.30 ms`, `step_3 ~1.32 ms` delta reuse, `step_4 ~18.25 ms`).
    3. **Decoding (`decode`, `~1.7–1.8 ms`):** Latent unpack/unpatchify + TAEF2 VAE decode + GPU `uint8` postprocess + D2H copy → ready in-memory **`PIL.Image`**.
  - **Excluded from `~65 ms`:**
    - One-time container cold startup, model loading, and CUDA graph warmup.
    - One-time CPU image-upload preprocessing (`PIL.Image.open`, EXIF transpose, decoupled bucket Lanczos resize, `[-1, 1]` normalization, and `pin_memory()`) — runs once when the user uploads an image, not per prompt edit.
    - Post-inference PNG/JPEG disk/byte encoding (`img.save(...)`) and client network transfer.
- **Verified End-to-End Time per Edit (Uncached New Prompt, Warm Worker):**
  - 8-prompt calibrated suite (`576×384`): **`64.04 ms` mean** (`63.99 ms` median, `63.84 ms` min).
  - 20-run 10-resolution × both-modes suite (all 9 buckets `16:9`–`9:16`, `match_input` + `576×384`): **`64.95 ms` mean** (`64.89 ms` median, `64.03 ms` min, `0` CUDA graph recaptures).
  - 26-prompt facial & dark/nighttime suite (`576×384` default): **`64.71 ms` mean** (`64.65 ms` median; `+10.64 ms` faster than runtime dynamic NVFP4 at `75.36 ms` with visually equivalent quality).
  - High-resolution decoupled reference tiers (`SageAttention 2.2.0`, `max_rows=8192`):
    - **`480p` (`720×480`):** **`80.08 ms`** with `ref_tier="384p"` (**`1.20×`** faster than `95.82 ms` matched `480p`).
    - **`720p` (`1088×720`):** **`151.54 ms`** with `ref_tier="480p"` (**`1.46×`**) and **`135.07 ms`** with `ref_tier="384p"` (**`1.62×`** faster than `219.01 ms` matched `720p`). See [`docs/HIGHRES_BENCHMARKS.md`](docs/HIGHRES_BENCHMARKS.md).
- **Sample Inputs & Outputs:**
  - Sample input images are checked into [`inputs/`](inputs/) (`blue_car_resize.jpeg`, `bird_reference.jpg`, `deadpool_reference.jpg`, `portrait_reference.jpg`).
  - Output PNGs and per-request trace manifests (`benchmark.json`) are saved on the Modal volume under `/mnt/flux2-klein-4b-assets/bench_outputs_klein_fastest/<run-tag>/` and downloaded with:
    ```bash
    modal volume get flux2-klein-4b-diffusers-assets bench_outputs_klein_fastest/<run-tag> ./outputs/
    ```

---

## 3. Repository Structure

```text
.
├── README.md
├── AGENTS.md
├── klein_fastest/                             # Core inference package (zero Modal dependency)
│   ├── __init__.py                            # Public API (lazy-loads heavy torch/PIL symbols)
│   ├── buckets.py                             # Extensible 9-bucket decoupled aspect-ratio registry
│   ├── calibrated_static_nvfp4_scales.json    # 17-image/34-prompt calibrated NVFP4 scales (1.15x)
│   ├── pipeline.py                            # Standalone loader, CLI, SM120 builder, bucket warmup
│   ├── flux_pipeline.py                       # Optimized Flux2KleinPipeline (RoPE + buffer caching)
│   ├── optimizations.py                       # CUTLASS SM120 dispatch, fused kernels, layout-aware CUDAGraphs
│   ├── step_reuse.py                          # Loaders, shape-keyed Step-3 reuse, decoupled runner
│   ├── preprocess.py                          # ComfyUI-exact EXIF/Lanczos image preprocessing
│   └── vae.py                                 # TAEF2 VAE wrapper
├── cuda_kernels/                              # Custom SM120 Blackwell CUDA & Triton kernels
├── benchmarks/                                # Modal deployment & benchmark runner
│   ├── modal_app.py                           # Deployed Modal app (`klein-fastest-65ms`) & CLI
│   └── modal_runtime.py                       # Modal image, volume, and SM120 `.so` cache builder
├── docs/                                      # Active production documentation
│   ├── DECOUPLED_BUCKETING.md                 # Multi-aspect & 384p/480p/720p tier guide
│   └── HIGHRES_BENCHMARKS.md                  # 480p/720p decoupled ref, Sage2 vs Sage3, static vs dynamic A/B
├── tests/                                     # Fast CPU unit tests (`python3 -m unittest discover tests`)
│   └── test_buckets.py
├── inputs/                                    # Default 4-image evaluation suite
├── vendor/                                    # Pinned diffusers, torchao, and Model-Optimizer snapshots
└── archive/                                   # Historical experiments & research docs (not used by runtime)
```

---

## 4. Running Unit Tests & Adding New Resolution Buckets

```bash
# Fast CPU unit tests (zero GPU / PyTorch required)
python3 -m unittest discover -s tests -v
```

### Adding a New Bucket (Zero CUDA Graph Code Changes)
```python
from klein_fastest import DEFAULT_BUCKET_REGISTRY, prepare_decoupled_for_klein, warmup_bucket_pairs

# 1. Register a new bucket (both width & height divisible by 16)
registry = DEFAULT_BUCKET_REGISTRY.copy()
registry.register("21:9", 672, 288)

# 2. (Optional, recommended for production) Pre-capture CUDA graphs at startup
warmup_bucket_pairs(pipe, pairs=[((672, 288), (672, 288)), ((672, 288), (576, 384))])

# 3. Run inference — CUDA graphs capture automatically if not pre-warmed; no NVFP4 re-calibration needed
plan = prepare_decoupled_for_klein("input.jpg", output_spec="21:9", registry=registry)
```
Full details (CUDA graph sharing vs first-call capture, `max_rows=8192` limit, and RoPE invariants) are in [`docs/DECOUPLED_BUCKETING.md`](docs/DECOUPLED_BUCKETING.md).

---

## 5. High-Resolution Benchmarks, Decoupled Reference Speedups & Trade-Offs

Because FLUX.2 Klein concatenates output tokens (`plane t=0`) and reference image tokens (`plane t=10`) along the sequence dimension, encoding the reference image at a lower tier (`ref_tier="384p"` or `"480p"`) while generating a higher-resolution output (`480p` or `720p`) cuts `18–36%` of total tokens across every GEMM and attention layer — **training-free**.

### Live RTX-PRO-6000 High-Resolution Results (`SageAttention 2.2.0`, `max_rows=8192`)

| Tier & Config | Reference → Output (`W×H`) | Total Image Tokens | Mean Latency | Speedup vs Matched | Visual & Facial Verification |
|---|---|---:|---:|---:|---|
| **`384p` default** | `576×384 → 576×384` | `1,728` | **`64.64 ms`** | baseline | Crisp real-time default |
| **`480p` matched** | `720×480 → 720×480` | `2,700` | `92.25–95.82 ms` | `1.00×` | Full `480p` baseline |
| **`480p` + `ref_tier="384p"`** | `576×384 → 720×480` | `2,214` | **`77.36–80.08 ms`** | **`1.20×`** (`-15 ms`) | Visually identical to matched `480p` across 6 faces |
| **`720p` matched** | `1088×720 → 1088×720` | `6,120` | `218.96–221.61 ms` | `1.00×` | Full `720p` baseline |
| **`720p` + `ref_tier="480p"`** | `720×480 → 1088×720` | `4,410` | **`150.90–152.70 ms`** | **`1.45×`** (`-68 ms`) | Visually identical to matched `720p` across 6 faces |
| **`720p` + `ref_tier="384p"`** | `576×384 → 1088×720` | `3,924` | **`135.07–136.05 ms`** | **`1.62×`** (`-85 ms`) | Sharp `720p` output; fastest training-free `720p` |

### Key Verified Architecture Decisions (Full Tables in [`docs/HIGHRES_BENCHMARKS.md`](docs/HIGHRES_BENCHMARKS.md))
- **Keep `SageAttention 2.2.0` (`NHD`, `cos=0.9992`):** Benchmarked against `SageAttention 3` Blackwell FP4 (`cos=0.9813`) up to `S=6,376` (`720p_matched`); `Sage2` beats `Sage3` on every `384p`, `480p`, and `720p` shape (`219.0 ms` vs `236.7 ms` at `720p_matched`).
- **Keep Calibrated Static NVFP4 Scales (`1.15×` headroom):** Benchmarked across 26 facial & pitch-dark night prompts vs runtime dynamic per-tensor scaling (`64.71 ms` vs `75.36 ms`, **`+10.64 ms` faster** with visually tied output, up to `33.76 dB` PSNR on dark scenes).

### Honest Engineering Trade-Offs (Decoupled Lower-Res Reference)
1. **Tiny preserved text & small logos on 2-tier jumps (`384p ref → 720p out`):** Newly generated/edited details are rendered at full `720p` sharpness, but tiny *preserved* details from the original upload (fine print, small product labels, distant logos) are only observed at `384p` and can soften slightly. **Mitigation:** pass `ref_tier="480p"` (`~151 ms`) for balanced `720p`, or `ref_tier="720p"` (`~219 ms`) when pixel-exact tiny text preservation is critical.
2. **Few-pixel framing shift vs pixel-locked matched runs:** When `ref_tier != output_tier`, slight integer latent-grid ratio differences (`36×24` vs `68×45`) can shift the subject by a few pixels relative to the source image — unnoticeable standalone, only relevant for pixel-exact alpha compositing/masking overlays.
3. **One-time CUDA graph capture & VRAM per tier:** Each unseen `(ref_tier, output_tier)` total token count incurs a one-time `~200–300 ms` capture and uses `~150–300 MB` VRAM. Call `warmup_bucket_pairs(pipe, pairs)` at server startup to eliminate first-request capture latency.

---

## 6. Guide for Agents & Contributors

If you are an agent or new engineer extending this repository:
1. Read [`AGENTS.md`](AGENTS.md), [`docs/DECOUPLED_BUCKETING.md`](docs/DECOUPLED_BUCKETING.md), and [`docs/HIGHRES_BENCHMARKS.md`](docs/HIGHRES_BENCHMARKS.md) before editing core files.
2. Keep `klein_fastest/` Modal-free and keep `klein_fastest/buckets.py` pure stdlib at import time.
3. Put active production documentation in `docs/` and historical experiment notes in `archive/docs/`.
4. Verify every change with `python3 -m unittest discover -s tests -v` and (for runtime changes) `modal run --detach benchmarks/modal_app.py --decoupled-verify --run-tag <tag>`, then re-deploy with `modal deploy benchmarks/modal_app.py` if `klein-fastest-65ms` changed.
