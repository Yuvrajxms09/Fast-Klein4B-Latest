# Fast-Klein4B-Latest

Full-resolution **4-step eager** inference package for **FLUX.2 Klein 4B** image editing on NVIDIA **RTX PRO 6000 Blackwell (`SM120`)** (`compile_graphs=False`, 0 s compile time), with decoupled aspect-ratio & multi-tier bucketing.

| Output Tier | Example Size (`3:2`) | Latency (`RTX-PRO-6000`) |
|---|---|---:|
| **`384p`** *(default)* | `576×384` | **`~65 ms`** |
| **`480p`** | `720×480` | **`~78 ms`** |
| **`720p`** | `1088×720` | **`~135 ms`** |

*(All numbers are warm-worker, uncached new-prompt end-to-end GPU inference times: text encoding + image encoding + 4-step denoising + VAE decode → in-memory `PIL.Image`. Excludes one-time cold startup, one-time CPU image-upload preprocessing, and PNG save / network transfer.)*

---

## 1. Quick Start

### Option A: Modal (`RTX-PRO-6000`)

#### Python (Deployed App: `klein-fastest-65ms`)
```python
import modal

spec = [
    {
        "image_key": "deadpool",
        "image_path": "/root/eval_inputs/deadpool_reference.jpg",
        "prompt": "change the red suit to blue",
        "output_spec": "576x384",  # default; pass "match_input" to preserve input aspect ratio
    },
]
fn = modal.Function.from_name("klein-fastest-65ms", "run_inference")
result = fn.remote(run_tag="team_verify", spec_items=spec)
print(f"Inference time: {result['inference_summary_ms']['mean']:.2f} ms")
```

#### Modal CLI (`384p`, `480p`, `720p`)
```bash
# Default 384p (~65 ms)
modal run --detach benchmarks/modal_app.py --run-tag bench_384p

# 480p (~78 ms)
modal run --detach benchmarks/modal_app.py --output-tier 480p --output-spec match_input --run-tag bench_480p

# 720p (~135 ms)
modal run --detach benchmarks/modal_app.py --output-tier 720p --output-spec match_input --run-tag bench_720p

# Download output PNGs and benchmark.json
modal volume get flux2-klein-4b-diffusers-assets bench_outputs_klein_fastest/bench_384p ./outputs/
```

#### Fresh Modal Workspace Setup
1. `pip install modal && modal setup`
2. `modal secret create huggingface-secret HF_TOKEN=hf_...`
3. Ensure Modal Volume `flux2-klein-4b-diffusers-assets` has FLUX.2 Klein 4B weights at `/flux2-klein-4b`.
4. Deploy: `modal deploy benchmarks/modal_app.py`

---

### Option B: Standalone Linux / CUDA 13.0+ Host (Zero Modal Dependency)

- **Requirements:** NVIDIA Blackwell `SM120` (`RTX PRO 6000`), CUDA `13.0+`, Python `3.11`, `torch==2.11.0+cu130`, `transformers@63f32a8782cb70da3365acab16f2b67947737985`, `mslk-cuda==1.1.0`, `SageAttention 2.2.0` (`TORCH_CUDA_ARCH_LIST=12.0`), `CUTLASS v4.5.2` headers, plus `vendor/diffusers` and `vendor/ao`.

#### CLI
```bash
export HF_TOKEN=hf_...

# Default 384p (~65 ms)
python3 -m klein_fastest.pipeline \
  --model-dir /path/to/flux2-klein-4b --cutlass-dir /path/to/cutlass-v4.5.2 \
  --image inputs/deadpool_reference.jpg --prompt "change the red suit to blue" \
  --output out_384p.png

# 480p (~78 ms) or 720p (~135 ms) using default --ref-tier 384p
python3 -m klein_fastest.pipeline \
  --model-dir /path/to/flux2-klein-4b --cutlass-dir /path/to/cutlass-v4.5.2 \
  --image inputs/deadpool_reference.jpg --output-tier 720p --output-size match_input \
  --prompt "change the red suit to blue" --output out_720p.png
```

#### Python API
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

# Any input resolution -> uncropped native ref bucket (384p default) + desired output size
plan = prepare_decoupled_for_klein(
    Image.open("inputs/deadpool_reference.jpg").convert("RGB"),
    output_spec="576x384",  # default; or "match_input" with output_tier="480p" / "720p"
)
prep = pipe.image_processor.preprocess(
    plan.ref_pil, height=plan.ref_bucket.height, width=plan.ref_bucket.width, resize_mode="crop"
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

---

## 2. How Decoupled Bucketing Works & Trade-Offs

FLUX.2 Klein treats the **input reference image** and the **generated output canvas** as two separate token grids:
- **No cropping & no raw 4K encoding:** Any upload (`1024×1024`, portrait `4:5`, widescreen `16:9`, etc.) is resized proportionally into its native aspect-ratio bucket inside **`ref_tier`** (`"384p"` by default) before VAE encoding.
- **Independent output size:** Set `output_spec="576x384"` (default), `"match_input"` (preserves input aspect ratio at `output_tier`), or any `"WxH"` / ratio (`"1:1"`, `"16:9"`, `"4:5"`).
- **Speedup & honest trade-off:** Keeping `ref_tier="384p"` speeds up `480p` by **`1.20×`** and `720p` by **`1.62×`** with sharp faces and scenes. On 2-tier jumps (`384p ref → 720p out`), tiny *preserved* text or small logos from the original upload can soften slightly — pass `ref_tier="480p"` (`~151 ms`) or `ref_tier="720p"` if pixel-exact fine print is critical.

Full bucket tables, custom bucket registration (`registry.register(...)`), CUDA graph warmup (`warmup_bucket_pairs`), and detailed A/B benchmarks (`SageAttention 2` vs `SageAttention 3`, static vs dynamic NVFP4) live in [`docs/DECOUPLED_BUCKETING.md`](docs/DECOUPLED_BUCKETING.md) and [`docs/HIGHRES_BENCHMARKS.md`](docs/HIGHRES_BENCHMARKS.md).

---

## 3. Repository Structure & Tests

```text
.
├── README.md
├── AGENTS.md
├── klein_fastest/                             # Core inference package (zero Modal dependency)
│   ├── __init__.py                            # Public API (lazy-loads torch/PIL)
│   ├── buckets.py                             # 384p / 480p / 720p x 9-aspect bucket registries
│   ├── calibrated_static_nvfp4_scales.json    # Offline calibrated NVFP4 activation scales (1.15x)
│   ├── pipeline.py                            # Standalone loader, CLI, SM120 builder, warmup
│   ├── flux_pipeline.py                       # Optimized Flux2KleinPipeline (RoPE + buffer caches)
│   ├── optimizations.py                       # CUTLASS SM120 dispatch, fused kernels, CUDAGraphs
│   ├── step_reuse.py                          # Loaders, Step-3 delta reuse, decoupled runner
│   ├── preprocess.py                          # ComfyUI-exact EXIF/Lanczos preprocessing
│   └── vae.py                                 # TAEF2 VAE wrapper
├── cuda_kernels/                              # Custom SM120 Blackwell CUDA & Triton kernels
├── benchmarks/                                # Modal deployment (`klein-fastest-65ms`) & runner
├── docs/                                      # Active production docs (bucketing + benchmarks)
├── tests/                                     # Fast CPU unit tests
├── inputs/                                    # Sample evaluation images
├── vendor/                                    # Pinned diffusers, torchao, Model-Optimizer
└── archive/                                   # Historical experiments & legacy docs
```

```bash
# Run CPU unit tests (zero GPU required)
python3 -m unittest discover -s tests -v
```

---

## 4. Model Weights & Self-Hosted Setup (Non-Modal / Own Cloud)

All weights and dependencies are open-source on Hugging Face and GitHub — no proprietary or gated checkpoints are required.

| Component | Source | How It Is Obtained |
|---|---|---|
| **Base FLUX.2 Klein 4B** | [`black-forest-labs/FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Download once locally and pass via `--model-dir` |
| **Pre-Quantized Qwen3 NVFP4 (27L)** | [`Yuvrajxms09/klein-torchao-artifacts`](https://huggingface.co/Yuvrajxms09/klein-torchao-artifacts) (`7fd5321`) | Auto-downloaded on first run via `huggingface_hub` |
| **TAEF2 Fast VAE** | [`madebyollin/taef2`](https://huggingface.co/madebyollin/taef2) + [`madebyollin/taesd`](https://github.com/madebyollin/taesd) | Auto-downloaded & cached in `.cache/taef2/` on first run |
| **Calibrated NVFP4 Activation Scales** | `klein_fastest/calibrated_static_nvfp4_scales.json` | Bundled directly in this repo (`0 ms` load) |
| **CUTLASS v4.5.2 Headers (SM120)** | [`NVIDIA/cutlass@v4.5.2`](https://github.com/NVIDIA/cutlass/tree/v4.5.2) | Clone once locally and pass via `--cutlass-dir` |

### One-Time Self-Hosted Download Commands
```bash
# 1. Download base FLUX.2 Klein 4B weights
pip install -U huggingface_hub
huggingface-cli download black-forest-labs/FLUX.2-klein-4B --local-dir /opt/models/flux2-klein-4b

# 2. Sparse-clone CUTLASS v4.5.2 headers (for SM120 NVFP4 CUDA extension)
git clone --depth 1 --filter=blob:none --sparse --branch v4.5.2 \
  https://github.com/NVIDIA/cutlass.git /opt/cutlass-v4.5.2
git -C /opt/cutlass-v4.5.2 sparse-checkout set include tools/util/include

# 3. Install SageAttention 2.2.0 for Blackwell SM120
git clone --depth 1 https://github.com/thu-ml/SageAttention.git /tmp/SageAttention
cd /tmp/SageAttention && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST="12.0" pip install --no-build-isolation --no-deps .

# 4. Run inference (Qwen3 NVFP4, TAEF2, and SM120 .so extensions auto-fetch/compile & cache on first run)
python3 -m klein_fastest.pipeline \
  --model-dir /opt/models/flux2-klein-4b \
  --cutlass-dir /opt/cutlass-v4.5.2 \
  --image inputs/deadpool_reference.jpg \
  --prompt "change the red suit to blue" \
  --output out.png
```

---

## 5. Guide for Agents & Contributors
1. Read [`AGENTS.md`](AGENTS.md), [`docs/DECOUPLED_BUCKETING.md`](docs/DECOUPLED_BUCKETING.md), and [`docs/HIGHRES_BENCHMARKS.md`](docs/HIGHRES_BENCHMARKS.md) before editing core code.
2. Keep `klein_fastest/` Modal-free and `klein_fastest/buckets.py` pure stdlib at import time.
3. Run `python3 -m unittest discover -s tests -v`, verify on Modal (`modal run --detach benchmarks/modal_app.py --decoupled-verify`), and re-deploy (`modal deploy benchmarks/modal_app.py`) after runtime changes.
