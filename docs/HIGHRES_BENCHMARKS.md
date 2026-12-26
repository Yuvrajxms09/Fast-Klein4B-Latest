# High-Resolution (`480p` / `720p`) & Attention Benchmarks (`RTX-PRO-6000`)

All measurements below are live, warm-worker, uncached new-prompt end-to-end inference times on **NVIDIA RTX PRO 6000 Blackwell (`SM120`, CUDA 13.0, PyTorch `2.11.0+cu130`)** with `compile_graphs=False` (manual `CUDAGraph` replay), `max_sequence_length=256`, `SageAttention 2.2.0`, and offline 17-image/34-prompt calibrated NVFP4 scales (`1.15×`).

---

## 1. Decoupled Reference Resolution on `384p`, `480p`, and `720p` (`ap-8Q66kUg7A66AwoJKmxdzV5`)

Because FLUX.2 Klein concatenates noisy output tokens (`plane t=0`) and reference image tokens (`plane t=10`) along the sequence dimension, encoding the reference image at one or two tiers below the output resolution cuts `18–36%` of total tokens across every GEMM and attention block — **training-free, with sharp full-res outputs**:

| Config | Reference → Output | Total Image Tokens | Mean Latency | Speedup vs Matched | Stage Breakdown (`prep / s1 / s2 / s3 / s4 / dec`) |
|---|---|---:|---:|---:|---|
| **`384p_matched`** (default) | `576×384 → 576×384` | `1,728` | **`64.7–66.4 ms`** | baseline | `6.5 / 18.9 / 18.9 / 1.4 / 18.9 / 1.7 ms` |
| **`480p_matched`** | `720×480 → 720×480` | `2,700` | `95.82 ms` | `1.00×` | `7.2 / 28.1 / 28.1 / 1.7 / 28.1 / 2.4 ms` |
| **`480p_ref384p`** (recommended `480p`) | `576×384 → 720×480` | `2,214` | **`80.08 ms`** | **`1.20×` (`-15.7 ms`)** | `6.7 / 23.1 / 23.1 / 1.6 / 23.1 / 2.4 ms` |
| **`720p_matched`** | `1088×720 → 1088×720` | `6,120` | `219.01–221.61 ms` | `1.00×` | `10.1 / 68.6 / 67.2 / 3.5 / 66.6 / 5.4 ms` |
| **`720p_ref480p`** (balanced `720p`) | `720×480 → 1088×720` | `4,410` | **`151.54–152.70 ms`** | **`1.43–1.46×` (`-70 ms`)** | `6.9 / 46.4 / 45.3 / 2.5 / 44.9 / 5.3 ms` |
| **`720p_ref384p`** (fastest `720p`) | `576×384 → 1088×720` | `3,924` | **`135.07–136.05 ms`** | **`1.62–1.63×` (`-85 ms`)** | `6.7 / 40.9 / 40.5 / 2.3 / 40.0 / 5.5 ms` |

**Note on SM120 `max_rows`:** `cuda_kernels/sm120_nvfp4.py:prepare_linear` and `klein_fastest/buckets.py:SM120_NVFP4_MAX_ROWS` default to **`8192`** (verified `workspace_size == 0`), supporting all `384p`, `480p`, and `720p` matched & decoupled buckets out of the box.

---

## 2. `SageAttention 2.2.0` vs `SageAttention 3 Blackwell FP4` (`ap-orCnt3WHQFUhMRpt0y1fqC`)

**Conclusion: Keep `SageAttention 2.2.0` (`NHD`, `cos=0.9992`). Do NOT switch to `SageAttention 3` FP4 for image resolutions up to `720p`.**

Even at `S = 6,376` (`720p_matched`) — and even ignoring `[B,S,H,D] ↔ [B,H,S,D]` transpose overhead — `SageAttention 2.2.0` beats `SageAttention 3` FP4 in both speed and accuracy (`0.9992` vs `0.9813` cosine):

| Sequence Length (`B=1, H=24, D=128`) | `FA2` | `Sage2` (`cos=0.9992`) | `Sage3 FP4` (`cos=0.9813`) | `Sage3` no-transpose | E2E `Sage2` vs `Sage3` |
|---|---:|---:|---:|---:|---|
| `384p_matched` (`S=1,984`) | `0.223 ms` | **`0.181 ms`** | `0.248 ms` | `0.203 ms` | `64.7 ms` vs slower |
| `480p_ref384p` (`S=2,470`) | `0.272 ms` | **`0.222 ms`** | `0.317 ms` | `0.259 ms` | — |
| `480p_matched` (`S=2,956`) | `0.435 ms` | **`0.312 ms`** | `0.431 ms` | `0.368 ms` | — |
| `720p_ref384p` (`S=4,180`) | `0.754 ms` | **`0.560 ms`** | `0.674 ms` | `0.588 ms` | **`135.07 ms`** vs `145.99 ms` (`+10.9 ms`) |
| `720p_ref480p` (`S=4,666`) | `0.817 ms` | **`0.666 ms`** | `0.767 ms` | `0.657 ms` | **`152.70 ms`** vs `160.90 ms` (`+8.2 ms`) |
| `720p_matched` (`S=6,376`) | `1.515 ms` | **`1.104 ms`** | `1.303 ms` | `1.117 ms` | **`219.01 ms`** vs `236.66 ms` (`+17.7 ms`) |

`SageAttention 3` FP4's per-call quantization overhead is only amortized at video-length sequences (`S ≥ 12,000–30,000`).

---

## 3. Calibrated Static NVFP4 vs Runtime Dynamic NVFP4 (`ap-Kusp8xmK1Xb0kXFNXJhuSv`)

Controlled 26-prompt A/B test (12 hard facial edits + 14 darkness/nighttime/scene edits, seed `0`, `576×384`):

- **`static_calibrated` (`1.15×` scales + fused `Norm/AdaLN/SwiGLU → NVFP4`):** **`64.71 ms` mean** (`64.65 ms` median).
- **`dynamic_runtime` (`static_activation_scales=None`, live per-tensor `amax`):** `75.36 ms` mean (`75.12 ms` median) — **`+10.64 ms` slower** (`+1.5 ms` Qwen3 + `+9.0 ms` across 3 full transformer steps + `+0.2 ms` Step 3).
- **Quality:** Visually tied across all 26 pairs (up to `33.76 dB` PSNR on pitch-dark night edits; zero banding or clipping because NVFP4's per-16-element FP8 block scales remain 100% dynamic at runtime).

---

## 4. Why 1-GPU Denoising Step Parallelism Is Not Applicable

Denoising steps are sequentially dependent ($x_{t_{k+1}}$ requires $v_\theta(x_{t_k}, t_k)$). Speculative fixed-point solvers (ParaDiGMS/Picard) only help 20–50 step models across multiple GPUs; on 1 GPU for a 4-step distilled model, batching speculative steps saturates SM compute and increases latency. Extra VRAM (96 GB) is best used for multi-user batch throughput, while 2× GPUs with Tensor/Sequence Parallelism is the clean path if lossless sub-120 ms matched `720p` is ever needed.
