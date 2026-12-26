# FLUX.2 Klein 4B — Verified Good-Quality Configs Under 75 ms Eager (`seq=256`)

All configs below were verified on **Modal `RTX-PRO-6000` (Blackwell SM120, CUDA 13.0, PyTorch 2.11.0+cu130)** on `black-forest-labs/FLUX.2-klein-4B` (`576×384`, 4 steps, `SelfLift-zero + TAEF2`, `cutlass-final`, seed `0`, guidance `1.0`), with **`max_sequence_length = 256`** (human-verified quality guardrail; preserves background SUV, logos, lighting, and reflections).

## Saved Configs Summary

| Rank | Preset ID | New Prompt Eager (No Cache) | Cached Prompt Eager | Block/Step Skipping | Visual Quality (vs Exp 8 / Baseline) | Modal App ID | Saved Output Directory (Modal Volume) |
| :---: | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| **1** | `exp11a_fastest_53ms` | **52.95 ms** (med 53.08 ms) | **47.00 ms** (med 47.01 ms) | Step 2 only: 16/20 centered single blocks reused (Steps 1, 3, 4 & all double blocks 100% full) | **Spotless** (`cos = 0.9902` vs Exp 8; SUV, burger logo, headlights, rain intact) | `ap-u2n5nnVJ5xlSrYnGNWuPSp` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_093024_543684` |
| **2** | `exp10_zero_skip_56ms` | **~55–56 ms** (`58.46 ms` ungated Sage2; `-1.2 ms` gated `S>=1024`; `-1.5 ms` cached IDs/timesteps) | **~48–49 ms** (`51.86 ms` ungated) | **None (100/100 blocks, all 4 full steps)** | **Spotless** (`cos = 0.9928` vs Exp 8) | `ap-9R6KhwTO8XvN2D2u9vdRED` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_092617_508797` |
| **3** | `exp8_zero_skip_native_58ms` | **58.65 ms** (med 58.48 ms) | **50.75 ms** (med 50.56 ms) | **None (100/100 blocks, native BF16 FA2)** | **Spotless** (`cos = 0.9919` vs Exp 7B) | `ap-BIiBaEyGpScQsolAnSjIpU` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_090402_737528` |
| **4** | `exp7b_approved_62ms` | **62.31 ms** (med 62.45 ms) | **53.60 ms** (med 53.73 ms) | **None (100/100 blocks, dynamic Qwen3 scales, native BF16 FA2)** | **Spotless** (Human-approved reference balance) | `ap-wSUcKXziUaydNYWnirNxAF` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_082033_817593` |

---

## Exact Reproducible Commands

Run from `optimization_reference/klein4B` (commit `f1ce271` on `optimized-nvfp4-115ms` or `dedd39a` on `klein4b-108ms-repro`):

### 1. `exp11a_fastest_53ms` (52.95 ms new / 47.00 ms cached eager)
```bash
modal run --detach progressive_resolution_benchmark.py \
  --mode selflift_zero \
  --use-taef2-for-selflift \
  --optimization-profile cutlass-final \
  --eager-visual \
  --use-static-act-scales \
  --low-res-ref-for-low-steps \
  --max-sequence-length 256 \
  --use-sage-attention \
  --reuse-step2-blocks 16
```

### 2. `exp10_zero_skip_56ms` (~55–56 ms new / ~48–49 ms cached eager, zero block skipping)
```bash
modal run --detach progressive_resolution_benchmark.py \
  --mode selflift_zero \
  --use-taef2-for-selflift \
  --optimization-profile cutlass-final \
  --eager-visual \
  --use-static-act-scales \
  --low-res-ref-for-low-steps \
  --max-sequence-length 256 \
  --use-sage-attention
```

### 3. `exp8_zero_skip_native_58ms` (58.65 ms new / 50.75 ms cached eager, zero block skipping, native BF16 FA2)
```bash
modal run --detach progressive_resolution_benchmark.py \
  --mode selflift_zero \
  --use-taef2-for-selflift \
  --optimization-profile cutlass-final \
  --eager-visual \
  --use-static-act-scales \
  --low-res-ref-for-low-steps \
  --max-sequence-length 256
```

*(Machine-readable preset file: `optimization_reference/klein4B/best_configs_under_75ms.json`.)*
