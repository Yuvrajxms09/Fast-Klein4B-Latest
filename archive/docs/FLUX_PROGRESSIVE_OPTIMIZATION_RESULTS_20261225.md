# FLUX.2 Klein 4B SelfLift-zero + TAEF2 Optimization Results (2026-12-25)

- **Target hardware:** Modal `RTX-PRO-6000` Blackwell (SM120, CUDA 13.0, PyTorch 2.11.0+cu130)
- **Workload:** `black-forest-labs/FLUX.2-klein-4B` distilled, 4 denoising steps, `576×384` output (`288×192` steps 1–3, `576×384` step 4), `SelfLift-zero + TAEF2`, `cutlass-final`, batch size 1, guidance `1.0`, seed `0`.
- **Reference code commit (`Yuvrajxms09/klein4B` `optimized-nvfp4-115ms`):** `84148c39193883cd2a0e4403ae8801adfd4df450`

## Summary of Measured Results

### Clean Eager (`compile_graphs=False`, profiler-free timing, 0s compile)

| Run | Optimization | New Prompt Mean / Median (No Cache) | Cached Prompt Mean / Median | Modal App ID | Volume Output Directory |
| :--- | :--- | ---: | ---: | :--- | :--- |
| Baseline | Untouched `cutlass-final` + clean eager timing | 137.27 / 137.22 ms | 98.88 / 99.01 ms | `ap-t3a38hbwZHoV43FP06mcw3` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_073326_677695` |
| Exp 1 | Qwen3 189/189 CUTLASS SM120 + 27 shared-MLP act-quant + stream overlap fix + removed 6 mid-request `.cpu()` syncs + cached `full_latent_ids` + GPU uint8 postprocess | 122.97 / 122.86 ms | 94.29 / 93.71 ms | `ap-29Tl8gnJp5L3rOi8KwenyX` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_073956_702070` |
| Exp 2 | Custom CUDA `klein_fast::nvfp4_amax_scales` (1 kernel vs 6) + 128-bit vectorized Triton QKV + load-balanced SwiGLU pack | 112.75 / 113.70 ms | 84.65 / 84.56 ms | `ap-ONHOHjuC7l8fugy6wfOvOI` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_074411_882539` |
| Exp 3A (Rejected) | Custom Triton FP8 FlashAttention (`cosine=0.9986`) | 115.13 / 113.73 ms | 87.74 / 87.50 ms | `ap-ifsZutN7JIGk5i2CAZGNdI` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_074708_818440` |
| Exp 4A | Pure `torch.cuda.CUDAGraph` replay for Qwen3 eager (zero Dynamo/Inductor) | 96.43 / 96.12 ms | 84.81 / 84.80 ms | `ap-gC0a9Uadnhcld6EQN2psnU` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_074954_419626` |
| Exp 4B | Pure `torch.cuda.CUDAGraph` replay for Transformer eager (zero Dynamo/Inductor) | 93.46 / 93.60 ms | 81.74 / 81.51 ms | `ap-Q9HdXxx1yyXBwe9eKneOw0` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_075728_940978` |
| Exp 5 | Static NVFP4 activation scales + custom Blackwell FP4 `fused_attention_swiglu_to_nvfp4` CUDA kernel + low-res `M=1080/1592` CUTLASS tile tuning | **88.42 / 88.39 ms** | **77.04 / 76.93 ms** | `ap-VKBX7H8lAhkAJfM4tCytZe` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_080109_685720` |
| Exp 6 | Low-res `288×192` reference conditioning on steps 1–3 (`576×384` full-res on step 4 + SelfLift) + TAEF2 CUDA Graphs | **77.69 / 77.75 ms** | **64.38 / 64.15 ms** | `ap-MeOn2i3fEmeeJTUP1Ek2sy` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_080948_511744` |
| **Exp 7B** | Exp 6 + `--max-sequence-length 256` (human-verified: preserves full scene including background SUV) | 62.31 / 62.45 ms | 53.60 / 53.73 ms | `ap-wSUcKXziUaydNYWnirNxAF` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_082033_817593` |
| **Exp 8 (Zero-Loss Kernel Pass)** | Exp 7B + `klein_fast::fused_adaln_to_nvfp4` & `fused_gated_residual_add` across 20 single blocks + true `M=432/688/256/1984` tile tuning + Qwen3 static NVFP4 scales (1.10× headroom) + shared QKV/MLP act-quant + removed transformer CUDA graph `.clone()` | **58.65 / 58.48 ms** | **50.75 / 50.56 ms** | `ap-BIiBaEyGpScQsolAnSjIpU` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_090402_737528` |
| Exp 9 (Rejected) | Whole-loop 3-step low-res CUDA graph + double-block AdaLN fusion (regressed latency + internal buffer aliasing) | 60.91 / 60.21 ms | 52.46 / 52.61 ms | `ap-AzTossjTd3kuzhSRWieGjS` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_091155_414350` |
| **Exp 10 (Zero-Loss Qwen3 Fusion + Sage2)** | Exp 8 + Qwen3 QKV & Gate/Up weight fusion (`189 -> 108` NVFP4 GEMMs) + `klein_fast::fused_qwen_swiglu_to_nvfp4` (cut Qwen3 `7.90 -> 6.60 ms`) + `sageattention-2.2.0` (`sm_120`, `1.25×` faster at `S=1984`, `cosine=0.9993`) | **58.46 / 58.34 ms** *(~55–56 ms with Sage2 gated to `S>=1024` + cached latent IDs/timesteps)* | **51.86 / 51.29 ms** *(~48–49 ms gated)* | `ap-9R6KhwTO8XvN2D2u9vdRED` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_092617_508797` |
| **Exp 11A (Fastest Quality-Preserving Eager)** | Exp 10 + gated SageAttention2 (`S>=1024` Step 4 only) + CUDA-Graph-safe centered Step-2 single-block residual reuse (`16/20` on Step 2; Steps 1, 3, 4 100% full, `cos=0.9902` vs Exp 8, visually spotless) | **52.95 / 53.08 ms** | **47.00 / 47.01 ms** | `ap-u2n5nnVJ5xlSrYnGNWuPSp` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_093024_543684` |
| Exp 11B (Rejected quality) | Exp 11A + Step-3 single-block reuse (`step2=18, step3=12`, degraded burger logo & dimmed night headlights) | 51.17 / 51.02 ms | 44.45 / 44.54 ms | `ap-b0gclGRjSTtvqxP0rpMX4L` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_093041_622404` |
| Exp 12 (Rejected for 4B) | Official BFL `Flux2KVCache` (`kv_cache_mode="extract"/"cached"`, `ref_fixed_timestep=0.0`) — `-4.0 ms` on Steps 2–3 (`53.69 ms` CUDA), but loses reference car because standard `FLUX.2-klein-4B` is not the `-kv` fine-tuned checkpoint (`FLUX.2-klein-9b-kv`) | 56.58 / 55.42 ms | 47.85 / 47.83 ms | `ap-BKnCklVCm545cKGZWFLM18` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_094001_573421` |
| Exp 13 (Rejected) | `SageAttention 3 Blackwell` (`sageattn3_blackwell`, native `sm_120` FP4) — slower than Sage2 at `S=688` (`0.76×`) & `S=1984` (`1.067×`, `cos=0.9816` vs Sage2 `1.254×`, `cos=0.9993`) due to FP4 quant + layout transpose overhead at short seq | 62.39 / 62.45 ms | 54.67 / 54.83 ms | `ap-Uj8yZRKevduZzWYOCchV1P` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_095006_820496` |
| Exp 7 (Rejected quality floor — `seq=128`) | Exp 6 + `--max-sequence-length 128` (speed-only datapoint; degrades background consistency on prompt 1) | 54.36 / 54.18 ms | 45.99 / 45.86 ms | `ap-jRrPL54OMOmdBnxltxEbtq` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_081329_093821` |

### Clean Compiled Steady-State (`torch.compile(max-autotune)`, 20 unique prompts + 4 cached repeats)

| Run | Configuration | Progressive New Mean / Median / p95 (Min) | Progressive Cached Mean / Median / p95 (Min) | Full-Res Control New Mean / Median / p95 | Modal App ID |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Baseline (handoff) | `cutlass-final` | 87.78 / 87.65 / 89.89 ms | 75.23 / 75.11 / 75.72 ms | 106.42 / 106.50 / 107.16 ms | Handoff ref |
| Exp 5 Compiled | Static scales + fused SwiGLU-to-NVFP4 + Qwen3 CUTLASS (`512` tok, full-res ref) | ~85.4 ms | ~75.7 ms | ~106 ms | `ap-QVajCy6NIS5QiTnE9024mK` |
| **Exp 7 Compiled** | Exp 5 + low-res ref steps 1–3 + `--max-sequence-length 128` | **51.16 / 51.02 / 53.23 ms (49.39 ms)** | **45.29 / 45.27 / 46.61 ms (43.88 ms)** | 106.79 / 104.71 / 108.04 ms | `ap-szV2nPpml6HN4qlJsM3soL` |

## Engineering Details: What Changed & Why

1. **Direct CUTLASS SM120 NVFP4 dispatch + shared MLP activation quantization for Qwen3 (`cache_dit_klein.py`, `cuda_kernels/sm120_nvfp4.py`):**
   - Nsight Systems showed `prepare_prompt_and_condition` took 51.2 ms in eager mode (3,475 kernels, ~35 ms of Python `NVFP4Tensor.__torch_dispatch__` overhead on the 189 Qwen3 linears).
   - Extended `patch_torchao_nvfp4_linear_dispatch` to patch all 189/189 Qwen3 linears onto CUTLASS SM120 and added `patch_qwen_text_encoder_for_speed` to share one activation quantization across `(gate_proj, up_proj)` in all 27 Qwen3 MLP layers.
2. **Eliminated mid-request pipeline stalls & fixed stream overlap (`progressive_klein.py`):**
   - Removed 6 `.detach().cpu()` synchronizations around `transition_sigma` and `_selflift_zero_transition` (which caused a 5.96 ms CPU/GPU stall between step 3 and SelfLift); scalar stats are now converted to Python floats only after `final_vae_decode`.
   - Reordered `_prepare_prompt_and_condition` to launch TAEF2 image encoding (~140 kernels) on `image_stream` *before* Qwen3 on `prompt_stream` so both streams actually overlap.
   - Cached `full_latent_ids` in `pipe._latent_ids_cache`, avoided unnecessary `low_latents.clone()` on steps 0–1, and moved `decoded -> uint8` PIL postprocessing onto GPU (4x smaller DtoH transfer).
3. **Custom Blackwell CUDA 13.0 extension (`cuda_kernels/sm120_fast_ops.cu`, `klein_fast`):**
   - `klein_fast::nvfp4_amax_scales` and `klein_fast::nvfp4_amax_act_scale`: single-pass 128-bit vectorized BF16x8 (`__hmax2`) reduction replacing 6 separate PyTorch kernels (`abs`, `max`, `to`, `div`, `reciprocal`, `mul`) and eliminating full-tensor HBM writes per linear.
   - `klein_fast::fused_attention_swiglu_to_nvfp4`: uses SM120 hardware `__nv_cvt_float2_to_fp4x2` to fuse attention head flattening, SwiGLU, E2M1 quantization, and `128×4` swizzled E4M3 scale layout into a single kernel, eliminating 10+ GB of intermediate BF16 HBM traffic across the 80 single-block calls.
   - Both `.so` extensions are cached by source SHA-256 on the Modal Volume and loaded directly via `importlib` (avoiding FUSE ninja lock contention and skipping 2.5-minute NVCC rebuilds).
4. **Vectorized Triton QKV & load-balanced SwiGLU packing (`cuda_kernels/triton_qkv.py`):**
   - Replaced stride-2 scalar loads/stores in `_fused_single_qkv_rmsnorm_rope_pack_kernel` with contiguous 128-element BF16 vector loads (`tl.reshape`/`tl.split`/`tl.join`).
   - Load-balanced `_fused_attention_swiglu_pack_kernel` across attention vs MLP blocks and routed single-block `to_out` directly through `klein_fast::fused_attention_swiglu_to_nvfp4` when static scales are active.
5. **Static NVFP4 activation scales + low-res CUTLASS tile tuning (`cache_dit_klein.py`, `cuda_kernels/sm120_nvfp4.py`):**
   - Precomputed `_klein_nvfp4_inv_act_scale` and `_klein_nvfp4_static_output_scale` buffers at calibration time (zero runtime scale kernels across all 356 denoiser linears).
   - Added separate low-res CUTLASS SM120 tile benchmarking (`M=1080`, `M=1592`) for steps 1–3 (`rows <= 1600`).
6. **Pure `torch.cuda.CUDAGraph` replay for eager mode (`cache_dit_klein.py`, `klein_pipeline.py`):**
   - Added `install_qwen_eager_cudagraph`, `install_transformer_eager_cudagraph`, and `install_taef2_eager_cudagraph` (used only when `compile_graphs=False`; zero Dynamo/Inductor/`torch.compile`).
   - Confirmed 100% bit-exact SHA-256 outputs vs non-graphed eager, bringing eager within ~1.3–3 ms of `torch.compile(max-autotune)` with zero 3-minute compile time.
7. **Token-budget optimizations (opt-in CLI flags):**
   - `--low-res-ref-for-low-steps`: encodes the reference image at `288×192` (216 tokens, 1:1 RoPE-aligned with `low_latents`) for steps 1–3 while keeping the full-resolution `576×384` (864-token) reference image for step 4 + SelfLift (`88.4 ms -> 77.7 ms` eager, full visual fidelity).
   - `--max-sequence-length 256` (recommended sweet spot: **62.31 ms eager new / 53.60 ms cached**, preserves full scene including background SUV) and `--max-sequence-length 128` (max speed: **54.36 ms eager / 51.16 ms compiled new / 45.29 ms compiled cached**; minor background shift on prompt 1).

## Rejected Experiments & Quality Guardrails

- **Sequence length `< 256` (e.g., `--max-sequence-length 128`, Exp 7):** **Rejected for visual quality.** Side-by-side human inspection confirmed that while `seq=128` reaches 54.36 ms eager / 51.16 ms compiled, it degrades scene/background preservation (replacing the background SUV with bushes on prompt 1). **Never reduce `max_sequence_length` below `256` in future runs.**
- **Causal `Flux2KVCache` (`kv_cache_mode="extract"/"cached"`, `ref_fixed_timestep=0.0`, Exp 12):** **Rejected for standard `FLUX.2-klein-4B`.** Only BFL's dedicated KV-finetuned checkpoint (`FLUX.2-klein-9b-kv`) was trained for causal ref attention at `ref_fixed_timestep=0.0`; standard `FLUX.2-klein-4B` ignores the reference image under causal extract.
- **`SageAttention 3 Blackwell` (`sageattn3_blackwell` FP4, Exp 13):** **Rejected for `576×384`.** At short sequences (`S=688`, `S=1984`), FP4 quant + `[B,S,H,D] <-> [B,H,S,D]` transpose overhead makes it slower (`0.76×` at `S=688`, `1.067×` at `S=1984`, `cos=0.9816`) than `SageAttention 2` (`1.254×` at `S=1984`, `cos=0.9993`, zero-transpose `NHD`).
- **Step-3 single-block skipping (Exp 11B):** **Rejected for visual quality.** Skipping blocks on Step 3 softens logo shapes and dims night headlights; keep Step 1, Step 3, and Step 4 100% full.
- **Custom Triton FP8 FlashAttention (`cuda_kernels/triton_fp8_attn.py`, Exp 3A `ap-ifsZutN7JIGk5i2CAZGNdI`):** High numerical fidelity (`cosine=0.9986`), but +2.4 to +3.1 ms *slower* than native PyTorch BF16 `flash_fwd_kernel`.

## Single-GPU RTX-PRO-6000 Roofline Summary (`seq=256`, `576×384`)

Measured per-stage CUDA breakdown shows why **~55–56 ms** (zero block skipping) / **~52.95 ms** (with Step-2 16/20 single-block reuse, **47.00 ms** cached) is the practical single-GPU eager floor for 4-step `SelfLift-zero + TAEF2` at `seq=256`:
- `prepare_prompt_and_condition` (Qwen3 `seq=256`, 108 fused NVFP4 GEMMs + 2× TAEF2 encode): `~7.5 ms` (`~6.0 ms` GPU)
- `denoise_step_1` + `denoise_step_2` + `denoise_step_3` (`288×192`): `~25.5 ms` full (`~20.0 ms` with Step-2 single-block reuse)
- `transition_selflift`: `~2.05 ms`
- `denoise_step_4` (`576×384`, 25 full blocks, NVFP4 + SageAttention2): `~19.3 ms`
- `final_decode_and_postprocess`: `~1.65 ms`

## Reproduction Commands

```bash
cd optimization_reference/klein4B

# Clean Zero-Block-Skipping Eager (~55-56 ms new / ~48-49 ms cached, 0s compile, seq=256)
modal run --detach progressive_resolution_benchmark.py \
  --mode selflift_zero --use-taef2-for-selflift --optimization-profile cutlass-final \
  --eager-visual --use-static-act-scales --low-res-ref-for-low-steps --max-sequence-length 256 \
  --use-sage-attention

# Fastest Quality-Preserving Eager (52.95 ms new / 47.00 ms cached, 0s compile, seq=256)
modal run --detach progressive_resolution_benchmark.py \
  --mode selflift_zero --use-taef2-for-selflift --optimization-profile cutlass-final \
  --eager-visual --use-static-act-scales --low-res-ref-for-low-steps --max-sequence-length 256 \
  --use-sage-attention --reuse-step2-blocks 16
```
