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
| **Exp 7B (Approved Best Speed/Quality Balance)** | Exp 6 + `--max-sequence-length 256` (human-verified: preserves full scene including background SUV) | **62.31 / 62.45 ms** | **53.60 / 53.73 ms** | `ap-wSUcKXziUaydNYWnirNxAF` | `bench_outputs_progressive/eager_visuals/selflift_zero/20261225_082033_817593` |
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

- **Sequence length `< 256` (e.g., `--max-sequence-length 128`, Exp 7):** **Rejected for visual quality.** Side-by-side human inspection confirmed that while `seq=128` reaches 54.36 ms eager / 51.16 ms compiled, it degrades scene/background preservation (replacing the background SUV with bushes on prompt 1). **`--max-sequence-length 256` (Exp 7B: 62.31 ms eager / 53.60 ms cached)** is the approved best speed/quality balance. **Do not reduce `max_sequence_length` below `256` in future runs.**
- **Custom Triton FP8 FlashAttention (`cuda_kernels/triton_fp8_attn.py`, Exp 3A `ap-ifsZutN7JIGk5i2CAZGNdI`):** High numerical fidelity (`cosine=0.9986`), but +2.4 to +3.1 ms *slower* than native PyTorch BF16 `flash_fwd_kernel` due to the 2 extra quantization/mean kernels and 6 temporary allocations per attention call. Left disabled by default (opt-in `--use-fp8-attention` only).

## Reproduction Commands

```bash
cd optimization_reference/klein4B

# Approved Best Speed/Quality Balance (Eager: 62.3 ms new / 53.6 ms cached, 0s compile, seq=256)
modal run --detach progressive_resolution_benchmark.py \
  --mode selflift_zero --use-taef2-for-selflift --optimization-profile cutlass-final \
  --eager-visual --use-static-act-scales --low-res-ref-for-low-steps --max-sequence-length 256

# Compiled with Approved seq=256 Guardrail
modal run --detach progressive_resolution_benchmark.py \
  --mode selflift_zero --use-taef2-for-selflift --optimization-profile cutlass-final \
  --use-static-act-scales --low-res-ref-for-low-steps --max-sequence-length 256
```
