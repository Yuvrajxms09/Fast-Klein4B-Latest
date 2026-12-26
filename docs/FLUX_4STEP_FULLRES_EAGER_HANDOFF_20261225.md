# Fresh-Chat Handoff: Full-Resolution 4-Step Eager FLUX.2 Klein 4B (~60–70 ms Target)

> **Copy-Paste Starter Prompt for the Fresh Chat:**
> ```text
> Read qwen-image-21-realtime-benchmark/AGENTS.md and
> qwen-image-21-realtime-benchmark/docs/FLUX_4STEP_FULLRES_EAGER_HANDOFF_20261225.md completely.
>
> Goal: Optimize the REAL full-resolution 4-step eager FLUX.2 Klein 4B pipeline
> (compile_graphs=False, NO SelfLift, NO low-res steps 1-3, NO DCT rewind, 576x384,
> guidance=1.0, seed=0, max_sequence_length>=256) on Modal RTX-PRO-6000 toward
> ~60-70 ms eager (no prompt caching) while preserving visual quality.
>
> Evaluation: Test 2 prompts per image across ALL 4 images in inputs/
> (blue_car_resize.jpeg, bird_reference.jpg, deadpool_reference.jpg, portrait_reference.jpg).
> Download output PNGs from the Modal Volume and visually inspect side-by-side before
> accepting any optimization.
>
> Speed rule: Work fast like a senior GPU engineer—launch 2-3 independent Modal apps
> in parallel using `modal run --detach` when running A/B sweeps or baselines, reuse
> cached CUDA `.so` builds on the Volume, and never re-test rejected ideas listed below.
> ```

**Created:** 2026-12-25  
**Target Hardware:** Modal `RTX-PRO-6000` Blackwell (SM120, CUDA 13.0, PyTorch `2.11.0+cu130`)  
**Reference Repo & Branch:** `Yuvrajxms09/klein4B` @ `optimized-nvfp4-115ms` (commit `f1ce271`)  
**Sync Mirror Repo:** `Yuvrajxms09/klein4b-108ms-repro` @ `main` (commit `dedd39a`)  
**Benchmark Repo:** `Yuvrajxms09/qwen-image-21-realtime-benchmark` @ `main` (commit `abaab12` + this handoff)

---

## 0. Fast Parallel Modal Workflow (Launch 2–3 Apps Simultaneously)

Always work in parallel to maximize throughput and avoid waiting on one job at a time:

1. **Launch 2–3 independent Modal apps at once** (in parallel tool calls / separate detached submissions) whenever testing parameter sweeps (e.g., baseline vs Step-2 skip `16` vs Step-2 skip `18`, or testing separate optimization flags):
   ```bash
   cd /Users/yuvraj/Desktop/qwen_realtime/qwen-image-21-realtime-benchmark/optimization_reference/klein4B

   # Always use --detach so remote apps survive local disconnects
   modal run --detach <script.py> <flags_variant_A>
   modal run --detach <script.py> <flags_variant_B>
   modal run --detach <script.py> <flags_variant_C>
   ```
2. **Wait for completion notifications — do NOT poll in a loop.** Record each printed App ID (`ap-...`) and check states once if needed via `modal app list --json`.
3. **Stop a failed/stuck app immediately (no `--yes` flag):**
   ```bash
   modal app stop <APP_ID>
   ```
4. **Download results & PNGs fast from the shared Volume (`flux2-klein-4b-diffusers-assets`):**
   ```bash
   modal volume get flux2-klein-4b-diffusers-assets <volume_output_dir> <local_dir>/
   ```
5. **Avoid slow rebuilds on every run:**
   - **CUDA `.so` cache:** Never pass a Modal Volume directory as `build_directory` to `torch.utils.cpp_extension.load()` (causes FUSE ninja lock hangs). Compile in `/tmp/klein_*_build_<hash>`, copy `.so` to `/mnt/flux2-klein-4b-assets/compiled_caches/...`, commit Volume, and load via `importlib.util.spec_from_file_location`.
   - **Image caching:** Keep `image = modal.Image...` steps in a stable order; only modify Python files copied at the end so Modal reuses the cached CUDA 13.0 + CUTLASS + `SageAttention 2.2.0` (`CC=gcc CXX=g++`) layer (~10–15s startup instead of 4+ min rebuilds).
   - **Parallel A/B caution:** Only launch concurrent runs when they do not overwrite the same local file before submitting (copying code at submit time snapshots each run safely).
   - **Network access:** `modal` CLI and `git push` require network access (outside sandbox); keep local edits, `py_compile`, and `git diff --check` sandboxed.

---

## 1. New Active Goal (Read This First)

Optimize the **real, full-resolution 4-step `FLUX.2-klein-4B` eager inference path** (`compile_graphs=False`, **no prompt caching** for the primary metric) on Modal `RTX-PRO-6000` to reach **~60–70 ms eager** while **preserving visual quality**.

### Explicitly OUT OF SCOPE for the New Chat
- **NO SelfLift** (`selflift_zero` is paused/archived as a completed reference track).
- **NO low-resolution steps 1–3** (`288×192` progressive denoising is out of consideration for now).
- **NO DCT rewind** (remains deferred).
- **NEVER reduce `max_sequence_length` below `256`** (human visual inspection proved `seq=128` degrades background/scene fidelity).

### Mandatory Quality & Multi-Image Evaluation Suite
Test **2 prompts per image** across all **4 input images** stored under `inputs/` (plus report both new-prompt uncached eager and cached-prompt eager, same seed `0`, `576×384`, guidance `1.0`, 4 full-res steps):

| Image File | Subject | Planned Prompts (2 per image) |
| :--- | :--- | :--- |
| `inputs/blue_car_resize.jpeg` | Vintage blue car with parked SUV & stone building | 1. `"make the blue car black"`<br>2. `"put the blue car in a night scene"` *(historical 3rd prompt: `"make the blue car a rainy season scene"`)* |
| `inputs/bird_reference.jpg` | Colorful yellow/green/blue bird on mossy branch | 1. `"change the color of the bird to pink"`<br>2. `"make it night time in the image"` |
| `inputs/deadpool_reference.jpg` | Deadpool cosplayer walking on an asphalt lot | 1. Color/outfit edit (e.g., `"change the red suit to blue"` — confirm exact wording)<br>2. Scene/lighting edit (e.g., `"make it night time in the image"` — confirm exact wording) |
| `inputs/portrait_reference.jpg` | Young man portrait (blond hair, white shirt, navy blazer) | 1. `"make him wear black sunglasses"`<br>2. `"make him bald"` |

Always download output PNGs from the Modal Volume and visually inspect side-by-side comparisons against the full-resolution reference before accepting any optimization.

---

## 2. Exact Baseline & Roofline for Full-Res 4-Step Eager (`576×384`, `seq=256`, No SelfLift)

Based on the measured per-stage CUDA breakdown from `ap-9V9NxpjzQ2TXF5XDeZEwLB` and `ap-BKnCklVCm545cKGZWFLM18` on `RTX-PRO-6000`:

| Stage (Full-Res 4-Step Eager, `seq=256`) | Measured / Estimated Time | Notes |
| :--- | ---: | :--- |
| `prepare_prompt_and_condition` (Qwen3 `seq=256`, 108 fused NVFP4 GEMMs + 1× full-res TAEF2 encode) | **~7.0–7.5 ms** | Overlapped streams; drops the extra low-res TAEF2 encode used by SelfLift |
| `setup_before_loop` (with `_cache_image_latent_ids=True` & `_cache_timesteps=True`) | **~0.3–1.0 ms** | Keep both cache flags enabled |
| 4 × full-res `576×384` denoising steps (`19.28 ms × 4`) | **~77.1 ms** | Zero block skipping; CUTLASS SM120 NVFP4 + static scales + fused AdaLN/SwiGLU-NVFP4 + SageAttention2 + CUDA Graph |
| SelfLift transition | **0.0 ms** | Eliminated (was `2.05 ms`) |
| Final TAEF2 decode + GPU uint8 postprocess + DtoH | **~1.62 ms** | CUDA-Graphed TAEF2 decoder |
| **Projected Starting Point (Zero Block Skipping)** | **~86 ms new / ~80 ms cached** | Down from `106.42 ms` historical *compiled* full-res control |

### Concrete Path from ~86 ms → ~70–73 ms Eager (and ~64–67 ms Cached)
1. **Step-2 centered single-block residual reuse (`16–18/20` single blocks on Step 2 only):**
   - Already implemented in `cache_dit_klein.py` (`install_single_block_residual_reuse`).
   - On a `19.28 ms` full-res step, the 20 single blocks cost ~13.8 ms; reusing 16–18 of them saves **~11–12.5 ms** (`86 ms -> ~73.5–75 ms` new / `~67–69 ms` cached) while keeping Steps 1, 3, 4 and all 5 double blocks on every step 100% full-res.
   - Verify visually across all 3 test images (bird, deadpool, blue car) before accepting.
2. **Double-block AdaLN + NVFP4 + gated residual fusion across all 4 full-res steps:**
   - Already written in `cache_dit_klein.py` (`install_fused_double_block_adaln`, currently not enabled in `prepare_transformer_for_speed`).
   - At `M=1728` (4× more tokens than low-res), fusing LayerNorm + AdaLN + NVFP4 quant + gated residual saves **~1.5–2.0 ms**.
3. **Qwen3 fused RMSNorm + NVFP4 quantization:**
   - Eliminates separate RMSNorm BF16 write + NVFP4 quant read across Qwen3's 27 layers (**~0.6–0.8 ms**).
4. **Pure CUDA Graph capture cleanup & eliminating inter-step copies:**
   - Ensure full-res 4-step runs reuse static `combined_ids` / `rope` / `static_out` buffers cleanly (**~0.5–1.0 ms**).
5. **Reaching ~60 ms uncached eager (blunt note):**
   - At `576×384`, `seq=256`, 1× `RTX-PRO-6000`, **~70–73 ms eager (~64–67 ms cached)** is realistic with Step-2 single-block reuse and zero quality loss. Reaching **~60 ms uncached eager** with full-res 4-step quality requires either more aggressive compute reduction (e.g., partial double/single reuse carefully validated on all 3 images, or quantization/model distillation changes) or switching to cached/async prompt encoding.

---

## 3. Proven Optimizations That WORK (Keep & Reuse)

Every item below was implemented, verified on Modal `RTX-PRO-6000`, and pushed in `klein4B@f1ce271`:

1. **Direct CUTLASS SM120 NVFP4 dispatch (`cache_dit_klein.py`, `cuda_kernels/sm120_nvfp4.py`):**
   - Patches **89/89** transformer NVFP4 linears + **189/189** Qwen3 NVFP4 linears directly onto CUTLASS 4.5.2 SM120 block-scaled Tensor Core kernels (bypasses TorchAO `NVFP4Tensor.__torch_dispatch__` Python overhead).
   - Uses `1.02` selection threshold in `cache_dit_klein.py` so static-scale linears stay on CUTLASS.
2. **Custom Blackwell CUDA 13.0 extension (`cuda_kernels/sm120_fast_ops.cu`, namespace `klein_fast`):**
   - `klein_fast::nvfp4_amax_scales` & `nvfp4_amax_act_scale`: single-pass vectorized BF16x8 reduction replacing 6 kernels per dynamic linear.
   - `klein_fast::fused_attention_swiglu_to_nvfp4`: uses `__nv_cvt_float2_to_fp4x2` + `128×4` swizzled E4M3 scales in one kernel across all 20 single blocks.
   - `klein_fast::fused_adaln_to_nvfp4`: two-pass in-register LayerNorm + AdaLN + NVFP4 quant + swizzled E4M3 scales (1 block per row, 192 threads for `dim=3072`).
   - `klein_fast::fused_gated_residual_add`: vectorized `int4` (8×BF16) fused `hidden + gate * attn`.
   - `klein_fast::fused_qwen_swiglu_to_nvfp4`: fused SwiGLU + NVFP4 quant + swizzled E4M3 scales for Qwen3's 27 fused MLP layers.
3. **Offline 17-Image / 34-Prompt Calibrated Static NVFP4 Activation Scales (`calibrated_static_nvfp4_scales.json`, `cache_dit_klein.py`, `calibrate_static_nvfp4_scales.py`):**
   - Calibrated across **all 17 diverse images** in `inputs/` × **34 diverse prompts** (**136 full-res `576×384` denoiser passes**) with **`1.15×` safety headroom** (`ap-QKryMtbLmIPfERXwhz3QFc`).
   - Holdout dynamic-vs-static parity on unseen prompts: `bird_reference.jpg` **27.96 dB PSNR / `0.9967` cosine**; `portrait_reference.jpg` **`0.9702` cosine**.
   - Auto-loaded in **0 ms** via `load_calibrated_static_nvfp4_scales(...)` from `optimization_reference/klein4B/calibrated_static_nvfp4_scales.json` (and backed up on Modal Volume at `compiled_caches/calibrated_static_nvfp4_scales_v1.json`) with automatic live-calibration fallback if topology changes.
   - Precomputes `_klein_nvfp4_inv_act_scale` and `_klein_nvfp4_static_output_scale` buffers for both transformer (`89` fused linears) and Qwen3 (`108` fused linears).
   - Reset `pipe._denoiser_input_buffer`, `_denoiser_image_ids_buffer`, `_denoiser_static_suffix_key`, `_denoiser_static_ids_key` to `None` after any `torch.inference_mode()` calibration to avoid inplace inference-tensor errors.
4. **Qwen3-4B QKV + Gate/Up NVFP4 weight fusion (`fuse_qwen3_qkv_and_gate_up` in `cache_dit_klein.py`):**
   - Fuses `189 -> 108` NVFP4 GEMMs (`27 × qkv_proj`, `27 × gate_up_proj`), eliminating underutilized small-M GEMMs and cutting Qwen3 from **8.71 ms → 5.95–6.60 ms**.
5. **Pure `torch.cuda.CUDAGraph` replay wrappers in eager mode (`cache_dit_klein.py`):**
   - `install_qwen_eager_cudagraph`, `install_transformer_eager_cudagraph` (no redundant `.clone()` on `static_out`), and `install_taef2_eager_cudagraph`. Zero Dynamo/Inductor/`torch.compile` latency, 0s compile time.
6. **`SageAttention 2.2.0` (`sm_120`, built in Modal image with `CC=gcc CXX=g++`):**
   - At `S=1984` (full-res `576×384` + `seq=256`): **1.254× faster** than native BF16 FA2 (`0.179 ms` vs `0.224 ms`, `cosine=0.9993`, zero-transpose `NHD` layout).
   - Gated to `S >= 1024` in `cuda_kernels/triton_qkv.py`, which is active on **every** full-res `576×384` step.
7. **Pipeline/CPU overhead fixes:**
   - `pipe._cache_image_latent_ids = True` and `pipe._cache_timesteps = True`.
   - Overlapped preparation: launch TAEF2 `image_stream` *before* Qwen3 `prompt_stream`.
   - Removed mid-request `.cpu()` syncs; GPU-side `decoded -> uint8` conversion before DtoH.
8. **CUDA-Graph-safe Step-2 single-block residual reuse (`install_single_block_residual_reuse`):**
   - Reuses centered `16/20` single blocks on Step 2 only (Steps 1, 3, 4 and all 5 double blocks 100% full). Verified spotless on SelfLift (`Exp 11A`: `52.95 ms` new / `47.00 ms` cached, `cos = 0.9902`).

---

## 4. Failed / Rejected Approaches (Do NOT Waste Time Re-Testing)

| Experiment / Idea | What Happened | Why It Failed / Was Rejected |
| :--- | :--- | :--- |
| **`max_sequence_length < 256`** (`seq=128`, Exp 7) | 54.36 ms eager / 51.16 ms compiled | **Quality failure:** replaces background SUV with bushes on prompt 1. Never go below `seq=256`. |
| **Causal `Flux2KVCache`** (`kv_cache_mode="extract"/"cached"`, `ref_fixed_timestep=0.0`, Exp 12) | Saved `-4.0 ms` on Steps 2–3 | **Model mismatch:** standard `FLUX.2-klein-4B` was NOT trained for causal ref attention at `t=0`; it drops the reference car and invents a new car. Only BFL's dedicated `FLUX.2-klein-9b-kv` checkpoint supports it. |
| **`SageAttention 3 Blackwell` FP4** (`sageattn3_blackwell`, Exp 13) | Slower (`0.76×` at `S=688`, `1.067×` at `S=1984`, `cos=0.9816`) | FP4 quant + `[B,S,H,D] <-> [B,H,S,D]` transpose overhead outweighs FP4 Tensor Core gain at short sequences. `SageAttention 2` (`1.254×`, `cos=0.9993`, `NHD`) beats it decisively. |
| **Custom Triton FP8 FlashAttention** (`triton_fp8_attn.py`, Exp 3A) | `+2.4 to +3.1 ms` slower than BF16 FA2 | 2 extra quant/mean kernels + 6 temporary tensor allocations per call (`cosine=0.9986`). |
| **Step-3 single-block skipping** (`step2=18, step3=12`, Exp 11B) | 51.17 ms eager | **Quality failure:** softened burger logo and dimmed night headlights. Keep Steps 1, 3, and 4 100% full. |
| **Whole-loop 3-step CUDA Graph** (Exp 9) | Slower (`60.9 ms`) + corrupted outputs | Internal transformer static buffer aliasing broke multi-step capture inside a single graph. |

---

## 5. Critical Engineering Gotchas (Save Hours in the Next Chat)

1. **Modal Volume Name:** `flux2-klein-4b-diffusers-assets` mounted at `/mnt/flux2-klein-4b-assets`.
2. **Prequantized Artifact:** `Yuvrajxms09/klein-torchao-artifacts` @ `7fd5321202831de6c833bd55f318c2f5e92a1bdd`.
3. **FUSE Ninja Lock Hang:** Never pass a Modal Volume directory as `build_directory` to `torch.utils.cpp_extension.load()`. Always compile in `/tmp/klein_*_build_<hash>`, copy the `.so` to Volume, commit, and load via `importlib.util.spec_from_file_location`.
4. **SageAttention Build on CUDA 13.0 Image:** Must pass `CC=gcc CXX=g++` (otherwise PyTorch picks up `clang++ 0.0.0` and fails).
5. **Local Python for PIL/numpy:** `/usr/bin/python3` has `numpy` and `PIL`; `/opt/homebrew/bin/python3` does not.
6. **Sandbox vs Network:** `modal` CLI and `git push` require network access (outside sandbox); keep edits, `py_compile`, and `git diff --check` local.
7. **Modal `app stop`:** Takes NO `--yes` flag (`modal app stop <APP_ID>`).

---

## 6. Key Code Map (`optimization_reference/klein4B/`)

- `cache_dit_klein.py` — CUTLASS SM120 dispatch, static NVFP4 calibration, Qwen3 QKV+Gate/Up weight fusion, fused single/double block AdaLN patches, Step-2 residual reuse, pure CUDA Graph wrappers for Qwen3 / Transformer / TAEF2.
- `cuda_kernels/sm120_fast_ops.cu` — `klein_fast` CUDA 13.0 extension (`nvfp4_amax_scales`, `fused_attention_swiglu_to_nvfp4`, `fused_adaln_to_nvfp4`, `fused_gated_residual_add`, `fused_qwen_swiglu_to_nvfp4`).
- `cuda_kernels/sm120_nvfp4.py` — Python wrapper & prequantized NVFP4 GEMM launcher.
- `cuda_kernels/sm120_nvfp4.cu` — CUTLASS 4.5.2 SM120 block-scaled NVFP4 GEMM kernels (`6` tile variants).
- `cuda_kernels/triton_qkv.py` — Vectorized Triton QKV/RoPE/SwiGLU packing + attention backend dispatcher (`SAGE_ATTENTION_BACKEND` gated to `S >= 1024`).
- `klein_pipeline.py` — `Flux2KleinPipeline` with `_cache_image_latent_ids`, `_cache_timesteps`, `_prompt_cache`, `_denoiser_input_buffer`.
- `taef2_vae.py` — TAEF2 encoder/decoder replacement.
- `best_configs_under_75ms.json` — Machine-readable snapshot of the completed SelfLift+TAEF2 `<75 ms` configs.
