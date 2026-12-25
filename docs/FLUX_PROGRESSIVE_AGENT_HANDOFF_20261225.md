> Optimize [target: clean eager end-to-end latency ≈100 ms per request and clean compiled steady-state latency ≈50 ms per request, with at least 90% of the current visual quality] for [FLUX.2 Klein 4B four-step progressive-resolution inference on Modal RTX-PRO-6000, targeting SelfLift-zero + TAEF2 only for this phase]. DCT rewind + TAEF2 is deferred until the SelfLift path is complete. There are no implementation-level restrictions: CUDA, Triton, C, C++, PTX, CUTLASS, custom extensions, graph/kernel fusion, and related low-level techniques are all allowed when they are maintainable, reproducible, and validated.
>
> Run [exact benchmark command: `cd optimization_reference/klein4B && modal run --detach progressive_resolution_benchmark.py --mode selflift_zero --use-taef2-for-selflift --optimization-profile cutlass-final --eager-visual`] before making changes and record the baseline. Run it again after every change. Only keep changes that measurably improve the metric and pass [test command: `python -m py_compile optimization_reference/klein4B/progressive_klein.py optimization_reference/klein4B/progressive_resolution_benchmark.py optimization_reference/klein4B/progressive_profile.py && git diff --check`, plus same-seed visual/manifest comparison for SelfLift] with zero visual or functional regressions.

# Flux clean progressive-resolution agent handoff

This document is the compact, evidence-backed handoff for a new agent working
on the active FLUX.2 Klein 4B progressive-resolution benchmark. It identifies
the current SelfLift target, the deferred DCT alternative, and the most recent
profiler artifacts without requiring the raw profiler files to be pasted into
the new conversation.

## 1. Active scope and non-negotiable contract

The active project is FLUX.2 Klein 4B (“Flux clean”) on Modal RTX PRO 6000.
Qwen Image, SpotEdit, shader-only editing, and `code_as_pixels` are historical
archives and are not active optimization directions.

The active request contract is:

- Model: `black-forest-labs/FLUX.2-klein-4B`, distilled.
- GPU: Modal `RTX-PRO-6000` Blackwell, compute capability 12.0.
- Batch size: 1.
- Output: 576x384, represented in metadata as `[height, width] = [384, 576]`.
- Progressive grid: 288x192 for denoising steps 1–3, then 576x384 for step 4.
- Denoising: exactly four distilled denoiser evaluations. Do not add steps.
- Guidance: `1.0`.
- Seed: `0`.
- Input: `blue_car_resize.jpeg`.
- Current profiler prompt: `make the blue car black`.
- Attention: native.
- Transformer backend: `cutlass-final`, runtime NVFP4 transformer, CUTLASS
  SM120 dispatch.
- Text/conditioning artifact:
  `Yuvrajxms09/klein-torchao-artifacts@7fd5321202831de6c833bd55f318c2f5e92a1bdd`.
- Model Volume: `flux2-klein-4b-diffusers-assets`, mounted at
  `/mnt/flux2-klein-4b-assets`.

Do not silently change resolution, step count, scheduler semantics, VAE path,
quantization policy, attention backend, cache policy, or prompt-cache class
while making a profiler or latency claim.

## 2. Current code map

The local reference checkout is intentionally ignored by the Git repository
because it is a third-party research checkout. Preserve its user changes and
inspect its Git status before editing it:

```text
/Users/yuvraj/Desktop/qwen_realtime/qwen-image-21-realtime-benchmark/optimization_reference/klein4B
```

The main implementation files are:

| File | Responsibility |
| --- | --- |
| [`progressive_klein.py`](../optimization_reference/klein4B/progressive_klein.py) | Four-step DCT rewind and SelfLift-zero transitions; scheduler/timestep alignment; shared conditioning reuse. |
| [`progressive_resolution_benchmark.py`](../optimization_reference/klein4B/progressive_resolution_benchmark.py) | Modal image, Volume, pre-quantized loader, CUTLASS profile, compiled benchmark, eager visual entrypoint, and timing contract. |
| [`progressive_profile.py`](../optimization_reference/klein4B/progressive_profile.py) | Modal PyTorch Profiler/Nsight capture entrypoints, manifests, preflights, and eager/compiled profiler modes. |
| [`klein_pipeline.py`](../optimization_reference/klein4B/klein_pipeline.py) | Local FLUX.2 Klein pipeline and image-latent preparation. Preserve the existing user modification. |
| [`taef2_vae.py`](../optimization_reference/klein4B/taef2_vae.py) | Approved TAEF2 integration and the explicitly approximate TAEF2 SelfLift contract. |

Important symbols:

- `progressive_klein.py:dct_upsample_2x`: DCT spectral expansion and rewind.
- `progressive_klein.py:_selflift_zero_transition`: four-step SelfLift-zero
  transition, including clean-state recovery, VAE/pixel correction, sparse
  residual selection, and re-noising.
- `progressive_klein.py:_prepare_prompt_and_condition`: encodes the
  full-resolution reference image once before denoising.
- `progressive_klein.py:run_progressive_request`: enforces exactly four steps,
  runs three low-resolution forwards, performs one transition, and runs the
  fourth full-resolution forward.
- `progressive_resolution_benchmark.py:_configure_pipeline`: applies the
  selected backend and optionally installs `torch.compile`.
- `progressive_resolution_benchmark.py:benchmark_progressive`: compiled
  steady-state benchmark with 20 unique prompts plus four repeats.
- `progressive_resolution_benchmark.py:render_eager_visuals`: eager visual
  rendering with `compile_graphs=False` and autotuning disabled.
- `progressive_profile.py:profile_eager_pytorch`: eager SelfLift PyTorch
  capture used for the latest profiler artifact.
- `progressive_profile.py:profile_eager_nsys`: eager SelfLift Nsight Systems
  capture used for the latest profiler artifact.

The explicit eager profiler entrypoints were added so that “compile disabled”
means `compile_graphs=False` in the loader. The existing compiled profiler
entrypoints remain separate and unchanged in behavior.

## 2a. Read local profiler artifacts before downloading anything

The profiler artifacts are already present locally. Read the local files first;
do not download duplicate copies from the Modal Volume unless a required file
is missing or its integrity must be rechecked.

Local artifact root:

```text
/Users/yuvraj/Desktop/qwen_realtime/qwen-image-21-realtime-benchmark/profiler_trace/
```

Relevant local paths:

```text
# Earlier compiled DCT artifacts
profiler_trace/dct_pytorch_trace.json
profiler_trace/dct_nsight_systems.nsys-rep

# Earlier compiled SelfLift artifacts; use only if specifically needed
profiler_trace/selflift_pytorch_trace.json
profiler_trace/selflift_nsight_systems.nsys-rep

# Latest compile-disabled/eager SelfLift artifacts
profiler_trace/eager_selflift/pytorch_trace.json
profiler_trace/eager_selflift/pytorch_operator_summary.txt
profiler_trace/eager_selflift/pytorch_manifest.json
profiler_trace/eager_selflift/pytorch_torchtrace_skill_report.txt
profiler_trace/eager_selflift/nsys_report.nsys-rep
profiler_trace/eager_selflift/nsys_report.sqlite
profiler_trace/eager_selflift/nsys_manifest.json
```

The eager SelfLift directory also contains the request manifests, logs, and
saved output image. The raw traces are diagnostic artifacts, not clean latency
measurements; use their manifests to confirm execution mode and their reports
to understand bottlenecks before proposing new work.

## 2b. Detached Modal optimization protocol

Long-running eager benchmarks, visual checks, profiler captures, and isolated
kernel experiments must be submitted with `modal run --detach`. This keeps the
remote App alive if the local terminal disconnects. The agent must not wait for
one remote job to finish before submitting an independent job.

Use one Modal App per isolated experiment. Submit independent jobs back to back
or from separate terminal sessions, record each printed App ID and expected
Volume artifact directory, then return to code analysis instead of polling:

```bash
cd /Users/yuvraj/Desktop/qwen_realtime/qwen-image-21-realtime-benchmark/optimization_reference/klein4B

# Independent eager visual/latency validation job
modal run --detach progressive_resolution_benchmark.py \
  --mode selflift_zero --use-taef2-for-selflift \
  --optimization-profile cutlass-final --eager-visual

# Independent eager PyTorch trace job, if profiling is explicitly needed
modal run --detach progressive_profile.py::profile_eager_pytorch \
  --mode selflift_zero

# Independent eager Nsight Systems job, if profiling is explicitly needed
modal run --detach progressive_profile.py::profile_eager_nsys \
  --mode selflift_zero
```

Parallel submission is allowed only when the jobs are independent and each
writes a unique timestamped artifact directory. Never run two jobs that mutate
the same source checkout, overwrite the same Volume path, or represent the
same experiment with different hidden settings. Do not combine benchmark,
profiler, kernel-build, and visual-regression work in one long-lived App.
Profiler jobs are diagnostic and must never be used as clean latency results.

After submission, do not continuously stream logs or use a polling loop. When
results are needed, check App state once with `modal app list --json`, then
inspect the expected Volume manifest and artifacts. If a job fails during
startup or enters a crash loop, immediately stop that exact App and preserve
the failure evidence:

```bash
modal app stop --yes <APP_ID>
```

Do not retry the same failure unchanged. First identify and fix the concrete
configuration, import, image, volume, or code problem; then submit a fresh App
with a new artifact path. A detached submission is not complete until its
machine-readable manifest and required outputs are written to the Volume.

## 2c. Use the existing Modal wiring; do not recreate it

The active Modal setup is already implemented in these working scripts:

- [`progressive_resolution_benchmark.py`](../optimization_reference/klein4B/progressive_resolution_benchmark.py): active eager visual/validation entrypoint and compiled benchmark entrypoint.
- [`progressive_profile.py`](../optimization_reference/klein4B/progressive_profile.py): active eager PyTorch and Nsight Systems profiler entrypoints, plus their preflights.
- [`progressive_klein.py`](../optimization_reference/klein4B/progressive_klein.py): the four-step SelfLift/DCT request implementation imported by both scripts.

The scripts already define the correct deployment wiring:

- GPU: `RTX-PRO-6000`.
- Model Volume: `flux2-klein-4b-diffusers-assets`, mounted at
  `/mnt/flux2-klein-4b-assets`.
- Hugging Face secret: `huggingface-secret`.
- Model source: the mounted Volume, not a new model download.
- Pre-quantized artifact: `Yuvrajxms09/klein-torchao-artifacts` at the pinned
  revision recorded near the top of this document.
- Container: NVIDIA CUDA 13.0 development image with the pinned PyTorch,
  Diffusers, TorchAO, CUTLASS 4.5.2 headers, and required packages.
- Remote source checkout: `/root/klein4B`, copied from the local
  `optimization_reference/klein4B` directory when the Modal image is built.

Do not create a second Modal image, volume, secret, model loader, CUTLASS
clone, or weight-download path for an ordinary experiment. Do not switch to
`modal serve`, `modal deploy`, a different GPU, or a historical benchmark
script. If the active script imports successfully and its configuration is
unchanged, submit it directly.

The command-line behavior is important:

- `progressive_resolution_benchmark.py --eager-visual` calls
  `render_eager_visuals.remote(...)`, which sets `compile_graphs=False` and
  disables autotuning. This is the required path for the current SelfLift
  target.
- The same script without `--eager-visual` calls
  `benchmark_progressive.remote(...)`, which is the compiled benchmark path;
  do not use it for the current eager target.
- When the compiled target is intentionally being measured, use the existing
  compiled command and keep compilation/autotuning outside measured samples:

  ```bash
  modal run --detach progressive_resolution_benchmark.py \
    --mode selflift_zero --use-taef2-for-selflift \
    --optimization-profile cutlass-final
  ```

  This compiled command is for the separate ≈50 ms goal; it does not replace
  the current eager target or its `--eager-visual` command.
- `progressive_profile.py::profile_eager_pytorch` and
  `progressive_profile.py::profile_eager_nsys` explicitly call the loader with
  `compile_graphs=False`.
- `profile_pytorch` and `profile_nsys` are compiled profiler entrypoints and
  are not interchangeable with the eager entrypoints.

Only run a Modal preflight when the image, imports, profiler installation, or
deployment wiring changed, or when a startup failure needs diagnosis:

```bash
cd /Users/yuvraj/Desktop/qwen_realtime/qwen-image-21-realtime-benchmark/optimization_reference/klein4B

modal run --detach progressive_profile.py::preflight_pytorch
modal run --detach progressive_profile.py::preflight_nsys
```

A preflight is not an inference benchmark and must not be used as the latency
baseline. Once it succeeds, submit the actual isolated job with the commands
above. If a preflight or job reports an import, image, volume, or secret error,
stop that App, fix the concrete wiring issue in the existing script, and
submit a fresh App; do not work around it by silently changing the model,
volume, GPU, quantization, or execution mode.

## 2d. Agent operating loop: reason first, then keep progressing

The first job in every new session is to read this handoff, `AGENTS.md`, the
active reference scripts, the local profiler manifests/reports, and the current
Git status. The agent must form an evidence-based hypothesis and identify one
isolated change before launching work. It must not start by guessing at Modal
commands or by repeating an old experiment.

Use this loop:

1. Read the handoff and inspect the current code, local traces, manifests, and
   reference implementations.
2. State the single variable being changed, the expected bottleneck, the exact
   baseline command, the expected artifact path, and the acceptance test.
3. Submit the baseline or experiment with `modal run --detach`, record the App
   ID and artifact path, and do not wait for the remote request to finish.
4. While the App runs, continue useful independent work: inspect kernels and
   call sites, compare reference implementations, prepare the next minimal
   patch, run local syntax/static checks, verify artifact-path uniqueness, and
   review the profiler evidence already available locally.
5. Independent Modal jobs may be submitted in parallel. They must use separate
   App IDs, unique artifact directories, the same declared benchmark contract,
   and no shared mutable output path. Never launch a dependent experiment just
   because a previous job is still running; prepare it, but wait for the
   previous result before deciding whether to keep or stack the change.
6. When a result is needed, check the specific App once, read its manifest and
   saved outputs, compare timing and quality against the baseline, and accept
   or reject the change. Do not repeatedly poll or stream logs.
7. Repeat the loop, keeping only measured improvements that pass the zero-
   regression gate. Stop and terminate the exact App on a hard error.

The eager target is approximately 100 ms clean end-to-end per request with
`compile_graphs=False` and profiler-free timing. The compiled target is
approximately 50 ms clean steady-state per request after compilation and
autotuning are complete and excluded from measured samples. These are goals,
not existing measurements: every claim must include the execution mode,
resolution, four-step schedule, timing boundary, quality comparison, and saved
manifest. Profiler wall time is never a latency result.

## 3. Current candidate and deferred alternative

The active optimization target for this phase is:

1. **SelfLift-zero + TAEF2**

**DCT rewind + TAEF2** remains a measured, documented alternative, but it is
deferred. Do not spend optimization or profiling work on DCT until the active
SelfLift target reaches its acceptance bar or is explicitly reopened.

They use the same model, input, four-step schedule, backend, and output
resolution. The current compiled `cutlass-final` benchmark is:

| Method | Progressive new prompt mean / median / p95 | Full-resolution control new prompt mean / median / p95 | Progressive cached prompt mean / median / p95 |
| --- | ---: | ---: | ---: |
| DCT rewind + TAEF2 | **87.23 / 86.55 / 90.60 ms** | 107.54 / 107.48 / 109.07 ms | **74.60 / 74.59 / 74.93 ms** |
| SelfLift-zero + TAEF2 | **87.78 / 87.65 / 89.89 ms** | 106.42 / 106.50 / 107.16 ms | **75.23 / 75.11 / 75.72 ms** |

These are clean compiled benchmark rows, not profiler timings. Compilation and
autotuning were completed before the measured request samples. DCT and
SelfLift+TAEF2 differ by only about 0.55 ms on new-prompt mean latency and
about 0.63 ms on cached-prompt mean latency. Neither method has been rejected
on visual grounds; both are current human-comparison candidates.

### SelfLift VAE qualification

The current top SelfLift candidate is **SelfLift-zero + TAEF2**, but it is an
explicit fast approximation. Official/reference SelfLift requires the native
FLUX.2 encoder-decoder VAE and its BatchNorm latent contract. TAEF2 replaces
that contract. The code and manifests label this path as:

```text
vae=taef2_approximate_selflift
selflift_vae_contract=taef2_approximation
```

Do not describe SelfLift+TAEF2 as exact native-VAE SGLang parity. It is the
practical speed/quality candidate the project currently measures.

## 4. Correctness state of the progressive implementation

The earlier low-quality outputs were caused by concrete porting defects, not
by evidence that four-step progressive resolution is inherently unusable.
The repaired implementation is documented in
[`FLUX_PROGRESSIVE_FAILURE_ANALYSIS.md`](FLUX_PROGRESSIVE_FAILURE_ANALYSIS.md).

The repaired state includes:

- DCT/IDCT ordering, orthonormal scaling, float32 coefficient work, top-left
  low-frequency coefficient embedding, float32 noise padding, and rewind
  factor aligned with the SGLang/SPEED reference structure.
- Effective transition sigma calculated for the 2x expansion.
- Patched scheduler sigma and timestep passed to the fourth denoiser call and
  scheduler step.
- Scheduler state restored in a `finally` block.
- SelfLift clean-state recovery uses the saved pre-step sample and matching
  velocity/timestep rather than mixing states from different flow times.
- SelfLift direct lifting occurs in the native VAE-latent representation before
  pixel-branch comparison, then converts back to the model representation.
- Bicubic pixel resize, `w_min=0.7`, `rho=0.4`, and `noise_shift=0.97` match the
  documented reference parameters used by the current path.
- Sparse correction selection follows the SGLang quantile-based formulation.
- The full-resolution reference image is encoded once before denoising and the
  same image latent and image IDs are reused at all four stages. There is no
  low-resolution reference-image re-encode in the current implementation.

The first three denoiser calls operate on the low grid; the fourth operates on
the full grid. That is the only resolution change. No extra denoising step is
used for DCT or SelfLift.

## 5. The two most recent profiler artifacts

The latest profiler request was **eager SelfLift-zero + TAEF2**, not compiled
SelfLift. It was intentionally captured with `compile_graphs=False` to remove
`torch.compile`, Dynamo, Inductor, and compile autotuning from the profiled
request.

### Local artifact directory

All downloaded recent artifacts are here:

```text
/Users/yuvraj/Desktop/qwen_realtime/qwen-image-21-realtime-benchmark/profiler_trace/eager_selflift/
```

Contents:

```text
pytorch_trace.json                 # PyTorch Chrome trace, 39.5 MB
pytorch_operator_summary.txt      # PyTorch operator table
pytorch_manifest.json              # PyTorch request/config/checksums
pytorch_request_result.json       # request result metadata
pytorch_output.png                # captured output
pytorch_torchtrace_skill_report.txt

nsys_report.nsys-rep              # Nsight Systems report, 675,073 bytes
nsys_report.sqlite                # exported Nsight SQLite, 1,961,984 bytes
nsys_manifest.json                # Nsight status/checksums
nsys_request_result.json           # child request metadata
nsys_profile.log                  # capture log
nsys_export.log                   # SQLite export log
nsys_output.png                   # captured output
```

The two output PNGs have identical SHA-256:

```text
e86524cbce142b2de78c3e022ab8f1f31a4373f2ce4171ef585b8f729bfafdb6
```

### Remote Modal Volume locations

Volume:

```text
flux2-klein-4b-diffusers-assets
```

Mount:

```text
/mnt/flux2-klein-4b-assets
```

PyTorch run directory:

```text
/mnt/flux2-klein-4b-assets/profiling/flux_clean_progressive/20261225T064240Z_eager_progressive_cutlass_final_taef2_selflift_zero_pytorch
```

Nsight Systems run directory:

```text
/mnt/flux2-klein-4b-assets/profiling/flux_clean_progressive/20261225T064240Z_eager_progressive_cutlass_final_taef2_selflift_zero_nsys
```

The exact download commands are:

```bash
modal volume get -e main flux2-klein-4b-diffusers-assets \
  profiling/flux_clean_progressive/20261225T064240Z_eager_progressive_cutlass_final_taef2_selflift_zero_pytorch/pytorch_trace.json \
  profiler_trace/eager_selflift/pytorch_trace.json

modal volume get -e main flux2-klein-4b-diffusers-assets \
  profiling/flux_clean_progressive/20261225T064240Z_eager_progressive_cutlass_final_taef2_selflift_zero_nsys/flux_clean_progressive.nsys-rep \
  profiler_trace/eager_selflift/nsys_report.nsys-rep
```

### Artifact integrity

The local files were downloaded from the Volume and their hashes match the
remote manifest entries:

| Artifact | SHA-256 |
| --- | --- |
| `pytorch_trace.json` | `9193d767ce05a4191d93197b5946bccd1715811fd959cd7932ae1d2a0178d8b8` |
| `pytorch_operator_summary.txt` | `c47f7709e795e378c44295feae0953babff1b1dad4539bf56bd2546228136490` |
| `nsys_report.nsys-rep` | `4f1a5f6c823db7f6e1b154f830e0a84ca7abe018b897ffed5cdea1196db3f011` |
| `nsys_report.sqlite` | `82c96fe8e9d077a8cc3d08e88c2e12a75f5d24466a63686766efaf4c59e36b30` |
| `pytorch_output.png` / `nsys_output.png` | `e86524cbce142b2de78c3e022ab8f1f31a4373f2ce4171ef585b8f729bfafdb6` |

The raw traces and `.nsys-rep`/SQLite databases are intentionally not Git
artifacts. Keep them in the local `profiler_trace` directory and Modal Volume.
Do not vendor them, model weights, credentials, or Volume contents.

## 6. Eager PyTorch Profiler evidence

The PyTorch analysis used the cloned
[`Shan2L/torchtrace-skill`](https://github.com/Shan2L/torchtrace-skill)
workflow, specifically its `trace_overview`, `category_duration`,
`operator_hotspots`, `aten_hotspots`, `gpu_kernels`, `sync_waits`,
`memory_copies`, `rank_activity`, `rank_longest_slices`, and `top_slices`
presets. The local clone and Perfetto binary are:

```text
/Users/yuvraj/Desktop/qwen_realtime/torchtrace-skill/
/Users/yuvraj/Desktop/qwen_realtime/torchtrace-skill/.tools/trace_processor
```

The generated report is:

```text
/Users/yuvraj/Desktop/qwen_realtime/qwen-image-21-realtime-benchmark/profiler_trace/eager_selflift/pytorch_torchtrace_skill_report.txt
```

Trace inventory:

- 91,046 Perfetto slices.
- 6 thread tracks.
- 20 processes.
- 43,400 CPU operations.
- 8,758 GPU kernel slices.
- 13,703 CUDA runtime events.
- 63 GPU memcpy events.
- 523 GPU memset events.
- No trace-health import warning was reported for this 39.5 MB trace.

Manifest timing:

- `compile.enabled=false`.
- Eager validation request: 1,225.1 ms.
- Eager warmups: 792.7, 142.6, 139.5, 144.0, and 140.9 ms.
- Stable post-first-warmup eager window: approximately 139–144 ms.
- PyTorch capture wall time: 6,558.5 ms including profiler overhead.

The 6.56-second PyTorch capture wall time is not latency. The profile used
`record_shapes=true` and `profile_memory=true`, which impose heavy overhead.
The trace's logical request annotations are also inflated by profiler
instrumentation: the CPU request range is about 218.3 ms and the main GPU
request annotation is about 132.6 ms. Use the eager warmups as the closest
available timing boundary, not the PyTorch capture wall time.

### PyTorch operator evidence

The largest CPU-side operator totals are:

| Operator | Calls | CPU total |
| --- | ---: | ---: |
| `aten::linear` | 189 | 53.21 ms |
| `aten::to` | 1,721 | 21.47 ms |
| `aten::_to_copy` | 1,074 | 20.55 ms |
| `aten::copy_` | 1,284 | 18.47 ms |
| `aten::abs` | 1,094 | 11.91 ms |
| `aten::mul` | 1,399 | 10.96 ms |
| `aten::_scaled_mm` | 189 | 9.57 ms |
| `aten::max` | 545 | 9.36 ms |
| `aten::scaled_dot_product_attention` | 127 | 7.36 ms |
| `aten::conv2d` | 164 | 6.05 ms |

Important GPU/operator rows include:

- `klein_sm120::nvfp4_gemm_out`: 39.52 ms across 356 calls.
- CUTLASS block-scaled GEMM: 35.88 ms in the top listed kernel row.
- Flash attention: 15.91 ms across 100 calls.
- Fused attention/SwiGLU packing: 4.82 ms across 80 calls.
- NVFP4 activation quantization: 2.60 ms across 545 calls.
- Native convolution kernels: approximately 2.22 ms.
- DCT is not present in this run; this is SelfLift transition data.

The PyTorch stage rows show all four denoiser stages and the SelfLift
transition. The outer annotation string still contains the historical name
`flux_clean.compiled_progressive.request`; that is a naming defect in the
profiler labels only. It does not mean the eager run used `torch.compile`.

## 7. Eager Nsight Systems evidence

Nsight metadata:

- Version: `2026.5.1.161-265138896106v0`.
- `capture.exit_code=0`.
- `export_exit_code=0`.
- Report size: 675,073 bytes.
- SQLite export size: 1,961,984 bytes.
- Nsight smoke probe: 62,427 bytes and successful.
- `CuptiUseRawGpuTimestamps=false`.
- No CUDA Graph kernel rows were captured; one small graph activity record is
  present, but `graph_kernel_rows=0`.

The outer NVTX request range is 152.342 ms. Stage ranges are:

| NVTX stage | Range duration |
| --- | ---: |
| `prepare_prompt_and_condition` | 51.167 ms |
| `denoise_step_1` | 19.614 ms |
| `denoise_step_2` | 18.371 ms |
| `denoise_step_3` | 18.420 ms |
| `transition_selflift_zero` | 4.365 ms |
| `denoise_step_4` | 18.622 ms |
| `final_vae_decode` | 1.555 ms |

Direct GPU kernel attribution inside those ranges is:

| Stage | Direct GPU kernel time |
| --- | ---: |
| Preparation | 15.459 ms |
| Denoising step 1 | 14.058 ms |
| Denoising step 2 | 17.281 ms |
| Denoising step 3 | 17.161 ms |
| SelfLift transition | 2.061 ms |
| Denoising step 4 | 15.215 ms |
| TAEF2 decode | 1.335 ms |

The Nsight request contains 8,758 kernel rows and 99.434 ms of direct kernel
time. The largest kernel families are:

| Kernel family | Calls | Total GPU time |
| --- | ---: | ---: |
| CUTLASS SM120 block-scaled GEMM | 288 | 35.967 ms |
| PyTorch Flash attention | 100 | 15.497 ms |
| Fused attention/SwiGLU packing | 80 | 4.816 ms |
| Elementwise binary kernel | 777 | 4.636 ms |
| Additional CUTLASS block-scaled GEMM | 189 | 4.118 ms |
| Reduction/max kernel | 546 | 3.504 ms |
| Abs elementwise kernel | 546 | 2.868 ms |
| Fused QKV/RMSNorm/RoPE packing | 80 | 2.634 ms |
| NVFP4 quantization kernel | 545 | 2.475 ms |

CUDA runtime API totals are:

| Runtime API | Calls | API time |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 7,778 | 21.565 ms |
| `cudaMemcpyAsync` | 63 | 17.525 ms |
| `cuLaunchKernelEx` | 914 | 2.612 ms |
| `cudaMemsetAsync` | 532 | 1.570 ms |
| `cudaStreamSynchronize` | 13 | 0.067 ms |
| `cudaDeviceSynchronize` | 1 | 0.043 ms |

The CUDA API duration for `cudaMemcpyAsync` must not be confused with actual
device-copy time. Nsight's GPU memcpy activity is only 0.167 ms over 63 rows,
moving approximately 59.6 MiB. The API time includes host-side call/queueing
behavior.

## 8. Combined interpretation

The two eager traces agree on the important result:

1. Compilation is not contaminating the profiled request. The manifest says
   `compile.enabled=false`, the PyTorch trace has no Dynamo/Inductor/autotuner
   rows, and Nsight contains no compiled graph kernel work.
2. The four denoiser forwards are present. Nsight shows approximately 18–20 ms
   per stage and direct kernel work in every stage.
3. Prompt/reference preparation is the largest annotated non-denoiser phase at
   approximately 51 ms. It includes prompt encoding and one full-resolution
   reference-image TAEF2 encode, with preparation overlap enabled.
4. The SelfLift transition is not the dominant cost: approximately 4.4 ms of
   Nsight range time and 2.1 ms of direct kernels.
5. TAEF2 decode is small at approximately 1.6 ms of range time.
6. CUTLASS NVFP4 GEMM and Flash attention dominate direct GPU kernel time, but
   no single kernel dominates the entire request.
7. Eager clean-ish warmups settle near 140–144 ms. The 152 ms Nsight range and
   6.56 s PyTorch wall time are profiler-inflated and must not replace clean
   benchmark rows.

The evidence does not justify claiming that SelfLift itself is the reason the
path is slower. The transition is only a few milliseconds. The large areas are
conditioning preparation, the four transformer forwards, and eager launch/
dispatch overhead.

## 9. Earlier compiled profiler artifacts for comparison

The earlier compiled four-run profiler batch remains available but is separate
from the recent eager SelfLift pass. It was captured with PyTorch and Nsight
while compilation/autotuning was intended to be outside the request, although
the PyTorch and Nsight captures still contained substantial profiler/compile
overhead and are not clean latency measurements.

Local trace directory:

```text
/Users/yuvraj/Desktop/qwen_realtime/qwen-image-21-realtime-benchmark/profiler_trace/
```

Known files:

```text
dct_pytorch_trace.json
dct_nsight_systems.nsys-rep
selflift_pytorch_trace.json          # intentionally excluded from current analysis
selflift_nsight_systems.nsys-rep
eager_selflift/                      # recent eager SelfLift pass in this document
```

Remote compiled artifact directories are documented in
[`FLUX_CLEAN_PROFILING_RUN_20261224.md`](FLUX_CLEAN_PROFILING_RUN_20261224.md).
The compiled traces should be used only for diagnostic comparison with the
eager pass, never as clean latency evidence.

## 10. What a new agent should do next

The immediate next profiling question is not “is SelfLift compiled?”; that has
already been answered for the recent pass. The next clean investigation should
optimize and re-measure the active SelfLift+TAEF2 path under one identical
eager contract:

- keep `compile_graphs=False` and autotuning disabled for the active target;
- verify no Dynamo, Inductor, `CachingAutotuner`, or async compile events occur
  inside the run;
- capture SelfLift+TAEF2 requests with the same prompt, image, seed, resolution,
  and four-step schedule;
- use Nsight Systems to separate GPU kernels from host launch gaps;
- use a lightweight PyTorch trace first, then a separate shape/memory trace if
  required;
- preserve the clean `87.78 ms` compiled SelfLift+TAEF2 row as historical
  context; the active acceptance measurement is clean eager end-to-end latency
  near 100 ms;
- do not combine a kernel change, cache change, conditioning change, and
  transition change in the same experiment.

No hardware-counter conclusion is available: Nsight Compute is known to fail
on this Modal worker with `LibraryNotLoaded`/`Failed to initialize LOP`, so do
not claim compute-bound versus memory-bound behavior from these traces alone.

## 11. Repository and artifact boundaries

- Keep raw `.json`, `.nsys-rep`, and `.sqlite` profiler files local or on the
  Modal Volume; do not add them to Git.
- Keep model weights, credentials, and Modal Volumes out of the repository.
- The ignored `optimization_reference/klein4B` checkout is the active source
  for this research line; preserve its current user changes.
- The public benchmark/repro documentation should link to artifact paths and
  hashes rather than vendoring binary databases.
- A profiler trace is diagnostic evidence. It is not a clean latency result,
  quality score, or proof of a root cause without an isolated follow-up
  measurement.
