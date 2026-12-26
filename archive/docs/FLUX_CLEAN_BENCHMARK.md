# Flux clean benchmark contract

This is the active benchmark specification for FLUX.2 Klein 4B. It supersedes
the old Qwen Image and SpotEdit runbooks for all new work.

## Source of truth

- Repository: [`Yuvrajxms09/klein4B`](https://github.com/Yuvrajxms09/klein4B)
- Branch: [`optimized-nvfp4-115ms`](https://github.com/Yuvrajxms09/klein4B/tree/optimized-nvfp4-115ms)
- Recorded commit: `6a90bff0751deb15e2a63536f7fe7ce6e4f02abb`
- Public repro checkout: this repository (`klein4b-108ms-repro`)
- Base model: [`black-forest-labs/FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- Pre-quantized artifact:
  [`Yuvrajxms09/klein-torchao-artifacts`](https://huggingface.co/Yuvrajxms09/klein-torchao-artifacts)
- Recorded artifact revision: `7fd5321202831de6c833bd55f318c2f5e92a1bdd`

The reference checkout is ignored from this repository by design. Do not add
weights or vendor the full checkout to Git.

## Reference implementation

The code to inspect and run is:

| file | purpose |
| --- | --- |
| `modal_bench_inference_nvfp4.py` | full-resolution 108/105 ms benchmark entrypoint |
| `progressive_resolution_benchmark.py` | four-step DCT/SelfLift progressive entrypoint |
| `modal_prepare_nvfp4_artifact.py` | one-time artifact creation/validation |
| `klein_pipeline.py` | Klein image-to-image pipeline and request caches |
| `taef2_vae.py` | TAEF2 integration |
| `cache_dit_klein.py` | branch runtime helpers |
| `upload.py` | Modal Volume population |
| `OPTIMIZATION_LOG.md` | upstream optimization history |

Run the full-resolution reference path from this checkout with:

```bash
cd /path/to/klein4b-108ms-repro
modal run modal_bench_inference_nvfp4.py
```

Run the progressive methods as separate detached jobs:

```bash
cd /path/to/klein4b-108ms-repro
modal run --detach progressive_resolution_benchmark.py \
  --mode dct_rewind --optimization-profile cutlass-final
modal run --detach progressive_resolution_benchmark.py \
  --mode selflift_zero --use-taef2-for-selflift \
  --optimization-profile cutlass-final
```

The current progressive Modal Volume is
`flux2-klein-4b-diffusers-assets`, mounted at
`/mnt/flux2-klein-4b-assets`. The progressive benchmark uses
`/root/klein4B/blue_car_resize.jpeg` and
`/mnt/flux2-klein-4b-assets/flux2-klein-4b`. The original 108.6 ms benchmark
may still refer to the historical `klein4B-assets` volume; do not mix those
volume contracts.

## Environment and model path

The current progressive Modal image uses:

- `nvidia/cuda:13.0.0-devel-ubuntu22.04`;
- Python 3.11;
- PyTorch 2.11.0, torchvision 0.26.0, and torchaudio 2.11.0 from the CUDA
  13.0 wheel index;
- the vendored TorchAO snapshot at revision
  `5f2baf9d575cf732362594c998c399902942531f`;
- MSLK CUDA 1.1.0;
- the Transformers revision recorded by the branch README;
- TAEF2 and the branch's pinned runtime dependencies.

The validated GPU is `RTX-PRO-6000`. Do not compare results from a different
GPU, a different branch, or a different VAE path as if they were the same
benchmark.

## Model and runtime policy

The reference path is dynamic W4A4 NVFP4: packed NVFP4 weights with dynamic
NVFP4 activation quantization at quantized linear operations. It quantizes:

- 109 transformer linear layers;
- 189 linear layers in the first 27 Qwen decoder layers.

The first 27 decoder layers are intentional because Klein consumes hidden
states 9, 18, and 27. TAEF2 replaces the original VAE and uses channels-last
layout. Attention remains native. The reference compile boundaries and
Inductor settings are part of the branch code and must be reproduced exactly
before proposing modifications.

The startup and pre-quantized scripts have the same steady-state computation;
the latter avoids repeating startup weight quantization. Pre-quantization does
not automatically improve steady-state latency.

## Authorized resolution-efficiency research

The bounded follow-up research is documented in
[`FLUX_PROGRESSIVE_RESOLUTION.md`](FLUX_PROGRESSIVE_RESOLUTION.md). The first
priority is a training-free progressive-resolution transition for the four-step
Klein path, using SelfLift/SGLang spectral alignment as references. A separate
second path may generate at lower resolution with Klein and apply one-step
Kandinsky ImageSR 2.0 Flash `x2` to reach 576x384. These paths must be measured
independently before any combination is considered.

The shader-only editing and `code_as_pixels` approaches are rejected active
directions because their quality did not meet the expected editing target.
They must not be reintroduced into the Flux clean benchmark or mixed into its
latency tables.

The current completed progressive measurements are recorded in
[`FLUX_PROGRESSIVE_RESULTS.md`](FLUX_PROGRESSIVE_RESULTS.md) and the
optimization-port details are in
[`FLUX_108MS_PORT_ANALYSIS.md`](FLUX_108MS_PORT_ANALYSIS.md). They are a
separate experimental result: DCT rewind + TAEF2 and SelfLift-zero + TAEF2
retain exactly four denoising steps, while SelfLift+TAEF2 is explicitly a
VAE-contract approximation rather than native-VAE SGLang parity.

## Timing contract

The standard branch benchmark runs 20 unique prompts followed by four repeated
prompts. Report the two populations separately.

Included per request:

- uncached prompt tokenization and Qwen encoding;
- input transfer to CUDA and TAEF2 condition-image encoding;
- latent/noise creation;
- all four denoising transformer/scheduler steps;
- latent unpacking and normalization;
- TAEF2 decode and conversion to an in-memory PIL image.

Excluded:

- Modal startup and image build;
- model download/loading;
- startup NVFP4 weight quantization;
- compilation and autotuning;
- warmup calls;
- deterministic CPU preprocessing performed once at setup;
- output serialization and network/server latency.

Use CUDA synchronization and report both wall-clock and CUDA-event samples.
Save every sample, mean, median, p95, minimum, GPU identity, package versions,
branch commit, model/artifact revisions, and output hashes. Compilation and
autotuning durations belong in separate fields.

## Recorded reference measurements

The reference branch README records:

| request population | mean | median | p95 |
| --- | ---: | ---: | ---: |
| 20 new prompts | 114.07 ms | 113.79 ms | 115.39 ms |
| 4 repeated/cached prompts | 102.15 ms | 102.31 ms | 102.50 ms |

The branch README also summarizes this as approximately 113–115 ms for a new
prompt and approximately 102 ms for a cached prompt. Treat these as the
baseline to reproduce, not as a result of a new local run.

## Experiment discipline

Change one performance variable at a time. A valid experiment must state:

1. the branch commit and local diff;
2. the changed variable and hypothesis;
3. the exact Modal image, GPU, model/artifact paths, and package versions;
4. the timing boundary and warmup policy;
5. the output and manifest paths;
6. the stop condition for compile/runtime errors.

Do not silently fall back from compiled to eager, NVFP4 to BF16, or TAEF2 to a
different decoder. Stop a failing Modal app rather than allowing a crash loop.
Do not use profiler-inflated timings as clean latency. A speed result is not
accepted without a corresponding quality check against the reference output.

## Archived measurements

The repository's previous Qwen Image and SpotEdit measurements remain under
`artifacts/` and the historical documents in `docs/`. They are not part of this
contract and must not be combined with the Flux clean 115 ms branch results.
