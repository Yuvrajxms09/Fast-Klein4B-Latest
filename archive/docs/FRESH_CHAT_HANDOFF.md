# Fresh-chat handoff: Flux clean / FLUX.2 Klein 4B

This is the active continuation document. The repository name and much of its
older evidence are Qwen-Image-era history, but the active project has moved to
**Flux clean / FLUX.2 Klein 4B only**. Do not start new Qwen Image or SpotEdit
work from this handoff.

## Required first read

Read this file, [`../AGENTS.md`](../AGENTS.md),
[`FLUX_CLEAN_BENCHMARK.md`](FLUX_CLEAN_BENCHMARK.md), and
[`FLUX_PROGRESSIVE_RESOLUTION.md`](FLUX_PROGRESSIVE_RESOLUTION.md) completely.
Then inspect this repository's current status and latest commit:

```bash
git status --short --branch
git log -1 --oneline
```

This repository is the public 108/105 ms continuation. Its vendored
Diffusers/TorchAO/Model-Optimizer snapshots and current progressive files are
part of the reproducibility surface. Preserve unrelated user edits and do not
add model weights, credentials, Modal Volumes, or profiler databases. The
upstream branch recorded for this handoff is `optimized-nvfp4-115ms` at base
commit `6a90bff`; the progressive implementation is maintained in this
repository's own `main` history.

## Active objective

Reproduce, understand, and improve the reference branch's clean Klein 4B
image-to-image path on Modal's RTX PRO 6000. Further work belongs on this
branch and code path: NVFP4 loading, TAEF2, native attention, prompt caching,
static-shape compilation, and pre-quantized artifact reuse. SpotEdit is not the
active direction, even though it was a separate FLUX study in the old records.

The bounded next research track is resolution efficiency. First investigate
training-free progressive-resolution denoising for the four-step path using
SelfLift and SGLang `dct_rewind` as references. Then, as an independent
comparison, investigate low-resolution Klein followed by one-step Kandinsky
ImageSR 2.0 Flash `x2` to the 576x384 target. Do not combine these paths until
each has an isolated benchmark and quality comparison. The shader-only and
`code_as_pixels` approaches were tested and rejected for the expected editing
quality; do not resume them.

## Current completed progressive state

The first progressive-resolution track is now implemented and measured. The
current completed jobs use the `cutlass-final` optimization profile on an
RTX-PRO-6000, exactly four distilled steps, seed 0, and 576x384 output. The
progressive schedule is three 288x192 forwards followed by one 576x384
forward; the full-resolution control runs all four forwards at 576x384.

| method | progressive new mean / median / p95 | full-resolution control new mean / median / p95 |
| --- | ---: | ---: |
| DCT rewind + TAEF2 | 87.23 / 86.55 / 90.60 ms | 107.54 / 107.48 / 109.07 ms |
| SelfLift-zero + TAEF2 | 87.78 / 87.65 / 89.89 ms | 106.42 / 106.50 / 107.16 ms |

Both jobs verified compiled text/transformer/TAEF2 paths, CUTLASS SM120 with
89/89 transformer NVFP4 linears selected, fused QKV packing, preparation
overlap, native attention, and disabled Cache-DiT/step reuse. The
SelfLift+TAEF2 job is explicitly a fast VAE-contract approximation, not exact
native-VAE SGLang SelfLift parity. Full details, timing boundaries, and Modal
artifact paths are in [`FLUX_PROGRESSIVE_RESULTS.md`](FLUX_PROGRESSIVE_RESULTS.md)
and [`FLUX_108MS_PORT_ANALYSIS.md`](FLUX_108MS_PORT_ANALYSIS.md).

The active compiled profiler pass is documented in
[`FLUX_CLEAN_PROFILING.md`](FLUX_CLEAN_PROFILING.md). PyTorch Profiler and
Nsight Systems are the two working tools for this Modal workload. Nsight
Compute is the problematic tool: it fails before counter collection with the
worker's unavailable profiler library/LOP initialization error. The four
compiled captures use the same four-step, 576x384, `cutlass-final` request for
DCT rewind + TAEF2 and SelfLift-zero + TAEF2.

## Reference implementation

The active branch is:

```text
https://github.com/Yuvrajxms09/klein4B/tree/optimized-nvfp4-115ms
```

Its important entry points are:

- `modal_bench_inference_nvfp4.py`: the full-resolution reference benchmark;
- `progressive_resolution_benchmark.py`: the four-step DCT/SelfLift benchmark;
- `klein_pipeline.py`: Klein image-to-image pipeline and request caches;
- `taef2_vae.py`: TAEF2 encoder/decoder replacement;
- `cache_dit_klein.py`: branch runtime helpers;
- `upload.py`: Modal Volume population.

The branch README records this configuration:

- source model: `black-forest-labs/FLUX.2-klein-4B`;
- batch size 1, 576x384, four denoising steps, guidance scale 1.0;
- NVIDIA `RTX-PRO-6000`;
- CUDA 12.4.1 development image with Python 3.11;
- PyTorch 2.11.0 from the CUDA 13.0 wheel index;
- TorchAO 0.17.0 and MSLK CUDA 1.1.0;
- TAEF2 with channels-last layout;
- native attention;
- 109 transformer NVFP4 linear layers;
- first 27 Qwen decoder layers, with 189 NVFP4 linear layers;
- compile and Inductor settings described in the reference script;
- prompt cache for repeated prompts.

## Recorded reference benchmark

The reference branch README reports a 20-unique-prompt matrix followed by four
repeated prompts:

| request type | mean | median | p95 |
| --- | ---: | ---: | ---: |
| new prompt | 114.07 ms | 113.79 ms | 115.39 ms |
| cached prompt | 102.15 ms | 102.31 ms | 102.50 ms |

These values are the branch's recorded reference result. They are not the
current progressive measurements above, and no agent may claim that the
progressive path reproduces the branch result without a same-contract manifest.
The separate reference repository's 105.864 ms CUTLASS result also remains a
reference number, not the measured progressive result.

## Timing boundary

Included in a steady-state request:

- prompt tokenization and Qwen encoding for an uncached prompt;
- input transfer and TAEF2 image encoding;
- latent/noise creation;
- all four transformer and scheduler steps;
- latent unpacking/normalization;
- TAEF2 decode and conversion to an in-memory PIL image.

Excluded and reported separately:

- Modal startup, image construction, model download, and model loading;
- startup weight quantization;
- `torch.compile` compilation and autotuning;
- warmup requests;
- deterministic CPU image preprocessing;
- writing PNG/JSON files;
- server/network latency.

Do not mix the reference branch's 20-new-plus-four-cached matrix with a
single-prompt six-warmup/five-measurement experiment. Label each protocol.
Profiler and NVTX timings are diagnostic and never replace a clean benchmark.

## Safe continuation protocol

Before a new run, state the one changed variable, exact branch/code revision,
expected artifact path, and stopping condition. Run a short import/config
preflight first. Use only the RTX PRO 6000 configuration. On a hard Modal
error, stop the app and document the failure; do not let a crash loop consume
resources and do not silently fall back to a different model or precision.

Keep outputs, prompts, timing arrays, package versions, GPU identity, branch
commit, and hashes in a machine-readable manifest. Compare quality against the
reference output before accepting a speed change.

## Detached Modal execution

For any long benchmark or render, submit each experiment independently with
`modal run --detach`. This keeps the remote App alive if the local process dies
or disconnects; it does not necessarily make the local CLI silent or return
immediately. Use separate local sessions for DCT and SelfLift, record each
printed App ID and expected Volume path, and stop reading live logs after
submission. Do not spend turns continuously polling a detached job.

The standard submission pattern is:

```bash
cd /path/to/klein4b-108ms-repro

modal run --detach progressive_resolution_benchmark.py \
  --mode dct_rewind --optimization-profile cutlass-final

modal run --detach progressive_resolution_benchmark.py \
  --mode selflift_zero --use-taef2-for-selflift \
  --optimization-profile cutlass-final
```

Jobs must write `benchmark.json`, prompts, and outputs to the mounted model
Volume. When results are requested, check the exact App IDs once with
`modal app list --json`, then inspect the recorded Volume directories. On a
hard error, preserve the failure and stop only that App with
`modal app stop --yes <APP_ID>` before retrying after a concrete fix. See the
[Modal `run` CLI reference](https://modal.com/docs/cli/latest/run).

## Historical records

The following are archived and must not be treated as active work:

- Qwen Image 2.1 one-step LoRA, BF16/FP8/NVFP4 experiments, and profiler work;
- rejected Qwen NVFP4 quality policies;
- the FLUX.2 Klein SpotEdit matrix and its threshold/dilation variants;
- the old Qwen-specific scripts and Modal Volumes.

The shader-only editing experiment and `code_as_pixels` runtime approach are
also rejected records for this project. They are not active optimization or
editing directions.

The archived documents remain useful for provenance only. They do not override
the active Flux clean branch, timing contract, or model choice.

## Fresh-chat kickoff

Use **GPT-5.6 Luna Extra High** only (`gpt-5.6-luna`, reasoning `xhigh`) in
the existing project. The first message should be:

> This repository is the complete continuation context for the Flux clean
> FLUX.2 Klein 4B benchmark. Work only in
> this cloned `klein4b-108ms-repro` repository.
> Read `AGENTS.md`, `docs/FRESH_CHAT_HANDOFF.md`,
> `docs/FLUX_CLEAN_BENCHMARK.md`, and
> `docs/FLUX_PROGRESSIVE_RESOLUTION.md` completely. Inspect this repository's
> branch and Git status, the reference README, vendored
> dependency provenance, `modal_bench_inference_nvfp4.py`, and
> `progressive_resolution_benchmark.py`. Analyze the active branch, timing
> boundary, recorded 114/102 ms reference results, the bounded progressive and
> super-resolution research tracks, and all archived Qwen, SpotEdit, shader,
> and `code_as_pixels` work. Do not launch Modal, compile, profile, or change code during
> this kickoff. When the analysis is genuinely complete, answer exactly:
> “Yes, the Flux clean 115 ms branch context and completed analysis are done.”

## Completion rule

The kickoff agent must not claim completion before reading the active handoff,
benchmark contract, reference code, current Git state, and relevant manifests.
The required completion sentence is:

> Yes, the Flux clean 115 ms branch context and completed analysis are done.
