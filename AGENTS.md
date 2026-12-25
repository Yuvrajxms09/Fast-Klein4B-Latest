# Repository operating instructions

## Active project scope

The active project is **FLUX.2 Klein 4B (“Flux clean”)** inference on an
NVIDIA RTX PRO 6000 Blackwell GPU. All new implementation, benchmarking,
profiling, and optimization work must start from the upstream
[`optimized-nvfp4-115ms`](https://github.com/Yuvrajxms09/klein4B/tree/optimized-nvfp4-115ms)
branch of `Yuvrajxms09/klein4B`.

The local reference checkout is:

```text
/Users/yuvraj/Desktop/qwen_realtime/qwen-image-21-realtime-benchmark/optimization_reference/klein4B
```

It is intentionally ignored by this repository because it is a third-party
research checkout. Do not vendor the reference checkout or model weights into
this repository. The authoritative branch commit recorded during this update
is `84148c39193883cd2a0e4403ae8801adfd4df450` (`84148c3`, updated from
`6a90bff`). The local checkout may contain user edits; preserve them and
inspect `git status` before using it.

This repository has a legacy Qwen-Image-2.1 name and history. Qwen Image work,
Qwen NVFP4 quality experiments, and the FLUX.2 SpotEdit study are **historical
archives only**. They are not active baselines, not current deployment targets,
and not permission to launch new jobs. Do not work on Qwen Image or SpotEdit
unless the user explicitly reopens that archived line.

## Authoritative active documents

Read these before changing code or launching Modal:

1. [`docs/FRESH_CHAT_HANDOFF.md`](docs/FRESH_CHAT_HANDOFF.md) — complete
   continuation context and fresh-chat protocol.
2. [`docs/FLUX_CLEAN_BENCHMARK.md`](docs/FLUX_CLEAN_BENCHMARK.md) — exact
   branch, environment, timing contract, recorded measurements, and commands.
3. [`docs/FLUX_PROGRESSIVE_RESOLUTION.md`](docs/FLUX_PROGRESSIVE_RESOLUTION.md)
   — the bounded progressive-resolution and super-resolution research tracks.
4. [`docs/FLUX_PROGRESSIVE_RESULTS.md`](docs/FLUX_PROGRESSIVE_RESULTS.md) —
   corrected eager evidence and the current compiled DCT/SelfLift results.
5. [`docs/FLUX_108MS_PORT_ANALYSIS.md`](docs/FLUX_108MS_PORT_ANALYSIS.md) —
   the port and validation record for the 108/105 ms optimization stack.
6. [`docs/FLUX_CLEAN_PROFILING.md`](docs/FLUX_CLEAN_PROFILING.md) — active
   PyTorch Profiler/Nsight Systems status, capture contract, and Volume layout.
7. [`docs/FLUX_CLEAN_PROFILING_RUN_20261224.md`](docs/FLUX_CLEAN_PROFILING_RUN_20261224.md)
   — exact completed profiler Apps, artifact paths, checksums, failure history,
   and local Downloads handoff. This is an inventory, not profiler analysis.
8. [`docs/FLUX_PROGRESSIVE_AGENT_HANDOFF_20261225.md`](docs/FLUX_PROGRESSIVE_AGENT_HANDOFF_20261225.md)
   — current progressive code map, top-two candidate contract, recent eager
   SelfLift PyTorch/Nsight artifacts, hashes, detailed trace evidence, and
   handoff guidance for another agent.
9. [`docs/FLUX_PROGRESSIVE_OPTIMIZATION_RESULTS_20261225.md`](docs/FLUX_PROGRESSIVE_OPTIMIZATION_RESULTS_20261225.md)
   — complete optimization log, custom SM120 CUDA kernels, rejected ideas,
   visual parity checks, and verified eager (`62.31 ms` / `54.36 ms`) and
   compiled (`51.16 ms` new / `45.29 ms` cached) SelfLift+TAEF2 results.
10. The reference branch README and entry point under
    `optimization_reference/klein4B/README.md` and
    `optimization_reference/klein4B/fastest_script_115ms.py`.

The older Qwen/SpotEdit documents under `docs/` retain provenance only. Each
must be read as an archive notice, not as an active instruction set.

## Active reference configuration

The reference workload is batch size 1 at 576x384, four denoising steps,
guidance scale 1.0, and in-memory PIL output on `RTX-PRO-6000`. The reference
branch uses:

- `black-forest-labs/FLUX.2-klein-4B`;
- Torch `2.11.0` from the CUDA 13.0 wheel index;
- TorchAO `0.17.0` with dynamic W4A4 NVFP4 weights/activations;
- MSLK CUDA `1.1.0`;
- the branch's Transformers revision;
- TAEF2 for image encode/decode, with channels-last layout;
- the first 27 Qwen decoder layers, because Klein consumes hidden states 9,
  18, and 27;
- 109 NVFP4 transformer linear layers and 189 NVFP4 Qwen linear layers;
- native attention;
- `torch.compile` with static shapes and the branch's documented
  `max-autotune` / `max-autotune-no-cudagraphs` boundaries;
- Inductor 1x1-convolution-as-matmul and coordinate-descent tuning settings;
- prompt caching for repeated prompts.

There are two supported branch entry points:

- `fastest_script_115ms.py`: quantizes weights during container startup;
- `fastest_script_prequantized_nvfp4.py`: loads the validated pre-quantized
  artifact and avoids startup weight quantization.

Do not silently replace TAEF2 with another VAE, add SpotEdit, use Qwen Image
2.1, or mix in the old Qwen one-step LoRA pipeline. Those are different
workloads and invalidate the Flux clean comparison.

## Authorized next optimization tracks: resolution efficiency

The active research question is whether principled progressive-resolution
inference, or an independent low-resolution Klein plus super-resolution path,
can reduce the four-step Klein 4B latency without visible quality loss. Read
[`docs/FLUX_PROGRESSIVE_RESOLUTION.md`](docs/FLUX_PROGRESSIVE_RESOLUTION.md)
before implementing or benchmarking either track.

The ordered priority is:

1. training-free SelfLift-style transition correction for the four-step path;
2. the SGLang `dct_rewind` implementation as a practical reference for
   spectral expansion and timestep alignment;
3. RALU-style edge-aware upsampling only if uniform transition damages edges;
4. an independent low-resolution Klein plus Kandinsky ImageSR 2.0 Flash `x2`
   comparison, with ImageSR latency included end to end;
5. SelfLift-rich or Fresco-style learned/multi-stage methods only after the
   training-free and super-resolution paths are measured.

This is a focused research lane, not permission to combine every paper or
optimization at once. Do not use naive latent interpolation, copy a 30-step
SGLang schedule into the four-step benchmark, or train an adapter before the
training-free baseline is evaluated. Low- and full-resolution compiled graphs
must be static and separate. Keep quantization, TAEF2, attention, caching, and
the benchmark contract unchanged while isolating this variable.

The shader-only editing experiment and the `code_as_pixels` runtime approach
are rejected for the active project because they did not meet the expected
editing quality or real-time product requirements. Do not revisit them or let
them distract from the two resolution-efficiency tracks unless the user
explicitly reopens them. Research into other principled upscalers is allowed,
but each must be documented as a separate candidate before implementation.

The papers' reported speedups are not project results. Any accepted result
requires same-seed quality comparison against the full-resolution reference
and a clean benchmark manifest on RTX PRO 6000.

## Current progressive benchmark state

The four-step progressive SelfLift-zero + TAEF2 optimization pass (2026-12-25,
`klein4B` commit `84148c3`) achieved both the clean eager (`<=100 ms`) and
compiled steady-state (`~50 ms`) targets on RTX PRO 6000. Full experiment
tables, App IDs, Volume paths, and visual parity checks are recorded in
[`docs/FLUX_PROGRESSIVE_OPTIMIZATION_RESULTS_20261225.md`](docs/FLUX_PROGRESSIVE_OPTIMIZATION_RESULTS_20261225.md).

### Verified 2026-12-25 SelfLift-zero + TAEF2 Results (`cutlass-final`, RTX PRO 6000)

| Mode / Configuration | New Prompt Mean / Median / p95 | Cached Prompt Mean / Median / p95 | Notes |
| --- | ---: | ---: | --- |
| Eager baseline (`512` tok, full-res ref) | 137.27 / 137.22 / 137.54 ms | 98.88 / 99.01 / 100.88 ms | Untouched `cutlass-final` |
| Eager Exp 5 (`512` tok, full-res ref, static NVFP4 scales + fused Blackwell FP4 SwiGLU + CUDA Graphs) | **88.42 / 88.39 / 88.65 ms** | **77.04 / 76.93 / 77.24 ms** | Exact contract, 0s compile |
| **Eager Exp 7B — Approved Best Speed/Quality Balance** (`seq=256`, low-res ref steps 1–3, full-res step 4 + SelfLift) | **62.31 / 62.45 / 62.59 ms** | **53.60 / 53.73 / 53.88 ms** | **Approved default balance**: preserves full scene & background SUV, 0s compile |
| Eager Exp 7 (`seq=128`, low-res ref steps 1–3, rejected quality floor) | 54.36 / 54.18 / 54.76 ms | 45.99 / 45.86 / 46.24 ms | **Do not use `<256`**: degrades background preservation (e.g., SUV replaced by bushes on prompt 1) |
| Compiled baseline (`512` tok, full-res ref, historical) | 87.78 / 87.65 / 89.89 ms | 75.23 / 75.11 / 75.72 ms | Historical pre-optimization row |
| Compiled Exp 7 (`seq=128`, low-res ref steps 1–3, historical speed-only datapoint) | 51.16 / 51.02 / 53.23 ms (min 49.39 ms) | 45.29 / 45.27 / 46.61 ms (min 43.88 ms) | Speed ceiling only; do not drop below `seq=256` in future runs |
| DCT rewind + TAEF2 (deferred, historical) | 87.23 / 86.55 / 90.60 ms | 74.60 / 74.59 / 74.93 ms | Deferred until SelfLift finalized |

**Prompt sequence length guardrail (mandatory for all future runs):** Human visual
review confirmed that `max_sequence_length=256` (**62.31 ms eager / 53.60 ms
cached**) is the approved best speed/quality balance. **Never reduce
`max_sequence_length` below `256`** (e.g., `128`), as shorter sequence lengths
degrade background/scene consistency. Keep `max_sequence_length >= 256` in all
future experiments and production configs.

These are experimental progressive results, not a replacement for the
reference branch's recorded 114.07/102.15 ms result and not a reproduction
claim for the separate reference 105.864 ms full-resolution CUTLASS result.
SelfLift+TAEF2 is explicitly a VAE-contract approximation; native-VAE SelfLift
remains a separate reference-compatible path.

The full-resolution control is the ordinary compiled four-step path at
576x384 for all four denoiser forwards. It does not use low-resolution
denoising, DCT rewind, or SelfLift. Do not change the four-step contract or
promote any approximate/short-sequence setting to a production default without
a same-seed quality comparison and a saved manifest.

## Benchmark contract

Use the branch's standard benchmark for the official Flux clean result:

- use the exact reference branch and its Modal image;
- use `RTX-PRO-6000` only;
- keep 576x384, four steps, guidance 1.0, and the branch's benchmark image;
- retain its 20 unique prompts followed by four repeated prompts when testing
  prompt-cache behavior;
- report new-prompt and cached-prompt statistics separately;
- separate startup, model loading, weight quantization, compilation, and
  autotuning from steady-state request latency;
- exclude deterministic CPU preprocessing and post-timed file writes;
- include the actual request work: prompt encoding when uncached, input H2D,
  TAEF2 encode, latent/noise preparation, all denoising steps, and TAEF2
  decode to PIL;
- record wall-clock and CUDA-event values, all samples, mean, median, p95,
  software versions, GPU identity, branch commit, and artifact hashes.

The branch README records these reference results:

| request type | mean | median | p95 |
| --- | ---: | ---: | ---: |
| new prompt | 114.07 ms | 113.79 ms | 115.39 ms |
| cached prompt | 102.15 ms | 102.31 ms | 102.50 ms |

These are the reference branch's recorded measurements. Do not describe them
as a fresh measurement from this repository until a clean run reproduces them.
Do not compare them directly with the historical Qwen or SpotEdit timings.

For a focused single-prompt experiment, six warmups and five measured requests
may be used, but the report must say that it is a focused experiment and must
not be mixed with the branch's 20-new-plus-four-cached result.

Profiler runs are diagnostic only. They must not be used as clean latency
measurements. Compile and autotune time must be reported separately, never
hidden inside a steady-state number. Quality changes are not acceptable for a
speed claim: retain an output and compare it with the branch's BF16/reference
control before promoting an optimization.

## Safe experiment loop

Before a new job:

1. Read the active handoff and benchmark contract.
2. Run `git status --short --branch` in both this repository and the local
   reference checkout. Preserve unrelated user changes.
3. State one changed variable, the expected artifact location, and the failure
   stopping condition.
4. Verify the Modal image, GPU, model paths, branch commit, and package pins
   before model loading.
5. Run a fail-fast import/configuration preflight before a long compile.

During a job:

- do not silently fall back from compiled to eager or from NVFP4 to BF16;
- stop the Modal app on a hard error instead of leaving a crash loop running;
- keep the first compilation/autotuning request out of steady-state samples;
- do not retry the same failure without a concrete code or environment change;
- save outputs and a machine-readable manifest before declaring a benchmark
  complete.

After a job:

- inspect the output and timing samples;
- document the exact changed code and decision;
- keep rejected experiments as historical evidence without calling them
  approved defaults;
- update the active Flux clean documents before pushing.

## Detached Modal job protocol

Long-running Modal benchmarks and visual renders must use Modal's detached
survival flag so a local disconnect does not stop the remote App. The official
CLI spelling is `modal run --detach`; Modal documents this as “Don't stop the
app if the local process dies or disconnects.” See the
[Modal `run` reference](https://modal.com/docs/cli/latest/run).

Use one independent submission per experiment. Do not chain DCT and SelfLift
inside one Python job or one long-lived function call:

```bash
cd optimization_reference/klein4B

modal run --detach progressive_resolution_benchmark.py \
  --mode dct_rewind --optimization-profile cutlass-final

modal run --detach progressive_resolution_benchmark.py \
  --mode selflift_zero --use-taef2-for-selflift \
  --optimization-profile cutlass-final
```

The `--detach` flag protects the remote App, but it is not itself a promise
that the local CLI will be silent or return before the remote function
finishes. If the agent must remain available without continuously polling,
submit each command in its own terminal/session, record the printed App ID and
the expected Modal Volume artifact path, and stop reading live logs after the
submission is accepted. Never use a polling loop merely to watch progress.

The job must persist a machine-readable manifest and outputs to the mounted
Volume before it is considered complete. Later, when results are requested,
check App state once with `modal app list --json`, then inspect the specific
Volume directory and retrieve `benchmark.json`; do not repeatedly stream logs.
If a hard error occurs, stop the exact App by ID with
`modal app stop --yes <APP_ID>`, preserve the failure log/manifest, and only
retry after a concrete code or environment change. Do not leave a failing App
in a crash loop.

## Completed profiler artifact handoff

The corrected four-run profiling pass is recorded in
[`docs/FLUX_CLEAN_PROFILING_RUN_20261224.md`](docs/FLUX_CLEAN_PROFILING_RUN_20261224.md).
For a completed profiler batch, check the four App states once, then read the
four Volume manifests. Do not continuously poll or stream logs. Download the
complete profiler directories, including manifests, logs, raw traces, exported
SQLite files, and outputs, to the documented local Downloads path. Keep
`.nsys-rep`, `.sqlite`, Chrome trace JSON, model weights, credentials, and
Modal Volume contents out of Git; the Volume and local Downloads copy are the
artifact stores. Defer interpretation to a separate analysis session and do
not turn profiler-inflated elapsed time into a clean latency claim.

## Fresh-chat model and kickoff contract

Use **GPT-5.6 Luna Extra High** only for a fresh continuation chat: platform
model `gpt-5.6-luna`, reasoning effort `xhigh`. Work in the existing project
and read `docs/FRESH_CHAT_HANDOFF.md` first. Do not launch Modal, compile,
profile, or modify code during the initial analysis. After reading the active
handoff, benchmark contract, reference README/entry point, current Git state,
and relevant manifests, answer exactly:

> Yes, the Flux clean 115 ms branch context and completed analysis are done.

Then give a concise summary of the active branch, benchmark boundary, recorded
reference results, archived Qwen/SpotEdit work, and the next authorized step.

## Data and repository boundaries

- Keep model weights, LoRAs, Modal Volumes, HF tokens, Modal credentials,
  profiler databases, and local environment files out of Git.
- Keep the ignored `optimization_reference/` checkouts as references; link to
  their upstream repositories and exact commits instead of vendoring them.
- Never print `HF_TOKEN`, Modal proxy credentials, or full environment dumps.
- Use English only in user-facing documentation and responses. Do not mix
  Hindi, Hinglish, or other languages unless explicitly requested.
