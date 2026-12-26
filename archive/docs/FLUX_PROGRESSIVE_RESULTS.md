# Flux clean progressive-resolution results

This records the corrected eager verification and the latest completed compiled
benchmark for the two authorized four-step progressive-resolution methods in
the active Flux clean benchmark. The current compiled results are the
post-image-conditioning-fix `cutlass-final` measurements; earlier numbers in
this file are retained as historical records and are not the current claims.

## Reproduction contract

- Branch: `optimized-nvfp4-115ms`
- Recorded reference commit: `6a90bff0751deb15e2a63536f7fe7ce6e4f02abb`
- Pushed progressive implementation commit: `6fcbbd6` (`6fcbbd6 Add compiled progressive CUTLASS benchmark paths`)
- GPU: Modal `RTX-PRO-6000`
- Model volume: `flux2-klein-4b-diffusers-assets`
- Input: `blue_car_resize.jpeg`, 576x384
- Model: FLUX.2 Klein 4B, exactly four distilled denoising steps
- Resolution schedule: 288x192 for steps 1-3, then 576x384 for step 4
- Guidance: 1.0; seed: 0; native attention
- DCT uses the approved TAEF2 encoder-decoder path from the 115 ms branch.
  The current compiled SelfLift run explicitly uses the fast TAEF2
  approximation and is labeled as such; it is not exact native-VAE SGLang
  SelfLift parity.
- Text/Qwen components: pinned pre-quantized TorchAO NVFP4 artifact
  `Yuvrajxms09/klein-torchao-artifacts@7fd5321202831de6c833bd55f318c2f5e92a1bdd`.
- `cutlass-final` transformer: loaded from the BF16 model volume, fused
  QKV-first, and runtime-quantized to NVFP4 before the CUTLASS dispatch setup.

The recorded branch reference is 114.07 ms mean / 113.79 ms median / 115.39
ms p95 for new prompts and 102.15 ms mean / 102.31 ms median / 102.50 ms p95
for cached prompts. Those are branch records, not fresh measurements in this
document.

## Current best practical progressive paths

The current working candidates are:

- **DCT rewind + TAEF2:** the fast DCT path using the approved TAEF2
  encoder-decoder. It is a valid visual candidate at 576x384 with exactly four
  denoiser forwards.
- **SelfLift-zero + TAEF2:** the fast SelfLift visual path tested with the same
  TAEF2 encoder-decoder. It is the current practical SelfLift candidate for
  human comparison, but it is explicitly labeled a VAE-contract approximation;
  native SelfLift remains the SGLang-reference path.

Both paths are retained as current best visual and latency candidates. The
latest compiled run shows them within about 0.6 ms mean latency of each other
on new prompts. SelfLift remains explicitly labeled as the TAEF2 VAE-contract
approximation; native SelfLift remains available for reference-compatible
quality testing.

## Current compiled steady-state benchmark

The latest detached Modal jobs completed successfully with the `cutlass-final`
profile. Each job used 20 unique prompts followed by four repeated prompts.
Compilation and autotuning were excluded from the reported request timings;
the first warmup still records their cost for auditability:

| method | first warmup | later warmups | progressive warmup interpretation |
| --- | ---: | ---: | --- |
| DCT rewind + TAEF2 | 115,763 ms | 88.0–94.0 ms | compile/autotune occurred before measurement |
| SelfLift-zero + TAEF2 | 187,085 ms | 91.2–105.0 ms | compile/autotune occurred before measurement |

The steady-state wall-clock results are below. Each triple is **mean / median /
p95** in milliseconds.

| method | progressive, new prompt | full-resolution control, new prompt | progressive, cached prompt | full-resolution control, cached prompt |
| --- | ---: | ---: | ---: | ---: |
| DCT rewind + TAEF2 | **87.23 / 86.55 / 90.60** | 107.54 / 107.48 / 109.07 | **74.60 / 74.59 / 74.93** | 95.64 / 95.64 / 95.72 |
| SelfLift-zero + TAEF2 | **87.78 / 87.65 / 89.89** | 106.42 / 106.50 / 107.16 | **75.23 / 75.11 / 75.72** | 97.86 / 97.62 / 100.86 |

Relative to the same-job full-resolution control, the progressive path reduces
new-prompt mean latency by 18.9% for DCT and 17.5% for SelfLift. For repeated
cached prompts, the reductions are 22.0% and 23.1%, respectively. DCT and
SelfLift+TAEF2 differ by only 0.55 ms in new-prompt mean latency and 0.63 ms in
cached-prompt mean latency.

### What the full-resolution control means

The control is not another progressive schedule. It is the ordinary production
pipeline invoked in the same process, with the same model, prompt, input image,
seed, compiled kernels, TAEF2 path, and four-step scheduler. It performs four
denoiser forwards at the full 576x384 resolution. It does not perform the three
192x288 low-resolution forwards, DCT rewind, or SelfLift transition. This makes
it the direct same-container comparison for the three-low-plus-one-full
progressive schedule. The progressive-only prompt/reference-image stream
overlap is not used by the ordinary control call; the control is intentionally
the standard full-resolution request path.

### Timing boundary

The timed request includes:

- prompt encoding;
- one full-resolution reference-image VAE encode, reused by all four stages;
- all four denoiser forwards and scheduler updates;
- the DCT rewind or SelfLift transition;
- the final VAE decode.

For SelfLift+TAEF2, the low-resolution decode, resize, and high-resolution VAE
re-encode are also inside the timed request. DCT has no such correction
round-trip. Input preprocessing and output PNG writes are outside the timing.
Compilation and autotuning are outside the measured request after the warmups.

### Optimization verification

The saved benchmark metadata confirms the following for **both** jobs:

| component | verified state |
| --- | --- |
| Resolution and steps | 576x384 output; exactly 4 denoiser forwards; 3 at 288x192 and 1 at 576x384 for progressive runs |
| Transformer compilation | `torch.compile`, `max-autotune`, `dynamic=False`; separate low/full specializations |
| VAE compilation | compiled TAEF2 encode and decode functions |
| NVFP4 dispatch | 89/89 transformer linears patched; all 89 selected `cutlass-sm120`; no skipped/mixed backend entries |
| CUTLASS | SM120 extension loaded; compile probe accepted |
| QKV optimization | BF16-first fusion enabled; 5 double-stream and 20 single-stream packers installed and parity-validated |
| Preparation overlap | enabled for prompt encoding and reference-image encoding |
| Attention | native attention |
| Cache policy | Cache-DiT, Taylor reuse, and denoiser-step reuse disabled; only the separate prompt-cache repeat measurement is enabled |
| TAEF2 | enabled for DCT and SelfLift; SelfLift is explicitly recorded as `taef2_approximation` |

The current `cutlass-final` run uses the pre-quantized artifact for the Qwen
text components, but intentionally runtime-quantizes the transformer after
BF16-first QKV fusion. This is the reference 105.86 ms topology adapted to the
progressive caller; it is not silently using a different pre-quantized
transformer artifact.

Run records and persisted artifacts:

- DCT rewind: [Modal app](https://modal.com/apps/support-13279/main/ap-YuRHTgeur0jr0MbRM1wP1V)
  - progressive: `bench_outputs_progressive/dct_rewind/progressive/20261224_201159_196888`
  - control: `bench_outputs_progressive/dct_rewind/control/20261224_201205_136468`
- SelfLift-zero + TAEF2: [Modal app](https://modal.com/apps/support-13279/main/ap-S1FaqfmsiLpbxBUPvgGq3L)
  - progressive: `bench_outputs_progressive/selflift_zero/progressive/20261224_201425_051848`
  - control: `bench_outputs_progressive/selflift_zero/control/20261224_201431_924415`

The earlier compiled table below is retained as a historical pre-alignment
record. It must not be compared directly with the current table because the
image-conditioning contract and optimization profile changed afterward.

| historical method | prompt class | progressive mean / median / p95 | same-container control mean / median / p95 |
| --- | --- | ---: | ---: |
| DCT rewind | new | 83.23 / 82.28 / 86.77 ms | 112.34 / 111.85 / 114.64 ms |
| DCT rewind | cached | 69.69 / 69.02 / 71.90 ms | 99.26 / 98.66 / 100.78 ms |
| SelfLift-zero | new | 87.27 / 87.89 / 91.51 ms | 114.88 / 114.71 / 118.13 ms |
| SelfLift-zero | cached | 72.98 / 73.17 / 76.26 ms | 102.78 / 102.87 / 103.66 ms |

The first DCT attempt is intentionally discarded because it mutated scheduler
sigma and timestep tensors between requests. The implementation now restores
scheduler state in a `finally` block. The current table comes only from the
post-fix detached jobs.

## Pre-fix eager visual samples

The visual-only entrypoint skips `torch.compile` and autotuning while retaining
the same four-step algorithms, model, input, seed, and dimensions. It rendered
these prompts:

1. `make the blue car black`
2. `put the blue car in a night scene`
3. `make the blue car a rainy-season scene`

Saved on the Modal volume:

- DCT rewind: `bench_outputs_progressive/eager_visuals/dct_rewind/20261224_174304_918880`
- SelfLift-zero: `bench_outputs_progressive/eager_visuals/selflift_zero/20261224_174437_885991`

These are historical pre-fix outputs only. DCT rewind showed strong
blocky/seam and car-geometry artifacts, while SelfLift-zero was cleaner but
still distorted. A subsequent source audit found correctness defects in both
local ports; see
[`docs/FLUX_PROGRESSIVE_FAILURE_ANALYSIS.md`](FLUX_PROGRESSIVE_FAILURE_ANALYSIS.md).
These images must not be treated as faithful DCT-rewind or SelfLift-zero
quality evidence. The semantic repair is documented in
[`docs/FLUX_PROGRESSIVE_FAILURE_ANALYSIS.md`](FLUX_PROGRESSIVE_FAILURE_ANALYSIS.md).

## Corrected eager visual verification

Both methods were rerun after the source repair with no compilation or
autotuning. Each run used the same blue-car input, seed 0, 576x384 output,
288x192 for the first three steps, 576x384 for the fourth step, and exactly
four denoiser forwards. The prompts were:

1. `make the blue car black`
2. `put the blue car in a night scene`
3. `make the blue car a rainy-season scene`

The corrected DCT rewind run used TAEF2 and reported transition sigma
`0.71473843 → 0.83364135`. The corrected SelfLift-zero run used the native
FLUX.2 encoder-decoder VAE and reported transition sigma
`0.71473843 → 0.69329631`, with `rho=0.4`, `w_min=0.7`, `w_max=1.0`, and
`noise_shift=0.97`. Both runs loaded the pinned pre-quantized artifact and
reported 109 NVFP4 transformer linears plus 189 NVFP4 text-encoder linears.

The earlier six inspected outputs are stored locally under
`artifacts/flux_progressive_eager_fixed/`. They no longer show the earlier DCT
block/seam failure. Both methods remain valid visual candidates; this is visual
verification, not a formal quality score. No compiled timing claim is made
from those eager runs.

## SGLang image-conditioning alignment

The initial local port encoded a low-resolution reference image for the first
three denoiser calls and encoded the full-resolution image again for the fourth
call. SGLang's ImageVAEEncodingStage runs before progressive denoising and keeps
one full-resolution reference-image latent and ID tensor for every stage. The
port now follows that contract: the full-resolution reference image is encoded
once and reused for all four calls. This removes the extra condition-image VAE
encode and avoids changing the reference-conditioning tokens at the transition.

## Post-alignment eager verification

The corrected implementation was rerun after this fix, still without
compilation or autotuning. The final rerun uses the requested landscape
orientation: 576x384 width x height.

- DCT rewind: [Modal run](https://modal.com/apps/support-13279/main/ap-wkkEH494H1qQsazBcBtftp)
- SelfLift-zero: [Modal run](https://modal.com/apps/support-13279/main/ap-7RvoHj1WoHAetT1GPFw11P)
- Input image: `inputs/blue_car_resize.jpeg`
- Local labeled contact sheet: `artifacts/flux_progressive_eager_fixed_condition_aligned/landscape_side_by_side_labeled.png`

Both runs used the same input image, seed 0, 576x384 output, 288x192 for
the first three steps, 576x384 for the fourth step, and exactly four denoiser
forwards per prompt. The three prompts were black car, night scene, and rainy
season. All six output PNGs are 576x384 width x height, and the run metadata
confirms `compile_graphs=false` and `autotuning=false`.

## TAEF2 decision and visual assessment

The corrected landscape eager outputs do not justify rejecting either method.
On the three requested prompts, DCT rewind and SelfLift-zero are both visually
acceptable for side-by-side human comparison. The latest DCT run already uses
the approved TAEF2 encoder-decoder path, while the canonical SelfLift run uses
native VAE encode/decode because its transition performs a VAE decode followed
by a VAE encode and depends on the native FLUX.2 BatchNorm latent contract.

Using TAEF2 for SelfLift is not an integration blocker, but it is a distinct
approximation: it changes the image-conditioning and SelfLift transition VAE
contract. The code therefore exposes it only through the explicit
`use_taef2_for_selflift` flag and records `taef2_approximate_selflift` in the
metadata. It can be compared for speed and visual quality without replacing
the reference-compatible SelfLift result.

### Eager TAEF2 SelfLift experiment

The opt-in TAEF2 SelfLift approximation was run separately with no compilation
or autotuning:

- [Modal run](https://modal.com/apps/support-13279/main/ap-by5zPCk0TcdUdU3NXym1C3)
- Local output directory: `artifacts/flux_progressive_taef2_selflift/20261224_191649_886977/`
- Three-way labeled contact sheet:
  `artifacts/flux_progressive_eager_fixed_condition_aligned/landscape_three_way_labeled.png`

The run used the same blue-car input, seed 0, landscape 576x384 output,
288x192 low stage, three low-resolution forwards plus one full-resolution
forward, and the same three prompts. All three PNGs are 576x384. Metadata
records `vae=taef2_approximate_selflift`,
`selflift_vae_contract=taef2_approximation`, `compile_graphs=false`, and
`autotuning=false`.

## Code and scope

- `progressive_klein.py` contains the isolated DCT rewind and SelfLift-zero
  four-step transition helpers.
- `progressive_resolution_benchmark.py` contains the compiled benchmark and
  the separate `--eager-visual` renderer.
- Canonical SelfLift uses the native encoder-capable FLUX.2 VAE; DCT retains
  the TAEF2 latency path. The opt-in fast SelfLift experiment is labeled
  `taef2_approximate_selflift` in its metadata.
- `klein_pipeline.py` retains the existing user modification and adds only the
  required `rotary_embeddings` API compatibility guard for the pinned local
  Diffusers checkout.

No model weights, credentials, Modal volumes, or binary profiler databases
were copied into the repository. The current compiled benchmark is complete;
the persisted JSON manifests and PNGs remain on the model volume at the paths
listed above. A future quality comparison may still compare native SelfLift,
DCT with TAEF2, and the explicitly labeled TAEF2 SelfLift approximation using
the same three visual prompts and four-step constraint. The benchmark result
does not by itself make a quality ranking.
