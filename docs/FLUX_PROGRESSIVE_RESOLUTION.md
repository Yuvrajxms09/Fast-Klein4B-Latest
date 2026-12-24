# Flux clean progressive-resolution research track

Status: approved for focused research and benchmarking; not an accepted
production optimization yet.

Completed measurements and visual review are recorded in
[`docs/FLUX_PROGRESSIVE_RESULTS.md`](FLUX_PROGRESSIVE_RESULTS.md).

This document defines the two authorized resolution-efficiency tracks for the
active **FLUX.2 Klein 4B** project:

1. progressive-resolution denoising inside Klein; and
2. an independent low-resolution Klein plus one-step super-resolution
   pipeline.

Both replace ad-hoc “run at half size, resize the latent, and continue”
experiments with research-backed methods. The first family is usually called
**progressive-resolution sampling**, **dynamic-resolution diffusion**, or
**multi-resolution latent upsampling**. The second is a post-generation
**super-resolution/enhancement** path.

## Fixed target and baseline

Every experiment in this document must use the active reference workload:

- model: `black-forest-labs/FLUX.2-klein-4B`;
- upstream code: `Yuvrajxms09/klein4B`, branch `optimized-nvfp4-115ms`, commit
  `6a90bff0751deb15e2a63536f7fe7ce6e4f02abb`;
- GPU: `RTX-PRO-6000` only;
- input/output contract: the branch's 576x384 blue-car image and
  `output_resolution=470`;
- sampler: the branch's four denoising steps, guidance scale 1.0, seed and
  prompt contract unchanged;
- runtime: dynamic W4A4 NVFP4, TAEF2, native attention, and the branch's static
  compilation settings;
- comparison: the exact full-resolution branch path, with the same seed and
  prompt, is the control for every quality and latency claim.

The recorded branch reference is 114.07 ms mean / 113.79 ms median / 115.39 ms
p95 for new prompts and 102.15 ms mean / 102.31 ms median / 102.50 ms p95 for
cached prompts. These are reference-branch measurements, not a new result from
this repository.

## What the method actually does

The valid method is not a plain spatial resize:

```text
low-resolution latent denoising
  -> transition correction and noise/timestep alignment
  -> high-resolution latent expansion
  -> remaining full-resolution denoising
```

At a transition, the implementation must preserve the already-denoised
low-frequency content, add high-frequency noise at the correct level, and make
the expanded state correspond to the scheduler timestep expected by the
pretrained model. A naive interpolation or nearest-neighbor latent resize is
not an acceptable implementation because it can produce aliasing, ghosting,
spatial drift, and broken object boundaries.

The opportunity is spatial: halving both latent dimensions produces roughly a
quarter of the spatial tokens. The actual end-to-end gain will be lower than
that theoretical ratio because prompt work, image encoding, decoding, fixed
overheads, and non-attention operations remain.

## Research hierarchy

### 1. SelfLift: primary target for the four-step Klein path

[SelfLift: Accelerating Few-Step Diffusion via Self-Recovering Resolution
Transition](https://arxiv.org/abs/2609.02036) is the closest paper to this
project. It explicitly studies few-step `FLUX.2-Klein` and reports a four-NFE
allocation of three low-resolution steps followed by one high-resolution step.
Its training-free `SelfLift-zero` corrects the resolution transition using a
model-native latent/pixel consistency path; `SelfLift-rich` additionally trains
a lightweight latent lifter and an on-policy recovery adapter.

The paper reports a 38.3% latency reduction for its training-free variant and a
41.5% reduction for the learned variant relative to its four-step Klein control.
Those numbers were measured on the paper's setup and must not be transferred to
our 4B, 576x384, TAEF2, NVFP4 workload without a paired reproduction.

Initial target: the training-free transition only. Do not begin with
SelfLift-rich training.

### 2. SGLang progressive resolution: primary implementation reference

[SGLang's progressive-resolution documentation](https://github.com/sgl-project/sglang/blob/main/docs/docs/sglang-diffusion/progressive_resolution.mdx)
documents an operational `dct_rewind` mode and lists support for
`FLUX.2-klein-4B` and `FLUX.2-klein-9B`. The documented 4B example uses a
20-coarse-step / 10-full-resolution-step split at 1024x1024 and reports a 1.93x
denoising-loop speedup on an RTX A6000.

Use this as an implementation and validation reference, not as proof that the
same code can be copied into the Klein branch. Its 30-step generation example
is not the active four-step benchmark.

The recommended transition mode is `dct_rewind`, because it explicitly
accounts for the scheduler state after spectral expansion. `dct` without the
rewind/alignment path is an ablation only.

### 3. Spectral Progressive Diffusion: mathematical reference

[Spectral Progressive Diffusion](https://arxiv.org/abs/2605.18736) provides the
general training-free formulation. It transforms the low-resolution latent into
an orthonormal spectral basis, embeds its existing low-frequency coefficients
into the larger grid, fills newly available high-frequency bands with
appropriately scaled noise, and aligns the effective timestep.

This is the correct conceptual basis for a Klein implementation. It is not a
license to use a simple `interpolate()` call on the latent.

### 4. RALU: secondary artifact-mitigation reference

[Region-Adaptive Latent Upsampling (RALU)](https://openaccess.thecvf.com/content/CVPR2026/papers/Jeong_Training-free_Mixed-Resolution_Latent_Upsampling_for_Spatially_Accelerated_Diffusion_Transformers_CVPR_2026_paper.pdf)
starts at low resolution, upsamples edge-heavy regions earlier, and uses
noise/timestep matching. It is useful if uniform resolution transition damages
car boundaries or text, but its reported primary experiments are on FLUX.1-dev
and Stable Diffusion 3, not our Klein 4B branch.

### 5. Fresco: later comparison, not the first implementation

[From Sketch to Fresco](https://arxiv.org/abs/2601.07462) uses a unified noise
field and progressive, variance-aware upsampling. It is relevant background and
may offer a stronger multi-stage design, but it is more complex than the first
training-free Klein experiment and is not the initial implementation target.

### 6. Kandinsky ImageSR 2.0 Flash: independent super-resolution candidate

[Kandinsky ImageSR 2.0 Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash)
is a separate one-step, prompt-free 2B super-resolution model. The official
[runtime documentation](https://github.com/kandinskylab/kandinsky-image-sr)
supports native-resolution enhancement (`x1`) and `x2`/`x4` upscaling with a
creativity control. It is not a replacement for Klein's editing transformer;
it would be a second model after Klein has produced a lower-resolution image.

The useful hypothesis for this project is:

```text
Klein at 288x192 (or another validated low resolution)
  -> ImageSR Flash x2
  -> 576x384 output
```

This is an independent pipeline and must not be combined with progressive
resolution in its first test. The official Flash measurements are on an H100,
not RTX PRO 6000, and include a different VAE/runtime setup. The authors report
that TAEF1 can change texture and color, so TAEF1 must not silently replace the
active Klein TAEF2 path. Test ImageSR's native FLUX VAE path first, then treat
any TAEF1 result as a separate quality/speed ablation.

For the first ImageSR experiment, test creativity levels 0, 2, and 4. Lower
creativity should be favored for preserving the car, text, and exact geometry;
the model documentation explicitly warns that fine detail and lettering can be
synthesized. Include the complete ImageSR stage in end-to-end latency, while
also reporting Klein and ImageSR stage times separately. An `x1` ImageSR pass
after a full-resolution Klein result is a quality enhancement experiment, not a
latency optimization.

## Ordered experiment plan

### Phase 0 — source and compatibility audit

Before launching a long Modal job, inspect the current SGLang implementation
and the SelfLift algorithm, then verify:

1. the Klein 4B latent shape and patch/token grid at 576x384;
2. the exact four-step scheduler timesteps and flow parameterization;
3. how the branch packs/unpacks latents and computes position IDs;
4. whether TAEF2 can be used for a transition consistency round trip without
   changing the baseline latent contract;
5. whether the compiled branch needs separate static low-resolution and
   full-resolution graphs.

No benchmark is valid until these interfaces are explicit.

### Phase 1 — training-free uniform transition

Implement one static low-resolution graph and one static full-resolution graph.
Test these paired schedules against the full-resolution four-step control:

- `2 low + 2 high`;
- `3 low + 1 high`;
- if the scheduler permits it, the paper's selected transition point.

Use spectral expansion/noise alignment or the equivalent `dct_rewind` logic.
Do not use a naive resize. Measure clean request latency, not profiler timing.

### Phase 2 — SelfLift-zero transition correction

If Phase 1 shows transition artifacts, add the training-free SelfLift correction.
First test it with the active TAEF2 path. A native/full VAE correction is a
separate ablation because it changes the timing and VAE implementation; it must
not silently replace TAEF2 in the baseline.

### Phase 3 — selective/edge-aware transition

Only if uniform transition damages edges, text, or the car silhouette, test the
RALU-style edge-aware path. Keep the edge selection and noise/timestep matching
as separate variables so a quality gain can be attributed correctly.

### Phase 4 — learned recovery

Consider SelfLift-rich or another trained transition adapter only after the
training-free variants are measured and found promising. This phase requires a
separate training/evaluation protocol and is not a quick inference tweak.

### Phase R — independent low-resolution plus super-resolution comparison

After the progressive-resolution control and training-free transition have
been measured, test the ImageSR Flash hypothesis separately:

1. run the current Klein path at the candidate lower resolution;
2. run one ImageSR Flash `x2` pass to the exact 576x384 target;
3. compare against the native full-resolution Klein output with the same prompt
   and seed;
4. report total latency, Klein latency, ImageSR latency, and quality changes.

Do not accept a lower-resolution output merely because it looks sharper. Check
car geometry, identity, text, color fidelity, edge integrity, and invented
details. If the extra ImageSR model makes the total request slower or changes
the scene, reject the pipeline for the real-time target.

## Compilation and benchmarking rules

- Compile low-resolution and full-resolution graphs separately with static
  shapes; do not introduce dynamic shape recompilation into the hot path.
- Keep quantization, TAEF2, attention, prompt caching, and compiler settings
  unchanged while testing progressive resolution.
- Do not combine progressive resolution with a new quantization policy,
  attention replacement, VAE replacement, or cache change in the same run.
- Exclude warmup, compilation, autotuning, and artifact writes from steady-state
  latency. Report them separately.
- Use the standard 20-new-prompt plus four-cached-prompt benchmark for an
  official claim. A six-warmup/five-measurement run is only a focused
  diagnostic and must be labeled as such.
- Save every timing sample, output PNG, prompt/seed, branch commit, package
  versions, GPU identity, and machine-readable manifest.
- Compare same-seed outputs against the full-resolution control before calling
  a speedup acceptable.

## Acceptance and rejection criteria

Accept a candidate only if it provides a clean, reproducible latency reduction
and does not introduce visible resolution-transition defects: duplicated
objects, edge halos, ghosting, spatial drift, broken geometry, text damage, or
loss of the intended edit.

Reject a candidate if it only works with an unreported fallback, changes the
model/VAE/quantization policy, depends on profiler-inflated timing, or improves
speed while visibly degrading the matched output.

## Explicitly out of scope

Do not spend further work on these for the active target unless the user
explicitly reopens them:

- Qwen Image 2.1, Qwen one-step LoRAs, or Qwen NVFP4 quality experiments;
- Flux.2 SpotEdit, threshold/dilation variants, or the shader-only editing
  approach; the shader path was tested and did not meet the expected editing
  quality;
- `code_as_pixels` as a runtime inference path;
- manual latent resizing without noise/timestep correction;
- copying a 30-step SGLang configuration and presenting it as a four-step
  Klein result;
- changing multiple optimization variables at once;
- training a new adapter before the training-free transition is measured.

The active questions are narrow: **can principled progressive-resolution
transition, or a low-resolution Klein plus ImageSR Flash pipeline, reduce the
clean FLUX.2 Klein 4B latency on RTX PRO 6000 without harming output quality?**
