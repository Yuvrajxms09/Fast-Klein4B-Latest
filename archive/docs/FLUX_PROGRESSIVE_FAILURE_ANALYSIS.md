# Flux clean progressive-resolution source audit

This audit follows the four-step Modal reproduction and compares the local
helpers with the official SPEED implementation and the SGLang SelfLift
implementation. The semantic repair described below is implemented and has
been verified by eager four-step DCT and SelfLift runs. The post-repair
compiled `cutlass-final` benchmark has also completed; its results are recorded
in `docs/FLUX_PROGRESSIVE_RESULTS.md`.

## Finding

The low visual quality was explained by implementation errors in both paths. It
is not evidence that four-step progressive resolution is intrinsically
unusable. The pre-fix speed numbers remain a historical systems result, but the
pre-fix images are not valid quality evidence for DCT rewind or SelfLift-zero.
The corrected landscape eager samples make DCT rewind and SelfLift-zero both
valid candidates for human side-by-side comparison; DCT is not rejected on
quality grounds.

## DCT rewind defects

The local helper correctly uses the SPEED rescaling formula for a 2x expansion:

```text
kappa = 2 / (1 + sigma)
effective_sigma = 2 * sigma / (1 + sigma)
```

It also embeds the low-frequency DCT coefficients and fills the new bands with
noise, matching the structure of the official SPEED code. The primary pre-fix
defect was after that expansion:

The DCT/IDCT backend itself now matches SGLang's GPU `spectral_ops.py`
implementation: Makhoul reorder, orthonormal scaling, float32 coefficient
work, top-left coefficient embedding, float32 noise padding, and rewind factor.
The caller is adapted only to the fixed four-step schedule.

- `progressive_klein.py` patches `scheduler.sigmas[3]` and
  `scheduler.timesteps[3]` to the effective sigma.
- Before the repair, the fourth denoiser call still received the old local
  `timesteps[3]` tensor.
- `_current_timestep` and `scheduler.step(...)` were also called with that old
  timestep.

The official implementation patches the scheduler tensors and the active
context timestep array before the next forward. The model must see the aligned
timestep that corresponds to the rescaled latent. Otherwise the latent and the
conditioning time describe different points on the flow-matching path. The
repair now passes the patched timestep to both the fourth denoiser call and
`scheduler.step`.

The official transition also resets scheduler solver state at the transition.
Klein uses `FlowMatchEulerDiscreteScheduler`, so this is less likely to be the
main artifact source than the timestep mismatch, but it is required for exact
parity and should be included in the repair.

## SelfLift-zero defects

There were four independent correctness problems; all four are now repaired.

1. **Wrong sample used for clean recovery.** The local loop stores only the last
   prediction, then computes `x_clean = x3 - sigma3 * v2`, where `x3` is the
   post-step state at the transition sigma and `v2` was predicted from `x2` at
   the previous sigma. The reference saves the pre-step sample, prediction, and
   timestep together and computes `x_clean = x2 - sigma2 * v2`. The lifted clean
   state is then re-noised at sigma3. Mixing states from two different flow
   times is a direct trajectory error.

2. **Wrong direct-lift branch.** The local code applies DCT upsampling to the
   normalized model spatial latent. The official FLUX.2 SelfLift adapter first
   converts the clean model latent to the native VAE latent, then uses nearest
   spatial upsampling in that VAE-latent representation. It converts the mixed
   VAE latent back to the model spatial representation only after the latent and
   pixel branches have been compared. The local implementation therefore does
   not compare the two branches in the reference representation.

3. **Unsupported VAE contract.** The reference FLUX.2 implementation requires
   the standard encoder-decoder VAE and its BatchNorm statistics for SelfLift.
   The benchmark replaces it with TAEF2. The local TAEF2 wrapper deliberately
   creates a fresh BatchNorm module with default running statistics instead of
   copying the native VAE statistics. That is acceptable only as an explicitly
   measured approximation; it is not the SelfLift VAE contract used by the
   reference implementation.

4. **Parameter mismatches.** The local path uses bilinear pixel resizing,
   `w_min=0.5`, and the original transition sigma. The reference uses bicubic
   resizing, `pixel_min=0.7`, and a default re-noise multiplier of `0.97`.
   These are secondary to the state/representation bugs but should be matched
   before judging quality.

The sparse mask now uses the exact SGLang quantile-based formulation rather than
the previous top-k approximation, including the same selected-min/max
normalization and zero-weight behavior.

## Image-conditioning integration defect

The first corrected port still differed from SGLang outside the SelfLift
transition itself: it encoded a low-resolution reference image for the first
three calls and a full-resolution reference image for the last call. SGLang
encodes the reference image once before progressive denoising and reuses its
full-resolution image latent and position IDs at every stage. The local path
now does the same. This is a correctness and timing fix, not an additional
denoising step.

## Four-step constraint

No additional denoising step is required for the repair. The corrected path
remains exactly four distilled denoiser evaluations. The schedule remains
three low-resolution evaluations followed by one full-resolution evaluation
for the first parity test. A later four-step 2+2 schedule may be tested as a
separate transition-placement experiment, but it must not be mixed into the
correctness repair.

## Evidence and source checkouts

- Active implementation: `progressive_klein.py`
- Official SelfLift source: external SGLang checkout used during the audit
- Official SPEED source: external SPEED checkout used during the audit
- Downloaded papers: `/tmp/flux_clean_research/selflift-2609.02036.pdf` and
  `/tmp/flux_clean_research/speed-2605.18736.pdf`
- HiveMind search produced no authoritative Flux/Klein SelfLift implementation;
  the paper and official source checkouts are the basis for this audit.

The semantic repair is now present in
`progressive_klein.py`, `progressive_resolution_benchmark.py`, and
`taef2_vae.py`. The repaired eager outputs are
stored under `artifacts/flux_progressive_eager_fixed/`; they are visual
evidence only, not a formal quality metric. The latest landscape DCT and native
SelfLift outputs are under
`artifacts/flux_progressive_eager_fixed_condition_aligned/`.
The approved fast-TAEF2 SelfLift approximation was then tested separately in
the same four-step eager configuration. Its outputs are under
`artifacts/flux_progressive_taef2_selflift/20261224_191649_886977/` and are
explicitly labeled as an approximation because TAEF2 replaces the native
SelfLift VAE contract.

## Post-repair compiled benchmark verification

The current compiled runs use the `cutlass-final` profile, four steps, seed 0,
576x384 output, and the same 20-unique-plus-four-repeat prompt contract. The
full-resolution control is the ordinary four-step pipeline at 576x384 for all
four forwards; it does not use the low-resolution stage, DCT rewind, or
SelfLift transition.

| method | progressive new mean / median / p95 | full-resolution control new mean / median / p95 | progressive cached mean / median / p95 |
| --- | ---: | ---: | ---: |
| DCT rewind + TAEF2 | 87.23 / 86.55 / 90.60 ms | 107.54 / 107.48 / 109.07 ms | 74.60 / 74.59 / 74.93 ms |
| SelfLift-zero + TAEF2 | 87.78 / 87.65 / 89.89 ms | 106.42 / 106.50 / 107.16 ms | 75.23 / 75.11 / 75.72 ms |

The persisted JSON manifests verify, for both jobs:

- `torch.compile` with `max-autotune` and separate low/full dynamic-disabled
  specializations for the text encoder and transformer;
- compiled TAEF2 encode/decode functions;
- CUDA 13/CUTLASS SM120 loaded, with 89/89 transformer NVFP4 linears selecting
  `cutlass-sm120` and no mixed backend fallback;
- BF16-first QKV fusion plus validated packing for all 5 double and 20 single
  blocks;
- prompt/reference-image preparation overlap enabled;
- native attention and exactly four denoiser forwards;
- Cache-DiT, Taylor reuse, and denoiser-step reuse disabled.

The first warmup was approximately 116 seconds for DCT and 187 seconds for
SelfLift because compilation/autotuning occurred there. Those costs are
excluded from the steady-state request timings. The SelfLift benchmark uses
`taef2_approximation`; it is a measured fast path, not native-VAE SelfLift
parity. The complete timing boundary and artifact paths are documented in
`docs/FLUX_PROGRESSIVE_RESULTS.md`.

## Eager verification after the repair

Both fresh Modal jobs completed successfully with `compile_graphs=False`,
native attention, seed 0, 576x384 output, and exactly four denoiser forwards:

- DCT rewind: `ap-Dw1ex2RTMsdG7gLvdSmSET`
- SelfLift-zero: `ap-YD2E7wKaaKMT08oPWbzThv`

The first repaired DCT attempt exposed one additional real cleanup bug:
Diffusers exposes `begin_index` as a read-only property. The helper attempted
to restore that property after the fourth step. Modal stopped the failed app,
the snapshot was corrected to restore only `_begin_index`, and both fresh runs
then completed. The final images no longer show the earlier DCT block/seam
artifacts. DCT and SelfLift are both retained as visually acceptable
candidates for the user's human comparison; this is not a formal quality
metric or a promotion decision.
