# FLUX.2 Klein 4B at 108.6 ms

This repository contains the code used for the exact 108.6 ms E2E result on an
RTX PRO 6000 running on Modal.

The reported number is the median of 20 unique prompts at 576x384 with four
denoising steps. The timed request includes prompt encoding, TAEF2 image
encoding, four transformer and scheduler steps, TAEF2 decoding, and PIL output.
Modal startup, model loading, compilation, warmup, and network time are outside
the measurement.

## Exact 108.6 ms configuration

- Qwen text encoder reduced to the layers Klein uses, with the LM head bypassed.
- TAEF2 used for VAE encode and decode.
- Transformer and Qwen text encoder use TorchAO dynamic W4A4 NVFP4.
- Transformer and VAE paths use `torch.compile` with fixed shapes and
  `max-autotune`.
- Native attention is kept for the exact path.
- Direct raw-tensor NVFP4 dispatch uses MSLK activation quantization followed by
  `torch._scaled_mm`, bypassing the TorchAO tensor-subclass linear dispatch.
- Cache-DiT, timestep reuse, approximate attention, custom CUDA ops, QKV fusion,
  and CUTLASS dispatch are disabled for this result.

The recorded median was **108.5537 ms**, rounded to **108.6 ms**. The full
checkpoint record is in `benchmark_results/internal_audit/measurement_details.json`.

## Run environment

The Modal image uses CUDA 13.0, PyTorch 2.11.0, TorchAO, MSLK CUDA 1.1.0,
Diffusers, and the RTX-PRO-6000 GPU.
The model and TAEF2 artifacts are read from the existing Modal volume named
`klein4B-assets`.

The exact source snapshots used for the recorded run are vendored under
`vendor/diffusers`, `vendor/ao`, and `vendor/Model-Optimizer`. Their source
revisions are documented in `benchmark_config_108ms.json`. Model weights are
intentionally excluded from this repository.

## Reproducing the benchmark

Clone this repository and make sure the `klein4B-assets` Modal volume contains
the model, Qwen NVFP4 weights, and calibration image expected by the benchmark
script. The benchmark prefers the vendored dependency snapshots, so sibling
checkouts are not required.

Then run the existing Modal entrypoint with the values in
`benchmark_config_108ms.json`. The implementation is in
`modal_bench_inference_nvfp4.py`, `klein_pipeline.py`, `cache_dit_klein.py`,
and `taef2_vae.py`.

## Results

The four-stage shareable ladder is in
`benchmark_results/linkedin_sectional/sectional_speedups.csv`. The result used
for the headline is the `direct_dispatch` row in
`benchmark_results/internal_audit/all_checkpoints.csv`.

This repository captures the exact latency path. It does not claim image
quality parity for NVFP4 based on latency measurements alone.

## Current progressive continuation

The current top two four-step paths are implemented in
`progressive_resolution_benchmark.py` and `progressive_klein.py`:

- DCT rewind + TAEF2;
- SelfLift-zero + TAEF2, explicitly labeled as the fast TAEF2 VAE-contract
  approximation rather than native-VAE SGLang parity.

Both use three 288x192 denoiser forwards followed by one 576x384 forward. The
latest detached `cutlass-final` jobs on RTX-PRO-6000 reported:

| method | progressive new mean / median / p95 | full-resolution control new mean / median / p95 |
| --- | ---: | ---: |
| DCT rewind + TAEF2 | 87.23 / 86.55 / 90.60 ms | 107.54 / 107.48 / 109.07 ms |
| SelfLift-zero + TAEF2 | 87.78 / 87.65 / 89.89 ms | 106.42 / 106.50 / 107.16 ms |

The benchmark verifies compiled text/transformer/TAEF2 paths, CUTLASS SM120
with 89/89 transformer NVFP4 linears selected, fused QKV packing, preparation
overlap, native attention, and disabled Cache-DiT/denoiser-step reuse. The
current progressive jobs use the `flux2-klein-4b-diffusers-assets` volume and
`blue_car_resize.jpeg`; the historical 108.6 ms path may use the separate
`klein4B-assets` volume and must not be mixed with these measurements.

Read `AGENTS.md` before making changes. The complete operating context,
timing boundary, failure audit, and detached Modal procedure are in:

- `docs/FRESH_CHAT_HANDOFF.md`
- `docs/FLUX_CLEAN_BENCHMARK.md`
- `docs/FLUX_PROGRESSIVE_RESOLUTION.md`
- `docs/FLUX_PROGRESSIVE_RESULTS.md`
- `docs/FLUX_PROGRESSIVE_FAILURE_ANALYSIS.md`
- `docs/FLUX_108MS_PORT_ANALYSIS.md`
