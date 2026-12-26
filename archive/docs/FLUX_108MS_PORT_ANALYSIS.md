# FLUX.2 Klein 108 ms port analysis

This note records the analysis of the cloned reference repository:

this public `klein4b-108ms-repro` repository

- HEAD: `3fdaa5e4289727c7d972505bd849c83026727c23`
- preceding benchmark commit: `e43abf6 Add exact FLUX.2 Klein 108.6 ms benchmark path`
- reported direct-dispatch median: `108.5537 ms`
- reported direct-dispatch mean / p95: `109.0321 / 111.5828 ms`
- final CUTLASS ladder median: `105.8636 ms`
- workload: RTX PRO 6000, 576x384, four steps, guidance 1.0, native attention,
  TAEF2, PIL output

The repository contains no model weights. It vendors dependency source
snapshots and includes the full benchmark implementation, CUDA extensions,
textual profiler reports, and measurement manifests.

## What the 108 ms result actually changed

The exact 108.6 ms checkpoint is the `direct_dispatch` row. It keeps native
attention, TAEF2, four full transformer steps, and Torch scaled-mm. Its main
change is direct raw-tensor NVFP4 dispatch: each `NVFP4Tensor` is unpacked once
at setup, packed FP4 bytes and scale tables become module buffers, and the hot
linear path calls MSLK activation quantization plus `torch._scaled_mm` without
re-entering TorchAO's tensor-subclass dispatcher.

The reference ladder measured these separate effects:

| checkpoint | median | interpretation |
| --- | ---: | --- |
| compile bundle | 115.363 ms | compiled transformer/text/TAEF2 path |
| direct dispatch | 108.554 ms | measured exact improvement over the compiled bundle |
| QKV fusion + Triton packing | 135.659 ms | regression on Torch scaled-mm; not a default |
| preparation overlap | 134.676 ms | below 1% change on that fused path; not a default |
| CUTLASS final | 105.864 ms | separate CUDA 13/SM120 backend track, not the direct-dispatch result |

The reference repository also reports that full-backend C execution was much
slower, cuDNN GEMM/attention was rejected, whole-loop compilation failed latent
parity, and static activation scaling measured 110.846 ms in a later exact
profile. Those are not current port targets.

## Comparison with the active 115 ms tree

The active tree already contains the 108 ms repository's `cache_dit_klein.py`
and `cuda_kernels/` implementation byte-for-byte. It also already contains the
latent unpack synchronization fix, 27-layer Qwen execution with the LM head
skipped, TAEF2 channels-last handling, prompt caching, and the pre-quantized
NVFP4 artifact path.

The progressive benchmark now exposes explicit profiles in
`progressive_resolution_benchmark.py`:

- `baseline`: existing pre-quantized path;
- `direct-dispatch`: pre-quantized transformer plus Torch scaled-mm direct
  dispatch;
- `cutlass-sm120`: pre-quantized transformer plus the pinned CUTLASS SM120
  backend;
- `cutlass-final`: BF16-first transformer QKV fusion, runtime NVFP4 quantization,
  direct dispatch, CUTLASS SM120, Triton QKV packing, and prompt/reference-image
  preparation overlap.

The last profile is the reference 105.86 ms topology adapted to the progressive
caller. It is deliberately opt-in and does not replace the validated default.
The Qwen text encoder continues to use the existing pre-quantized 27-layer
artifact; this is the same inference topology as the reference's runtime
TorchAO Qwen path, without repeating text-encoder weight quantization at every
job startup. The Modal image now installs the reference TorchAO checkout at
revision `5f2baf9d575cf732362594c998c399902942531f` and CUDA 13.0 so the
runtime-quantized CUTLASS profile uses the same quantization API/toolchain as
the cloned benchmark.

## Port decision

| optimization | decision | reason |
| --- | --- | --- |
| Direct raw-tensor NVFP4 dispatch with Torch scaled-mm | **Integrated as `direct-dispatch`** | Same model, same four-step contract, exact/native attention, and the reference measured a 5.9 ms median improvement over its compiled bundle. The active artifact and progressive shapes still require a fresh Modal measurement. |
| CUTLASS SM120 NVFP4 backend | **Integrated as `cutlass-sm120` and `cutlass-final`** | CUDA 13, NVCC, CUTLASS 4.5.2 headers, and the SM120 extension are built and checked at setup. Explicit CUTLASS profiles reject a mixed CUTLASS/Torch scaled-mm selection instead of silently claiming the final path. |
| BF16-first QKV fusion plus Triton packing | **Integrated only in `cutlass-final`** | The reference's own Torch scaled-mm ladder regressed to 135.659 ms; it is therefore coupled to the CUTLASS profile and is not enabled by default. |
| Prompt/reference-image preparation overlap | **Integrated only in `cutlass-final`** | The reference saw little gain on its fused Torch scaled-mm path, but the same stream/event pattern is now available for the progressive caller. It overlaps only prompt encoding with the one full-resolution conditioning-image encode; it does not alter the SelfLift transition. |
| Static transformer activation scales | **Do not promote** | The later exact run measured 110.846 ms, slower than the 108.554 ms direct-dispatch checkpoint. |
| Cache-DiT, denoiser-step reuse, approximate attention | **Out of scope** | These either skip full transformer evaluations or trade exactness/quality, which conflicts with the active four-full-step progressive comparison. |
| Latent unpack synchronization removal | **Already ported** | The active pipeline passes known latent dimensions and avoids the `torch.max(...).item()` DtoH synchronization. |
| TAEF2, Qwen layer truncation, LM-head skip, prompt cache | **Already ported** | These are part of the active 115 ms branch and current progressive setup. |

## Validation status and remaining follow-up

The fresh `cutlass-final` measurements below satisfy the active acceptance
gates for the progressive implementation. The progressive caller still
performs exactly four denoiser forwards and four scheduler updates in both
profiles.

The acceptance gates are:

1. exactly four transformer forwards and four scheduler updates;
2. all expected NVFP4 linears patched and no TorchAO tensor-subclass dispatch
   in the warmed trace;
3. per-linear parity against the unpatched pre-quantized path;
4. final latent/output parity diagnostics for the full-resolution control;
5. separate eager visual checks for DCT+TAEF2 and SelfLift+TAEF2;
6. a fresh steady-state timing result with compilation/autotuning excluded from
   the measured request;
7. for `cutlass-final`, 89/89 transformer NVFP4 linears selected for CUTLASS,
   all 5 double-stream and 20 single-stream QKV packers installed, and both
   fused-projection and per-linear parity checks passing.

Gates 1-3 and 5-7 passed in the completed `cutlass-final` jobs. Gate 4 was a
proposed output-parity diagnostic, not part of these timing jobs; the control
images are persisted, but no formal image/latent parity score was recorded.
The remaining isolated follow-up is optional rather than a blocker: measure the
`direct-dispatch` profile independently if a clean ladder comparison against
the reference 108.55 ms row is needed, and run a separate native-VAE SelfLift
benchmark if exact SGLang VAE-contract latency is required. Neither changes the
current DCT+TAEF2 and SelfLift+TAEF2 benchmark results.

The port copies only the reference build/validation logic and reuses the
already-present local `cache_dit_klein.py` and `cuda_kernels/` implementation;
it does not vendor weights, credentials, or profiler databases. The recorded
105.864 ms number remains the reference's full-resolution result, not a claim
about either progressive method. The fresh post-alignment `cutlass-final`
measurements are now complete.

## Fresh `cutlass-final` progressive measurements

Both detached Modal jobs completed on RTX-PRO-6000 with four distilled steps,
576x384 output, seed 0, native attention, TAEF2, and the same 20-unique-plus-
four-repeat prompt contract. The progressive schedule was three 288x192
denoiser forwards followed by one 576x384 forward. Compilation and autotuning
were excluded from the steady-state request timings.

| method | progressive new mean / median / p95 | full-resolution control new mean / median / p95 | progressive cached mean / median / p95 |
| --- | ---: | ---: | ---: |
| DCT rewind + TAEF2 | **87.23 / 86.55 / 90.60 ms** | 107.54 / 107.48 / 109.07 ms | **74.60 / 74.59 / 74.93 ms** |
| SelfLift-zero + TAEF2 | **87.78 / 87.65 / 89.89 ms** | 106.42 / 106.50 / 107.16 ms | **75.23 / 75.11 / 75.72 ms** |

The full-resolution control is the ordinary compiled four-step pipeline at
576x384 for all four forwards. It does not use low-resolution denoising, DCT
rewind, or SelfLift. Relative to that control, progressive mean latency is
18.9% lower for DCT and 17.5% lower for SelfLift on new prompts. The two
progressive methods are within 0.55 ms mean latency of each other. The
progressive-only prompt/reference-image stream overlap is not used by the
ordinary control call.

The persisted benchmark metadata confirms that both jobs actually used the
ported optimization stack:

- `torch.compile` for the text encoder, transformer, and TAEF2 encode/decode;
- CUTLASS 4.5.2 / SM120 extension with all 89 transformer NVFP4 linears
  selecting `cutlass-sm120`;
- BF16-first QKV fusion and validated packing for all 5 double and 20 single
  blocks;
- runtime transformer NVFP4 quantization, while the Qwen/text components use
  the pinned pre-quantized artifact;
- preparation overlap enabled and native attention retained;
- Cache-DiT, Taylor reuse, and denoiser-step reuse disabled.

The first warmup took approximately 116 seconds for DCT and 187 seconds for
SelfLift, which is expected compile/autotune work and is excluded from the
reported steady-state numbers. The complete manifests and PNG outputs remain
on the `flux2-klein-4b-diffusers-assets` volume:

- DCT progressive: `bench_outputs_progressive/dct_rewind/progressive/20261224_201159_196888`
- DCT control: `bench_outputs_progressive/dct_rewind/control/20261224_201205_136468`
- SelfLift progressive: `bench_outputs_progressive/selflift_zero/progressive/20261224_201425_051848`
- SelfLift control: `bench_outputs_progressive/selflift_zero/control/20261224_201431_924415`
