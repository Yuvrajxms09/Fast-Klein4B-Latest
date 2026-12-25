# Flux clean compiled profiling

This is the active profiling record for FLUX.2 Klein 4B. These captures are
diagnostic; their elapsed times include profiler overhead and do not replace
the clean benchmark rows in [`FLUX_PROGRESSIVE_RESULTS.md`](FLUX_PROGRESSIVE_RESULTS.md).

The completed 2026-12-24 capture inventory, failure history, checksums, and
local download layout are recorded in
[`FLUX_CLEAN_PROFILING_RUN_20261224.md`](FLUX_CLEAN_PROFILING_RUN_20261224.md).

## Tool status

Two profilers are usable for this Modal workload:

- **PyTorch Profiler**: working. It retains CPU/CUDA operator activity,
  operator shapes and memory information, stage ranges, and a Chrome trace.
- **Nsight Systems**: working. It retains a non-empty `.nsys-rep` timeline for
  CUDA launches, NVTX ranges, stream overlap, copies, and synchronization. The
  capture uses the pinned NVIDIA DevTools CLI
  `2026.5.1.161-265138896106v0` and the
  `CuptiUseRawGpuTimestamps=false` configuration from the successful compiled
  captures already recorded in this project. The CUDA repository's default
  `2025.3.2` package is not accepted: it produced a zero-byte report during
  timestamp conversion.

The problematic tool is **Nsight Compute**. On the Modal RTX PRO 6000 worker it
fails before counter collection with `LibraryNotLoaded`, `Failed to initialize
LOP`, and exit code 9. The failure was reproduced with model and tiny-GEMM
preflight workloads. No `.ncu-rep` hardware-counter report is claimed, so NCU
is not part of this pass.

## Capture contract

The dedicated entry point is
[`progressive_profile.py`](../progressive_profile.py).
It reuses the production progressive request in
`progressive_resolution_benchmark.py` and `progressive_klein.py`; it does not
implement a profiler-only model path.

Each capture uses the same request:

- RTX PRO 6000, batch size 1;
- `blue_car_resize.jpeg`, resized to 576×384;
- prompt `make the blue car black`, seed 0, guidance 1.0;
- exactly four distilled denoising steps;
- `cutlass-final`, native attention, runtime NVFP4 transformer, and TAEF2;
- three 288×192 denoiser forwards followed by one 576×384 forward;
- one full-resolution reference-image TAEF2 encode reused at both stages;
- five compile/autotuning warmups plus one captured request.

The two independent methods are DCT rewind + TAEF2 and SelfLift-zero + TAEF2.
The latter is explicitly the fast TAEF2 approximation, not native-VAE SelfLift
parity. Compilation and autotuning are outside the captured request and are
recorded separately.

The capture adds balanced PyTorch/NVTX ranges around preparation, each of the
four denoiser steps, the DCT/SelfLift transition, and final TAEF2 decode. The
normal benchmark path keeps annotations disabled.

## Volume layout

Jobs write to `flux2-klein-4b-diffusers-assets`, mounted at
`/mnt/flux2-klein-4b-assets`:

```text
/mnt/flux2-klein-4b-assets/profiling/flux_clean_progressive/<run-id>/
├── manifest.json
├── request_result.json
├── output.png
├── pytorch_trace.json                 # PyTorch Profiler
├── pytorch_operator_summary.txt       # PyTorch Profiler
├── flux_clean_progressive.nsys-rep    # Nsight Systems
├── flux_clean_progressive.sqlite      # exported Nsight Systems report
└── *.log / traceback.txt

/mnt/flux2-klein-4b-assets/compiled_caches/flux_clean_progressive/
└── cutlass-final/<mode>/<profiler>/{torchinductor,triton,cuda}/
```

The manifest records request parameters, software/GPU versions, warmups,
profiler options, output hash, report sizes, and artifact checksums. Profiler
databases and compiler caches remain on the Volume and are not added to Git.

## Corrected submission protocol

The first four capture Apps were stopped after a startup-only packaging error:
the submitted profiler module was imported as `/root/progressive_profile.py`
but did not add the shared `/root/klein4B` source directory before importing
`progressive_resolution_benchmark`. No model was loaded or compiled in that
attempt. The entrypoint now follows the existing source-layout pattern and the
Nsight child uses the submitted module's actual path.

Before resubmitting the captures, both image-specific preflights completed:

- PyTorch preflight: App `ap-g97JpwpenjB0FgCdpdXz6y` — ready;
- Nsight Systems package preflight: App `ap-0BGZ9x8Xsv5ysIwIZZNFz9` — ready,
  with the wrong default 2025.3.2 package identified and rejected;
- corrected Nsight Systems smoke preflight: App `ap-6NUpdiqHHBc21mg9OaInmr` —
  ready, with a non-empty 62,251-byte report from
  `2026.5.1.161-265138896106v0`.

The corrected four captures were submitted only after these preflights passed:

| method | profiler | App ID |
|---|---|---|
| DCT rewind + TAEF2 | PyTorch Profiler | `ap-g7nnAmfMBlyHYrYinZesSz` |
| SelfLift-zero + TAEF2 | PyTorch Profiler | `ap-RGRtQwuRYrM5LkSNKOcXaO` |
| DCT rewind + TAEF2 | Nsight Systems | `ap-vb8OhkPwCv4urPHsaygRCX` |
| SelfLift-zero + TAEF2 | Nsight Systems | `ap-ExhcEmgjmG5xSG8tc3nCi4` |

When results are requested, inspect the corrected App IDs once and then read
the specific Volume manifests. Do not continuously stream logs. A hard failure
is preserved in the run directory; stop only that App before retrying after a
concrete fix.

## Interpretation order

Read PyTorch operator summaries and stage ranges first to locate expensive
framework/model phases. Use Nsight Systems to distinguish GPU work from CPU
launch gaps, synchronization, copies, and stream overlap. Nsight Systems does
not establish compute- versus memory-bound behavior by itself. Because NCU is
unavailable on this Modal worker, no hardware-counter conclusion may be made.

Any bottleneck hypothesis must be checked with one isolated code change and a
fresh clean benchmark using the existing four-step contract.
