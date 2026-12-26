# Completed Flux clean profiling capture

This is the artifact and execution record for the corrected compiled profiling
pass submitted on 2026-12-24 UTC. It records what ran and where the evidence is
stored; profiler interpretation is intentionally deferred to a later session.
The captured elapsed times are not clean latency measurements because both
profilers add substantial overhead.

## Workload contract

- Model: FLUX.2 Klein 4B distilled, Flux clean image-to-image path.
- GPU: Modal `RTX-PRO-6000`.
- Output: 576x384 (`resolution: [384, 576]` in the manifest).
- Low-resolution stage: 288x192 (`low_resolution: [192, 288]`).
- Denoising: exactly four forwards: three low-resolution and one full-resolution.
- Prompt: `make the blue car black`.
- Input: `blue_car_resize.jpeg`.
- Seed: `0`.
- Guidance scale: `1.0`.
- Runtime: `cutlass-final`, runtime NVFP4 transformer, native attention, and
  TAEF2.
- Compilation: enabled with `max-autotune`; five compile/autotuning warmups
  were recorded before one captured request.
- Profiler source revision recorded by the manifests:
  `6fcbbd6a53d5b9c98bc8534d12d4240a70fd7ee9`.

The DCT transition is recorded as `sglang_dct_rewind`. The SelfLift transition
is recorded as `selflift_zero` with the `taef2_approximation` VAE contract. It
is not a claim of native-VAE SelfLift parity.

## Corrected capture Apps

| method | profiler | Modal App | final state |
| --- | --- | --- | --- |
| DCT rewind + TAEF2 | PyTorch Profiler | `ap-g7nnAmfMBlyHYrYinZesSz` | stopped; complete |
| SelfLift-zero + TAEF2 | PyTorch Profiler | `ap-RGRtQwuRYrM5LkSNKOcXaO` | stopped; complete |
| DCT rewind + TAEF2 | Nsight Systems | `ap-vb8OhkPwCv4urPHsaygRCX` | stopped; complete |
| SelfLift-zero + TAEF2 | Nsight Systems | `ap-ExhcEmgjmG5xSG8tc3nCi4` | stopped; complete |

All four manifests report `status: complete`. No corrected capture App is
still running.

## Remote Volume artifact directories

The artifacts are on Modal Volume `flux2-klein-4b-diffusers-assets` under
`profiling/flux_clean_progressive/`:

| method / profiler | remote directory |
| --- | --- |
| DCT / PyTorch | `20261224T205922Z_compiled_progressive_cutlass_final_taef2_dct_rewind_pytorch` |
| SelfLift / PyTorch | `20261224T205921Z_compiled_progressive_cutlass_final_taef2_selflift_zero_pytorch` |
| DCT / Nsight Systems | `20261224T210629Z_compiled_progressive_cutlass_final_taef2_dct_rewind_nsys` |
| SelfLift / Nsight Systems | `20261224T210627Z_compiled_progressive_cutlass_final_taef2_selflift_zero_nsys` |

Each directory contains its `manifest.json`, `request_result.json`, generated
`output.png`, and profiler-specific logs/reports. The compile caches used by
the captures are under:

```text
/mnt/flux2-klein-4b-assets/compiled_caches/flux_clean_progressive/
  cutlass-final/{dct_rewind,selflift_zero}/{pytorch,nsys}/
```

## Artifact inventory

The sizes below are the sizes recorded in the remote manifests.

### PyTorch Profiler

| method | Chrome trace | operator summary | output | request result |
| --- | ---: | ---: | ---: | ---: |
| DCT rewind | 1,175,848,692 bytes | 21,397 bytes | 489,097 bytes | 80,642 bytes |
| SelfLift-zero | 1,339,019,677 bytes | 21,397 bytes | 465,904 bytes | 81,000 bytes |

Both traces contain CPU and CUDA activities with `record_shapes: true`,
`profile_memory: true`, and `with_stack: false`. The DCT capture reports
374,820.35 ms wall time including profiler overhead; SelfLift reports
419,285.90 ms including profiler overhead. Those values must not be compared
with the clean benchmark.

Key trace hashes:

```text
DCT pytorch_trace.json:
eac1679fd8a524fd76dfb271df007a064c78f5c567ef6a07bcade5099d4b5547

SelfLift pytorch_trace.json:
a398b4042b411537a753adc2207a2cf73e117e671ebdd43da09a8cf1a17f918e
```

### Nsight Systems

Both captures used NVIDIA Nsight Systems
`2026.5.1.161-265138896106v0`, passed the tiny-CUDA smoke preflight, returned
capture exit code `0`, and returned export exit code `0`.

| method | `.nsys-rep` | exported `.sqlite` | profile log | probe report |
| --- | ---: | ---: | ---: | ---: |
| DCT rewind | 41,976,161 bytes | 103,493,632 bytes | 42,425 bytes | 62,247 bytes |
| SelfLift-zero | 45,088,148 bytes | 111,038,464 bytes | 56,373 bytes | 62,328 bytes |

Key report hashes:

```text
DCT flux_clean_progressive.nsys-rep:
2b27aec8e6aaa41b244f45b2f141411013ae7326a6f623e6349f95a749f707db

SelfLift flux_clean_progressive.nsys-rep:
18455d5a4c9995df6a3fe48312196901445311b439d57cd5ecbdce31e02bd269
```

## Failure and repair history

The following failures are preserved as historical context; they are not
being treated as successful profiler evidence.

1. The first submitted profiler module failed during Modal import with
   `ModuleNotFoundError: No module named 'progressive_resolution_benchmark'`.
   The submitted `/root/progressive_profile.py` did not add the shared
   `/root/klein4B` source directory before importing the production benchmark.
   The App was stopped before model load or compilation.
2. The first Nsight Systems image used the CUDA repository's default
   `2025.3.2` package. It produced a zero-byte report during timestamp
   conversion (`ConvertGpuTicksToSyncNs`). That report is rejected.
3. The corrected image pins NVIDIA Nsight Systems
   `2026.5.1.161-265138896106v0` and sets
   `CuptiUseRawGpuTimestamps=false`. Its smoke preflight produced a non-empty
   report, after which both corrected Nsight captures completed successfully.

## Local download

The complete four remote directories were downloaded without adding them to
Git. The local destination is:

```text
/Users/yuvraj/Downloads/flux_clean_progressive_profiler_20261224/
├── pytorch/dct_rewind/
├── pytorch/selflift_zero/
├── nsys/dct_rewind/
└── nsys/selflift_zero/
```

The downloaded directories retain the remote `manifest.json`, raw profiler
files, logs, exported SQLite reports, request metadata, and generated images.
This repository intentionally keeps those large traces and profiler databases
out of Git; the Modal Volume and the local Downloads copy are the artifact
stores.

## Deferred work

Do not infer a bottleneck, speedup, quality conclusion, or profiler-to-profiler
timing comparison from this record alone. The next session should open the
PyTorch traces and Nsight Systems reports, starting with stage ranges and the
operator/timeline evidence, while retaining the clean benchmark as the latency
boundary.
