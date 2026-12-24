# Klein 4B latency milestones for sharing

## Four-point result

The shareable chart contains only four measurements, all from the **same Modal RTX PRO 6000**: BF16/default, reduced unused text/VAE work, NVFP4 plus compilation, and direct NVFP4 dispatch. It ends at **108.55 ms** median (shown rounded to **108.6 ms**). The baseline is **294.41 ms**, so this path is **2.71× faster** at 576×384 and four steps.

| Milestone | Median | Speedup vs baseline |
|---|---:|---:|
| BF16/default baseline | 294.41 ms | 1.00× |
| Text encoder trim + TAEF2 VAE | 258.53 ms | 1.14× |
| NVFP4 quantization + torch.compile | 115.36 ms | 2.55× |
| Reducing dispatch overhead | 108.55 ms | 2.71× |

The ratios in the chart and CSV are **cumulative versus BF16 baseline**. They do not attribute the difference between adjacent displayed checkpoints to one isolated change. The NVFP4 eager control and later experiments are intentionally excluded from this shareable view.

## Measurement setup

All displayed measurements use 576×384 output, four denoising steps, Modal RTX PRO 6000, 20 unique prompts per run, native attention, PIL output, cache disabled, internal profiler validation disabled, and Nsight capture disabled. The metric is end-to-end wall time, including prompt encoding, input VAE encoding, denoising, VAE decoding and PIL output. Median, mean and p95 are retained in the CSV.

## Quality limit

These figures establish latency only. The benchmark does not include an image-quality review. A three-prompt NVFP4 Qwen text-embedding spot-check recorded minimum cosine **0.8056** against BF16, so do not claim image-quality parity based on these timings.

The omitted benchmark ladder and raw eight-checkpoint sample/config record are preserved in `benchmark_results/internal_audit/` for internal reference. They are not part of the four-point graphic.
