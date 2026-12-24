# Vendored dependency provenance

These source trees are snapshots of the checkouts used by the Modal image
builder for the recorded 108.6 ms run. Git metadata is omitted from the
vendored directories, but the source revisions are recorded here and in
`benchmark_config_108ms.json`.

| Directory | Source | Revision | State |
| --- | --- | --- | --- |
| `diffusers` | `https://github.com/Yuvrajxms09/diffusers.git` | `0ea0138bef25e5f9a0a3b3e85601494d9c678bae` | `version2-flux2-speedups` |
| `ao` | `https://github.com/pytorch/ao.git` | `5f2baf9d575cf732362594c998c399902942531f` | detached clean checkout |
| `Model-Optimizer` | `https://github.com/NVIDIA/Model-Optimizer.git` | `1318c296fca258880834d159c98bc01ff45f1776` | `main` |

The Diffusers snapshot is the project-specific fork used by the benchmark. It
contains the Flux.2 runtime speedups required by the path. TorchAO and Model
Optimizer had no uncommitted local changes in the source checkouts when this
bundle was created.
