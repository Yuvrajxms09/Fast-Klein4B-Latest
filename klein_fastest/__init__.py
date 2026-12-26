"""FLUX.2 Klein 4B — Klein Fastest (~65 ms) full-resolution 4-step eager inference package."""

from __future__ import annotations

from typing import Any

from klein_fastest.buckets import (
    BUCKETS_384P,
    BUCKETS_480P,
    BUCKETS_720P,
    DEFAULT_BUCKET_REGISTRY,
    DEFAULT_BUCKETS,
    DEFAULT_OUTPUT_SPEC,
    TIER_REGISTRIES,
    BucketRegistry,
    DecoupledResolutionPlan,
    ResolutionBucket,
    get_tier_registry,
    prepare_decoupled_for_klein,
    snap_to_stride,
    validate_bucket_pair,
)

__all__ = [
    "BUCKETS_384P",
    "BUCKETS_480P",
    "BUCKETS_720P",
    "BucketRegistry",
    "DEFAULT_BUCKETS",
    "DEFAULT_BUCKET_REGISTRY",
    "DEFAULT_OUTPUT_SPEC",
    "TIER_REGISTRIES",
    "DecoupledResolutionPlan",
    "ResolutionBucket",
    "build_sm120_extensions",
    "get_tier_registry",
    "load_klein_fastest_pipeline",
    "prepare_decoupled_for_klein",
    "prepare_pil_for_klein",
    "run_klein_fastest_edit",
    "snap_to_stride",
    "validate_bucket_pair",
    "warmup_bucket_pairs",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "build_sm120_extensions": ("klein_fastest.pipeline", "build_sm120_extensions"),
    "load_klein_fastest_pipeline": ("klein_fastest.pipeline", "load_klein_fastest_pipeline"),
    "warmup_bucket_pairs": ("klein_fastest.pipeline", "warmup_bucket_pairs"),
    "prepare_pil_for_klein": ("klein_fastest.preprocess", "prepare_pil_for_klein"),
    "run_klein_fastest_edit": ("klein_fastest.step_reuse", "_run_4step_multistep"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
