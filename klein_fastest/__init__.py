"""FLUX.2 Klein 4B — Klein Fastest (~65 ms) full-resolution 4-step eager inference package."""

from klein_fastest.buckets import (
    DEFAULT_BUCKET_REGISTRY,
    DEFAULT_BUCKETS,
    BucketRegistry,
    DecoupledResolutionPlan,
    ResolutionBucket,
    prepare_decoupled_for_klein,
)
from klein_fastest.pipeline import build_sm120_extensions, load_klein_fastest_pipeline
from klein_fastest.preprocess import prepare_pil_for_klein
from klein_fastest.step_reuse import _run_4step_multistep as run_klein_fastest_edit

__all__ = [
    "BucketRegistry",
    "DEFAULT_BUCKETS",
    "DEFAULT_BUCKET_REGISTRY",
    "DecoupledResolutionPlan",
    "ResolutionBucket",
    "build_sm120_extensions",
    "load_klein_fastest_pipeline",
    "prepare_decoupled_for_klein",
    "prepare_pil_for_klein",
    "run_klein_fastest_edit",
]
