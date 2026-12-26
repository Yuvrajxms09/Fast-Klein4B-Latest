"""Decoupled aspect-ratio resolution bucketing for FLUX.2 Klein 4B (~65 ms).

FLUX.2 Klein uses 4D RoPE with separate sequence planes for target output latents
(plane t=0) and reference image latents (plane t=10). Because the two token grids
are concatenated along the sequence dimension rather than channel-wise, the
reference image and output canvas do NOT need to share the same resolution or
aspect ratio.

This module is pure Python stdlib at import time (PIL/PyTorch are imported lazily
only inside ``prepare_decoupled_for_klein``), so API gateways and lightweight CPU
services can validate and plan buckets without loading PyTorch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Literal

if TYPE_CHECKING:
    from PIL import Image
    from klein_fastest.preprocess import UpscaleMethod

LATENT_STRIDE = 16
TARGET_BUCKET_AREA = 576 * 384  # 221,184 px (864 latent tokens, 384p tier)
DEFAULT_OUTPUT_SPEC = "576x384"
DEFAULT_MAX_SEQUENCE_LENGTH = 256
SM120_NVFP4_MAX_ROWS = 8192

RefFitMode = Literal["cover", "stretch"]
ResolutionTier = Literal["384p", "480p", "720p"]


def snap_to_stride(value: int, stride: int = LATENT_STRIDE) -> int:
    """Snap a positive pixel dimension to the nearest positive multiple of ``stride``."""
    if value <= 0:
        raise ValueError(f"Dimension must be positive, got {value}")
    return max(stride, round(value / stride) * stride)


@dataclass(frozen=True)
class ResolutionBucket:
    """Single FLUX.2 Klein resolution bucket (both dimensions divisible by 16)."""

    name: str
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"Bucket {self.name!r} dimensions must be positive, got {self.width}x{self.height}"
            )
        if self.width % LATENT_STRIDE != 0 or self.height % LATENT_STRIDE != 0:
            raise ValueError(
                f"Bucket {self.name!r} dimensions must be multiples of {LATENT_STRIDE}, "
                f"got {self.width}x{self.height}"
            )

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def latent_width(self) -> int:
        return self.width // LATENT_STRIDE

    @property
    def latent_height(self) -> int:
        return self.height // LATENT_STRIDE

    @property
    def num_tokens(self) -> int:
        return self.latent_width * self.latent_height

    @property
    def size(self) -> tuple[int, int]:
        """Return (width, height) in PIL order."""
        return (self.width, self.height)

    @property
    def hw(self) -> tuple[int, int]:
        """Return (height, width) in PyTorch tensor order."""
        return (self.height, self.width)


# 9 popular production aspect ratios per resolution tier (all divisible by 16):
# - 384p (~221k px, 841-864 tok): ~65 ms eager (default real-time tier)
# - 480p (~346k px, 1344-1372 tok): ~96 ms matched, ~80 ms with 384p ref (1.20x)
# - 720p (~783k px, 3025-3108 tok): ~219 ms matched, ~152 ms with 480p ref (1.43x), ~135 ms with 384p ref (1.62x)
BUCKETS_384P: tuple[ResolutionBucket, ...] = (
    ResolutionBucket("16:9", 624, 352),  # ar=1.773, 858 tokens (widescreen / YouTube / TV)
    ResolutionBucket("3:2", 576, 384),   # ar=1.500, 864 tokens (DSLR landscape / Klein baseline)
    ResolutionBucket("4:3", 544, 400),   # ar=1.360, 850 tokens (classic photo / tablet landscape)
    ResolutionBucket("5:4", 528, 416),   # ar=1.269, 858 tokens (photo print / landscape post)
    ResolutionBucket("1:1", 464, 464),   # ar=1.000, 841 tokens (square / 1024x1024 / avatar)
    ResolutionBucket("4:5", 416, 528),   # ar=0.788, 858 tokens (Instagram portrait / full-body)
    ResolutionBucket("3:4", 400, 544),   # ar=0.735, 850 tokens (classic portrait / tablet)
    ResolutionBucket("2:3", 384, 576),   # ar=0.667, 864 tokens (DSLR portrait / poster)
    ResolutionBucket("9:16", 352, 624),  # ar=0.564, 858 tokens (vertical mobile / Reels / Shorts)
)

BUCKETS_480P: tuple[ResolutionBucket, ...] = (
    ResolutionBucket("16:9", 784, 448),  # ar=1.750, 1372 tokens
    ResolutionBucket("3:2", 720, 480),   # ar=1.500, 1350 tokens
    ResolutionBucket("4:3", 672, 512),   # ar=1.313, 1344 tokens
    ResolutionBucket("5:4", 656, 528),   # ar=1.242, 1353 tokens
    ResolutionBucket("1:1", 592, 592),   # ar=1.000, 1369 tokens
    ResolutionBucket("4:5", 528, 656),   # ar=0.805, 1353 tokens
    ResolutionBucket("3:4", 512, 672),   # ar=0.762, 1344 tokens
    ResolutionBucket("2:3", 480, 720),   # ar=0.667, 1350 tokens
    ResolutionBucket("9:16", 448, 784),  # ar=0.571, 1372 tokens
)

BUCKETS_720P: tuple[ResolutionBucket, ...] = (
    ResolutionBucket("16:9", 1184, 672),  # ar=1.762, 3108 tokens
    ResolutionBucket("3:2", 1088, 720),   # ar=1.511, 3060 tokens
    ResolutionBucket("4:3", 1024, 768),   # ar=1.333, 3072 tokens
    ResolutionBucket("5:4", 992, 784),    # ar=1.265, 3038 tokens
    ResolutionBucket("1:1", 880, 880),    # ar=1.000, 3025 tokens
    ResolutionBucket("4:5", 784, 992),    # ar=0.790, 3038 tokens
    ResolutionBucket("3:4", 768, 1024),   # ar=0.750, 3072 tokens
    ResolutionBucket("2:3", 720, 1088),   # ar=0.662, 3060 tokens
    ResolutionBucket("9:16", 672, 1184),  # ar=0.568, 3108 tokens
)

DEFAULT_BUCKETS: tuple[ResolutionBucket, ...] = BUCKETS_384P


def validate_bucket_pair(
    ref_bucket: ResolutionBucket,
    out_bucket: ResolutionBucket,
    *,
    text_seq_len: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    max_rows: int = SM120_NVFP4_MAX_ROWS,
) -> int:
    """Validate that ``text_seq_len + out_tokens + ref_tokens <= max_rows`` and return total rows."""
    total_rows = int(text_seq_len) + out_bucket.num_tokens + ref_bucket.num_tokens
    if total_rows > max_rows:
        raise ValueError(
            f"Combined sequence length {total_rows} "
            f"(text={text_seq_len} + out={out_bucket.num_tokens} [{out_bucket.width}x{out_bucket.height}] "
            f"+ ref={ref_bucket.num_tokens} [{ref_bucket.width}x{ref_bucket.height}]) "
            f"exceeds SM120 NVFP4 max_rows={max_rows}."
        )
    return total_rows


@dataclass(frozen=True)
class DecoupledResolutionPlan:
    """Resolved preprocessing and generation plan for one request."""

    orig_width: int
    orig_height: int
    ref_bucket: ResolutionBucket
    out_bucket: ResolutionBucket
    ref_pil: Image.Image
    ref_fit: RefFitMode
    aspect_delta_pct: float

    @property
    def ref_tokens(self) -> int:
        return self.ref_bucket.num_tokens

    @property
    def out_tokens(self) -> int:
        return self.out_bucket.num_tokens

    @property
    def total_image_tokens(self) -> int:
        return self.ref_bucket.num_tokens + self.out_bucket.num_tokens

    @property
    def layout_tag(self) -> tuple[int, int, int, int]:
        """(gh_out, gw_out, gh_ref, gw_ref) spatial layout signature."""
        return (
            self.out_bucket.latent_height,
            self.out_bucket.latent_width,
            self.ref_bucket.latent_height,
            self.ref_bucket.latent_width,
        )

    def to_trace_dict(self) -> dict[str, object]:
        return {
            "orig_size": f"{self.orig_width}x{self.orig_height}",
            "ref_bucket": self.ref_bucket.name,
            "ref_size": f"{self.ref_bucket.width}x{self.ref_bucket.height}",
            "out_bucket": self.out_bucket.name,
            "out_size": f"{self.out_bucket.width}x{self.out_bucket.height}",
            "ref_fit": self.ref_fit,
            "aspect_delta_pct": round(self.aspect_delta_pct, 2),
            "ref_tokens": self.ref_tokens,
            "out_tokens": self.out_tokens,
            "total_image_tokens": self.total_image_tokens,
            "layout_tag": list(self.layout_tag),
        }


class BucketRegistry:
    """Extensible registry of FLUX.2 Klein resolution buckets.

    Adding a custom bucket at runtime:
        registry = DEFAULT_BUCKET_REGISTRY.copy()
        registry.register("21:9", 672, 288)
    """

    def __init__(self, buckets: Iterable[ResolutionBucket] = DEFAULT_BUCKETS) -> None:
        self._buckets: dict[str, ResolutionBucket] = {}
        for b in buckets:
            self.add(b)

    def copy(self) -> BucketRegistry:
        return BucketRegistry(self._buckets.values())

    def add(self, bucket: ResolutionBucket, *, overwrite: bool = False) -> ResolutionBucket:
        if not overwrite and bucket.name in self._buckets:
            raise ValueError(
                f"Bucket {bucket.name!r} is already registered (pass overwrite=True to replace)"
            )
        self._buckets[bucket.name] = bucket
        return bucket

    def register(
        self,
        name: str,
        width: int,
        height: int,
        *,
        overwrite: bool = False,
    ) -> ResolutionBucket:
        """Register a new resolution bucket by name and (width, height)."""
        return self.add(ResolutionBucket(name=name, width=width, height=height), overwrite=overwrite)

    @property
    def buckets(self) -> tuple[ResolutionBucket, ...]:
        return tuple(self._buckets.values())

    def names(self) -> tuple[str, ...]:
        return tuple(self._buckets.keys())

    def get(self, name: str) -> ResolutionBucket:
        if name not in self._buckets:
            available = ", ".join(self._buckets.keys())
            raise KeyError(f"Unknown bucket {name!r}. Available buckets: {available}")
        return self._buckets[name]

    def match_aspect_ratio(self, width: int, height: int) -> ResolutionBucket:
        """Select the bucket minimizing |log(src_ar / bucket_ar)| (scale-invariant)."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Image dimensions must be positive, got {width}x{height}")
        if not self._buckets:
            raise RuntimeError("BucketRegistry is empty")
        src_ar = width / height
        return min(
            self._buckets.values(),
            key=lambda b: (abs(math.log(src_ar / b.aspect_ratio)), abs(b.area - TARGET_BUCKET_AREA)),
        )

    def resolve_output(
        self,
        output_spec: str | tuple[int, int] | ResolutionBucket | None,
        *,
        ref_bucket: ResolutionBucket,
    ) -> ResolutionBucket:
        """Resolve an output specification into a concrete ResolutionBucket.

        Supported ``output_spec`` values:
        - ``None`` or ``"match_input"``: use ``ref_bucket`` (in-place native-aspect edit).
        - ``ResolutionBucket``: used directly.
        - Registered bucket name (e.g. ``"3:2"``, ``"1:1"``, ``"16:9"``).
        - ``"WxH"`` string (e.g. ``"576x384"``) or ``(width, height)`` tuple:
          matched to an existing bucket if exact, otherwise snapped to nearest multiple of 16.
        """
        if output_spec is None or output_spec == "match_input":
            return ref_bucket
        if isinstance(output_spec, ResolutionBucket):
            return output_spec
        if isinstance(output_spec, str):
            spec = output_spec.strip()
            if spec in self._buckets:
                return self._buckets[spec]
            if "x" in spec.lower():
                parts = spec.lower().split("x")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    return self._from_wh(int(parts[0]), int(parts[1]))
            raise KeyError(
                f"Unknown output_spec {output_spec!r}. Use 'match_input', a registered bucket "
                f"({', '.join(self._buckets.keys())}), or 'WxH' (e.g. '576x384')."
            )
        if isinstance(output_spec, tuple) and len(output_spec) == 2:
            return self._from_wh(int(output_spec[0]), int(output_spec[1]))
        raise TypeError(f"Unsupported output_spec: {output_spec!r}")

    def _from_wh(self, width: int, height: int) -> ResolutionBucket:
        snapped_w = snap_to_stride(width)
        snapped_h = snap_to_stride(height)
        for b in self._buckets.values():
            if b.width == snapped_w and b.height == snapped_h:
                return b
        return ResolutionBucket(name=f"custom_{snapped_w}x{snapped_h}", width=snapped_w, height=snapped_h)


DEFAULT_BUCKET_REGISTRY = BucketRegistry(BUCKETS_384P)
TIER_REGISTRIES: dict[str, BucketRegistry] = {
    "384p": DEFAULT_BUCKET_REGISTRY,
    "480p": BucketRegistry(BUCKETS_480P),
    "720p": BucketRegistry(BUCKETS_720P),
}


def get_tier_registry(tier: str) -> BucketRegistry:
    """Return the BucketRegistry for a named resolution tier ('384p', '480p', '720p')."""
    if tier not in TIER_REGISTRIES:
        available = ", ".join(TIER_REGISTRIES.keys())
        raise KeyError(f"Unknown resolution tier {tier!r}. Available tiers: {available}")
    return TIER_REGISTRIES[tier]


def prepare_decoupled_for_klein(
    image: str | Path | Image.Image,
    *,
    output_spec: str | tuple[int, int] | ResolutionBucket | None = DEFAULT_OUTPUT_SPEC,
    registry: BucketRegistry | None = None,
    ref_tier: str | None = None,
    output_tier: str | None = None,
    ref_fit: RefFitMode = "cover",
    upscale_method: UpscaleMethod = "lanczos",
    max_rows: int = SM120_NVFP4_MAX_ROWS,
) -> DecoupledResolutionPlan:
    """Prepare any arbitrary-resolution image using decoupled aspect-ratio & tier bucketing.

    1. Loads with exact ComfyUI EXIF orientation & RGB conversion.
    2. Matches the reference image to its closest aspect-ratio bucket in ``ref_registry``
       (defaulting to ``384p``; pass ``ref_tier="480p"`` or ``"384p"`` to decouple reference
       resolution from a higher ``output_tier`` such as ``"720p"`` for 1.43x-1.62x speedup).
    3. Independently resolves and validates the requested output bucket from ``out_registry``
       — defaults to ``"576x384"`` (3:2); pass ``"match_input"`` to preserve the input's
       native aspect ratio at ``output_tier``, a named bucket (``"1:1"``, ``"16:9"``),
       or an explicit ``(W, H)``.
    """
    from klein_fastest.preprocess import (
        common_upscale_comfy,
        load_image_comfy,
        tensor_to_pil_comfy,
    )

    ref_registry = get_tier_registry(ref_tier) if ref_tier is not None else (registry or DEFAULT_BUCKET_REGISTRY)
    out_registry = get_tier_registry(output_tier) if output_tier is not None else (registry or ref_registry)

    tensor = load_image_comfy(image)  # [1, H, W, 3] float32 [0, 1]
    orig_h = int(tensor.shape[1])
    orig_w = int(tensor.shape[2])

    ref_bucket = ref_registry.match_aspect_ratio(orig_w, orig_h)
    if output_spec is None or output_spec == "match_input":
        out_bucket = out_registry.match_aspect_ratio(orig_w, orig_h)
    else:
        out_bucket = out_registry.resolve_output(output_spec, ref_bucket=ref_bucket)
    validate_bucket_pair(ref_bucket, out_bucket, max_rows=max_rows)

    crop_mode = "center" if ref_fit == "cover" else "disabled"
    samples = tensor.movedim(-1, 1)  # [1, 3, H, W]
    scaled = common_upscale_comfy(
        samples,
        width=ref_bucket.width,
        height=ref_bucket.height,
        upscale_method=upscale_method,
        crop=crop_mode,
    ).movedim(1, -1)
    ref_pil = tensor_to_pil_comfy(scaled)

    src_ar = orig_w / orig_h
    aspect_delta_pct = abs(src_ar - ref_bucket.aspect_ratio) / src_ar * 100.0
    return DecoupledResolutionPlan(
        orig_width=orig_w,
        orig_height=orig_h,
        ref_bucket=ref_bucket,
        out_bucket=out_bucket,
        ref_pil=ref_pil,
        ref_fit=ref_fit,
        aspect_delta_pct=aspect_delta_pct,
    )
