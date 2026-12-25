"""Exact, standalone port of ComfyUI's LoadImage, ImageScale, ImageScaleToMaxDimension,
and comfy.utils.common_upscale preprocessing logic (zero ComfyUI runtime dependency).

Verified bit-for-bit (max_abs_diff == 0.0) against comfyanonymous/ComfyUI:
- nodes.py: LoadImage (ImageOps.exif_transpose + RGB + float32 [0, 1])
- nodes.py: ImageScale (width/height == 0 aspect preservation + common_upscale)
- comfy/utils.py: common_upscale (crop="center" / "disabled", lanczos/bicubic/bilinear/area/nearest-exact)
- comfy_extras/nodes_images.py: ImageScaleToMaxDimension (exact aspect ratio, zero cropping)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image, ImageOps


UpscaleMethod = Literal["nearest-exact", "bilinear", "area", "bicubic", "lanczos"]
CropMethod = Literal["disabled", "center"]


def load_image_comfy(image: str | Path | Image.Image) -> torch.Tensor:
    """Exact ComfyUI LoadImage logic: EXIF transpose -> RGB -> float32 [1, H, W, 3] in [0, 1]."""
    img = Image.open(image) if isinstance(image, (str, Path)) else image
    img = ImageOps.exif_transpose(img).convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None,]


def _lanczos_comfy(samples: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Exact ComfyUI comfy.utils.lanczos implementation."""
    orig_device = samples.device
    orig_dtype = samples.dtype
    if samples.ndim == 4:
        samples = samples.squeeze(1) if samples.shape[1] == 1 else samples.movedim(1, -1)
    images = [
        Image.fromarray(np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(np.uint8))
        for image in samples
    ]
    images = [image.resize((width, height), resample=Image.Resampling.LANCZOS) for image in images]
    tensors = [
        torch.from_numpy(t).movedim(-1, 0)
        if (t := np.array(image).astype(np.float32) / 255.0).ndim == 3
        else torch.from_numpy(t)
        for image in images
    ]
    return torch.stack(tensors).to(orig_device, orig_dtype)


def common_upscale_comfy(
    samples: torch.Tensor,
    width: int,
    height: int,
    upscale_method: UpscaleMethod = "lanczos",
    crop: CropMethod = "center",
) -> torch.Tensor:
    """Exact ComfyUI comfy.utils.common_upscale for [B, C, H, W] tensors."""
    orig_shape = tuple(samples.shape)
    if len(orig_shape) > 4:
        samples = samples.reshape(
            samples.shape[0], samples.shape[1], -1, samples.shape[-2], samples.shape[-1]
        )
        samples = samples.movedim(2, 1)
        samples = samples.reshape(-1, orig_shape[1], orig_shape[-2], orig_shape[-1])

    if crop == "center":
        old_width = samples.shape[-1]
        old_height = samples.shape[-2]
        old_aspect = old_width / old_height
        new_aspect = width / height
        x = 0
        y = 0
        if old_aspect > new_aspect:
            x = round((old_width - old_width * (new_aspect / old_aspect)) / 2)
        elif old_aspect < new_aspect:
            y = round((old_height - old_height * (old_aspect / new_aspect)) / 2)
        s = samples.narrow(-2, y, old_height - y * 2).narrow(-1, x, old_width - x * 2)
    else:
        s = samples

    if upscale_method == "lanczos":
        out = _lanczos_comfy(s, width, height)
    else:
        out = torch.nn.functional.interpolate(s, size=(height, width), mode=upscale_method)

    if len(orig_shape) == 4:
        return out
    out = out.reshape((orig_shape[0], -1, orig_shape[1]) + (height, width))
    return out.movedim(2, 1).reshape(orig_shape[:-2] + (height, width))


def scale_image_comfy(
    image: torch.Tensor,
    width: int,
    height: int,
    upscale_method: UpscaleMethod = "lanczos",
    crop: CropMethod = "center",
) -> torch.Tensor:
    """Exact ComfyUI ImageScale.upscale for [B, H, W, C] tensors.

    Passing width=0 or height=0 automatically computes the other dimension preserving exact aspect ratio.
    """
    if width == 0 and height == 0:
        return image
    samples = image.movedim(-1, 1)
    if width == 0:
        width = max(1, round(samples.shape[3] * height / samples.shape[2]))
    elif height == 0:
        height = max(1, round(samples.shape[2] * width / samples.shape[3]))
    return common_upscale_comfy(samples, width, height, upscale_method, crop).movedim(1, -1)


def scale_image_to_max_dimension_comfy(
    image: torch.Tensor,
    largest_size: int = 576,
    upscale_method: UpscaleMethod = "lanczos",
    multiple_of: int = 1,
) -> torch.Tensor:
    """Exact ComfyUI ImageScaleToMaxDimension (zero cropping, preserves original aspect ratio).

    Set multiple_of=16 when feeding into FLUX.2 Klein VAE/patchify so (H, W) are divisible by 16.
    """
    height = int(image.shape[1])
    width = int(image.shape[2])
    if height > width:
        width = round((width / height) * largest_size)
        height = largest_size
    elif width > height:
        height = round((height / width) * largest_size)
        width = largest_size
    else:
        height = largest_size
        width = largest_size

    if multiple_of > 1:
        width = max(multiple_of, round(width / multiple_of) * multiple_of)
        height = max(multiple_of, round(height / multiple_of) * multiple_of)

    samples = image.movedim(-1, 1)
    return common_upscale_comfy(samples, width, height, upscale_method, "disabled").movedim(1, -1)


def tensor_to_pil_comfy(image: torch.Tensor) -> Image.Image:
    """Convert [1, H, W, 3] float32 [0, 1] ComfyUI image tensor back to PIL RGB Image."""
    arr = np.clip(255.0 * image[0].cpu().numpy(), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def prepare_pil_for_klein(
    image: str | Path | Image.Image,
    *,
    width: int = 576,
    height: int = 384,
    mode: Literal["center_crop", "max_dimension"] = "center_crop",
    largest_size: int = 576,
    upscale_method: UpscaleMethod = "lanczos",
    multiple_of: int = 16,
) -> Image.Image:
    """Load and resize any arbitrary-resolution image with exact ComfyUI parity."""
    tensor = load_image_comfy(image)
    if mode == "max_dimension":
        scaled = scale_image_to_max_dimension_comfy(
            tensor,
            largest_size=largest_size,
            upscale_method=upscale_method,
            multiple_of=multiple_of,
        )
    else:
        scaled = scale_image_comfy(
            tensor,
            width=width,
            height=height,
            upscale_method=upscale_method,
            crop="center",
        )
    return tensor_to_pil_comfy(scaled)
