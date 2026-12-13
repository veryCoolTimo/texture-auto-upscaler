from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image

from texup.codecs.base import TextureItem
from texup.presets import DEFAULT_PRESET, PRESETS


@dataclass
class Route:
    model: str | None
    pre: Callable[[np.ndarray], np.ndarray] | None = None
    post: Callable[[np.ndarray], np.ndarray] | None = None
    # Mixed into the upscale cache key when pre/post change what a model's output means.
    variant: str = ""
    # Resizer for model-less routes (default: resize_classic).
    resize: Callable[[np.ndarray, int], np.ndarray] | None = None


def resize_classic(rgba: np.ndarray, scale: int) -> np.ndarray:
    h, w = rgba.shape[:2]
    img = Image.fromarray(rgba, "RGBA").resize((w * scale, h * scale), Image.LANCZOS)
    return np.asarray(img)


def _resize_f(ch: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(np.ascontiguousarray(ch, dtype=np.float32), "F").resize(size, Image.LANCZOS))


def resize_normal(rgba: np.ndarray, scale: int) -> np.ndarray:
    """Lanczos for normal maps that keeps the source's vector length.

    The source is decoded to vectors in [-1,1] and its per-pixel length is tracked as a separate
    field. Vector channels and length are resized (Lanczos), then every output vector is pointed
    along the resized direction and given the resized length (capped at 1). Game shaders (PS 1.1)
    do not renormalize, and e.g. Pirates! stores flat normals as (127,127,243), length ~0.91.
    Alpha is resized separately: PIL premultiplies RGBA, which would bleed it into the vectors."""
    h, w = rgba.shape[:2]
    size = (w * scale, h * scale)
    v = rgba[..., :3].astype(np.float32) / 127.5 - 1.0
    length = np.linalg.norm(v, axis=-1)
    vr = np.dstack([_resize_f(v[..., i], size) for i in range(3)])
    lr = _resize_f(length, size)
    n = np.linalg.norm(vr, axis=-1, keepdims=True)
    d = np.where(n > 1e-6, vr / np.maximum(n, 1e-6), vr)
    out_v = d * np.clip(lr, 0.0, 1.0)[..., None]
    k = np.maximum(np.linalg.norm(out_v, axis=-1, keepdims=True), 1.0)  # safety: never longer than 1
    out_v = out_v / k
    out = np.empty((size[1], size[0], 4), dtype=np.uint8)
    out[..., :3] = np.clip((out_v + 1.0) * 127.5 + 0.5, 0, 255).astype(np.uint8)
    a = Image.fromarray(np.ascontiguousarray(rgba[..., 3]), "L").resize(size, Image.LANCZOS)
    out[..., 3] = np.asarray(a)
    return out


def mtf_ag_unpack(rgba: np.ndarray) -> np.ndarray:
    """MT Framework DXT5-нормаль: X в A, Y в G -> обычная RG-нормаль."""
    out = np.zeros_like(rgba)
    out[..., 0] = rgba[..., 3]
    out[..., 1] = rgba[..., 1]
    out[..., 2] = 0
    out[..., 3] = 255
    return out


def mtf_ag_pack(rgba: np.ndarray) -> np.ndarray:
    """Обратно в DXT5nm: X -> A, Y -> G; R и B константные 255 (как в оригиналах RE5)."""
    out = np.empty_like(rgba)
    out[..., 0] = 255
    out[..., 1] = rgba[..., 1]
    out[..., 2] = 255
    out[..., 3] = rgba[..., 0]
    return out


def route_for(klass: str, item: TextureItem, preset: str = DEFAULT_PRESET) -> Route:
    if klass == "normal":
        if item.meta.get("tex") and item.meta.get("format") == "DXT5":
            return Route("normal-rg0-bc1", pre=mtf_ag_unpack, post=mtf_ag_pack)
        # Plain resize, not the AI model: 4x-Normal-RG0-BC1 only works with Z (blue) zeroed on input,
        # and even then it is far less faithful than Lanczos on real (DXT1) normal maps.
        return Route(None, variant="lanczos-nlen", resize=resize_normal)
    if klass == "font":
        return Route(None)
    if klass == "skip":
        return Route(None)
    # diffuse, material, ui
    mapping = PRESETS[preset]
    return Route(mapping[klass])
