from __future__ import annotations

import numpy as np


def _box_sum3(a: np.ndarray) -> np.ndarray:
    """Sum over each texel's 3x3 neighbourhood (zero padded); a is (H,W,C)."""
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)))
    h, w = a.shape[:2]
    return sum(p[dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3))


def fill_transparent_rgb(rgba: np.ndarray, dilate_steps: int = 8) -> np.ndarray:
    """(H,W,4) uint8 -> (H,W,3) uint8 with the colour under alpha == 0 taken from nearby opaque colour.

    The RGB under fully transparent texels is arbitrary (black after a DXT1 decode), and the
    upscaler's receptive field would smear it into the visible edge as a dark fringe. Texels
    with alpha > 0 are never changed. Near the edge the fill is an iterative 3x3 dilation; what
    is left (large transparent areas) is pull-push filled from a coarser mean.
    """
    rgb = rgba[..., :3]
    known = rgba[..., 3] > 0
    if known.all() or not known.any():
        return rgb
    col = np.where(known[..., None], rgb, 0).astype(np.float32)
    for _ in range(dilate_steps):
        w = _box_sum3(known[..., None].astype(np.float32))[..., 0]
        fill = ~known & (w > 0)
        if not fill.any():
            break
        avg = _box_sum3(col * known[..., None]) / np.maximum(w, 1)[..., None]
        col = np.where(fill[..., None], avg, col)
        known = known | fill
    if not known.all():  # pull-push: mean pyramid down, then fill the holes back up
        levels = []
        c, k = col * known[..., None], known.astype(np.float32)
        while k.shape[0] > 1 or k.shape[1] > 1:
            levels.append((c, k))
            h, w = k.shape
            c = np.pad(c, ((0, h % 2), (0, w % 2), (0, 0)))
            k = np.pad(k, ((0, h % 2), (0, w % 2)))
            c = c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2, 3).sum(axis=(1, 3))
            k = k.reshape(k.shape[0] // 2, 2, k.shape[1] // 2, 2).sum(axis=(1, 3))
            c = c / np.maximum(k, 1)[..., None]  # mean of known texels
            k = (k > 0).astype(np.float32)
            c = c * k[..., None]
        for fc, fk in reversed(levels):
            h, w = fk.shape
            up = np.repeat(np.repeat(c, 2, axis=0), 2, axis=1)[:h, :w]
            c = np.where((fk > 0)[..., None], fc, up)
        col = c
    return np.where(rgba[..., 3:4] > 0, rgb, np.clip(col + 0.5, 0, 255).astype(np.uint8))
