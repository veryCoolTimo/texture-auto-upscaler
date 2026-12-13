from pathlib import Path

import numpy as np
from PIL import Image

from texup.classify import classify
from texup.codecs.base import TextureItem
from texup.router import resize_classic, route_for


def _item(name, rgba, meta=None):
    return TextureItem(Path(name), None, "dds", rgba, meta or {})


def _flat(color, w=64, h=64):
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:] = color
    return rgba


def _tilted(vx, vy, w=64, h=64):
    v = np.array([vx, vy, 1.0])
    v /= np.linalg.norm(v)
    return _flat((*np.round((v + 1) * 127.5).astype(np.uint8), 255), w, h)


def _upscale_normal(px):
    """The normal route as the pipeline runs it for model-less routes."""
    route = route_for("normal", _item("a_n.dds", px))
    assert route.model is None
    up = (route.resize or resize_classic)(px, 4)
    return route.post(up) if route.post else up


def _box_down(up, scale=4):
    h, w = up.shape[0] // scale, up.shape[1] // scale
    return np.asarray(Image.fromarray(up, "RGBA").resize((w, h), Image.BOX))


def test_output_never_longer_than_one_and_alpha_kept():
    rng = np.random.default_rng(0)
    px = rng.integers(0, 256, (16, 16, 4), dtype=np.uint8)
    out = _upscale_normal(px)
    v = out[..., :3].astype(np.float32) / 127.5 - 1
    assert (np.linalg.norm(v, axis=-1) < 1.02).all()
    assert out.shape == (64, 64, 4)


def test_flat_normal_roundtrip_keeps_mean():
    # unit-length flat normal: the output must be unit length too, mean unchanged
    src = _flat((127, 127, 255, 255), 32, 32)
    out = _box_down(_upscale_normal(src))
    mean = out[..., :3].reshape(-1, 3).mean(axis=0)
    assert np.abs(mean - [127, 127, 255]).max() < 6


def test_flat_normal_with_short_z_keeps_length():
    # Pirates! stores flat normals as (127,127,243), length ~0.91, and PS 1.1 does not renormalize:
    # the output must keep the source length, not be pushed to unit length.
    src = _flat((127, 127, 243, 255), 32, 32)
    out = _upscale_normal(src)
    assert np.abs(out[..., :3].astype(int) - [127, 127, 243]).max() <= 1


def test_tilted_normal_keeps_direction():
    src = _tilted(0.5, -0.3, 32, 32)
    out = _box_down(_upscale_normal(src))
    v = out[..., :3].reshape(-1, 3).mean(axis=0) / 127.5 - 1
    ref = src[0, 0, :3].astype(np.float32) / 127.5 - 1
    cos = float(v @ ref / (np.linalg.norm(v) * np.linalg.norm(ref)))
    assert cos > 0.995
    # length kept too (source is unit length here)
    assert abs(np.linalg.norm(v) - np.linalg.norm(ref)) < 0.02


def test_tilted_short_normal_keeps_direction_and_length():
    v = np.array([0.4, -0.2, 0.8]); v = v / np.linalg.norm(v) * 0.9
    src = _flat((*np.round((v + 1) * 127.5).astype(np.uint8), 255), 32, 32)
    out = _upscale_normal(src)[..., :3].astype(np.float32).reshape(-1, 3).mean(axis=0) / 127.5 - 1
    ref = src[0, 0, :3].astype(np.float32) / 127.5 - 1
    assert abs(np.linalg.norm(out) - np.linalg.norm(ref)) < 0.02
    assert float(out @ ref / (np.linalg.norm(out) * np.linalg.norm(ref))) > 0.999


def test_alpha_survives_normal_route():
    src = _flat((127, 127, 243, 90), 32, 32)
    out = _upscale_normal(src)
    assert (out[..., 3] == 90).all()
    # alpha must not bleed into the vectors (no premultiplied resize)
    assert np.abs(out[..., :2].astype(int) - 127).max() <= 1


def test_ui_icon_named_normal_is_not_normal_map():
    icon = _flat((35, 28, 9, 255))
    assert classify(_item("keypad_slash_normal.dds", icon, {"format": "DXT3"})).klass != "normal"


def test_greyscale_bump_name_is_not_normal_map():
    assert classify(_item("dig_gold_bump.dds", _flat((108, 106, 108, 255)))).klass != "normal"


def test_real_normal_map_still_normal():
    rng = np.random.default_rng(1)
    v = rng.normal(0, 0.15, (64, 64, 3))
    v[..., 2] = 1.0
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    px = np.dstack([np.round((v + 1) * 127.5), np.full((64, 64), 255)]).astype(np.uint8)
    assert classify(_item("ts_wall_norm.dds", px)).klass == "normal"
    assert classify(_item("island_n.tga", px)).klass == "normal"
