import hashlib
import struct

import numpy as np
import pytest

from texup.codecs import find_codec
from texup.codecs.bcn import bcn_size, build_mip_chain, decode_bcn, encode_bcn, mip_levels_for


def _gradient(w, h):
    x = np.linspace(0, 255, w, dtype=np.uint8)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = x[None, :]
    rgba[..., 1] = 128
    rgba[..., 3] = 255
    return rgba


@pytest.mark.parametrize("fmt", ["DXT1", "DXT3", "DXT5", "BC5"])
def test_bcn_roundtrip_close(fmt):
    rgba = _gradient(16, 8)
    blob = encode_bcn(rgba, fmt)
    # encode_bcn(..., "DXT3") emits BC3 data (DXT3->BC3 encode policy, since BC2 isn't
    # supported by ispc_texcomp); the DDS container declares this as DXT5 fourcc
    # (_FOURCC_OUT), so decode must use "DXT5" here too. Decoding as "DXT3" would run
    # the new BC2 decoder against BC3-encoded bytes and mismatch.
    decode_fmt = "DXT5" if fmt == "DXT3" else fmt
    back = decode_bcn(blob, 16, 8, decode_fmt)
    assert back.shape == (8, 16, 4)
    # BCn с потерями: RG-каналы близки
    assert np.abs(back[..., :2].astype(int) - rgba[..., :2].astype(int)).mean() < 12


def test_bc2_decode_known_block():
    alpha = bytes([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE])
    c0 = struct.pack("<H", 0xFFFF)  # white
    c1 = struct.pack("<H", 0x0000)  # black
    indices = struct.pack("<I", 0x00000000)  # all texels select c0
    block = alpha + c0 + c1 + indices
    rgba = decode_bcn(block, 4, 4, "DXT3")
    assert rgba.shape == (4, 4, 4)
    assert (rgba[..., :3] == 255).all()
    expected_alpha = [
        [0, 17, 34, 51],
        [68, 85, 102, 119],
        [136, 153, 170, 187],
        [204, 221, 238, 255],
    ]
    assert rgba[..., 3].tolist() == expected_alpha


def test_mip_helpers():
    assert mip_levels_for(16, 8) == 5  # 16,8,4,2,1
    chain = build_mip_chain(_gradient(16, 8), 5)
    assert [m.shape[1] for m in chain] == [16, 8, 4, 2, 1]
    assert [m.shape[0] for m in chain] == [8, 4, 2, 1, 1]


def test_dds_roundtrip(tmp_path):
    from texup.codecs.dds import DdsCodec

    rgba = _gradient(32, 16)
    codec = DdsCodec()
    p = tmp_path / "t.dds"
    p.write_bytes(codec.build_dds(rgba, "DXT5", mip_count=6))
    assert codec.detect(p)
    items = codec.decode(p)
    assert len(items) == 1
    it = items[0]
    assert (it.width, it.height) == (32, 16)
    assert it.meta["format"] == "DXT5"
    assert it.meta["mip_count"] == 6
    assert it.meta["content_sha"] == hashlib.sha256(p.read_bytes()).hexdigest()

    new = _gradient(64, 32)
    out = codec.encode_file(p, {"": new})
    p2 = tmp_path / "t2.dds"
    p2.write_bytes(out)
    it2 = codec.decode(p2)[0]
    assert (it2.width, it2.height) == (64, 32)
    assert it2.meta["format"] == "DXT5"
    assert it2.meta["mip_count"] == 7  # полная цепочка для 64x32


@pytest.mark.parametrize("fmt,w,h", [("DXT1", 16, 16), ("DXT1", 1, 1), ("DXT3", 16, 16),
                                     ("DXT5", 16, 16), ("BC5", 16, 16), ("DXT1", 6, 10)])
def test_encode_bcn_size_exact(fmt, w, h):
    from texup.codecs.bcn import bcn_size, encode_bcn
    rgba = np.random.default_rng(0).integers(0, 255, (h, w, 4), dtype=np.uint8)
    blob = encode_bcn(rgba, fmt)
    pw, ph = (w + 3) // 4 * 4, (h + 3) // 4 * 4
    assert len(blob) == bcn_size(pw, ph, fmt)


def test_dds_dxt1_mip_chain_exact(tmp_path):
    """Sanity check: DDS DXT1 multi-mip roundtrip — decode mip 1 manually.
    Verify offset calculation is exact (no off-by-one from bloated BC1 sizing)
    and decoded mip is non-garbage."""
    from texup.codecs.dds import DdsCodec
    from texup.codecs.bcn import bcn_size

    rgba = _gradient(16, 16)
    codec = DdsCodec()
    p = tmp_path / "mip_test.dds"
    p.write_bytes(codec.build_dds(rgba, "DXT1", mip_count=3))

    data = p.read_bytes()
    items = codec.decode(p)
    it = items[0]
    assert it.meta["mip_count"] == 3

    # Manually navigate DDS to extract mip 1 (8x8)
    # DDS header is 128 bytes; mip 0 (16x16) at offset 128
    mip0_size = bcn_size(16, 16, "DXT1")  # should be exact now
    mip1_offset = 128 + mip0_size
    mip1_size = bcn_size(8, 8, "DXT1")
    mip1_blob = data[mip1_offset : mip1_offset + mip1_size]

    # Decode mip 1 directly
    mip1_decoded = decode_bcn(mip1_blob, 8, 8, "DXT1")
    assert mip1_decoded.shape == (8, 8, 4)
    # Check decoded content is sensible (non-garbage): mean should be within
    # ~60 of box-downsampled original (a basic sanity check)
    orig_downsampled = np.asarray(_gradient(16, 16)).astype(int)
    orig_downsampled = orig_downsampled[::2, ::2, :]  # simple box downsample
    decoded_mean = mip1_decoded.astype(int).mean()
    original_mean = orig_downsampled.mean()
    assert abs(decoded_mean - original_mean) < 60


def _dxt1_cutout(w=16, h=16):
    """Opaque gradient with a transparent disc-ish region and one fully transparent block."""
    rgba = _gradient(w, h)
    rgba[2:7, 3:9, 3] = 0  # straddles block boundaries
    rgba[8:12, 8:12, 3] = 0  # exactly one block
    return rgba


def test_dxt1_alpha_roundtrip():
    rgba = _dxt1_cutout()
    back = decode_bcn(encode_bcn(rgba, "DXT1"), 16, 16, "DXT1")
    assert np.array_equal(back[..., 3] == 0, rgba[..., 3] == 0)
    assert set(np.unique(back[..., 3])) == {0, 255}
    opaque = rgba[..., 3] == 255
    err = np.abs(back[..., :3].astype(int) - rgba[..., :3].astype(int))[opaque].mean()
    assert err < 12


def test_dxt1_alpha_blocks_use_three_colour_mode():
    rgba = _dxt1_cutout()
    blocks = np.frombuffer(encode_bcn(rgba, "DXT1"), dtype=np.uint8).reshape(-1, 8)
    c0 = blocks[:, 0].astype(int) | blocks[:, 1].astype(int) << 8
    c1 = blocks[:, 2].astype(int) | blocks[:, 3].astype(int) << 8
    idx = np.frombuffer(blocks[:, 4:].tobytes(), dtype="<u4")
    has_t = (rgba[..., 3] == 0).reshape(4, 4, 4, 4).any(axis=(1, 3)).ravel()
    assert has_t.any() and not has_t.all()
    for i in np.flatnonzero(has_t):
        assert c0[i] <= c1[i]  # 3-colour mode
        assert any(((int(idx[i]) >> 2 * k) & 3) == 3 for k in range(16))
    for i in np.flatnonzero(~has_t):
        assert c0[i] > c1[i] or c0[i] == c1[i]  # opaque blocks stay 4-colour (or flat)


def test_dxt1_alpha_survives_dds_mips():
    from texup.codecs.dds import DdsCodec

    codec = DdsCodec()
    rgba = _dxt1_cutout(32, 32)
    rgba[:, 20:, 3] = 0
    data = codec.build_dds(rgba, "DXT1", mip_levels_for(32, 32))
    off, w = 128, 32
    for lvl in range(mip_levels_for(32, 32)):
        size = bcn_size(w, w, "DXT1")
        back = decode_bcn(data[off : off + size], w, w, "DXT1")
        assert set(np.unique(back[..., 3])) <= {0, 255}
        if lvl < 3:  # right 12/32 of the image stays transparent at every level
            assert (back[:, -(w * 12 // 32) :, 3] == 0).all()
            assert (back[:, : w * 16 // 32 - 1, 3] == 255).any()
        off += size
        w = max(1, w // 2)


def test_dxt1_opaque_unchanged():
    # Opaque input must take the plain ispc_texcomp BC1 path, byte-for-byte.
    import ispc_texcomp as itc

    rgba = _gradient(16, 8)
    rgba[..., 1] = np.arange(128).reshape(8, 16)
    ref = bytes(itc.compress_blocks_bc1(itc.RGBASurface(rgba.tobytes(), 16, 8, stride=64)))[:64]
    assert encode_bcn(rgba, "DXT1") == ref
    back = decode_bcn(ref, 16, 8, "DXT1")
    assert (back[..., 3] == 255).all()
