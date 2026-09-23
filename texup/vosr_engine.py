"""VOSR 2.0 one-step (1.4B LightningDiT + Qwen-Image VAE 2D + DINOv2-L) engine.

Wraps the VOSR reference implementation (expected at $VOSR_HOME, default
~/Projects/VOSR) behind the texup Upscaler duck-type interface:
    run(rgba, max_size) -> np.ndarray   and   run_batch(...) / tile_size.

Inference mirrors VOSR's inference_vosr_onestep.py: RGB -> bicubic resize to
the target resolution -> VAE encode -> DINOv2 condition features -> one-step
flow matching -> VAE decode -> wavelet color alignment. Because texup caps
results at max_size, the effective upscale factor is k = min(4, max_size /
long side) — a 4096px texture with max_size=4096 runs as native-resolution
enhancement instead of a pointless 16K intermediate.

The DiT's forward_flexible only accepts square latents, so non-square inputs
are reflect-padded to a square and large inputs run as square latent tiles
with Gaussian blending (VOSR's own tiled-inference recipe; tile_size=512 DiT
tiles, 1024px VAE tiles).

Weights are NOT downloaded by texup: they are expected under
$VOSR_HOME/preset/ckpts/ (see VOSR README; HF repo CSWRY/VOSR).
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from texup.engine import Upscaler, pick_device

VOSR_HOME = Path(os.environ.get("VOSR_HOME", Path.home() / "Projects" / "VOSR"))

_AE_FACTOR = 8      # VAE spatial compression
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class VosrUpscaler(Upscaler):
    """Upscaler adapter for the VOSR 2.0 one-step model. scale == 4."""

    def __init__(self, ckpt_dir: Path | None = None, device: str | None = None):
        self.device = device or pick_device()
        ckpt_dir = Path(ckpt_dir) if ckpt_dir else VOSR_HOME / "preset" / "ckpts"
        self._load(ckpt_dir)
        self.scale = 4
        self.tile_size = 512          # DiT pixel-space tile (square)
        self.tile_overlap = 32        # px, in target-resolution space
        # fp16 crashes the MPSNDArray matmul kernel on Apple Silicon (native
        # abort, not a Python exception) — fp32 everywhere until that changes.
        self.use_fp16 = False

    # ------------------------------------------------------------------ setup

    def _load(self, ckpt_dir: Path) -> None:
        if not VOSR_HOME.is_dir():
            raise FileNotFoundError(
                f"VOSR repo not found at {VOSR_HOME}. "
                "Clone https://github.com/cswry/VOSR there or set VOSR_HOME."
            )
        if str(VOSR_HOME) not in sys.path:
            sys.path.insert(0, str(VOSR_HOME))

        # VOSR's model zoo lives in a top-level `models/` package — make sure
        # we import that one, not some other installed `models` package.
        for mod in list(sys.modules):
            if mod == "models" or mod.startswith("models."):
                del sys.modules[mod]

        from safetensors.torch import load_file  # noqa: PLC0415

        from models.lightningdit import LightningDiT  # noqa: PLC0415
        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D  # noqa: PLC0415

        torch.hub.set_dir(str(ckpt_dir / "torch_cache"))

        args = types.SimpleNamespace(**json.loads((ckpt_dir / "VOSR2" / "args.json").read_text()))
        args.vae_tile_size = 1024   # tiled VAE for >1K inputs (VOSR's large-image recipe)
        args.vae_tile_overlap = None
        args.posterior_mode = True  # deterministic latent
        args.ae_type = "qwen"
        self.args = args

        # 1. VAE (Qwen-Image 2D variant)
        vae = AutoencoderKLQwenImage2D.from_pretrained(str(ckpt_dir / "Qwen-Image-vae-2d"))
        self.vae = vae.to(self.device).eval()

        # 2. DINOv2 vision encoder (offline: local ckpt + local repo code)
        self.venc = _load_dinov2(ckpt_dir, self.device)

        # 3. DiT
        model = LightningDiT(
            input_size=args.resolution // 8,
            patch_size=args.patch_size,
            in_channels=2 * 16,
            out_channels=16,
            hidden_size=args.dim,
            depth=args.depth,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            z_dims=args.enc_dim,
            encdim_ratio=args.encdim_ratio,
            auxiliary_time_cond=bool(getattr(args, "auxiliary_time_cond", False)),
            use_qknorm=args.use_qknorm,
            use_swiglu=args.use_swiglu,
            use_rope=args.use_rope,
            use_rmsnorm=args.use_rmsnorm,
            wo_shift=args.wo_shift,
            num_fused_layers=len(args.layer_dinov2b_list),
        )
        weights = ckpt_dir / "VOSR2" / "checkpoints" / "ema_model.safetensors"
        model.load_state_dict(load_file(str(weights)), strict=False)
        model.forward = model.forward_flexible
        self.model = model.to(self.device).eval()

    # ------------------------------------------------------------- Upscaler API

    def run(self, rgba: np.ndarray, max_size: int = 4096) -> np.ndarray:
        h, w = rgba.shape[:2]
        k = min(4.0, max_size / max(h, w))
        th, tw = max(1, round(h * k)), max(1, round(w * k))
        rgb_up = self._run_rgb(rgba[..., :3], th, tw)
        return self._finish(rgb_up, rgba[..., 3], max_size)

    def run_batch(self, rgbas: list[np.ndarray], max_size: int = 4096) -> list[np.ndarray]:
        # A 1.4B DiT gains nothing from same-shape batching on unified memory;
        # loop and keep the memory profile flat.
        return [self.run(rgba, max_size=max_size) for rgba in rgbas]

    # -------------------------------------------------------------- inference

    def _run_rgb(self, rgb: np.ndarray, th: int, tw: int) -> np.ndarray:
        """uint8 (H,W,3) -> uint8 (th,tw,3), wavelet-aligned to the bicubic LQ.

        No square padding needed: small inputs already fit one square DiT tile
        after VAE compression only when they're square, otherwise the latent
        tile grid below covers rectangles with square tiles.
        """
        lq = self._to_lq(rgb, th, tw)
        out = self._run_latent(lq)
        up = self._to_uint8_rgb(out, th, tw)
        bicubic = np.asarray(Image.fromarray(rgb).resize((tw, th), Image.BICUBIC))
        return self._wavelet_align(up, bicubic)

    def _to_lq(self, rgb: np.ndarray, th: int, tw: int) -> torch.Tensor:
        """uint8 (H,W,3) -> bicubic-resized (1,3,th,tw) in [-1,1]."""
        t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        t = t.to(self.device)
        t = F.interpolate(t, size=(th, tw), mode="bicubic", align_corners=False)
        return t.clamp(0, 1) * 2.0 - 1.0

    @staticmethod
    def _to_uint8_rgb(t: torch.Tensor, th: int, tw: int) -> np.ndarray:
        up = ((t[0].float() + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
        up = up.permute(1, 2, 0).cpu().numpy()
        if up.shape[0] == th and up.shape[1] == tw:
            return up
        return np.asarray(Image.fromarray(up).resize((tw, th), Image.LANCZOS))

    @staticmethod
    def _wavelet_align(target: np.ndarray, source: np.ndarray) -> np.ndarray:
        """VOSR's wavelet_color_fix: keep SR detail, take low frequencies from LQ."""
        import cv2  # noqa: PLC0415

        tgt = target.astype(np.float32) / 255.0
        src = source.astype(np.float32) / 255.0
        src_low = cv2.GaussianBlur(src, (0, 0), 5)
        tgt_low = cv2.GaussianBlur(tgt, (0, 0), 5)
        return (np.clip(src_low + tgt - tgt_low, 0, 1) * 255.0).astype(np.uint8)


    def _venc_features(self, lq: torch.Tensor) -> list[torch.Tensor]:
        """DINOv2 condition features — replicates VOSR's get_venc_features."""
        from torchvision.transforms import Normalize  # noqa: PLC0415

        args = self.args
        with torch.no_grad():
            raw = (0.5 * lq.float() + 0.5) * 255
            raw = F.interpolate(raw, args.dinov2_size, mode="bicubic",
                                align_corners=False).clip(0.0, 1.0)
            raw = Normalize(_IMAGENET_MEAN, _IMAGENET_STD)(raw)
            x = self.venc.prepare_tokens_with_masks(raw)
            features = []
            for blk in self.venc.blocks:
                x = blk(x)
                features.append(x[:, 1:])
            x_norm = self.venc.norm(x)
            z = features
            z[-1] = x_norm[:, 1:]
            return [z[i] for i in args.layer_dinov2b_list]

    @torch.inference_mode()
    def _run_latent(self, lq: torch.Tensor) -> torch.Tensor:
        """One-step flow matching over an LQ tensor (1,3,h,w) in [-1,1].

        Rectangles are fine: latents larger than one DiT tile run as a square
        latent tile grid (forward_flexible requires square inputs), blended
        with VOSR's Gaussian weights. Returns (1,3,>=h,>=w) in [-1,1]
        (decode may emit a few extra pixels from VAE padding).
        """
        from tiled_vae import (  # noqa: PLC0415
            _gaussian_weights, _make_tile_grid, decode_dispatch, encode_dispatch,
        )

        args = self.args
        b = lq.shape[0]
        patch = args.patch_size

        lq_latent, mean, std = encode_dispatch(self.vae, lq, args, self.device)
        _, lc, lh, lw = lq_latent.shape

        # Pixel-space tile params -> latent space (aligned to patch_size).
        lt_size = max(self.tile_size // _AE_FACTOR // patch * patch, patch)
        lt_overlap = max(self.tile_overlap // _AE_FACTOR, lt_size // 8)
        lt_size = min(lt_size, min(lh, lw))
        lt_overlap = min(lt_overlap, lt_size - 1)

        if lh <= lt_size and lw <= lt_size:
            z_fea = self._venc_features(lq)
            sr = self._onestep(lq_latent, z_fea, n_steps=1)
            return decode_dispatch(self.vae, sr, args, mean, std)

        h_pos = _make_tile_grid(lh, lt_size, lt_overlap)
        w_pos = _make_tile_grid(lw, lt_size, lt_overlap)
        g_weight = _gaussian_weights(lt_size, lt_size, lc, self.device)

        # Per-tile DINOv2 features (constant shape; matches VOSR's tiled path).
        tile_venc = {}
        for hi in h_pos:
            for wi in w_pos:
                ph_s, pw_s = hi * _AE_FACTOR, wi * _AE_FACTOR
                ph_e = min((hi + lt_size) * _AE_FACTOR, lq.shape[2])
                pw_e = min((wi + lt_size) * _AE_FACTOR, lq.shape[3])
                tile_venc[(hi, wi)] = self._venc_features(lq[:, :, ph_s:ph_e, pw_s:pw_e])

        z = torch.randn_like(lq_latent)
        t_cur = torch.tensor(1.0, device=self.device)
        t_next = torch.tensor(0.0, device=self.device)

        u_acc = torch.zeros_like(lq_latent)
        w_acc = torch.zeros_like(lq_latent)
        for hi in h_pos:
            for wi in w_pos:
                he, we = hi + lt_size, wi + lt_size
                inp = torch.cat([lq_latent[:, :, hi:he, wi:we],
                                 z[:, :, hi:he, wi:we]], dim=1)
                u_tile = self.model(inp, t_cur.expand(b), t_next.expand(b),
                                    tile_venc[(hi, wi)])
                u_acc[:, :, hi:he, wi:we] += u_tile * g_weight
                w_acc[:, :, hi:he, wi:we] += g_weight

        z = z - (t_cur - t_next) * (u_acc / w_acc)
        return decode_dispatch(self.vae, z, args, mean, std)

    def _onestep(self, lq_latent, z_fea, n_steps: int):
        b = lq_latent.shape[0]
        z = torch.randn_like(lq_latent)
        t_seq = torch.linspace(1.0, 0.0, n_steps + 1, device=self.device)
        for i in range(n_steps):
            t_cur, t_next = t_seq[i], t_seq[i + 1]
            u = self.model(torch.cat([lq_latent, z], 1),
                           t_cur.expand(b), t_next.expand(b), z_fea)
            z = z - (t_cur - t_next) * u
        return z


def _load_dinov2(ckpt_dir: Path, device: str) -> torch.nn.Module:
    """Offline DINOv2-L load from VOSR's bundled torch_cache layout."""
    repo = ckpt_dir / "torch_cache" / "facebookresearch_dinov2_main"
    weights = ckpt_dir / "torch_cache" / "checkpoints" / "dinov2_vitl14_pretrain.pth"
    if not repo.is_dir() or not weights.is_file():
        raise FileNotFoundError(
            f"DINOv2 assets missing under {ckpt_dir}/torch_cache "
            "(need facebookresearch_dinov2_main/ and checkpoints/dinov2_vitl14_pretrain.pth)"
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from dinov2.hub.backbones import _make_dinov2_model  # noqa: PLC0415

    encoder = _make_dinov2_model(
        arch_name="vit_large", pretrained=True, weights=str(weights),
    )
    del encoder.head
    encoder.head = torch.nn.Identity()
    return encoder.to(device).eval()
