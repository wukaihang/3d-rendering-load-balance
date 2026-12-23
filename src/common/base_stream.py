"""Deterministic lossy base-stream models for Chapter 3 (3-2).

The scheme allows the base stream to be a lossy video or a lower-resolution
frame; SCC/NVENC/4:4:4/RGB-lossless are *comparison* baselines (deferred). To
keep the core method self-contained and reproducible without a specific encoder,
we provide two deterministic lossy models whose decoded output is exactly the
input to the update layer:

  * ``420``   -- YCbCr 4:2:0 chroma subsampling (the chroma path that flips hide
                 directions on anti-aliased edges in the V5 finding).
  * ``lowres`` -- render/decimate to half resolution and bilinear-upscale back.

Both expose ``decode(rgb8) -> decoded`` and ``bytes_of(rgb8) -> int`` so the
"base stream bytes" account is well defined and identical across runs.
"""
from __future__ import annotations

import zlib

import numpy as np


def _ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    y = 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0
    cb = 128.0 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255.0
    cr = 128.0 + (112.0 * r - 93.786 * g - 18.214 * b) / 255.0
    return y, cb, cr


def _rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    yy = (y - 16.0) * 255.0 / 219.0
    cb = cb - 128.0
    cr = cr - 128.0
    r = yy + 1.402 * cr
    g = yy - 0.344136 * cb - 0.714136 * cr
    b = yy + 1.772 * cb
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _subsample(c: np.ndarray) -> np.ndarray:
    h, w = c.shape
    if h % 2:
        c = c[:-1]
    if w % 2:
        c = c[:, :-1]
    return c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2).mean(axis=(1, 3))


def _upsample(c: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.repeat(np.repeat(c, 2, axis=0), 2, axis=1)[: shape[0], : shape[1]]


def decode_420(rgb: np.ndarray) -> np.ndarray:
    """YCbCr 4:2:0 round-trip of an RGBA frame (alpha ignored)."""
    y, cb, cr = _ycbcr(rgb[..., :3])
    cb = _upsample(_subsample(cb), y.shape)
    cr = _upsample(_subsample(cr), y.shape)
    return _rgb(y, cb, cr)


def payload_420(rgb: np.ndarray) -> int:
    """Compressed payload of the 4:2:0 base frame (Y full, Cb/Cr subsampled)."""
    y, cb, cr = _ycbcr(rgb[..., :3])
    y8 = np.clip(np.rint(y), 16, 235).astype(np.uint8)
    c8 = np.clip(np.rint(_subsample(cb)), 16, 240).astype(np.uint8)
    c8r = np.clip(np.rint(_subsample(cr)), 16, 240).astype(np.uint8)
    return len(zlib.compress(y8.tobytes(), 1)) + len(zlib.compress(c8.tobytes(), 1)) + len(
        zlib.compress(c8r.tobytes(), 1)
    )


def decode_lowres(rgb: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Decimate to `scale` of full size and bilinear-upscale back."""
    h, w = rgb.shape[:2]
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    small = rgb[..., :3].reshape(nh, h // nh, nw, w // nw, 3).mean(axis=(1, 3))
    up = np.empty((h, w, 3), dtype=np.float32)
    for ch in range(3):
        col = small[:, :, ch]
        up[..., ch] = np.repeat(np.repeat(col, h // nh, axis=0), w // nw, axis=1)[:h, :w]
    return np.clip(np.rint(up), 0, 255).astype(np.uint8)


def payload_lowres(rgb: np.ndarray, scale: float = 0.5) -> int:
    h, w = rgb.shape[:2]
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    small = rgb[..., :3].reshape(nh, h // nh, nw, w // nw, 3).mean(axis=(1, 3))
    return len(zlib.compress(small.astype(np.uint8).tobytes(), 1))


def decode_444(rgb: np.ndarray) -> np.ndarray:
    """YCbCr 4:4:4 round-trip (no chroma subsampling, still lossy)."""
    y, cb, cr = _ycbcr(rgb[..., :3])
    return _rgb(y, cb, cr)


def payload_444(rgb: np.ndarray) -> int:
    y, cb, cr = _ycbcr(rgb[..., :3])
    y8 = np.clip(np.rint(y), 16, 235).astype(np.uint8)
    c8 = np.clip(np.rint(cb), 16, 240).astype(np.uint8)
    c8r = np.clip(np.rint(cr), 16, 240).astype(np.uint8)
    return len(zlib.compress(y8.tobytes(), 1)) + len(zlib.compress(c8.tobytes(), 1)) + len(
        zlib.compress(c8r.tobytes(), 1)
    )


def decode_rgb_lossless(rgb: np.ndarray) -> np.ndarray:
    """RGB lossless: the reference is reproduced exactly."""
    return rgb[..., :3].astype(np.uint8)


def payload_rgb_lossless(rgb: np.ndarray) -> int:
    return len(zlib.compress(rgb[..., :3].astype(np.uint8).tobytes(), 1))


MODES = {
    "420": (decode_420, payload_420),
    "lowres": (decode_lowres, payload_lowres),
    "444": (decode_444, payload_444),
    "rgb_lossless": (decode_rgb_lossless, payload_rgb_lossless),
}


def decode(rgb: np.ndarray, mode: str) -> np.ndarray:
    return MODES[mode][0](rgb)


def payload(rgb: np.ndarray, mode: str) -> int:
    return MODES[mode][1](rgb)
