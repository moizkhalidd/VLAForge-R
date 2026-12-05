"""
Cheap, label-free image-quality descriptors computed on the exact model-size RGB
crop the detector sees. They tell the fusion head *how degraded* a frame is, so it
can trust the global branch (s_g) and the VLA branch (s_vla) differently.

All features are computed in a few milliseconds per 256x256 frame on CPU.
"""
from __future__ import annotations

import cv2
import numpy as np

QUALITY_NAMES = [
    "q_sharp",      # log variance of the Laplacian (low = blurred / downscaled)
    "q_hf",         # share of spectral energy in high frequencies (low = blur, JPEG)
    "q_noise",      # Immerkaer fast noise sigma estimate (high = sensor/Gaussian noise)
    "q_block",      # JPEG 8x8 blockiness ratio (high = strong compression)
    "q_bright",     # mean luminance in [0, 1]
    "q_contrast",   # luminance std in [0, 1]
    "q_flat",       # fraction of 16x16 patches that are flat (occlusion / clipping)
]

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def quality_features(img_rgb: np.ndarray) -> np.ndarray:
    """Return a float32 vector aligned with QUALITY_NAMES for one RGB uint8 image."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    sharp = np.log1p(cv2.Laplacian(gray, cv2.CV_32F).var())

    spec = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))) ** 2
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    hf = float(spec[r > min(h, w) / 4].sum() / (spec.sum() + 1e-8))

    conv = cv2.filter2D(gray, cv2.CV_32F, _IMMERKAER)
    noise = float(np.sqrt(np.pi / 2) * np.abs(conv[1:-1, 1:-1]).sum() / (6.0 * (w - 2) * (h - 2)))

    # blockiness: mean jump across 8-px boundaries vs. mean jump elsewhere
    dx = np.abs(np.diff(gray, axis=1))
    cols = np.arange(dx.shape[1])
    on = dx[:, (cols % 8) == 7].mean()
    off = dx[:, (cols % 8) != 7].mean() + 1e-6
    block = float(on / off)

    bright = float(gray.mean() / 255.0)
    contrast = float(gray.std() / 255.0)

    ph, pw = h // 16, w // 16
    patches = gray[: ph * 16, : pw * 16].reshape(ph, 16, pw, 16).std(axis=(1, 3))
    flat = float((patches < 2.0).mean())

    return np.array([sharp, hf, noise, block, bright, contrast, flat], dtype=np.float32)
