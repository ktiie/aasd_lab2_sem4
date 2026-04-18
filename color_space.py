from __future__ import annotations

import numpy as np


def rgb_to_ycbcr_array(rgb: np.ndarray) -> np.ndarray:
    rgb_f = rgb.astype(np.float32)
    r = rgb_f[:, :, 0]
    g = rgb_f[:, :, 1]
    b = rgb_f[:, :, 2]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

    ycbcr = np.stack([y, cb, cr], axis=2)
    return np.clip(np.round(ycbcr), 0, 255).astype(np.uint8)


def ycbcr_to_rgb_array(ycbcr: np.ndarray) -> np.ndarray:
    ycbcr_f = ycbcr.astype(np.float32)
    y = ycbcr_f[:, :, 0]
    cb = ycbcr_f[:, :, 1] - 128.0
    cr = ycbcr_f[:, :, 2] - 128.0

    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb

    rgb = np.stack([r, g, b], axis=2)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)
