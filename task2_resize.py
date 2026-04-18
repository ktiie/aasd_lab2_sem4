from __future__ import annotations

import os

import numpy as np
from PIL import Image

path = r"D:\aasd\lab2\test-data"


def linear_interpolate(x1: float, x2: float, y1: float, y2: float, x: float) -> float:
    if x1 == x2:
        return y1
    t = (x - x1) / (x2 - x1)
    return y1 * (1.0 - t) + y2 * t


def bilinear_interpolate(
    x1: float,
    x2: float,
    y1: float,
    y2: float,
    z11: float,
    z12: float,
    z21: float,
    z22: float,
    x: float,
    y: float,
) -> float:
    r1 = linear_interpolate(x1, x2, z11, z21, x)
    r2 = linear_interpolate(x1, x2, z12, z22, x)
    return linear_interpolate(y1, y2, r1, r2, y)


def get_interpolation_nodes(src_h: int, src_w: int, oy: int, ox: int, dst_h: int, dst_w: int) -> tuple[int, int, int, int, float, float]:
    sy = oy * (src_h - 1) / (dst_h - 1) if dst_h > 1 else 0.0
    sx = ox * (src_w - 1) / (dst_w - 1) if dst_w > 1 else 0.0

    y1 = int(np.floor(sy))
    x1 = int(np.floor(sx))
    y2 = min(y1 + 1, src_h - 1)
    x2 = min(x1 + 1, src_w - 1)

    return y1, y2, x1, x2, sy, sx


def resize_to_size(image: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    if image.ndim == 2:
        image = image[:, :, None]

    src_h, src_w, channels = image.shape
    out = np.zeros((new_h, new_w, channels), dtype=np.float32)

    for oy in range(new_h):
        for ox in range(new_w):
            y1, y2, x1, x2, sy, sx = get_interpolation_nodes(src_h, src_w, oy, ox, new_h, new_w)

            for c in range(channels):
                z11 = float(image[y1, x1, c])
                z12 = float(image[y2, x1, c])
                z21 = float(image[y1, x2, c])
                z22 = float(image[y2, x2, c])

                out[oy, ox, c] = bilinear_interpolate(x1, x2, y1, y2, z11, z12, z21, z22, sx, sy)

    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    if out_u8.shape[2] == 1:
        return out_u8[:, :, 0]
    return out_u8


def main() -> None:
    input_dir = os.path.abspath(path)
    src_path = os.path.join(input_dir, "color.png")

    image = np.array(Image.open(src_path).convert("RGB"), dtype=np.uint8)

    resized_256x384 = resize_to_size(image, 256, 384)
    resized_700x300 = resize_to_size(image, 700, 300)

    out1 = os.path.join(input_dir, "color_resize_256x384.png")
    out2 = os.path.join(input_dir, "color_resize_700x300.png")

    Image.fromarray(resized_256x384).save(out1)
    Image.fromarray(resized_700x300).save(out2)


    print("Сохранены результаты resize:")
    print("- color_resize_256x384.png")
    print("- color_resize_700x300.png")


if __name__ == "__main__":
    main()
