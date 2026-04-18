from __future__ import annotations

import os

import numpy as np
from PIL import Image

path = r"D:\aasd\lab2\test-data"


def downsample_decimation(image: np.ndarray, factor: int = 2) -> np.ndarray:
    return image[::factor, ::factor]


def upsample_nearest(image: np.ndarray, factor: int = 2) -> np.ndarray:
    up = np.repeat(image, factor, axis=0)
    up = np.repeat(up, factor, axis=1)
    return up


def linear_interpolate(x1: float, x2: float, y1: float, y2: float, x: float) -> float:
    t = (x - x1) / (x2 - x1)
    return y1 * (1.0 - t) + y2 * t


def linear_spline(xs: list[float], ys: list[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]

    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            return linear_interpolate(xs[i], xs[i + 1], ys[i], ys[i + 1], x)

    return ys[-1]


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
    if x1 == x2 and y1 == y2:
        return z11
    if x1 == x2:
        return linear_interpolate(y1, y2, z11, z12, y)
    if y1 == y2:
        return linear_interpolate(x1, x2, z11, z21, x)

    r1 = linear_interpolate(x1, x2, z11, z21, x)
    r2 = linear_interpolate(x1, x2, z12, z22, x)
    return linear_interpolate(y1, y2, r1, r2, y)


def resize_bilinear(image: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    if image.ndim == 2:
        image = image[:, :, None]

    h, w, c = image.shape

    out = np.zeros((new_h, new_w, c), dtype=np.float32)

    y_scale = (h - 1) / (new_h - 1) if new_h > 1 else 0.0
    x_scale = (w - 1) / (new_w - 1) if new_w > 1 else 0.0

    for oy in range(new_h):
        sy = oy * y_scale
        y0 = int(np.floor(sy))
        y1 = min(y0 + 1, h - 1)

        for ox in range(new_w):
            sx = ox * x_scale
            x0 = int(np.floor(sx))
            x1 = min(x0 + 1, w - 1)

            for ch in range(c):
                z11 = float(image[y0, x0, ch])
                z21 = float(image[y0, x1, ch])
                z12 = float(image[y1, x0, ch])
                z22 = float(image[y1, x1, ch])
                out[oy, ox, ch] = bilinear_interpolate(x0, x1, y0, y1, z11, z12, z21, z22, sx, sy)

    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    if out_u8.shape[2] == 1:
        return out_u8[:, :, 0]
    return out_u8


def save_array_image(array: np.ndarray, out_path: str) -> None:
    Image.fromarray(array).save(out_path)


def main() -> None:
    input_dir = os.path.abspath(path)
    src_path = os.path.join(input_dir, "color.png")

    img = Image.open(src_path).convert("RGB")
    arr = np.array(img, dtype=np.uint8)

    down2 = downsample_decimation(arr, factor=2)
    up2 = upsample_nearest(down2, factor=2)

    down4 = downsample_decimation(arr, factor=4)
    up4 = upsample_nearest(down4, factor=4)

    resized_300 = resize_bilinear(arr, 300, 300)

    save_array_image(down2, os.path.join(input_dir, "color_down2.png"))
    save_array_image(up2, os.path.join(input_dir, "color_down2_up2.png"))
    save_array_image(down4, os.path.join(input_dir, "color_down4.png"))
    save_array_image(up4, os.path.join(input_dir, "color_down4_up4.png"))
    save_array_image(resized_300, os.path.join(input_dir, "color_resized_300_bilinear.png"))

    print("Сохранены результаты downsampling/upsampling/resize")
    print("- color_down2.png")
    print("- color_down2_up2.png")
    print("- color_down4.png")
    print("- color_down4_up4.png")
    print("- color_resized_300_bilinear.png")

    print("\nПроверка интерполяции на числах:")
    li = linear_interpolate(0, 10, 0, 100, 2.5)
    ls = linear_spline([0, 2, 5, 10], [0, 10, 20, 40], 3.5)
    bi = bilinear_interpolate(0, 1, 0, 1, 10, 20, 30, 40, 0.25, 0.75)
    print(f"Линейная интерполяция: {li:.4f}")
    print(f"Линейный сплайн: {ls:.4f}")
    print(f"Билинейная интерполяция: {bi:.4f}")


if __name__ == "__main__":
    main()
