from __future__ import annotations

import os

import numpy as np
from PIL import Image

path = r"D:\aasd\lab2\test-data"


def alpha(k: int, n: int) -> float:
    if k == 0:
        return np.sqrt(1.0 / n)
    return np.sqrt(2.0 / n)


def split_into_blocks(image: np.ndarray, block_h: int = 8, block_w: int = 8):
    h, w = image.shape
    pad_h = (block_h - (h % block_h)) % block_h
    pad_w = (block_w - (w % block_w)) % block_w

    padded_h = h + pad_h
    padded_w = w + pad_w

    blocks = []
    for y in range(0, padded_h, block_h):
        for x in range(0, padded_w, block_w):
            block = np.zeros((block_h, block_w), dtype=np.float64)

            y_end = min(y + block_h, h)
            x_end = min(x + block_w, w)

            src = image[y:y_end, x:x_end].astype(np.float64)
            if src.size > 0:
                avg = float(np.mean(src))
                block[:, :] = avg
                block[: src.shape[0], : src.shape[1]] = src

            blocks.append(block)

    return blocks, padded_h, padded_w


def merge_blocks(blocks, padded_h: int, padded_w: int, out_h: int, out_w: int, block_h: int = 8, block_w: int = 8):
    out = np.zeros((padded_h, padded_w), dtype=np.float64)
    i = 0
    for y in range(0, padded_h, block_h):
        for x in range(0, padded_w, block_w):
            out[y : y + block_h, x : x + block_w] = blocks[i]
            i += 1
    return out[:out_h, :out_w]


def dct2(block: np.ndarray) -> np.ndarray:
    n, m = block.shape
    coeffs = np.zeros((n, m), dtype=np.float64)

    for u in range(n):
        for v in range(m):
            s = 0.0
            for x in range(n):
                for y in range(m):
                    s += (
                        block[x, y]
                        * np.cos(np.pi * (2 * x + 1) * u / (2 * n))
                        * np.cos(np.pi * (2 * y + 1) * v / (2 * m))
                    )
            coeffs[u, v] = alpha(u, n) * alpha(v, m) * s

    return coeffs


def idct2(coeffs: np.ndarray) -> np.ndarray:
    n, m = coeffs.shape
    out = np.zeros((n, m), dtype=np.float64)

    for x in range(n):
        for y in range(m):
            s = 0.0
            for u in range(n):
                for v in range(m):
                    s += (
                        alpha(u, n)
                        * alpha(v, m)
                        * coeffs[u, v]
                        * np.cos(np.pi * (2 * x + 1) * u / (2 * n))
                        * np.cos(np.pi * (2 * y + 1) * v / (2 * m))
                    )
            out[x, y] = s

    return out


def build_dct_matrix(n: int) -> np.ndarray:
    c = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        for i in range(n):
            c[k, i] = alpha(k, n) * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    return c


def dct2_matrix(block: np.ndarray) -> np.ndarray:
    n, m = block.shape
    cn = build_dct_matrix(n)
    cm = build_dct_matrix(m)
    return cn @ block @ cm.T


def idct2_matrix(coeffs: np.ndarray) -> np.ndarray:
    n, m = coeffs.shape
    cn = build_dct_matrix(n)
    cm = build_dct_matrix(m)
    return cn.T @ coeffs @ cm


def quantize(coeffs: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.round(coeffs / q).astype(np.int32)


def dequantize(qcoeffs: np.ndarray, q: np.ndarray) -> np.ndarray:
    return qcoeffs.astype(np.float64) * q


def restore_image_from_blocks(image: np.ndarray, q: np.ndarray | None = None) -> np.ndarray:
    h, w = image.shape
    blocks, padded_h, padded_w = split_into_blocks(image, 8, 8)

    restored_blocks = []
    for block in blocks:
        coeffs = dct2_matrix(block)
        if q is not None:
            coeffs = dequantize(quantize(coeffs, q), q)
        restored_blocks.append(idct2_matrix(coeffs))

    restored = merge_blocks(restored_blocks, padded_h, padded_w, h, w, 8, 8)
    return np.clip(np.round(restored), 0, 255).astype(np.uint8)


def main() -> None:
    input_dir = os.path.abspath(path)
    src_path = os.path.join(input_dir, "grey.png")

    img = Image.open(src_path).convert("L")
    arr = np.array(img, dtype=np.uint8)

    blocks, _, _ = split_into_blocks(arr, 8, 8)
    first_block = blocks[0]

    dct_m = dct2_matrix(first_block)

    q_luma = np.array(
        [
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99],
        ],
        dtype=np.float64,
    )

    restored_no_quant = restore_image_from_blocks(arr)
    restored_quant = restore_image_from_blocks(arr, q_luma)

    out_no_quant = os.path.join(input_dir, "grey_dct_idct_no_quant.png")
    out_quant = os.path.join(input_dir, "grey_dct_idct_with_quant.png")
    Image.fromarray(restored_no_quant).save(out_no_quant)
    Image.fromarray(restored_quant).save(out_quant)

    mse_no_quant = float(np.mean((arr.astype(np.float64) - restored_no_quant.astype(np.float64)) ** 2))
    max_diff_no_quant = int(np.max(np.abs(arr.astype(np.int16) - restored_no_quant.astype(np.int16))))

    print("\nПроверка DCT+IDCT без квантования:")
    print(f"MSE: {mse_no_quant:.8f}")
    print(f"Максимальная разница по пикселю: {max_diff_no_quant}")

if __name__ == "__main__":
    main()
