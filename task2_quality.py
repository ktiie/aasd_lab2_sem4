from __future__ import annotations

import math

import numpy as np


def scale_quant_table(q_table: np.ndarray, quality: int) -> np.ndarray:
    if quality < 1 or quality > 99:
        raise ValueError("Quality должен быть в диапазоне [1, 99]")

    if quality < 50:
        s = 5000 / quality
    else:
        s = 200 - 2 * quality

    scaled = np.ceil((q_table * s) / 100.0)
    scaled = np.clip(scaled, 1, 255)
    return scaled.astype(np.int32)


def main() -> None:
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

    qualities = [10, 30, 50, 70, 90]

    print("Адаптация таблицы квантования по Quality")
  
    for q in qualities:
        scaled = scale_quant_table(q_luma, q)
        if q < 50:
            s = 5000 / q
        else:
            s = 200 - 2 * q

        print(f"\nQuality = {q}, S = {s:.4f}")
        print(f"Первый ряд: {scaled[0].tolist()}")
        print(f"DC (0,0): {scaled[0,0]}")


if __name__ == "__main__":
    main()
