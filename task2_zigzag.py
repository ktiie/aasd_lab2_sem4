from __future__ import annotations

import numpy as np


def zigzag_scan_rect(matrix: np.ndarray) -> list[int]:
    rows, cols = matrix.shape
    result: list[int] = []

    for s in range(rows + cols - 1):
        if s % 2 == 0:
            r = min(s, rows - 1)
            c = s - r
            while r >= 0 and c < cols:
                result.append(int(matrix[r, c]))
                r -= 1
                c += 1
        else:
            c = min(s, cols - 1)
            r = s - c
            while c >= 0 and r < rows:
                result.append(int(matrix[r, c]))
                r += 1
                c -= 1

    return result


def zigzag_scan_square(matrix: np.ndarray) -> list[int]:
    n, m = matrix.shape
    if n != m:
        raise ValueError("Для квадратного обхода матрица должна быть размера NxN")
    return zigzag_scan_rect(matrix)


def main() -> None:
    square = np.arange(1, 17, dtype=np.int32).reshape(4, 4)
    rect = np.arange(1, 16, dtype=np.int32).reshape(3, 5)

    square_result = zigzag_scan_square(square)
    rect_result = zigzag_scan_rect(rect)

    print("\nЗигзаг обход квадратной матрицы NxN")
    print(f"Вход (shape={square.shape}):")
    print(square)
    print("Выход:")
    print(square_result)

    print("\nЗигзаг обход прямоугольной матрицы N x M")
    print(f"Вход (shape={rect.shape}):")
    print(rect)
    print("Выход:")
    print(rect_result)


if __name__ == "__main__":
    main()
