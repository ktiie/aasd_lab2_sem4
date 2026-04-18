from __future__ import annotations

import os

import numpy as np

from PIL import Image
from color_space import rgb_to_ycbcr_array, ycbcr_to_rgb_array

path = r"D:\aasd\lab2\test-data"

# Коды типа изображения в метаданных raw.
TYPE_BW = 0
TYPE_GRAY = 1
TYPE_COLOR = 2

# Коды цветового пространства в метаданных raw.
CS_BW = 0
CS_GRAY = 1
CS_RGB = 2
CS_YCBCR = 3

# Заголовок: 1 байт типа + 1 байт color_space + 4 байта ширины + 4 байта высоты.
HEADER_SIZE = 10


def save_custom_raw(
    src_path: str,
    out_path: str,
    img_type: int,
    mode: str,
    color_space: int,
    convert_to_ycbcr: bool = False,
) -> tuple[str, str]:
    img = Image.open(src_path).convert(mode)
    arr = np.array(img, dtype=np.uint8)

    if convert_to_ycbcr:
        arr = rgb_to_ycbcr_array(arr)

    width, height = img.size

    with open(out_path, "wb") as f:
        f.write(bytes([img_type]))
        f.write(bytes([color_space]))
        f.write(width.to_bytes(4, byteorder="little", signed=False))
        f.write(height.to_bytes(4, byteorder="little", signed=False))
        f.write(arr.tobytes())

    return src_path, out_path

def print_size_report(pairs: list[tuple[str, str]]) -> None:
    print("\nКонвертация в raw выполнена. Сравнение:")
    print(f"Размер заголовка raw: {HEADER_SIZE} байт")
    print(f"\n{'Файл':<18} {'Исходный':>12} {'RAW':>12} {'Коэффициент':>14}")
    print("-" * 74)

    for src_path, raw_path in pairs:
        src_size = os.path.getsize(src_path)
        raw_size = os.path.getsize(raw_path)
        ratio = raw_size / src_size if src_size else 0.0

        print(
            f"{os.path.basename(src_path):<18} "
            f"{src_size:>12,} "
            f"{raw_size:>12,} "
            f"{ratio:>14.2f}x"
        )


def check_color_space_round_trip(input_dir: str) -> None:
    print("\nПроверка RGB -> YCbCr -> RGB:")
    print(f"{'Файл':<18} {'MSE':>12} {'Макс. откл.':>14}")
    print("-" * 48)

    for src_name in ["color.png", "Lena.png"]:
        src_path = os.path.join(input_dir, src_name)
        img = Image.open(src_path).convert("RGB")
        rgb = np.array(img, dtype=np.uint8)

        ycbcr = rgb_to_ycbcr_array(rgb)
        rgb_restored = ycbcr_to_rgb_array(ycbcr)

        diff = rgb.astype(np.int16) - rgb_restored.astype(np.int16)
        mse = float(np.mean(diff.astype(np.float32) ** 2))
        max_abs_diff = int(np.max(np.abs(diff)))

        print(f"{src_name:<18} {mse:>12.4f} {max_abs_diff:>14}")


def main() -> None:
    input_dir = os.path.abspath(path)

    if not os.path.isdir(input_dir):
        raise NotADirectoryError(f"Папка не найдена: {input_dir}")

    files_to_convert = [
        ("bw_no_dither.png", "bw_no_dither.raw", TYPE_BW, "L", CS_BW, False),
        ("bw_dither.png", "bw_dither.raw", TYPE_BW, "L", CS_BW, False),
        ("grey.png", "grey.raw", TYPE_GRAY, "L", CS_GRAY, False),
        ("color.png", "color.raw", TYPE_COLOR, "RGB", CS_RGB, False),
        ("Lena.png", "Lena.raw", TYPE_COLOR, "RGB", CS_RGB, False),
        ("color.png", "color_ycbcr.raw", TYPE_COLOR, "RGB", CS_YCBCR, True),
        ("Lena.png", "Lena_ycbcr.raw", TYPE_COLOR, "RGB", CS_YCBCR, True),
    ]

    converted: list[tuple[str, str]] = []
    for src_name, raw_name, img_type, mode, color_space, convert_to_ycbcr in files_to_convert:
        src_path = os.path.join(input_dir, src_name)
        raw_path = os.path.join(input_dir, raw_name)

        if not os.path.exists(src_path):
            raise FileNotFoundError(f"Не найден файл: {src_name}")

        converted.append(
            save_custom_raw(src_path, raw_path, img_type, mode, color_space, convert_to_ycbcr)
        )

    print("Файлы успешно переведены в raw:")
    for _, raw_path in converted:
        print(f"- {os.path.basename(raw_path)}")

    print_size_report(converted)
    check_color_space_round_trip(input_dir)


if __name__ == "__main__":
    main()
