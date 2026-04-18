from __future__ import annotations

import os

from PIL import Image

def create_bw_variants(grey_path: str, output_dir: str) -> tuple[str, str]:
    bw_no_dither_path = os.path.join(output_dir, "bw_no_dither.png")
    bw_dither_path = os.path.join(output_dir, "bw_dither.png")

    with Image.open(grey_path) as grey_img:
        grey_img.convert(mode="1", dither=Image.Dither.NONE).save(bw_no_dither_path)

    with Image.open(grey_path) as grey_img:
        grey_img.convert(mode="1").save(bw_dither_path)

    return bw_no_dither_path, bw_dither_path


def main() -> None:
    path = os.path.join(os.path.abspath(os.path.dirname(__file__)), "test-data")
    input_dir = os.path.abspath(path)
    output_dir = input_dir

    os.makedirs(output_dir, exist_ok=True)

    lena_path = ""
    for name in os.listdir(input_dir):
        if name.lower() == "lena.png":
            lena_path = os.path.join(input_dir, name)
            break

    color_path = os.path.join(input_dir, "color.png")
    grey_path = os.path.join(input_dir, "grey.png")

    required = [
        ("Lena.png", lena_path),
        ("color.png", color_path),
        ("grey.png", grey_path),
    ]
    missing = [display_name for display_name, real_path in required if not real_path or not os.path.exists(real_path)]
    if missing:
        raise FileNotFoundError(f"Не найдены обязательные файлы: {', '.join(missing)}")

    bw_no_dither_path, bw_dither_path = create_bw_variants(grey_path, output_dir)

    print("Подготовленные файлы:")
    print(f"- {os.path.basename(lena_path)}")
    print(f"- {os.path.basename(color_path)}")
    print(f"- {os.path.basename(grey_path)}")
    print(f"- {os.path.basename(bw_no_dither_path)}")
    print(f"- {os.path.basename(bw_dither_path)}")


if __name__ == "__main__":
    main()
