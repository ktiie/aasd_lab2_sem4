from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from task2_file_io import (
    build_decode_tree,
    build_huffman_table,
    dct2_matrix,
    decode_ac_block,
    decode_dc_values,
    encode_ac_block,
    encode_dc_diffs,
    idct2_matrix,
    inverse_zigzag_8x8,
    merge_blocks,
    scale_quant_table,
    split_into_blocks,
    zigzag_scan_8x8,
)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


TEST_DATA_DIR = Path(r"D:\aasd\lab2\test-data")
OUT_DIR = TEST_DATA_DIR / "quality_study"

BITS_DC_LUMA = [0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
VALS_DC_LUMA = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

BITS_AC_LUMA = [0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D]
VALS_AC_LUMA = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61,
    0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52,
    0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25,
    0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45,
    0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64,
    0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83,
    0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
    0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3,
    0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8,
    0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
]

BASE_Q_LUMA = np.array(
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


def encode_channel(channel_u8: np.ndarray, q_luma: np.ndarray, dc_table: dict[int, str], ac_table: dict[int, str]) -> dict:
    blocks, padded_h, padded_w = split_into_blocks(channel_u8, 8)

    dc_values: list[int] = []
    ac_blocks: list[list[int]] = []

    for block in blocks:
        coeffs = dct2_matrix(block)
        qcoeffs = np.round(coeffs / q_luma).astype(np.int32)
        zz = zigzag_scan_8x8(qcoeffs)
        dc_values.append(zz[0])
        ac_blocks.append(zz[1:])

    dc_stream, _ = encode_dc_diffs(dc_values, dc_table)
    ac_stream = ""
    for ac63 in ac_blocks:
        ac_stream += encode_ac_block(ac63, ac_table)

    return {
        "dc": dc_stream,
        "ac": ac_stream,
        "blocks_count": len(blocks),
        "padded_width": padded_w,
        "padded_height": padded_h,
    }


def decode_channel(channel_payload: dict, meta: dict, qtable: np.ndarray, dc_tree: dict, ac_tree: dict) -> np.ndarray:
    decoded_dc, _ = decode_dc_values(channel_payload["dc"], channel_payload["blocks_count"], dc_tree)

    pos = 0
    decoded_ac_blocks: list[list[int]] = []
    for _ in range(channel_payload["blocks_count"]):
        ac63, pos = decode_ac_block(channel_payload["ac"], pos, ac_tree)
        decoded_ac_blocks.append(ac63)

    decoded_blocks: list[np.ndarray] = []
    for i in range(channel_payload["blocks_count"]):
        zz = [decoded_dc[i]] + decoded_ac_blocks[i]
        qcoeffs = inverse_zigzag_8x8(zz)
        coeffs = qcoeffs * qtable
        decoded_blocks.append(idct2_matrix(coeffs))

    restored = merge_blocks(
        decoded_blocks,
        channel_payload["padded_height"],
        channel_payload["padded_width"],
        meta["height"],
        meta["width"],
        8,
    )
    return np.clip(np.round(restored), 0, 255).astype(np.uint8)


def compress_and_decompress_image(image_u8: np.ndarray, quality: int, out_json: Path, out_decompressed_png: Path) -> tuple[int, float]:
    if image_u8.ndim == 2:
        h, w = image_u8.shape
        channels_count = 1
        color_space = "GRAY"
        channels = [image_u8]
    else:
        h, w, channels_count = image_u8.shape
        color_space = "RGB"
        channels = [image_u8[:, :, i] for i in range(channels_count)]

    q_luma = scale_quant_table(BASE_Q_LUMA, quality)
    dc_table = build_huffman_table(BITS_DC_LUMA, VALS_DC_LUMA)
    ac_table = build_huffman_table(BITS_AC_LUMA, VALS_AC_LUMA)

    channel_payloads = [encode_channel(ch, q_luma, dc_table, ac_table) for ch in channels]

    padded_w = max(p["padded_width"] for p in channel_payloads)
    padded_h = max(p["padded_height"] for p in channel_payloads)

    payload = {
        "meta": {
            "width": w,
            "height": h,
            "padded_width": padded_w,
            "padded_height": padded_h,
            "block_size": 8,
            "color_space": color_space,
            "channels": channels_count,
            "quality": quality,
            "quant_table_luma": q_luma.tolist(),
            "huffman_dc_bits": BITS_DC_LUMA,
            "huffman_dc_vals": VALS_DC_LUMA,
            "huffman_ac_bits": BITS_AC_LUMA,
            "huffman_ac_vals": VALS_AC_LUMA,
        },
        "streams": channel_payloads,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    with open(out_json, "r", encoding="utf-8") as f:
        loaded = json.load(f)

    meta = loaded["meta"]
    dc_decode_table = build_huffman_table(meta["huffman_dc_bits"], meta["huffman_dc_vals"])
    ac_decode_table = build_huffman_table(meta["huffman_ac_bits"], meta["huffman_ac_vals"])
    dc_tree = build_decode_tree(dc_decode_table)
    ac_tree = build_decode_tree(ac_decode_table)

    qtable = np.array(meta["quant_table_luma"], dtype=np.float64)
    restored_channels = [decode_channel(ch_payload, meta, qtable, dc_tree, ac_tree) for ch_payload in loaded["streams"]]

    if meta["channels"] == 1:
        restored_u8 = restored_channels[0]
        Image.fromarray(restored_u8).save(out_decompressed_png)
    else:
        restored_u8 = np.stack(restored_channels, axis=2)
        Image.fromarray(restored_u8, mode="RGB").save(out_decompressed_png)

    mse = float(np.mean((image_u8.astype(np.float64) - restored_u8.astype(np.float64)) ** 2))
    compressed_size = out_json.stat().st_size
    return compressed_size, mse


def process_one_image(image_path: Path, qualities: list[int]) -> None:
    stem = image_path.stem
    out_dir = OUT_DIR / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(image_path)
    if img.mode in ("1", "L"):
        arr = np.array(img.convert("L"), dtype=np.uint8)
    else:
        arr = np.array(img.convert("RGB"), dtype=np.uint8)

    points_q: list[int] = []
    points_size: list[int] = []

    for q in qualities:
        out_json = out_dir / f"{stem}_q{q}.json"
        out_dec = out_dir / f"{stem}_q{q}_decompressed.png"
        size_bytes, _ = compress_and_decompress_image(arr, q, out_json, out_dec)
        points_q.append(q)
        points_size.append(size_bytes)

    if plt is not None:
        fig_path = out_dir / "size_vs_quality.png"
        plt.figure(figsize=(7, 4))
        plt.plot(points_q, points_size, marker="o")
        plt.title(f"{image_path.name}: size vs quality")
        plt.xlabel("Quality")
        plt.ylabel("Compressed size (bytes)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150)
        plt.close()

    print(f"Изображение: {image_path.name}")
    if plt is not None:
        print(f"- График: quality_study/{stem}/size_vs_quality.png")
    else:
        print("- График не построен (matplotlib не установлен)")
    print(f"- Декомпрессии: {len(qualities)} файлов")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quality study: size-vs-quality and decompressed series")
    parser.add_argument("--quick", action="store_true", help="Быстрый прогон для проверки (меньше изображений и quality)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    test_files = [
        TEST_DATA_DIR / "Lena.PNG",
        TEST_DATA_DIR / "color.png",
        TEST_DATA_DIR / "grey.png",
        TEST_DATA_DIR / "bw_no_dither.png",
        TEST_DATA_DIR / "bw_dither.png",
    ]

    images = [p for p in test_files if p.exists()]

    if args.quick:
        images = images[:2]
        qualities = [20, 50, 80]
    else:
        qualities = list(range(10, 100, 10))

    print("Эксперимент quality-study")
    print(f"Изображений: {len(images)}")
    print(f"Quality: {qualities}")

    for image_path in images:
        process_one_image(image_path, qualities)


if __name__ == "__main__":
    main()
