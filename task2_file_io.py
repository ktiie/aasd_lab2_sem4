from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

path = r"D:\aasd\lab2\test-data"


def alpha(k: int, n: int) -> float:
    if k == 0:
        return np.sqrt(1.0 / n)
    return np.sqrt(2.0 / n)


def build_dct_matrix(n: int) -> np.ndarray:
    c = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        for i in range(n):
            c[k, i] = alpha(k, n) * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    return c


def dct2_matrix(block: np.ndarray) -> np.ndarray:
    c = build_dct_matrix(8)
    return c @ block @ c.T


def idct2_matrix(coeffs: np.ndarray) -> np.ndarray:
    c = build_dct_matrix(8)
    return c.T @ coeffs @ c


def split_into_blocks(image: np.ndarray, block_size: int = 8):
    h, w = image.shape
    pad_h = (block_size - (h % block_size)) % block_size
    pad_w = (block_size - (w % block_size)) % block_size

    padded_h = h + pad_h
    padded_w = w + pad_w

    blocks = []
    for y in range(0, padded_h, block_size):
        for x in range(0, padded_w, block_size):
            block = np.zeros((block_size, block_size), dtype=np.float64)
            y_end = min(y + block_size, h)
            x_end = min(x + block_size, w)
            src = image[y:y_end, x:x_end].astype(np.float64)
            if src.size > 0:
                avg = float(np.mean(src))
                block[:, :] = avg
                block[: src.shape[0], : src.shape[1]] = src
            blocks.append(block)

    return blocks, padded_h, padded_w


def merge_blocks(blocks: list[np.ndarray], padded_h: int, padded_w: int, out_h: int, out_w: int, block_size: int = 8) -> np.ndarray:
    out = np.zeros((padded_h, padded_w), dtype=np.float64)
    i = 0
    for y in range(0, padded_h, block_size):
        for x in range(0, padded_w, block_size):
            out[y : y + block_size, x : x + block_size] = blocks[i]
            i += 1
    return out[:out_h, :out_w]


def zigzag_scan_8x8(block: np.ndarray) -> list[int]:
    result: list[int] = []
    for s in range(15):
        if s % 2 == 0:
            r = min(s, 7)
            c = s - r
            while r >= 0 and c <= 7:
                result.append(int(block[r, c]))
                r -= 1
                c += 1
        else:
            c = min(s, 7)
            r = s - c
            while c >= 0 and r <= 7:
                result.append(int(block[r, c]))
                r += 1
                c -= 1
    return result


def inverse_zigzag_8x8(values: list[int]) -> np.ndarray:
    block = np.zeros((8, 8), dtype=np.float64)
    idx = 0
    for s in range(15):
        if s % 2 == 0:
            r = min(s, 7)
            c = s - r
            while r >= 0 and c <= 7:
                block[r, c] = values[idx]
                idx += 1
                r -= 1
                c += 1
        else:
            c = min(s, 7)
            r = s - c
            while c >= 0 and r <= 7:
                block[r, c] = values[idx]
                idx += 1
                r += 1
                c -= 1
    return block


def magnitude_category(value: int) -> int:
    if value == 0:
        return 0
    return abs(value).bit_length()


def value_to_vli_bits(value: int) -> str:
    size = magnitude_category(value)
    if size == 0:
        return ""
    if value > 0:
        return format(value, f"0{size}b")
    mapped = (1 << size) - 1 + value
    return format(mapped, f"0{size}b")


def vli_bits_to_value(bits: str, size: int) -> int:
    if size == 0:
        return 0
    v = int(bits, 2)
    if bits[0] == "1":
        return v
    return v - ((1 << size) - 1)


def build_huffman_table(bits: list[int], values: list[int]) -> dict[int, str]:
    table: dict[int, str] = {}
    code = 0
    k = 0
    for code_len in range(1, 17):
        count = bits[code_len - 1]
        for _ in range(count):
            table[values[k]] = format(code, f"0{code_len}b")
            code += 1
            k += 1
        code <<= 1
    return table


def build_decode_tree(code_table: dict[int, str]) -> dict:
    root: dict = {}
    for symbol, code in code_table.items():
        node = root
        for bit in code:
            node = node.setdefault(bit, {})
        node["sym"] = symbol
    return root


def decode_huffman_symbol(bitstream: str, pos: int, tree: dict) -> tuple[int, int]:
    node = tree
    while "sym" not in node:
        bit = bitstream[pos]
        pos += 1
        node = node[bit]
    return node["sym"], pos


def scale_quant_table(q_table: np.ndarray, quality: int) -> np.ndarray:
    if quality < 50:
        s = 5000 / quality
    else:
        s = 200 - 2 * quality
    scaled = np.ceil((q_table * s) / 100.0)
    scaled = np.clip(scaled, 1, 255)
    return scaled.astype(np.int32)


def encode_dc_diffs(dc_values: list[int], dc_table: dict[int, str]) -> tuple[str, list[int]]:
    bitstream = ""
    diffs: list[int] = []
    prev = 0
    for i, dc in enumerate(dc_values):
        diff = dc if i == 0 else dc - prev
        prev = dc
        diffs.append(diff)
        size = magnitude_category(diff)
        amp = value_to_vli_bits(diff)
        bitstream += dc_table[size] + amp
    return bitstream, diffs


def encode_ac_block(ac63: list[int], ac_table: dict[int, str]) -> str:
    bits = ""
    zero_run = 0
    for val in ac63:
        if val == 0:
            zero_run += 1
            continue

        while zero_run > 15:
            bits += ac_table[0xF0]
            zero_run -= 16

        size = magnitude_category(val)
        symbol = (zero_run << 4) | size
        bits += ac_table[symbol] + value_to_vli_bits(val)
        zero_run = 0

    if zero_run > 0:
        bits += ac_table[0x00]

    return bits


def decode_dc_values(bitstream: str, block_count: int, dc_tree: dict) -> tuple[list[int], int]:
    pos = 0
    diffs: list[int] = []
    values: list[int] = []
    prev = 0

    for i in range(block_count):
        size, pos = decode_huffman_symbol(bitstream, pos, dc_tree)
        amp_bits = bitstream[pos : pos + size]
        pos += size
        diff = vli_bits_to_value(amp_bits, size)
        diffs.append(diff)
        dc = diff if i == 0 else prev + diff
        values.append(dc)
        prev = dc

    return values, pos


def decode_ac_block(bitstream: str, pos: int, ac_tree: dict) -> tuple[list[int], int]:
    ac: list[int] = []

    while len(ac) < 63:
        symbol, pos = decode_huffman_symbol(bitstream, pos, ac_tree)

        if symbol == 0x00:
            while len(ac) < 63:
                ac.append(0)
            break

        if symbol == 0xF0:
            ac.extend([0] * 16)
            continue

        run = (symbol >> 4) & 0x0F
        size = symbol & 0x0F
        ac.extend([0] * run)

        amp_bits = bitstream[pos : pos + size]
        pos += size
        ac.append(vli_bits_to_value(amp_bits, size))

    return ac[:63], pos


def main() -> None:
    input_dir = os.path.abspath(path)
    src_path = os.path.join(input_dir, "grey.png")

    image = np.array(Image.open(src_path).convert("L"), dtype=np.uint8)
    h, w = image.shape

    quality = 50
    base_q_luma = np.array(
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
    q_luma = scale_quant_table(base_q_luma, quality)

    bits_dc_luma = [0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
    vals_dc_luma = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

    bits_ac_luma = [0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D]
    vals_ac_luma = [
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

    dc_table = build_huffman_table(bits_dc_luma, vals_dc_luma)
    ac_table = build_huffman_table(bits_ac_luma, vals_ac_luma)

    blocks, padded_h, padded_w = split_into_blocks(image, 8)

    quant_blocks: list[np.ndarray] = []
    dc_values: list[int] = []
    ac_blocks: list[list[int]] = []

    for block in blocks:
        coeffs = dct2_matrix(block)
        qcoeffs = np.round(coeffs / q_luma).astype(np.int32)
        quant_blocks.append(qcoeffs)

        zz = zigzag_scan_8x8(qcoeffs)
        dc_values.append(zz[0])
        ac_blocks.append(zz[1:])

    dc_bitstream, _ = encode_dc_diffs(dc_values, dc_table)
    ac_bitstream = ""
    for ac63 in ac_blocks:
        ac_bitstream += encode_ac_block(ac63, ac_table)

    payload = {
        "meta": {
            "width": w,
            "height": h,
            "padded_width": padded_w,
            "padded_height": padded_h,
            "block_size": 8,
            "color_space": "GRAY",
            "quality": quality,
            "quant_table_luma": q_luma.tolist(),
            "huffman_dc_bits": bits_dc_luma,
            "huffman_dc_vals": vals_dc_luma,
            "huffman_ac_bits": bits_ac_luma,
            "huffman_ac_vals": vals_ac_luma,
            "blocks_count": len(blocks),
        },
        "streams": {
            "dc": dc_bitstream,
            "ac": ac_bitstream,
        },
    }

    compressed_path = os.path.join(input_dir, "grey_compressed.json")
    with open(compressed_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    with open(compressed_path, "r", encoding="utf-8") as f:
        loaded = json.load(f)

    meta = loaded["meta"]
    dc_stream = loaded["streams"]["dc"]
    ac_stream = loaded["streams"]["ac"]

    dc_decode_table = build_huffman_table(meta["huffman_dc_bits"], meta["huffman_dc_vals"])
    ac_decode_table = build_huffman_table(meta["huffman_ac_bits"], meta["huffman_ac_vals"])
    dc_tree = build_decode_tree(dc_decode_table)
    ac_tree = build_decode_tree(ac_decode_table)

    decoded_dc, _ = decode_dc_values(dc_stream, meta["blocks_count"], dc_tree)

    pos = 0
    decoded_ac_blocks: list[list[int]] = []
    for _ in range(meta["blocks_count"]):
        ac63, pos = decode_ac_block(ac_stream, pos, ac_tree)
        decoded_ac_blocks.append(ac63)

    decoded_blocks: list[np.ndarray] = []
    qtable = np.array(meta["quant_table_luma"], dtype=np.float64)

    for i in range(meta["blocks_count"]):
        zz = [decoded_dc[i]] + decoded_ac_blocks[i]
        qcoeffs = inverse_zigzag_8x8(zz)
        coeffs = qcoeffs * qtable
        block = idct2_matrix(coeffs)
        decoded_blocks.append(block)

    restored = merge_blocks(
        decoded_blocks,
        meta["padded_height"],
        meta["padded_width"],
        meta["height"],
        meta["width"],
        8,
    )
    restored_u8 = np.clip(np.round(restored), 0, 255).astype(np.uint8)

    out_path = os.path.join(input_dir, "grey_decompressed.png")
    Image.fromarray(restored_u8).save(out_path)

    mse = float(np.mean((image.astype(np.float64) - restored_u8.astype(np.float64)) ** 2))

    print("Запись/чтение сжатых данных")
    print("Сохранены результаты:")
    print("- grey_compressed.json")
    print("- grey_decompressed.png")
    print(f"MSE после декомпрессии: {mse:.8f}")


if __name__ == "__main__":
    main()
