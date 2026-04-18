from __future__ import annotations


def dc_difference_encode(dc_values: list[int]) -> list[int]:
    if not dc_values:
        return []

    diffs = [dc_values[0]]
    for i in range(1, len(dc_values)):
        diffs.append(dc_values[i] - dc_values[i - 1])
    return diffs


def rle_ac_encode(ac_values: list[int]) -> list[tuple[int, int]]:
    encoded: list[tuple[int, int]] = []
    zero_run = 0

    for value in ac_values:
        if value == 0:
            zero_run += 1
            continue

        while zero_run > 15:
            encoded.append((15, 0))
            zero_run -= 16

        encoded.append((zero_run, value))
        zero_run = 0

    if zero_run > 0:
        encoded.append((0, 0))

    return encoded


def main() -> None:
    dc_values = [120, 123, 125, 124, 130, 130, 128]
    dc_diffs = dc_difference_encode(dc_values)

    ac_values = [
        5, 0, 0, -3, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]

    rle_codes = rle_ac_encode(ac_values)

    print("\nРазностное кодирование DC")
    print(f"Вход: {dc_values}")
    print(f"Выход: {dc_diffs}")

    print("\nRLE-кодирование AC")
    print(f"Длина входа AC: {len(ac_values)}")
    print(f"Выходные RLE-коды: {rle_codes}")

if __name__ == "__main__":
    main()
