from __future__ import annotations


def dc_difference_encode(dc_values: list[int]) -> list[int]:
    if not dc_values:
        return []

    diffs = [dc_values[0]]
    for i in range(1, len(dc_values)):
        diffs.append(dc_values[i] - dc_values[i - 1])
    return diffs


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


def vli_encode_dc(dc_diffs: list[int]) -> list[tuple[int, str]]:
    encoded: list[tuple[int, str]] = []
    for diff in dc_diffs:
        size = magnitude_category(diff)
        bits = value_to_vli_bits(diff)
        encoded.append((size, bits))
    return encoded


def rle_vli_encode_ac(ac_values: list[int]) -> list[tuple[int, int, str]]:
    encoded: list[tuple[int, int, str]] = []
    zero_run = 0

    for value in ac_values:
        if value == 0:
            zero_run += 1
            continue

        while zero_run > 15:
            # ZRL (15,0)
            encoded.append((15, 0, ""))
            zero_run -= 16

        size = magnitude_category(value)
        bits = value_to_vli_bits(value)
        encoded.append((zero_run, size, bits))
        zero_run = 0

    if zero_run > 0:
        # EOB (0,0)
        encoded.append((0, 0, ""))

    return encoded


def main() -> None:
    dc_values = [120, 123, 125, 124, 130, 130, 128]
    dc_diffs = dc_difference_encode(dc_values)
    dc_vli = vli_encode_dc(dc_diffs)

    ac_values = [
        5, 0, 0, -3, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]

    ac_rle_vli = rle_vli_encode_ac(ac_values)

    print("\nVLI для DC (после разностного кодирования)")
    print(f"DC: {dc_values}")
    print(f"DC diff: {dc_diffs}")
    print("DC VLI (SIZE, BITS):")
    print(dc_vli)

    print("\nRLE+VLI для AC")
    print(f"Длина AC входа: {len(ac_values)}")
    print("AC коды (RUN, SIZE, BITS):")
    print(ac_rle_vli)
    print("Примечание: (15,0,'') = ZRL, (0,0,'') = EOB")


if __name__ == "__main__":
    main()
