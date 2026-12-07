#!/usr/bin/env python3
"""Independent IQ2 dequantization reference for FerrisRes tests.

Reads the grid/sign tables directly from llama.cpp's `ggml-common.h`, then
implements the reference `dequantize_row_iq2_{xxs,xs,s}` loops in Python.
The Rust unit tests hard-code these golden values; this script documents how
they were produced and can regenerate them.

Usage:
    python3 scripts/iq2_ref.py [--source PATH]

Default source: /tmp/llama-b13016/ggml/src/ggml-common.h
"""

import argparse
import re
import struct

DEFAULT_SOURCE = "/tmp/llama-b13016/ggml/src/ggml-common.h"


def load_tables(path):
    src = open(path, encoding="utf-8").read()

    def table(name):
        match = re.search(
            r"GGML_TABLE_BEGIN\([^,]+,\s*" + name + r",\s*(\d+)\)(.*?)"
            r"GGML_TABLE_END\(\)",
            src,
            re.S,
        )
        if not match:
            raise SystemExit(f"table {name} not found in {path}")
        values = [
            int(token, 0)
            for token in re.findall(r"0x[0-9a-fA-F]+|\b\d+\b", match.group(2))
        ]
        declared = int(match.group(1))
        if len(values) != declared:
            raise SystemExit(f"{name}: parsed {len(values)}, want {declared}")
        return values

    return {
        "xxs_grid": table("iq2xxs_grid"),
        "xs_grid": table("iq2xs_grid"),
        "s_grid": table("iq2s_grid"),
        "signs": table("ksigns_iq2xs"),
        "kmask": table("kmask_iq2xs"),
    }


def f16(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def f32(value):
    """Round to f32, matching one C float operation."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def grid_bytes(table, index):
    """Little-endian bytes of a u64 grid entry (the reference's uint8_t cast)."""
    return [(table[index] >> (8 * j)) & 0xFF for j in range(8)]


def dequant_iq2_xxs(block, tables):
    assert len(block) == 66
    d = f16(struct.unpack_from("<H", block, 0)[0])
    out = []
    for ib32 in range(8):
        qs = 2 + 8 * ib32
        idx_word, sign_word = struct.unpack_from("<II", block, qs)
        db = f32(f32(d * f32(0.5 + (sign_word >> 28))) * 0.25)
        for l in range(4):
            idx = (idx_word >> (8 * l)) & 0xFF
            signs = tables["signs"][(sign_word >> (7 * l)) & 127]
            for j, g in enumerate(grid_bytes(tables["xxs_grid"], idx)):
                sign = -1.0 if signs & tables["kmask"][j] else 1.0
                out.append(f32(f32(db * float(g)) * sign))
    return out


def dequant_iq2_xs(block, tables):
    assert len(block) == 74
    d = f16(struct.unpack_from("<H", block, 0)[0])
    scales = block[66:74]
    out = []
    for ib32 in range(8):
        low, high = scales[ib32] & 0xF, scales[ib32] >> 4
        db = [
            f32(f32(d * f32(0.5 + low)) * 0.25),
            f32(f32(d * f32(0.5 + high)) * 0.25),
        ]
        for l in range(4):
            q = struct.unpack_from("<H", block, 2 + 2 * (4 * ib32 + l))[0]
            idx = q & 511
            signs = tables["signs"][q >> 9]
            dl = db[0 if l < 2 else 1]
            for j, g in enumerate(grid_bytes(tables["xs_grid"], idx)):
                sign = -1.0 if signs & tables["kmask"][j] else 1.0
                out.append(f32(f32(dl * float(g)) * sign))
    return out


def dequant_iq2_s(block, tables):
    assert len(block) == 82
    d = f16(struct.unpack_from("<H", block, 0)[0])
    qs, qh, scales = block[2:66], block[66:74], block[74:82]
    out = []
    for ib32 in range(8):
        low, high = scales[ib32] & 0xF, scales[ib32] >> 4
        db = [
            f32(f32(d * f32(0.5 + low)) * 0.25),
            f32(f32(d * f32(0.5 + high)) * 0.25),
        ]
        for l in range(4):
            idx = qs[4 * ib32 + l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)
            sign_mask = qs[32 + 4 * ib32 + l]
            dl = db[0 if l < 2 else 1]
            for j, g in enumerate(grid_bytes(tables["s_grid"], idx)):
                sign = -1.0 if sign_mask & tables["kmask"][j] else 1.0
                out.append(f32(f32(dl * float(g)) * sign))
    return out


def golden_blocks():
    """Hand-built blocks used by the Rust unit tests."""
    signs = [
        [0, 0, 0, 0],
        [1, 2, 3, 127],
        [64, 65, 126, 127],
        [4, 8, 16, 32],
        [33, 66, 99, 100],
        [5, 10, 20, 40],
        [80, 100, 120, 127],
        [127, 63, 31, 15],
    ]

    # IQ2_XXS: 8-bit grid indices, 7-bit sign indices, 4-bit scale.
    xxs_idx = [
        [0, 1, 2, 3],
        [255, 128, 42, 7],
        [10, 20, 30, 40],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15],
        [16, 17, 18, 19],
        [20, 21, 22, 23],
    ]
    xxs_scales = [0, 2, 7, 1, 15, 3, 8, 0]
    xxs = bytearray(66)
    struct.pack_into("<H", xxs, 0, 0x3C00)
    for ib32 in range(8):
        idx_word = sum(xxs_idx[ib32][l] << (8 * l) for l in range(4))
        sign_word = sum(signs[ib32][l] << (7 * l) for l in range(4))
        sign_word |= xxs_scales[ib32] << 28
        struct.pack_into("<II", xxs, 2 + 8 * ib32, idx_word, sign_word)

    # IQ2_XS: 9-bit grid indices, 7-bit sign indices, 8 scale bytes.
    xs_idx = [
        [0, 1, 2, 3],
        [511, 256, 100, 7],
        [10, 20, 30, 40],
        [4, 5, 6, 7],
        [500, 501, 502, 503],
        [8, 9, 10, 11],
        [12, 13, 14, 15],
        [255, 127, 63, 31],
    ]
    scale_bytes = [0x00, 0x21, 0x73, 0x15, 0xFE, 0x48, 0xBF, 0x0A]
    xs = bytearray(struct.pack("<H", 0x3C00))
    for ib32 in range(8):
        for l in range(4):
            xs += struct.pack("<H", xs_idx[ib32][l] | (signs[ib32][l] << 9))
    xs += bytes(scale_bytes)

    # IQ2_S: 8-bit low + 2-bit high grid index, 8-bit sign masks,
    # 8 scale bytes.
    low = [
        [0, 1, 2, 3],
        [0, 1, 2, 3],
        [255, 128, 42, 7],
        [4, 5, 6, 7],
        [200, 201, 202, 203],
        [8, 9, 10, 11],
        [12, 13, 14, 15],
        [100, 150, 200, 250],
    ]
    high = [
        [0, 0, 0, 0],
        [3, 2, 1, 0],
        [0, 1, 2, 3],
        [3, 3, 3, 3],
        [1, 0, 1, 0],
        [2, 2, 2, 2],
        [0, 1, 2, 3],
        [1, 2, 3, 0],
    ]
    qs, qh = bytearray(), bytearray()
    for ib32 in range(8):
        qs += bytes(low[ib32])
        qh.append(sum(high[ib32][l] << (2 * l) for l in range(4)))
    for ib32 in range(8):
        qs += bytes(signs[ib32])
    iq2s = bytearray(struct.pack("<H", 0x3C00)) + qs + qh + bytes(scale_bytes)

    return {"iq2_xxs": bytes(xxs), "iq2_xs": bytes(xs), "iq2_s": bytes(iq2s)}


def bits(values):
    return [struct.unpack("<I", struct.pack("<f", v))[0] for v in values]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    args = parser.parse_args()

    tables = load_tables(args.source)
    blocks = golden_blocks()
    refs = {
        "iq2_xxs": dequant_iq2_xxs(blocks["iq2_xxs"], tables),
        "iq2_xs": dequant_iq2_xs(blocks["iq2_xs"], tables),
        "iq2_s": dequant_iq2_s(blocks["iq2_s"], tables),
    }
    for name, block in blocks.items():
        print(f"{name} block ({len(block)} bytes): {block.hex()}")
        vals = refs[name]
        print(f"{name} values: {len(vals)}")
        print(" ".join(f"{b:08x}" for b in bits(vals)))


if __name__ == "__main__":
    main()
