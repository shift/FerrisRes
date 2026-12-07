#!/usr/bin/env python3
"""Independent reference dequantiser for GGML IQ3_XXS.

This script intentionally shares no code with the Rust implementation in
``src/model/gguf.rs``. It exists so the Rust dequantiser can be checked against
a second, from-scratch implementation of the llama.cpp spec.

Tables are copied verbatim from llama.cpp ``ggml/src/ggml-common.h`` (master @
5bc3f57a4c96b5dc1e3537404643a969db190c2e, fetched 2026-12-07):
``iq3xxs_grid`` (256 x u32), ``ksigns_iq2xs`` (128 x u8)
and ``kmask_iq2xs`` (8 x u8).

Block layout (98 bytes, 256 values):
    d[2]      f16 super-block scale
    qs[96]    64 grid-index bytes + 8 little-endian aux32 words

Usage:
    python3 scripts/iq3_ref.py --self-test
    python3 scripts/iq3_ref.py --block <hex-98-bytes>
    python3 scripts/iq3_ref.py --gguf-block <model.gguf>
    python3 scripts/iq3_ref.py --golden
"""

import argparse
import json
import struct
import sys

QK_K = 256

IQ3XXS_GRID = [
    0x04040404, 0x04040414, 0x04040424, 0x04040C0C, 0x04040C1C, 0x04040C3E, 0x04041404, 0x04041414,
    0x04041C0C, 0x04042414, 0x04043E1C, 0x04043E2C, 0x040C040C, 0x040C041C, 0x040C0C04, 0x040C0C14,
    0x040C140C, 0x040C142C, 0x040C1C04, 0x040C1C14, 0x040C240C, 0x040C2C24, 0x040C3E04, 0x04140404,
    0x04140414, 0x04140424, 0x04140C0C, 0x04141404, 0x04141414, 0x04141C0C, 0x04141C1C, 0x04141C3E,
    0x04142C0C, 0x04142C3E, 0x04143E2C, 0x041C040C, 0x041C043E, 0x041C0C04, 0x041C0C14, 0x041C142C,
    0x041C3E04, 0x04240C1C, 0x04241C3E, 0x04242424, 0x04242C3E, 0x04243E1C, 0x04243E2C, 0x042C040C,
    0x042C043E, 0x042C1C14, 0x042C2C14, 0x04341C2C, 0x04343424, 0x043E0C04, 0x043E0C24, 0x043E0C34,
    0x043E241C, 0x043E340C, 0x0C04040C, 0x0C04041C, 0x0C040C04, 0x0C040C14, 0x0C04140C, 0x0C04141C,
    0x0C041C04, 0x0C041C14, 0x0C041C24, 0x0C04243E, 0x0C042C04, 0x0C0C0404, 0x0C0C0414, 0x0C0C0C0C,
    0x0C0C1404, 0x0C0C1414, 0x0C14040C, 0x0C14041C, 0x0C140C04, 0x0C140C14, 0x0C14140C, 0x0C141C04,
    0x0C143E14, 0x0C1C0404, 0x0C1C0414, 0x0C1C1404, 0x0C1C1C0C, 0x0C1C2434, 0x0C1C3434, 0x0C24040C,
    0x0C24042C, 0x0C242C04, 0x0C2C1404, 0x0C2C1424, 0x0C2C2434, 0x0C2C3E0C, 0x0C34042C, 0x0C3E1414,
    0x0C3E2404, 0x14040404, 0x14040414, 0x14040C0C, 0x14040C1C, 0x14041404, 0x14041414, 0x14041434,
    0x14041C0C, 0x14042414, 0x140C040C, 0x140C041C, 0x140C042C, 0x140C0C04, 0x140C0C14, 0x140C140C,
    0x140C1C04, 0x140C341C, 0x140C343E, 0x140C3E04, 0x14140404, 0x14140414, 0x14140C0C, 0x14140C3E,
    0x14141404, 0x14141414, 0x14141C3E, 0x14142404, 0x14142C2C, 0x141C040C, 0x141C0C04, 0x141C0C24,
    0x141C3E04, 0x141C3E24, 0x14241C2C, 0x14242C1C, 0x142C041C, 0x142C143E, 0x142C240C, 0x142C3E24,
    0x143E040C, 0x143E041C, 0x143E0C34, 0x143E242C, 0x1C04040C, 0x1C040C04, 0x1C040C14, 0x1C04140C,
    0x1C04141C, 0x1C042C04, 0x1C04342C, 0x1C043E14, 0x1C0C0404, 0x1C0C0414, 0x1C0C1404, 0x1C0C1C0C,
    0x1C0C2424, 0x1C0C2434, 0x1C14040C, 0x1C14041C, 0x1C140C04, 0x1C14142C, 0x1C142C14, 0x1C143E14,
    0x1C1C0C0C, 0x1C1C1C1C, 0x1C241C04, 0x1C24243E, 0x1C243E14, 0x1C2C0404, 0x1C2C0434, 0x1C2C1414,
    0x1C2C2C2C, 0x1C340C24, 0x1C341C34, 0x1C34341C, 0x1C3E1C1C, 0x1C3E3404, 0x24040424, 0x24040C3E,
    0x24041C2C, 0x24041C3E, 0x24042C1C, 0x24042C3E, 0x240C3E24, 0x24141404, 0x24141C3E, 0x24142404,
    0x24143404, 0x24143434, 0x241C043E, 0x241C242C, 0x24240424, 0x24242C0C, 0x24243424, 0x242C142C,
    0x242C241C, 0x242C3E04, 0x243E042C, 0x243E0C04, 0x243E0C14, 0x243E1C04, 0x2C040C14, 0x2C04240C,
    0x2C043E04, 0x2C0C0404, 0x2C0C0434, 0x2C0C1434, 0x2C0C2C2C, 0x2C140C24, 0x2C141C14, 0x2C143E14,
    0x2C1C0414, 0x2C1C2C1C, 0x2C240C04, 0x2C24141C, 0x2C24143E, 0x2C243E14, 0x2C2C0414, 0x2C2C1C0C,
    0x2C342C04, 0x2C3E1424, 0x2C3E2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340C140C,
    0x340C340C, 0x34140C3E, 0x34143424, 0x341C1C04, 0x341C1C34, 0x34242424, 0x342C042C, 0x342C2C14,
    0x34341C1C, 0x343E041C, 0x343E140C, 0x3E04041C, 0x3E04042C, 0x3E04043E, 0x3E040C04, 0x3E041C14,
    0x3E042C14, 0x3E0C1434, 0x3E0C2404, 0x3E140C14, 0x3E14242C, 0x3E142C14, 0x3E1C0404, 0x3E1C0C2C,
    0x3E1C1C1C, 0x3E1C3404, 0x3E24140C, 0x3E24240C, 0x3E2C0404, 0x3E2C0414, 0x3E2C1424, 0x3E341C04,
]

KSIGNS_IQ2XS = [
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
]

KMASK_IQ2XS = [1, 2, 4, 8, 16, 32, 64, 128]


def f16_to_f32(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def dequantize_block(block):
    """Dequantise exactly one 98-byte IQ3_XXS block to 256 floats."""
    if len(block) != 98:
        raise ValueError("IQ3_XXS block must be 98 bytes, got %d" % len(block))
    d = f16_to_f32(struct.unpack_from("<H", block, 0)[0])
    qs = block[2:98]
    scales_and_signs = qs[64:96]
    out = [0.0] * QK_K
    for ib32 in range(8):
        aux32 = struct.unpack_from("<I", scales_and_signs, 4 * ib32)[0]
        db = d * (0.5 + (aux32 >> 28)) * 0.5
        for l in range(4):
            signs = KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127]
            grid1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l]].to_bytes(4, "little")
            grid2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1]].to_bytes(4, "little")
            y = 32 * ib32 + 8 * l
            for j in range(4):
                out[y + j] = db * grid1[j] * (-1.0 if signs & KMASK_IQ2XS[j] else 1.0)
                out[y + j + 4] = db * grid2[j] * (
                    -1.0 if signs & KMASK_IQ2XS[j + 4] else 1.0
                )
    return out


def dequantize_row(raw, n_elements):
    if n_elements % QK_K != 0:
        raise ValueError("element count must be a multiple of 256")
    out = []
    for b in range(n_elements // QK_K):
        out.extend(dequantize_block(raw[b * 98:(b + 1) * 98]))
    return out


# ---------------------------------------------------------------------------
# Deterministic golden vector shared with the Rust test
# ---------------------------------------------------------------------------

def golden_block():
    """Hand-picked block exercising all sign groups and every scale nibble.

    * ``d = 0.75`` (exactly representable in f16).
    * qs index byte i = ``(13*i + 5) & 0xff`` so grid lookups vary per lane.
    * aux32 word i = ``(i << 28) | ((0x01234567 * (i + 1)) & 0x0fffffff)``
      which covers scales 0..7 and all four 7-bit sign groups per word.
    """
    raw = bytearray(98)
    struct.pack_into("<H", raw, 0, 0x3A00)  # f16(0.75)
    for i in range(64):
        raw[2 + i] = (13 * i + 5) & 0xFF
    for i in range(8):
        aux = ((i & 0x7) << 28) | ((0x01234567 * (i + 1)) & 0x0FFFFFFF)
        struct.pack_into("<I", raw, 2 + 64 + 4 * i, aux)
    return bytes(raw)


# ---------------------------------------------------------------------------
# Minimal GGUF parser: only enough to locate an IQ3_XXS tensor block
# ---------------------------------------------------------------------------

def _read(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError("truncated GGUF")
    return b


def _u32(f):
    return struct.unpack("<I", _read(f, 4))[0]


def _u64(f):
    return struct.unpack("<Q", _read(f, 8))[0]


def _string(f):
    n = _u64(f)
    return _read(f, n).decode("utf-8", errors="replace")


def _skip_value(f, t):
    """Skip a GGUF metadata value; returns (alignment, maybe)."""
    if t in (0, 1, 7):
        _read(f, 1)
    elif t in (2, 3):
        _read(f, 2)
    elif t in (4, 5, 6):
        _read(f, 4)
    elif t in (10, 11, 12):
        _read(f, 8)
    elif t == 8:
        _string(f)
    elif t == 9:
        elem = _u32(f)
        n = _u64(f)
        for _ in range(n):
            _skip_value(f, elem)
    else:
        raise ValueError("unknown GGUF metadata type %d" % t)


def _metadata_value(f, t):
    """Read a metadata value and return a Python value (scalars/strings)."""
    if t in (0, 1, 7):
        return _read(f, 1)[0]
    if t in (2, 3):
        return struct.unpack("<H", _read(f, 2))[0]
    if t == 4:
        return _u32(f)
    if t == 5:
        return struct.unpack("<i", _read(f, 4))[0]
    if t == 6:
        return struct.unpack("<f", _read(f, 4))[0]
    if t == 8:
        return _string(f)
    if t in (10, 11, 12):
        return struct.unpack("<Q", _read(f, 8))[0]
    if t == 9:
        elem = _u32(f)
        n = _u64(f)
        return [_metadata_value(f, elem) for _ in range(n)]
    raise ValueError("unknown GGUF metadata type %d" % t)


def find_iq3xxs_block(path):
    with open(path, "rb") as f:
        if _read(f, 4) != b"GGUF":
            raise ValueError("not a GGUF file: %s" % path)
        version = _u32(f)
        if version < 2 or version > 3:
            raise ValueError("unsupported GGUF version %d" % version)
        tensor_count = _u64(f)
        kv_count = _u64(f)
        alignment = 32
        for _ in range(kv_count):
            key = _string(f)
            vtype = _u32(f)
            value = _metadata_value(f, vtype)
            if key == "general.alignment" and isinstance(value, int):
                alignment = value
        infos = []
        for _ in range(tensor_count):
            name = _string(f)
            n_dims = _u32(f)
            dims = [_u64(f) for _ in range(n_dims)]
            ggml_type = _u32(f)
            offset = _u64(f)
            infos.append((name, ggml_type, dims, offset))
        pos = f.tell()
        data_offset = (pos + alignment - 1) // alignment * alignment
        for name, ggml_type, dims, offset in infos:
            if ggml_type == 18:
                n = 1
                for d in dims:
                    n *= d
                if n % QK_K != 0:
                    continue
                abs_off = data_offset + offset
                f.seek(abs_off)
                block = _read(f, 98)
                return {
                    "name": name,
                    "dims": dims,
                    "type": ggml_type,
                    "data_offset": data_offset,
                    "offset": abs_off,
                    "hex": block.hex(),
                }
    raise LookupError("no IQ3_XXS tensor found in %s" % path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def self_test():
    assert len(IQ3XXS_GRID) == 256, len(IQ3XXS_GRID)
    assert len(KSIGNS_IQ2XS) == 128, len(KSIGNS_IQ2XS)
    assert len(KMASK_IQ2XS) == 8, len(KMASK_IQ2XS)
    assert IQ3XXS_GRID[0] == 0x04040404
    assert IQ3XXS_GRID[255] == 0x3E341C04
    assert KSIGNS_IQ2XS[0] == 0 and KSIGNS_IQ2XS[127] == 255

    block = golden_block()
    assert len(block) == 98
    vals = dequantize_block(block)
    assert len(vals) == 256

    # Every lane must be non-zero and every scale nibble must appear.
    assert all(v != 0.0 for v in vals)
    scales = {(struct.unpack_from("<I", block, 2 + 64 + 4 * i)[0] >> 28) for i in range(8)}
    assert scales == set(range(8)), scales

    # Sign coverage: each of the eight sign masks must be used by some group.
    signs_used = set()
    for ib32 in range(8):
        aux = struct.unpack_from("<I", block, 2 + 64 + 4 * ib32)[0]
        for l in range(4):
            signs_used.add(KSIGNS_IQ2XS[(aux >> (7 * l)) & 127])
    assert len(signs_used) >= 8

    # Multi-block row: second block uses d=2.0 vs 0.75, so it scales by 8/3.
    raw = block + bytearray([0x00, 0x40]) + block[2:]  # f16(2.0)
    multi = dequantize_row(raw, 512)
    assert len(multi) == 512
    factor = 2.0 / 0.75
    for i in range(256):
        assert abs(multi[256 + i] - factor * vals[i]) < 1e-4

    # Deliberate mismatch must be caught by the comparison the Rust test uses.
    bad = list(vals)
    bad[0] += 1.0
    assert any(abs(a - b) > 1e-4 for a, b in zip(bad, vals))

    print("iq3_ref self-test: OK (tables 256/128/8, golden 256 values, multi-block)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--golden", action="store_true")
    g.add_argument("--block", help="hex of one 98-byte IQ3_XXS block")
    g.add_argument("--gguf-block", metavar="PATH")
    args = ap.parse_args(argv)

    if args.self_test:
        self_test()
        return 0
    if args.golden:
        block = golden_block()
        print(json.dumps({"hex": block.hex(), "values": dequantize_block(block)}))
        return 0
    if args.block:
        block = bytes.fromhex(args.block)
        print(json.dumps(dequantize_block(block)))
        return 0
    info = find_iq3xxs_block(args.gguf_block)
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
