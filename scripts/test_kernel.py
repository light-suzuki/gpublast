#!/usr/bin/env python3
"""Compile the actual CUDA source as sequential C++; compare to a scalar oracle.
No GPU correctness/performance or Rust host compilation is implied.
"""
from __future__ import annotations
from bisect import bisect_left
import ctypes as C
import os
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
U8, U32, U64 = C.c_ubyte, C.c_uint, C.c_ulonglong


def pack(sequence: str) -> tuple[bytes, bytes]:
    packed, ambiguity = bytearray((len(sequence) + 3) // 4), bytearray((len(sequence) + 7) // 8)
    for i, base in enumerate(sequence.upper().replace("U", "T")):
        if base in "ACGT":
            packed[i // 4] |= "ACGT".index(base) << (6 - 2 * (i % 4))
        else:
            ambiguity[i // 8] |= 1 << (7 - i % 8)
    return bytes(packed), bytes(ambiguity)


def key(word: str) -> int:
    result = 0
    for base in word:
        result = (result << 2) | "ACGT".index(base)
    return result


class KernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        library = Path(cls.tmp.name) / "kernel.so"
        flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.environ.get("GPUBLAST_TEST_UBSAN") == "1" else []
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                        *flags, str(ROOT / "tests/cuda_emulation.cpp"), "-o", str(library)], check=True)
        cls.lib = C.CDLL(str(library))
        cls.lib.emulate.argtypes = [C.POINTER(U8), C.POINTER(U8), U64, U64, C.POINTER(U64),
                                    C.POINTER(U32), U32, U32, U64, U32, C.POINTER(U64),
                                    C.POINTER(U32), C.POINTER(U64), U32]
        cls.lib.emulate.restype = None
        cls.cases = 0

    @classmethod
    def tearDownClass(cls) -> None:
        print(f"kernel scalar-oracle comparisons: {cls.cases}")
        if os.name == "nt":
            # Windows holds an open image handle until the DLL is unloaded.
            from _ctypes import FreeLibrary
            FreeLibrary(cls.lib._handle)
            del cls.lib
        cls.tmp.cleanup()

    def compare(self, contigs: list[str], subject: int, words: list[str], k: int,
                tile: int, schedule: int = 0, initial_count: int = 0) -> None:
        packed, ambiguity = pack("".join(contigs))
        p, a = (U8 * len(packed))(*packed), (U8 * len(ambiguity))(*ambiguity)
        keys = sorted({key(w) for w in words if len(w) == k and set(w) <= set("ACGT")})
        key_array = (U64 * max(1, len(keys)))(*keys)
        bits = min(18, (max(1, len(keys)) - 1).bit_length()) + 2
        shift = max(0, 2 * k - bits)
        size = (1 << bits) + 1
        directory = (U32 * size)(*(bisect_left(keys, i << shift) for i in range(size)))
        normalized = contigs[subject].upper().replace("U", "T")
        offset = sum(map(len, contigs[:subject]))
        expected = [(i, keys.index(key(normalized[i:i + k]))) for i in range(max(0, len(normalized) - k + 1))
                    if set(normalized[i:i + k]) <= set("ACGT") and key(normalized[i:i + k]) in keys]
        actual = []
        total = max(0, len(normalized) - k + 1)
        sentinel = 0x123456789ABCDEF0
        expected_counts = [initial_count] * len(keys)
        counts = (U64 * (len(keys) + 2))(sentinel, *expected_counts, sentinel)
        for _, word_id in expected:
            expected_counts[word_id] += 1
        for start in range(0, max(1, total), tile):
            n = min(tile, total - start)
            rows = (U64 * (n + 2))()
            rows[0] = rows[n + 1] = sentinel
            count = U32()
            self.lib.emulate(p, a, offset, len(normalized), key_array, directory, shift, k, start, n,
                             C.cast(C.byref(rows, C.sizeof(U64)), C.POINTER(U64)), C.byref(count),
                             C.cast(C.byref(counts, C.sizeof(U64)), C.POINTER(U64)), schedule)
            self.assertLessEqual(count.value, n)
            self.assertEqual([rows[0], rows[n + 1]], [sentinel] * 2)
            for row in rows[1:count.value + 1]:
                self.assertLess(row & 0xffffffff, n)
                actual.append((start + (row & 0xffffffff), row >> 32))
        self.assertEqual(sorted(actual), expected)
        self.assertEqual(list(counts), [sentinel, *expected_counts, sentinel])
        type(self).cases += 1

    def test_histogram_across_tiles_and_u32_boundary(self) -> None:
        for initial in [0, (1 << 32) - 1]:
            self.compare(["GGT", "A" * 40 + "N" + "C" * 33], 1, ["AA", "CC", "TT"],
                         2, 7, schedule=503, initial_count=initial)

    def test_random_dictionary_and_contig_offsets(self) -> None:
        rng = random.Random(20261002)
        for _ in range(800):
            k = rng.randint(1, 32)
            contigs = ["".join(rng.choices("ACGTNacgtu", k=rng.randint(1, 200))) for _ in range(3)]
            subject = rng.randrange(3)
            source = contigs[subject].upper().replace("U", "T")
            words = [source[i:i + k] for i in range(max(0, len(source) - k + 1))]
            words += ["".join(rng.choices("ACGT", k=k)) for _ in range(10)]
            self.compare(contigs, subject, words, k, rng.randint(1, 100), rng.randrange(1000))

    def test_repeats_all_positions_and_scheduling(self) -> None:
        for k in [1, 2, 11, 31, 32]:
            for tile in [1, 3, 17, 256, 1000]:
                for schedule in [0, 17, 1729]:
                    self.compare(["NNN", "A" * 300, "TTT"], 1, ["A" * k] * 4, k, tile, schedule)

    def test_maximum_key_and_byte_boundaries(self) -> None:
        for offset in range(9):
            self.compare(["N" * offset, "T" * 40], 1, ["T" * 32], 32, 3)

    def test_packed_window_and_tail(self) -> None:
        rng = random.Random(411)
        for offset in range(8):
            for k in range(1, 33):
                source = "".join(rng.choices("ACGT", k=112))
                words = [source[i:i + k] for i in range(len(source) - k + 1)]
                self.compare(["N" * offset, source], 1, words, k, 13)
                # The ambiguity bit can land in the fifth byte of a window.
                masked = source[:31] + "N" + source[32:79] + "N" + source[80:]
                self.compare(["N" * offset, masked], 1, words, k, 17)

    def test_shared_prefix_and_nonmembers(self) -> None:
        suffixes = ["AAAA", "AAAT", "AACA", "CGAT", "TCGA", "TTTT"]
        words = ["T" * 28 + tail for tail in suffixes]
        self.compare(["N".join(words) + "T" * 28 + "AACC" + "T" * 40], 0, words, 32, 29)

    def test_ambiguous_words_do_not_match(self) -> None:
        self.compare(["ACGTNACGTRACGT"], 0, ["ACGT", "CGTA", "GTAC", "TACG"], 4, 3)

    def test_empty_dictionary_short_contig_and_no_crossing(self) -> None:
        self.compare(["AAA", "CCC"], 0, ["AAAC"], 4, 2)
        self.compare(["ACGTACGT"], 0, [], 4, 3)
        self.compare(["AAA", "CCCCC"], 1, ["AAAC", "AACC", "ACCC"], 4, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
