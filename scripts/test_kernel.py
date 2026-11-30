#!/usr/bin/env python3
"""Compile the actual CUDA source as sequential C++; compare to a scalar oracle.
No GPU correctness/performance or Rust host compilation is implied.
"""
from __future__ import annotations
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
        cls.lib.emulate.argtypes = [C.POINTER(U8), C.POINTER(U8), U64, U64, C.POINTER(U64), U64,
                                   U32, U64, U32, C.POINTER(U64), C.POINTER(U64), C.POINTER(U32), U32]
        cls.lib.emulate.restype = None
        cls.cases = 0

    @classmethod
    def tearDownClass(cls) -> None:
        print(f"kernel scalar-oracle comparisons: {cls.cases}")
        cls.tmp.cleanup()

    def compare(self, contigs: list[str], subject: int, words: list[str], k: int,
                tile: int, schedule: int = 0) -> None:
        packed, ambiguity = pack("".join(contigs))
        p, a = (U8 * len(packed))(*packed), (U8 * len(ambiguity))(*ambiguity)
        keys = sorted({key(w) for w in words if len(w) == k and set(w) <= set("ACGT")})
        key_array = (U64 * max(1, len(keys)))(*keys)
        normalized = contigs[subject].upper().replace("U", "T")
        offset = sum(map(len, contigs[:subject]))
        expected = [(i, keys.index(key(normalized[i:i + k]))) for i in range(max(0, len(normalized) - k + 1))
                    if set(normalized[i:i + k]) <= set("ACGT") and key(normalized[i:i + k]) in keys]
        actual = []
        total = max(0, len(normalized) - k + 1)
        for start in range(0, max(1, total), tile):
            n = min(tile, total - start)
            sentinel = 0x123456789ABCDEF0
            pos, ids = (U64 * (n + 2))(), (U64 * (n + 2))()
            for array in [pos, ids]:
                array[0] = array[n + 1] = sentinel
            count = U32()
            self.lib.emulate(p, a, offset, len(normalized), key_array, len(keys), k, start, n,
                             C.cast(C.byref(pos, C.sizeof(U64)), C.POINTER(U64)),
                             C.cast(C.byref(ids, C.sizeof(U64)), C.POINTER(U64)), C.byref(count), schedule)
            self.assertLessEqual(count.value, n)
            self.assertEqual([pos[0], pos[n + 1], ids[0], ids[n + 1]], [sentinel] * 4)
            actual.extend((pos[i + 1], ids[i + 1]) for i in range(count.value))
        self.assertEqual(sorted(actual), expected)
        type(self).cases += 1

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

    def test_ambiguous_words_do_not_match(self) -> None:
        self.compare(["ACGTNACGTRACGT"], 0, ["ACGT", "CGTA", "GTAC", "TACG"], 4, 3)

    def test_empty_dictionary_short_contig_and_no_crossing(self) -> None:
        self.compare(["AAA", "CCC"], 0, ["AAAC"], 4, 2)
        self.compare(["ACGTACGT"], 0, [], 4, 3)
        self.compare(["AAA", "CCCCC"], 1, ["AAAC", "AACC", "ACCC"], 4, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
