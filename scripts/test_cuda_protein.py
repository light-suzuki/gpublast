"""Check CUDA protein/translated searches against independently scored local alignments."""
import argparse
import gzip
import json
import math
import random
import re
import subprocess
import tempfile
from pathlib import Path

from Bio import Align
from Bio.Align import substitution_matrices
from Bio.Data import CodonTable
from Bio.Seq import Seq

AA = "ARNDCQEGHILKMFPSTWYV"
R = random.Random(124595)
MATRIX = substitution_matrices.load("BLOSUM62")
# The NCBI BLAST+ matrix scores unknowns at -1 against every non-stop.
for letter in MATRIX.alphabet:
    if letter != "*":
        MATRIX[letter, "X"] = MATRIX["X", letter] = -1
ALIGNER = Align.PairwiseAligner()
ALIGNER.mode = "local"
ALIGNER.substitution_matrix = MATRIX
ALIGNER.open_gap_score = -12
ALIGNER.extend_gap_score = -1


def dna(aa):
    codons = CodonTable.unambiguous_dna_by_id[1].back_table
    return "".join(codons[a] for a in aa)


def random_pep(n):
    return "".join(R.choices(AA, k=n))


def frames(seq, translate):
    if not translate:
        return {0: seq}
    out = {}
    for sign, strand in [(1, Seq(seq)), (-1, Seq(seq).reverse_complement())]:
        for i in range(3):
            n = (len(seq)-i)//3
            if n:
                out[sign*(i+1)] = str(strand[i:i+n*3].translate())
    return out


def coords(length, frame, first, last):
    if not frame:
        return first-1, last
    off = abs(frame)-1
    if frame < 0:
        first, last = length+1-first, length+1-last
    assert (first-1-off) % 3 == (last-off) % 3 == 0
    return (first-1-off)//3, (last-off)//3


def check(row, q, s):
    qf, sf = row["qframe"], row["sframe"]
    a, b = q[1][qf], s[1][sf]
    x, x1 = coords(q[0], qf, row["qstart"], row["qend"])
    y, y1 = coords(s[0], sf, row["sstart"], row["send"])
    assert 0 <= x < x1 <= len(a) and 0 <= y < y1 <= len(b)
    score = matches = mismatch = opens = length = 0
    for count, op in re.findall(r"(\d+)([=XID])", row["cigar"]):
        n = int(count)
        length += n
        if op in "ID":
            score -= 11+n
            opens += 1
        else:
            for i in range(n):
                u, v = a[x+i], b[y+i]
                assert (u == v) == (op == "=")
                score += MATRIX[u, v]
                matches += u == v
                mismatch += u != v
        if op != "D":
            x += n
        if op != "I":
            y += n
    assert (x, y) == (x1, y1)
    assert (length, mismatch, opens, score) == tuple(row[k] for k in ("length", "mismatch", "gapopen", "score")), row
    assert math.isclose(matches*100/length, row["pident"])
    assert math.isclose(100*(abs(row["qend"]-row["qstart"])+1)/q[0], row["qcovhsp"])


def write(path, seqs):
    with gzip.open(path, "wt") as fp:
        for name, seq in seqs.items():
            fp.write(f">{name}\n{seq}\n")


def exercise(run, task, queries, subjects, *, check_estimates=True):
    write(run.root / "q.fa.gz", queries)
    write(run.root / "s.fa.gz", subjects)
    q = {k: (len(v), frames(v, task in ("blastx", "tblastx"))) for k, v in queries.items()}
    s = {k: (len(v), frames(v, task in ("tblastn", "tblastx"))) for k, v in subjects.items()}
    expected = {(i, j): max(ALIGNER.score(a, b) for a in A.values() for b in B.values())
                for i, (_, A) in q.items() for j, (_, B) in s.items()}
    expected = {k: v for k, v in expected.items() if v > 0}
    common = [task, "-q", "q.fa.gz", "-d", "s.fa.gz", "--min-score", "1", "-N", "0", "--outfmt", "json"]
    result = json.loads(run(*common))
    seen = {}
    for row in result:
        i, j = row["qseqid"], row["sseqid"]
        check(row, q[i], s[j])
        assert (i, j) not in seen
        seen[i, j] = row["score"]
    assert seen == expected, (task, list(set(seen.items()) ^ set(expected.items()))[:10])
    if check_estimates:
        gpu = json.loads(run(*common, "--gpu-evalues"))
        assert len(gpu) == len(result)
        for left, right in zip(result, gpu):
            for key in ["evalue", "log10_evalue", "bitscore"]:
                assert math.isclose(left.pop(key), right.pop(key), rel_tol=1e-10, abs_tol=1e-300)
            assert left == right
    print(task, len(seen), "scores, frames, spans, CIGARs and statistics passed", flush=True)


def check_tblastx_strand_ties(run):
    # The palindrome encodes 24 W in both +1 and -1. Only -1 does so in the control.
    target = "TGG" * 24
    reverse = str(Seq(target).reverse_complement())
    write(run.root / "q.fa.gz", {"tied": target + reverse, "unique": reverse, "miss": "N" * 72})
    write(run.root / "s.fa.gz", {"ref": target})
    args = ["tblastx", "-q", "q.fa.gz", "-d", "s.fa.gz", "--fast", "--ungapped-cutoff", "38",
            "-N", "1", "--min-score", "1", "-e", "1e-5", "--outfmt", "json"]
    tied, unique = json.loads(run(*args, "--stats", "direct.json"))
    minus, _ = json.loads(run(*args, "--strand", "minus"))
    for row, name, frame in [(tied, "tied", 1), (minus, "tied", -1), (unique, "unique", -1)]:
        assert (row["qseqid"], row["sseqid"], row["qframe"], row["sframe"], row["score"]) == (
            name, "ref", frame, 1, 24 * MATRIX["W", "W"]), row
    direct = json.loads((run.root / "direct.json").read_bytes())
    assert direct["emitted_hits"] == 2 and "deferred_strand_ties" not in direct
    deferred = run(*args, "--internal-defer-strand-ties", "--stats", "deferred.json")
    assert json.loads(deferred) == [unique]
    stats = json.loads((run.root / "deferred.json").read_bytes())
    assert (stats["query_records"], stats["emitted_hits"], stats["deferred_strand_ties"]) == (3, 1, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=Path, required=True)
    binary = ap.parse_args().binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def run(*args, fail=False):
            r = subprocess.run([binary, *args], capture_output=True, cwd=root, timeout=120)
            assert (r.returncode != 0) == fail, (args, r.stderr[-1500:])
            if fail:
                assert not r.stdout
            return r.stdout

        run.root = root
        q = {f"n{n}": random_pep(n) for n in [1, 7, 8, 9, 31, 32, 33, 127, 128, 255, 256, 257, 512, 513, 1029]}
        s = {"perfect": q["n1029"], "mixed": "VVX*AAA" + random_pep(33), "unrelated": random_pep(73)}
        for n in [9, 32, 257, 513, 1029]:
            a = q["n"+str(n)]
            s[f"ins{n}"] = a[:n//2] + "CCCC" + a[n//2:]
            s[f"del{n}"] = a[:n//2] + a[n//2+3:]
        exercise(run, "blastp", q, s)
        proteins = {"q": random_pep(63), "b": random_pep(30)}
        target = proteins["q"]
        dnaseq = dna(target)
        nuc = {"pos1": dnaseq, "pos2": "C"+dnaseq+"AA", "pos3": "AA"+dnaseq+"T",
               "ambig": dnaseq[:12]+"NNN"+dnaseq[15:], "stop": dnaseq[:42]+"TAG"+dnaseq[45:]}
        nuc.update({k+"r": str(Seq(v).reverse_complement()) for k, v in list(nuc.items())[:3]})
        exercise(run, "blastx", nuc, proteins)
        exercise(run, "tblastn", proteins, nuc)
        exercise(run, "tblastx", {"q": nuc["pos3r"], "r": dnaseq}, nuc)
        run("tblastx", "-q", "q.fa.gz", "-d", "s.fa.gz", "-e", "nan", fail=True)
        run("blastp", "-q", "q.fa.gz", "-d", "s.fa.gz", "--strand", "plus", fail=True)
        check_tblastx_strand_ties(run)
        write(root / "q.fa.gz", {"q": target})
        write(root / "s.fa.gz", {"b": target, "a": target, "c": target[:40]})
        basic = ["blastp", "-q", "q.fa.gz", "-d", "s.fa.gz"]
        top = run(*basic, "-N", "1", "--outfmt", "6").splitlines()
        assert len(top) == 1 and top[0].split(b"\t")[1] == b"a" and len(top[0].split(b"\t")) == 12
        assert len(json.loads(run(*basic, "--outfmt", "json", "--min-coverage", "90"))) == 2
        assert not json.loads(run(*basic, "--outfmt", "json", "-e", "1e-200"))
        assert run(*basic, "--fast") == run(*basic)
        assert not json.loads(run(*basic, "--fast", "--ungapped-cutoff", "4096", "--outfmt", "json"))
        run(*basic, "--ungapped-cutoff", "1", fail=True)
        run(*basic, "--fast", "--ungapped-cutoff", "0", fail=True)
        run(*basic, "-o", "q.fa.gz", fail=True)
        run(*basic, "--max-hits", "2", fail=True)
        print("CUDA protein filters, limits and tie handling passed")
        # Equal raw scores in frames +1 and +2. Only the latter passes coverage.
        write(root / "q.fa.gz", {"q": "ACGTCTTATTTGCGGGATGACACAGCTTATGCTACGACTCGATTATCAAGCGAACGT"})
        write(root / "s.fa.gz", {"s": "TSYLRDDTAYAWWWWWWWWWWALIAGMAQLALRADYAAN"})
        translated = ["blastx", *basic[1:], "--outfmt", "json", "-N", "1"]
        hit, = json.loads(run(*translated, "--min-coverage", "80"))
        assert hit["qframe"] == 2 and hit["score"] == 57 and hit["qcovhsp"] > 89
        assert not json.loads(run(*translated, "--min-coverage", "100"))
        qref = "ARNDCQEGHI"*10
        write(root / "q.fa.gz", {"q": qref})
        write(root / "s.fa.gz", {f"s{i}": qref[:49] + "W" + qref[50:] for i in range(517)})
        assert not json.loads(run(*basic, "-N", "1", "--min-identity", "100", "--outfmt", "json"))
        # Cross two complete 32-bit candidate masks, including the sign bit.
        queries = {f"q{i}": random_pep(35 + i % 17) for i in range(68)}
        write(root / "q.fa.gz", queries)
        write(root / "s.fa.gz", {k: "EE" + v + "GY" for k, v in queries.items()})
        exact = run(*basic, "-N", "1", "--min-score", "90")
        assert len(exact.splitlines()) == 69
        assert run(*basic, "-N", "1", "--min-score", "90", "--fast") == exact
        # AAA is the only shared triplet. W/R scores -3, W/D -4 and I/V +3.
        # A drop of 15 can recover to 12 - 15 + 45 = 42. A drop of 16 stops.
        # Reverse both strings to test the other direction as well.
        for step in (1, -1):
            query = ("AAA" + "W" * 5 + "I" * 15)[::step]
            subjects = {"drop15": ("AAA" + "R" * 5 + "V" * 15)[::step],
                        "odd": ("AAA" + "R" * 5 + "V" * 14)[::step],
                        "even_stop": ("AAA" + "D" * 4 + "V" * 16)[::step],
                        "odd_stop": ("AAA" + "R" * 4 + "D" + "V" * 15)[::step]}
            write(root / "q.fa.gz", {"q": query})
            write(root / "s.fa.gz", subjects)
            for cutoff, want in ((12, set(subjects)), (13, {"odd", "drop15"}),
                                 (39, {"odd", "drop15"}), (42, {"drop15"}), (43, set())):
                data = run(*basic, "--min-score", "1", "--outfmt", "json",
                           "--fast", "--ungapped-cutoff", str(cutoff))
                assert {r["sseqid"] for r in json.loads(data)} == want, (step, cutoff, data)
        # One query fits in this last 32 KiB only if unused frame slots cost nothing.
        write(root / "q.fa.gz", {"q": "AAA"})
        write(root / "s.fa.gz", {"s": "W" * 1_015_800})
        assert not json.loads(run(*basic, "--fast", "--vram-mib", "1", "--outfmt", "json"))
        print("Translated frames, packed masks, scratch budget and exact X-drop boundaries passed")


if __name__ == "__main__":
    main()
