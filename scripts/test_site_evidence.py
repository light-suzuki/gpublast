"""Synthetic end-to-end comparison against direct Primer3 calls."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import primer3
from site_evidence import gap_check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    annotate = [sys.executable, Path(__file__).with_name("site_evidence.py")]
    rng = random.Random(29)
    p, r = ["".join(rng.choices("ACGT", k=20)) for _ in range(2)]
    opposite = p.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    terminal = p[:-1] + ("C" if p[-1] != "C" else "G")
    shifted = p[:2] + p[3:]
    longer = p[:2] + "T" + p[2:]
    assert gap_check(p, "G" + shifted, None)["shorter_reference"]["edits"] == 1
    assert gap_check(p, longer[1:], longer[0])["longer_reference"]["edits"] == 1
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fasta = root / "reference.fa"
        fasta.write_text(f">plus\n{p}\n>minus\n{opposite}T\n>terminal\n{terminal}\n"
                         f">unknown\nN{p[1:]}\n>gap\n{longer}\n")
        db = root / "db"
        subprocess.run([binary, "db", "build", "-i", fasta, "-o", db], check=True)
        pairs = root / "pairs.tsv"
        pairs.write_text(f"synthetic\t{p}\t{r}\n")
        base = [binary, "primer", "--db", db, "--primers", pairs]

        def scan(label, backend, *options):
            sites = root / (label + ".tsv")
            subprocess.run([*base, "--backend", backend, "--sites", sites, *options],
                           check=True, capture_output=True)
            return sites.read_bytes()

        baseline = scan("original", "cpu")
        context = root / "context.jsonl"
        assert scan("annotated", "cpu", "--site-context", context) == baseline
        for backend in (["auto", "cuda"] if args.cuda else ["auto"]):
            other = root / (backend + ".jsonl")
            assert scan(backend, backend, "--site-context", other) == baseline
            assert other.read_bytes() == context.read_bytes()
        strict = scan("strict", "cpu", "--require-3prime-match")
        assert b"\tterminal\t" in baseline and b"\tterminal\t" not in strict
        flags = ["--structures", "--check-gap", "--mv-conc", "62", "--dna-conc", "70"]
        out = root / "first.jsonl"
        repeat = root / "second.jsonl"
        for dest in (out, repeat):
            subprocess.run([*annotate, context, dest, *flags], check=True)
        assert out.read_bytes() == repeat.read_bytes()
        model, header, *rows, summary = map(json.loads, out.read_text().splitlines())
        assert header["candidate_count"] == summary["candidate_count"] == len(baseline.splitlines()) - 1
        assert summary["removed"] == 0 and summary["unresolved"] == 1
        assert summary["unfiltered"] == summary["candidate_count"] - 1
        assert sum(x["type"] == "hairpin" for x in rows) == 2
        assert sum(x["type"] == "dimer" for x in rows) == 3
        by_subject = {row["subject"]: row for row in rows if row["type"] == "candidate"}
        assert by_subject["unknown"]["threshold_status"] == "unresolved"
        assert by_subject["terminal"]["mismatch_distances_from_3p"] == [0]
        assert by_subject["minus"]["strand"] == "-" and by_subject["minus"]["upstream"] == "A"
        assert by_subject["plus"]["one_gap"]["status"] == "partial"
        assert by_subject["gap"]["one_gap"]["longer_reference"]["edits"] == 1
        params = dict(mv_conc=62, dv_conc=1.5, dntp_conc=0.6, dna_conc=70, temp_c=37, max_loop=30)
        assert model["parameters"] == params
        for subject, partner in (("plus", opposite), ("minus", opposite),
                                 ("terminal", terminal.translate(str.maketrans("ACGT", "TGCA"))[::-1])):
            duplex = primer3.calc_heterodimer(p, partner, **params)
            end = primer3.calc_end_stability(p, partner, **params)
            assert by_subject[subject]["duplex"]["tm_c"] == duplex.tm
            assert by_subject[subject]["duplex"]["dg_kcal_mol"] == duplex.dg / 1000
            assert by_subject[subject]["end3"]["dg_kcal_mol"] == end.dg / 1000
        flagged = root / "flagged.jsonl"
        subprocess.run([*annotate, context, flagged, "--min-tm-c", "1000"], check=True)
        counts = json.loads(flagged.read_text().splitlines()[-1])
        assert counts["outside_thresholds"] == summary["unfiltered"] and counts["removed"] == 0
        truncated = root / "short.jsonl"
        truncated.write_text(context.read_text().splitlines()[0] + "\n")
        rejected = root / "rejected.jsonl"
        assert subprocess.run([*annotate, truncated, rejected], capture_output=True).returncode
        assert not rejected.exists()
        print(f"Primer3 {primer3.__version__}, {summary['candidate_count']} candidates, CUDA={args.cuda}: OK")


if __name__ == "__main__":
    main()
