#!/usr/bin/env python3
"""CUDA-only integration check for independent primer input hypotheses."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import tempfile


def rc(seq: str) -> str:
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(text.splitlines(), delimiter="\t"))


def check(binary: Path, root: Path) -> None:
    def run(*args, stdin: str | None = None) -> str:
        cmd = [str(binary), *map(str, args)]
        result = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, (cmd, result.stderr)
        return result.stdout

    # All contigs are artificial. Only exact windows can bind. The spacer
    # contains the sole EcoRI site and masks all other candidate windows.
    f, r = "ACGTTGATCGAATCCGTAGA", "GTCACCATGACAGTTCGACA"
    pal = "ACGTACGTACGT"
    subjects = {
        "fr": (f, rc(r)), "rf": (r, rc(f)),
        "ff": (f, rc(f)), "rr": (r, rc(r)),
        "change_R": (f, r), "change_F": (rc(f), rc(r)),
        "change_FR": (rc(f), r),
        "change_FF": (rc(f), f), "change_RR": (rc(r), r),
        # Only a mixture of an oligo and its alternative could pair here.
        "no_mix_F": (f, f), "no_mix_R": (r, r),
    }
    spacer = "N" * 30 + "GAATTC" + "N" * 30
    reference, db = root / "demo.fa", root / "demo.gpudb"
    reference.write_text("".join(f">{key}\n{left}{spacer}{right}\n"
                                 for key, (left, right) in subjects.items()), encoding="ascii")
    pairs = root / "pairs.tsv"
    pairs.write_text(f"M\t{f}\t{r}\tEcoRI\nM~rc_R\t{pal}\t{pal}\n", encoding="ascii")
    run("db", "build", "-i", reference, "-o", db)
    options = ["--max-mismatches", "0"]
    base = ["primer", "--backend", "cuda", "-d", db, "-p", pairs, *options]

    def screen(name, *extra):
        products, summary, sites, stats = [root / f"{name}.{ext}"
                                           for ext in ("tsv", "summary", "sites", "json")]
        run(*base, *extra, "-o", products, "--summary", summary, "--sites", sites, "--stats", stats)
        report = json.loads(stats.read_text())
        assert report["dbs"][0]["scan_backend"] == "cuda", report
        return products.read_text(), summary.read_text(), sites.read_text(), report

    literal = screen("original")
    alias = screen("alias", "--input-orientation", "as_supplied")
    assert literal[:3] == alias[:3]
    assert "input_orientation" not in literal[3]
    assert "orientation_counts" not in literal[3]["dbs"][0]
    assert set(p["orientation"] for p in rows(literal[0])) == {"FR", "RF", "FF", "RR"}
    assert len(rows(literal[0])[0]) == 12 and len(rows(literal[1])[0]) == 19

    auto = ["--input-orientation", "auto"]
    products, summary, sites, stats = screen("auto", *auto)
    # Sites are listed once per sequence, even when several reactions use it.
    # The two blocks on each contig occupy 1..20 and 87..106. Each supplied
    # oligo has exactly one strand at a block, and its RC has the other.
    expected_sites = []
    for subject, (left, right) in subjects.items():
        for block, start, end in ((left, 1, 20), (right, 87, 106)):
            expected_sites.extend([(subject, block, "+", start, end),
                                   (subject, rc(block), "-", start, end)])

    def check_sites(table, oligos):
        expected = Counter(site for site in expected_sites if site[1] in oligos)
        actual = Counter((s["subject"], s["sequence"], s["strand"], int(s["start"]), int(s["end"]))
                         for s in rows(table))
        assert actual == expected, (actual - expected, expected - actual)

    check_sites(literal[2], {f, r})
    check_sites(sites, {f, r, rc(f), rc(r)})
    original = pairs.read_bytes()
    try:
        for label, flip_f, flip_r in (("F", True, False), ("R", False, True), ("FR", True, True)):
            left, right = f[::-1] if flip_f else f, r[::-1] if flip_r else r
            pairs.write_text(f"M\t{left}\t{right}\tEcoRI\nM~rc_R\t{pal[::-1] if flip_f else pal}\t{pal[::-1] if flip_r else pal}\n", encoding="ascii")
            flags = [item for name in label for item in ("--written-3to5", name)]
            reordered = screen(f"written-{label}", *auto, *flags)
            assert reordered[:3] == (products, summary, sites)
            assert reordered[3]["written_3to5"] == list(label)
    finally:
        pairs.write_bytes(original)
    assert stats["pairs"] == 5 and stats["distinct_primers"] == 5, stats
    totals = stats["dbs"][0]["orientation_counts"]
    assert totals == {"input_pairs": 2, "reactions": 5, "as_supplied_products": 4,
                      "distinct_candidates": 5, "incomplete_reactions": 0}, totals
    report = rows(summary)
    assert len({s["pair"] for s in report}) == 5, report
    assert report[1]["pair"] == "M~rc_R~2" and report[-1]["pair"] == "M~rc_R", report
    assert [s["input_hypothesis"] for s in report] == ["as_supplied", "rc_R", "rc_F", "rc_FR", "as_supplied"]
    cols = ("products", "as_supplied_products", "candidate_products", "new_candidates")
    assert [tuple(int(s[col]) for col in cols) for s in report] == [
        (4, 4, 0, 0), (3, 1, 2, 2), (3, 1, 2, 2), (3, 0, 3, 1), (0, 0, 0, 0)
    ], report
    hits = rows(products)
    assert len(hits) == 13 and all(p["digest"] == "EcoRI:55+51" for p in hits), hits
    # The supplied sites on change_R (+/+), change_F (-/-) and change_FR
    # (outward -/+) become an inward pair in exactly one reaction each.
    reactions = {
        "as_supplied": (f, r, {"fr": "FR", "rf": "RF", "ff": "FF", "rr": "RR"}),
        "rc_R": (f, rc(r), {"change_R": "FR", "ff": "FF", "change_RR": "RR"}),
        "rc_F": (rc(f), r, {"change_F": "FR", "change_FF": "FF", "rr": "RR"}),
        "rc_FR": (rc(f), rc(r), {"change_FR": "FR", "change_FF": "FF", "change_RR": "RR"}),
    }
    expected = Counter((hyp, subject, orientation) for hyp, (_, _, pairs_by_subject) in reactions.items()
                       for subject, orientation in pairs_by_subject.items())
    actual = Counter((p["input_hypothesis"], p["subject"], p["orientation"]) for p in hits)
    assert actual == expected, (actual - expected, expected - actual)
    assert Counter((p["subject"], p["orientation"]) for p in rows(literal[0])) == Counter(
        reactions["as_supplied"][2].items())
    assert {p["subject"] for p in hits if p["new_candidate"] == "true"} == {
        "change_R", "change_F", "change_FR", "change_FF", "change_RR"
    }
    for p in hits:
        left, right = subjects[p["subject"]]
        assert (p["start"], p["end"], p["size"]) == ("1", "106", "106"), p
        assert (p["forward_oligo"], p["reverse_oligo"]) == reactions[p["input_hypothesis"]][:2], p
        assert (p["left_oligo"], p["right_oligo"]) == (left, rc(right)), p
        assert (p["input_pair"], p["input_forward"], p["input_reverse"]) == ("M", f, r)
        if p["subject"] in ("ff", "rr", "fr", "rf"):
            assert (p["sequence_status"], p["changed_primers"], p["new_candidate"]) == ("as_supplied", "-", "false"), p
        else:
            assert p["sequence_status"] == "reverse_complement_candidate", p
            assert p["changed_primers"] == {"change_F": "F", "change_R": "R",
                                            "change_FR": "F,R", "change_FF": "F", "change_RR": "R"}[p["subject"]]
    short = screen("limited", *auto, "--max-products-per-pair", "1")
    assert short[3]["dbs"][0]["orientation_counts"] == totals
    assert len(rows(short[0])) == 4
    repeat = screen("repeat", *auto, "--max-sites-per-primer", "1")
    assert repeat[3]["dbs"][0]["orientation_counts"]["incomplete_reactions"] == 4
    assert all(s["original_search_complete"] == "false" for s in rows(repeat[1])[:4])

    request = json.dumps({"op": "primer", "path": str(pairs), "args": [*options, *auto]})
    response = json.loads(run("session", "--backend", "cuda", "--db", db, stdin=request + "\n"))
    assert response["ok"], response
    result = response["result"]
    assert (result["products"], result["summary"], result["sites"]) == (products, summary, sites)
    assert result["stats"]["orientation_counts"] == totals
    print("CUDA primer orientation passed (four hypotheses, FF/RR, digests, names, caps, session)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="CUDA-enabled gpublast executable")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so assertions are enabled")
    with tempfile.TemporaryDirectory(prefix="gpublast-primer-orientation-") as tmp:
        check(args.binary.resolve(strict=True), Path(tmp))


if __name__ == "__main__":
    main()
