"""Annotate gpublast site-context-v1 JSONL without changing candidate membership."""
import argparse
from collections import Counter
from itertools import combinations_with_replacement
import json
import math
import os
from pathlib import Path
import tempfile

import primer3


def structure(method, seqs, params):
    if any(len(seq) > 60 for seq in seqs):
        return {"status": "unsupported_length"}
    try:
        result = method(*seqs, **params)
    except (ValueError, RuntimeError, OverflowError):
        return {"status": "calculation_failed"}
    if not result.structure_found:
        return {"status": "no_structure_reported"}
    if not all(map(math.isfinite, (result.tm, result.dg))):
        return {"status": "nonfinite"}
    return {"status": "evaluated", "tm_c": result.tm, "dg_kcal_mol": result.dg / 1000}


def structures(primers, params):
    for i, p in enumerate(primers):
        yield {"type": "hairpin", "primer_index": i,
               **structure(primer3.calc_hairpin, [p["sequence"]], params)}
    for i, j in combinations_with_replacement(range(len(primers)), 2):
        seqs = [primers[i]["sequence"]]
        if i != j:
            seqs.append(primers[j]["sequence"])
        method = primer3.calc_homodimer if i == j else primer3.calc_heterodimer
        yield {"type": "dimer", "primer_indices": [i, j], **structure(method, seqs, params)}


def gap_check(primer, window, upstream):
    """Compare fixed 3' endpoints and one internal gap; count ties explicitly."""
    def remove_one(longer, shorter):
        costs = []
        for i in range(1, len(longer) - 1):
            reduced = longer[:i] + longer[i+1:]
            costs.append(1 + sum(a != b for a, b in zip(reduced, shorter)))
        best = min(costs)
        return {"edits": best, "tied_positions": costs.count(best)}

    if "N" in window:
        return {"status": "ambiguous_window"}
    return {"status": "evaluated" if upstream in ("A", "C", "G", "T") else "partial",
            "shorter_reference": remove_one(primer, window[1:]),
            "longer_reference": remove_one(upstream + window, primer)
            if upstream in ("A", "C", "G", "T") else None}


def annotate(row, header, params, args):
    index = row["primer_index"]
    if not 0 <= index < len(header["primers"]):
        raise ValueError("invalid primer index")
    p = header["primers"][index]
    primer = p["sequence"][-p["binding_length"]:]
    window = row["oriented_window"]
    if (not 12 <= len(primer) <= 32 or len(window) != len(primer)
            or row["end"] - row["start"] + 1 != len(window)
            or row["strand"] not in ("+", "-") or set(window) - set("ACGTN")):
        raise ValueError("invalid candidate window")
    distances = [i for i, (x, y) in enumerate(zip(primer[::-1], window[::-1])) if x != y]
    rules = header["site_rules"]
    terminal = 0 in distances
    if (len(distances) != row["mismatches"]
            or sum(d < rules["three_prime_window"] for d in distances) != row["three_prime_mismatches"]
            or (rules["require_terminal_match"] and terminal)):
        raise ValueError("candidate evidence disagrees with scanner")
    row.update(mismatch_distances_from_3p=distances, terminal_mismatch=terminal)
    if args.check_gap:
        row["one_gap"] = gap_check(primer, window, row["upstream"])
    if "N" in window:
        duplex = end = {"status": "ambiguous_window"}
    else:
        # The Rust exporter already oriented the matching strand. Primer3
        # expects its antiparallel binding partner written 5' to 3'.
        partner = window.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        duplex = structure(primer3.calc_heterodimer, [primer, partner], params)
        end = structure(primer3.calc_end_stability, [primer, partner], params)
    row.update(duplex=duplex, end3=end)
    if duplex["status"] != "evaluated" or end["status"] != "evaluated":
        decision = "unresolved"
    elif args.min_tm_c is None and args.max_end_dg is None:
        decision = "unfiltered"
    elif ((args.min_tm_c is not None and duplex["tm_c"] < args.min_tm_c)
          or (args.max_end_dg is not None and end["dg_kcal_mol"] > args.max_end_dg)):
        decision = "outside_thresholds"
    else:
        decision = "within_thresholds"
    row["threshold_status"] = decision
    return row


def report(source, args, params):
    yield {"type": "model", "schema": "site-evidence-v1", "primer3_py": primer3.__version__,
           "parameters": params, "min_tm_c": args.min_tm_c, "max_end_dg": args.max_end_dg,
           "check_gap": args.check_gap, "structures": args.structures}
    header = None
    counts = Counter()
    for line in source:
        item = json.loads(line)
        if item["type"] == "database" and item["schema"] == "site-context-v1":
            if header is not None and seen != header["candidate_count"]:
                raise ValueError("candidate count mismatch")
            header = item
            seen = 0
            yield item
            if args.structures:
                yield from structures(header["primers"], params)
        elif header and item["type"] == "candidate":
            row = annotate(item, header, params, args)
            counts[row["threshold_status"]] += 1
            seen += 1
            yield row
        else:
            raise ValueError("expected site-context-v1 database followed by candidate rows")
    if header is None or seen != header["candidate_count"]:
        raise ValueError("missing header or incomplete candidate list")
    yield {"type": "summary", "candidate_count": sum(counts.values()), "removed": 0,
           **{name: counts[name] for name in
              ("unresolved", "unfiltered", "outside_thresholds", "within_thresholds")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--structures", action="store_true")
    parser.add_argument("--check-gap", action="store_true")
    parser.add_argument("--min-tm-c", type=float)
    parser.add_argument("--max-end-dg", type=float, help="kcal/mol")
    defaults = dict(mv_conc=50.0, dv_conc=1.5, dntp_conc=0.6, dna_conc=50.0, temp_c=37.0)
    for name, default in defaults.items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    args = parser.parse_args()
    params = {key: getattr(args, key) for key in defaults}
    if (any(not math.isfinite(v) for v in vars(args).values() if isinstance(v, float))
            or any(v < 0 for k, v in params.items() if k != "temp_c")
            or params["dna_conc"] == 0):
        parser.error("expected finite model inputs and valid concentrations")
    params["max_loop"] = 30
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        tmp = Path(folder) / "evidence.jsonl"
        with args.context.open(encoding="utf-8") as source, tmp.open("w", encoding="utf-8") as dest:
            for row in report(source, args, params):
                print(json.dumps(row, sort_keys=True, allow_nan=False), file=dest)
        os.link(tmp, args.output)


if __name__ == "__main__":
    main()
