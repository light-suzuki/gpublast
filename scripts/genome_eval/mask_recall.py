"""Compare independent search masking policies on a planted-origin query set."""
import argparse
import json
import pathlib
import subprocess
import tempfile


def recall(path, truth):
    recovered = set()
    with path.open() as rows:
        for line in rows:
            if line.startswith(("#", "qseqid")):
                continue
            fields = line.split("\t")
            query, subject = fields[:2]
            chrom, start, end, strand = truth[query]
            a, b = map(int, fields[8:10])
            if chrom != subject or strand != ("+" if a <= b else "-"):
                continue
            lo, hi = sorted((a, b))
            if 2 * (min(hi, end) - max(lo, start) + 1) >= hi - lo + 1:
                recovered.add(query)
    return len(recovered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("db")
    parser.add_argument("prefix", help="make_truth_queries.py output prefix")
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()
    truth = {}
    with open(args.prefix + ".truth.tsv") as rows:
        next(rows)
        for line in rows:
            q, chrom, start, end, strand, *_ = line.split("\t")
            truth[q] = (chrom, int(start), int(end), strand)
            if len(truth) == args.n:
                break
    if not truth or len(truth) != args.n:
        parser.error("invalid sample size")
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        query = root / "queries.fa"
        with open(args.prefix + ".fa") as source, query.open("w") as dest:
            for q in truth:
                header = next(source).strip()
                if header != ">" + q:
                    raise ValueError("expected one line per query in truth order")
                dest.write(header + "\n" + next(source))
        for name, flags in [
            ("baseline", []), ("dust", ["--dust"]),
            ("subject", ["--mask-subject-lowercase"]),
            ("frequency", ["--max-word-occurrences", "1000"]),
        ]:
            output = root / (name + ".tsv")
            stats = root / (name + ".json")
            subprocess.run([
                args.binary, "search", "--db", args.db, "--query", query,
                "--backend", "auto", "--threads", "4", "--mode", "gapped",
                "--word-size", "28", "--max-seeds", "30000000",
                "--max-hits", "2000000", "--stats", stats, "--out", output, *flags,
            ], check=True)
            data = json.loads(stats.read_text())
            result = data["search"]
            if result["truncated"] or result["query_count"] != len(truth):
                raise ValueError("incomplete results")
            print(name, recall(output, truth), "/", len(truth),
                  round(data["total_seconds"], 3), result["seed_count"],
                  result["query_dust_bases"], result["subject_masked_bases"],
                  result.get("masked_words"), result["auto"], flush=True)


if __name__ == "__main__":
    main()
