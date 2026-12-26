"""Independent small fixtures and seeded plant fragment challenges."""

import gzip
import json
import random


def rc(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def read_genome(path):
    genome = {}
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                name = line[1:].split()[0]
                if name in genome:
                    raise ValueError(f"duplicate sequence {name}")
                genome[name] = []
            elif line.strip():
                genome[name].append(line.strip().upper().replace("U", "T"))
    return {k: "".join(v) for k, v in genome.items()}


def make_cases(out, path=None, seed=31847):
    rng = random.Random(seed)

    def dna(n):
        return "".join(rng.choices("ACGT", k=n))

    genome = read_genome(path) if path else {}
    queries, truth = {}, {}

    def plant(tag, n, rate=0, indel=False, reverse=False, motif=None):
        if path:
            names = [k for k, v in genome.items() if len(v) >= n]
            for _ in range(1000):
                name = rng.choices(names, [len(genome[k]) for k in names])[0]
                start = rng.randrange(len(genome[name]) - n + 1)
                frag = genome[name][start : start + n]
                if not set(frag) - set("ACGT"):
                    break
            else:
                raise ValueError("no suitable unambiguous fragment")
        else:
            frag, name, start = motif or dna(n), tag, 11
            genome[name] = dna(start) + frag + dna(13)
        strand = "-" if reverse else "+"
        q = list(rc(frag) if reverse else frag)
        for i in rng.sample(range(n), round(rate * n)):
            q[i] = rng.choice("ACGT".replace(q[i], ""))
        if indel:
            del q[n // 3 : n // 3 + 2]
            q[2 * n // 3 : 2 * n // 3] = list(dna(3))
        queries[tag] = "".join(q)
        truth[tag] = {
            "subject": name,
            "start": start + 1,
            "end": start + n,
            "strand": strand,
            "substitutions": round(rate * n),
            "indels": int(indel) * 2,
            "length": len(q),
        }
        return frag

    plant("short", 23)
    plant("exact", 75, reverse=True)
    plant("div05", 90, 0.05)
    plant("div15", 90, 0.15, reverse=True)
    plant("indel", 90, indel=True, reverse=True)
    if path:
        plant("long", 1000)
        plant("long_div10", 1000, 0.10, True, True)
        # Choose a verified multicopy exact fragment, scanning only one contig.
        name = max(genome, key=lambda k: len(genome[k]))
        seq = genome[name]
        seen = {}
        for i in range(0, min(len(seq) - 60, 5000000), 5):
            word = seq[i : i + 60]
            if set(word) == set("ACGT"):
                if word in seen and i - seen[word] >= 60:
                    queries["repeat"] = word
                    truth["repeat"] = {
                        "subject": name,
                        "start": i + 1,
                        "end": i + 60,
                        "strand": "+",
                        "substitutions": 0,
                        "indels": 0,
                        "length": 60,
                    }
                    break
                seen.setdefault(word, i)
    else:
        plant("low_complexity", 60, motif="AT" * 30)
        frag = plant("repeat", 65)
        genome["a_duplicate"] = frag
        frag = plant("paralog", 85, 0.05)
        genome["related"] = frag[:25] + dna(6) + frag[31:]
    queries["decoy"] = dna(80)
    truth["decoy"] = None
    for fn, data in [("db.fa", genome), ("q.fa", queries)]:
        with (out / fn).open("w") as f:
            for name, seq in data.items():
                f.write(f">{name}\n")
                for i in range(0, len(seq), 80):
                    f.write(seq[i : i + 80] + "\n")
    (out / "truth.json").write_text(json.dumps(truth, indent=2) + "\n")
    return genome, queries, truth


def optimum(q, s):
    """Exhaustive local affine DP: +2/-3, gap of length L costs 5+2L."""
    prev = [0] * (len(s) + 1)
    vertical = prev.copy()
    best = 0
    for a in q:
        row = [0]
        horizontal = 0
        for j, b in enumerate(s, 1):
            vertical[j] = max(prev[j] - 7, vertical[j] - 2)
            horizontal = max(row[-1] - 7, horizontal - 2)
            row.append(
                max(
                    0,
                    prev[j - 1] + (2 if a == b and a in "ACGT" else -3),
                    horizontal,
                    vertical[j],
                )
            )
            best = max(best, row[-1])
        prev = row
    return best
