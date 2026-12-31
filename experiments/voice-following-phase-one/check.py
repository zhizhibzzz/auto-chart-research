"""Recompute phase-one comparisons from anonymous per-work counts (stdlib only)."""
import csv
from itertools import product
from pathlib import Path

METRICS = "correct chain chain3 chain5 wrong_track skip skip_found".split()
COLUMNS = ["recordings", "add", "drop", "links", *METRICS]
POLICIES = ("wait", "round20", "main")
SIZES = {"peer": 13, "dev": 8}
# Ordered as METRICS. Each pair compares round 21 against wait and round 20.
EXPECTED = {
    ("peer", 20): ((2, 2, 1, 0, -2, 0, 0), (1, 2, 1, 0, -1, 0, 0)),
    ("dev", 20): ((-1, -1, -1, -1, -1, 0, 0), (-1, -2, -2, -1, -2, 1, 0)),
    ("peer", 50): ((5, 3, 2, 1, -2, 0, 0), (3, 3, 2, 1, -1, 0, 0)),
    ("dev", 50): ((2, 0, -1, -1, -1, 0, 0), (1, -2, -2, -1, -2, 1, 0)),
}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def main():
    rows = {}
    with Path(__file__).with_name("counts.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == ["split", "work", "tolerance_ms", "policy", *COLUMNS], "header")
        for row in reader:
            key = (row["split"], row["work"], int(row["tolerance_ms"]), row["policy"])
            require(key not in rows and None not in row, key)
            x = rows[key] = {c: int(row[c]) for c in COLUMNS}
            require(min(x.values()) >= 0 and x["recordings"] > 0, key)
            require(x["add"] == x["drop"] and (key[-1] != "wait" or not x["add"]), key)
            require(x["links"] >= x["correct"] >= x["chain"] >= x["chain3"] >= x["chain5"], key)
            require(x["skip_found"] <= x["skip"], key)

    require(len(rows) == 96, "incomplete grid")
    print("delta", *METRICS)
    for split, n in SIZES.items():
        works = [f"{split}-{i:02}" for i in range(1, 9)]
        for w in works:
            group = [rows[split, w, ms, p] for ms, p in product((20, 50), POLICIES)]
            require(len({(r["recordings"], r["links"]) for r in group}) == 1, w)
        require(sum(rows[split, w, 20, "wait"]["recordings"] for w in works) == n, split)
        for ms in (20, 50):
            for base, target in zip(POLICIES[:2], EXPECTED[split, ms]):
                def diff(w, c):
                    return rows[split, w, ms, "main"][c] - rows[split, w, ms, base][c]

                delta = tuple(sum(diff(w, c) for w in works) for c in METRICS)
                require(delta == target, (split, ms, base, delta))
                print(f"{split}/{ms}/main-{base}", *delta)
                if ms == 50 and base == "round20":
                    changed = {w: diff(w, "chain") for w in works if diff(w, "chain")}
                    expected = {"peer-08": 3} if split == "peer" else {"dev-03": -1, "dev-06": -1}
                    require(changed == expected, changed)
                    print("  chain by work", changed)
    print("OK", len(rows), "rows")


if __name__ == "__main__":
    main()
