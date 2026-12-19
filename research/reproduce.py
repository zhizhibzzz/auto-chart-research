"""Recompute the two descriptive BMS studies. Python 3.10+, standard library only."""
import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / "data"
SUFFIXES = (".bms", ".bme", ".bml")
ARCHIVE_SHA256 = "1c7fe9af27b4c3e1fb9d7aa8b8a10f6e8b975b6103210b0dad8662ba2b4c8349"


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No matching data for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse(raw):
    """Limited to the study's ordinary visible-key and BGM channels, in measure units."""
    text = raw.decode("cp932", "replace")
    def header(name):
        match = re.search(r"(?im)^#" + name + r"\s+([^\r\n]*)", text)
        return match[1].strip() if match else ""

    wav = {k.upper(): v.strip().lower() for k, v in re.findall(
        r"(?im)^#WAV([0-9A-Z]{2})[ \t]+([^\r\n]+)", text)}
    flags = set()
    if re.search(r"(?im)^#(RANDOM|IF\b|SETRANDOM|BASE\b)", text):
        flags.add("branch")
    end = header("LNOBJ").upper()
    events = []
    for bar, ch, seq in re.findall(r"(?im)^#(\d{3})([A-Z0-9]{2}):([^\r\n]*)", text):
        if ch[0] in "56":
            flags.add("long")
        if ch != "01" and (ch[0] not in "12" or ch[1] not in "12345689"):
            continue
        seq = seq.strip().upper()
        if not re.fullmatch("[0-9A-Z]+", seq) or len(seq) % 2:
            flags.add("format")
            continue
        for pos in range(0, len(seq), 2):
            code = seq[pos:pos + 2]
            if code in ("00", end):
                continue
            if not wav.get(code):
                flags.add("undef")
                continue
            events.append((int(bar), pos, len(seq), wav[code], int(ch != "01")))
    return dict(title=header("TITLE"), player=header("PLAYER"), level=header("PLAYLEVEL"),
                flags=sorted(flags), ev=events)


def first_time(archive, out):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Archive differs from the research snapshot. Review version first.")
    rows, pairs, swaps = [], [], []
    with ZipFile(archive) as z:
        for keys in (5, 7, 14):
            charts = {}
            for variant in "nha":
                name = f"first_time/_first_time_{keys}k_{variant}.bms"
                c = parse(z.read(name))
                if c["flags"]:
                    raise ValueError((name, c["flags"]))
                events = [(m, Fraction(i, length), f, p) for m, i, length, f, p in c["ev"]]
                charts[variant] = events
                for lo, hi in [(1, 32), (33, 40), (41, 48), (49, 56), (0, 56)]:
                    part = [e for e in events if lo <= e[0] <= hi]
                    # Multiplicities retained. Key assignment and BGM status excluded.
                    signature = sorted((m, str(t), f) for m, t, f, p in part)
                    digest = hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()
                    active = sum(e[3] for e in part)
                    lead = [p for m, t, f, p in part if "b_lead_" in f]
                    rows.append(dict(keys=keys, variant=variant.upper(), start=lo, end=hi,
                                     events=len(part), playable=active, bgm=len(part)-active,
                                     lead=len(lead), lead_playable=sum(lead),
                                     fx_playable=sum(p for m, t, f, p in part if f == "fx.wav"),
                                     event_sha256=digest))
            n, h = charts["n"], charts["h"]
            if Counter(e[:3] for e in n) != Counter(e[:3] for e in h):
                raise ValueError("N and H have different sound timelines")
            def playable_by_time(chart):
                result = defaultdict(set)
                for m, t, f, p in chart:
                    if p:
                        result[m, t].add(f)
                return result
            a, b = playable_by_time(n), playable_by_time(h)
            common = a.keys() & b.keys()
            for t in sorted(common):
                if a[t].isdisjoint(b[t]):
                    swaps.append(dict(keys=keys, measure=t[0], measure_fraction=str(t[1]),
                                      normal_samples=" | ".join(sorted(a[t])),
                                      hyper_samples=" | ".join(sorted(b[t]))))
            pairs.append(dict(keys=keys, normal_times=len(a), hyper_times=len(b),
                              common_times=len(common),
                              disjoint_samples=sum(a[t].isdisjoint(b[t]) for t in common),
                              identical_samples=sum(a[t] == b[t] for t in common),
                              partial_overlap=sum(a[t] != b[t] and not a[t].isdisjoint(b[t])
                                                  for t in common)))
    write_csv(out / "first_time_sections.csv", rows)
    write_csv(out / "first_time_pairs.csv", pairs)
    write_csv(out / "first_time_swaps.csv", swaps)


def score(events):
    """Match by exact measure fraction and sample name. Ignore inconsistent duplicates."""
    labels = defaultdict(set)
    for m, i, length, f, p in events:
        labels[m + Fraction(i, length), f].add(p)
    ev = {k: next(iter(v)) for k, v in labels.items() if len(v) == 1}
    active = sum(ev.values())
    if min(active, len(ev)-active) < 50:
        return None
    times, files = defaultdict(dict), defaultdict(dict)
    for (t, f), p in sorted(ev.items()):
        times[t][f] = files[f][t] = p
    played = {t for t in times if any(times[t].values())}
    mixed = {t for t in played if not all(times[t].values())}
    split = [f for f, v in files.items() if len(set(v.values())) > 1]
    hits = {f: sum(t in played for t in v) for f, v in files.items()}
    rate = len(played) / len(times)
    total = Counter()
    for t in sorted(mixed):
        if sum(times[t].values()) != 1:
            continue
        total["trials"] += 1
        scores = {}
        for f, label in times[t].items():
            n = len(files[f]) - 1
            prior = (hits[f] - 1 + 4*rate) / (n + 4)
            nearby = [u for u in files[f] if u != t and abs(float(u-t)) <= 2]
            local = (sum(u in played for u in nearby) + 2*prior) / (len(nearby) + 2)
            scores[f] = (0, n, prior, local)
            if label:
                target = f
        for j, method in enumerate(("chance", "frequency", "prior", "local")):
            best = max(x[j] for x in scores.values())
            if scores[target][j] == best:
                total[method] += 1 / sum(x[j] == best for x in scores.values())
    return dict(events=len(ev), playable=active, playable_times=len(played), mixed_times=len(mixed),
                bgm_at_playable=sum(1-p for t in mixed for p in times[t].values()),
                samples=len(files), dual_role_samples=len(split),
                dual_role_playable=sum(sum(files[f].values()) for f in split),
                trials=total["trials"], **{k: round(total[k], 9)
                for k in ("chance", "frequency", "prior", "local")})


def corpus(charts, out):
    rows = []
    for c in charts:
        row = dict(pack=c["pack"], chart=c["chart_file"], title=c["title"],
                   player=c["player"], level=c["level"])
        flags = c["flags"]
        result = None if flags else score(c["ev"])
        row["status"] = "+".join(flags) or ("include" if result else "too_few")
        if result:
            row.update(result)
        rows.append(row)
    cols = next(x.keys() for x in rows if x["status"] == "include")
    rows.sort(key=lambda r: (r["pack"], r["chart"]))
    write_csv(out / "objeCraft.csv", [{k: r.get(k, "") for k in cols} for r in rows])


def read_corpus(root):
    for path in sorted(root.rglob("*.zip")):
        if path.stat().st_size >= 80_000:
            continue
        with ZipFile(path) as z:
            for a in z.infolist():
                if a.filename.lower().endswith(SUFFIXES) and a.file_size < 1_500_000:
                    yield dict(pack=path.relative_to(root).as_posix(), chart_file=a.filename,
                               **parse(z.read(a)))


def read_csv(name, root=DATA):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(root):
    def require(condition, context):
        if not condition:
            raise ValueError(context)
    reviews = read_csv("community.csv")
    require(len(reviews) == len({r["记录ID"] for r in reviews}) == 48, "review count")
    require(all(r["纳入训练"] == "否" for r in reviews), "unapproved training samples")
    sections = read_csv("first_time_sections.csv", root)
    require(len(sections) == 45, "9 charts × 5 windows")
    require(all(int(r["events"]) == int(r["playable"]) + int(r["bgm"]) for r in sections),
            "event counts")
    tail = [r for r in sections if r["variant"] == "A" and r["start"] == "49"]
    require(len({r["event_sha256"] for r in tail}) == 1, "tail event mismatch")
    require([(r["keys"], r["lead"], r["lead_playable"], r["fx_playable"], r["playable"])
             for r in tail] == [("5","96","96","2","98"), ("7","96","0","2","2"),
                                ("14","96","96","2","98")], "tail selection")
    pairs = read_csv("first_time_pairs.csv", root)
    require(len(pairs) == 3 and all(int(r["common_times"]) == sum(int(r[k]) for k in
            ("disjoint_samples", "identical_samples", "partial_overlap")) for r in pairs),
            "paired charts")
    swaps = read_csv("first_time_swaps.csv", root)
    require(Counter(r["keys"] for r in swaps) ==
            {r["keys"]: int(r["disjoint_samples"]) for r in pairs}, "swap counts")
    all_rows = read_csv("objeCraft.csv", root)
    keep = [r for r in all_rows if r["status"] == "include"]
    require((len(all_rows), len(keep)) == (159, 101), "corpus version or filter changed")
    for label, subset in [("all", keep), ("PLAYER 1", [r for r in keep if r["player"] == "1"])]:
        totals = {k: sum(float(r[k]) for r in subset) for k in list(keep[0])[6:]}
        if label == "all":
            require([totals[k] for k in ("events", "playable", "playable_times", "mixed_times",
                    "bgm_at_playable", "trials")] == [224919,94463,54427,32671,74777,16786],
                    "corpus statistics changed")
        print(label, len(subset), "charts", {k: round(totals[k]/totals["trials"], 5)
              for k in ("chance", "frequency", "prior", "local")})
    print("OK - community, sections, pairs, corpus")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first-time", type=Path, help="Original First Time ZIP")
    cli.add_argument("--corpus", type=Path, help="Root of the pinned objeCraft checkout")
    cli.add_argument("--out", type=Path, help="Separate output directory for recalculation")
    args = cli.parse_args()
    if args.first_time or args.corpus:
        if not args.out or args.out.resolve() == DATA.resolve():
            cli.error("Supply a separate --out directory to keep the snapshot intact")
        if args.first_time:
            first_time(args.first_time, args.out)
        if args.corpus:
            corpus(read_corpus(args.corpus), args.out)
        for path in args.out.glob("*.csv"):
            if (DATA / path.name).is_file():
                if read_csv(path.name, args.out) != read_csv(path.name):
                    raise ValueError(f"Recomputation differs: {path.name}")
                print("Matches snapshot:", path.name)
    else:
        check(DATA)
