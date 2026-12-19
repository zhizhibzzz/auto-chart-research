"""Read fixed inputs by content hash. Never replace an output."""
import csv
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parent
SRC = LOCAL / "context-bridge-128-results/run1/frozen"
PLAN = "85b6059877c11c75aa4980301fec6ae82a95d516eefa299efc00c2932fdd49c2"
ANCHOR = "ed11aad805db0b5c84fb0b05556acfdd3ecb0723bfd879a8dd26e075322e5116"
PATH_HASH = "6c90f689f7b11a1e9c197953615fe053427ab81b2b71c117078c03a485c2ebfc"
TIMES = tuple(range(1020, 3241, 20))
LAGS = (0, 100, 250, 500)
CUTS = ("left", "right", "inside")
GLOBAL = ("N", "full") + tuple(f"L{x}" for x in LAGS)
METHODS = GLOBAL + CUTS

def require(ok, why):
    if not ok:
        raise ValueError(why)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def checked(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, f"hash mismatch {path}")
    return data

def source(name):
    checked(HERE / "plan.md", PLAN)
    require((HERE / "plan.sha256").read_text().strip().lower()==PLAN, "plan lock")
    spec = json.loads(checked(SRC / "frozen_hashes.json", ANCHOR))["files"][name]
    data = checked(SRC / name, spec["sha256"])
    require(len(data) == spec["bytes"], "size mismatch")
    return data

def csv_bytes(rows):
    rows = list(rows)
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode("utf-8")

def records(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))

def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, default=str)+"\n").encode()

def store(out, files):
    out.mkdir(exist_ok=False)
    for name, data in files.items():
        with (out / name).open("xb") as dest:
            dest.write(data)
        checked(out / name, digest(data))
