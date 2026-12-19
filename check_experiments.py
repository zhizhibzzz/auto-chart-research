"""Run the portable study tests in isolated processes, without private corpora."""
from pathlib import Path
import hashlib
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(ROOT / "research"), env.get("PYTHONPATH"))))
    env["PYTHONUTF8"] = "1"
    failed = []
    for directory in sorted((ROOT / "experiments").iterdir()):
        if not directory.is_dir() or not list(directory.glob("test*.py")):
            continue
        print(directory.name, flush=True)
        plan = (directory / "plan.md").read_bytes()
        if hashlib.sha256(plan).hexdigest() != (directory / "plan.sha256").read_text(encoding="utf-8-sig").strip().lower():
            raise ValueError(f"Plan checksum mismatch in {directory}")
        if directory.name in {"phrase-choice-132", "phrase-retrieval-133", "retrieved-choice-134"}:
            lock = ROOT / "experiments/masked-phrase-131/run1/frozen/lock.json"
            if not lock.is_file():
                print("SKIP: requires the private frozen inputs from study 131", flush=True)
                continue
        cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(directory)]
        if subprocess.run(cmd, env=env, cwd=ROOT).returncode:
            failed.append(directory.name)
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
