"""모든 모델을 차례로 돌리고 비교표를 만든다. 한 모델이 실패해도 다음으로 넘어간다.

python models/run_all.py [--steps check,smoke] [--only kobart,pko-t5]
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ["kanana-1.5-2.1b", "hcx-seed-0.5b", "kanana-2-1.3b", "qwen3.5-2b", "pko-t5", "kobart"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default=None)
    ap.add_argument("--only", default=",".join(NAMES))
    args = ap.parse_args()
    names = args.only.split(",")
    if set(names) - set(NAMES):
        ap.error(f"모르는 모델: {sorted(set(names) - set(NAMES))}")

    failed = []
    for name in names:
        print(f"\n===== {name} =====", flush=True)
        cmd = [sys.executable, str(HERE / name / "run.py")] + (["--steps", args.steps] if args.steps else [])
        if subprocess.run(cmd).returncode:
            failed.append(name)
    subprocess.run([sys.executable, str(HERE / "compare.py")])
    if failed:
        raise SystemExit(f"실패한 모델: {', '.join(failed)}")


if __name__ == "__main__":
    main()
