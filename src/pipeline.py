"""모델 하나의 학습 파이프라인. models/<이름>/run.py 가 부른다.

python models/kobart/run.py                      # 전 단계
python models/kobart/run.py --steps check,smoke  # 고른 단계만

단계
  check    : 토크나이저가 데이터를 제대로 담는지 (src/check_data.py)
  smoke    : 200쌍으로 20 step 만 학습해 메모리·코드 오류를 먼저 본다 ({output_dir}/smoke)
  train    : 본 학습. 끝난 학습은 건너뛰고, 중간에 끊긴 학습은 이어서 한다
  eval     : 모델만 평가 (src/evaluate.py)
  moderate : 봇 파이프라인으로 평가 (src/eval_moderate.py)
  bench    : 속도·메모리·크기 (src/bench.py)
"""
import argparse
import json
import subprocess
import sys

from common import ROOT, data_hash, load_config

STEPS = ["check", "smoke", "train", "eval", "moderate", "bench"]
SCRIPTS = {"eval": "evaluate.py", "moderate": "eval_moderate.py", "bench": "bench.py"}


def main(config):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default=",".join(STEPS), help="쉼표로 구분: " + ",".join(STEPS))
    steps = ap.parse_args().steps.split(",")
    if set(steps) - set(STEPS):
        ap.error(f"모르는 단계: {sorted(set(steps) - set(STEPS))}")

    cfg = load_config(config)
    out = ROOT / cfg["train"]["output_dir"]
    best, info_path = out / "best", out / "run_info.json"

    def run(script, *args):
        print(f"\n>>> {script} {' '.join(map(str, args))}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "src" / script), "--config", str(config), *map(str, args)],
                       check=True, cwd=ROOT)

    def same_run():
        """저장된 학습이 지금 데이터·설정과 같은지. 다르면 결과가 섞이므로 멈춘다."""
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        now = {"data_hash": data_hash(cfg), **{k: cfg[k] for k in ("seed", "model", "lora", "train")}}
        diff = [k for k in now if info.get(k) != now[k]]
        if diff:
            raise SystemExit(f"{out} 의 학습이 지금과 다르다: {diff}. 폴더를 옮기거나 지우고 다시 학습한다.")

    for step in [s for s in STEPS if s in steps]:
        if step == "check":
            run("check_data.py")
        elif step == "smoke":
            run("train.py", "--max_steps", 20, "--max_samples", 200, "--output_dir", out / "smoke")
        elif step == "train":
            if best.exists():
                same_run()
                print(f"\n>>> 학습 건너뜀: {best} 가 이미 있음")
            else:
                run("train.py", *(["--resume"] if (out / "checkpoints").exists() else []))
        else:
            if not best.exists():
                raise SystemExit(f"{best} 가 없다. train 부터 실행한다.")
            same_run()
            run(SCRIPTS[step], "--adapter", best)
