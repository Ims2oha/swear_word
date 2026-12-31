"""모델별 결과를 표 하나로 모은다: python models/compare.py -> outputs/compare/summary.md"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from common import ROOT, load_config  # noqa: E402
from run_all import NAMES  # noqa: E402

COLS = [  # (제목, 파일, 경로, 형식)
    ("toxic chrF", "eval_test", ("toxic", "chrf"), "{:.1f}"),
    ("변형 chrF", "eval_test", ("obfuscated", "chrf"), "{:.1f}"),
    ("깨끗한 문장 유지", "eval_test", ("identity", "exact"), "{:.1%}"),
    ("욕 남음", "eval_test", ("overall", "profanity_out"), "{:.1%}"),
    ("봇: toxic 차단", "moderate_test", ("toxic", "block"), "{:.1%}"),
    ("봇: 변형 차단", "moderate_test", ("obfuscated", "block"), "{:.1%}"),
    ("봇: 깨끗한 문장 통과", "moderate_test", ("identity", "pass"), "{:.1%}"),
    ("봇: 욕 노출", "moderate_test", ("overall", "leak"), "{:.2%}"),
    ("파라미터(M)", "bench", ("params_m",), "{:.0f}"),
    ("GPU ms", "bench", ("cuda", "median_ms"), "{:.0f}"),
    ("CPU ms", "bench", ("cpu", "median_ms"), "{:.0f}"),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    lines = ["| 모델 | " + " | ".join(c[0] for c in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    hashes = {}
    for name in NAMES:
        out = ROOT / load_config(HERE / name / "config.yaml")["train"]["output_dir"]
        files = {f: json.loads((out / f"{f}.json").read_text(encoding="utf-8")) if (out / f"{f}.json").exists() else {}
                 for f in ("run_info", "eval_test", "moderate_test", "bench")}
        if files["run_info"]:
            hashes[name] = files["run_info"]["data_hash"]
        cells = []
        for _, f, path, fmt in COLS:
            v = files[f]
            for k in path:
                v = v.get(k) if isinstance(v, dict) else None
            cells.append("-" if v is None else fmt.format(v))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if len(set(hashes.values())) > 1:
        lines += ["", f"**주의: 학습 데이터가 서로 달라서 비교할 수 없다.** {hashes}"]
    text = "\n".join(lines) + "\n"
    path = ROOT / "outputs" / "compare" / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text + f"saved: {path}")


if __name__ == "__main__":
    main()
