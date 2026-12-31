"""공통 경로, 설정 읽기, jsonl 입출력."""
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path):
    """yaml 설정. `extends: 다른 파일`(이 파일 기준 경로)이 있으면 그 설정 위에 덮어쓴다 (dict 는 합치고 리스트·값은 교체)."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    parent = cfg.pop("extends", None)
    return _merge(load_config(path.parent / parent), cfg) if parent else cfg


def data_hash(cfg):
    """train/valid/test 파일의 지문. 모델끼리 같은 데이터로 학습·평가했는지 확인하는 용도."""
    h = hashlib.sha256()
    for s in ("train", "valid", "test"):
        h.update((ROOT / cfg["data"]["processed_dir"] / f"{s}.jsonl").read_bytes())
    return h.hexdigest()[:16]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
