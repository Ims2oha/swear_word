"""속도·메모리·크기 측정. 메시지가 하나씩 오는 봇 상황에 맞춰 한 문장씩 넣는다.

python src/bench.py --config models/kobart/config.yaml --adapter outputs/compare/kobart/best [--n 30]
출력: {output_dir}/bench.json. GPU 가 있으면 GPU 와 CPU 를 둘 다 잰다. 같은 PC 에서 잰 값끼리만 비교한다.
"""
import argparse
import json
import platform
import random
import statistics
import time

import torch

from common import ROOT, load_config, read_jsonl
from llm_common import load_for_inference, rewrite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rows = read_jsonl(ROOT / cfg["data"]["processed_dir"] / "test.jsonl")
    texts = [r["input"] for r in random.Random(cfg["seed"]).sample(rows, min(args.n, len(rows)))]

    res = {"n": len(texts), "cpu_name": platform.processor(), "threads": torch.get_num_threads()}
    for device in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        # CPU 는 fp16/bf16 이 느리거나 안 되는 경우가 많아 fp32 로 잰다
        dcfg = cfg if device == "cuda" else {**cfg, "train": {**cfg["train"], "precision": "fp32"}}
        if device == "cuda":
            res["gpu_name"] = torch.cuda.get_device_name()
            torch.cuda.reset_peak_memory_stats()
        model, tok = load_for_inference(dcfg, args.adapter, device)
        rewrite(model, tok, cfg["model"], texts[:2], device, 1)          # 첫 실행은 느려서 뺀다
        ms = []
        for t in texts:
            s = time.perf_counter()
            rewrite(model, tok, cfg["model"], [t], device, 1)            # 결과를 글자로 바꾸므로 GPU 작업도 끝난 뒤다
            ms.append((time.perf_counter() - s) * 1000)
        params = {id(p): p for p in model.parameters()}.values()
        res["params_m"] = sum(p.numel() for p in params) / 1e6
        res[device] = {"dtype": str(model.dtype), "median_ms": statistics.median(ms), "max_ms": max(ms),
                       "weights_mb": sum(p.numel() * p.element_size() for p in params) / 2**20}
        if device == "cuda":
            res[device]["peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
        del model, params
        torch.cuda.empty_cache()

    out = ROOT / cfg["train"]["output_dir"] / "bench.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
