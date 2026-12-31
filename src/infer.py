"""LoRA 모델 추론. 예: python src/infer.py "씨@발 존나 덥네" """
import argparse
import sys

import torch

from common import ROOT, load_config
from llm_common import load_for_inference, rewrite

sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", nargs="*")
    ap.add_argument("--adapter", default=str(ROOT / "outputs" / "kanana-lora" / "best"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "kanana_lora.yaml"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_for_inference(cfg, args.adapter, device)

    if args.texts:
        for t, o in zip(args.texts, rewrite(model, tok, cfg["model"], args.texts, device)):
            print(f"{t} -> {o}")
    else:
        while True:
            try:
                line = input("> ")
            except EOFError:
                break
            if not line.strip():
                break
            print(rewrite(model, tok, cfg["model"], [line], device)[0])


if __name__ == "__main__":
    main()
