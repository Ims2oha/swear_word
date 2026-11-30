"""학습한 LoRA 어댑터를 베이스 모델에 합쳐서 허깅페이스에 올린다.

python src/export_hf.py                      # 3회차를 합쳐서 비공개로 올림
python src/export_hf.py --no-upload          # 합치기만 (outputs/hf_export/ 에서 확인)
python src/export_hf.py --public             # 공개로 올림 (이미 있는 저장소의 공개 여부는 안 바꿈. 웹에서 바꾸기)

먼저 `.venv/Scripts/hf auth login` 으로 Write 토큰 로그인.
올라가는 것: 합친 모델(safetensors, bf16), 토크나이저, 모델 카드(hf/README.md), 베이스 모델 라이선스 사본(LICENSE-kanana)
합치기는 CPU 에서 한다 (메모리 약 10GB). GPU 가 필요 없다.
"""
import argparse
import shutil
import sys

import torch
import yaml
from huggingface_hub import HfApi, hf_hub_download
from peft import PeftModel

from common import ROOT
from llm_common import load_base, load_tokenizer, rewrite     # llm_common 을 불러오면 Kanana config 검사 우회가 적용된다

sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "kanana_lora.yaml"))
    ap.add_argument("--adapter", default="outputs/kanana-lora-run3/best")
    ap.add_argument("--repo", default="seoha1234/korean-profanity-refiner-2.1b")
    ap.add_argument("--out", default="outputs/hf_export")
    ap.add_argument("--public", action="store_true", help="새로 만드는 저장소를 공개로 (기본은 비공개)")
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    m = cfg["model"]
    adapter, out = ROOT / args.adapter, ROOT / args.out
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"어댑터가 없습니다: {adapter}")
    if out.exists():
        shutil.rmtree(out)

    print(f"[1/4] 합치기: {m['name']} + {adapter}")
    base = load_base(m, torch.bfloat16)
    model = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload().eval()
    gc = model.generation_config                # 순화는 greedy 로 학습·평가했다
    gc.do_sample, gc.temperature, gc.top_p, gc.top_k = False, None, None, None
    gc.max_new_tokens = m["max_new_tokens"]
    tok = load_tokenizer(adapter if (adapter / "tokenizer_config.json").exists() else m["name"], m["trust_remote_code"])

    print(f"[2/4] 저장: {out}")
    model.save_pretrained(out)
    tok.save_pretrained(out)
    card = (ROOT / "hf" / "README.md").read_text(encoding="utf-8").replace("{repo}", args.repo)
    (out / "README.md").write_text(card, encoding="utf-8")
    try:
        shutil.copy(hf_hub_download(m["name"], "LICENSE"), out / "LICENSE-kanana")
    except Exception as e:                      # 베이스 저장소에 LICENSE 파일이 없으면 카드의 링크로 대신한다
        print(f"  베이스 모델 LICENSE 를 못 받음 ({e}). 카드에 Apache-2.0 링크만 남김")

    print("[3/4] 확인: 합친 모델로 순화 (CPU 라 조금 걸림)")
    samples = ["아 씨발 오늘 존나 덥네", "오늘 날씨 진짜 좋다 ㅋㅋ"]
    for t, o in zip(samples, rewrite(model, tok, m, samples, "cpu", 4)):
        print(f"  {t} -> {o}")

    if args.no_upload:
        print("[4/4] --no-upload: 올리지 않음")
        return
    api = HfApi()
    print(f"[4/4] 올리기: {args.repo} ({'공개' if args.public else '비공개'}, 이미 있으면 그대로)")
    api.create_repo(args.repo, private=not args.public, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=args.repo, commit_message=f"Upload merged model from {args.adapter}")
    print(f"완료: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
