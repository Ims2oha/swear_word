"""학습 전 점검: 이 모델의 토크나이저가 데이터를 제대로 담는지 본다. 모델 가중치는 받지 않는다.

python src/check_data.py --config models/kobart/config.yaml
  못 되살림 : 정답을 토큰으로 바꿨다 되돌렸을 때 달라지는 비율. 모델이 아무리 잘해도 완전히 맞힐 수 없는 문장이다
  모르는 글자: <unk> 가 생기는 비율
  잘림      : 길이 제한(max_seq_len, max_new_tokens)에 걸리는 문장 수
"""
import argparse
import sys

from common import ROOT, data_hash, load_config, read_jsonl
from llm_common import build_prompt, decode, encode_example, encode_prompt, is_seq2seq, load_model_tokenizer

sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    m = cfg["model"]
    tok = load_model_tokenizer(m)
    print(f"{m['name']}  data_hash={data_hash(cfg)}")

    for split in ("train", "valid", "test"):
        rows = read_jsonl(ROOT / cfg["data"]["processed_dir"] / f"{split}.jsonl")
        n, broken, unk, long_in, long_out, longest = len(rows), [], 0, 0, 0, 0
        for r in rows:
            prompt = encode_prompt(tok, m, r["input"])
            answer = tok(r["target"], add_special_tokens=False)["input_ids"]
            body = tok(build_prompt(tok, m, r["input"]), add_special_tokens=False)["input_ids"]
            # pko-t5 처럼 unk 자리에 pad 를 적어 둔 토크나이저도 있는데, 그 경우에도 본문에 나오면 모르는 글자다
            unk += tok.unk_token_id is not None and tok.unk_token_id in (body if is_seq2seq(m) else answer)
            back = decode(tok, m, answer)
            if back != r["target"].strip():
                broken.append((r["target"], back))
            total = len(prompt) if is_seq2seq(m) else len(prompt) + len(answer) + 1
            longest = max(longest, total)
            long_in += total > m["max_seq_len"]
            long_out += len(answer) + 1 > m["max_new_tokens"]
        print(f"[{split}] {n}쌍  못 되살림 {len(broken) / n:.2%}  모르는 글자 {unk / n:.2%}  "
              f"최대 {longest}토큰  잘림: 입력 {long_in}, 출력 {long_out}")
        for a, b in broken[:3]:
            print(f"    {a!r}\n -> {b!r}")

    ids, labels = encode_example(tok, m, rows[0])
    print("예시 입력:", repr(tok.decode(ids)))
    print("예시 정답:", repr(tok.decode([x for x in labels if x != -100])))


if __name__ == "__main__":
    main()
