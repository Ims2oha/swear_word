"""베이스 모델 + LoRA 공통: 프롬프트, 인코딩, 로딩, 배치 생성.

config 의 model 항목 (안 적으면 Kanana-1.5 와 같은 기본값)
  arch          : causal(기본) | seq2seq (T5, BART)
  prompt_format : chat(기본, 모델의 chat template) | plain (prompt 를 그대로 씀. Base 모델과 seq2seq 용)
  add_bos       : true 면 입력 맨 앞에 bos 를 붙인다 (plain 에서만)
  revision      : 허깅페이스 커밋. 받을 때마다 모델이나 코드가 달라지지 않게 고정
  raw_tokenizer : true 면 tokenizer.json 을 직접 읽는다 (transformers 5 에서 pko-t5 의 T5 토크나이저 로딩이 깨진다)
  restore_jamo  : true 면 출력의 자모(ᄏ U+110F)를 원래 코드(ㅋ U+314B)로 되돌린다 (pko-t5, KoBART 토크나이저가 바꿔 놓는다)
  keep_added_tokens : true 면 bos/eos/pad/unk 만 지운다 (KoBART 는 ㅠㅠ·이모지가 특수 토큰이라 그냥 지우면 사라진다)

chat 형식은 모델의 chat template 을 그대로 쓴다. Kanana-1.5 는 Llama 3 형식이다.
  <|start_header_id|>user<|end_header_id|>\n\n{지시문 + 문장}<|eot_id|>
  <|start_header_id|>assistant<|end_header_id|>\n\n{순화문}<|eot_id|>
학습할 때 assistant 헤더 뒤(순화문 + 종료 토큰 <|eot_id|> = eos)에만 loss 를 건다.
seq2seq 는 인코더에 {입력 + eos}, 디코더 정답에 {순화문 + eos} 를 넣는다.
"""
import unicodedata
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, LlamaConfig,
                          PreTrainedTokenizerFast)

from preprocess import clean_input

# Kanana-1.5 는 head_dim(128)을 config 에 따로 적어서 hidden_size(1792)가 head 수(24)로 안 나눠떨어진다.
# transformers 5.4+ 의 config 검사가 head_dim 을 무시하고 이걸 에러로 막아서, 그 검사만 뺀다.
LlamaConfig.__class_validators__ = [v for v in getattr(LlamaConfig, "__class_validators__", [])
                                    if v.__name__ != "validate_architecture"]


def pick_dtype(precision: str):
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    if precision == "fp32":
        return torch.float32
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def is_seq2seq(model_cfg: dict) -> bool:
    return model_cfg.get("arch", "causal") == "seq2seq"


def load_tokenizer(name_or_path, trust_remote_code: bool, revision=None, raw=False):
    if raw:
        tok = PreTrainedTokenizerFast.from_pretrained(str(name_or_path), revision=revision)
    else:
        tok = AutoTokenizer.from_pretrained(str(name_or_path), trust_remote_code=trust_remote_code,
                                            revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model_tokenizer(model_cfg: dict, adapter_dir=None):
    """config 의 토크나이저. adapter_dir 에 저장된 것이 있으면 그걸 쓴다."""
    local = adapter_dir is not None and (Path(adapter_dir) / "tokenizer_config.json").exists()
    return load_tokenizer(adapter_dir if local else model_cfg["name"], model_cfg["trust_remote_code"],
                          revision=None if local else model_cfg.get("revision"),
                          raw=model_cfg.get("raw_tokenizer", False))


def load_base(model_cfg: dict, dtype):
    cls = AutoModelForSeq2SeqLM if is_seq2seq(model_cfg) else AutoModelForCausalLM
    if model_cfg.get("no_fp16") and dtype == torch.float16:
        dtype = torch.float32
    model = cls.from_pretrained(model_cfg["name"], trust_remote_code=model_cfg["trust_remote_code"],
                                revision=model_cfg.get("revision"), dtype=dtype)
    if model_cfg["trust_remote_code"]:
        model.register_forward_pre_hook(_rename_cache, with_kwargs=True)
    return model


def _rename_cache(_module, args, kwargs):
    """새 transformers 의 generate 는 캐시를 `cache` 로 넘기는데 Kanana-2 의 코드는 `past_key_values` 만 안다.
    모르는 인자라 에러 없이 무시되고, 두 번째 토큰부터 앞 문장을 못 본 채 생성하게 된다."""
    if "cache" in kwargs:
        kwargs["past_key_values"] = kwargs.pop("cache")
    return args, kwargs


@torch.no_grad()
def check_cache(model, tok, model_cfg: dict, device):
    """캐시를 쓴 생성이 전체를 다시 계산한 것과 같은지 확인한다. 다르면 출력이 망가진 것이라 멈춘다."""
    ids = torch.tensor([encode_prompt(tok, model_cfg, "오늘 진짜 존나 덥네 뭐 먹을래")]).to(device)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=3, min_new_tokens=3,
                         do_sample=False, pad_token_id=tok.pad_token_id, output_logits=True,
                         return_dict_in_generate=True)
    full = model(input_ids=out.sequences[:, :-1]).logits[0, -1].float()
    diff = (out.logits[-1][0].float() - full).abs().mean() / full.std()
    if diff > 0.2:                 # 정상이면 반올림 오차라 0 에 가깝다
        raise RuntimeError(f"캐시를 쓴 생성이 전체 계산과 다르다 (차이 {diff:.2f}). transformers 버전과 모델 코드가 안 맞는다.")


# 토크나이저의 NFKC 정규화가 바꾼 자모 -> 키보드로 치는 자모 (ㄱ-ㅎ, ㅏ-ㅣ)
_JAMO = {ord(unicodedata.normalize("NFKC", chr(c))): chr(c) for c in range(0x3131, 0x3164)}


def restore_jamo(text: str) -> str:
    return text.translate(_JAMO)


def decode(tok, model_cfg: dict, ids) -> str:
    if model_cfg.get("keep_added_tokens"):
        drop = {tok.bos_token_id, tok.eos_token_id, tok.pad_token_id, tok.unk_token_id}
        text = tok.decode([i for i in map(int, ids) if i not in drop], skip_special_tokens=False).strip()
    else:
        text = tok.decode(ids, skip_special_tokens=True).strip()
    return restore_jamo(text) if model_cfg.get("restore_jamo") else text


def build_prompt(tok, model_cfg: dict, text: str) -> str:
    content = model_cfg["prompt"].replace("{text}", clean_input(text))
    if model_cfg.get("prompt_format", "chat") == "plain":
        return content
    return tok.apply_chat_template([{"role": "user", "content": content}],
                                   add_generation_prompt=True, tokenize=False)


def encode_prompt(tok, model_cfg: dict, text: str):
    """모델에 넣을 입력 토큰. 학습과 생성이 같은 함수를 쓴다."""
    ids = tok(build_prompt(tok, model_cfg, text), add_special_tokens=False)["input_ids"]
    if model_cfg.get("add_bos"):
        ids = [tok.bos_token_id] + ids
    if is_seq2seq(model_cfg):
        ids = ids[:model_cfg["max_seq_len"] - 1] + [tok.eos_token_id]
    return ids


def encode_example(tok, model_cfg: dict, row: dict):
    """(input_ids, labels). causal 의 labels 는 프롬프트 부분을 -100 으로 가린다."""
    prompt_ids = encode_prompt(tok, model_cfg, row["input"])
    answer_ids = tok(row["target"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    limit = model_cfg["max_seq_len"]
    if is_seq2seq(model_cfg):
        return prompt_ids, answer_ids[:limit]
    return (prompt_ids + answer_ids)[:limit], ([-100] * len(prompt_ids) + answer_ids)[:limit]


@torch.no_grad()
def _generate_batch(model, tok, model_cfg, enc, device, n=1, temperature=None, top_p=None):
    """입력 토큰들 -> 문장 리스트. n>1 이면 입력마다 n개씩 샘플링해서 프롬프트 순서대로 이어 붙인다."""
    width, pad = max(len(e) for e in enc), tok.pad_token_id
    if is_seq2seq(model_cfg):                                                         # 인코더 입력은 오른쪽 패딩
        ids = torch.tensor([e + [pad] * (width - len(e)) for e in enc]).to(device)
        mask = torch.tensor([[1] * len(e) + [0] * (width - len(e)) for e in enc]).to(device)
        start = 0                                                                     # 출력에 입력이 안 붙는다
    else:
        ids = torch.tensor([[pad] * (width - len(e)) + e for e in enc]).to(device)    # 왼쪽 패딩
        mask = torch.tensor([[0] * (width - len(e)) + [1] * len(e) for e in enc]).to(device)
        start = width
    gen = ({"do_sample": True, "temperature": temperature, "top_p": top_p or 1.0, "num_return_sequences": n}
           if temperature else {"do_sample": False})
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=model_cfg["max_new_tokens"],
                         eos_token_id=tok.eos_token_id, pad_token_id=pad, **gen)
    return [decode(tok, model_cfg, o[start:]) for o in out]


def _run(model, tok, model_cfg, texts, device, batch_size, n=1, **gen):
    """길이순 정렬해서 배치로 생성 (패딩 낭비를 줄인다). 입력 순서대로 문장 n개씩 리스트로 돌려준다."""
    enc = [encode_prompt(tok, model_cfg, t) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = [None] * len(texts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        res = _generate_batch(model, tok, model_cfg, [enc[i] for i in idx], device, n=n, **gen)
        for k, i in enumerate(idx):
            outs[i] = res[k * n:(k + 1) * n]
    return outs


def rewrite(model, tok, model_cfg: dict, texts, device, batch_size: int = 16):
    """texts -> 순화문 리스트 (입력 순서 유지, greedy)."""
    return [o[0] for o in _run(model, tok, model_cfg, texts, device, batch_size)]


def rewrite_samples(model, tok, model_cfg: dict, texts, device, n=4, temperature=0.8, top_p=0.95,
                    batch_size: int = 16):
    """texts -> 문장마다 순화 후보 n개 (샘플링). greedy 결과가 실패했을 때 다른 순화를 찾는 용도."""
    return _run(model, tok, model_cfg, texts, device, max(1, batch_size // n), n=n,
                temperature=temperature, top_p=top_p)


def load_for_inference(cfg: dict, adapter_dir, device):
    """베이스 모델 + LoRA 어댑터를 합쳐서 로드. (model, tok) 반환."""
    m = cfg["model"]
    dtype = pick_dtype(cfg["train"].get("precision", "auto"))
    base = load_base(m, dtype)
    model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload().to(device).eval()
    tok = load_model_tokenizer(m, adapter_dir)
    if m["trust_remote_code"]:     # 모델 저장소의 코드는 transformers 버전에 따라 조용히 어긋날 수 있다
        check_cache(model, tok, m, device)
    return model, tok
