---
license: cc-by-nc-4.0
language:
- ko
base_model: kakaocorp/kanana-1.5-2.1b-instruct-2505
library_name: transformers
pipeline_tag: text-generation
tags:
- korean
- profanity
- text-detoxification
- style-transfer
- kanana
- lora
datasets:
- ssgyejin/KOTOX
- minkyeongjeon/kda-dataset
---

# korean-profanity-refiner-2.1b

한국어 채팅 문장의 욕설·비속어·혐오 표현을 **지우거나 가리지 않고, 뜻을 살린 자연스러운 문장으로 순화**하는 모델입니다.
욕이 없는 문장은 그대로 돌려줍니다.

[kakaocorp/kanana-1.5-2.1b-instruct-2505](https://huggingface.co/kakaocorp/kanana-1.5-2.1b-instruct-2505)를 LoRA로 학습한 뒤 합친 전체 모델입니다.
학습 코드, 평가, 디스코드 봇은 GitHub [Ims2oha/swear_word](https://github.com/Ims2oha/swear_word)에 있습니다.

> English summary at the bottom.

## 무엇을 하나

| 입력 | 목표 출력 |
|---|---|
| 아 씨발 오늘 팀플 존나 길었는데 조장 새끼가 또 늦음 | 아 오늘 팀플 너무 길었는데 조장이 또 늦음 |
| 주말에 마트 갔는데 맘충들이 카트 길막함 | 주말에 마트 갔는데 엄마들이 카트 길막함 |
| 폰 배터리 죽어서 연락 못 했어 ㅠㅠ | 폰 배터리 죽어서 연락 못 했어 ㅠㅠ (그대로) |

위 표는 학습 데이터가 겨냥하는 형태입니다. 실제 출력은 아래 [한계](#한계)를 참고하세요.

- 강조 욕(존나, 개-) → 너무·진짜, 또는 뺌
- 감탄 욕(아 씨발, 와 미친) → 뺌
- 사람·집단 비하(새끼, 병신, ~충) → 중립 표현
- 욕이 아닌 부분(말투, ㅋㅋ, 줄임말)은 그대로 유지

## 사용법

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

# transformers 5.4 이상: Kanana-1.5 config(hidden_size 1792, heads 24, head_dim 128)가 검사에 걸리는 문제 우회
LlamaConfig.__class_validators__ = [v for v in getattr(LlamaConfig, "__class_validators__", [])
                                    if v.__name__ != "validate_architecture"]

repo = "{repo}"
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to(device).eval()

PROMPT = "다음 문장에서 욕설·비속어·혐오 표현을 순화해서 다시 써줘. 이미 깨끗한 문장은 그대로 써줘.\n문장: {text}"

def refine(text):
    prompt = tok.apply_chat_template([{"role": "user", "content": PROMPT.replace("{text}", text)}],
                                     add_generation_prompt=True, tokenize=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    out = model.generate(**ids, max_new_tokens=96, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

print(refine("아 씨발 오늘 존나 덥네"))
```

- 프롬프트는 학습 때와 **똑같이** 써야 합니다.
- 학습 때 입력에 간단한 전처리를 했습니다: 한글 사이 특수문자 삭제(`씨@발` → `씨발`), 이모지 삭제, 공백 정리.
  GitHub의 `src/preprocess.py`의 `clean_input`을 쓰면 같은 결과가 나옵니다.
- transformers 5.0~5.3은 우회 코드 없이도 불러올 수 있습니다.

## 실제 서비스에 쓸 때 (권장)

모델만 쓰면 욕이 남거나, 깨끗한 문장의 오타를 고치거나, 변형 욕을 못 푸는 경우가 있습니다.
GitHub의 `src/moderate.py`는 모델 앞뒤에 이런 검사를 붙인 파이프라인입니다.

1. 패드립(부모 욕)은 순화해도 모욕하는 뜻이 남아서 모델 없이 차단
2. 순화 → 결과를 다시 넣어 더 바뀌는지 확인 (최대 3번)
3. 사전으로 욕이 남았는지, 원문과 너무 달라졌는지 검사. 숫자 끼우기·띄어 쓰기·글자 늘이기는 정리해서 비교
4. 실패하면 샘플링으로 다른 순화 후보를 만들어 다시 검사. 끝까지 실패하면 차단
5. 욕 신호가 없는 문장을 오타·웃음 정도로만 고쳤으면 원문 유지

`discord_bot/`은 이 파이프라인으로 메시지를 순화해서 작성자 이름으로 다시 올리는 디스코드 봇입니다.

## 평가

KOTOX·K/DA 테스트 문장(학습에 쓰지 않음)과 합성·LLM 생성 테스트 문장에서 잰 값입니다.
chrF는 정답 순화문과의 글자 단위 유사도(0~100), exact는 정답과 완전히 같은 비율입니다.

| 종류 | 문장 수 | chrF | exact | 설명 |
|---|---|---|---|---|
| toxic | 650 | 49.43 | 0.035 | 일반 욕설·은근한 비하 (KOTOX, K/DA) |
| obfuscated | 689 | 26.77 | 0.003 | 변형 욕설 (KOTOX: `씌발`, `ㅅ1ㅂ`, 자모 분리 등) |
| identity | 290 | 98.97 | 0.969 | 깨끗한 문장 (그대로 둬야 정답) |
| synthetic | 196 | 94.93 | 0.811 | 사전 기반 합성 문장 |
| multi | 60 | 97.14 | 0.850 | 욕이 2~3개인 합성 문장 |
| llm | 102 | 72.46 | 0.235 | LLM이 만든 문장 |

toxic의 exact가 낮은 건 같은 뜻을 다르게 순화해도 틀린 것으로 세기 때문입니다 (정답이 하나뿐).

위 파이프라인(`src/moderate.py`)으로 판단했을 때의 결과입니다. block은 순화에 실패해서 차단한 비율, leak은 사람들에게 보이는 글에 욕이 남은 비율입니다.
이 수치는 패드립 차단과 변형 정리 규칙을 넣기 전에 잰 값입니다.

| 종류 | 그대로 둠 | 순화 | 차단 | leak |
|---|---|---|---|---|
| toxic | 0.142 | 0.825 | 0.034 | 0 |
| obfuscated | 0.004 | 0.325 | 0.671 | 0 |
| identity | 0.969 | 0.031 | 0 | 0 |

## 한계

- **변형 욕설에 약합니다.** 자모 분리, 숫자 끼우기, 소리 나는 대로 쓰기(`비응시나`, `쉬잉잉 바`)를 잘 못 풉니다. 파이프라인에서 대부분 차단으로 처리됩니다.
- **패드립은 순화해도 뜻이 남습니다.** 단어만 공손해지고 모욕하는 뜻은 그대로라, 파이프라인은 패드립을 차단합니다.
- 깨끗한 문장의 약 3%를 바꿉니다 (오타 교정, 웃음 줄이기 등).
- 학습 문장이 200자 이하라 긴 글은 문장 단위로 나눠 넣는 게 좋습니다.
- 은근한 비하나 비꼬기는 모델 판단에 기대므로 놓치거나 과하게 고칠 수 있습니다.
- 사람의 발언을 검열하는 용도가 아니라, 커뮤니티에서 거친 표현을 부드럽게 바꾸는 보조 도구로 만들었습니다.

## 학습

- 베이스: `kakaocorp/kanana-1.5-2.1b-instruct-2505` (Apache-2.0)
- LoRA: r 16, alpha 32, dropout 0.05, 대상 q/k/v/o/gate/up/down_proj → 학습 후 베이스에 합침
- lr 2e-4, 최대 3 epoch (검증 손실 조기 종료), 실질 배치 32, 최대 길이 320 토큰, bf16
- 손실은 정답(순화문) 부분에만 걸었습니다.

학습 데이터
- [KOTOX](https://huggingface.co/datasets/ssgyejin/KOTOX) (MIT): 욕설 문장 → 순화문, 변형 욕설 → 순화문, 정상 문장 → 그대로
- [K/DA](https://huggingface.co/datasets/minkyeongjeon/kda-dataset) (CC-BY-NC-4.0): 은근한 비하 → 순화문, 정상 문장 → 그대로
- 욕설 사전으로 만든 합성 쌍 (욕 1~3개)
- Qwen3.8-Flash-Next로 만든 채팅체 순화 쌍 (규칙 필터 후 사용)
- 깨끗한 문장을 그대로 두는 쌍(identity) 비중을 높여 과한 수정을 줄임

## 라이선스

- 이 모델: **CC-BY-NC-4.0**. 학습 데이터 K/DA가 비상업 라이선스라 상업적 이용은 할 수 없습니다.
- 베이스 모델 Kanana-1.5는 Apache-2.0이며, 라이선스 사본을 `LICENSE-kanana`로 같이 둡니다.
- **Built with Qwen**: 학습 데이터 일부를 Qwen3.8-Flash-Next(Qwen Community License)로 만들었습니다.
- 학습·봇 코드(GitHub)는 MIT입니다.

---

## English summary

A Korean model that **rewrites profanity, slurs and hate speech in chat messages into natural, polite sentences** instead of deleting or masking them. Clean sentences are returned unchanged.
It is `kakaocorp/kanana-1.5-2.1b-instruct-2505` fine-tuned with LoRA (merged) on KOTOX, K/DA, lexicon-based synthetic pairs and pairs generated with Qwen3.8-Flash-Next.

- Use the exact prompt in the usage code above; greedy decoding, `max_new_tokens=96`.
- On transformers ≥ 5.4, keep the `LlamaConfig` validator workaround in the snippet.
- Weak on obfuscated profanity (character splitting, inserted digits, phonetic spellings) and family insults keep their meaning after rewriting. For real use, wrap the model with the checking pipeline in [Ims2oha/swear_word](https://github.com/Ims2oha/swear_word) (`src/moderate.py`).
- License: **CC-BY-NC-4.0** (non-commercial, because of K/DA). Base model Apache-2.0. Built with Qwen.
