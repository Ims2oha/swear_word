# 한국어 비속어 순화 모델 + 디스코드 봇

채팅 문장의 욕설·비속어·혐오 표현을 **지우거나 가리지 않고, 뜻을 살린 자연스러운 문장으로 순화**하는 모델과,
그 모델로 메시지를 순화해서 다시 올리는 디스코드 봇입니다.

```
철수: 아 씨발 오늘 팀플 존나 길었는데 조장 새끼가 또 늦음
  ↓
철수: 아 오늘 팀플 너무 길었는데 조장이 또 늦음
      -# ⚠️ 비속어가 감지되었습니다! 순화된 메시지입니다
```

- 모델: 허깅페이스 [seoha1234/korean-profanity-refiner-2.1b](https://huggingface.co/seoha1234/korean-profanity-refiner-2.1b)
  (Kanana-1.5-2.1B-Instruct + LoRA, 합친 전체 모델)
- 봇: [`discord_bot/`](discord_bot/README.md)

## 구조

| 경로 | 내용 |
|---|---|
| `src/prepare_data.py` | KOTOX·K/DA 다운로드, 사전 기반 합성 쌍, LLM 생성 쌍, 규칙 변형 쌍을 합쳐 train/valid/test 생성 |
| `src/augment.py`, `src/obfuscate.py` | 사전 기반 합성 쌍, 변형 욕설(자모 분리·숫자 끼우기 등) 만들기 |
| `src/build_llm_pairs.py` | 로컬 LLM(Qwen)으로 만든 순화 쌍 걸러내기. 프롬프트는 `prompts/` |
| `src/train.py` | LoRA 학습 |
| `src/evaluate.py` | 테스트셋 순화 품질 (chrF, BLEU, exact, 욕 잔존율) |
| `src/moderate.py` | 봇의 판단 파이프라인: 패드립 차단 → 순화 → 자기 재검사 → 잔존 욕·변형 검사 → 샘플링 재시도 |
| `src/eval_moderate.py` | 파이프라인 결과 (그대로 둠/순화/차단 비율, 욕 노출) |
| `src/profanity.py`, `configs/lexicon.tsv` | 욕설 사전과 검사 (숨은 욕 찾기, 패드립, 초성 섞기) |
| `src/export_hf.py` | 어댑터를 베이스에 합쳐 허깅페이스에 올리기 (모델 카드: `hf/README.md`) |
| `configs/kanana_lora.yaml` | 데이터·모델·학습·봇 판단 설정 |
| `discord_bot/` | 디스코드 봇 |

## 실행

설치와 학습은 [SETUP.md](SETUP.md), 봇은 [discord_bot/README.md](discord_bot/README.md)를 보세요.

```bash
python run_all.py                          # venv, torch, 패키지, 데이터 준비, 스모크 테스트
.venv/Scripts/python src/train.py
.venv/Scripts/python src/evaluate.py
.venv/Scripts/python src/eval_moderate.py
.venv/Scripts/python discord_bot/bot.py
```

학습은 12GB GPU 기준입니다.

## 결과 (테스트셋)

| 종류 | chrF | 파이프라인: 순화 | 파이프라인: 차단 |
|---|---|---|---|
| 일반 욕설 (toxic) | 49.4 | 82.5% | 3.4% |
| 변형 욕설 (obfuscated) | 26.8 | 32.5% | 67.1% |
| 깨끗한 문장 (identity) | 99.0 | 3.1% (그대로 96.9%) | 0% |

변형 욕설과 소리 나는 대로 쓴 욕은 아직 약합니다. 자세한 내용은 모델 카드를 보세요.

## 라이선스

- 코드: [MIT](LICENSE)
- 모델: CC-BY-NC-4.0 (학습 데이터 K/DA가 비상업 라이선스)
- 데이터 출처: [KOTOX](https://huggingface.co/datasets/ssgyejin/KOTOX) (MIT), [K/DA](https://huggingface.co/datasets/minkyeongjeon/kda-dataset) (CC-BY-NC-4.0).
  데이터는 이 저장소에 없고 `prepare_data.py`가 받아서 만듭니다.
- 베이스 모델: [kakaocorp/kanana-1.5-2.1b-instruct-2505](https://huggingface.co/kakaocorp/kanana-1.5-2.1b-instruct-2505) (Apache-2.0)
- Built with Qwen: 학습 데이터 일부를 Qwen3.8-Flash-Next(Qwen Community License)로 만들었습니다.
