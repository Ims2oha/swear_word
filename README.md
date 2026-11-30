# Korean Profanity Refiner + Discord Bot

[English](#english) | [한국어](#한국어)

## English

A model that **rewrites profanity, slurs and hate speech in Korean chat messages into natural, polite sentences** instead of deleting or masking them,
and a Discord bot that uses it to repost refined messages.

```
Chulsoo: 아 씨발 오늘 팀플 존나 길었는데 조장 새끼가 또 늦음
         ("Ah f***, team project ran so f***ing long today and the damn leader was late again")
  ↓
Chulsoo: 아 오늘 팀플 너무 길었는데 조장이 또 늦음
         ("Ah, team project ran really long today and the leader was late again")
         -# ⚠️ Profanity detected! This message was refined.
```

- Model on Hugging Face: [seoha1234/korean-profanity-refiner-2.1b](https://huggingface.co/seoha1234/korean-profanity-refiner-2.1b)
  (Kanana-1.5-2.1B-Instruct + LoRA, merged)
- Discord bot: [`discord_bot/`](discord_bot/README.md)

### Add the bot to your Discord server

**[Add to Discord](https://discord.com/oauth2/authorize?client_id=1576848105423249408&permissions=275414887424&scope=bot+applications.commands)**

> **Beta.** The bot runs on a personal PC, so it may be offline at times. Messages sent while it is offline are not checked.

- Every message goes through the model. Clean messages are left alone.
- Messages with profanity are deleted and reposted with the refined text under the author's name and avatar, with a small notice.
- If a message can't be refined, or insults someone's family (패드립), it is deleted and a warning shows for 5 seconds.
- Links, emoji, mentions and code are not touched.
- Server admins can use `/순화 켜기` (on), `/순화 끄기` (off), `/순화 채널제외` (exclude channel), `/순화 채널포함` (include channel) and `/순화 상태` (status).
- Permissions it asks for: view channels, send messages (also in threads), manage messages (to delete), attach files (to repost attachments), read message history, manage webhooks (to repost under the author's name).
- Message content is processed in memory and not stored.

### Repository layout

| Path | What it does |
|---|---|
| `src/prepare_data.py` | Downloads KOTOX and K/DA, adds lexicon-based synthetic pairs, LLM-generated pairs and rule-based obfuscated pairs, and writes train/valid/test |
| `src/augment.py`, `src/obfuscate.py` | Lexicon-based synthetic pairs; obfuscated profanity (jamo splitting, inserted digits, ...) |
| `src/build_llm_pairs.py` | Filters rewrite pairs generated with a local LLM (Qwen). Prompts are in `prompts/` |
| `src/train.py` | LoRA training |
| `src/evaluate.py` | Rewrite quality on the test set (chrF, BLEU, exact match, profanity left) |
| `src/moderate.py` | The bot's decision pipeline: block family insults → rewrite → self-check → lexicon and obfuscation checks → sampled retries |
| `src/eval_moderate.py` | Pipeline results on the test set (kept / rewritten / blocked, profanity shown to users) |
| `src/profanity.py`, `configs/lexicon.tsv` | Profanity lexicon and matching (hidden profanity, family insults, syllable/initial mixes) |
| `src/export_hf.py` | Merges the adapter into the base model and uploads it to Hugging Face (model card: `hf/README.md`) |
| `configs/kanana_lora.yaml` | Data, model, training and pipeline settings |
| `discord_bot/` | Discord bot |

### Quick start

Setup and training details are in [SETUP.md](SETUP.md) (Korean). The bot is in [discord_bot/README.md](discord_bot/README.md) (Korean).

```bash
python run_all.py                          # venv, torch, packages, data, smoke test
.venv/Scripts/python src/train.py          # Linux/macOS: .venv/bin/python
.venv/Scripts/python src/evaluate.py
.venv/Scripts/python src/eval_moderate.py
.venv/Scripts/python discord_bot/bot.py
```

Training was done on a 12GB GPU.

### Results (test set)

| Type | chrF | Pipeline: rewritten | Pipeline: blocked |
|---|---|---|---|
| Profanity (toxic) | 49.4 | 82.5% | 3.4% |
| Obfuscated profanity | 26.8 | 32.5% | 67.1% |
| Clean sentences | 99.0 | 3.1% (kept 96.9%) | 0% |

Obfuscated and phonetically spelled profanity are still weak spots. See the model card for details.

### License

- Code: [MIT](LICENSE)
- Model: CC-BY-NC-4.0 (the K/DA training data is non-commercial)
- Data sources: [KOTOX](https://huggingface.co/datasets/ssgyejin/KOTOX) (MIT), [K/DA](https://huggingface.co/datasets/minkyeongjeon/kda-dataset) (CC-BY-NC-4.0).
  The data is not stored in this repository; `prepare_data.py` downloads and builds it.
- Base model: [kakaocorp/kanana-1.5-2.1b-instruct-2505](https://huggingface.co/kakaocorp/kanana-1.5-2.1b-instruct-2505) (Apache-2.0)
- Built with Qwen: part of the training data was generated with Qwen3.8-Flash-Next (Qwen Community License).

---

## 한국어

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

### 내 디스코드 서버에 봇 추가하기

**[디스코드에 추가하기](https://discord.com/oauth2/authorize?client_id=1576848105423249408&permissions=275414887424&scope=bot+applications.commands)**

> **테스트 버전입니다.** 개인 PC에서 운영해서 꺼져 있을 때가 있습니다. 꺼져 있는 동안 올라온 메시지는 검사하지 않습니다.

- 모든 메시지를 모델로 검사합니다. 깨끗한 메시지는 건드리지 않습니다.
- 비속어가 있으면 원본을 지우고, 작성자 이름·프로필로 순화된 문장과 안내 문구를 다시 올립니다.
- 순화할 수 없거나 패드립이면 원본을 지우고 경고를 5초 동안 띄웁니다.
- 링크, 이모지, 멘션, 코드는 건드리지 않습니다.
- 서버 관리자는 `/순화 켜기`, `/순화 끄기`, `/순화 채널제외`, `/순화 채널포함`, `/순화 상태`를 쓸 수 있습니다.
- 요청하는 권한: 채널 보기, 메시지 보내기(스레드 포함), 메시지 관리(삭제용), 파일 첨부(첨부파일 다시 올리기), 메시지 기록 보기, 웹후크 관리(작성자 이름으로 다시 올리기)
- 메시지 내용은 메모리에서만 처리하고 저장하지 않습니다.

### 구조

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

### 실행

설치와 학습은 [SETUP.md](SETUP.md), 봇은 [discord_bot/README.md](discord_bot/README.md)를 보세요.

```bash
python run_all.py                          # venv, torch, 패키지, 데이터 준비, 스모크 테스트
.venv/Scripts/python src/train.py
.venv/Scripts/python src/evaluate.py
.venv/Scripts/python src/eval_moderate.py
.venv/Scripts/python discord_bot/bot.py
```

학습은 12GB GPU 기준입니다.

### 결과 (테스트셋)

| 종류 | chrF | 파이프라인: 순화 | 파이프라인: 차단 |
|---|---|---|---|
| 일반 욕설 (toxic) | 49.4 | 82.5% | 3.4% |
| 변형 욕설 (obfuscated) | 26.8 | 32.5% | 67.1% |
| 깨끗한 문장 (identity) | 99.0 | 3.1% (그대로 96.9%) | 0% |

변형 욕설과 소리 나는 대로 쓴 욕은 아직 약합니다. 자세한 내용은 모델 카드를 보세요.

### 라이선스

- 코드: [MIT](LICENSE)
- 모델: CC-BY-NC-4.0 (학습 데이터 K/DA가 비상업 라이선스)
- 데이터 출처: [KOTOX](https://huggingface.co/datasets/ssgyejin/KOTOX) (MIT), [K/DA](https://huggingface.co/datasets/minkyeongjeon/kda-dataset) (CC-BY-NC-4.0).
  데이터는 이 저장소에 없고 `prepare_data.py`가 받아서 만듭니다.
- 베이스 모델: [kakaocorp/kanana-1.5-2.1b-instruct-2505](https://huggingface.co/kakaocorp/kanana-1.5-2.1b-instruct-2505) (Apache-2.0)
- Built with Qwen: 학습 데이터 일부를 Qwen3.8-Flash-Next(Qwen Community License)로 만들었습니다.
