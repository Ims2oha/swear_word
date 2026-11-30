# 욕설 순화 디스코드 봇

메시지에서 비속어가 감지되면 원본을 지우고, 작성자 이름·프로필 사진 그대로 순화된 문장을 다시 올린다.

```
철수                                         ← 작성자 이름·프로필 (웹후크라 이름 옆에 '앱' 표시)
아 오늘 팀플 너무 길었는데 조장이 또 늦음
-# ⚠️ 비속어가 감지되었습니다! 순화된 메시지입니다
```

| 판정 | 봇이 하는 일 |
|---|---|
| 깨끗함 | 아무것도 안 함 |
| 순화 성공 | 원본 삭제 → 순화문 + 안내 문구를 작성자 이름·프로필로 다시 올림 |
| 순화 실패 (재시도까지 실패) | 원본 삭제 → `⚠️ @작성자 비속어가 감지되어 삭제되었습니다!` 5초 뒤 사라짐 |
| 패드립 (부모 욕) | 순화해도 모욕하는 뜻이 남아서 순화 없이 바로 삭제 + 안내 |

- 판단은 `src/moderate.py` (순화 → 자기 재검사 → 실패하면 샘플링 재시도)를 그대로 쓴다. 설정은 `configs/kanana_lora.yaml` 의 `bot:`
- 링크·GIF 주소·커스텀 이모지·멘션·코드(`` ` ``)는 모델에 넣지 않고 그대로 둔다. ㅋㅋ·이모지만 있는 메시지는 검사하지 않는다
- 욕 신호가 없는 메시지를 모델이 오타·웃음 정도로만 고쳤으면(`minor_change_max` 글자 이하) 그대로 둔다
- 숫자·영어 끼우기, 한 글자씩 띄우기, 글자 늘이기(`애21미`, `고 아 새 끼`, `새ㅐㅐ끼`)는 정리해서 사전과 비교한다.
  모델이 못 풀어서 그대로 남으면 삭제된다. 소리 나는 대로 바꾼 욕(`비응시나`)은 아직 못 잡는다 (재학습 필요)
- 여러 줄·긴 메시지는 줄·문장 단위로 나눠 순화한다 (모델이 200자 이하 한 문장으로 학습됨)
- 첨부파일은 다시 올리는 메시지에 같이 붙인다. 멘션은 다시 울리지 않는다
- 웹후크는 답장 형태로 못 올려서 `↪ 누구에게 답장` 링크를 붙인다
- 수정한 메시지도 다시 검사한다

## 1. 디스코드 봇 만들기 (한 번만)

1. https://discord.com/developers/applications → **New Application** → 이름 입력
2. 왼쪽 **Bot** 메뉴
   - **Reset Token** → 나온 토큰 복사 (한 번만 보임)
   - **Privileged Gateway Intents** 에서 **Message Content Intent** 켜고 저장
3. 왼쪽 **OAuth2** 메뉴에서 **Client ID** 복사 → 아래 주소의 `CLIENT_ID` 를 바꿔서 브라우저로 열고 테스트 서버 선택
   ```
   https://discord.com/oauth2/authorize?client_id=CLIENT_ID&permissions=275414887424&scope=bot+applications.commands
   ```
   권한: 채널 보기, 메시지 보내기, 스레드에서 메시지 보내기, 메시지 관리, 파일 첨부, 메시지 기록 보기, 웹후크 관리

> 채널 권한 설정에서 봇 역할의 **메시지 관리**가 막혀 있으면 그 채널은 건너뛴다.

## 2. 실행 (GPU PC, 프로젝트 루트에서)

```bash
.venv/Scripts/python -m pip install -r discord_bot/requirements.txt
cp discord_bot/.env.example discord_bot/.env      # 열어서 DISCORD_TOKEN= 뒤에 토큰 붙여넣기
.venv/Scripts/python discord_bot/bot.py
```

`모델 준비 완료` → `로그인: ...` 이 나오면 동작 중. 끄려면 Ctrl+C.

다른 모델로: `.venv/Scripts/python discord_bot/bot.py --adapter outputs/kanana-lora-run4/best`
(기본은 `config.yaml` 의 `adapter: outputs/kanana-lora-run3/best`)

## 3. 관리자 명령어 (서버 관리 권한이 있는 사람만 보임)

| 명령어 | 설명 |
|---|---|
| `/순화 켜기` · `/순화 끄기` | 서버 전체 켜고 끄기 (기본 켜짐) |
| `/순화 채널제외 채널:` · `/순화 채널포함 채널:` | 채널(또는 스레드·포럼) 단위로 빼기·다시 넣기 |
| `/순화 상태` | 현재 설정, 쓰는 모델, 대기 중인 메시지 수 |

설정은 `discord_bot/guild_settings.json` 에 저장된다.

## 4. 기록 보기

기본은 꺼져 있다. `config.yaml` 의 `log_messages: true` 로 바꾸면 `discord_bot/logs/bot.jsonl` 에 메시지마다 한 줄씩 남는다
(원문, 보인 글, 판정, 사유, 모델 호출 수, 유사도). 잘못 순화하거나 지운 사례를 모아 다음 학습·수정에 쓴다.
메시지 내용이 저장되니 테스트 서버에서만 켜 둔다. `logs/` 는 git 에 안 올라간다.

## 파일

| 파일 | 내용 |
|---|---|
| `bot.py` | 봇 본체 |
| `config.yaml` | 모델 경로, 안내 문구, 처리·기록 설정 |
| `.env.example` | 토큰 자리 (`.env` 로 복사해서 씀) |
| `requirements.txt` | `discord.py`, `pyyaml` |
