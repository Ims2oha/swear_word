"""로컬 LLM(Strata 서버)으로 순화 쌍을 만들어 data/llm_pairs/raw2/{주제}_{유형}.txt 에 저장한다.

python src/generate_llm_pairs.py --topics 게임 --n 30      # 맛보기: 한 주제만 30줄씩
python src/generate_llm_pairs.py                           # 전체. 중간에 꺼지면 같은 명령으로 이어서 한다
  --types K,E,F,J,변형반례_G,G  만들 유형 (H, I 도 가능)
  --n                    주제마다 유형별 목표 줄 수 (기본: K/E/F/G 150, J 60, 변형반례_G 200, H/I 50)
  --out_dir              저장 폴더 (기본 data/llm_pairs/raw2)
  --think                모델이 생각한 뒤 답하게 한다 (느림)

프롬프트는 prompts/llm_pairs_EFG.md(E, F, G)와 llm_pairs_HIJ.md(나머지)에서 읽는다. 목표 줄 수는 build_llm_pairs.py 의 필터를 통과한 것만 센다.
필터에 걸린 줄도 파일에는 남긴다 (build_llm_pairs.py 가 다시 거르고 사유를 build_report.json 에 적는다).

서버 주소와 키: 환경변수 STRATA_URL, STRATA_KEY, STRATA_MODEL -> delegate-worker 의 worker.config(.local).json
-> http://127.0.0.1:8080. 모델을 안 정하면 서버에 올라와 있는 모델을 쓴다.
"""
import argparse
import http.client
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from build_llm_pairs import IDENTITY_TYPES, LLM_DIR, SAME_TARGET_MAX, check, check_identity
from common import ROOT
from profanity import padrip_terms, profanity_terms

PROMPT_FILES = [ROOT / "prompts" / "llm_pairs_EFG.md", ROOT / "prompts" / "llm_pairs_HIJ.md"]
WORKER_DIR = Path.home() / "Documents" / "Claude orchestra" / "worker"
TOPICS = ["게임", "직장", "학교", "연애", "스포츠", "뉴스·정치", "음식", "쇼핑", "커뮤니티", "친구 잡담", "가족", "연예인"]
TARGET_N = {"H": 50, "I": 50, "J": 60, "K": 150, "E": 150, "F": 150, "G": 150, "변형반례_G": 200}
SKIP = {("가족", t) for t in "EFHIJK"}         # 가족 주제의 욕은 패드립이 되기 쉽다. 반례만 만든다
HEADING = {"H": "## 유형 H", "I": "## 유형 I", "J": "## 유형 J", "K": "## 유형 K", "E": "## 유형 E", "F": "## 유형 F", "G": "## 유형 G",
           "변형반례_G": "## 변형반례 G"}
BATCH = 30
# 요청마다 다른 문장이 나오게 상황을 바꿔 준다
MOODS = ["짜증", "자랑", "하소연", "놀람", "부탁", "질문", "농담", "후회", "실망", "신남", "변명", "추천", "불평", "계획", "약속"]
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # 로컬 서버라 프록시를 거치지 않는다


class ServerDown(Exception):
    pass


def keep_awake():
    """돌아가는 동안만 화면 꺼짐·자동 절전을 막는다 (Windows). 절전에 들어가면 서버 연결이 끊긴다.
    PC 설정은 바꾸지 않고, 스크립트가 끝나면 풀린다. 덮개를 닫거나 전원 버튼을 누르는 것은 못 막는다."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x1 | 0x2)   # CONTINUOUS | SYSTEM | DISPLAY


def server_config():
    cfg = {}
    for name in ("worker.config.json", "worker.config.local.json"):
        p = WORKER_DIR / name
        if p.exists():
            cfg.update(json.loads(p.read_text(encoding="utf-8-sig")))
    url = os.environ.get("STRATA_URL") or cfg.get("baseUrl") or "http://127.0.0.1:8080"
    return re.sub(r"/v1$", "", url.rstrip("/")), os.environ.get("STRATA_KEY") or cfg.get("apiKey") or "local"


def request(url, key, path, payload=None, timeout=600):
    """서버 요청. 잠깐 끊긴 것이면 두 번 더 해 본다. 주소와 키는 에러에 찍지 않는다."""
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    for attempt in range(3):
        try:
            with _OPENER.open(urllib.request.Request(url + path, data=data, headers=headers), timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"
            if e.code < 500 and e.code != 429:
                break
        except (OSError, http.client.HTTPException, ValueError) as e:
            err = f"{type(e).__name__}: {getattr(e, 'reason', e)}"
        if attempt < 2:
            time.sleep(3 * (attempt + 1))
    raise ServerDown(err)


def pick_model(url, key):
    models = request(url, key, "/v1/models", timeout=8).get("data", [])
    ids = [m["id"] for m in models]
    want = os.environ.get("STRATA_MODEL")
    if want:
        if want not in ids:
            raise SystemExit(f"STRATA_MODEL={want} 이 서버에 없음. 있는 모델: {ids}")
        return want
    loaded = [m["id"] for m in models if (m.get("status") or {}).get("value") == "loaded"]
    if len(loaded or ids) != 1:
        raise SystemExit(f"쓸 모델을 STRATA_MODEL 로 정해 주세요. 있는 모델: {ids}")
    return (loaded or ids)[0]


def load_prompts():
    """프롬프트 문서에서 유형별 첫 코드 블록을 꺼내 공통 조건을 채운다."""
    text = "\n".join(p.read_text(encoding="utf-8") for p in PROMPT_FILES)

    def block(heading):
        m = re.search(rf"^{re.escape(heading)}.*?^```\n(.*?)^```", text, re.S | re.M)
        if not m:
            raise SystemExit(f"prompts/ 에서 '{heading}' 프롬프트를 못 찾음")
        return m.group(1).strip()

    common = block("## 공통 조건")
    return {t: block(h).replace("{공통 조건}", common) for t, h in HEADING.items()}


def parse(text):
    """답에서 JSON 줄만 꺼낸다 (앞뒤 설명, 코드 블록 표시, 줄 끝 쉼표는 무시)."""
    rows = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if line.startswith("{"):
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if isinstance(o, dict) and isinstance(o.get("input"), str) and isinstance(o.get("target"), str):
                rows.append(o)
    return rows


class PassCounter:
    """필터를 통과하는 줄 세기. build_llm_pairs.py 와 같은 기준 (중복 입력, 같은 정답 5개까지)."""

    def __init__(self, typ, terms, padrip):
        self.typ = typ
        self.identity = typ.rsplit("_", 1)[-1] in IDENTITY_TYPES
        self.terms, self.padrip = terms, padrip
        self.seen, self.targets, self.drops, self.texts = set(), Counter(), Counter(), []

    def add(self, line):
        reason, inp, tgt = check_identity(line, self.padrip) if self.identity else check(line, self.terms, self.padrip,
                                                                                                 self.typ)
        if reason is None and inp in self.seen:
            reason = "dup"
        elif reason is None and self.targets[tgt] >= SAME_TARGET_MAX:
            reason = "same_target_over_5"
        if reason:
            self.drops[reason] += 1
            return
        self.seen.add(inp)
        self.targets[tgt] += 1
        self.texts.append(tgt)

    @property
    def n(self):
        return len(self.seen)


def generate(path, topic, typ, goal, prompt, ask, counter):
    if path.exists():
        old = path.read_text(encoding="utf-8")
        for line in old.splitlines():
            if line.strip():
                counter.add(line)
        if old and not old.endswith("\n"):                       # 쓰다가 꺼져서 잘린 줄
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n")
    start, empty, calls = counter.n, 0, 0
    max_calls = 3 * -(-max(0, goal - counter.n) // BATCH) + 2    # 필터에 많이 걸려도 끝없이 돌지 않게
    while counter.n < goal and calls < max_calls and empty < 3:
        calls += 1
        rng = random.Random(f"{topic}:{typ}:{counter.n}:{calls}:{time.time()}")
        user = prompt.replace("{주제}", topic).replace("{N}", str(BATCH))
        user += f"\n\n이번에는 이런 상황의 문장을 섞는다 (이 단어를 문장에 그대로 쓰지는 않는다): {', '.join(rng.sample(MOODS, 4))}."
        if not counter.identity:                                 # 반례 G 는 LG, 5G 같은 말을 일부러 쓴다
            user += "\n한글로만 쓴다. 한자, 중국어, 영어 단어를 섞지 않는다."
        if counter.texts:
            old = rng.sample(sorted(set(counter.texts)), min(10, len(set(counter.texts))))
            user += "\n이미 만든 문장이다. 이것과 비슷한 문장은 만들지 않는다:\n" + "\n".join(f"- {t}" for t in old)
        t0, before = time.time(), counter.n
        rows = parse(ask(user))
        lines = [json.dumps(r, ensure_ascii=False) for r in rows]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in lines)
        for line in lines:
            counter.add(line)
        empty = empty + 1 if counter.n == before else 0
        print(f"  [{topic}_{typ}] {counter.n}/{goal} (받음 {len(rows)}, 통과 {counter.n - before}, "
              f"{time.time() - t0:.0f}초)", flush=True)
    return counter.n - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", default=",".join(TOPICS), help="쉼표로 구분")
    ap.add_argument("--types", default="K,E,F,J,변형반례_G,G", help=f"쉼표로 구분: {', '.join(HEADING)}")
    ap.add_argument("--n", type=int, help="주제마다 유형별 목표 줄 수")
    ap.add_argument("--out_dir", default=str(LLM_DIR / "raw2"))
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()
    topics = [t.strip() for t in args.topics.split(",") if t.strip()]
    types = [t.strip() for t in args.types.split(",") if t.strip()]
    if set(types) - set(HEADING):
        raise SystemExit(f"없는 유형: {sorted(set(types) - set(HEADING))} (가능: {list(HEADING)})")

    keep_awake()
    prompts = load_prompts()
    lexicon = ROOT / "configs" / "lexicon.tsv"
    terms, padrip = profanity_terms(lexicon), padrip_terms(lexicon)
    url, key = server_config()
    short = []
    try:
        model = pick_model(url, key)
        print(f"모델: {model}", flush=True)

        def ask(user):
            body = {"model": model, "max_tokens": 16000 if args.think else 2500, "temperature": args.temperature,
                    "messages": [{"role": "user", "content": user}]}
            if not args.think:
                body["thinking"] = {"type": "disabled"}
            r = request(url, key, "/v1/messages", body, timeout=1800 if args.think else 240)
            return "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")

        for topic in topics:
            for typ in types:
                if (topic, typ) in SKIP:
                    print(f"  [{topic}_{typ}] 건너뜀 (패드립이 되기 쉬운 주제)")
                    continue
                goal, counter = args.n or TARGET_N[typ], PassCounter(typ, terms, padrip)
                generate(Path(args.out_dir) / f"{topic}_{typ}.txt", topic, typ, goal, prompts[typ], ask, counter)
                print(f"[{topic}_{typ}] 통과 {counter.n}/{goal}, 버린 사유 {dict(counter.drops.most_common())}")
                if counter.n < goal:
                    short.append(f"{topic}_{typ} {counter.n}/{goal}")
    except ServerDown as e:
        raise SystemExit(f"서버 요청 실패: {e}\n만든 것은 저장돼 있음. 서버를 확인하고 같은 명령을 다시 실행하면 이어서 한다.")
    if short:
        print("목표를 못 채운 것 (다시 실행하면 이어서 한다):", ", ".join(short))


if __name__ == "__main__":
    main()
