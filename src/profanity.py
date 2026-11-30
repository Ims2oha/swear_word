"""욕설 목록과 문자열 매칭 (torch 없이 쓸 수 있게 따로 둔다).

PROFANITY       : 평가 지표(prof_in/prof_out)용 고정 목록. 바꾸면 이전 평가 결과와 비교가 안 된다.
profanity_terms : lexicon.tsv + PROFANITY + EXTRA_PROFANITY. 데이터 필터와 봇의 1차 필터·잔존 검사용.
"""
import re

from augment import load_lexicon

PROFANITY = ["씨발", "시발", "ㅅㅂ", "ㅆㅂ", "병신", "ㅂㅅ", "개새끼", "좆", "존나", "졸라", "지랄", "썅", "미친놈", "미친년"]

# 사전·PROFANITY 에 없는 욕
EXTRA_PROFANITY = ["염병", "빌어먹을", "엿같", "개소리", "아가리", "처먹", "븅신", "개빡", "개짜증", "씹"]
# 한 글자지만 일반 단어에 거의 안 나와서 그대로 검사하는 것
SINGLE_OK = {"좆", "썅", "ㅄ"}
# 일반 뜻으로도 쓰이는 말 ('죽어버린', '쓰레기 양'). 봇의 잔존 검사에서는 빼고 모델 판단에 맡긴다
AMBIGUOUS = {"죽어", "쓰레기"}
# 단 AMBIGUOUS 단어가 사람을 욕하는 형태로 남으면 잔존으로 본다 ('쓰레기 양', '쓰레기장', '죽어버린'은 안 걸림)
AMBIGUOUS_INSULT = ["쓰레기들", "쓰레기 같은", "쓰레기같은", "쓰레기 같네", "쓰레기같네", "쓰레기야", "쓰레기 새끼",
                    "쓰레기새끼", "죽어라", "죽어버려", "죽어 버려", "죽어버리라고"]
# 욕설 문자열을 품은 일반 단어. 검사 전에 지운다 (게이머의 '게이', 불이 꺼져의 '꺼져' 등)
BENIGN = ["게이머", "게이밍", "게이트", "게이지", "새끼손가락", "걸레질", "영향을 미친", "미친다",
          "시발점", "졸라맨", "졸라서", "졸라대", "졸라 대",
          "불이 꺼져", "불 꺼져", "화면이 꺼져", "전원이 꺼져", "꺼져 있", "꺼져서", "꺼져버", "다 뒤져", "뒤져 봤", "뒤져봤",
          "애비뉴", "에미넴", "에미레이트", "미니미", "봉신연의", "봉신방"]

# 패드립(부모·가족 욕): 봇은 순화하지 않고 바로 지운다. lexicon.tsv 의 padrip 분류 + 아래 규칙
_PARENT = "(?:엄마|어머니|엄니|어매|어메|엄매|옴마|어무이|애미|에미|아빠|아버지|아배|애비|부모)"   # 사투리·변형 포함
PADRIP_PATTERNS = [re.compile(p) for p in [
    r"니엄(?!마)",                                   # '니엄'은 패드립, '니엄마'는 평범한 말일 수 있음
    # '느그 엄마/어매/애비'는 느금마(느그 엄마 줄임)와 같은 시비. 사투리 평서문도 걸리는 건 감수
    # ('니 엄마', '너네 엄마'는 평범한 말이 많아서 넣지 않는다)
    rf"느그\s*{_PARENT}",
    # '니' + 사투리·낮춰 부르는 부모 말 (니어매, 니 애비). 표준어 '니 엄마/아빠/어머니'는 평범한 말이 많아 뺀다
    r"(?<![가-힣])니\s*(?:어매|어메|엄매|옴마|어무이|애미|에미|애비|아배)",   # '언니 어매'는 안 걸리게 단어 첫 글자 '니'만
    rf"{_PARENT}\s*(?:창녀|창년|걸레)", rf"(?:창녀|창년|걸레)\s*(?:같은\s*)?{_PARENT}",
    # 부모 + 바로 뒤 저속한 죽음 표현 (사이엔 조사·'나가'만. '엄마가 내 방 뒤졌어'는 안 걸림)
    rf"{_PARENT}\s*(?:나가|이|가|는|도)?\s*(?:뒤짐|뒤졌|뒤진|뒤지라|뒤져라|뒤져버|뒈지|뒈졌|뒈짐|디짐|디졌|디진)",
    rf"{_PARENT}\s*없는\s*(?:놈|새끼|년|것|애)",
]]


def profanity_terms(lexicon_path):
    lex = load_lexicon(lexicon_path)
    terms = set(PROFANITY) | set(EXTRA_PROFANITY)
    for entries in lex.values():
        for word, _, variants in entries:
            terms.add(word)
            terms.update(variants)
    # 한 글자는 일반 단어에 많이 들어 있어서 뺀다 ('개', '씹'(씹다)). '개-' 강조는 EXTRA_PROFANITY 로 일부 잡는다
    # 단 SINGLE_OK 는 일반 단어에 거의 안 나와서 남긴다
    # 긴 것부터: strip_profanity 가 '아 씨발'을 '씨발'보다 먼저 지우게
    return sorted((t for t in terms if len(t.replace(" ", "")) >= 2 or t in SINGLE_OK), key=lambda t: (-len(t), t))


def _mask_benign(text):
    for b in BENIGN:
        text = text.replace(b, " ")
    return text


def find_profanity(text, terms):
    """처음 찾은 욕설 (없으면 None)."""
    t = _mask_benign(text)
    return next((w for w in terms if w in t), None)


_JAMO = re.compile("[ㄱ-ㅎㅏ-ㅣ]")
_LAUGH = re.compile("[ㅋㅎㅠㅜ]")
_SYM = re.compile(r"[^\w\s.,!?~…'\"()\-:;%/+&@#*^ㄱ-ㅎㅏ-ㅣ가-힣]")       # 문장부호가 아닌 특수 기호
_LATIN_HANGUL = re.compile(r"[가-힣][A-Za-z]|[A-Za-z][가-힣]")             # 한 단어 안에 한글·영어가 붙음
_HAN = re.compile(r"[一-鿿㐀-䶿]")


def looks_obfuscated(text):
    """변형 욕설 흔적 (사전 매칭으로 못 잡는 걸 모델로 보내기 위한 것).
    웃음이 아닌 낱자모 2개 이상, 특수 기호 2개 이상, 한글·영어 붙여 쓰기, 한자 섞기 중 하나."""
    return (sum(1 for c in _JAMO.findall(text) if not _LAUGH.match(c)) >= 2
            or len(_SYM.findall(text)) >= 2
            or bool(_LATIN_HANGUL.search(text))
            or bool(_HAN.search(text)))


def padrip_terms(lexicon_path):
    lex = load_lexicon(lexicon_path)
    return sorted({t for w, _, v in lex.get("padrip", []) for t in [w, *v]}, key=lambda t: (-len(t), t))


def find_padrip(text, terms):
    """패드립 (원문과 변형을 정리한 글 둘 다 본다). 없으면 None."""
    for t in (text, reveal(text)):
        hit = find_profanity(t, terms) or next((m.group(0) for p in PADRIP_PATTERNS for m in [p.search(t)] if m), None)
        if hit:
            return hit
    return find_mixed(text, terms)


# ---- 숨은 욕 찾기: 변형을 정리한 글(reveal)을 사전과 비교한다
_S_BASE = 0xAC00
_KEEP = re.compile("[^가-힣ㄱ-ㅎ]")             # 한글 음절·자음 낱자만 남긴다 (숫자·영어·기호·모음 낱자는 뺌)
_HAS_KO = re.compile("[가-힣ㄱ-ㅎㅏ-ㅣ]")
_REPEAT = re.compile(r"(.)\1+")


_Y_BASE = {2: 0, 3: 1, 6: 4, 7: 5, 12: 8, 17: 13}   # ㅑ->ㅏ ㅒ->ㅐ ㅕ->ㅓ ㅖ->ㅔ ㅛ->ㅗ ㅠ->ㅜ (늘일 때 같은 소리로 봄)


def _merge_elongation(t):
    """늘인 소리 줄이기: 받침 없는 글자 뒤에 같은(비슷한) 모음의 'ㅇ' 글자가 오면 합친다
    (부우웅 -> 붕, 시이인 -> 신, 슈우발 -> 슈발)."""
    out = []
    for c in t:
        if out and "가" <= out[-1] <= "힣" and "가" <= c <= "힣":
            a, b = ord(out[-1]) - _S_BASE, ord(c) - _S_BASE
            va, vb = (a // 28) % 21, (b // 28) % 21
            if a % 28 == 0 and b // 588 == 11 and _Y_BASE.get(va, va) == _Y_BASE.get(vb, vb):
                out[-1] = chr(_S_BASE + a + b % 28)
                continue
        out.append(c)
    return "".join(out)


def reveal(text):
    """변형을 정리한 검사용 글. 사람에게 보여 주지 않고 사전 비교에만 쓴다.
      애21234131미 -> 애미 (한글 사이 숫자·영어·기호 빼기)
      고 아 새 끼 인 가? -> 고아새끼인가 (한 글자씩 띄운 부분 붙이기. '회의 시 발표'처럼 두 글자 단어 옆은 안 붙임)
      새ㅐㅐㅐ끼, ㅋㅋ -> 새끼 (모음 낱자·웃음 빼고 반복 줄이기)
    """
    toks = []
    for tok in text.split():
        t = _KEEP.sub("", tok) if _HAS_KO.search(tok) else ""
        t = _merge_elongation(_REPEAT.sub(r"\1", re.sub("[ㅋㅎㅇ]", "", t)))   # 웃음·'ㅇ' 낱자는 소리 없는 채움
        if t:
            toks.append(t)
    out, run = [], []
    for t in toks + [None]:
        if t is not None and len(t) == 1:
            run.append(t)
            continue
        if run:
            out.append("".join(run))
            run = []
        if t is not None:
            out.append(t)
    return " ".join(out)


# ---- 글자와 초성 섞어 쓰기 (병ㅅ, ㅅ발, 씨ㅂ). 단어 전체를 초성으로 바꾸지 않는다 ('수박'이 'ㅅㅂ'으로 걸리지 않게)
_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_PLAIN = {"ㄲ": "ㄱ", "ㄸ": "ㄷ", "ㅃ": "ㅂ", "ㅆ": "ㅅ", "ㅉ": "ㅈ"}      # 된소리는 예사소리 초성으로 써도 같은 걸로
_SYL = re.compile("[가-힣]")
_CONS = re.compile("[ㄱ-ㅎ]")
_WEAK = {"개"}                                   # 너무 흔한 앞글자: 이것 + 낱자 하나(개ㄱ)로는 욕으로 안 봄
_mixed_cache = {}


def _mixed_patterns(terms):
    key = id(terms)
    if key not in _mixed_cache:
        pats = []
        for w in terms:
            if len(w) >= 2 and all("가" <= c <= "힣" for c in w):       # 음절로만 된 욕만 (ㅂㅅ 같은 건 이미 사전에 있음)
                parts = []
                for c in w:
                    cho = _CHO[(ord(c) - _S_BASE) // 588]
                    alts = {c, cho, _PLAIN.get(cho, cho)}
                    parts.append("(?:" + "|".join(sorted(alts)) + ")")
                pats.append((w, re.compile("".join(parts))))
        _mixed_cache[key] = (terms, pats)                 # terms 를 같이 잡아 둬서 id 가 재사용되지 않게
    return _mixed_cache[key][1]


def find_mixed(text, terms):
    """한 단어 안에 음절과 자음 낱자가 섞여 있을 때, 욕의 글자 자리마다 원래 글자나 그 초성이 온 형태를 찾는다.
    남은 음절은 욕의 글자와 정확히 같아야 한다 (병ㅅ·ㅂ신 -> 병신, 수박ㄱㄱ 은 안 걸림)."""
    for tok in reveal(text).split():
        if not (_SYL.search(tok) and _CONS.search(tok)):
            continue
        for w, pat in _mixed_patterns(terms):
            for m in pat.finditer(tok):
                g = m.group(0)
                if not (_SYL.search(g) and _CONS.search(g)):      # 섞인 부분이어야 함 (ㄱㄱ 만으로는 안 됨)
                    continue
                if len(g) == 2 and _SYL.search(g).group(0) in _WEAK:   # '개ㄱㄱ'(개 고고) 같은 말은 넘김
                    continue
                return w
    return None


def find_hidden(text, terms):
    """원문에는 없지만 변형을 정리하면 나오는 욕 (없으면 None)."""
    return find_profanity(reveal(text), terms) or find_mixed(text, terms)


def strip_profanity(text, terms):
    """욕설 문자열을 지운 문장 (순화 결과와 비교할 기준)."""
    for w in terms:
        if w in text and w in _mask_benign(text):
            text = text.replace(w, " ")
    return " ".join(text.split())
