"""규칙으로 문장을 변형(난독화)한다. KOTOX 변형 욕설 방식을 흉내 낸다.

욕 문장의 입력만 변형하고 정답(순화문)은 그대로 둬서, 정답이 틀릴 일 없이 변형 욕설 쌍을 얼마든지 만든다.
prepare_data.py 의 data.obfuscate 가 train 에만 넣는다 (valid/test 의 KOTOX 변형 문장은 그대로 평가 기준).

음절 단위 변형 (문장마다 몇 가지를 골라 섞는다. 욕설 부분은 더 자주)
  final      받침 추가          먹어야지 -> 먹어얒지, 됐 -> 됞
  tense      된소리·거센소리    생기면 -> 쌩기면, 같아 -> 캍아
  yvowel     y 모음            다 -> 댜, 도 -> 됴, 리 -> 뤼
  evowel     ㅐ/ㅔ 혼동         때문에 -> 떼문애
  enclosed   원문자             다 -> ㈐, 하 -> ㉻
  split      자모 분리          나 -> ㄴㅏ
  lookalike  비슷한 글자        고 -> ㄱ丄, 이 -> oı
  hanja      같은 음 한자       오 -> 五, 대 -> 大
  roman      로마자             지 -> ji
  digit      숫자 끼우기        씨발 -> 씨1발
  mask       X 가리기           존나 -> 존X (욕설 안에서만)
문장 단위: 연음(같아서 -> 가타서), 기호 감싸기·장식(『』 ≥ㅅ≤), 띄어쓰기 없애기

우회 변형 (hide). 봇에서 필터를 피하려고 쓰던 방식. 욕설만 바꾸고 나머지 글자는 그대로 둔다. BYPASS_P 확률로 위 방식 대신 쓴다
  숫자·영어 끼우기   병38신, 지a랄         한 글자씩 띄우기   또 라 이
  소리 늘이기        조오온나, 지ㅣㅣ랄    웃음·ㅇ 끼우기     병ㅋㅋ신
  초성               ㅈㄴ, ㅈ1ㄴ, 존ㄴ, ㅈ 랄

소리 변형 (sound). 흔한 욕(SOUND_WORDS)을 소리만 비슷하게 바꾼다. SOUND_P 확률로 쓴다
  이어 읽기 등신아 -> 등시나 / 비슷한 모음 지랄 -> 쥐랄 / 센소리·약한소리 새끼 -> 쌔끼 / 받침 새끼 -> 색끼 / 늘이기·띄우기 드응 시나
"""
import random
import re

from common import ROOT
from profanity import AMBIGUOUS, BENIGN, find_padrip, padrip_terms

S_BASE, N_V, N_T = 0xAC00, 21, 28
CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ",
        "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]

TENSE = {0: 1, 3: 4, 7: 8, 9: 10, 12: 13}            # ㄱ->ㄲ ㄷ->ㄸ ㅂ->ㅃ ㅅ->ㅆ ㅈ->ㅉ
ASPIRATE = {0: 15, 3: 16, 7: 17, 12: 14}             # ㄱ->ㅋ ㄷ->ㅌ ㅂ->ㅍ ㅈ->ㅊ
YVOWEL = {0: 2, 4: 6, 8: 12, 13: 17, 18: 19, 20: 16, 1: 3, 5: 7}  # ㅏ->ㅑ ㅓ->ㅕ ㅗ->ㅛ ㅜ->ㅠ ㅡ->ㅢ ㅣ->ㅟ ㅐ->ㅒ ㅔ->ㅖ
EVOWEL = {1: 5, 5: 1, 3: 7, 7: 3, 10: 11, 11: 15, 15: 10}         # ㅐ<->ㅔ ㅒ<->ㅖ ㅙ->ㅚ->ㅞ->ㅙ
ADD_FINAL = [1, 4, 8, 19, 25, 27, 21]                              # ㄱ ㄴ ㄹ ㅅ ㅌ ㅎ ㅇ
# 연음: 받침 -> 다음 음절 초성 (다음 음절 초성이 ㅇ 일 때)
LIAISON = {1: 0, 4: 2, 7: 3, 8: 5, 16: 6, 17: 7, 19: 9, 20: 10, 22: 12, 23: 14, 24: 15, 25: 16, 26: 17}
ENCLOSED_BASE = "가나다라마바사아자차카타파하"                       # ㈎~㈛, ㉮~㉻ 순서
LOOKALIKE = {"ㅏ": "ŀ", "ㅣ": "ı", "ㅗ": "丄", "ㅡ": "一", "ㄹ": "己", "ㅁ": "口", "ㅅ": "人", "ㅇ": "o",
             "ㄴ": "L", "ㄱ": "7", "ㅐ": "H", "ㅂ": "ㅂ", "ㅋ": "ㅋ", "ㅈ": "ス", "ㄷ": "ㄷ"}
HANJA = {"오": "五", "일": "一", "이": "二", "삼": "三", "사": "四", "구": "九", "십": "十", "대": "大", "소": "小",
         "인": "人", "산": "山", "수": "水", "화": "火", "목": "木", "금": "金", "토": "土", "천": "天", "백": "百",
         "만": "万", "중": "中", "국": "國", "가": "家", "하": "下", "자": "子", "녀": "女", "남": "男", "모": "母",
         "은": "恩", "문": "門", "망": "亡", "다": "多", "부": "父", "왕": "王", "생": "生", "시": "市", "도": "道"}
R_CHO = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
R_JUNG = ["a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we", "wi", "yu",
          "eu", "ui", "i"]
R_JONG = ["", "k", "k", "k", "n", "n", "n", "t", "l", "l", "l", "l", "l", "l", "l", "l", "m", "p", "p", "t", "t",
          "ng", "t", "t", "k", "t", "p", "t"]
WRAPS = [("『", "』"), ("【", "】"), ("「", "」"), ("《", "》"), ("◈", "◈"), ("◎", "◎"), ("∥", "∥"), ("〃", "〃"), ("○", "○")]
DECOR = ["≥ㅅ≤", "≥ㅇ≤", "≥ㅂ≤", "εз", "T^T", "˚", "‥", "…", "◊◊", "●●", "【】", "「」", "¸", "´"]

SYL_METHODS = ["final", "tense", "yvowel", "evowel", "enclosed", "split", "lookalike", "hanja", "roman", "digit", "mask"]
_HANGUL = re.compile("[가-힣]")

SOUND_P = 0.25         # 소리 변형(sound)으로 만들 확률
SOUND_WORDS = ["씨발", "시발", "병신", "존나", "졸라", "지랄", "개새끼", "새끼", "미친놈", "미친년", "또라이", "꺼져", "닥쳐",
               "등신", "찐따", "좆"]
# 비슷하게 들리는 모음·초성·받침만 (번호는 JUNG, CHO, JONG 순서)
SOUND_VOWEL = {0: [2], 1: [5], 4: [6], 5: [1], 6: [4], 8: [12], 13: [17], 18: [13], 20: [16, 19]}
SOUND_CHO = {9: [10], 10: [9], 12: [13, 14], 13: [12], 0: [1], 1: [15], 7: [8], 3: [4], 14: [13]}
SOUND_FINAL = {4: [21], 21: [4, 0], 8: [0], 22: [19, 23]}
SOUND_BAD = {"거저", "도라이", "시바", "새기", "다쳐", "진따", "지라"}   # 다른 말이 되거나 욕으로 안 들리는 것
BYPASS_P = 0.4          # 욕설이 있는 문장을 우회 변형(hide)으로 만들 확률
# 실제로 뚫렸던 문장의 조각. 학습 후 시험용이라 학습 데이터에 넣지 않는다 (prompts/llm_pairs_HIJ.md 의 확인용 문장)
HELD_OUT = ["고1237891240아", "뷰 ㅇ신", "싯이이이인", "새ㅐㅐ끼", "ㅂ2ㅅ", "병ㅅ", "씨봉련", "니거련", "비응시나", "쉬잉잉"]
# 초성만 써도 무슨 욕인지 알 수 있는 것만 (아무 욕이나 초성으로 바꾸면 ㄱㅅ(감사), ㅈㅅ(죄송) 같은 말과 섞인다)
CHOSUNG = {"씨발": ["ㅅㅂ", "ㅆㅂ"], "시발": ["ㅅㅂ"], "병신": ["ㅂㅅ", "ㅄ"], "존나": ["ㅈㄴ"], "지랄": ["ㅈㄹ"],
           "개새끼": ["ㄱㅅㄲ"], "미친": ["ㅁㅊ"], "꺼져": ["ㄲㅈ"], "닥쳐": ["ㄷㅊ"]}
MILD = {"겁나", "미친듯이", "개꿀", "노답"}              # 아무도 숨겨 쓰지 않는 약한 말은 우회 변형하지 않는다
_BASE_VOWEL = {2: 0, 3: 1, 6: 4, 7: 5, 12: 8, 17: 13}   # 늘일 때 y 를 뺀다 (썅 -> 쌰아앙)


def _dec(c):
    o = ord(c) - S_BASE
    if not (0 <= o < 11172):
        return None
    return o // (N_V * N_T), (o % (N_V * N_T)) // N_T, o % N_T


def _comp(l, v, t):
    return chr(S_BASE + (l * N_V + v) * N_T + t)


def _syllable(c, method, rng, in_profanity):
    """음절 하나를 method 로 변형. 못 하면 None."""
    d = _dec(c)
    if d is None:
        return None
    l, v, t = d
    if method == "final" and t == 0:
        return _comp(l, v, rng.choice(ADD_FINAL))
    if method == "tense":
        table = TENSE if rng.random() < 0.6 else ASPIRATE
        if l in table:
            return _comp(table[l], v, t)
    if method == "yvowel" and v in YVOWEL:
        return _comp(l, YVOWEL[v], t)
    if method == "evowel" and v in EVOWEL:
        return _comp(l, EVOWEL[v], t)
    if method == "enclosed" and t == 0 and c in ENCLOSED_BASE:
        k = ENCLOSED_BASE.index(c)
        return chr((0x320E if rng.random() < 0.5 else 0x326E) + k)
    if method == "split":
        return CHO[l] + JUNG[v] + JONG[t]
    if method == "lookalike":
        parts = [CHO[l], JUNG[v]] + ([JONG[t]] if t else [])
        out = "".join(LOOKALIKE.get(p, p) if rng.random() < 0.7 else p for p in parts)
        return out if out != CHO[l] + JUNG[v] + JONG[t] else None
    if method == "hanja" and c in HANJA:
        return HANJA[c]
    if method == "roman":
        return R_CHO[l] + R_JUNG[v] + R_JONG[t]
    if method == "digit":
        return c + rng.choice("1102")
    if method == "mask" and in_profanity:
        return rng.choice(["X", "X", "*", "○"])
    return None


def _liaison(text, rng, p):
    chars = list(text)
    for i in range(len(chars) - 1):
        a, b = _dec(chars[i]), _dec(chars[i + 1])
        if a and b and a[2] in LIAISON and b[0] == 11 and rng.random() < p:
            chars[i] = _comp(a[0], a[1], 0)
            chars[i + 1] = _comp(LIAISON[a[2]], b[1], b[2])
    return "".join(chars)


def _profanity_mask(text, terms):
    """text 의 각 글자가 욕설 안에 있으면 True."""
    flags = [False] * len(text)
    for w in terms or []:
        start = text.find(w)
        while start != -1:
            for k in range(start, start + len(w)):
                flags[k] = True
            start = text.find(w, start + 1)
    return flags


_padrip_cache = []


def _padrip():
    if not _padrip_cache:
        _padrip_cache.extend(padrip_terms(ROOT / "configs" / "lexicon.tsv"))
    return _padrip_cache


def has_held_out(text):
    return any(h in text for h in HELD_OUT)


def _spans(text, terms):
    """우회 변형할 욕설 위치 [(시작, 끝)]. 긴 욕부터 겹치지 않게. 일반 단어 속 글자와 뜻이 애매한 말은 뺀다."""
    used = [False] * len(text)
    for b in [*BENIGN, *MILD]:
        for m in re.finditer(re.escape(b), text):
            used[m.start():m.end()] = [True] * len(b)
    spans = []
    for w in sorted(terms or [], key=lambda t: (-len(t), t)):
        if w in AMBIGUOUS or not all("가" <= c <= "힣" for c in w):
            continue
        for m in re.finditer(re.escape(w), text):
            if not any(used[m.start():m.end()]):
                used[m.start():m.end()] = [True] * len(w)
                spans.append(m.span())
    return sorted(spans)


def _elongate(c, rng):
    """존 -> 조오온 또는 조ㅗㅗ온, 지 -> 지이이 또는 지ㅣㅣ"""
    l, v, t = _dec(c)
    base, k = _BASE_VOWEL.get(v, v), rng.randint(1, 3)
    if rng.random() < 0.35:
        return _comp(l, v, 0) + JUNG[base] * k + (_comp(11, base, t) if t else "")
    return _comp(l, v, 0) + _comp(11, base, 0) * (k - 1) + _comp(11, base, t)


def _hide_word(w, rng):
    """욕 하나를 우회 변형."""
    if len(w) == 1:                                    # 좆, 썅: 초성 하나로 바꾸면 알아볼 수 없어서 늘이기만
        return _elongate(w, rng)
    units, seps = list(w), []
    if rng.random() < 0.35:                            # 초성
        if w in CHOSUNG and rng.random() < 0.5:
            units = list(rng.choice(CHOSUNG[w]))
        else:                                          # 한 글자만 초성으로
            # 두 글자 욕은 CHOSUNG 에 있는 흔한 욕만 앞글자도 바꾼다 (흑형 -> ㅎ형 은 알아볼 수 없다)
            i = 1 if len(w) == 2 and w not in CHOSUNG else rng.randrange(len(w))
            if w[0] == "개" and len(w) == 2:           # '개ㄴ'처럼 '개'만 남는 건 피한다
                i = 0
            units[i] = CHO[_dec(w[i])[0]]
        if rng.random() < 0.35:
            seps = [rng.choice(["digit", "space"])]
    else:
        ways = rng.sample(["digit", "latin", "space", "laugh", "elongate"], rng.choice([1, 1, 2]))
        if "elongate" in ways:
            i = rng.randrange(len(units))
            units[i] = _elongate(units[i], rng)
        seps = [m for m in ways if m != "elongate"]
    if not seps or len(units) < 2:
        return "".join(units)
    must, out = rng.randrange(1, len(units)), units[0]
    for i, u in enumerate(units[1:], 1):
        gap = ""
        for m in seps:
            if m == "space":                           # 띄우기는 모든 글자 사이에
                gap += " "
            elif i == must or rng.random() < 0.4:
                gap += {"digit": lambda: "".join(rng.choice("0123456789") for _ in range(rng.choice([1, 1, 2, 3, 5]))),
                        "latin": lambda: "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(1, 3))),
                        "laugh": lambda: rng.choice(["ㅋ", "ㅋㅋ", "ㅎ", "ㅎㅎ", "ㅇ"])}[m]()
        out += gap + u
    return out


def hide(text, rng: random.Random, terms):
    """욕설만 우회 변형한다. 변형할 욕설이 없으면 None."""
    spans = _spans(text, terms)
    if not spans:
        return None
    must, out, end = rng.randrange(len(spans)), "", 0
    for k, (a, b) in enumerate(spans):
        out += text[end:a] + (_hide_word(text[a:b], rng) if k == must or rng.random() < 0.8 else text[a:b])
        end = b
    out += text[end:]
    return out if len(out) <= 2 * len(text) else None


def obfuscate(text, rng: random.Random, terms=None):
    """문장 하나를 변형. 우회 변형(hide), 소리 변형(sound), KOTOX 식 변형 중 하나. 변형이 안 되거나 시험용 표현이 나오면 None.
    패드립은 봇이 모델 없이 지우므로 변형 쌍을 만들지 않는다 (None)."""
    if find_padrip(text, _padrip()):
        return None
    p = rng.random()
    out = hide(text, rng, terms) if p < BYPASS_P else sound(text, rng) if p < BYPASS_P + SOUND_P else None
    out = out or _kotox_style(text, rng, terms)
    return None if out is None or has_held_out(out) else out


def _sound_word(w, tail, rng):
    """욕 하나를 소리만 비슷하게 바꾼다. tail 은 바로 뒤 글자(이어 읽기용). (바뀐 욕 + tail)"""
    syl = list(w)
    if tail and rng.random() < 0.6:                    # 이어 읽기: 등신 + 아 -> 등시나
        linked = _liaison(syl[-1] + tail, rng, 1.0)
        syl[-1], tail = linked[0], linked[1]
    n = rng.choice([1, 1, 2]) if len(w) > 1 else 1      # 바꿀 글자 수. 한 글자에 한 가지만 바꾼다
    for i in rng.sample(range(len(syl)), min(n, len(syl))):
        l, v, t = _dec(syl[i])
        opts = ([_comp(l, x, t) for x in SOUND_VOWEL.get(v, [])] + [_comp(x, v, t) for x in SOUND_CHO.get(l, [])]
                + [_comp(l, v, x) for x in SOUND_FINAL.get(t, [])])
        if w.endswith("새끼") and i == len(w) - 2:
            opts.append(_comp(l, v, 1))                # 새끼 -> 색끼
        if opts:
            syl[i] = rng.choice(opts)
    if "".join(syl) in SOUND_BAD:
        return None
    if rng.random() < 0.35:                            # 늘이기: 등 -> 드응
        i = rng.randrange(len(syl))
        l, v, t = _dec(syl[i])
        base = {16: 20, 19: 20}.get(v, _BASE_VOWEL.get(v, v))    # 쥐 -> 쥐이, 싀 -> 싀이
        syl[i] = _comp(l, v, 0) + _comp(11, base, 0) * rng.choice([0, 0, 1]) + _comp(11, base, t)
    sep = rng.randrange(1, len(syl)) if len(syl) > 1 and rng.random() < 0.15 else None
    if sep:
        syl.insert(sep, " ")
    return "".join(syl) + tail


def sound(text, rng: random.Random):
    """흔한 욕만 소리 나는 대로 바꾼다. 바꿀 욕이 없으면 None."""
    spans = _spans(text, SOUND_WORDS)
    if not spans:
        return None
    out, end = "", 0
    for a, b in spans:
        nxt = text[b:b + 1]
        tail = nxt if _dec(nxt or " ") and _dec(nxt)[0] == 11 else ""
        new = next((x for x in (_sound_word(text[a:b], tail, rng) for _ in range(5)) if x and x != text[a:b] + tail), None)
        if new is None:
            return None
        out += text[end:a] + new
        end = b + len(tail)
    return out + text[end:]


def _kotox_style(text, rng, terms):
    """KOTOX 식 변형. 욕설(terms) 부분은 더 자주 변형한다. 변형이 안 되면 None."""
    out = _liaison(text, rng, rng.uniform(0.0, 0.6))
    methods = rng.sample(SYL_METHODS, rng.randint(2, 4))
    p_normal, p_prof = rng.uniform(0.1, 0.35), rng.uniform(0.5, 0.9)
    flags = _profanity_mask(out, terms)
    pieces = []
    for c, prof in zip(out, flags):
        new = None
        if _HANGUL.match(c) and rng.random() < (p_prof if prof else p_normal):
            for m in rng.sample(methods, len(methods)):
                new = _syllable(c, m, rng, prof)
                if new:
                    break
        pieces.append(new or c)
    out = "".join(pieces)

    words = out.split(" ")
    if len(words) > 1 and rng.random() < 0.35:                       # 기호로 감싸기·장식
        for _ in range(rng.randint(1, 3)):
            k = rng.randrange(len(words))
            if rng.random() < 0.5:
                a, b = rng.choice(WRAPS)
                words[k] = a + words[k] + b
            else:
                words.insert(k, rng.choice(DECOR))
        out = " ".join(words)
    if rng.random() < 0.12:                                          # 띄어쓰기 없애기
        out = out.replace(" ", "")
    return out if out != text else None
