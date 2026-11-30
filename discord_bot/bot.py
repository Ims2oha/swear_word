"""욕설 순화 디스코드 봇.

실행 (프로젝트 루트에서): .venv/Scripts/python discord_bot/bot.py [--adapter outputs/...]
설정: discord_bot/config.yaml   토큰: discord_bot/.env (DISCORD_TOKEN=...)

메시지마다 src/moderate.py 의 Moderator 로 판단한다.
  pass    : 그대로 둔다
  rewrite : 원본을 지우고, 웹후크로 작성자 이름·프로필 사진 그대로 순화문 + 안내 문구를 올린다
  block   : 순화에 실패하면 원본을 지우고 삭제 안내를 잠깐 띄운다

관리자 명령어 (서버 관리 권한): /순화 켜기 · 끄기 · 채널제외 · 채널포함 · 상태
"""
import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import discord
import yaml
from discord import app_commands

BOT_DIR = Path(__file__).resolve().parent
ROOT = BOT_DIR.parent
sys.path.insert(0, str(ROOT / "src"))

from profanity import find_hidden, find_padrip, find_profanity  # noqa: E402  (src 경로를 넣은 뒤에 불러온다)

log = logging.getLogger("bot")

_SENT_SEP = r"(?<=[.!?…~])\s+"        # 문장 끝 뒤의 공백
# 모델에 넣지 않고 그대로 두는 부분: 코드, 링크, 커스텀 이모지, 멘션, 타임스탬프
_PROTECTED = re.compile(r"```.*?```|`[^`\n]+`|https?://\S+|www\.\S+|<a?:\w+:\d+>|<@[!&]?\d+>|<#\d+>|<t:\d+(?::\w)?>",
                        re.S)
_CODE = re.compile(r"(```|`)(.*)\1", re.S)                       # 코드: (백틱, 안의 글)


# ---------------------------------------------------------------- 글 다루기 (discord 객체 없이 테스트 가능)

def load_env(path: Path):
    """.env 의 KEY=VALUE 를 환경 변수로 (이미 있으면 그대로)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _units(text, sep_pattern):
    """text 를 [(조각, 뒤 구분자)] 로. 이어 붙이면 text."""
    parts = re.split(f"({sep_pattern})", text)
    return [(parts[i], parts[i + 1] if i + 1 < len(parts) else "") for i in range(0, len(parts), 2)]


def _pack(units, max_chars):
    """이웃한 조각을 max_chars 안에서 합친다."""
    out = []
    for t, s in units:
        if out and len(out[-1][0]) + len(out[-1][1]) + len(t) <= max_chars:
            pt, ps = out[-1]
            out[-1] = (pt + ps + t, s)
        else:
            out.append((t, s))
    return out


def _split_line(line, max_chars):
    if len(line) <= max_chars:
        return [(line, "")]
    res = []
    for t, s in _pack(_units(line, _SENT_SEP), max_chars):
        if len(t) <= max_chars:
            res.append((t, s))
            continue
        words = _pack(_units(t, r"\s+"), max_chars)          # 문장 하나가 길면 띄어쓰기로
        for k, (w, ws) in enumerate(words):
            tail = s if k == len(words) - 1 else ws
            chunks = [w[i:i + max_chars] for i in range(0, len(w), max_chars)] or [""]   # 그래도 길면 글자로
            for j, c in enumerate(chunks):
                res.append((c, tail if j == len(chunks) - 1 else ""))
    return res


def _split_plain(text, max_chars):
    out = []
    lines = text.split("\n")
    for li, line in enumerate(lines):
        end = "\n" if li < len(lines) - 1 else ""
        pieces = _split_line(line, max_chars)
        for k, (p, sep) in enumerate(pieces):
            out.append((p, sep + (end if k == len(pieces) - 1 else "")))
    return out


def _append_sep(out, sep):
    p, s = out[-1]
    out[-1] = (p, s + sep)


def split_text(text, max_chars, is_bad=None):
    """메시지를 모델에 넣을 조각으로. [(조각, 뒤 구분자)] 를 이어 붙이면 원문이 된다.
    링크·이모지·멘션·코드는 구분자에 넣어서 모델이 건드리지 않게 하고,
    나머지 글은 줄 → 문장 단위로 나눈다 (모델은 한 문장, 200자 이하로 학습함).
    is_bad(글) 이 참인 코드(`시발`)는 백틱만 구분자로 두고 안의 글을 순화한다 (코드로 감싸 검사 피하기 막기)."""
    out, pos = [], 0
    for m in _PROTECTED.finditer(text):
        out += _split_plain(text[pos:m.start()], max_chars)
        code = _CODE.fullmatch(m.group(0))
        if code and is_bad and is_bad(code.group(2)):
            _append_sep(out, code.group(1))
            out += _split_plain(code.group(2), max_chars)
            _append_sep(out, code.group(1))
        else:
            _append_sep(out, m.group(0))
        pos = m.end()
    return out + _split_plain(text[pos:], max_chars)


def combine(pieces, decisions):
    """조각별 판단 -> (메시지 판단, 보일 글). 하나라도 block 이면 block (패드립 포함), 하나라도 rewrite 면 rewrite."""
    acts = {d.action for d in decisions if d}
    action = "block" if "block" in acts else "rewrite" if "rewrite" in acts else "pass"
    text = "".join((_keep_space(p, d.output) if d and d.action == "rewrite" else p) + sep
                   for (p, sep), d in zip(pieces, decisions))
    return action, text


def _keep_space(piece, out):
    """조각 앞뒤 공백을 순화문에도 붙인다 (링크·멘션 옆 띄어쓰기 유지)."""
    core = piece.strip()
    lead, trail = piece[:piece.index(core)], piece[piece.index(core) + len(core):]
    return lead + out.strip() + trail


def webhook_username(name):
    """웹후크 이름 제한: 1~80자, 'discord'·'clyde' 포함 금지."""
    name = re.sub("(?i)discord", "Disc0rd", name or "")
    name = re.sub("(?i)clyde", "Clyd3", name).strip()
    return (name or "익명")[:80]


def fit(text, extra_len, limit=2000):
    """디스코드 글자 수 제한(2000)에 맞게 순화문을 자른다."""
    room = limit - extra_len
    return text if len(text) <= room else text[:max(0, room - 1)] + "…"


def snapshots(m):
    """전달(Forward)된 메시지의 원본 사본들 (discord.py 2.5+). 없으면 빈 목록."""
    return list(getattr(m, "message_snapshots", None) or [])


def all_attachments(m):
    """메시지 첨부파일 + 전달된 원본의 첨부파일."""
    return list(m.attachments) + [a for sn in snapshots(m) for a in (getattr(sn, "attachments", None) or [])]


_TEXT_EXT = (".txt", ".md", ".log", ".csv", ".json")


def is_text_attachment(a):
    return (a.content_type or "").startswith("text/") or (a.filename or "").lower().endswith(_TEXT_EXT)


def is_forward(m):
    return not (m.content or "").strip() and bool(snapshots(m))


def message_text(m):
    """검사할 글. 전달된 메시지는 글이 content 가 아니라 원본 사본에 들어 있다."""
    if (m.content or "").strip():
        return m.content
    return "\n".join(s.content for s in snapshots(m) if (getattr(s, "content", "") or "").strip())


class GuildSettings:
    """서버별 설정 (켜기/끄기, 제외 채널). discord_bot/guild_settings.json 에 저장."""
    DEFAULT = {"enabled": True, "excluded": []}

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def get(self, guild_id):
        return {**self.DEFAULT, **self.data.get(str(guild_id), {})}

    def update(self, guild_id, **kw):
        self.data[str(guild_id)] = {**self.get(guild_id), **kw}
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- 봇

class RefineBot(discord.Client):
    def __init__(self, cfg, moderator):
        intents = discord.Intents.default()
        intents.message_content = True
        # 봇이 보내는 모든 메시지에서 멘션 알림을 끈다 (@everyone, 사람 멘션이 다시 울리지 않게)
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self.tree = app_commands.CommandTree(self)
        self.cfg, self.mod = cfg, moderator
        self.settings = GuildSettings(BOT_DIR / "guild_settings.json")
        self.queue = asyncio.Queue()
        self.executor = ThreadPoolExecutor(max_workers=1)   # 모델은 한 번에 하나씩 (GPU 하나)
        self.webhooks = {}
        self.log_path = BOT_DIR / "logs" / "bot.jsonl" if cfg.get("log_messages") else None

    async def setup_hook(self):
        self.tree.add_command(build_commands(self))
        self.worker = asyncio.create_task(self._worker())

    async def _sync(self, guild):
        # 서버별 등록은 바로 반영된다 (전역 등록은 최대 1시간 걸림)
        self.tree.copy_global_to(guild=guild)
        await self.tree.sync(guild=guild)

    async def on_ready(self):
        for g in self.guilds:
            try:
                await self._sync(g)
            except discord.HTTPException as e:
                log.warning("명령어 등록 실패 (%s): %s", g.name, e)
        log.info("로그인: %s, 서버 %d개", self.user, len(self.guilds))

    async def on_guild_join(self, guild):
        await self._sync(guild)

    # ------------------------------------------------------------ 메시지 받기

    def is_bad(self, text):
        """사전·숨은 욕·패드립 검사 (모델 없이). 코드로 감싼 글을 순화할지 정할 때 쓴다."""
        terms = getattr(self.mod, "terms", [])
        return bool(find_profanity(text, terms) or find_hidden(text, terms)
                    or find_padrip(text, getattr(self.mod, "padrip", [])))

    def should_check(self, m: discord.Message):
        if m.guild is None or m.author.bot or m.webhook_id:
            return False
        if not message_text(m).strip() and not any(is_text_attachment(a) for a in all_attachments(m)):
            return False
        if m.type not in (discord.MessageType.default, discord.MessageType.reply):
            return False
        s = self.settings.get(m.guild.id)
        if not s["enabled"]:
            return False
        ch = m.channel
        parent = getattr(ch, "parent", None)                        # 스레드면 부모 채널
        ids = {ch.id, getattr(ch, "parent_id", None), getattr(ch, "category_id", None),
               getattr(parent, "category_id", None)}                # 채널·부모 채널·카테고리 중 하나라도 제외면 건너뜀
        if ids & set(s["excluded"]):
            return False
        return m.channel.permissions_for(m.guild.me).manage_messages   # 지울 권한이 없으면 건드리지 않는다

    async def on_message(self, m):
        if self.should_check(m):
            await self.queue.put(m)

    async def on_message_edit(self, before, after):
        if self.cfg.get("check_edits", True) and before.content != after.content and self.should_check(after):
            await self.queue.put(after)

    # ------------------------------------------------------------ 판단 (배치)

    async def _worker(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.queue.get()]
            deadline = loop.time() + self.cfg.get("batch_wait", 0.2)
            while len(batch) < self.cfg.get("max_batch", 16):
                timeout = deadline - loop.time()
                if timeout <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            try:
                await self.process(batch)
            except Exception:
                log.exception("메시지 처리 실패")

    async def attachment_text(self, m):
        """텍스트 첨부파일(.txt 등, 2000자 넘는 메시지가 바뀐 message.txt 포함)의 내용. 큰 파일은 건너뛴다."""
        out = []
        for a in all_attachments(m):
            if not is_text_attachment(a) or a.size > self.cfg.get("max_attach_bytes", 100_000):
                continue
            try:
                out.append((await a.read()).decode("utf-8", errors="ignore"))
            except discord.HTTPException as e:
                log.warning("첨부파일 읽기 실패: %r", e)
        return "\n".join(out)

    async def process(self, messages):
        jobs, flat, tasks = [], [], []
        for m in messages:
            # 텍스트 파일은 길 수 있어서 모델 없이 사전·숨은 욕·패드립만 검사하고, 걸리면 메시지째 지운다
            ftext = await self.attachment_text(m)
            if ftext and self.is_bad(ftext):
                log.info("block 첨부파일")
                tasks.append(self.remove(m, self.cfg.get("notice_block_file")))
                continue
            text = message_text(m)
            if not text.strip():                      # 깨끗한 파일만 있는 메시지
                continue
            pieces = split_text(text, self.cfg.get("max_chars", 200), self.is_bad)
            jobs.append((m, text, pieces))
            flat += [p.strip() for p, _ in pieces if p.strip()]

        t0 = time.perf_counter()
        decs = await asyncio.get_running_loop().run_in_executor(self.executor, self.mod.decide, flat) if flat else []
        elapsed = time.perf_counter() - t0

        it = iter(decs)
        for m, text, pieces in jobs:
            pd = [next(it) if p.strip() else None for p, _ in pieces]
            action, out = combine(pieces, pd)
            self._log(m, text, action, out, pd, elapsed)
            if action == "rewrite":
                tasks.append(self.repost(m, out))
            elif action == "block":
                tasks.append(self.remove(m))
        for r in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(r, Exception):
                log.error("처리 실패: %r", r)

    # ------------------------------------------------------------ 행동

    async def repost(self, m: discord.Message, text):
        """원본을 지우고 작성자 이름·프로필로 순화문을 다시 올린다."""
        files, files_failed = [], False
        for a in all_attachments(m):                  # 지우기 전에 첨부파일을 받아 둔다 (전달된 원본의 첨부 포함)
            try:
                files.append(await a.to_file())
            except discord.HTTPException:
                files_failed = True
        if not await self._delete(m):
            return
        try:
            await self._send_webhook(m, text, files, files_failed)
        except Exception as e:                        # 다시 올리기 실패 -> 삭제 안내로 대신
            log.warning("다시 올리기 실패: %r", e)
            await self._notice(m)

    async def remove(self, m: discord.Message, notice=None):
        if await self._delete(m):
            await self._notice(m, notice)

    async def _delete(self, m):
        try:
            await m.delete()
            return True
        except discord.NotFound:                      # 작성자가 이미 지움 -> 다시 올리지 않는다
            return False
        except discord.Forbidden:
            log.warning("메시지 삭제 권한 없음: #%s", m.channel)
            return False

    async def _notice(self, m, notice=None):
        try:
            await m.channel.send((notice or self.cfg["notice_block"]).format(mention=m.author.mention),
                                 delete_after=self.cfg.get("notice_block_seconds", 5))
        except discord.HTTPException as e:
            log.warning("삭제 안내 실패: %r", e)

    def compose(self, m, text, files_failed=False):
        head, tail = "", "\n" + self.cfg["notice_rewrite"]
        ref = m.reference.resolved if m.reference else None
        if is_forward(m):                             # 웹후크는 '전달' 형태를 못 만들어서 표시만 붙인다
            head = "-# ↪ 전달됨\n"
        elif isinstance(ref, discord.Message):        # 웹후크는 답장 형태로 못 올려서 답장 대상을 링크로 남긴다
            head = f"-# ↪ [{ref.author.display_name}에게 답장]({ref.jump_url})\n"
        if files_failed:
            tail += "\n-# (첨부파일 일부를 다시 올리지 못했습니다)"
        return head + fit(text, len(head) + len(tail)) + tail

    async def _webhook(self, channel, fresh=False):
        """채널의 순화봇 웹후크 (없으면 만든다). 스레드는 부모 채널의 웹후크로 보낸다."""
        thread = None
        if isinstance(channel, discord.Thread):
            thread, channel = channel, channel.parent
        wh = None if fresh else self.webhooks.get(channel.id)
        if wh is None:
            name = self.cfg.get("webhook_name", "순화봇")
            wh = next((w for w in await channel.webhooks()
                       if w.token and w.user and w.user.id == self.user.id and w.name == name), None)
            if wh is None:
                wh = await channel.create_webhook(name=name, reason="욕설 순화 봇: 순화문 다시 올리기")
            self.webhooks[channel.id] = wh
        return wh, thread

    async def _send_webhook(self, m, text, files, files_failed):
        for attempt in range(2):
            wh, thread = await self._webhook(m.channel, fresh=attempt > 0)
            kw = dict(username=webhook_username(m.author.display_name), avatar_url=m.author.display_avatar.url,
                      allowed_mentions=discord.AllowedMentions.none(), wait=True)
            if thread:
                kw["thread"] = thread
            try:
                if files:
                    try:
                        return await wh.send(content=self.compose(m, text, files_failed), files=files, **kw)
                    except discord.NotFound:
                        raise
                    except discord.HTTPException as e:   # 파일이 너무 크면 글만 올린다
                        log.warning("첨부파일 다시 올리기 실패: %r", e)
                        files, files_failed = [], True
                return await wh.send(content=self.compose(m, text, files_failed), **kw)
            except discord.NotFound:                     # 웹후크가 지워졌으면 새로 만들어 한 번 더
                self.webhooks.pop(getattr(m.channel, "parent_id", None) or m.channel.id, None)
                if attempt:
                    raise

    def _log(self, m, text, action, out, decisions, elapsed):
        ds = [d for d in decisions if d]
        reasons = [d.reason for d in ds]
        log.info("%s %s (%.2fs, 조각 %d, 모델 %d번)", action, ",".join(reasons), elapsed, len(ds),
                 sum(d.passes for d in ds))
        if not self.log_path:
            return
        self.log_path.parent.mkdir(exist_ok=True)
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "guild": m.guild.id, "channel": m.channel.id,
               "message": m.id, "action": action, "reasons": reasons, "passes": sum(d.passes for d in ds),
               "similarity": min((d.similarity for d in ds), default=100.0), "input": text, "output": out}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- 관리자 명령어

def build_commands(bot: RefineBot):
    group = app_commands.Group(name="순화", description="욕설 순화 봇 설정", guild_only=True,
                               default_permissions=discord.Permissions(manage_guild=True))

    async def reply(inter, msg):
        await inter.response.send_message(msg, ephemeral=True)

    @group.command(name="켜기", description="이 서버에서 욕설 순화를 켭니다")
    async def turn_on(inter: discord.Interaction):
        bot.settings.update(inter.guild_id, enabled=True)
        await reply(inter, "✅ 욕설 순화를 켰습니다")

    @group.command(name="끄기", description="이 서버에서 욕설 순화를 끕니다")
    async def turn_off(inter: discord.Interaction):
        bot.settings.update(inter.guild_id, enabled=False)
        await reply(inter, "⏸️ 욕설 순화를 껐습니다")

    @group.command(name="채널제외", description="이 채널의 메시지는 순화하지 않습니다")
    @app_commands.rename(channel="채널")
    async def exclude(inter: discord.Interaction, channel: discord.abc.GuildChannel):
        ex = set(bot.settings.get(inter.guild_id)["excluded"]) | {channel.id}
        bot.settings.update(inter.guild_id, excluded=sorted(ex))
        await reply(inter, f"🚫 {channel.mention} 은(는) 순화하지 않습니다")

    @group.command(name="채널포함", description="제외했던 채널을 다시 순화합니다")
    @app_commands.rename(channel="채널")
    async def include(inter: discord.Interaction, channel: discord.abc.GuildChannel):
        ex = set(bot.settings.get(inter.guild_id)["excluded"]) - {channel.id}
        bot.settings.update(inter.guild_id, excluded=sorted(ex))
        await reply(inter, f"✅ {channel.mention} 을(를) 다시 순화합니다")

    @group.command(name="상태", description="이 서버의 순화 설정을 봅니다")
    async def status(inter: discord.Interaction):
        s = bot.settings.get(inter.guild_id)
        ex = ", ".join(f"<#{c}>" for c in s["excluded"]) or "없음"
        await reply(inter, f"순화: {'켜짐' if s['enabled'] else '꺼짐'}\n제외 채널: {ex}\n"
                           f"모델: `{bot.cfg['adapter']}`\n대기 중인 메시지: {bot.queue.qsize()}")

    return group


# ---------------------------------------------------------------- 실행

def load_moderator(cfg):
    import torch
    from llm_common import load_for_inference
    from moderate import Moderator

    train_cfg = yaml.safe_load(open(ROOT / cfg["train_config"], encoding="utf-8"))
    device = cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    adapter = ROOT / cfg["adapter"]
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"어댑터가 없습니다: {adapter}  (config.yaml 의 adapter 또는 --adapter 확인)")
    log.info("모델 불러오는 중: %s (%s)", adapter, device)
    model, tok = load_for_inference(train_cfg, adapter, device)
    mod = Moderator.from_config(train_cfg, model, tok, device)
    mod.decide(["모델 준비 확인용 문장"])
    log.info("모델 준비 완료")
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(BOT_DIR / "config.yaml"))
    ap.add_argument("--adapter", help="config.yaml 의 adapter 대신 쓸 경로 (프로젝트 루트 기준)")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")       # 로그는 stderr 로 나간다 (윈도우에서 한글 깨짐 방지)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    load_env(BOT_DIR / ".env")
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        raise SystemExit("discord_bot/.env 에 DISCORD_TOKEN=봇토큰 을 넣어 주세요 (.env.example 참고)")

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.adapter:
        cfg["adapter"] = args.adapter
    bot = RefineBot(cfg, load_moderator(cfg))
    bot.run(token, log_handler=None)


if __name__ == "__main__":
    main()
