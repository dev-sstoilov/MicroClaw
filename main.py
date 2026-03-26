"""
MicroClaw — main.py
════════════════════
Lightweight autonomous Linux AI agent via Discord.
Model identity : Nano
Optimised for  : Raspberry Pi Zero 2 W (512 MB RAM, quad-core ARM)

Architecture
────────────
  main.py          ← you are here (Discord bot, memory, tools, cron, setup)
  api-inference.py ← loaded via importlib (all AI API calls)
  toolset.txt      ← optional, lists installed tools injected into system prompt
  ~/.microclaw/
      config.json  ← persisted after first-run wizard
      memory.db    ← SQLite conversation store
      cron.json    ← persisted scheduled tasks
      microclaw.log
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import re
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx

# ── Load api-inference.py via importlib (hyphenated filename) ─
def _load_api_module():
    candidate_dirs = [
        Path(__file__).parent,   # same directory as main.py
        Path.cwd(),              # current working directory
    ]
    for d in candidate_dirs:
        p = d / "api-inference.py"
        if p.exists():
            spec   = importlib.util.spec_from_file_location("api_inference", str(p))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError(
        "api-inference.py not found. Place it in the same directory as main.py."
    )

_api_mod     = _load_api_module()
APIInference = _api_mod.APIInference

# ── discord.py import with helpful error ─────────────────────
try:
    import discord
    from discord.ext import commands, tasks
except ImportError:
    sys.exit(
        "❌  discord.py not installed.\n"
        "    Run:  pip install discord.py httpx\n"
        "    Optional faster cron:  pip install croniter"
    )

# ─────────────────────────────────────────────────────────────
# Paths & constants
# ─────────────────────────────────────────────────────────────
CONFIG_DIR   = Path.home() / ".microclaw"
CONFIG_FILE  = CONFIG_DIR  / "config.json"
MEMORY_DB    = CONFIG_DIR  / "memory.db"
CRON_FILE    = CONFIG_DIR  / "cron.json"
LOG_FILE     = CONFIG_DIR  / "microclaw.log"

DISCORD_SAFE_LEN  = 1900   # Discord cap is 2000; leave buffer
DEFAULT_MAX_MSGS  = 120    # Messages stored before compression
DEFAULT_KEEP_MSGS = 25     # Messages kept after compression

VERSION = "1.0.0"
BANNER  = f"MicroClaw v{VERSION} — Model: Nano"

# ─────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("microclaw")


# ══════════════════════════════════════════════════════════════
# First-run Setup Wizard
# ══════════════════════════════════════════════════════════════

def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    val    = input(f"{prompt}{suffix}: ").strip()
    return val or default

def _ask_int(prompt: str, default: int) -> int:
    raw = _ask(prompt, str(default))
    try:
        return int(raw)
    except ValueError:
        return default

def run_setup() -> dict:
    print(f"\n{'═'*54}")
    print(f"  {BANNER}")
    print(f"  First-Run Setup Wizard")
    print(f"{'═'*54}\n")
    print("Answers are saved to ~/.microclaw/config.json\n")

    cfg: dict = {}

    # ── Discord ───────────────────────────────────────────────
    print("── Discord ──────────────────────────────────")
    print("Create a bot at https://discord.com/developers/applications")
    print("Enable: Message Content Intent, Server Members Intent\n")
    cfg["discord_token"]      = _ask("Bot Token")
    cfg["discord_channel_id"] = int(_ask("Channel ID (where Nano will live)"))

    # ── AI Provider ───────────────────────────────────────────
    print("\n── AI Provider ──────────────────────────────")
    print("  1. Anthropic  (recommended — claude-haiku-4-5 is Pi-friendly)")
    print("  2. OpenAI     (gpt-4o-mini is the lightest option)")
    print("  3. Ollama     (local/remote Ollama API, e.g. GLM-5, DeepSeek-V3.2, Qwen3-VL)")
    choice = _ask("Provider [1/2/3]", "1")

    if choice == "2":
        cfg["provider"] = "openai"
        cfg["api_key"]  = _ask("OpenAI API Key")
        cfg["model"]    = _ask("Model", "gpt-4o-mini")
    elif choice == "3":
        cfg["provider"] = "ollama"
        # Ollama Cloud (api.ollama.com) requires an API key sent as a Bearer token.
        # Get yours at https://ollama.com — leave blank only for a self-hosted instance.
        cfg["api_key"]  = _ask("Ollama Cloud API Key")
        print("Select Ollama model:")
        print("  1. GLM-5")
        print("  2. DeepSeek-V3.2")
        print("  3. Qwen3-VL")
        ollama_choice = _ask("Model [1/2/3]", "1")
        if ollama_choice == "1":
            cfg["model"] = "GLM-5"
        elif ollama_choice == "2":
            cfg["model"] = "DeepSeek-V3.2"
        elif ollama_choice == "3":
            cfg["model"] = "Qwen3-VL"
        else:
            cfg["model"] = "GLM-5"
    else:
        cfg["provider"] = "anthropic"
        cfg["api_key"]  = _ask("Anthropic API Key")
        cfg["model"]    = _ask("Model", "claude-haiku-4-5-20251001")

    # ── Memory ────────────────────────────────────────────────
    print("\n── Memory ───────────────────────────────────")
    print("  When max_messages is reached, older messages are AI-summarised")
    print("  and replaced with a compact summary, keeping the newest N messages.")
    cfg["max_messages"]    = _ask_int("Max messages before compression", DEFAULT_MAX_MSGS)
    cfg["summarize_keep"]  = _ask_int("Messages to keep after compression", DEFAULT_KEEP_MSGS)

    # ── Toolset ───────────────────────────────────────────────
    print("\n── Toolset ──────────────────────────────────")
    print("  Path to toolset.txt (lists installed tools Nano should know about).")
    print("  Leave blank to use ./toolset.txt")
    cfg["toolset_path"] = _ask("toolset.txt path", "toolset.txt")

    # ── Advanced ──────────────────────────────────────────────
    print("\n── Advanced ─────────────────────────────────")
    cfg["max_tokens"]    = _ask_int("Max AI response tokens", 4096)
    cfg["cron_interval"] = _ask_int("Cron check interval (seconds)", 30)

    # Save
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))
    print(f"\n✅  Config saved → {CONFIG_FILE}")
    print("    Edit that file any time to change settings.\n")
    return cfg

def load_config() -> dict:
    if not CONFIG_FILE.exists():
        return run_setup()
    try:
        return json.loads(CONFIG_FILE.read_text())
    except json.JSONDecodeError:
        print("⚠️  config.json is malformed. Re-running setup.")
        return run_setup()


# ══════════════════════════════════════════════════════════════
# Memory Manager (SQLite)
# ══════════════════════════════════════════════════════════════

class MemoryManager:
    """
    Stores all conversation messages in SQLite.
    When count >= max_messages:
      1. Take the (count - summarize_keep) oldest messages
      2. Ask the AI to summarise them into one compact block
      3. Delete those messages, insert the summary
      4. If the AI call fails → delete oldest 10 instead (graceful fallback)
    """

    def __init__(self, db_path: Path, config: dict):
        self.db            = db_path
        self.max_messages  = config.get("max_messages",   DEFAULT_MAX_MSGS)
        self.keep_messages = config.get("summarize_keep", DEFAULT_KEEP_MSGS)
        self._init_db()

    # ── Schema ────────────────────────────────────────────────
    def _init_db(self):
        with self._conn() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS messages (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel_id INTEGER NOT NULL,
                    role       TEXT    NOT NULL,
                    content    TEXT    NOT NULL,
                    ts         REAL    NOT NULL,
                    is_summary INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_chan ON messages(channel_id, id);
            """)

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db, check_same_thread=False)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        return con

    # ── Write ─────────────────────────────────────────────────
    def add_message(self, role: str, content: str, channel_id: int):
        if isinstance(content, list):
            # Flatten Anthropic content-block lists
            content = " ".join(
                b.get("text", "") for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            )
        with self._conn() as con:
            con.execute(
                "INSERT INTO messages (channel_id, role, content, ts) VALUES (?,?,?,?)",
                (channel_id, role, str(content), time.time()),
            )

    def _add_summary(self, text: str, channel_id: int):
        with self._conn() as con:
            con.execute(
                "INSERT INTO messages (channel_id, role, content, ts, is_summary)"
                " VALUES (?,?,?,?,1)",
                (channel_id, "system", text, time.time()),
            )

    def _delete_by_ids(self, ids: list[int]):
        if not ids:
            return
        ph = ",".join("?" * len(ids))
        with self._conn() as con:
            con.execute(f"DELETE FROM messages WHERE id IN ({ph})", ids)

    def _delete_summaries(self, channel_id: int):
        with self._conn() as con:
            con.execute(
                "DELETE FROM messages WHERE channel_id=? AND is_summary=1",
                (channel_id,),
            )

    # ── Read ──────────────────────────────────────────────────
    def count(self, channel_id: int) -> int:
        with self._conn() as con:
            return con.execute(
                "SELECT COUNT(*) FROM messages WHERE channel_id=? AND is_summary=0",
                (channel_id,),
            ).fetchone()[0]

    def get_messages(self, channel_id: int) -> list[dict]:
        """Return full message history formatted for the AI."""
        with self._conn() as con:
            rows = con.execute(
                "SELECT role, content, is_summary FROM messages"
                " WHERE channel_id=? ORDER BY id ASC",
                (channel_id,),
            ).fetchall()

        result: list[dict] = []
        for role, content, is_summary in rows:
            if is_summary:
                # Inject summary as a user/assistant exchange so the model reads it
                result.append({"role": "user",
                                "content": f"[MEMORY SUMMARY — prior conversation]\n{content}"})
                result.append({"role": "assistant",
                                "content": "Acknowledged. I have that context."})
            else:
                result.append({"role": role, "content": content})
        return result

    def _oldest_non_summary(self, channel_id: int, n: int) -> list[dict]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT id, role, content FROM messages"
                " WHERE channel_id=? AND is_summary=0 ORDER BY id ASC LIMIT ?",
                (channel_id, n),
            ).fetchall()
        return [{"id": r[0], "role": r[1], "content": r[2]} for r in rows]

    # ── Compression ───────────────────────────────────────────
    async def maybe_compress(self, channel_id: int, api: APIInference):
        """Trigger AI summarisation if the history is getting long."""
        count = self.count(channel_id)
        if count < self.max_messages:
            return

        to_summarise_count = count - self.keep_messages
        if to_summarise_count <= 0:
            return

        logger.info(
            f"Memory limit reached ({count}/{self.max_messages}). "
            f"Compressing {to_summarise_count} messages…"
        )

        old = self._oldest_non_summary(channel_id, to_summarise_count)
        msgs_for_ai = [{"role": m["role"], "content": m["content"]} for m in old]

        try:
            summary = await api.summarize_messages(msgs_for_ai)
            ids = [m["id"] for m in old]
            self._delete_by_ids(ids)
            self._delete_summaries(channel_id)  # replace any previous summary
            self._add_summary(summary, channel_id)
            logger.info(f"Compressed {len(old)} messages into summary ({len(summary)} chars).")
        except Exception as exc:
            logger.warning(f"AI summarisation failed ({exc}). Falling back to hard-delete.")
            ids = [m["id"] for m in old[:max(10, to_summarise_count // 2)]]
            self._delete_by_ids(ids)


# ══════════════════════════════════════════════════════════════
# Toolset Loader
# ══════════════════════════════════════════════════════════════

def load_toolset(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    try:
        content = p.read_text(encoding="utf-8").strip()
        logger.info(f"Toolset loaded: {len(content)} chars from {p}")
        return content
    except Exception as exc:
        logger.warning(f"Could not load toolset {p}: {exc}")
        return ""


# ══════════════════════════════════════════════════════════════
# Cron Scheduler
# ══════════════════════════════════════════════════════════════

class CronScheduler:
    """
    Persists scheduled tasks to cron.json.
    Uses `croniter` if installed, otherwise falls back to simple interval parsing.
    """

    def __init__(self, path: Path):
        self._path   = path
        self._tasks: dict[str, dict] = {}
        self._load()

    def _load(self):
        if self._path.exists():
            try:
                self._tasks = json.loads(self._path.read_text())
            except Exception:
                self._tasks = {}

    def _save(self):
        self._path.write_text(json.dumps(self._tasks, indent=2))

    # ── Public ────────────────────────────────────────────────
    def add(self, name: str, cron_expr: str, command: str) -> str:
        self._tasks[name] = {
            "cron_expr": cron_expr,
            "command":   command,
            "created":   datetime.now().isoformat(),
            "last_run":  None,
            "next_run":  self._next(cron_expr),
        }
        self._save()
        return f"✅ Task **{name}** scheduled `{cron_expr}` → `{command}`"

    def cancel(self, name: str) -> str:
        if name in self._tasks:
            del self._tasks[name]
            self._save()
            return f"✅ Task **{name}** cancelled."
        return f"❌ Task **{name}** not found."

    def list_all(self) -> str:
        if not self._tasks:
            return "No scheduled tasks."
        lines = ["**Scheduled Tasks:**"]
        for name, t in self._tasks.items():
            lr = t.get("last_run") or "never"
            lines.append(f"• **{name}**: `{t['cron_expr']}` → `{t['command']}` *(last: {lr})*")
        return "\n".join(lines)

    async def due(self) -> list[tuple[str, str]]:
        """Return list of (name, command) for tasks that are due now."""
        now = time.time()
        result: list[tuple[str, str]] = []
        for name, t in list(self._tasks.items()):
            if now >= t.get("next_run", 0):
                result.append((name, t["command"]))
                self._tasks[name]["last_run"] = datetime.now().isoformat()
                self._tasks[name]["next_run"]  = self._next(t["cron_expr"])
        if result:
            self._save()
        return result

    # ── Next-run calculation ──────────────────────────────────
    @staticmethod
    def _next(expr: str) -> float:
        try:
            from croniter import croniter      # type: ignore
            return croniter(expr, datetime.now()).get_next(float)
        except ImportError:
            pass
        # Fallback: parse */N minute patterns
        parts = expr.split()
        if parts and parts[0].startswith("*/"):
            try:
                mins = int(parts[0][2:])
                return time.time() + mins * 60
            except ValueError:
                pass
        # Default: 1 hour
        return time.time() + 3600


# ══════════════════════════════════════════════════════════════
# Command Executor
# ══════════════════════════════════════════════════════════════

class CommandExecutor:
    """Async shell command runner with timeout and output capture."""

    async def run(
        self,
        command:     str,
        timeout:     int  = 30,
        working_dir: Optional[str] = None,
    ) -> dict:
        # Clamp timeout
        timeout = max(1, min(timeout, 300))
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=working_dir,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=float(timeout)
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                return {
                    "stdout": "", "stderr": f"Timed out after {timeout}s",
                    "exit_code": -1, "timed_out": True,
                }
            return {
                "stdout":    stdout_b.decode("utf-8", errors="replace"),
                "stderr":    stderr_b.decode("utf-8", errors="replace"),
                "exit_code": proc.returncode or 0,
                "timed_out": False,
            }
        except Exception as exc:
            return {"stdout": "", "stderr": str(exc), "exit_code": -1, "timed_out": False}


# ══════════════════════════════════════════════════════════════
# Web Tools (search + fetch — no API key required)
# ══════════════════════════════════════════════════════════════

class WebTools:
    _UA = "Mozilla/5.0 (compatible; MicroClaw/1.0)"

    def __init__(self):
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=8.0, read=20.0, write=10.0, pool=5.0),
            follow_redirects=True,
            headers={"User-Agent": self._UA},
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        )

    async def search(self, query: str, max_results: int = 5) -> str:
        """DuckDuckGo Lite — no JS, no API key."""
        max_results = max(1, min(max_results, 10))
        try:
            resp = await self._client.get(
                "https://lite.duckduckgo.com/lite/",
                params={"q": query},
            )
            text = resp.text
            # Extract result rows from DDG Lite's simple table HTML
            # Pattern: link + snippet in adjacent <td> cells
            links    = re.findall(r'<a[^>]+class="result-link"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', text, re.S)
            snippets = re.findall(r'<td[^>]+class="result-snippet"[^>]*>(.*?)</td>', text, re.S)

            def clean(s: str) -> str:
                s = re.sub(r'<[^>]+>', '', s)
                return re.sub(r'\s+', ' ', s).strip()

            results: list[str] = []
            for i in range(min(max_results, len(links))):
                url   = links[i][0]
                title = clean(links[i][1])
                snip  = clean(snippets[i]) if i < len(snippets) else ""
                results.append(f"**{title}**\n{url}\n{snip}")

            return "\n\n".join(results) if results else "No results found."
        except Exception as exc:
            return f"Search error: {exc}"

    async def fetch(self, url: str, timeout: int = 15, extra_headers: dict = None) -> str:
        """Fetch URL, strip HTML, truncate at 8 KB."""
        try:
            h = {}
            if extra_headers:
                h.update(extra_headers)
            resp = await self._client.get(url, timeout=float(timeout), headers=h)
            ct   = resp.headers.get("content-type", "")
            if not ("text" in ct or "json" in ct or "xml" in ct):
                return f"Binary response ({ct}), {len(resp.content)} bytes"
            body = resp.text
            if "html" in ct:
                body = re.sub(r'<(script|style)[^>]*>.*?</\1>', '', body, flags=re.S | re.I)
                body = re.sub(r'<[^>]+>', ' ', body)
                body = re.sub(r'[ \t]+', ' ', body)
                body = re.sub(r'\n{3,}', '\n\n', body).strip()
            if len(body) > 8000:
                body = body[:7800] + "\n… [truncated]"
            return body
        except Exception as exc:
            return f"Fetch error: {exc}"

    async def close(self):
        await self._client.aclose()


# ══════════════════════════════════════════════════════════════
# Discord Helpers
# ══════════════════════════════════════════════════════════════

def discord_chunks(text: str, max_len: int = DISCORD_SAFE_LEN) -> list[str]:
    """Split text into Discord-safe segments, preferring newline boundaries."""
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break
        cut = text.rfind('\n', 0, max_len)
        if cut < max_len // 2:
            cut = max_len
        chunks.append(text[:cut])
        text = text[cut:].lstrip('\n')
    return chunks

def format_exec_result(res: dict, cmd_preview: str = "") -> str:
    """Format a command result dict for Discord display."""
    parts: list[str] = []
    if cmd_preview:
        parts.append(f"⚙️ `{cmd_preview[:80]}`")

    stdout = res.get("stdout", "").strip()
    stderr = res.get("stderr", "").strip()
    ec     = res.get("exit_code", 0)
    to     = res.get("timed_out", False)

    if stdout:
        out = stdout[:2000] + ("\n…[truncated]" if len(stdout) > 2000 else "")
        parts.append(f"```\n{out}\n```")
    if stderr:
        err = stderr[:500] + ("\n…" if len(stderr) > 500 else "")
        parts.append(f"⚠️ stderr: `{err}`")

    icon = "✅" if ec == 0 and not to else ("⏱️" if to else "❌")
    parts.append(f"{icon} exit `{ec}`{'  (timed out)' if to else ''}")
    return "\n".join(parts)


# ══════════════════════════════════════════════════════════════
# MicroClaw Bot
# ══════════════════════════════════════════════════════════════

class MicroClaw(commands.Bot):

    def __init__(self, config: dict):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(command_prefix="!", intents=intents, help_command=None)

        self.cfg      = config
        self.chan_id  = int(config["discord_channel_id"])
        self.api      = APIInference(config)
        self.memory   = MemoryManager(MEMORY_DB, config)
        self.executor = CommandExecutor()
        self.web      = WebTools()
        self.cron     = CronScheduler(CRON_FILE)
        self.toolset  = load_toolset(config.get("toolset_path", "toolset.txt"))

        # Per-message state
        self._busy              = False
        self._status_msg: Optional[discord.Message] = None
        self._active_chan: Optional[discord.TextChannel] = None

        self._register_events()
        self._register_commands()

    # ─────────────────────────────────────────────────────────
    # Events
    # ─────────────────────────────────────────────────────────
    def _register_events(self):
        @self.event
        async def on_ready():
            logger.info(f"{BANNER} online as {self.user} (id {self.user.id})")
            ch = self.get_channel(self.chan_id)
            if ch:
                ts_loaded = "✅" if self.toolset else "⚠️ none"
                await ch.send(
                    f"🦐 **{BANNER}** online\n"
                    f"Provider `{self.cfg['provider']}` · Model `{self.cfg['model']}`\n"
                    f"Toolset: {ts_loaded} · Memory: SQLite · "
                    f"Cron: every {self.cfg.get('cron_interval', 30)}s\n"
                    f"Type `!nano` for commands."
                )
            self._cron_loop.change_interval(
                seconds=self.cfg.get("cron_interval", 30)
            )
            self._cron_loop.start()

        @self.event
        async def on_message(msg: discord.Message):
            if msg.author.bot:
                return
            if msg.channel.id != self.chan_id:
                return
            content = msg.content.strip()
            if not content:
                return
            if content.startswith("!"):
                await self.process_commands(msg)
                return
            await self._handle(msg, content)

        @self.event
        async def on_command_error(ctx, error):
            if isinstance(error, commands.CommandNotFound):
                await ctx.send(f"❓ Unknown command. Try `!nano` for help.")
            else:
                logger.error(f"Command error: {error}")

    # ─────────────────────────────────────────────────────────
    # Built-in !commands
    # ─────────────────────────────────────────────────────────
    def _register_commands(self):
        @self.command(name="nano")
        async def cmd_help(ctx):
            """Show help."""
            await ctx.send(
                f"🦐 **{BANNER}** — Commands\n"
                "Talk naturally to Nano for AI tasks. Built-in:\n"
                "`!nano`          — this help\n"
                "`!memory`        — memory stats\n"
                "`!clear`         — wipe channel memory\n"
                "`!toolset`       — show loaded toolset\n"
                "`!reloadtoolset` — reload toolset.txt from disk\n"
                "`!sysinfo`       — uptime / RAM / disk\n"
                "`!tasks`         — list cron tasks\n"
                "`!busy`          — check if Nano is busy"
            )

        @self.command(name="memory")
        async def cmd_memory(ctx):
            count = self.memory.count(self.chan_id)
            mx    = self.cfg.get("max_messages", DEFAULT_MAX_MSGS)
            keep  = self.cfg.get("summarize_keep", DEFAULT_KEEP_MSGS)
            bar_f = min(1.0, count / mx) if mx else 0
            bar   = "█" * int(bar_f * 20) + "░" * (20 - int(bar_f * 20))
            await ctx.send(
                f"🧠 **Memory** — channel `{self.chan_id}`\n"
                f"`{bar}` {count}/{mx} messages\n"
                f"Compress at {mx}, keep newest {keep} · DB: `{MEMORY_DB}`"
            )

        @self.command(name="clear")
        async def cmd_clear(ctx):
            with sqlite3.connect(MEMORY_DB) as con:
                con.execute("DELETE FROM messages WHERE channel_id=?", (self.chan_id,))
            await ctx.send("🗑️ Memory cleared for this channel.")

        @self.command(name="toolset")
        async def cmd_toolset(ctx):
            if not self.toolset:
                await ctx.send(
                    "⚠️ No toolset loaded. Create `toolset.txt` in the working directory "
                    "and run `!reloadtoolset`."
                )
                return
            for chunk in discord_chunks(f"🔧 **Loaded Toolset:**\n```\n{self.toolset}\n```"):
                await ctx.send(chunk)

        @self.command(name="reloadtoolset")
        async def cmd_reload(ctx):
            self.toolset = load_toolset(self.cfg.get("toolset_path", "toolset.txt"))
            if self.toolset:
                await ctx.send(f"✅ Toolset reloaded ({len(self.toolset)} chars).")
            else:
                await ctx.send("⚠️ toolset.txt not found or empty.")

        @self.command(name="sysinfo")
        async def cmd_sysinfo(ctx):
            status = await ctx.send("⚙️ Gathering system info…")
            r = await self.executor.run(
                "echo '=== Uptime ===' && uptime && "
                "echo '=== Memory ===' && free -h && "
                "echo '=== Disk ===' && df -h / && "
                "echo '=== CPU temp ===' && "
                "cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null | "
                "awk '{printf \"%.1f°C\\n\", $1/1000}' || echo 'N/A'",
                timeout=10,
            )
            out = (r["stdout"] or r["stderr"])[:1800]
            await status.delete()
            await ctx.send(f"📊 **System Info:**\n```\n{out}\n```")

        @self.command(name="tasks")
        async def cmd_tasks(ctx):
            await ctx.send(self.cron.list_all())

        @self.command(name="busy")
        async def cmd_busy(ctx):
            if self._busy:
                await ctx.send("⏳ Nano is currently processing a request.")
            else:
                await ctx.send("✅ Nano is idle and ready.")

    # ─────────────────────────────────────────────────────────
    # Core: handle user message → AI → Discord
    # ─────────────────────────────────────────────────────────
    async def _handle(self, msg: discord.Message, content: str):
        if self._busy:
            await msg.channel.send("⏳ Nano is busy — please wait until the current task finishes.")
            return

        self._busy        = True
        self._active_chan = msg.channel

        # Initial status indicator
        self._status_msg = await msg.channel.send("🤔 **Nano** is thinking…")

        try:
            # Memory compression check before adding new message
            await self.memory.maybe_compress(self.chan_id, self.api)

            # Persist user message
            self.memory.add_message("user", content, self.chan_id)

            # Build history for AI
            history = self.memory.get_messages(self.chan_id)

            # Run agentic loop
            result = await self.api.send_message(
                messages      = history,
                toolset_info  = self.toolset,
                tool_callback = self._tool_callback,
            )

            response = result.get("content", "").strip() or "✅ Done."

            # Persist assistant reply
            self.memory.add_message("assistant", response, self.chan_id)

            # Remove thinking indicator
            try:
                await self._status_msg.delete()
            except Exception:
                pass
            self._status_msg = None

            # Send response (chunked if needed)
            for chunk in discord_chunks(response):
                await msg.channel.send(chunk)

        except Exception as exc:
            logger.error(f"Handle error: {exc}", exc_info=True)
            err_msg = f"❌ **Error:** {str(exc)[:400]}"
            if self._status_msg:
                try:
                    await self._status_msg.edit(content=err_msg)
                except Exception:
                    await msg.channel.send(err_msg)
            else:
                await msg.channel.send(err_msg)

        finally:
            self._busy        = False
            self._status_msg  = None
            self._active_chan  = None

    # ─────────────────────────────────────────────────────────
    # Tool dispatcher
    # ─────────────────────────────────────────────────────────
    async def _tool_callback(self, tool_name: str, tool_input: dict) -> str:
        logger.info(f"Tool ← {tool_name}({str(tool_input)[:120]})")
        try:
            return await self._dispatch_tool(tool_name, tool_input)
        except Exception as exc:
            logger.error(f"Tool {tool_name} raised: {exc}", exc_info=True)
            return f"[tool_error] {tool_name}: {exc}"

    async def _dispatch_tool(self, name: str, inp: dict) -> str:
        ch = self._active_chan

        # ── status_update ─────────────────────────────────────
        if name == "status_update":
            text = str(inp.get("message", ""))[:200]
            await self._set_status(f"📡 {text}")
            # Also send notable updates as standalone messages
            if ch and len(text) > 15:
                try:
                    await ch.send(f"📡 {text}", silent=True)
                except Exception:
                    pass
            return "Status sent."

        # ── exec_command ──────────────────────────────────────
        elif name == "exec_command":
            cmd  = inp.get("command", "")
            to   = int(inp.get("timeout", 30))
            wd   = inp.get("working_dir") or None
            await self._set_status(f"⚙️ Running: `{cmd[:70]}`")
            res  = await self.executor.run(cmd, timeout=to, working_dir=wd)
            # Return compact representation to the model
            out  = res["stdout"][:4000] if res["stdout"] else ""
            err  = res["stderr"][:1500] if res["stderr"] else ""
            timed = "TIMED_OUT " if res["timed_out"] else ""
            return (
                f"exit_code={res['exit_code']} {timed}\n"
                + (f"STDOUT:\n{out}\n" if out else "")
                + (f"STDERR:\n{err}\n"  if err else "")
            ).strip()

        # ── read_file ─────────────────────────────────────────
        elif name == "read_file":
            path   = inp.get("path", "")
            maxb   = int(inp.get("max_bytes", 50000))
            offset = int(inp.get("offset", 0))
            await self._set_status(f"📂 Reading `{path}`")
            p = Path(path)
            if not p.exists(): return f"Error: not found: {path}"
            if not p.is_file(): return f"Error: not a regular file: {path}"
            size = p.stat().st_size
            with open(p, "r", errors="replace") as fh:
                fh.seek(offset)
                data = fh.read(maxb)
            note = f"\n[…{size - offset - len(data)} bytes remain]" if (offset + len(data)) < size else ""
            return data + note

        # ── write_file ────────────────────────────────────────
        elif name == "write_file":
            path    = inp.get("path", "")
            content = inp.get("content", "")
            append  = bool(inp.get("append", False))
            mode_s  = inp.get("mode")
            await self._set_status(f"✏️ Writing `{path}`")
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a" if append else "w") as fh:
                fh.write(content)
            if mode_s:
                try:
                    p.chmod(int(mode_s, 8))
                except Exception:
                    pass
            return f"Wrote {len(content)} bytes to {path}"

        # ── list_directory ────────────────────────────────────
        elif name == "list_directory":
            path        = inp.get("path", ".")
            show_hidden = bool(inp.get("show_hidden", False))
            recursive   = bool(inp.get("recursive", False))
            p = Path(path)
            if not p.exists(): return f"Error: not found: {path}"
            if not p.is_dir():  return f"Error: not a directory: {path}"

            lines: list[str] = []
            def _list(dp: Path, depth: int = 0):
                try:
                    entries = sorted(dp.iterdir(), key=lambda x: (x.is_file(), x.name.lower()))
                except PermissionError:
                    return
                for item in entries:
                    if not show_hidden and item.name.startswith("."):
                        continue
                    pfx  = "  " * depth
                    icon = "📁" if item.is_dir() else "📄"
                    sz   = ""
                    if item.is_file():
                        try: sz = f"  {item.stat().st_size:,}B"
                        except Exception: pass
                    lines.append(f"{pfx}{icon} {item.name}{sz}")
                    if recursive and item.is_dir() and depth < 4:
                        _list(item, depth + 1)
                    if len(lines) > 300:
                        lines.append("… [truncated at 300 entries]")
                        return

            _list(p)
            return "\n".join(lines) if lines else "(empty)"

        # ── web_search ────────────────────────────────────────
        elif name == "web_search":
            query = inp.get("query", "")
            n     = int(inp.get("max_results", 5))
            await self._set_status(f"🔍 Searching: `{query[:60]}`")
            return await self.web.search(query, n)

        # ── web_fetch ─────────────────────────────────────────
        elif name == "web_fetch":
            url     = inp.get("url", "")
            timeout = int(inp.get("timeout", 15))
            headers = inp.get("headers") or {}
            await self._set_status(f"🌐 Fetching `{url[:80]}`")
            return await self.web.fetch(url, timeout, headers)

        # ── schedule_task ─────────────────────────────────────
        elif name == "schedule_task":
            return self.cron.add(
                inp.get("name", "unnamed"),
                inp.get("cron_expr", "* * * * *"),
                inp.get("command", "echo task"),
            )

        # ── cancel_task ───────────────────────────────────────
        elif name == "cancel_task":
            return self.cron.cancel(inp.get("name", ""))

        # ── list_tasks ────────────────────────────────────────
        elif name == "list_tasks":
            return self.cron.list_all()

        else:
            return f"[unknown_tool] {name}"

    # ─────────────────────────────────────────────────────────
    # Status helper
    # ─────────────────────────────────────────────────────────
    async def _set_status(self, text: str):
        if self._status_msg:
            try:
                await self._status_msg.edit(content=text[:DISCORD_SAFE_LEN])
            except Exception:
                pass

    # ─────────────────────────────────────────────────────────
    # Cron loop
    # ─────────────────────────────────────────────────────────
    @tasks.loop(seconds=30)
    async def _cron_loop(self):
        ch = self.get_channel(self.chan_id)
        try:
            due = await self.cron.due()
            for task_name, command in due:
                logger.info(f"Cron ⏰ {task_name}: {command}")
                res = await self.executor.run(command, timeout=120)
                if ch:
                    icon = "✅" if res["exit_code"] == 0 else "❌"
                    out  = res["stdout"][:600] if res["stdout"] else ""
                    body = f"{icon} **Cron `{task_name}` done** (exit `{res['exit_code']}`)"
                    if out:
                        body += f"\n```\n{out}\n```"
                    await ch.send(body[:DISCORD_SAFE_LEN])
        except Exception as exc:
            logger.error(f"Cron loop: {exc}")

    @_cron_loop.before_loop
    async def _before_cron(self):
        await self.wait_until_ready()

    # ─────────────────────────────────────────────────────────
    # Shutdown
    # ─────────────────────────────────────────────────────────
    async def close(self):
        logger.info("MicroClaw shutting down…")
        self._cron_loop.cancel()
        await self.web.close()
        await self.api.close()
        await super().close()


# ══════════════════════════════════════════════════════════════
# Entry Point
# ══════════════════════════════════════════════════════════════

def main():
    # Ensure config dir exists (also needed before logging handler)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config()

    missing = [k for k in ("discord_token", "api_key", "discord_channel_id") if not cfg.get(k)]
    if missing:
        sys.exit(f"❌ Missing config fields: {missing}. Delete {CONFIG_FILE} and re-run.")

    bot = MicroClaw(cfg)
    logger.info(f"Starting {BANNER}…")

    try:
        bot.run(cfg["discord_token"], log_handler=None, log_level=logging.WARNING)
    except discord.LoginFailure:
        sys.exit("❌ Invalid Discord token. Update discord_token in ~/.microclaw/config.json")
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")


if __name__ == "__main__":
    main()
