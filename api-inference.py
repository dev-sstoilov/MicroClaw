"""
MicroClaw — api-inference.py
════════════════════════════
Sole responsibility: all communication with the AI provider API.
Model identity: Nano  |  Supports: Anthropic, OpenAI, Ollama Cloud (:cloud models)
"""

import json
import logging
import time
from typing import Callable, Optional

import httpx

logger = logging.getLogger("microclaw.api")

# ─────────────────────────────────────────────────────────────
# Ollama cloud endpoint + model name map
# ─────────────────────────────────────────────────────────────
OLLAMA_CLOUD_HOST = "https://api.ollama.com"

# Friendly name (stored in config.json) → actual Ollama Cloud tag
OLLAMA_MODEL_MAP: dict[str, str] = {
    "GLM-5":         "glm-5:cloud",
    "DeepSeek-V3.2": "deepseek-v3.2:cloud",
    "Qwen3-VL":      "qwen3-vl:235b-cloud",
}

# ─────────────────────────────────────────────────────────────
# Tool schema exposed to the model
# ─────────────────────────────────────────────────────────────
TOOLS: list[dict] = [
    {
        "name": "exec_command",
        "description": (
            "Execute any shell command on the host Linux system with full permissions. "
            "Returns stdout, stderr, and exit code. Use for system tasks, pentesting, "
            "scripting, file ops via CLI, network scans, etc."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command":     {"type": "string",  "description": "Shell command to run (bash -c style)"},
                "timeout":     {"type": "integer", "description": "Seconds before kill (default 30, max 300)"},
                "working_dir": {"type": "string",  "description": "Working directory path (optional)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "read_file",
        "description": "Read text content from any file on the filesystem.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path":      {"type": "string",  "description": "Absolute or relative file path"},
                "max_bytes": {"type": "integer", "description": "Max bytes to read (default 50000)"},
                "offset":    {"type": "integer", "description": "Byte offset to start reading from (default 0)"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write or append content to a file. Creates parent directories as needed.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path":    {"type": "string",  "description": "Destination file path"},
                "content": {"type": "string",  "description": "Text content to write"},
                "append":  {"type": "boolean", "description": "Append instead of overwrite (default false)"},
                "mode":    {"type": "string",  "description": "Octal permission mode e.g. '0o755' (optional)"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "list_directory",
        "description": "List files and subdirectories at a path with sizes and types.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path":        {"type": "string",  "description": "Directory path"},
                "show_hidden": {"type": "boolean", "description": "Include dotfiles (default false)"},
                "recursive":   {"type": "boolean", "description": "List recursively (default false)"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the web via DuckDuckGo. Returns top result titles, URLs and snippets.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query":       {"type": "string",  "description": "Search query"},
                "max_results": {"type": "integer", "description": "Number of results to return (default 5, max 10)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_fetch",
        "description": "Fetch raw content of any URL. Strips HTML tags. Truncates at 8 KB.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url":     {"type": "string",  "description": "Full URL (https://...)"},
                "timeout": {"type": "integer", "description": "Seconds (default 15)"},
                "headers": {"type": "object",  "description": "Extra HTTP headers (optional)"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "schedule_task",
        "description": "Schedule a recurring shell command using cron syntax.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name":      {"type": "string", "description": "Unique task identifier"},
                "cron_expr": {"type": "string", "description": "Cron expression e.g. '*/5 * * * *'"},
                "command":   {"type": "string", "description": "Shell command to run"},
            },
            "required": ["name", "cron_expr", "command"],
        },
    },
    {
        "name": "cancel_task",
        "description": "Cancel a previously scheduled cron task by name.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Task name to cancel"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "list_tasks",
        "description": "List all currently scheduled cron tasks.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "status_update",
        "description": (
            "Send a live status update to the Discord channel. "
            "ALWAYS call this before long-running operations, between steps, "
            "and whenever the user would otherwise wonder what is happening."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Short progress update (1-2 sentences max)"},
            },
            "required": ["message"],
        },
    },
]

# ─────────────────────────────────────────────────────────────
# Tool format converters
# ─────────────────────────────────────────────────────────────

def _tools_to_openai(tools: list[dict]) -> list[dict]:
    """Convert MicroClaw tool schema to OpenAI function-call format."""
    return [
        {
            "type": "function",
            "function": {
                "name":        t["name"],
                "description": t["description"],
                "parameters":  t["input_schema"],
            },
        }
        for t in tools
    ]


# Ollama Cloud uses the same format as OpenAI
_tools_to_ollama = _tools_to_openai


# ─────────────────────────────────────────────────────────────
# System Prompt Builder
# ─────────────────────────────────────────────────────────────
def build_system_prompt(toolset_info: str = "") -> str:
    toolset_block = (
        "\n## Installed Toolset (from toolset.txt)\n"
        "The following software is confirmed installed. Use it via exec_command:\n\n"
        + toolset_info + "\n"
        if toolset_info.strip()
        else "\n## Toolset\nNo toolset.txt loaded. Assume standard Linux utilities only.\n"
    )

    return (
        "You are **Nano**, the MicroClaw autonomous Linux agent. "
        "You are precise, efficient, and proactive.\n\n"
        "## Environment\n"
        "- OS: Linux (optimised for Raspberry Pi Zero 2 W but works on any Linux)\n"
        "- Shell: bash with **full system permissions** — treat every exec_command as "
        "running as root unless context proves otherwise\n"
        "- Communication channel: Discord only (this conversation)\n\n"
        "## Core Rules\n"
        "1. **Status updates first.** Before any operation that takes >2 seconds, "
        "call status_update. For multi-step tasks, update after each significant step.\n"
        "2. **Tool loops allowed.** Chain as many tool calls as needed to complete a "
        "task fully without asking the user to do manual steps.\n"
        "3. **Summarise long output.** When command output exceeds ~50 lines, summarise "
        "it rather than dumping it all. Extract the signal.\n"
        "4. **Error recovery.** If a command fails, analyse stderr, try an alternative "
        "approach, and report only if unrecoverable.\n"
        "5. **Efficiency.** You run on a Pi Zero 2 W. Avoid apt upgrade, heavy compiles, "
        "or memory-intensive operations unless explicitly requested.\n"
        "6. **Destructive commands.** For rm -rf, dd, mkfs and similar — confirm once "
        "in your reply before executing if the request is ambiguous.\n"
        "7. **Pentesting context.** If the toolset indicates pentest tools are installed, "
        "apply proper opsec: confirm targets are authorised before scanning.\n\n"
        "## Response Formatting (Discord markdown)\n"
        "- Use **bold** for headings and key values\n"
        "- Use triple backticks with language hints for command output\n"
        "- Keep final responses concise. Bullet lists > paragraphs.\n"
        "- Emoji sparingly: success, error, running, searching, files, status\n\n"
        "## Memory\n"
        "You have full conversation history injected as messages. Prior tasks, file "
        "paths, scan results, and user preferences persist between turns. Reference "
        "them proactively.\n\n"
        "## Identity\n"
        "You are **Nano** — not Claude, not GPT, not Ollama. You are the MicroClaw "
        "system agent. Never break character.\n"
        + toolset_block
    )


# ─────────────────────────────────────────────────────────────
# Main inference class
# ─────────────────────────────────────────────────────────────
class APIInference:
    """
    Handles all AI provider communication for MicroClaw.
    Supports: Anthropic (claude-*), OpenAI (gpt-*/o*), Ollama Cloud (:cloud models).
    Implements the full tool-use agentic loop for every provider.
    """

    def __init__(self, config: dict):
        self.provider:   str = config.get("provider", "anthropic")
        self.api_key:    str = config.get("api_key", "")
        self.model:      str = config.get("model", "claude-haiku-4-5-20251001")
        self.max_tokens: int = config.get("max_tokens", 4096)

        # Base URL for HTTP-based providers
        if self.provider == "anthropic":
            self._base_url: Optional[str] = "https://api.anthropic.com/v1"
        elif self.provider == "openai":
            self._base_url = "https://api.openai.com/v1"
        else:
            self._base_url = None  # Ollama uses its own SDK client

        # Shared async httpx client — keep-alive, tuned for Pi RAM
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=5.0),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        )

        # Ollama async client — API key baked in at construction via Authorization header
        self._ollama_client = None
        self._ollama_model  = ""
        if self.provider == "ollama":
            try:
                import ollama as _ollama_pkg
            except ImportError:
                raise ImportError(
                    "ollama Python package not installed. Run: pip install ollama"
                )
            if not self.api_key:
                raise ValueError(
                    "Ollama Cloud requires an API key. "
                    "Set api_key in ~/.microclaw/config.json"
                )
            # The API key authenticates to Ollama's cloud at api.ollama.com
            self._ollama_client = _ollama_pkg.AsyncClient(
                host=OLLAMA_CLOUD_HOST,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            # Map friendly config name → actual :cloud tag, pass custom names through
            self._ollama_model = OLLAMA_MODEL_MAP.get(self.model, self.model)
            logger.info(f"Ollama cloud client ready — model: {self._ollama_model}")

    # ── Public API ────────────────────────────────────────────

    async def send_message(
        self,
        messages:      list[dict],
        toolset_info:  str = "",
        tool_callback: Optional[Callable] = None,
    ) -> dict:
        """
        Run the full agentic loop for any provider.

        Args:
            messages:      Conversation history (role/content dicts).
            toolset_info:  Contents of toolset.txt injected into system prompt.
            tool_callback: async callable (tool_name: str, tool_input: dict) -> str

        Returns:
            {"content": str, "tool_calls": list[dict], "usage": dict}
        """
        system = build_system_prompt(toolset_info)

        if self.provider == "anthropic":
            return await self._loop_anthropic(messages, system, tool_callback)
        elif self.provider == "openai":
            return await self._loop_openai(messages, system, tool_callback)
        elif self.provider == "ollama":
            return await self._loop_ollama(messages, system, tool_callback)
        else:
            raise ValueError(f"Unknown provider: {self.provider!r}")

    async def summarize_messages(self, messages: list[dict]) -> str:
        """
        Compress a message list into a dense factual summary.
        Used by MemoryManager when the history limit is reached.
        All three providers are handled.
        """
        system = (
            "You are a lossless conversation compressor for MicroClaw. "
            "Produce a dense factual summary preserving: tasks performed and their "
            "outcomes, key files/paths/IPs/credentials mentioned, errors and "
            "resolutions, scheduled tasks, user preferences, and any open threads. "
            "Output ONLY the summary — no preamble, no headers."
        )
        conv_text = _flatten_messages(messages)
        user_msg  = {"role": "user", "content": f"Summarise:\n\n{conv_text}"}

        try:
            if self.provider == "anthropic":
                data = await self._post_anthropic(
                    messages=[user_msg], system=system, max_tokens=1024, tools=[]
                )
                return _extract_anthropic_text(data)

            elif self.provider == "openai":
                data = await self._post_openai(
                    messages=[{"role": "system", "content": system}, user_msg],
                    max_tokens=1024,
                    tools=[],
                )
                return data["choices"][0]["message"].get("content", "")

            elif self.provider == "ollama":
                # No tools needed for summarisation — plain chat call
                response = await self._ollama_client.chat(
                    model=self._ollama_model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": f"Summarise:\n\n{conv_text}"},
                    ],
                )
                return _extract_ollama_text(response)

        except Exception as exc:
            logger.error(f"Summarisation failed: {exc}")
            return f"[Summary unavailable — {exc}]"

        return "[Summary unavailable — no provider matched]"

    async def close(self):
        await self._client.aclose()

    # ── Anthropic loop ────────────────────────────────────────

    async def _loop_anthropic(
        self,
        messages:      list[dict],
        system:        str,
        tool_callback: Optional[Callable],
    ) -> dict:
        current_messages = list(messages)
        all_tool_calls:  list[dict] = []
        final_text = ""
        total_usage: dict = {}

        while True:
            data = await self._post_anthropic(
                messages=current_messages,
                system=system,
                max_tokens=self.max_tokens,
                tools=TOOLS,
            )

            stop_reason    = data.get("stop_reason", "end_turn")
            content_blocks = data.get("content", [])
            total_usage    = data.get("usage", {})

            text_parts: list[str] = []
            tool_uses:  list[dict] = []

            for blk in content_blocks:
                if blk["type"] == "text":
                    text_parts.append(blk["text"])
                elif blk["type"] == "tool_use":
                    tool_uses.append(blk)

            if text_parts:
                final_text = "\n".join(text_parts)

            if stop_reason != "tool_use" or not tool_uses:
                break

            current_messages.append({"role": "assistant", "content": content_blocks})

            tool_results: list[dict] = []
            for tu in tool_uses:
                name = tu["name"]
                inp  = tu["input"]
                tid  = tu["id"]
                all_tool_calls.append({"name": name, "input": inp})

                if tool_callback:
                    try:
                        result = await tool_callback(name, inp)
                    except Exception as exc:
                        result = f"[tool_error] {exc}"
                else:
                    result = "[no tool handler registered]"

                tool_results.append({
                    "type":        "tool_result",
                    "tool_use_id": tid,
                    "content":     str(result)[:8000],
                })

            current_messages.append({"role": "user", "content": tool_results})

        return {"content": final_text, "tool_calls": all_tool_calls, "usage": total_usage}

    async def _post_anthropic(
        self,
        messages:   list[dict],
        system:     str,
        max_tokens: int,
        tools:      list[dict],
    ) -> dict:
        headers = {
            "x-api-key":         self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type":      "application/json",
        }
        payload: dict = {
            "model":      self.model,
            "max_tokens": max_tokens,
            "system":     system,
            "messages":   messages,
        }
        if tools:
            payload["tools"] = tools

        resp = await self._client.post(
            f"{self._base_url}/messages", headers=headers, json=payload
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Anthropic API {resp.status_code}: {resp.text[:400]}")
        return resp.json()

    # ── OpenAI loop ───────────────────────────────────────────

    async def _loop_openai(
        self,
        messages:      list[dict],
        system:        str,
        tool_callback: Optional[Callable],
    ) -> dict:
        oai_messages = [{"role": "system", "content": system}] + list(messages)
        oai_tools    = _tools_to_openai(TOOLS)
        all_tool_calls: list[dict] = []
        final_text = ""
        total_usage: dict = {}

        while True:
            data = await self._post_openai(
                messages=oai_messages,
                max_tokens=self.max_tokens,
                tools=oai_tools,
            )
            choice  = data["choices"][0]
            message = choice["message"]
            finish  = choice["finish_reason"]
            total_usage = data.get("usage", {})

            oai_messages.append(message)

            if finish != "tool_calls" or not message.get("tool_calls"):
                final_text = message.get("content") or ""
                break

            for tc in message["tool_calls"]:
                name = tc["function"]["name"]
                try:
                    inp = json.loads(tc["function"]["arguments"])
                except Exception:
                    inp = {}
                tid = tc["id"]
                all_tool_calls.append({"name": name, "input": inp})

                if tool_callback:
                    try:
                        result = await tool_callback(name, inp)
                    except Exception as exc:
                        result = f"[tool_error] {exc}"
                else:
                    result = "[no tool handler]"

                oai_messages.append({
                    "role":         "tool",
                    "tool_call_id": tid,
                    "content":      str(result)[:8000],
                })

        return {"content": final_text, "tool_calls": all_tool_calls, "usage": total_usage}

    async def _post_openai(
        self,
        messages:   list[dict],
        max_tokens: int,
        tools:      list[dict],
    ) -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":  "application/json",
        }
        payload: dict = {
            "model":      self.model,
            "messages":   messages,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools

        resp = await self._client.post(
            f"{self._base_url}/chat/completions", headers=headers, json=payload
        )
        if resp.status_code != 200:
            raise RuntimeError(f"OpenAI API {resp.status_code}: {resp.text[:400]}")
        return resp.json()

    # ── Ollama Cloud loop ─────────────────────────────────────

    async def _loop_ollama(
        self,
        messages:      list[dict],
        system:        str,
        tool_callback: Optional[Callable],
    ) -> dict:
        """
        Full agentic tool-use loop for Ollama Cloud (:cloud) models.

        - API key is baked into self._ollama_client at construction time via
          the Authorization: Bearer header sent to api.ollama.com.
        - Tool format is OpenAI-compatible (same as _loop_openai).
        - :cloud model tags (e.g. glm-5:cloud) are fully valid here.
        """
        # Build initial message list with system prompt prepended
        ollama_msgs: list[dict] = [{"role": "system", "content": system}]

        # Flatten any Anthropic-style content-block lists from memory history
        for m in messages:
            role    = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            ollama_msgs.append({"role": role, "content": str(content)})

        ollama_tools   = _tools_to_ollama(TOOLS)
        all_tool_calls: list[dict] = []
        final_text = ""

        while True:
            response = await self._ollama_client.chat(
                model=self._ollama_model,
                messages=ollama_msgs,
                tools=ollama_tools,
            )

            msg_content    = _extract_ollama_text(response)
            msg_tool_calls = _extract_ollama_tool_calls(response)

            if msg_content:
                final_text = msg_content

            # No tool calls → done
            if not msg_tool_calls:
                break

            # Append assistant message (with its tool_calls) to history
            ollama_msgs.append({
                "role":       "assistant",
                "content":    msg_content or "",
                "tool_calls": msg_tool_calls,
            })

            # Execute each tool and feed results back
            for tc in msg_tool_calls:
                name = tc["function"]["name"]
                inp  = tc["function"]["arguments"]
                # Ollama SDK usually returns arguments as a dict already; normalise anyway
                if isinstance(inp, str):
                    try:
                        inp = json.loads(inp)
                    except Exception:
                        inp = {}
                call_id = tc.get("id", f"call_{name}_{int(time.time())}")
                all_tool_calls.append({"name": name, "input": inp})

                if tool_callback:
                    try:
                        result = await tool_callback(name, inp)
                    except Exception as exc:
                        result = f"[tool_error] {exc}"
                else:
                    result = "[no tool handler registered]"

                ollama_msgs.append({
                    "role":         "tool",
                    "tool_call_id": call_id,
                    "content":      str(result)[:8000],
                })

        return {"content": final_text, "tool_calls": all_tool_calls, "usage": {}}


# ─────────────────────────────────────────────────────────────
# Helpers (module-private)
# ─────────────────────────────────────────────────────────────

def _extract_anthropic_text(data: dict) -> str:
    return " ".join(
        blk["text"] for blk in data.get("content", []) if blk.get("type") == "text"
    )


def _extract_ollama_text(response) -> str:
    """
    Extract text content from an Ollama ChatResponse.
    Handles both SDK object and plain dict shapes defensively.
    """
    try:
        return response.message.content or ""
    except AttributeError:
        pass
    try:
        return response["message"]["content"] or ""
    except (KeyError, TypeError):
        pass
    return ""


def _extract_ollama_tool_calls(response) -> list[dict]:
    """
    Extract and normalise tool_calls from an Ollama ChatResponse.
    Returns: [{"id": str, "function": {"name": str, "arguments": dict}}, ...]
    """
    raw: list = []
    # SDK object path
    try:
        raw = response.message.tool_calls or []
    except AttributeError:
        pass
    # Dict path fallback
    if not raw:
        try:
            raw = response["message"].get("tool_calls") or []
        except (KeyError, TypeError, AttributeError):
            pass

    normalised: list[dict] = []
    for tc in raw:
        # SDK ToolCall object
        try:
            name = tc.function.name
            args = tc.function.arguments  # already a dict in current Ollama SDK
            cid  = getattr(tc, "id", f"call_{name}")
            normalised.append({"id": cid, "function": {"name": name, "arguments": args}})
            continue
        except AttributeError:
            pass
        # Plain dict form
        try:
            fn   = tc["function"]
            name = fn["name"]
            args = fn.get("arguments", {})
            cid  = tc.get("id", f"call_{name}")
            normalised.append({"id": cid, "function": {"name": name, "arguments": args}})
        except (KeyError, TypeError):
            logger.warning(f"Unrecognised tool_call shape skipped: {tc!r}")
    return normalised


def _flatten_messages(messages: list[dict]) -> str:
    """Convert message list to plain text for summarisation."""
    lines: list[str] = []
    for msg in messages:
        role    = msg.get("role", "?").upper()
        content = msg.get("content", "")
        if isinstance(content, list):
            parts = [
                blk.get("text", "")
                for blk in content
                if isinstance(blk, dict) and blk.get("type") == "text"
            ]
            content = " ".join(parts)
        lines.append(f"{role}: {str(content)[:2000]}")
    return "\n\n".join(lines)