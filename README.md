# 🦐 MicroClaw

> Lightweight autonomous Linux AI agent, operated via Discord.
> **Model identity: Nano**  |  Optimised for Raspberry Pi Zero 2 W

---

## Overview

MicroClaw is a stripped-down, Pi-friendly clone of OpenClaw.
It runs entirely in the background as a Discord bot, giving you a
full-permission Linux shell agent you can talk to from anywhere.

### What Nano can do
| Capability | Tool |
|---|---|
| Run any shell command (full root-level permissions) | `exec_command` |
| Read / write / list files | `read_file` · `write_file` · `list_directory` |
| Web search (DuckDuckGo, no API key) | `web_search` |
| Fetch any URL, stripped to plain text | `web_fetch` |
| Schedule recurring tasks (cron) | `schedule_task` · `cancel_task` |
| Live status updates in Discord while working | `status_update` |
| Compressed, persistent memory across restarts | SQLite + AI summarisation |
| Tool-awareness from your `toolset.txt` | injected into system prompt |

### What was intentionally removed vs OpenClaw
- ❌ Browser control (Chromium)
- ❌ Image analysis / generation
- ❌ Sub-agent spawning / multi-agent sessions
- ❌ Email & calendar integrations
- ❌ Other messaging channels (Slack, WhatsApp, Signal…)
- ✅ **Discord only** — one clean trust boundary

---

## File Structure

```
microclaw/
├── main.py            ← Discord bot, memory, tool execution, cron, setup wizard
├── api-inference.py   ← AI provider communication ONLY (Anthropic / OpenAI)
├── toolset.txt        ← Your installed tools (edit freely, reload with !reloadtoolset)
├── requirements.txt
└── README.md

~/.microclaw/          ← Created automatically on first run
    config.json        ← Bot token, API key, model, memory settings
    memory.db          ← SQLite conversation store
    cron.json          ← Persisted scheduled tasks
    microclaw.log      ← Runtime log
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install discord.py httpx
# Optional: pip install croniter   (for full cron expression support)
```

### 2. Create your Discord bot
1. Go to https://discord.com/developers/applications → New Application
2. Bot → Add Bot → copy the **Token**
3. Enable **Message Content Intent** and **Server Members Intent**
4. OAuth2 → URL Generator → scopes: `bot` → permissions: `Send Messages`, `Read Message History`, `Read Messages/View Channels`
5. Paste the generated URL into your browser and invite the bot to your server
6. Copy the **Channel ID** of the channel Nano should live in (Developer Mode → right-click channel → Copy ID)

### 3. Run MicroClaw (first run)
```bash
python main.py
```
The setup wizard runs automatically and saves `~/.microclaw/config.json`.
It will never ask again unless you delete that file.

### 4. Edit your toolset (optional)
Edit `toolset.txt` with the tools actually installed on your system.
Reload without restarting: `!reloadtoolset` in Discord.

### 5. Run in background (systemd — recommended for Pi)
```ini
# /etc/systemd/system/microclaw.service
[Unit]
Description=MicroClaw Agent
After=network-online.target
Wants=network-online.target

[Service]
User=pi
WorkingDirectory=/home/pi/microclaw
ExecStart=/usr/bin/python3 /home/pi/microclaw/main.py
Restart=on-failure
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```
```bash
sudo systemctl enable microclaw
sudo systemctl start microclaw
```

---

## Discord Commands

| Command | Description |
|---|---|
| *(just talk)* | Send any message to Nano — she'll use tools as needed |
| `!nano` | Help / command list |
| `!memory` | Show memory stats (messages stored, compression threshold) |
| `!clear` | Wipe all stored memory for this channel |
| `!toolset` | Display currently loaded toolset |
| `!reloadtoolset` | Reload `toolset.txt` from disk without restarting |
| `!sysinfo` | Uptime, RAM, disk, CPU temp |
| `!tasks` | List all scheduled cron tasks |
| `!busy` | Check if Nano is processing something |

---

## Memory System

Conversation history is stored in SQLite (`~/.microclaw/memory.db`).

**Compression flow** (when `max_messages` is reached):
1. The oldest `(total - keep_newest)` messages are sent to the AI for summarisation
2. The AI produces a dense factual summary (tasks, paths, IPs, preferences, etc.)
3. Those messages are deleted; the summary is injected at the top of future contexts
4. If the AI call fails → oldest messages are hard-deleted as fallback

You can tune `max_messages` and `summarize_keep` in `~/.microclaw/config.json`.

---

## toolset.txt Format

Free-form text — Nano reads the whole file. The included example uses this style:

```
## Category
- tool_name   : short description  (usage hint)
- another_tool: what it does
```

Any format works. The file is injected verbatim into Nano's system prompt under
"Installed Toolset". Keep it under ~4 KB for Pi RAM comfort.

---

## Pi Zero 2 W Notes

- Use `claude-haiku-*` or `gpt-4o-mini` for the fastest, lowest-latency responses
- Set `max_tokens` to 2048 if you find responses are slow
- Avoid asking Nano to run multiple heavy scans in parallel
- `tmux` is your friend for backgrounding long shell tasks
- The `croniter` package is optional but adds <1 MB RAM — worth installing

---

## Security Notes

- MicroClaw is a **personal assistant** with a single trusted operator.
  It is **not** designed for multi-user / adversarial-user scenarios.
- Anyone who can send a message in the configured Discord channel has
  **full command execution authority** on your host.
- Secure your bot token and restrict the channel to trusted users only.
- Consider running MicroClaw as a non-root user with `sudo` for specific
  commands if you need an extra safety layer.
- The current toolset.txt file is configured for a kali linux-like toolset+extra tools. It is highly recommended to edit it per your toolset.
- Although this agent can run on Windows, it is designed for Linux.