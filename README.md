# agent-status-sync

Fast, stdlib-only Antigravity hook tracker (`--hook`), tmpfs conversation status reader (`/tmp/agy_status/*.json`), and optional Thunderobot K104 numpad indicator sink.

## Components
- `agent_status_sync.hooks`: Fast `--hook` CLI handler (~15ms, zero external dependencies). Tracks `PreInvocation`, `PostInvocation`, `PreToolUse`, `PostToolUse`, `Stop`, MCP `local-ollama` calls, and `"Error:"` tool results.
- `agent_status_sync.reader`: `AgentStatusReader` with `(mtime_ns, size)` caching over `/tmp/agy_status/*.json`.
- `agent_status_sync.k104_sink`: Optional `K104StatusSink` mapping cloud agent buckets (`neon`, `argon_carbon`, `hydrogen`) and sticky local inference slots onto K104 numpad keys via `thunderobot-k104-rgb`.

## CLI Usage

```bash
echo '{"conversationId":"demo"}' | python3 -m agent_status_sync --hook pre_tool
python3 -m agent_status_sync --dump
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```
