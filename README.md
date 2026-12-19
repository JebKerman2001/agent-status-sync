# agent-status-sync

Native Rust Antigravity hook tracker (`--hook`), tmpfs conversation status reader (`/tmp/agy_status/*.json`), and optional Thunderobot K104 numpad indicator sink.

## Components
- `agent_status_sync::hooks`: Fast `--hook` CLI handler (~1ms cold start). Tracks `PreInvocation`, `PostInvocation`, `PreToolUse`, `PostToolUse`, `Stop`, MCP `local-ollama` calls (`ollama_run`, `ollama_summarize`, `ollama_batch`, `ollama_decide`, `ollama_embed`/`ollama_rerank` as `ollama_util`), and `"Error:"` tool results with `flock` locking and atomic rename.
- `agent_status_sync::reader`: `AgentStatusReader` with `(mtime, size)` caching over `/tmp/agy_status/*.json`.
- `agent_status_sync::k104_sink` (optional `k104` feature): `K104StatusSink` mapping cloud agent buckets (`neon`, `argon_carbon`, `hydrogen` covering fast/executor models: `helium`, `hydrogen`, `flash`) and sticky local inference slots onto K104 numpad keys via `thunderobot-k104-rgb`.

## Build & CLI Usage

```bash
cargo build --release
echo '{"conversationId":"demo"}' | ./target/release/agent-status-sync --hook pre_tool
./target/release/agent-status-sync --dump
```

## Tests

```bash
cargo test --all-features
```
