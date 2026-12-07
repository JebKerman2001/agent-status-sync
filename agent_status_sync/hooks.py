"""Fast stdlib-only Antigravity hook CLI handler (~15ms cold start)."""

from __future__ import annotations

import fcntl
import json
import os
import re
import sys
import tempfile
import time

NOTIFICATION_TIMEOUT = 15
STALE_AGENT_TIMEOUT = 45
OLLAMA_STALE_TIMEOUT = 390
OLLAMA_STATES = ("ollama_ram", "ollama_fast", "ollama_heavy")
OLLAMA_DONE_STATES = ("local_done", "local_error")


def extract_ollama_tool(payload: dict) -> tuple[str | None, str, str, str, str, dict]:
    """Return (ollama_tool, model, priority, offload, tool_call_id, mcp_args)."""
    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        tool_name = str(tool_call.get("name") or "").strip()
        tool_call_id = str(tool_call.get("id") or "").strip()
        args = tool_call.get("args")
    else:
        tool_name = str(payload.get("toolName") or payload.get("tool_name") or "").strip()
        tool_call_id = str(payload.get("toolCallId") or payload.get("tool_call_id") or "").strip()
        args = payload.get("toolInput") or payload.get("tool_input") or payload.get("args")

    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if not isinstance(args, dict):
        args = {}

    server_name = str(
        args.get("ServerName") or args.get("serverName") or args.get("server_name") or ""
    ).strip()
    if server_name == "local-ollama":
        mcp_tool = str(
            args.get("ToolName") or args.get("toolName") or args.get("tool_name") or ""
        ).strip()
        mcp_args = args.get("Arguments") or args.get("arguments") or {}
        if isinstance(mcp_args, str):
            try:
                mcp_args = json.loads(mcp_args)
            except Exception:
                mcp_args = {}
        if not isinstance(mcp_args, dict):
            mcp_args = {}
        model = str(mcp_args.get("model") or "").strip()
        priority = str(mcp_args.get("priority") or "normal").strip().lower()
        offload = str(mcp_args.get("offload") or "auto").strip().lower()
        return mcp_tool, model, priority, offload, tool_call_id, mcp_args

    if tool_name.startswith("mcp_local-ollama_"):
        mcp_tool = tool_name[len("mcp_local-ollama_") :].strip()
        model = str(args.get("model") or "").strip()
        priority = str(args.get("priority") or "normal").strip().lower()
        offload = str(args.get("offload") or "auto").strip().lower()
        return mcp_tool, model, priority, offload, tool_call_id, args

    return None, "", "normal", "auto", tool_call_id, {}


def classify_ollama_state(model: str, offload: str = "auto") -> str:
    """Map offload mode and model parameter size to ollama_ram / ollama_fast / ollama_heavy."""
    if (offload or "").strip().lower() == "ram":
        return "ollama_ram"
    match = re.search(r"(?:^|[:\-_])(\d+(?:\.\d+)?)b(?=$|[:\-_])", model, re.IGNORECASE)
    if match and float(match.group(1)) >= 20.0:
        return "ollama_heavy"
    return "ollama_fast"


def _tool_result_has_error(payload: dict) -> bool:
    tool_res = payload.get("toolResult")
    res_err_text = False
    if isinstance(tool_res, str):
        res_err_text = tool_res.lstrip().startswith("Error:")
    elif isinstance(tool_res, dict):
        for field in ("text", "content", "message"):
            val = tool_res.get(field)
            if isinstance(val, str) and val.lstrip().startswith("Error:"):
                res_err_text = True
                break
            if isinstance(val, list) and any(
                isinstance(item, dict)
                and isinstance(item.get("text"), str)
                and item["text"].lstrip().startswith("Error:")
                for item in val
            ):
                res_err_text = True
                break

    return bool(
        payload.get("isError")
        or payload.get("error")
        or (isinstance(tool_res, dict) and tool_res.get("isError"))
        or res_err_text
    )


def run_hook(
    hook_arg: str,
    raw_in: str,
    status_dir: str | None = None,
    now: float | None = None,
) -> dict:
    """Process an Antigravity hook payload and write conversation state atomically."""
    try:
        payload = json.loads(raw_in) if raw_in.strip() else {}
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}

    conv_id = payload.get("conversationId") or payload.get("session_id") or "default"
    safe_id = "".join(c for c in str(conv_id) if c.isalnum() or c in "-_") or "default"

    now_ts = time.time() if now is None else now
    target_dir = status_dir or os.path.join(tempfile.gettempdir(), "agy_status")
    os.makedirs(target_dir, exist_ok=True)
    status_file = os.path.join(target_dir, f"{safe_id}.json")
    lock_file = os.path.join(target_dir, ".lock")

    is_pre_tool = hook_arg in ("pre_tool", "waiting") or payload.get("hookEventName") == "PreToolUse"
    ollama_tool, ollama_model, ollama_priority, ollama_offload, tool_id, ollama_args = extract_ollama_tool(payload)

    try:
        with open(lock_file, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                existing_data: dict = {}
                if os.path.isfile(status_file):
                    try:
                        with open(status_file, "r", encoding="utf-8") as f:
                            loaded = json.load(f)
                        if isinstance(loaded, dict):
                            existing_data = loaded
                    except Exception:
                        existing_data = {}

                raw_active = existing_data.get("active_tools")
                active_tools = raw_active if isinstance(raw_active, dict) else {}
                conv_model = str(payload.get("modelName") or existing_data.get("model") or "").strip()

                pruned_tools: dict = {}
                for tid, info in active_tools.items():
                    if not isinstance(info, dict):
                        continue
                    t_state = info.get("state", "")
                    t_age = abs(now_ts - float(info.get("ts", 0)))
                    if t_state in OLLAMA_STATES:
                        max_age = OLLAMA_STALE_TIMEOUT
                    elif t_state in OLLAMA_DONE_STATES:
                        max_age = NOTIFICATION_TIMEOUT
                    else:
                        max_age = STALE_AGENT_TIMEOUT
                    if t_age <= max_age:
                        pruned_tools[tid] = info
                active_tools = pruned_tools

                if is_pre_tool:
                    if ollama_tool == "ollama_list_models":
                        state = existing_data.get("state") or "running" if active_tools else "running"
                    elif ollama_tool in ("ollama_run", "ollama_summarize"):
                        tool_state = classify_ollama_state(ollama_model, ollama_offload)
                        key = tool_id or f"{ollama_tool}:{ollama_model or 'default'}"
                        active_tools[key] = {
                            "state": tool_state,
                            "ts": now_ts,
                            "model": ollama_model,
                            "priority": ollama_priority,
                            "offload": ollama_offload,
                        }
                        state = "running"
                    elif ollama_tool == "ollama_batch":
                        reqs = ollama_args.get("requests")
                        base_key = tool_id or "ollama_batch"
                        if isinstance(reqs, list) and reqs:
                            for idx, req in enumerate(reqs):
                                if not isinstance(req, dict):
                                    continue
                                r_model = str(req.get("model") or "").strip()
                                r_priority = str(req.get("priority") or "normal").strip().lower()
                                r_offload = str(req.get("offload") or "auto").strip().lower()
                                active_tools[f"{base_key}:{idx}"] = {
                                    "state": classify_ollama_state(r_model, r_offload),
                                    "ts": now_ts,
                                    "model": r_model,
                                    "priority": r_priority,
                                    "offload": r_offload,
                                }
                        else:
                            active_tools[base_key] = {
                                "state": "ollama_fast",
                                "ts": now_ts,
                                "model": "",
                                "priority": "normal",
                                "offload": "auto",
                            }
                        state = "running"
                    else:
                        key = tool_id or "_default_tool"
                        active_tools[key] = {"state": "waiting", "ts": now_ts}
                        state = "running"
                elif hook_arg == "post_tool":
                    is_err = _tool_result_has_error(payload)
                    done_state = "local_error" if is_err else "local_done"

                    def _finish_tool_key(key: str) -> None:
                        entry = active_tools.get(key)
                        if isinstance(entry, dict) and entry.get("state") in OLLAMA_STATES:
                            active_tools[key] = {"state": done_state, "ts": now_ts}
                        else:
                            active_tools.pop(key, None)

                    if tool_id:
                        if tool_id in active_tools:
                            _finish_tool_key(tool_id)
                        prefix = f"{tool_id}:"
                        for k in [k for k in active_tools if k.startswith(prefix)]:
                            _finish_tool_key(k)
                    else:
                        if ollama_tool in ("ollama_run", "ollama_summarize"):
                            k = f"{ollama_tool}:{ollama_model or 'default'}"
                            if k in active_tools:
                                _finish_tool_key(k)
                        elif ollama_tool == "ollama_batch":
                            for k in [k for k in active_tools if k == "ollama_batch" or k.startswith("ollama_batch:")]:
                                _finish_tool_key(k)
                        elif "_default_tool" in active_tools:
                            active_tools.pop("_default_tool", None)
                        elif len(active_tools) == 1:
                            only_key = next(iter(active_tools))
                            if only_key.startswith("_") or ":" in only_key:
                                _finish_tool_key(only_key)

                    state = "error" if is_err else "running"
                elif hook_arg in ("running", "done", "idle"):
                    term_reason = str(payload.get("terminationReason") or "").strip().upper()
                    if hook_arg == "done" and term_reason == "USER_CANCELED":
                        active_tools = {}
                        state = "idle"
                    elif hook_arg == "done" and term_reason == "ERROR":
                        active_tools = {
                            k: v for k, v in active_tools.items()
                            if isinstance(v, dict) and v.get("state") in OLLAMA_DONE_STATES
                        }
                        state = "error"
                    else:
                        active_tools = {
                            k: v for k, v in active_tools.items()
                            if isinstance(v, dict) and v.get("state") in OLLAMA_DONE_STATES
                        }
                        state = hook_arg
                else:
                    state = hook_arg

                tmp_file = f"{status_file}.tmp.{os.getpid()}"
                with open(tmp_file, "w", encoding="utf-8") as f:
                    json.dump({"state": state, "ts": now_ts, "model": conv_model, "active_tools": active_tools}, f)
                os.replace(tmp_file, status_file)
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)
    except Exception:
        pass

    return {"decision": "allow"} if is_pre_tool else {}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    hook_arg = args[0] if args else "running"
    raw_in = sys.stdin.read()
    resp = run_hook(hook_arg, raw_in)
    print(json.dumps(resp))
    return 0
