use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const NOTIFICATION_TIMEOUT: f64 = 15.0;
pub const STALE_AGENT_TIMEOUT: f64 = 45.0;
pub const OLLAMA_STALE_TIMEOUT: f64 = 390.0;

pub fn is_ollama_state(state: &str) -> bool {
    matches!(state, "ollama_ram" | "ollama_fast" | "ollama_heavy" | "ollama_util")
}

pub fn is_ollama_done_state(state: &str) -> bool {
    matches!(state, "local_done" | "local_error")
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ToolInfo {
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub ts: f64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub priority: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub offload: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ConvStatusFile {
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub ts: f64,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub active_tools: BTreeMap<String, ToolInfo>,
}

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn parse_param_billions(model: &str) -> Option<f64> {
    let lower = model.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b != b'b' || idx == 0 {
            continue;
        }
        let after_ok = idx + 1 == bytes.len() || matches!(bytes[idx + 1], b':' | b'-' | b'_');
        if !after_ok {
            continue;
        }
        let mut start = idx;
        while start > 0 && (bytes[start - 1].is_ascii_digit() || bytes[start - 1] == b'.') {
            start -= 1;
        }
        if start == idx {
            continue;
        }
        let before_ok = start == 0 || matches!(bytes[start - 1], b':' | b'-' | b'_');
        if !before_ok {
            continue;
        }
        if let Ok(val) = lower[start..idx].parse::<f64>() {
            return Some(val);
        }
    }
    None
}

pub fn classify_ollama_state(model: &str, offload: &str) -> &'static str {
    let lower = model.to_ascii_lowercase();
    if lower.contains("embed") || lower.contains("rerank") {
        return "ollama_util";
    }
    if offload.trim().eq_ignore_ascii_case("ram") {
        return "ollama_ram";
    }
    if let Some(b) = parse_param_billions(model) {
        if b >= 20.0 {
            return "ollama_heavy";
        }
    }
    "ollama_fast"
}

fn value_as_obj(v: Option<&Value>) -> Map<String, Value> {
    match v {
        Some(Value::Object(m)) => m.clone(),
        Some(Value::String(s)) => serde_json::from_str::<Map<String, Value>>(s).unwrap_or_default(),
        _ => Map::new(),
    }
}

fn str_field(map: &Map<String, Value>, keys: &[&str]) -> String {
    for k in keys {
        if let Some(Value::String(s)) = map.get(*k) {
            return s.trim().to_string();
        }
    }
    String::new()
}

pub struct OllamaToolExtraction {
    pub tool: Option<String>,
    pub model: String,
    pub priority: String,
    pub offload: String,
    pub tool_call_id: String,
    pub mcp_args: Map<String, Value>,
}

pub fn extract_ollama_tool(payload: &Map<String, Value>) -> OllamaToolExtraction {
    let (tool_name, tool_call_id, args) = if let Some(Value::Object(tc)) = payload.get("toolCall") {
        (
            str_field(tc, &["name"]),
            str_field(tc, &["id"]),
            value_as_obj(tc.get("args")),
        )
    } else {
        (
            str_field(payload, &["toolName", "tool_name"]),
            str_field(payload, &["toolCallId", "tool_call_id"]),
            value_as_obj(
                payload
                    .get("toolInput")
                    .or_else(|| payload.get("tool_input"))
                    .or_else(|| payload.get("args")),
            ),
        )
    };

    let server_name = str_field(&args, &["ServerName", "serverName", "server_name"]);
    if server_name == "local-ollama" {
        let mcp_tool = str_field(&args, &["ToolName", "toolName", "tool_name"]);
        let mcp_args = value_as_obj(args.get("Arguments").or_else(|| args.get("arguments")));
        let model = str_field(&mcp_args, &["model"]);
        let mut priority = str_field(&mcp_args, &["priority"]).to_ascii_lowercase();
        if priority.is_empty() {
            priority = "normal".to_string();
        }
        let mut offload = str_field(&mcp_args, &["offload"]).to_ascii_lowercase();
        if offload.is_empty() {
            offload = "auto".to_string();
        }
        return OllamaToolExtraction {
            tool: Some(mcp_tool),
            model,
            priority,
            offload,
            tool_call_id,
            mcp_args,
        };
    }

    if let Some(rest) = tool_name.strip_prefix("mcp_local-ollama_") {
        let mcp_tool = rest.trim().to_string();
        let model = str_field(&args, &["model"]);
        let mut priority = str_field(&args, &["priority"]).to_ascii_lowercase();
        if priority.is_empty() {
            priority = "normal".to_string();
        }
        let mut offload = str_field(&args, &["offload"]).to_ascii_lowercase();
        if offload.is_empty() {
            offload = "auto".to_string();
        }
        return OllamaToolExtraction {
            tool: Some(mcp_tool),
            model,
            priority,
            offload,
            tool_call_id,
            mcp_args: args,
        };
    }

    OllamaToolExtraction {
        tool: None,
        model: String::new(),
        priority: "normal".to_string(),
        offload: "auto".to_string(),
        tool_call_id,
        mcp_args: Map::new(),
    }
}

fn tool_result_has_error(payload: &Map<String, Value>) -> bool {
    let is_truthy = |v: Option<&Value>| -> bool {
        match v {
            Some(Value::Bool(b)) => *b,
            Some(Value::String(s)) => !s.is_empty(),
            Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
            Some(Value::Object(_)) | Some(Value::Array(_)) => true,
            _ => false,
        }
    };

    if is_truthy(payload.get("isError")) || is_truthy(payload.get("error")) {
        return true;
    }

    match payload.get("toolResult") {
        Some(Value::String(s)) => s.trim_start().starts_with("Error:"),
        Some(Value::Object(tr)) => {
            if is_truthy(tr.get("isError")) {
                return true;
            }
            for field in ["text", "content", "message"] {
                match tr.get(field) {
                    Some(Value::String(s)) if s.trim_start().starts_with("Error:") => return true,
                    Some(Value::Array(items)) => {
                        for item in items {
                            if let Some(Value::String(t)) = item.get("text") {
                                if t.trim_start().starts_with("Error:") {
                                    return true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            false
        }
        _ => false,
    }
}

pub fn default_status_dir() -> PathBuf {
    std::env::temp_dir().join("agy_status")
}

pub fn run_hook(hook_arg: &str, raw_in: &str, status_dir: Option<&Path>, now: Option<f64>) -> Value {
    let payload: Map<String, Value> = if raw_in.trim().is_empty() {
        Map::new()
    } else {
        serde_json::from_str::<Map<String, Value>>(raw_in).unwrap_or_default()
    };

    let conv_id = str_field(&payload, &["conversationId", "session_id"]);
    let safe_id: String = if conv_id.is_empty() {
        "default".to_string()
    } else {
        let filtered: String = conv_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        if filtered.is_empty() {
            "default".to_string()
        } else {
            filtered
        }
    };

    let now_ts = now.unwrap_or_else(now_unix);
    let target_dir = status_dir.map(PathBuf::from).unwrap_or_else(default_status_dir);
    let _ = fs::create_dir_all(&target_dir);
    let status_file = target_dir.join(format!("{safe_id}.json"));
    let lock_file = target_dir.join(".lock");

    let is_pre_tool = matches!(hook_arg, "pre_tool" | "waiting")
        || str_field(&payload, &["hookEventName"]) == "PreToolUse";
    let ext = extract_ollama_tool(&payload);

    if let Ok(lf) = OpenOptions::new().create(true).append(true).open(&lock_file) {
        let fd = lf.as_raw_fd();
        unsafe { libc::flock(fd, libc::LOCK_EX) };

        let existing: ConvStatusFile = fs::read_to_string(&status_file)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let payload_model = str_field(&payload, &["modelName"]);
        let conv_model = if payload_model.is_empty() {
            existing.model
        } else {
            payload_model
        };

        let mut active_tools: BTreeMap<String, ToolInfo> = existing
            .active_tools
            .into_iter()
            .filter(|(_, info)| {
                let age = (now_ts - info.ts).abs();
                let max_age = if is_ollama_state(&info.state) {
                    OLLAMA_STALE_TIMEOUT
                } else if is_ollama_done_state(&info.state) {
                    NOTIFICATION_TIMEOUT
                } else {
                    STALE_AGENT_TIMEOUT
                };
                age <= max_age
            })
            .collect();

        let state: String;
        if is_pre_tool {
            match ext.tool.as_deref() {
                Some("ollama_list_models") => {
                    state = if !active_tools.is_empty() && !existing.state.is_empty() {
                        existing.state
                    } else {
                        "running".to_string()
                    };
                }
                Some(t @ ("ollama_embed" | "ollama_rerank")) => {
                    let key = if ext.tool_call_id.is_empty() {
                        let m = if ext.model.is_empty() { "default" } else { &ext.model };
                        format!("{t}:{m}")
                    } else {
                        ext.tool_call_id.clone()
                    };
                    active_tools.insert(
                        key,
                        ToolInfo {
                            state: "ollama_util".to_string(),
                            ts: now_ts,
                            model: ext.model,
                            priority: ext.priority,
                            offload: ext.offload,
                        },
                    );
                    state = "running".to_string();
                }
                Some(t @ ("ollama_run" | "ollama_summarize" | "ollama_decide")) => {
                    let tool_state = classify_ollama_state(&ext.model, &ext.offload).to_string();
                    let key = if ext.tool_call_id.is_empty() {
                        let m = if ext.model.is_empty() { "default" } else { &ext.model };
                        format!("{t}:{m}")
                    } else {
                        ext.tool_call_id.clone()
                    };
                    active_tools.insert(
                        key,
                        ToolInfo {
                            state: tool_state,
                            ts: now_ts,
                            model: ext.model,
                            priority: ext.priority,
                            offload: ext.offload,
                        },
                    );
                    state = "running".to_string();
                }
                Some("ollama_batch") => {
                    let base_key = if ext.tool_call_id.is_empty() {
                        "ollama_batch"
                    } else {
                        &ext.tool_call_id
                    };
                    if let Some(Value::Array(reqs)) = ext.mcp_args.get("requests") {
                        if !reqs.is_empty() {
                            for (idx, req) in reqs.iter().enumerate() {
                                let Some(rmap) = req.as_object() else {
                                    continue;
                                };
                                let r_model = str_field(rmap, &["model"]);
                                let mut r_priority = str_field(rmap, &["priority"]).to_ascii_lowercase();
                                if r_priority.is_empty() {
                                    r_priority = "normal".to_string();
                                }
                                let mut r_offload = str_field(rmap, &["offload"]).to_ascii_lowercase();
                                if r_offload.is_empty() {
                                    r_offload = "auto".to_string();
                                }
                                active_tools.insert(
                                    format!("{base_key}:{idx}"),
                                    ToolInfo {
                                        state: classify_ollama_state(&r_model, &r_offload).to_string(),
                                        ts: now_ts,
                                        model: r_model,
                                        priority: r_priority,
                                        offload: r_offload,
                                    },
                                );
                            }
                        } else {
                            active_tools.insert(
                                base_key.to_string(),
                                ToolInfo {
                                    state: "ollama_fast".to_string(),
                                    ts: now_ts,
                                    model: String::new(),
                                    priority: "normal".to_string(),
                                    offload: "auto".to_string(),
                                },
                            );
                        }
                    } else {
                        active_tools.insert(
                            base_key.to_string(),
                            ToolInfo {
                                state: "ollama_fast".to_string(),
                                ts: now_ts,
                                model: String::new(),
                                priority: "normal".to_string(),
                                offload: "auto".to_string(),
                            },
                        );
                    }
                    state = "running".to_string();
                }
                _ => {
                    let key = if ext.tool_call_id.is_empty() {
                        "_default_tool".to_string()
                    } else {
                        ext.tool_call_id.clone()
                    };
                    active_tools.insert(
                        key,
                        ToolInfo {
                            state: "waiting".to_string(),
                            ts: now_ts,
                            ..Default::default()
                        },
                    );
                    state = "running".to_string();
                }
            }
        } else if hook_arg == "post_tool" {
            let is_err = tool_result_has_error(&payload);
            let done_state = if is_err { "local_error" } else { "local_done" };

            let finish_key = |tools: &mut BTreeMap<String, ToolInfo>, key: &str| {
                let is_ol = tools
                    .get(key)
                    .map(|e| is_ollama_state(&e.state))
                    .unwrap_or(false);
                if is_ol {
                    tools.insert(
                        key.to_string(),
                        ToolInfo {
                            state: done_state.to_string(),
                            ts: now_ts,
                            ..Default::default()
                        },
                    );
                } else {
                    tools.remove(key);
                }
            };

            if !ext.tool_call_id.is_empty() {
                if active_tools.contains_key(&ext.tool_call_id) {
                    finish_key(&mut active_tools, &ext.tool_call_id);
                }
                let prefix = format!("{}:", ext.tool_call_id);
                let matching: Vec<String> = active_tools
                    .keys()
                    .filter(|k| k.starts_with(&prefix))
                    .cloned()
                    .collect();
                for k in matching {
                    finish_key(&mut active_tools, &k);
                }
            } else if let Some(
                t @ ("ollama_run" | "ollama_summarize" | "ollama_decide" | "ollama_embed" | "ollama_rerank"),
            ) = ext.tool.as_deref()
            {
                let m = if ext.model.is_empty() { "default" } else { &ext.model };
                let k = format!("{t}:{m}");
                if active_tools.contains_key(&k) {
                    finish_key(&mut active_tools, &k);
                }
            } else if ext.tool.as_deref() == Some("ollama_batch") {
                let matching: Vec<String> = active_tools
                    .keys()
                    .filter(|k| *k == "ollama_batch" || k.starts_with("ollama_batch:"))
                    .cloned()
                    .collect();
                for k in matching {
                    finish_key(&mut active_tools, &k);
                }
            } else if active_tools.contains_key("_default_tool") {
                active_tools.remove("_default_tool");
            } else if active_tools.len() == 1 {
                let only_key = active_tools.keys().next().cloned().unwrap();
                if only_key.starts_with('_') || only_key.contains(':') {
                    finish_key(&mut active_tools, &only_key);
                }
            }

            state = if is_err { "error" } else { "running" }.to_string();
        } else if matches!(hook_arg, "running" | "done" | "idle") {
            let term_reason = str_field(&payload, &["terminationReason"]).to_ascii_uppercase();
            if hook_arg == "done" && term_reason == "USER_CANCELED" {
                active_tools.clear();
                state = "idle".to_string();
            } else if hook_arg == "done" && term_reason == "ERROR" {
                active_tools.retain(|_, v| is_ollama_done_state(&v.state));
                state = "error".to_string();
            } else {
                active_tools.retain(|_, v| is_ollama_done_state(&v.state));
                state = hook_arg.to_string();
            }
        } else {
            state = hook_arg.to_string();
        }

        let out = ConvStatusFile {
            state,
            ts: now_ts,
            model: conv_model,
            active_tools,
        };
        let tmp_file = target_dir.join(format!("{safe_id}.json.tmp.{}", std::process::id()));
        if let Ok(json_str) = serde_json::to_string(&out) {
            if fs::write(&tmp_file, json_str).is_ok() {
                let _ = fs::rename(&tmp_file, &status_file);
            }
        }
        unsafe { libc::flock(fd, libc::LOCK_UN) };
    }

    if is_pre_tool {
        serde_json::json!({"decision": "allow"})
    } else {
        serde_json::json!({})
    }
}

pub fn run_hook_cli(args: &[String]) -> i32 {
    let hook_arg = args.first().map(String::as_str).unwrap_or("running");
    let mut raw_in = String::new();
    let _ = std::io::stdin().read_to_string(&mut raw_in);
    let resp = run_hook(hook_arg, &raw_in, None, None);
    println!("{resp}");
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("agent-status-test-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn classify_ollama_states() {
        assert_eq!(classify_ollama_state("embed-gemma", "auto"), "ollama_util");
        assert_eq!(classify_ollama_state("rerank-bge", "ram"), "ollama_util");
        assert_eq!(classify_ollama_state("qwen3.5-4b", "ram"), "ollama_ram");
        assert_eq!(classify_ollama_state("qwen3.8-27b", "auto"), "ollama_heavy");
        assert_eq!(classify_ollama_state("gemma4-12b", "auto"), "ollama_fast");
    }

    #[test]
    fn embed_rerank_and_decide_hooks() {
        let dir = temp_dir("util");
        let embed_pre = r#"{"conversationId":"conv-u","modelName":"gemini-helium-medium","toolCall":{"id":"e1","name":"call_mcp_tool","args":{"ServerName":"local-ollama","ToolName":"ollama_embed","Arguments":{"model":"embed-gemma"}}}}"#;
        run_hook("pre_tool", embed_pre, Some(&dir), Some(3000.0));
        let rerank_pre = r#"{"conversationId":"conv-u","toolCall":{"id":"r1","name":"mcp_local-ollama_ollama_rerank","args":{"model":"rerank-bge"}}}"#;
        run_hook("pre_tool", rerank_pre, Some(&dir), Some(3001.0));
        let decide_pre = r#"{"conversationId":"conv-u","toolCall":{"id":"d1","name":"mcp_local-ollama_ollama_decide","args":{"model":"qwen3.5-4b"}}}"#;
        run_hook("pre_tool", decide_pre, Some(&dir), Some(3002.0));

        let data: ConvStatusFile =
            serde_json::from_str(&fs::read_to_string(dir.join("conv-u.json")).unwrap()).unwrap();
        assert_eq!(data.active_tools["e1"].state, "ollama_util");
        assert_eq!(data.active_tools["r1"].state, "ollama_util");
        assert_eq!(data.active_tools["d1"].state, "ollama_fast");

        for id in ["e1", "r1", "d1"] {
            let post = format!(r#"{{"conversationId":"conv-u","toolCall":{{"id":"{id}","name":"call_mcp_tool","args":{{}}}},"toolResult":{{"text":"ok"}}}}"#);
            run_hook("post_tool", &post, Some(&dir), Some(3003.0));
        }
        let data: ConvStatusFile =
            serde_json::from_str(&fs::read_to_string(dir.join("conv-u.json")).unwrap()).unwrap();
        assert_eq!(data.active_tools["e1"].state, "local_done");
        assert_eq!(data.active_tools["r1"].state, "local_done");
        assert_eq!(data.active_tools["d1"].state, "local_done");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pre_post_tool_and_error_detection() {
        let dir = temp_dir("err");
        let pre = r#"{"conversationId":"conv-1","modelName":"Neon","toolCall":{"id":"call-1","name":"call_mcp_tool","args":{"ServerName":"local-ollama","ToolName":"ollama_run","Arguments":{"model":"qwen3.8-27b","offload":"auto"}}}}"#;
        let resp = run_hook("pre_tool", pre, Some(&dir), Some(1000.0));
        assert_eq!(resp, serde_json::json!({"decision": "allow"}));

        let data: ConvStatusFile =
            serde_json::from_str(&fs::read_to_string(dir.join("conv-1.json")).unwrap()).unwrap();
        assert_eq!(data.state, "running");
        assert_eq!(data.active_tools["call-1"].state, "ollama_heavy");

        let post = r#"{"conversationId":"conv-1","toolCall":{"id":"call-1","name":"call_mcp_tool","args":{}},"toolResult":{"text":"Error: connection refused"}}"#;
        run_hook("post_tool", post, Some(&dir), Some(1002.0));
        let data: ConvStatusFile =
            serde_json::from_str(&fs::read_to_string(dir.join("conv-1.json")).unwrap()).unwrap();
        assert_eq!(data.state, "error");
        assert_eq!(data.active_tools["call-1"].state, "local_error");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ollama_batch_and_stop_user_canceled() {
        let dir = temp_dir("batch");
        let batch = r#"{"conversationId":"conv-2","toolCall":{"id":"batch-1","name":"mcp_local-ollama_ollama_batch","args":{"requests":[{"model":"qwen3.5-4b","offload":"ram"},{"model":"qwen3.8-27b","offload":"auto"}]}}}"#;
        run_hook("pre_tool", batch, Some(&dir), Some(2000.0));
        let data: ConvStatusFile =
            serde_json::from_str(&fs::read_to_string(dir.join("conv-2.json")).unwrap()).unwrap();
        assert_eq!(data.active_tools["batch-1:0"].state, "ollama_ram");
        assert_eq!(data.active_tools["batch-1:1"].state, "ollama_heavy");

        let cancel = r#"{"conversationId":"conv-2","terminationReason":"USER_CANCELED"}"#;
        run_hook("done", cancel, Some(&dir), Some(2001.0));
        let data: ConvStatusFile =
            serde_json::from_str(&fs::read_to_string(dir.join("conv-2.json")).unwrap()).unwrap();
        assert_eq!(data.state, "idle");
        assert!(data.active_tools.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_tool_pruning() {
        let dir = temp_dir("prune");
        run_hook(
            "pre_tool",
            r#"{"conversationId":"conv-3","toolCall":{"id":"t1","name":"read_file","args":{}}}"#,
            Some(&dir),
            Some(100.0),
        );
        run_hook("running", r#"{"conversationId":"conv-3"}"#, Some(&dir), Some(200.0));
        let data: ConvStatusFile =
            serde_json::from_str(&fs::read_to_string(dir.join("conv-3.json")).unwrap()).unwrap();
        assert!(data.active_tools.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}
