mod ollama;
#[cfg(test)]
mod tests;

pub use ollama::{
    classify_ollama_state, extract_ollama_tool, is_ollama_done_state, is_ollama_state,
    OllamaToolExtraction,
};

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use ollama::{str_field, tool_result_has_error};

pub const NOTIFICATION_TIMEOUT: f64 = 15.0;
pub const STALE_AGENT_TIMEOUT: f64 = 45.0;
pub const OLLAMA_STALE_TIMEOUT: f64 = 390.0;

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
                Some(t @ ("ollama_embed" | "ollama_rerank" | "ollama_decide")) => {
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
                Some(t @ ("ollama_run" | "ollama_summarize")) => {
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
