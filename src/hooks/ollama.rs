use serde_json::{Map, Value};

pub fn is_ollama_state(state: &str) -> bool {
    matches!(state, "ollama_ram" | "ollama_fast" | "ollama_heavy" | "ollama_util")
}

pub fn is_ollama_done_state(state: &str) -> bool {
    matches!(state, "local_done" | "local_error")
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
    if lower.contains("embed")
        || lower.contains("rerank")
        || lower.contains("decision")
        || lower.contains("systemone")
        || lower.starts_with("kev-")
    {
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

pub(super) fn value_as_obj(v: Option<&Value>) -> Map<String, Value> {
    match v {
        Some(Value::Object(m)) => m.clone(),
        Some(Value::String(s)) => serde_json::from_str::<Map<String, Value>>(s).unwrap_or_default(),
        _ => Map::new(),
    }
}

pub(super) fn str_field(map: &Map<String, Value>, keys: &[&str]) -> String {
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

pub(super) fn tool_result_has_error(payload: &Map<String, Value>) -> bool {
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
