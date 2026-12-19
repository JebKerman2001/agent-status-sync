use std::fs;
use std::path::PathBuf;

use super::{classify_ollama_state, run_hook, ConvStatusFile};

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
    assert_eq!(classify_ollama_state("kev-4b", "auto"), "ollama_util");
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
    assert_eq!(data.active_tools["d1"].state, "ollama_util");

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
