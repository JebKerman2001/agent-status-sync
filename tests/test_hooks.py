"""Tests for agent_status_sync.hooks."""

import json
import os
import tempfile
import unittest

from agent_status_sync.hooks import classify_ollama_state, run_hook


class HooksTests(unittest.TestCase):
    def test_classify_ollama_state(self):
        self.assertEqual(classify_ollama_state("qwen3.5-4b", "ram"), "ollama_ram")
        self.assertEqual(classify_ollama_state("qwen3.8-27b", "auto"), "ollama_heavy")
        self.assertEqual(classify_ollama_state("gemma4-12b", "auto"), "ollama_fast")

    def test_pre_post_tool_and_error_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            pre_payload = {
                "conversationId": "conv-1",
                "modelName": "Neon",
                "toolCall": {
                    "id": "call-1",
                    "name": "call_mcp_tool",
                    "args": {
                        "ServerName": "local-ollama",
                        "ToolName": "ollama_run",
                        "Arguments": {"model": "qwen3.8-27b", "offload": "auto"},
                    },
                },
            }
            resp = run_hook("pre_tool", json.dumps(pre_payload), status_dir=tmp, now=1000.0)
            self.assertEqual(resp, {"decision": "allow"})

            with open(os.path.join(tmp, "conv-1.json"), "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["state"], "running")
            self.assertEqual(data["active_tools"]["call-1"]["state"], "ollama_heavy")

            post_payload = {
                "conversationId": "conv-1",
                "toolCall": {"id": "call-1", "name": "call_mcp_tool", "args": {}},
                "toolResult": {"text": "Error: connection refused"},
            }
            run_hook("post_tool", json.dumps(post_payload), status_dir=tmp, now=1002.0)
            with open(os.path.join(tmp, "conv-1.json"), "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["state"], "error")
            self.assertEqual(data["active_tools"]["call-1"]["state"], "local_error")

    def test_ollama_batch_and_stop_user_canceled(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch_payload = {
                "conversationId": "conv-2",
                "toolCall": {
                    "id": "batch-1",
                    "name": "mcp_local-ollama_ollama_batch",
                    "args": {
                        "requests": [
                            {"model": "qwen3.5-4b", "offload": "ram"},
                            {"model": "qwen3.8-27b", "offload": "auto"},
                        ]
                    },
                },
            }
            run_hook("pre_tool", json.dumps(batch_payload), status_dir=tmp, now=2000.0)
            with open(os.path.join(tmp, "conv-2.json"), "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["active_tools"]["batch-1:0"]["state"], "ollama_ram")
            self.assertEqual(data["active_tools"]["batch-1:1"]["state"], "ollama_heavy")

            cancel_payload = {"conversationId": "conv-2", "terminationReason": "USER_CANCELED"}
            run_hook("done", json.dumps(cancel_payload), status_dir=tmp, now=2001.0)
            with open(os.path.join(tmp, "conv-2.json"), "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["state"], "idle")
            self.assertEqual(data["active_tools"], {})

    def test_stale_tool_pruning(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_hook(
                "pre_tool",
                json.dumps({"conversationId": "conv-3", "toolCall": {"id": "t1", "name": "read_file", "args": {}}}),
                status_dir=tmp,
                now=100.0,
            )
            run_hook("running", json.dumps({"conversationId": "conv-3"}), status_dir=tmp, now=200.0)
            with open(os.path.join(tmp, "conv-3.json"), "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["active_tools"], {})


if __name__ == "__main__":
    unittest.main()
