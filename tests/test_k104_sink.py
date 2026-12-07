"""Tests for agent_status_sync.k104_sink."""

import types
import unittest

from agent_status_sync.k104_sink import AgentsConfig, KB_STATE_COLORS, K104StatusConfig, K104StatusSink

FAKE_KEY_MAP = {
    "num+": 122,
    "numenter": 124,
    "num0": 107,
    "numlock": 103,
    "num/": 109,
    "num*": 115,
    "num-": 121,
    "num1": 106,
    "num2": 112,
    "num3": 118,
}


class K104SinkTests(unittest.TestCase):
    def _make_sink(self):
        sent = []
        fake_driver = types.SimpleNamespace(
            KEY_MAP=FAKE_KEY_MAP,
            find_device=lambda: "/dev/null",
            send_frame=lambda fd, frame: sent.append((fd, list(frame))),
        )
        sink = K104StatusSink(
            K104StatusConfig(refresh_interval_sec=3.0),
            AgentsConfig(waiting_debounce_ms=700, notification_timeout_sec=15),
            driver=fake_driver,
        )
        sink._fd = 999
        sink._close_fd = lambda: setattr(sink, "_fd", None)
        return sink, sent

    def test_periodic_refresh_and_on_wake(self):
        sink, sent = self._make_sink()
        white = [(255, 255, 255)] * 126

        sink.apply_frame(white, now_tick=1.0)
        self.assertEqual(len(sent), 1)

        sink.apply_frame(list(white), now_tick=2.0)
        self.assertEqual(len(sent), 1)

        sink.apply_frame(list(white), now_tick=4.1)
        self.assertEqual(len(sent), 2)

        sink.on_wake()
        sink._fd = 999
        sink.apply_frame(white, now_tick=4.2)
        self.assertEqual(len(sent), 3)

    def test_sticky_local_slots_and_cloud_buckets(self):
        sink, _ = self._make_sink()
        records = [
            {"id": "c1", "state": "running", "ts": 100.0, "model": "Gemini 4 Neon", "active_tools": {}},
            {"id": "c2", "state": "waiting", "ts": 99.0, "model": "Argon", "active_tools": {}},
        ]
        frame = sink.build_frame(
            records,
            now_unix=100.0,
            local_items={"slot-a": "ollama_fast", "slot-b": "ollama_heavy"},
            local_reachable=True,
        )
        self.assertEqual(frame[FAKE_KEY_MAP["num+"]], KB_STATE_COLORS["running"])
        self.assertEqual(frame[FAKE_KEY_MAP["num0"]], KB_STATE_COLORS["waiting"])
        self.assertEqual(frame[FAKE_KEY_MAP["num1"]], KB_STATE_COLORS["ollama_fast"])
        self.assertEqual(frame[FAKE_KEY_MAP["num2"]], KB_STATE_COLORS["ollama_heavy"])

        frame2 = sink.build_frame(
            [],
            now_unix=101.0,
            local_items={"slot-b": "ollama_heavy"},
            local_reachable=True,
        )
        self.assertEqual(frame2[FAKE_KEY_MAP["num1"]], (255, 255, 255))
        self.assertEqual(frame2[FAKE_KEY_MAP["num2"]], KB_STATE_COLORS["ollama_heavy"])


if __name__ == "__main__":
    unittest.main()
