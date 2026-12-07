"""Optional Thunderobot K104 per-key numpad indicator sink for agent status."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

from .hooks import OLLAMA_STATES

log = logging.getLogger(__name__)

RGB = tuple[int, int, int]

STATE_PRIORITY = {
    "error": 7,
    "waiting": 6,
    "ollama_heavy": 5,
    "ollama_fast": 4,
    "ollama_ram": 3,
    "running": 2,
    "done": 1,
    "idle": 0,
}

KB_STATE_COLORS: dict[str, RGB] = {
    "running": (0, 190, 255),
    "waiting": (255, 165, 0),
    "error": (255, 0, 0),
    "done": (0, 255, 60),
    "ollama_ram": (0, 255, 220),
    "ollama_fast": (180, 0, 255),
    "ollama_heavy": (255, 0, 220),
    "local_done": (0, 255, 60),
    "local_error": (255, 0, 0),
}


@dataclass(slots=True)
class AgentsConfig:
    enabled: bool = True
    waiting_debounce_ms: int = 700
    notification_timeout_sec: int = 15
    stale_agent_timeout_sec: int = 45
    local_stale_timeout_sec: int = 390


@dataclass(slots=True)
class K104StatusConfig:
    enabled: bool = True
    base_color: RGB = (255, 255, 255)
    refresh_interval_sec: float = 3.0
    neon_keys: tuple[str, ...] = ("num+", "numenter")
    argon_carbon_keys: tuple[str, ...] = ("num0",)
    hydrogen_keys: tuple[str, ...] = ("numlock", "num/", "num*", "num-")
    local_keys: tuple[str, ...] = (
        "num1", "num2", "num3", "num4", "num5",
        "num6", "num7", "num8", "num9", "num.",
    )


class K104StatusSink:
    """Drives per-key numpad agent indicators on Thunderobot K104 via k104_rgb."""

    name = "k104_keyboard"

    def __init__(
        self,
        kb_cfg: K104StatusConfig | None = None,
        agents_cfg: AgentsConfig | None = None,
        driver=None,
    ):
        self._kb_cfg = kb_cfg or K104StatusConfig()
        self._agents_cfg = agents_cfg or AgentsConfig()
        if driver is None:
            import k104_rgb  # optional dependency

            self._driver = k104_rgb
        else:
            self._driver = driver
        self._fd: int | None = None
        self._last_frame: list[RGB] | None = None
        self._last_sent_tick = 0.0
        self._next_retry_tick = 0.0
        self.available = True
        self._local_slot_owner: list[str | None] = []
        self._rebuild_slot_maps()

    def _rebuild_slot_maps(self) -> None:
        km = self._driver.KEY_MAP
        self._base_frame: list[RGB] = [self._kb_cfg.base_color] * 126
        self._neon_slots = tuple(km[k] for k in self._kb_cfg.neon_keys if k in km)
        self._argon_carbon_slots = tuple(km[k] for k in self._kb_cfg.argon_carbon_keys if k in km)
        self._hydrogen_slots = tuple(km[k] for k in self._kb_cfg.hydrogen_keys if k in km)
        self._local_slots = tuple(km[k] for k in self._kb_cfg.local_keys if k in km)
        if len(self._local_slot_owner) != len(self._local_slots):
            self._local_slot_owner = [None] * len(self._local_slots)

    def update_config(self, kb_cfg: K104StatusConfig, agents_cfg: AgentsConfig) -> None:
        self._kb_cfg = kb_cfg
        self._agents_cfg = agents_cfg
        self._rebuild_slot_maps()
        self._last_frame = None
        self._last_sent_tick = 0.0

    @staticmethod
    def _classify_cloud_bucket(model_name: str) -> str:
        m = (model_name or "").lower()
        if "argon" in m or "carbon" in m:
            return "argon_carbon"
        if any(tok in m for tok in ("neon", "pro", "orchestrator")):
            return "neon"
        return "hydrogen"

    def build_frame(
        self,
        conv_records: list[dict],
        now_unix: float | None = None,
        local_items: dict[str, str] | None = None,
        local_reachable: bool = False,
    ) -> list[RGB]:
        """Build 126-slot RGB frame with base color and sticky per-agent numpad keys."""
        now = time.time() if now_unix is None else now_unix

        neon_states: list[tuple[str, str]] = []
        argon_carbon_states: list[tuple[str, str]] = []
        hydrogen_states: list[tuple[str, str]] = []
        items: dict[str, str] = dict(local_items) if local_items else {}

        wait_debounce_s = self._agents_cfg.waiting_debounce_ms / 1000.0
        notif_timeout = self._agents_cfg.notification_timeout_sec
        stale_timeout = self._agents_cfg.stale_agent_timeout_sec
        local_stale_timeout = self._agents_cfg.local_stale_timeout_sec

        for rec in conv_records:
            conv_id = str(rec.get("id") or "")
            top_state = rec.get("state", "")
            top_ts = float(rec.get("ts", 0))
            top_age = abs(now - top_ts)
            active_tools = rec.get("active_tools")
            if not isinstance(active_tools, dict):
                active_tools = {}

            has_waiting_debounced = False
            has_active_tool = False
            has_local_tool = False

            for tid, info in active_tools.items():
                if not isinstance(info, dict):
                    continue
                t_st = info.get("state", "")
                t_ts = float(info.get("ts", 0))
                t_age = abs(now - t_ts)
                if t_st in OLLAMA_STATES and t_age <= local_stale_timeout:
                    has_local_tool = True
                    if not local_reachable:
                        items[f"hook:{conv_id}:{tid}"] = t_st
                elif t_st == "local_error" and t_age <= notif_timeout:
                    items[f"hook:{conv_id}:{tid}"] = t_st
                elif t_st == "local_done" and t_age <= notif_timeout:
                    if not local_reachable:
                        items[f"hook:{conv_id}:{tid}"] = t_st
                elif t_st == "waiting" and t_age <= stale_timeout:
                    if t_age >= wait_debounce_s:
                        has_waiting_debounced = True
                    else:
                        has_active_tool = True

            cloud_state: str | None = None
            if top_state == "error" and top_age <= notif_timeout:
                cloud_state = "error"
            elif has_waiting_debounced:
                cloud_state = "waiting"
            elif top_state == "waiting" and top_age <= stale_timeout:
                cloud_state = "waiting" if top_age >= wait_debounce_s else "running"
            elif (
                has_active_tool
                or has_local_tool
                or (top_state == "running" and top_age <= stale_timeout)
            ):
                cloud_state = "running"
            elif top_state == "done" and top_age <= notif_timeout:
                cloud_state = "done"

            if cloud_state:
                bucket = self._classify_cloud_bucket(str(rec.get("model") or ""))
                if bucket == "neon":
                    neon_states.append((conv_id, cloud_state))
                elif bucket == "argon_carbon":
                    argon_carbon_states.append((conv_id, cloud_state))
                else:
                    hydrogen_states.append((conv_id, cloud_state))

        for i, owner in enumerate(self._local_slot_owner):
            if owner is not None and owner not in items:
                self._local_slot_owner[i] = None

        assigned = {owner for owner in self._local_slot_owner if owner is not None}
        for item_id in sorted(items):
            if item_id in assigned:
                continue
            for i, owner in enumerate(self._local_slot_owner):
                if owner is None:
                    self._local_slot_owner[i] = item_id
                    assigned.add(item_id)
                    break

        if not (neon_states or argon_carbon_states or hydrogen_states or items):
            return self._base_frame

        frame = self._base_frame.copy()

        if len(neon_states) > 1:
            neon_states.sort(key=lambda item: item[0])
        if len(argon_carbon_states) > 1:
            argon_carbon_states.sort(key=lambda item: (-STATE_PRIORITY.get(item[1], 0), item[0]))
        if len(hydrogen_states) > 1:
            hydrogen_states.sort(key=lambda item: item[0])

        for idx, (_, st) in zip(self._neon_slots, neon_states):
            color = KB_STATE_COLORS.get(st)
            if color is not None:
                frame[idx] = color

        for idx, (_, st) in zip(self._argon_carbon_slots, argon_carbon_states):
            color = KB_STATE_COLORS.get(st)
            if color is not None:
                frame[idx] = color

        for idx, (_, st) in zip(self._hydrogen_slots, hydrogen_states):
            color = KB_STATE_COLORS.get(st)
            if color is not None:
                frame[idx] = color

        for idx, owner in zip(self._local_slots, self._local_slot_owner):
            if owner is not None:
                color = KB_STATE_COLORS.get(items.get(owner, ""))
                if color is not None:
                    frame[idx] = color

        return frame

    def _close_fd(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def apply_frame(self, frame: list[RGB], now_tick: float | None = None) -> None:
        if not self.available:
            return
        tick = time.monotonic() if now_tick is None else now_tick
        unchanged = frame is self._last_frame or frame == self._last_frame
        if unchanged and (tick - self._last_sent_tick) < self._kb_cfg.refresh_interval_sec:
            return
        if self._fd is None:
            if tick < self._next_retry_tick:
                return
            try:
                device = self._driver.find_device()
                self._fd = os.open(device, os.O_RDWR)
            except (FileNotFoundError, OSError) as exc:
                log.debug("K104 hidraw open failed: %s", exc)
                self._next_retry_tick = tick + 5.0
                return
        try:
            self._driver.send_frame(self._fd, frame)
            self._last_frame = frame
            self._last_sent_tick = tick
        except OSError as exc:
            log.debug("K104 send_frame failed: %s", exc)
            self._close_fd()
            self._last_frame = None
            self._last_sent_tick = 0.0
            self._next_retry_tick = tick + 5.0

    def update(
        self,
        conv_records: list[dict],
        local_items: dict[str, str] | None = None,
        local_reachable: bool = False,
        active: bool = True,
    ) -> None:
        if active:
            frame = self.build_frame(
                conv_records,
                local_items=local_items,
                local_reachable=local_reachable,
            )
        else:
            frame = self._base_frame
        self.apply_frame(frame)

    def turn_off(self) -> None:
        if self.available:
            self._last_frame = None
            self._last_sent_tick = 0.0
            self._next_retry_tick = 0.0
            self.apply_frame([(0, 0, 0)] * 126)
        self._close_fd()
        self._last_frame = None
        self._last_sent_tick = 0.0

    def on_wake(self) -> None:
        self._close_fd()
        self._last_frame = None
        self._last_sent_tick = 0.0
        self._next_retry_tick = 0.0

    def close(self) -> None:
        self.turn_off()
