use std::collections::{BTreeMap, HashSet};
use std::fs::{File, OpenOptions};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use thunderobot_k104_rgb::{find_device, key_slot, send_frame, Rgb};

use crate::hooks::is_ollama_state;
use crate::reader::ConvRecord;

pub fn state_priority(state: &str) -> u8 {
    match state {
        "error" => 8,
        "waiting" => 7,
        "ollama_heavy" => 6,
        "ollama_fast" => 5,
        "ollama_util" => 4,
        "ollama_ram" => 3,
        "running" => 2,
        "done" => 1,
        _ => 0,
    }
}

pub fn kb_state_color(state: &str) -> Option<Rgb> {
    match state {
        "running" => Some((0, 190, 255)),
        "waiting" => Some((255, 165, 0)),
        "error" | "local_error" => Some((255, 0, 0)),
        "done" | "local_done" => Some((0, 255, 60)),
        "ollama_ram" => Some((0, 255, 220)),
        "ollama_util" => Some((255, 230, 0)),
        "ollama_fast" => Some((180, 0, 255)),
        "ollama_heavy" => Some((255, 0, 220)),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct AgentsConfig {
    pub enabled: bool,
    pub waiting_debounce_ms: u64,
    pub notification_timeout_sec: u64,
    pub stale_agent_timeout_sec: u64,
    pub local_stale_timeout_sec: u64,
}

impl Default for AgentsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            waiting_debounce_ms: 700,
            notification_timeout_sec: 15,
            stale_agent_timeout_sec: 45,
            local_stale_timeout_sec: 390,
        }
    }
}

#[derive(Debug, Clone)]
pub struct K104StatusConfig {
    pub enabled: bool,
    pub base_color: Rgb,
    pub refresh_interval_sec: f64,
    pub neon_keys: Vec<String>,
    pub argon_carbon_keys: Vec<String>,
    pub hydrogen_keys: Vec<String>,
    pub local_keys: Vec<String>,
}

impl Default for K104StatusConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            base_color: (255, 255, 255),
            refresh_interval_sec: 3.0,
            neon_keys: vec!["num+".into(), "numenter".into()],
            argon_carbon_keys: vec!["num0".into()],
            hydrogen_keys: vec!["numlock".into(), "num/".into(), "num*".into(), "num-".into()],
            local_keys: vec![
                "num1".into(), "num2".into(), "num3".into(), "num4".into(), "num5".into(),
                "num6".into(), "num7".into(), "num8".into(), "num9".into(), "num.".into(),
            ],
        }
    }
}

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub struct K104StatusSink {
    kb_cfg: K104StatusConfig,
    agents_cfg: AgentsConfig,
    file: Option<File>,
    last_frame: Option<[Rgb; 126]>,
    last_sent_tick: Option<Instant>,
    next_retry_tick: Option<Instant>,
    base_frame: [Rgb; 126],
    neon_slots: Vec<usize>,
    argon_carbon_slots: Vec<usize>,
    hydrogen_slots: Vec<usize>,
    local_slots: Vec<usize>,
    local_slot_owner: Vec<Option<String>>,
}

impl K104StatusSink {
    pub fn new(kb_cfg: K104StatusConfig, agents_cfg: AgentsConfig) -> Self {
        let mut sink = Self {
            kb_cfg,
            agents_cfg,
            file: None,
            last_frame: None,
            last_sent_tick: None,
            next_retry_tick: None,
            base_frame: [(255, 255, 255); 126],
            neon_slots: Vec::new(),
            argon_carbon_slots: Vec::new(),
            hydrogen_slots: Vec::new(),
            local_slots: Vec::new(),
            local_slot_owner: Vec::new(),
        };
        sink.rebuild_slot_maps();
        sink
    }

    fn rebuild_slot_maps(&mut self) {
        self.base_frame = [self.kb_cfg.base_color; 126];
        self.neon_slots = self.kb_cfg.neon_keys.iter().filter_map(|k| key_slot(k)).collect();
        self.argon_carbon_slots = self
            .kb_cfg
            .argon_carbon_keys
            .iter()
            .filter_map(|k| key_slot(k))
            .collect();
        self.hydrogen_slots = self
            .kb_cfg
            .hydrogen_keys
            .iter()
            .filter_map(|k| key_slot(k))
            .collect();
        self.local_slots = self.kb_cfg.local_keys.iter().filter_map(|k| key_slot(k)).collect();
        if self.local_slot_owner.len() != self.local_slots.len() {
            self.local_slot_owner = vec![None; self.local_slots.len()];
        }
    }

    pub fn update_config(&mut self, kb_cfg: K104StatusConfig, agents_cfg: AgentsConfig) {
        self.kb_cfg = kb_cfg;
        self.agents_cfg = agents_cfg;
        self.rebuild_slot_maps();
        self.last_frame = None;
        self.last_sent_tick = None;
    }

    fn classify_cloud_bucket(model_name: &str) -> &'static str {
        let m = model_name.to_ascii_lowercase();
        if m.contains("argon") || m.contains("carbon") {
            return "argon_carbon";
        }
        if m.contains("neon") || m.contains("pro") || m.contains("orchestrator") {
            return "neon";
        }
        if m.contains("helium") || m.contains("hydrogen") || m.contains("flash") {
            return "hydrogen";
        }
        "hydrogen"
    }

    pub fn build_frame(
        &mut self,
        conv_records: &[ConvRecord],
        now_unix_sec: Option<f64>,
        local_items: &BTreeMap<String, String>,
        local_reachable: bool,
    ) -> [Rgb; 126] {
        let now = now_unix_sec.unwrap_or_else(now_unix);
        let mut neon_states: Vec<(String, &'static str)> = Vec::new();
        let mut argon_carbon_states: Vec<(String, &'static str)> = Vec::new();
        let mut hydrogen_states: Vec<(String, &'static str)> = Vec::new();
        let mut items = local_items.clone();

        let wait_debounce_s = self.agents_cfg.waiting_debounce_ms as f64 / 1000.0;
        let notif_timeout = self.agents_cfg.notification_timeout_sec as f64;
        let stale_timeout = self.agents_cfg.stale_agent_timeout_sec as f64;
        let local_stale_timeout = self.agents_cfg.local_stale_timeout_sec as f64;

        for rec in conv_records {
            let top_age = (now - rec.ts).abs();
            let mut has_waiting_debounced = false;
            let mut has_active_tool = false;
            let mut has_local_tool = false;

            for (tid, info) in &rec.active_tools {
                let t_age = (now - info.ts).abs();
                if is_ollama_state(&info.state) && t_age <= local_stale_timeout {
                    has_local_tool = true;
                    if !local_reachable {
                        items.insert(format!("hook:{}:{}", rec.id, tid), info.state.clone());
                    }
                } else if info.state == "local_error" && t_age <= notif_timeout {
                    items.insert(format!("hook:{}:{}", rec.id, tid), info.state.clone());
                } else if info.state == "local_done" && t_age <= notif_timeout {
                    if !local_reachable {
                        items.insert(format!("hook:{}:{}", rec.id, tid), info.state.clone());
                    }
                } else if info.state == "waiting" && t_age <= stale_timeout {
                    if t_age >= wait_debounce_s {
                        has_waiting_debounced = true;
                    } else {
                        has_active_tool = true;
                    }
                }
            }

            let cloud_state: Option<&'static str> = if rec.state == "error" && top_age <= notif_timeout {
                Some("error")
            } else if has_waiting_debounced {
                Some("waiting")
            } else if rec.state == "waiting" && top_age <= stale_timeout {
                if top_age >= wait_debounce_s {
                    Some("waiting")
                } else {
                    Some("running")
                }
            } else if has_active_tool
                || has_local_tool
                || (rec.state == "running" && top_age <= stale_timeout)
            {
                Some("running")
            } else if rec.state == "done" && top_age <= notif_timeout {
                Some("done")
            } else {
                None
            };

            if let Some(st) = cloud_state {
                match Self::classify_cloud_bucket(&rec.model) {
                    "neon" => neon_states.push((rec.id.clone(), st)),
                    "argon_carbon" => argon_carbon_states.push((rec.id.clone(), st)),
                    _ => hydrogen_states.push((rec.id.clone(), st)),
                }
            }
        }

        for owner in &mut self.local_slot_owner {
            if let Some(id) = owner.as_ref() {
                if !items.contains_key(id) {
                    *owner = None;
                }
            }
        }

        let mut assigned: HashSet<String> = self
            .local_slot_owner
            .iter()
            .filter_map(|o| o.clone())
            .collect();
        for item_id in items.keys() {
            if assigned.contains(item_id) {
                continue;
            }
            for slot in &mut self.local_slot_owner {
                if slot.is_none() {
                    *slot = Some(item_id.clone());
                    assigned.insert(item_id.clone());
                    break;
                }
            }
        }

        if neon_states.is_empty()
            && argon_carbon_states.is_empty()
            && hydrogen_states.is_empty()
            && items.is_empty()
        {
            return self.base_frame;
        }

        let mut frame = self.base_frame;
        if neon_states.len() > 1 {
            neon_states.sort_by(|a, b| a.0.cmp(&b.0));
        }
        if argon_carbon_states.len() > 1 {
            argon_carbon_states.sort_by(|a, b| {
                state_priority(b.1)
                    .cmp(&state_priority(a.1))
                    .then_with(|| a.0.cmp(&b.0))
            });
        }
        if hydrogen_states.len() > 1 {
            hydrogen_states.sort_by(|a, b| a.0.cmp(&b.0));
        }

        for (&idx, (_, st)) in self.neon_slots.iter().zip(neon_states.iter()) {
            if let Some(c) = kb_state_color(st) {
                frame[idx] = c;
            }
        }
        for (&idx, (_, st)) in self.argon_carbon_slots.iter().zip(argon_carbon_states.iter()) {
            if let Some(c) = kb_state_color(st) {
                frame[idx] = c;
            }
        }
        for (&idx, (_, st)) in self.hydrogen_slots.iter().zip(hydrogen_states.iter()) {
            if let Some(c) = kb_state_color(st) {
                frame[idx] = c;
            }
        }
        for (&idx, owner) in self.local_slots.iter().zip(self.local_slot_owner.iter()) {
            if let Some(id) = owner.as_ref() {
                if let Some(st) = items.get(id) {
                    if let Some(c) = kb_state_color(st) {
                        frame[idx] = c;
                    }
                }
            }
        }

        frame
    }

    pub fn should_send(&self, frame: &[Rgb; 126], now: Instant) -> bool {
        let unchanged = self.last_frame.as_ref() == Some(frame);
        if !unchanged {
            return true;
        }
        match self.last_sent_tick {
            Some(last) => {
                now.saturating_duration_since(last).as_secs_f64() >= self.kb_cfg.refresh_interval_sec
            }
            None => true,
        }
    }

    pub fn apply_frame_with<F>(&mut self, frame: [Rgb; 126], now: Instant, mut sender: F)
    where
        F: FnMut(&[Rgb; 126]) -> std::io::Result<()>,
    {
        if !self.should_send(&frame, now) {
            return;
        }
        if sender(&frame).is_ok() {
            self.last_frame = Some(frame);
            self.last_sent_tick = Some(now);
        } else {
            self.last_frame = None;
            self.last_sent_tick = None;
        }
    }

    pub fn apply_frame(&mut self, frame: [Rgb; 126], now: Instant) {
        if !self.should_send(&frame, now) {
            return;
        }
        if self.file.is_none() {
            if let Some(retry) = self.next_retry_tick {
                if now < retry {
                    return;
                }
            }
            match find_device().and_then(|p| OpenOptions::new().read(true).write(true).open(p)) {
                Ok(f) => self.file = Some(f),
                Err(_) => {
                    self.next_retry_tick = Some(now + std::time::Duration::from_secs(5));
                    return;
                }
            }
        }
        if let Some(ref f) = self.file {
            if send_frame(f, &frame).is_ok() {
                self.last_frame = Some(frame);
                self.last_sent_tick = Some(now);
            } else {
                self.file = None;
                self.last_frame = None;
                self.last_sent_tick = None;
                self.next_retry_tick = Some(now + std::time::Duration::from_secs(5));
            }
        }
    }

    pub fn update(
        &mut self,
        conv_records: &[ConvRecord],
        local_items: &BTreeMap<String, String>,
        local_reachable: bool,
        active: bool,
    ) {
        let frame = if active {
            self.build_frame(conv_records, None, local_items, local_reachable)
        } else {
            self.base_frame
        };
        self.apply_frame(frame, Instant::now());
    }

    pub fn turn_off(&mut self) {
        self.last_frame = None;
        self.last_sent_tick = None;
        self.next_retry_tick = None;
        self.apply_frame([(0, 0, 0); 126], Instant::now());
        self.file = None;
        self.last_frame = None;
        self.last_sent_tick = None;
    }

    pub fn on_wake(&mut self) {
        self.file = None;
        self.last_frame = None;
        self.last_sent_tick = None;
        self.next_retry_tick = None;
    }

    pub fn close(&mut self) {
        self.turn_off();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn periodic_refresh_and_on_wake() {
        let mut sink = K104StatusSink::new(K104StatusConfig::default(), AgentsConfig::default());
        let white = [(255, 255, 255); 126];
        let t0 = Instant::now();
        let mut count = 0usize;

        sink.apply_frame_with(white, t0, |_| {
            count += 1;
            Ok(())
        });
        assert_eq!(count, 1);

        sink.apply_frame_with(white, t0 + Duration::from_secs(1), |_| {
            count += 1;
            Ok(())
        });
        assert_eq!(count, 1);

        sink.apply_frame_with(white, t0 + Duration::from_millis(3100), |_| {
            count += 1;
            Ok(())
        });
        assert_eq!(count, 2);

        sink.on_wake();
        sink.apply_frame_with(white, t0 + Duration::from_millis(3200), |_| {
            count += 1;
            Ok(())
        });
        assert_eq!(count, 3);
    }

    #[test]
    fn sticky_local_slots_and_cloud_buckets() {
        let mut sink = K104StatusSink::new(K104StatusConfig::default(), AgentsConfig::default());
        let records = vec![
            ConvRecord {
                id: "c1".into(),
                state: "running".into(),
                ts: 100.0,
                model: "Gemini 4 Neon".into(),
                active_tools: BTreeMap::new(),
            },
            ConvRecord {
                id: "c2".into(),
                state: "waiting".into(),
                ts: 99.0,
                model: "Argon".into(),
                active_tools: BTreeMap::new(),
            },
        ];
        let mut local = BTreeMap::new();
        local.insert("slot-a".into(), "ollama_fast".into());
        local.insert("slot-b".into(), "ollama_heavy".into());

        let frame = sink.build_frame(&records, Some(100.0), &local, true);
        assert_eq!(frame[key_slot("num+").unwrap()], kb_state_color("running").unwrap());
        assert_eq!(frame[key_slot("num0").unwrap()], kb_state_color("waiting").unwrap());
        assert_eq!(frame[key_slot("num1").unwrap()], kb_state_color("ollama_fast").unwrap());
        assert_eq!(frame[key_slot("num2").unwrap()], kb_state_color("ollama_heavy").unwrap());

        local.remove("slot-a");
        let frame2 = sink.build_frame(&[], Some(101.0), &local, true);
        assert_eq!(frame2[key_slot("num1").unwrap()], (255, 255, 255));
        assert_eq!(frame2[key_slot("num2").unwrap()], kb_state_color("ollama_heavy").unwrap());
    }

    #[test]
    fn gemini_model_buckets_and_ollama_util_color() {
        assert_eq!(K104StatusSink::classify_cloud_bucket("gemini-helium-medium"), "hydrogen");
        assert_eq!(K104StatusSink::classify_cloud_bucket("Gemini Helium (High)"), "hydrogen");
        assert_eq!(K104StatusSink::classify_cloud_bucket("gemini-4-hydrogen-high"), "hydrogen");
        assert_eq!(K104StatusSink::classify_cloud_bucket("gemini-4-neon-xhigh"), "neon");
        assert_eq!(K104StatusSink::classify_cloud_bucket("Orchestrator (Neon)"), "neon");
        assert_eq!(K104StatusSink::classify_cloud_bucket("gemini-4-carbon-high"), "argon_carbon");
        assert_eq!(K104StatusSink::classify_cloud_bucket("Orchestrator (Carbon)"), "argon_carbon");

        let mut sink = K104StatusSink::new(K104StatusConfig::default(), AgentsConfig::default());
        let records = vec![ConvRecord {
            id: "h1".into(),
            state: "running".into(),
            ts: 200.0,
            model: "gemini-helium-medium".into(),
            active_tools: BTreeMap::new(),
        }];
        let mut local = BTreeMap::new();
        local.insert("embed-slot".into(), "ollama_util".into());

        let frame = sink.build_frame(&records, Some(200.0), &local, true);
        assert_eq!(frame[key_slot("numlock").unwrap()], kb_state_color("running").unwrap());
        assert_eq!(frame[key_slot("num1").unwrap()], (255, 230, 0));
    }
}
