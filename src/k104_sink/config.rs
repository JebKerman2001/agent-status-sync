use thunderobot_k104_rgb::Rgb;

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

pub(super) fn classify_cloud_bucket(model_name: &str) -> &'static str {
    let m = model_name.to_ascii_lowercase();
    if m.contains("argon") || m.contains("carbon") {
        return "argon_carbon";
    }
    if m.contains("neon") || m.contains("pro") || m.contains("orchestrator") {
        return "neon";
    }
    if m.contains("helium") {
        return "helium";
    }
    "hydrogen"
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
    pub helium_keys: Vec<String>,
    pub hydrogen_keys: Vec<String>,
    pub local_keys: Vec<String>,
    pub local_util_keys: Vec<String>,
}

impl Default for K104StatusConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            base_color: (255, 255, 255),
            refresh_interval_sec: 3.0,
            neon_keys: vec!["num+".into(), "numenter".into()],
            argon_carbon_keys: vec!["num0".into()],
            helium_keys: vec!["numlock".into(), "num/".into(), "num*".into()],
            hydrogen_keys: vec!["num-".into()],
            local_keys: vec![
                "num7".into(), "num8".into(), "num9".into(), "num4".into(), "num5".into(),
                "num6".into(), "num1".into(), "num2".into(), "num3".into(),
            ],
            local_util_keys: vec!["num.".into()],
        }
    }
}
