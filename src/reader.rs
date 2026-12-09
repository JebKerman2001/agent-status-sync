use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::Serialize;

use crate::hooks::{default_status_dir, ConvStatusFile, ToolInfo};

#[derive(Debug, Clone, Serialize)]
pub struct ConvRecord {
    pub id: String,
    pub state: String,
    pub ts: f64,
    pub model: String,
    pub active_tools: BTreeMap<String, ToolInfo>,
}

pub struct AgentStatusReader {
    status_dir: PathBuf,
    cache: HashMap<PathBuf, (Option<SystemTime>, u64, ConvRecord)>,
}

impl AgentStatusReader {
    pub fn new(status_dir: Option<&Path>) -> Self {
        Self {
            status_dir: status_dir.map(PathBuf::from).unwrap_or_else(default_status_dir),
            cache: HashMap::new(),
        }
    }

    pub fn read_records(&mut self) -> Vec<ConvRecord> {
        let mut records = Vec::new();
        if !self.status_dir.is_dir() {
            self.cache.clear();
            return records;
        }

        let mut seen = HashSet::new();
        if let Ok(entries) = fs::read_dir(&self.status_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let is_json = path.extension().and_then(|s| s.to_str()) == Some("json");
                if !is_json || !path.is_file() {
                    continue;
                }
                seen.insert(path.clone());
                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                let mtime = meta.modified().ok();
                let len = meta.len();
                if let Some((c_mtime, c_len, cached)) = self.cache.get(&path) {
                    if *c_mtime == mtime && *c_len == len {
                        records.push(cached.clone());
                        continue;
                    }
                }
                if let Ok(text) = fs::read_to_string(&path) {
                    if let Ok(parsed) = serde_json::from_str::<ConvStatusFile>(&text) {
                        if !parsed.state.is_empty() {
                            let id = path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("default")
                                .to_string();
                            let rec = ConvRecord {
                                id,
                                state: parsed.state,
                                ts: parsed.ts,
                                model: parsed.model,
                                active_tools: parsed.active_tools,
                            };
                            self.cache.insert(path, (mtime, len, rec.clone()));
                            records.push(rec);
                        }
                    }
                }
            }
        }

        self.cache.retain(|p, _| seen.contains(p));
        records
    }
}
