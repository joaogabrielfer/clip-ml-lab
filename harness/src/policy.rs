use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Declarative, hot-reloadable harness policy (`models/lume_policy.json`).
/// Inspired by Autolith's live policy layer: updated by `self-improve` / `Talhe 1.1`
/// and reloaded dynamically by the Rust control plane on every call.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LumePolicy {
    pub policy_version: String,
    pub daily_clip_ceiling: usize,
    pub min_ge60_share: f64,
    pub block_tier_c_before_render: bool,
    pub tier_a_min_pct: f64,
    pub tier_b_min_pct: f64,
    pub duel_tie_gap_pct: f64,
    pub auto_archive_on_pass: bool,
    pub worker_port: u16,
    pub worker_idle_timeout_sec: u64,
    pub default_mine_top: usize,
}

impl Default for LumePolicy {
    fn default() -> Self {
        Self {
            policy_version: "lume-policy-2.0".to_string(),
            daily_clip_ceiling: 9,
            min_ge60_share: 0.40,
            block_tier_c_before_render: true,
            tier_a_min_pct: 70.0,
            tier_b_min_pct: 40.0,
            duel_tie_gap_pct: 5.0,
            auto_archive_on_pass: true,
            worker_port: 8766,
            worker_idle_timeout_sec: 1200,
            default_mine_top: 3,
        }
    }
}

impl LumePolicy {
    pub fn load(root: &Path) -> Self {
        let path = root.join("models").join("lume_policy.json");
        match fs::read_to_string(&path) {
            Ok(raw) => serde_json::from_str::<Self>(&raw).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }
}

/// Private local configuration read from gitignored `.env` (never serialized into tracked files).
#[derive(Debug, Clone, Default)]
pub struct LocalEnv {
    vars: HashMap<String, String>,
}

impl LocalEnv {
    pub fn load(root: &Path) -> Self {
        let mut vars = HashMap::new();
        let path = root.join(".env");
        if let Ok(raw) = fs::read_to_string(path) {
            for line in raw.lines() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = t.split_once('=') {
                    let key = k.trim().to_string();
                    let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
                    vars.insert(key, val);
                }
            }
        }
        Self { vars }
    }

    pub fn get(&self, key: &str) -> Option<String> {
        if let Ok(v) = std::env::var(key)
            && !v.trim().is_empty()
        {
            return Some(v);
        }
        self.vars.get(key).filter(|v| !v.trim().is_empty()).cloned()
    }

    pub fn media_archive_dir(&self) -> Option<PathBuf> {
        self.get("CLIP_ML_MEDIA_ARCHIVE_DIR").map(PathBuf::from)
    }
}
