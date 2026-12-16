use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{LumeError, Result};
use crate::policy::LumePolicy;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Registry {
    pub family: String,
    pub updated_at_utc: String,
    pub models: Vec<ModelEntry>,
    #[serde(default)]
    pub planned_versions: Vec<PlannedVersion>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub display_name: String,
    pub id: String,
    pub archetype: String,
    pub version: String,
    pub status: String,
    #[serde(default)]
    pub cli: Option<String>,
    #[serde(default)]
    pub artifact: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedVersion {
    pub display_name: String,
    pub id: String,
    pub target_window: String,
    pub upgrade: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaderboardSummary {
    pub benchmark_version: String,
    pub generated_at_utc: String,
    pub active_champion: String,
    pub promotion_gates: PromotionGates,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromotionGates {
    pub all_passed: bool,
    #[serde(default)]
    pub gates: std::collections::BTreeMap<String, bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BateiaScore {
    pub engine: String,
    pub model_version: String,
    pub viral_score_0_100: f64,
    pub tier: String,
    pub raw_score: f64,
    pub duration_sec: f64,
    pub latency_us: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FarolRequest {
    pub clip_id: String,
    pub channel_id: String,
    pub title: String,
    pub transcript: String,
    pub duration_sec: f64,
    pub lang: String,
    pub log_prediction: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FarolScore {
    pub clip_id: String,
    #[serde(default)]
    pub channel_id: Option<String>,
    #[serde(default)]
    pub scoring_profile: Option<String>,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub duration_sec: f64,
    pub model_version: String,
    pub viral_score_0_100: f64,
    pub tier: String,
    pub raw_score: f64,
    #[serde(default)]
    pub comment_spark_proxy: Option<f64>,
    #[serde(default)]
    pub hook_body_tension: Option<f64>,
    #[serde(default)]
    pub studio_fyp_z: Option<f64>,
    #[serde(default)]
    pub predicted_save_z: Option<f64>,
    #[serde(default)]
    pub predicted_retention_z: Option<f64>,
    #[serde(default)]
    pub br_generalist_z: Option<f64>,
    #[serde(default)]
    pub p_breakout_3k: Option<f64>,
    #[serde(default)]
    pub p_top10_750: Option<f64>,
    #[serde(default)]
    pub via_warm_worker: Option<bool>,
    #[serde(default)]
    pub latency_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerHealth {
    pub ok: bool,
    pub model_version: String,
    pub requests_served: u64,
    pub uptime_sec: f64,
}

#[derive(Debug, Deserialize)]
struct BateiaArtifact {
    model_version: String,
    featurizer: BateiaFeaturizer,
    weights: Vec<f64>,
    calibration: BateiaCalibration,
}

#[derive(Debug, Deserialize)]
struct BateiaFeaturizer {
    feature_names: Vec<String>,
    medians: Vec<f64>,
    means: Vec<f64>,
    stds: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct BateiaCalibration {
    oof_sorted_scores: Vec<f64>,
    tier_a_min_raw: f64,
    tier_b_min_raw: f64,
}

/// Native Rust Lume Bateia inference engine (~47 microseconds per clip, zero Python startup).
pub struct BateiaEngine {
    artifact: BateiaArtifact,
}

impl BateiaEngine {
    pub fn load(root: &Path) -> Result<Self> {
        let path = root.join("models").join("ranker_v2.json");
        let raw = fs::read_to_string(&path)?;
        let artifact: BateiaArtifact = serde_json::from_str(&raw)?;
        Ok(Self { artifact })
    }

    pub fn score(&self, title: &str, transcript: &str, duration_sec: f64) -> BateiaScore {
        let t0 = Instant::now();
        let fe = &self.artifact.featurizer;
        let mut raw_score = 0.0_f64;
        for (idx, fname) in fe.feature_names.iter().enumerate() {
            let med = *fe.medians.get(idx).unwrap_or(&0.0);
            let val = native_feature_value(fname, title, transcript, duration_sec).unwrap_or(med);
            let mu = *fe.means.get(idx).unwrap_or(&0.0);
            let sd = *fe.stds.get(idx).unwrap_or(&1.0);
            let z = (val - mu) / if sd.abs() < 1e-8 { 1.0 } else { sd };
            let w = *self.artifact.weights.get(idx).unwrap_or(&0.0);
            raw_score += z * w;
        }
        let oof = &self.artifact.calibration.oof_sorted_scores;
        let pct = if oof.is_empty() {
            50.0
        } else {
            let pos = oof.partition_point(|&v| v <= raw_score);
            ((100.0 * (pos as f64) / (oof.len() as f64)) * 10.0).round() / 10.0
        };
        let tier = if raw_score >= self.artifact.calibration.tier_a_min_raw {
            "A"
        } else if raw_score >= self.artifact.calibration.tier_b_min_raw {
            "B"
        } else {
            "C"
        };
        BateiaScore {
            engine: "rust-native".to_string(),
            model_version: self.artifact.model_version.clone(),
            viral_score_0_100: pct,
            tier: tier.to_string(),
            raw_score: (raw_score * 100_000.0).round() / 100_000.0,
            duration_sec,
            latency_us: t0.elapsed().as_micros(),
        }
    }
}

fn count_phrase_hits(haystack: &str, needles: &[&str]) -> f64 {
    needles.iter().filter(|&&p| haystack.contains(p)).count() as f64
}

fn native_feature_value(name: &str, title: &str, transcript: &str, duration_sec: f64) -> Option<f64> {
    let words: Vec<&str> = transcript.split_whitespace().collect();
    let f5_words = &words[..words.len().min(18)];
    let f5 = f5_words.join(" ");
    let f5_l = f5.to_lowercase();
    let full_l = format!("{} {}", title.to_lowercase(), transcript.to_lowercase());
    let n_words = words.len() as f64;
    let avg_word_len = if words.is_empty() {
        0.0
    } else {
        words
            .iter()
            .map(|w| w.chars().filter(|c| c.is_alphanumeric()).count() as f64)
            .sum::<f64>()
            / n_words
    };
    let has_num_f5 = if f5.chars().any(|c| c.is_ascii_digit()) { 1.0 } else { 0.0 };
    let has_q_f5 = if f5.contains('?') { 1.0 } else { 0.0 };
    let has_money = if full_l.contains("r$")
        || full_l.contains("dólar")
        || full_l.contains("salário")
        || full_l.contains("bilh")
        || full_l.contains("milh")
    {
        1.0
    } else {
        0.0
    };
    let pop_hits = count_phrase_hits(
        &full_l,
        &[
            "fifa", "playstation", "xbox", "netflix", "futebol", "flamengo", "corinthians",
            "iphone", "mc ", "funk", "rap", "novela", "bbb", "anime",
        ],
    );
    let dry_jargon = count_phrase_hits(
        &full_l,
        &[
            "epistemol", "ontol", "hermenêut", "dialétic", "fenomenol", "neoliberal", "hegemoni",
            "paradigma", "metodolog", "infraestrutura", "superestrutura", "burocrac", "institucional",
        ],
    );
    let starts_filler = if ["então", "bom", "olha", "tipo", "assim", "né", "eh", "ah", "cara"]
        .iter()
        .any(|p| f5_l.starts_with(p))
    {
        1.0
    } else {
        0.0
    };
    let opinion_hits = count_phrase_hits(
        &full_l,
        &[
            "eu acho", "eu prefiro", "não tem como", "absurdo", "verdade", "mentira",
            "concordo", "discordo", "pior", "melhor", "errado", "certo",
        ],
    );
    let binary_debate = if full_l.contains(" ou ") && (full_l.contains('?') || opinion_hits > 0.0) {
        1.0
    } else {
        0.0
    };
    let everyday = count_phrase_hits(
        &full_l,
        &[
            "trabalho", "aluguel", "mercado", "ônibus", "salário", "escola", "hospital",
            "fila", "conta", "supermercado", "café", "arroz", "feijão",
        ],
    );
    let spark = pop_hits + opinion_hits + binary_debate * 2.0 + everyday * 0.5;

    match name {
        "duration_sec" => Some(duration_sec),
        "first_5s_word_count" => Some(f5_words.len() as f64),
        "has_number_first_5s" => Some(has_num_f5),
        "has_question_first_5s" => Some(has_q_f5),
        "avg_word_len" => Some(avg_word_len),
        "words_per_sec" => Some(if duration_sec > 0.0 { n_words / duration_sec } else { 0.0 }),
        "has_money_ref" => Some(has_money),
        "pop_culture_hits" => Some(pop_hits),
        "dry_jargon_hits" => Some(dry_jargon),
        "starts_with_filler" => Some(starts_filler),
        "opinion_stance_hits" => Some(opinion_hits),
        "binary_debate_marker" => Some(binary_debate),
        "everyday_anchor_hits" => Some(everyday),
        "comment_spark_proxy" => Some(spark),
        "title_len_chars" => Some(title.chars().count() as f64),
        "has_question_title" => Some(if title.contains('?') { 1.0 } else { 0.0 }),
        "first_5s_char_count" => Some(f5_l.chars().count() as f64),
        _ => None,
    }
}

/// Zero-dependency HTTP/1.1 client for the localhost GPU worker (`127.0.0.1:<port>`).
pub struct WorkerClient {
    port: u16,
}

impl WorkerClient {
    pub fn new(port: u16) -> Self {
        Self { port }
    }

    fn http_request(&self, method: &str, path: &str, body: Option<&str>, timeout_secs: u64) -> Result<(u16, String)> {
        let addr: SocketAddr = ([127, 0, 0, 1], self.port).into();
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
        stream.set_read_timeout(Some(Duration::from_secs(timeout_secs)))?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;

        let payload = body.unwrap_or("");
        let req = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                self.port,
                payload.len()
            )
        } else {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                self.port
            )
        };
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut resp = String::new();
        stream.read_to_string(&mut resp)?;
        let (head, body_part) = resp
            .split_once("\r\n\r\n")
            .ok_or_else(|| LumeError::Compute("Malformed HTTP response from worker".into()))?;
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(500);
        Ok((status, body_part.to_string()))
    }

    pub fn health(&self) -> Option<WorkerHealth> {
        let (status, body) = self.http_request("GET", "/health", None, 2).ok()?;
        if status != 200 {
            return None;
        }
        serde_json::from_str(&body).ok()
    }

    pub fn score(&self, req: &FarolRequest) -> Result<FarolScore> {
        let body = serde_json::to_string(req)?;
        let (status, resp_body) = self.http_request("POST", "/score", Some(&body), 25)?;
        if status != 200 {
            return Err(LumeError::Compute(format!("Worker /score returned HTTP {status}: {resp_body}")));
        }
        Ok(serde_json::from_str(&resp_body)?)
    }

    pub fn shutdown(&self) -> bool {
        matches!(self.http_request("POST", "/shutdown", Some("{}"), 3), Ok((200, _)))
    }

    pub fn ensure_running(&self, root: &Path, idle_timeout_sec: u64) -> Result<WorkerHealth> {
        if let Some(h) = self.health() {
            return Ok(h);
        }
        let py = venv_python(root);
        let script = root.join("scripts").join("lume_worker.py");
        let _ = fs::create_dir_all("/tmp/clip-ml-tmp");
        let log_file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open("/tmp/clip-ml-tmp/lume_worker.log")?;
        let log_err = log_file.try_clone()?;

        Command::new(&py)
            .current_dir(root)
            .arg(&script)
            .arg("--port")
            .arg(self.port.to_string())
            .arg("--idle-timeout")
            .arg(idle_timeout_sec.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err))
            .spawn()?;

        // Wait up to 90s for cold Qwen3-4B load into GPU VRAM
        let deadline = Instant::now() + Duration::from_secs(90);
        while Instant::now() < deadline {
            if let Some(h) = self.health() {
                return Ok(h);
            }
            thread::sleep(Duration::from_millis(1200));
        }
        Err(LumeError::Compute(
            "Timed out waiting for warm GPU worker (/health). Check /tmp/clip-ml-tmp/lume_worker.log".into(),
        ))
    }
}

pub fn venv_python(root: &Path) -> PathBuf {
    let venv = root.join(".venv").join("bin").join("python");
    if venv.exists() {
        venv
    } else {
        PathBuf::from("python3")
    }
}

/// Central typed interface from the Rust Harness to all Lume models.
pub struct ModelHub {
    pub root: PathBuf,
    pub policy: LumePolicy,
}

impl ModelHub {
    pub fn new(root: &Path, policy: LumePolicy) -> Self {
        Self {
            root: root.to_path_buf(),
            policy,
        }
    }

    pub fn load_registry(&self) -> Result<Registry> {
        let raw = fs::read_to_string(self.root.join("models").join("registry.json"))?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn load_leaderboard(&self) -> Result<LeaderboardSummary> {
        let raw = fs::read_to_string(self.root.join("models").join("prismbench_leaderboard.json"))?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn worker(&self) -> WorkerClient {
        WorkerClient::new(self.policy.worker_port)
    }

    pub fn bateia_score(&self, title: &str, transcript: &str, duration_sec: f64) -> Result<BateiaScore> {
        let engine = BateiaEngine::load(&self.root)?;
        Ok(engine.score(title, transcript, duration_sec))
    }

    /// Scores via warm GPU worker (`~200ms`), starting it automatically if `auto_start_worker` is true.
    pub fn farol_score(&self, req: &FarolRequest, auto_start_worker: bool) -> Result<FarolScore> {
        let worker = self.worker();
        if auto_start_worker {
            let _ = worker.ensure_running(&self.root, self.policy.worker_idle_timeout_sec);
        }
        if let Ok(score) = worker.score(req) {
            return Ok(score);
        }
        // Cold fallback via GPU virtualenv
        let mut cmd = Command::new(venv_python(&self.root));
        cmd.current_dir(&self.root)
            .arg(self.root.join("scripts").join("score_v2_0.py"))
            .arg("--cold")
            .arg("--clip-id")
            .arg(&req.clip_id)
            .arg("--channel")
            .arg(&req.channel_id)
            .arg("--title")
            .arg(&req.title)
            .arg("--transcript")
            .arg(&req.transcript)
            .arg("--duration")
            .arg(format!("{:.1}", req.duration_sec))
            .arg("--lang")
            .arg(&req.lang);
        let out = cmd.output()?;
        if !out.status.success() {
            return Err(LumeError::Compute(
                String::from_utf8_lossy(&out.stderr).trim().to_string(),
            ));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        parse_trailing_json(&stdout)
    }

    pub fn run_json_script(&self, use_venv: bool, script: &str, args: &[String]) -> Result<Value> {
        let bin = if use_venv {
            venv_python(&self.root)
        } else {
            PathBuf::from("python3")
        };
        let out = Command::new(bin)
            .current_dir(&self.root)
            .arg(self.root.join("scripts").join(script))
            .args(args)
            .output()?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(LumeError::Compute(format!(
                "{script} exited with {}: {}",
                out.status.code().unwrap_or(1),
                stderr.trim()
            )));
        }
        parse_trailing_json(&stdout).or_else(|_| Ok(json!({ "raw_output": stdout.trim() })))
    }
}

/// Extracts the last valid JSON object/array from stdout (robust against HuggingFace/tqdm log lines).
pub fn parse_trailing_json<T: serde::de::DeserializeOwned>(stdout: &str) -> Result<T> {
    let trimmed = stdout.trim();
    if let Ok(v) = serde_json::from_str::<T>(trimmed) {
        return Ok(v);
    }
    for (idx, ch) in trimmed.char_indices() {
        if ch == '{' || ch == '[' {
            if let Ok(v) = serde_json::from_str::<T>(&trimmed[idx..]) {
                return Ok(v);
            }
        }
    }
    Err(LumeError::Compute(format!(
        "Could not parse JSON output from compute backend: {}",
        &trimmed[..trimmed.len().min(300)]
    )))
}
