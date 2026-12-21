use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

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
    /// Also score with the staged Farol 4.0 challenger (Track W2). Only packaging sets this.
    pub shadow_farol4: bool,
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
    #[serde(default)]
    stylometry_contract: Option<StylometryContract>,
    #[serde(default)]
    char_ngram: Option<CharNgramLayer>,
}

#[derive(Debug, Clone, Deserialize)]
struct CharNgramLayer {
    #[serde(default = "default_char_buckets")]
    n_buckets: usize,
    #[serde(default = "default_ngram_min")]
    ngram_min: usize,
    #[serde(default = "default_ngram_max")]
    ngram_max: usize,
    #[serde(default = "default_max_chars")]
    max_chars: usize,
    #[serde(default = "default_char_scale")]
    scale: f64,
    #[serde(default)]
    weights: Vec<f64>,
}

fn default_char_buckets() -> usize {
    256
}

fn default_ngram_min() -> usize {
    3
}

fn default_ngram_max() -> usize {
    5
}

fn default_max_chars() -> usize {
    800
}

fn default_char_scale() -> f64 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
struct StylometryContract {
    #[serde(default = "default_f3_words")]
    first_3s_max_words: usize,
    #[serde(default = "default_f5_words")]
    first_5s_max_words: usize,
    #[serde(default)]
    filler_starts: Vec<String>,
    #[serde(default)]
    pop_culture_terms: Vec<String>,
    #[serde(default)]
    dry_jargon_terms: Vec<String>,
    #[serde(default)]
    money_phrases: Vec<String>,
    #[serde(default)]
    money_currency_nouns: Vec<String>,
}

fn default_f3_words() -> usize {
    8
}

fn default_f5_words() -> usize {
    14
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

/// Precomputed Core-8 + duration features matching `scripts/stylometry.py` exactly.
#[derive(Debug, Clone, Copy)]
struct BateiaFeatures {
    avg_word_len: f64,
    dry_jargon_hits: f64,
    pop_culture_hits: f64,
    first_5s_word_count: f64,
    has_question_first_5s: f64,
    starts_with_filler: f64,
    has_number_first_5s: f64,
    has_money_ref: f64,
    duration_sec: f64,
}

impl BateiaFeatures {
    fn get(&self, name: &str) -> Option<f64> {
        match name {
            "avg_word_len" => Some(self.avg_word_len),
            "dry_jargon_hits" => Some(self.dry_jargon_hits),
            "pop_culture_hits" => Some(self.pop_culture_hits),
            "first_5s_word_count" => Some(self.first_5s_word_count),
            "has_question_first_5s" => Some(self.has_question_first_5s),
            "starts_with_filler" => Some(self.starts_with_filler),
            "has_number_first_5s" => Some(self.has_number_first_5s),
            "has_money_ref" => Some(self.has_money_ref),
            "duration_sec" => Some(self.duration_sec),
            _ => None,
        }
    }
}

/// Native Rust Lume Bateia inference engine (~47 microseconds per clip, zero Python startup).
pub struct BateiaEngine {
    artifact: BateiaArtifact,
}

impl BateiaEngine {
    pub fn load(root: &Path) -> Result<Self> {
        Self::load_path(&root.join("models").join("ranker_v2.json"))
    }

    pub fn load_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        let artifact: BateiaArtifact = serde_json::from_str(&raw)?;
        Ok(Self { artifact })
    }

    pub fn score(&self, title: &str, transcript: &str, duration_sec: f64) -> BateiaScore {
        let t0 = Instant::now();
        let fe = &self.artifact.featurizer;
        let contract = self.artifact.stylometry_contract.as_ref();
        let feats = compute_bateia_features(title, transcript, duration_sec, contract);
        let mut raw_score = 0.0_f64;
        for (idx, fname) in fe.feature_names.iter().enumerate() {
            let med = *fe.medians.get(idx).unwrap_or(&0.0);
            let val = feats.get(fname).unwrap_or(med);
            let mu = *fe.means.get(idx).unwrap_or(&0.0);
            let sd = *fe.stds.get(idx).unwrap_or(&1.0);
            let z = ((val - mu) / if sd.abs() < 1e-8 { 1.0 } else { sd }).clamp(-4.0, 4.0);
            let w = *self.artifact.weights.get(idx).unwrap_or(&0.0);
            raw_score += z * w;
        }
        if let Some(ref cn) = self.artifact.char_ngram {
            raw_score += compute_char_ngram_score(title, transcript, cn);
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

/// Matches Python `WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:-[A-Za-zÀ-ÖØ-öø-ÿ0-9]+)?")`.
fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(16777619);
    }
    h
}

/// Bit-exact Rust counterpart to Python `score_candidates.compute_char_ngram_vector` (`< 1e-4` parity).
fn compute_char_ngram_score(title: &str, transcript: &str, cfg: &CharNgramLayer) -> f64 {
    let n_buckets = if cfg.n_buckets > 0 {
        cfg.n_buckets
    } else {
        cfg.weights.len()
    };
    if n_buckets == 0 || cfg.weights.len() != n_buckets || cfg.scale == 0.0 {
        return 0.0;
    }
    let combined = format!("{} {}", title.trim(), transcript.trim()).to_lowercase();
    let norm: String = combined
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(cfg.max_chars)
        .collect();
    if norm.is_empty() {
        return 0.0;
    }
    let padded: Vec<char> = format!(" {norm} ").chars().collect();
    let len = padded.len();
    let mut vec = vec![0.0_f64; n_buckets];
    let mut gram_buf = String::with_capacity(cfg.ngram_max * 4);
    for n in cfg.ngram_min..=cfg.ngram_max {
        if len < n {
            continue;
        }
        for i in 0..=(len - n) {
            gram_buf.clear();
            for &ch in &padded[i..(i + n)] {
                gram_buf.push(ch);
            }
            let h = fnv1a_32(gram_buf.as_bytes());
            let bucket = (h as usize) % n_buckets;
            let sign = if (h >> 31) == 0 { 1.0 } else { -1.0 };
            vec[bucket] += sign;
        }
    }
    let norm_l2 = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm_l2 <= 1e-8 {
        return 0.0;
    }
    let inv = cfg.scale / norm_l2;
    vec.iter()
        .zip(cfg.weights.iter())
        .map(|(v, w)| (*v * inv) * *w)
        .sum()
}

fn is_pt_word_char(c: char) -> bool {
    matches!(c, 'A'..='Z' | 'a'..='z' | '0'..='9' | '\u{00C0}'..='\u{00D6}' | '\u{00D8}'..='\u{00F6}' | '\u{00F8}'..='\u{00FF}')
}

fn is_word_boundary_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn extract_pt_words(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if is_pt_word_char(chars[i]) {
            let start = i;
            while i < n && is_pt_word_char(chars[i]) {
                i += 1;
            }
            if i + 1 < n && chars[i] == '-' && is_pt_word_char(chars[i + 1]) {
                i += 1;
                while i < n && is_pt_word_char(chars[i]) {
                    i += 1;
                }
            }
            let w: String = chars[start..i].iter().collect();
            out.push(w);
        } else {
            i += 1;
        }
    }
    out
}

fn contains_with_word_boundaries(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut search_from = 0;
    while let Some(rel) = haystack[search_from..].find(needle) {
        let start = search_from + rel;
        let end = start + needle.len();
        let left_ok = haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word_boundary_char(c));
        let right_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|c| !is_word_boundary_char(c));
        if left_ok && right_ok {
            return true;
        }
        search_from = start + needle.chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Matches Python `NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")`.
fn has_number_token(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0;
    while i < n {
        if chars[i].is_ascii_digit() {
            let left_ok = i == 0 || !is_word_boundary_char(chars[i - 1]);
            let mut j = i;
            while j < n && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j + 1 < n && (chars[j] == '.' || chars[j] == ',') && chars[j + 1].is_ascii_digit() {
                j += 1;
                while j < n && chars[j].is_ascii_digit() {
                    j += 1;
                }
            }
            if left_ok {
                let after_digits_ok = j == n || !is_word_boundary_char(chars[j]);
                if after_digits_ok {
                    return true;
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
    false
}

/// Matches Python `MONEY_RE` on lowercased `f"{title} {transcript}"`.
fn matches_money_ref(full_low: &str, contract: Option<&StylometryContract>) -> bool {
    if full_low.contains("r$") || full_low.contains("us$") {
        return true;
    }
    // $\s*\d
    let bytes = full_low.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'$' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j].is_ascii_digit() {
                return true;
            }
        }
    }
    let default_phrases = [
        "salário mínimo",
        "salario minimo",
        "imposto de renda",
        "orçamento público",
        "orcamento publico",
    ];
    let phrases: Vec<&str> = match contract {
        Some(c) if !c.money_phrases.is_empty() => {
            c.money_phrases.iter().map(String::as_str).collect()
        }
        _ => default_phrases.to_vec(),
    };
    if phrases
        .iter()
        .any(|p| contains_with_word_boundaries(full_low, p))
    {
        return true;
    }
    let default_nouns = ["reais", "dólares", "dolares", "euros"];
    let nouns: Vec<&str> = match contract {
        Some(c) if !c.money_currency_nouns.is_empty() => {
            c.money_currency_nouns.iter().map(String::as_str).collect()
        }
        _ => default_nouns.to_vec(),
    };
    // (milhão|milhao|milhões|milhoes|bilhão|bilhao|bilhões|bilhoes) de (reais|dólares|dolares)
    for mag in [
        "milhão de ",
        "milhao de ",
        "milhões de ",
        "milhoes de ",
        "bilhão de ",
        "bilhao de ",
        "bilhões de ",
        "bilhoes de ",
    ] {
        for cur in ["reais", "dólares", "dolares"] {
            let pat = format!("{mag}{cur}");
            if contains_with_word_boundaries(full_low, &pat) {
                return true;
            }
        }
    }
    // \b\d+(?:[.,]\d+)?\s*(?:mil\s+|milhões de\s+|bilhões de\s+)?(?:reais|dólares|dolares|euros)\b
    let toks: Vec<&str> = full_low
        .split(|c: char| c.is_whitespace())
        .map(|t| t.trim_matches(|c: char| !is_word_boundary_char(c) && c != '.' && c != ','))
        .filter(|t| !t.is_empty())
        .collect();
    for i in 0..toks.len() {
        let t = toks[i];
        let starts_num = t.chars().next().is_some_and(|c| c.is_ascii_digit());
        if !starts_num {
            continue;
        }
        let is_num = t
            .chars()
            .all(|c| c.is_ascii_digit() || c == '.' || c == ',');
        if !is_num {
            continue;
        }
        let check_noun = |idx: usize| -> bool { toks.get(idx).is_some_and(|w| nouns.contains(w)) };
        if check_noun(i + 1) {
            return true;
        }
        if toks.get(i + 1) == Some(&"mil") && check_noun(i + 2) {
            return true;
        }
        if matches!(
            toks.get(i + 1),
            Some(&"milhões" | &"milhoes" | &"bilhões" | &"bilhoes")
        ) && toks.get(i + 2) == Some(&"de")
            && check_noun(i + 3)
        {
            return true;
        }
    }
    false
}

fn compute_bateia_features(
    title: &str,
    transcript: &str,
    duration_sec: f64,
    contract: Option<&StylometryContract>,
) -> BateiaFeatures {
    let title_s = title.trim();
    let trans_s = transcript.trim();
    let t_words = extract_pt_words(trans_s);
    let t_lower: Vec<String> = t_words.iter().map(|w| w.to_lowercase()).collect();
    let title_words = extract_pt_words(title_s);

    let f3_limit = contract.map_or(8, |c| c.first_3s_max_words);
    let f5_limit = contract.map_or(14, |c| c.first_5s_max_words);
    let f3_words = &t_words[..t_words.len().min(f3_limit)];
    let f5_words = &t_words[..t_words.len().min(f5_limit)];
    let f5_str = f5_words.join(" ");

    let first_tok = f3_words
        .first()
        .map(|w| w.to_lowercase())
        .unwrap_or_default();
    let starts_with_filler = match contract {
        Some(c) if !c.filler_starts.is_empty() => c.filler_starts.iter().any(|f| f == &first_tok),
        _ => [
            "entao", "então", "bom", "olha", "veja", "assim", "tipo", "eh", "é", "né", "ne", "ta",
            "tá", "certo", "enfim", "aliás", "alias", "portanto", "pois", "e", "mas", "aí", "ai",
            "gente", "pessoal", "galera", "opa", "fala",
        ]
        .contains(&first_tok.as_str()),
    };

    let full_low = format!("{title_s} {trans_s}").to_lowercase();
    let mut full_word_set =
        std::collections::HashSet::with_capacity(t_lower.len() + title_words.len());
    for w in &t_lower {
        full_word_set.insert(w.as_str());
    }
    let title_lower: Vec<String> = title_words.iter().map(|w| w.to_lowercase()).collect();
    for w in &title_lower {
        full_word_set.insert(w.as_str());
    }

    let pop_hits = match contract {
        Some(c) if !c.pop_culture_terms.is_empty() => c
            .pop_culture_terms
            .iter()
            .filter(|t| full_word_set.contains(t.as_str()))
            .count() as f64,
        _ => 0.0,
    };

    let jargon_hits = match contract {
        Some(c) if !c.dry_jargon_terms.is_empty() => c
            .dry_jargon_terms
            .iter()
            .filter(|t| {
                if t.contains(' ') {
                    full_low.contains(t.as_str())
                } else {
                    full_word_set.contains(t.as_str())
                }
            })
            .count() as f64,
        _ => 0.0,
    };

    let avg_word_len = if t_words.is_empty() {
        0.0
    } else {
        let total_len: usize = t_words.iter().map(|w| w.chars().count()).sum();
        ((total_len as f64 / t_words.len() as f64) * 1000.0).round() / 1000.0
    };

    BateiaFeatures {
        avg_word_len,
        dry_jargon_hits: jargon_hits,
        pop_culture_hits: pop_hits,
        first_5s_word_count: f5_words.len() as f64,
        has_question_first_5s: if f5_str.contains('?') { 1.0 } else { 0.0 },
        starts_with_filler: if starts_with_filler { 1.0 } else { 0.0 },
        has_number_first_5s: if has_number_token(&f5_str) { 1.0 } else { 0.0 },
        has_money_ref: if matches_money_ref(&full_low, contract) {
            1.0
        } else {
            0.0
        },
        duration_sec,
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

    fn http_request(
        &self,
        method: &str,
        path: &str,
        body: Option<&str>,
        timeout_secs: u64,
    ) -> Result<(u16, String)> {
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
            return Err(LumeError::Compute(format!(
                "Worker /score returned HTTP {status}: {resp_body}"
            )));
        }
        Ok(serde_json::from_str(&resp_body)?)
    }

    pub fn shutdown(&self) -> bool {
        matches!(
            self.http_request("POST", "/shutdown", Some("{}"), 3),
            Ok((200, _))
        )
    }

    pub fn ensure_running(&self, root: &Path, idle_timeout_sec: u64) -> Result<WorkerHealth> {
        if let Some(h) = self.health() {
            return Ok(h);
        }
        let _ = fs::create_dir_all("/tmp/clip-ml-tmp");
        let lock_path = PathBuf::from(format!("/tmp/clip-ml-tmp/lume_worker_{}.lock", self.port));
        let wait_deadline = Instant::now() + Duration::from_secs(95);

        struct LockGuard(PathBuf);
        impl Drop for LockGuard {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }

        // Acquire atomic spawn lock; if another process holds it, wait for its /health
        let _guard = loop {
            if let Some(h) = self.health() {
                return Ok(h);
            }
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(mut f) => {
                    let _ = writeln!(f, "{}", std::process::id());
                    break LockGuard(lock_path);
                }
                Err(_) => {
                    // Recover stale lockfiles older than 120s
                    if let Ok(meta) = fs::metadata(&lock_path)
                        && let Ok(mod_t) = meta.modified()
                        && mod_t.elapsed().unwrap_or_default() > Duration::from_secs(120)
                    {
                        let _ = fs::remove_file(&lock_path);
                        continue;
                    }
                    if Instant::now() >= wait_deadline {
                        return Err(LumeError::Compute(
                            "Timed out waiting for another worker startup lock (/health).".into(),
                        ));
                    }
                    thread::sleep(Duration::from_millis(600));
                }
            }
        };

        // Re-check health after acquiring lock (double-checked locking)
        if let Some(h) = self.health() {
            return Ok(h);
        }

        let py = venv_python(root);
        let script = root.join("scripts").join("lume_worker.py");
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
    bateia_cache: std::sync::OnceLock<BateiaEngine>,
}

impl ModelHub {
    pub fn new(root: &Path, policy: LumePolicy) -> Self {
        Self {
            root: root.to_path_buf(),
            policy,
            bateia_cache: std::sync::OnceLock::new(),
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

    pub fn bateia_score(
        &self,
        title: &str,
        transcript: &str,
        duration_sec: f64,
    ) -> Result<BateiaScore> {
        if let Some(engine) = self.bateia_cache.get() {
            return Ok(engine.score(title, transcript, duration_sec));
        }
        let engine = BateiaEngine::load(&self.root)?;
        let res = engine.score(title, transcript, duration_sec);
        let _ = self.bateia_cache.set(engine);
        Ok(res)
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
        parse_trailing_json(&stdout).map_err(|err| {
            LumeError::Compute(format!("{script} emitted invalid JSON stdout: {err}"))
        })
    }
}

/// Extracts the last valid JSON object/array from stdout by scanning backward (robust against log lines).
pub fn parse_trailing_json<T: serde::de::DeserializeOwned>(stdout: &str) -> Result<T> {
    let trimmed = stdout.trim();
    if let Ok(v) = serde_json::from_str::<T>(trimmed) {
        return Ok(v);
    }
    let starts: Vec<usize> = trimmed
        .char_indices()
        .filter_map(|(idx, ch)| {
            if ch == '{' || ch == '[' {
                Some(idx)
            } else {
                None
            }
        })
        .collect();
    for idx in starts.into_iter().rev() {
        if let Ok(v) = serde_json::from_str::<T>(&trimmed[idx..]) {
            return Ok(v);
        }
    }
    Err(LumeError::Compute(format!(
        "Could not parse JSON output from compute backend: {}",
        &trimmed[..trimmed.len().min(300)]
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Deserialize)]
    struct GoldenCase {
        title: String,
        transcript: String,
        duration_sec: f64,
        expected_raw_score: f64,
        expected_tier: String,
    }

    #[derive(Debug, Deserialize)]
    struct GoldenFixture {
        ranker_v2_cases: Vec<GoldenCase>,
        char_ngram_artifact: serde_json::Value,
        char_ngram_cases: Vec<GoldenCase>,
    }

    #[test]
    fn bateia_rust_python_parity_under_1e4() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let fixture_path = root
            .join("tests")
            .join("fixtures")
            .join("bateia_v2_char_ngram_golden.json");
        let raw = fs::read_to_string(&fixture_path)
            .expect("tests/fixtures/bateia_v2_char_ngram_golden.json must exist");
        let fixture: GoldenFixture = serde_json::from_str(&raw).expect("valid golden fixture");

        let engine_v13 = BateiaEngine::load(root).expect("load models/ranker_v2.json");
        for case in &fixture.ranker_v2_cases {
            let sc = engine_v13.score(&case.title, &case.transcript, case.duration_sec);
            let diff = (sc.raw_score - case.expected_raw_score).abs();
            assert!(
                diff < 1e-4,
                "ranker_v2 parity drift {diff:.6} >= 1e-4 for title={:?} (rust={}, py={})",
                case.title,
                sc.raw_score,
                case.expected_raw_score
            );
            assert_eq!(sc.tier, case.expected_tier);
        }

        let cn_art: BateiaArtifact =
            serde_json::from_value(fixture.char_ngram_artifact).expect("parse char_ngram artifact");
        let engine_v20 = BateiaEngine { artifact: cn_art };
        for case in &fixture.char_ngram_cases {
            let sc = engine_v20.score(&case.title, &case.transcript, case.duration_sec);
            let diff = (sc.raw_score - case.expected_raw_score).abs();
            assert!(
                diff < 1e-4,
                "bateia_2_0 char_ngram parity drift {diff:.6} >= 1e-4 for title={:?} (rust={}, py={})",
                case.title,
                sc.raw_score,
                case.expected_raw_score
            );
            assert_eq!(sc.tier, case.expected_tier);
        }
    }
}
