use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::Result;

/// Strongly-typed clip lifecycle stages tracked inside The Vault.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipStage {
    Discovered,
    Mined,
    Packaged,
    BlockedTierC,
    InspectedPass,
    InspectedWarn,
    InspectedFail,
    Published,
    Graded,
}

impl ClipStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Discovered => "discovered",
            Self::Mined => "mined",
            Self::Packaged => "packaged",
            Self::BlockedTierC => "blocked_tier_c",
            Self::InspectedPass => "inspected_pass",
            Self::InspectedWarn => "inspected_warn",
            Self::InspectedFail => "inspected_fail",
            Self::Published => "published",
            Self::Graded => "graded",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub run_id: String,
    pub channel_id: String,
    pub started_at_utc: String,
    pub policy_version: String,
    pub status: String,
    pub n_clips: i64,
    pub n_events: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipStateRecord {
    pub clip_id: String,
    pub channel_id: String,
    pub run_id: Option<String>,
    pub video_id: Option<String>,
    pub source_lane: Option<String>,
    pub title: Option<String>,
    pub duration_sec: Option<f64>,
    pub stage: String,
    pub farol_version: Option<String>,
    pub farol_score: Option<f64>,
    pub farol_tier: Option<String>,
    pub p_breakout_3k: Option<f64>,
    pub bateia_score: Option<f64>,
    pub edit_status: Option<String>,
    pub edit_score: Option<f64>,
    pub archived_mp4_path: Option<String>,
    pub remote_id: Option<String>,
    pub updated_at_utc: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultEvent {
    pub event_id: i64,
    pub ts_utc: String,
    pub channel_id: String,
    pub run_id: Option<String>,
    pub clip_id: Option<String>,
    pub video_id: Option<String>,
    pub stage: String,
    pub actor: String,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipTrace {
    pub clip_id: String,
    pub state: Option<ClipStateRecord>,
    pub events: Vec<VaultEvent>,
}

/// The Vault: append-only event log + materialized clip/session state + mandatory telemetry writer.
pub struct Vault {
    conn: Connection,
}

pub fn now_utc_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Civil date conversion from Unix epoch seconds (Howard Hinnant's algorithm)
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

pub fn today_run_id() -> String {
    let iso = now_utc_iso();
    format!("run-{}", &iso[..10])
}

pub fn normalize_channel_id(channel_id: Option<&str>) -> String {
    let raw = channel_id.unwrap_or("").trim().to_ascii_lowercase();
    if raw.is_empty() || raw == "default" || raw == "main" {
        "primary".to_string()
    } else {
        raw
    }
}

pub fn today_run_id_for(channel_id: &str) -> String {
    let base = today_run_id();
    if channel_id == "primary" {
        base
    } else {
        format!("{base}-{channel_id}")
    }
}

impl Vault {
    pub fn open_default(root: &Path) -> Result<Self> {
        let db_path = root.join("data").join("clip_telemetry.db");
        Self::open(&db_path)
    }

    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)?;
        conn.busy_timeout(std::time::Duration::from_secs(30))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA foreign_keys = ON;",
        )?;
        let vault = Self { conn };
        vault.migrate()?;
        Ok(vault)
    }

    fn migrate(&self) -> Result<()> {
        self.conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS lume_runs (
                run_id TEXT PRIMARY KEY,
                channel_id TEXT NOT NULL DEFAULT 'primary',
                started_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                summary_json TEXT
            );

            CREATE TABLE IF NOT EXISTS lume_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc TEXT NOT NULL,
                channel_id TEXT NOT NULL DEFAULT 'primary',
                run_id TEXT,
                clip_id TEXT,
                video_id TEXT,
                stage TEXT NOT NULL,
                actor TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_lume_events_clip ON lume_events(clip_id, event_id);
            CREATE INDEX IF NOT EXISTS idx_lume_events_run ON lume_events(run_id, event_id);

            CREATE TABLE IF NOT EXISTS lume_clip_state (
                clip_id TEXT PRIMARY KEY,
                channel_id TEXT NOT NULL DEFAULT 'primary',
                run_id TEXT,
                video_id TEXT,
                source_lane TEXT,
                title TEXT,
                duration_sec REAL,
                stage TEXT NOT NULL,
                farol_version TEXT,
                farol_score REAL,
                farol_tier TEXT,
                p_breakout_3k REAL,
                bateia_score REAL,
                edit_status TEXT,
                edit_score REAL,
                archived_mp4_path TEXT,
                remote_id TEXT,
                updated_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS predictions (
                clip_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                channel_id TEXT NOT NULL DEFAULT 'primary',
                predicted_score_0_100 REAL,
                predicted_tier TEXT,
                predicted_comment_spark REAL,
                predicted_at_utc TEXT,
                d1_views INTEGER,
                d1_comments INTEGER,
                d1_actual_pct REAL,
                d1_error_pct REAL,
                w1_views INTEGER,
                w1_comments INTEGER,
                w1_actual_pct REAL,
                w1_error_pct REAL,
                growth_1d_to_1w REAL,
                PRIMARY KEY (clip_id, model_version)
            );
            "#,
        )?;
        for tbl in ["lume_runs", "lume_events", "lume_clip_state", "predictions"] {
            let mut stmt = self.conn.prepare(&format!("PRAGMA table_info({tbl})"))?;
            let cols: Vec<String> = stmt
                .query_map([], |row| row.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            if !cols.iter().any(|c| c == "channel_id") {
                self.conn.execute(
                    &format!(
                        "ALTER TABLE {tbl} ADD COLUMN channel_id TEXT NOT NULL DEFAULT 'primary'"
                    ),
                    [],
                )?;
            }
        }
        self.conn.execute_batch(
            r#"
            CREATE INDEX IF NOT EXISTS idx_lume_runs_channel ON lume_runs(channel_id, updated_at_utc);
            CREATE INDEX IF NOT EXISTS idx_lume_clip_state_channel ON lume_clip_state(channel_id, updated_at_utc);
            CREATE INDEX IF NOT EXISTS idx_lume_events_channel ON lume_events(channel_id, event_id);
            CREATE INDEX IF NOT EXISTS idx_predictions_channel ON predictions(channel_id, model_version);
            "#,
        )?;
        Ok(())
    }

    pub fn ensure_run(
        &self,
        run_id: &str,
        channel_id: &str,
        policy_version: &str,
        summary: Option<&Value>,
    ) -> Result<String> {
        let now = now_utc_iso();
        let sum_str = summary.map(|v| v.to_string());
        self.conn.execute(
            r#"
            INSERT INTO lume_runs (run_id, channel_id, started_at_utc, updated_at_utc, policy_version, status, summary_json)
            VALUES (?1, ?2, ?3, ?3, ?4, 'active', ?5)
            ON CONFLICT(run_id) DO UPDATE SET
                channel_id = COALESCE(NULLIF(excluded.channel_id, ''), lume_runs.channel_id),
                updated_at_utc = excluded.updated_at_utc,
                policy_version = excluded.policy_version,
                summary_json = COALESCE(excluded.summary_json, lume_runs.summary_json)
            "#,
            params![run_id, channel_id, now, policy_version, sum_str],
        )?;
        Ok(run_id.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_event(
        &self,
        channel_id: &str,
        run_id: Option<&str>,
        clip_id: Option<&str>,
        video_id: Option<&str>,
        stage: ClipStage,
        actor: &str,
        payload: &Value,
    ) -> Result<i64> {
        let now = now_utc_iso();
        self.conn.execute(
            r#"
            INSERT INTO lume_events (ts_utc, channel_id, run_id, clip_id, video_id, stage, actor, payload_json)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            "#,
            params![
                now,
                channel_id,
                run_id,
                clip_id,
                video_id,
                stage.as_str(),
                actor,
                payload.to_string()
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_clip_state(
        &self,
        clip_id: &str,
        channel_id: &str,
        run_id: Option<&str>,
        video_id: Option<&str>,
        source_lane: Option<&str>,
        title: Option<&str>,
        duration_sec: Option<f64>,
        stage: ClipStage,
        farol_version: Option<&str>,
        farol_score: Option<f64>,
        farol_tier: Option<&str>,
        p_breakout_3k: Option<f64>,
        bateia_score: Option<f64>,
        edit_status: Option<&str>,
        edit_score: Option<f64>,
        archived_mp4_path: Option<&str>,
        remote_id: Option<&str>,
    ) -> Result<()> {
        let now = now_utc_iso();
        self.conn.execute(
            r#"
            INSERT INTO lume_clip_state (
                clip_id, channel_id, run_id, video_id, source_lane, title, duration_sec, stage,
                farol_version, farol_score, farol_tier, p_breakout_3k, bateia_score,
                edit_status, edit_score, archived_mp4_path, remote_id, updated_at_utc
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)
            ON CONFLICT(clip_id) DO UPDATE SET
                channel_id = COALESCE(NULLIF(excluded.channel_id, ''), lume_clip_state.channel_id),
                run_id = COALESCE(excluded.run_id, lume_clip_state.run_id),
                video_id = COALESCE(excluded.video_id, lume_clip_state.video_id),
                source_lane = COALESCE(excluded.source_lane, lume_clip_state.source_lane),
                title = COALESCE(excluded.title, lume_clip_state.title),
                duration_sec = COALESCE(excluded.duration_sec, lume_clip_state.duration_sec),
                stage = excluded.stage,
                farol_version = COALESCE(excluded.farol_version, lume_clip_state.farol_version),
                farol_score = COALESCE(excluded.farol_score, lume_clip_state.farol_score),
                farol_tier = COALESCE(excluded.farol_tier, lume_clip_state.farol_tier),
                p_breakout_3k = COALESCE(excluded.p_breakout_3k, lume_clip_state.p_breakout_3k),
                bateia_score = COALESCE(excluded.bateia_score, lume_clip_state.bateia_score),
                edit_status = COALESCE(excluded.edit_status, lume_clip_state.edit_status),
                edit_score = COALESCE(excluded.edit_score, lume_clip_state.edit_score),
                archived_mp4_path = COALESCE(excluded.archived_mp4_path, lume_clip_state.archived_mp4_path),
                remote_id = COALESCE(excluded.remote_id, lume_clip_state.remote_id),
                updated_at_utc = excluded.updated_at_utc
            "#,
            params![
                clip_id,
                channel_id,
                run_id,
                video_id,
                source_lane,
                title,
                duration_sec,
                stage.as_str(),
                farol_version,
                farol_score,
                farol_tier,
                p_breakout_3k,
                bateia_score,
                edit_status,
                edit_score,
                archived_mp4_path,
                remote_id,
                now
            ],
        )?;
        Ok(())
    }

    /// Mandatory prediction writer into SQLite (`predictions` table) — impossible for agents to skip.
    pub fn record_prediction(
        &self,
        clip_id: &str,
        channel_id: &str,
        model_version: &str,
        score_0_100: f64,
        tier: &str,
        comment_spark: Option<f64>,
    ) -> Result<()> {
        let now = now_utc_iso();
        let ch = normalize_channel_id(Some(channel_id));
        self.conn.execute(
            r#"
            INSERT INTO predictions (clip_id, model_version, channel_id, predicted_score_0_100, predicted_tier, predicted_comment_spark, predicted_at_utc)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ON CONFLICT(clip_id, model_version) DO UPDATE SET
                channel_id = COALESCE(NULLIF(excluded.channel_id, ''), predictions.channel_id),
                predicted_score_0_100 = excluded.predicted_score_0_100,
                predicted_tier = excluded.predicted_tier,
                predicted_comment_spark = COALESCE(excluded.predicted_comment_spark, predictions.predicted_comment_spark),
                predicted_at_utc = excluded.predicted_at_utc
            "#,
            params![clip_id, model_version, ch, score_0_100, tier, comment_spark, now],
        )?;
        Ok(())
    }

    pub fn get_clip_state(&self, clip_id: &str) -> Result<Option<ClipStateRecord>> {
        let rec = self
            .conn
            .query_row(
                r#"
                SELECT clip_id, channel_id, run_id, video_id, source_lane, title, duration_sec, stage,
                       farol_version, farol_score, farol_tier, p_breakout_3k, bateia_score,
                       edit_status, edit_score, archived_mp4_path, remote_id, updated_at_utc
                FROM lume_clip_state WHERE clip_id = ?1
                "#,
                params![clip_id],
                |row| {
                    Ok(ClipStateRecord {
                        clip_id: row.get(0)?,
                        channel_id: row.get(1)?,
                        run_id: row.get(2)?,
                        video_id: row.get(3)?,
                        source_lane: row.get(4)?,
                        title: row.get(5)?,
                        duration_sec: row.get(6)?,
                        stage: row.get(7)?,
                        farol_version: row.get(8)?,
                        farol_score: row.get(9)?,
                        farol_tier: row.get(10)?,
                        p_breakout_3k: row.get(11)?,
                        bateia_score: row.get(12)?,
                        edit_status: row.get(13)?,
                        edit_score: row.get(14)?,
                        archived_mp4_path: row.get(15)?,
                        remote_id: row.get(16)?,
                        updated_at_utc: row.get(17)?,
                    })
                },
            )
            .optional()?;
        Ok(rec)
    }

    pub fn trace_clip(&self, clip_id: &str) -> Result<ClipTrace> {
        let state = self.get_clip_state(clip_id)?;
        let mut stmt = self.conn.prepare(
            "SELECT event_id, ts_utc, channel_id, run_id, clip_id, video_id, stage, actor, payload_json
             FROM lume_events WHERE clip_id = ?1 ORDER BY event_id ASC",
        )?;
        let events = stmt
            .query_map(params![clip_id], |row| {
                let raw: String = row.get(8)?;
                let payload = serde_json::from_str(&raw).unwrap_or_else(|_| json!({}));
                Ok(VaultEvent {
                    event_id: row.get(0)?,
                    ts_utc: row.get(1)?,
                    channel_id: row.get(2)?,
                    run_id: row.get(3)?,
                    clip_id: row.get(4)?,
                    video_id: row.get(5)?,
                    stage: row.get(6)?,
                    actor: row.get(7)?,
                    payload,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(ClipTrace {
            clip_id: clip_id.to_string(),
            state,
            events,
        })
    }

    pub fn recent_runs(&self, limit: usize, channel_id: Option<&str>) -> Result<Vec<RunSummary>> {
        let rows = if let Some(ch) =
            channel_id.filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("all"))
        {
            let norm = normalize_channel_id(Some(ch));
            let mut stmt = self.conn.prepare(
                r#"
                SELECT r.run_id, r.channel_id, r.started_at_utc, r.policy_version, r.status,
                       (SELECT COUNT(*) FROM lume_clip_state c WHERE c.run_id = r.run_id) AS n_clips,
                       (SELECT COUNT(*) FROM lume_events e WHERE e.run_id = r.run_id) AS n_events
                FROM lume_runs r
                WHERE r.channel_id = ?1
                ORDER BY r.updated_at_utc DESC
                LIMIT ?2
                "#,
            )?;
            stmt.query_map(params![norm, limit as i64], |row| {
                Ok(RunSummary {
                    run_id: row.get(0)?,
                    channel_id: row.get(1)?,
                    started_at_utc: row.get(2)?,
                    policy_version: row.get(3)?,
                    status: row.get(4)?,
                    n_clips: row.get(5)?,
                    n_events: row.get(6)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            let mut stmt = self.conn.prepare(
                r#"
                SELECT r.run_id, r.channel_id, r.started_at_utc, r.policy_version, r.status,
                       (SELECT COUNT(*) FROM lume_clip_state c WHERE c.run_id = r.run_id) AS n_clips,
                       (SELECT COUNT(*) FROM lume_events e WHERE e.run_id = r.run_id) AS n_events
                FROM lume_runs r
                ORDER BY r.updated_at_utc DESC
                LIMIT ?1
                "#,
            )?;
            stmt.query_map(params![limit as i64], |row| {
                Ok(RunSummary {
                    run_id: row.get(0)?,
                    channel_id: row.get(1)?,
                    started_at_utc: row.get(2)?,
                    policy_version: row.get(3)?,
                    status: row.get(4)?,
                    n_clips: row.get(5)?,
                    n_events: row.get(6)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };
        Ok(rows)
    }

    pub fn count_run_packaged_clips(
        &self,
        run_id: &str,
        channel_id: &str,
    ) -> Result<(usize, usize)> {
        let mut stmt = self.conn.prepare(
            "SELECT duration_sec FROM lume_clip_state WHERE run_id = ?1 AND channel_id = ?2 AND stage != 'blocked_tier_c'",
        )?;
        let durs = stmt
            .query_map(params![run_id, channel_id], |row| {
                row.get::<_, Option<f64>>(0)
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let total = durs.len();
        let ge60 = durs
            .into_iter()
            .filter(|d| d.unwrap_or(0.0) >= 60.0)
            .count();
        Ok((total, ge60))
    }
}
