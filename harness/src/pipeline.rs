use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{LumeError, Result};
use crate::models::{BateiaScore, FarolRequest, FarolScore, ModelHub};
use crate::policy::{LocalEnv, LumePolicy};
use crate::vault::{
    ClipStage, ClipTrace, RunSummary, Vault, normalize_channel_id, today_run_id_for,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanInput {
    pub channel_id: Option<String>,
    pub run_id: Option<String>,
    pub mine_top: Option<usize>,
    #[serde(default = "default_true")]
    pub warm_worker: bool,
    #[serde(default)]
    pub no_buzz: bool,
    pub embargo_hours: Option<f64>,
    #[serde(default = "default_true")]
    pub whisper_fallback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackageInput {
    pub clip_id: String,
    pub channel_id: Option<String>,
    pub title: String,
    pub transcript: String,
    pub duration_sec: f64,
    #[serde(default = "default_lang")]
    pub lang: String,
    pub run_id: Option<String>,
    pub video_id: Option<String>,
    pub source_lane: Option<String>,
    #[serde(default)]
    pub rewrite_titles: bool,
    #[serde(default = "default_true")]
    pub warm_worker: bool,
    #[serde(default)]
    pub release_vram: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectInput {
    pub clip_id: String,
    pub channel_id: Option<String>,
    pub mp4_path: String,
    pub run_id: Option<String>,
    #[serde(default)]
    pub vision: bool,
    #[serde(default = "default_true")]
    pub archive_on_pass: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishInput {
    pub clip_id: String,
    pub channel_id: Option<String>,
    pub remote_id: String,
    pub remote_url: Option<String>,
    pub source_lane: Option<String>,
    pub video_id: Option<String>,
    pub title: Option<String>,
    pub duration_sec: Option<f64>,
    pub run_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngageInput {
    pub channel_id: Option<String>,
    #[serde(default)]
    pub generate: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackageOutput {
    pub channel_id: String,
    pub run_id: String,
    pub clip_id: String,
    pub approved_for_render: bool,
    pub decision: String,
    pub policy_warnings: Vec<String>,
    pub farol: FarolScore,
    pub bateia: BateiaScore,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lapida_titles: Option<Value>,
    pub telemetry_logged: bool,
    pub vram_released: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectOutput {
    pub channel_id: String,
    pub run_id: Option<String>,
    pub clip_id: String,
    pub edit_status: String,
    pub edit_score_0_100: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub talhe_pacing_score_0_100: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pre_edit_farol_score_0_100: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage2_fused_score_0_100: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage2_tier: Option<String>,
    pub archived_mp4_path: Option<String>,
    pub vram_released_before_inspect: bool,
    pub report: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishOutput {
    pub channel_id: String,
    pub clip_id: String,
    pub remote_id: String,
    pub source_lane: Option<String>,
    pub video_id: Option<String>,
    pub veio_feedback_logged: bool,
    pub telemetry: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultOverview {
    pub policy: LumePolicy,
    pub worker_alive: bool,
    pub recent_runs: Vec<RunSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_trace: Option<ClipTrace>,
}

fn default_true() -> bool {
    true
}

fn default_lang() -> String {
    "pt".to_string()
}

/// The central Lume Orchestrator: owns Vault state, hot policy, VRAM leases & all model tools.
pub struct Orchestrator {
    pub root: PathBuf,
    pub policy: LumePolicy,
    pub env: LocalEnv,
    pub hub: ModelHub,
}

impl Orchestrator {
    pub fn new(root: &Path) -> Self {
        let policy = LumePolicy::load(root);
        let env = LocalEnv::load(root);
        let hub = ModelHub::new(root, policy.clone());
        Self {
            root: root.to_path_buf(),
            policy,
            env,
            hub,
        }
    }

    pub fn open_vault(&self) -> Result<Vault> {
        Vault::open_default(&self.root)
    }

    /// 1. `plan_day`: Warm GPU worker -> Lume Veio discovery + Bateia/Farol peak mining -> Vault session.
    pub fn plan_day(&self, input: PlanInput) -> Result<Value> {
        let channel_id = normalize_channel_id(input.channel_id.as_deref());
        let run_id = input
            .run_id
            .unwrap_or_else(|| today_run_id_for(&channel_id));
        let mine_top = input.mine_top.unwrap_or(self.policy.default_mine_top);
        let vault = self.open_vault()?;
        vault.ensure_run(&run_id, &channel_id, &self.policy.policy_version, None)?;

        let worker_status = if input.warm_worker {
            match self
                .hub
                .worker()
                .ensure_running(&self.root, self.policy.worker_idle_timeout_sec)
            {
                Ok(h) => json!({"warm": true, "model_version": h.model_version}),
                Err(e) => json!({"warm": false, "fallback_note": e.to_string()}),
            }
        } else {
            json!({"warm": self.hub.worker().health().is_some()})
        };

        let staging_dir = self.root.join("data").join("staging");
        let _ = fs::create_dir_all(&staging_dir);
        let out_file = staging_dir.join(format!("{run_id}_scout.json"));
        let mut args = vec![
            "--channel".to_string(),
            channel_id.clone(),
            "--mine-top".to_string(),
            mine_top.to_string(),
            "--out".to_string(),
            out_file.to_string_lossy().to_string(),
        ];
        if input.no_buzz {
            args.push("--no-buzz".to_string());
        }
        if let Some(eh) = input.embargo_hours {
            args.extend(["--embargo-hours".to_string(), format!("{eh:.1}")]);
        }
        if !input.whisper_fallback {
            args.push("--no-whisper-fallback".to_string());
        }
        let scout = self.hub.run_json_script(false, "lume_veio.py", &args)?;

        // Posts for today, channel heat and source limits. A failure here must not block the plan.
        let reach = self
            .hub
            .run_json_script(
                false,
                "channel_reach.py",
                &["--channel".to_string(), channel_id.clone()],
            )
            .unwrap_or_else(|e| json!({"error": e.to_string()}));

        let summary = json!({
            "channel_id": channel_id,
            "reach": reach,
            "n_candidates_found": scout.get("n_candidates_found"),
            "n_metadata_hydrated": scout.get("n_metadata_hydrated"),
            "n_deferred_lt24h": scout.get("n_deferred_lt24h"),
            "promoted_from_queue": scout.get("promoted_from_queue"),
            "n_whisper_fallbacks_used": scout.get("n_whisper_fallbacks_used"),
            "n_used_filtered": scout.get("n_used_filtered"),
            "out_file": out_file.to_string_lossy(),
        });
        vault.ensure_run(
            &run_id,
            &channel_id,
            &self.policy.policy_version,
            Some(&summary),
        )?;
        vault.append_event(
            &channel_id,
            Some(&run_id),
            None,
            None,
            ClipStage::Discovered,
            "lume-orchestrator",
            &summary,
        )?;

        Ok(json!({
            "channel_id": channel_id,
            "run_id": run_id,
            "policy_version": self.policy.policy_version,
            "worker": worker_status,
            "reach": reach,
            "scout_file": out_file.to_string_lossy(),
            "scout": scout,
        }))
    }

    /// 2. `package_clip`: Farol 3.1 + native Rust Bateia 1.3 + optional Lapida 1.2 + MANDATORY SQLite log + Tier C gate.
    pub fn package_clip(&self, input: PackageInput) -> Result<PackageOutput> {
        if input.clip_id.trim().is_empty() {
            return Err(LumeError::Validation("clip_id cannot be empty".into()));
        }
        if input.transcript.trim().is_empty() {
            return Err(LumeError::Validation("transcript cannot be empty".into()));
        }
        let channel_id = normalize_channel_id(input.channel_id.as_deref());
        let run_id = input
            .run_id
            .unwrap_or_else(|| today_run_id_for(&channel_id));
        let vault = self.open_vault()?;
        vault.ensure_run(&run_id, &channel_id, &self.policy.policy_version, None)?;

        // Native Rust Bateia (<0.1 ms)
        let bateia = self
            .hub
            .bateia_score(&input.title, &input.transcript, input.duration_sec)?;

        // Champion Lume Farol 3.1 (warm GPU worker or cold fallback; channel-conditioned profile)
        let farol_req = FarolRequest {
            clip_id: input.clip_id.clone(),
            channel_id: channel_id.clone(),
            title: input.title.clone(),
            transcript: input.transcript.clone(),
            duration_sec: input.duration_sec,
            lang: input.lang.clone(),
            log_prediction: false, // Rust Vault writes predictions atomically below
            shadow_farol4: true,
        };
        let farol = self.hub.farol_score(&farol_req, input.warm_worker)?;

        // Optional Lapida 1.2 title rewrite (reuses warm Qwen3-4B worker + auto-reranks via Farol 3.1)
        let lapida_titles = if input.rewrite_titles {
            let args = vec![
                "--mode".into(),
                "rewrite".into(),
                "--title".into(),
                input.title.clone(),
                "--transcript".into(),
                input.transcript.clone(),
                "--duration".into(),
                format!("{:.1}", input.duration_sec),
                "--lang".into(),
                input.lang.clone(),
            ];
            self.hub
                .run_json_script(false, "hook_studio.py", &args)
                .ok()
        } else {
            None
        };

        // Mandatory SQLite prediction logging (impossible to skip!)
        vault.record_prediction(
            &input.clip_id,
            &channel_id,
            &farol.model_version,
            farol.viral_score_0_100,
            &farol.tier,
            farol.comment_spark_proxy,
        )?;
        vault.record_prediction(
            &input.clip_id,
            &channel_id,
            &bateia.model_version,
            bateia.viral_score_0_100,
            &bateia.tier,
            farol.comment_spark_proxy,
        )?;

        let (run_total, run_ge60) = vault.count_run_packaged_clips(&run_id, &channel_id)?;
        let mut policy_warnings = Vec::new();
        if run_total >= self.policy.daily_clip_ceiling {
            policy_warnings.push(format!(
                "daily_clip_ceiling reached ({run_total}/{})",
                self.policy.daily_clip_ceiling
            ));
        }
        let next_total = run_total + 1;
        let next_ge60 = run_ge60 + usize::from(input.duration_sec >= 60.0);
        if next_total >= 4 && (next_ge60 as f64 / next_total as f64) < self.policy.min_ge60_share {
            policy_warnings.push(format!(
                "monetizable >=60s share below target ({next_ge60}/{next_total} < {:.0}%)",
                self.policy.min_ge60_share * 100.0
            ));
        }

        let is_tier_c = farol.tier == "C";
        let approved = !(is_tier_c && self.policy.block_tier_c_before_render);
        let (stage, decision) = if !approved {
            (
                ClipStage::BlockedTierC,
                "BLOCK_TIER_C_RECUT_HOOK".to_string(),
            )
        } else if farol.tier == "A" {
            (ClipStage::Packaged, "APPROVE_TIER_A".to_string())
        } else if farol.tier == "B" {
            (ClipStage::Packaged, "APPROVE_TIER_B".to_string())
        } else {
            (ClipStage::Packaged, "APPROVE_TIER_C_OVERRIDE".to_string())
        };

        vault.upsert_clip_state(
            &input.clip_id,
            &channel_id,
            Some(&run_id),
            input.video_id.as_deref(),
            input.source_lane.as_deref(),
            Some(&input.title),
            Some(input.duration_sec),
            stage,
            Some(&farol.model_version),
            Some(farol.viral_score_0_100),
            Some(&farol.tier),
            farol.p_breakout_3k,
            Some(bateia.viral_score_0_100),
            None,
            None,
            None,
            None,
        )?;
        vault.append_event(
            &channel_id,
            Some(&run_id),
            Some(&input.clip_id),
            input.video_id.as_deref(),
            stage,
            "lume-orchestrator",
            &json!({
                "channel_id": channel_id,
                "decision": decision,
                "farol_version": farol.model_version,
                "farol_score": farol.viral_score_0_100,
                "farol_tier": farol.tier,
                "p_breakout_3k": farol.p_breakout_3k,
                "bateia_score": bateia.viral_score_0_100,
                "warnings": policy_warnings,
            }),
        )?;

        let vram_released = if input.release_vram {
            self.hub.worker().shutdown()
        } else {
            false
        };

        Ok(PackageOutput {
            channel_id,
            run_id,
            clip_id: input.clip_id,
            approved_for_render: approved,
            decision,
            policy_warnings,
            farol,
            bateia,
            lapida_titles,
            telemetry_logged: true,
            vram_released,
        })
    }

    /// 3. `inspect_render`: Free VRAM if vision -> Talhe QA + prosody_json + mandatory DB log + auto-archive on PASS.
    pub fn inspect_render(&self, input: InspectInput) -> Result<InspectOutput> {
        let mp4 = PathBuf::from(&input.mp4_path);
        if !mp4.exists() {
            return Err(LumeError::NotFound(format!(
                "Render not found: {}",
                mp4.display()
            )));
        }
        // Automatically free Qwen3-4B worker VRAM before vision VL or post-edit rendering stages
        let vram_released = if input.vision {
            self.hub.worker().shutdown()
        } else {
            false
        };

        let mut args = vec![
            mp4.to_string_lossy().to_string(),
            "--clip-id".to_string(),
            input.clip_id.clone(),
            "--log-db".to_string(),
        ];
        if input.vision {
            args.push("--vision".to_string());
        }
        let report = self
            .hub
            .run_json_script(input.vision, "analyze_edit.py", &args)?;
        let edit_status = report
            .get("edit_status")
            .and_then(|v| v.as_str())
            .unwrap_or("UNKNOWN")
            .to_uppercase();
        let edit_score = report.get("edit_score_0_100").and_then(|v| v.as_f64());

        let vault = self.open_vault()?;
        let prior = vault.get_clip_state(&input.clip_id)?;
        let channel_id = input
            .channel_id
            .as_deref()
            .map(|s| normalize_channel_id(Some(s)))
            .or_else(|| prior.as_ref().map(|p| p.channel_id.clone()))
            .unwrap_or_else(|| "primary".to_string());

        // Auto-archive passed .mp4 outside this repo into CLIP_ML_MEDIA_ARCHIVE_DIR (for Lume Farol 3.1+/4.0)
        let mut archived_path: Option<String> = None;
        if input.archive_on_pass
            && self.policy.auto_archive_on_pass
            && (edit_status == "PASS" || edit_status == "WARN")
            && let Some(archive_base) = self.env.media_archive_dir()
        {
            // Safety invariant: never archive media inside the repository itself
            let archive_dir = if channel_id == "primary" {
                archive_base
            } else {
                archive_base.join(&channel_id)
            };
            let canon_root = fs::canonicalize(&self.root).unwrap_or_else(|_| self.root.clone());
            fs::create_dir_all(&archive_dir)?;
            let canon_arch = fs::canonicalize(&archive_dir).unwrap_or_else(|_| archive_dir.clone());
            if !canon_arch.starts_with(&canon_root) {
                let dest = archive_dir.join(format!("{}.mp4", input.clip_id));
                if fs::canonicalize(&mp4).ok().as_deref() != Some(dest.as_path()) {
                    fs::copy(&mp4, &dest)?;
                }
                archived_path = Some(dest.to_string_lossy().to_string());
            }
        }

        let run_id = input
            .run_id
            .or_else(|| prior.as_ref().and_then(|p| p.run_id.clone()));
        let pre_edit_farol = prior.as_ref().and_then(|p| p.farol_score);
        let talhe_pacing = compute_talhe_pacing_score_from_policy(&self.root, &report);
        let (stage2_fused, stage2_tier) = match (pre_edit_farol, talhe_pacing) {
            (Some(f), Some(p)) => {
                let fused = ((0.70 * f + 0.30 * p) * 10.0).round() / 10.0;
                let tier = if fused >= 70.0 {
                    "A"
                } else if fused >= 40.0 {
                    "B"
                } else {
                    "C"
                };
                (Some(fused), Some(tier.to_string()))
            }
            _ => (None, None),
        };
        let stage = match edit_status.as_str() {
            "PASS" => ClipStage::InspectedPass,
            "WARN" => ClipStage::InspectedWarn,
            _ => ClipStage::InspectedFail,
        };
        vault.upsert_clip_state(
            &input.clip_id,
            &channel_id,
            run_id.as_deref(),
            None,
            None,
            None,
            None,
            stage,
            None,
            None,
            None,
            None,
            None,
            Some(&edit_status),
            edit_score,
            archived_path.as_deref(),
            None,
        )?;
        vault.append_event(
            &channel_id,
            run_id.as_deref(),
            Some(&input.clip_id),
            prior.as_ref().and_then(|p| p.video_id.as_deref()),
            stage,
            "lume-talhe-1.1",
            &json!({
                "channel_id": channel_id,
                "edit_status": edit_status,
                "edit_score_0_100": edit_score,
                "talhe_pacing_score_0_100": talhe_pacing,
                "pre_edit_farol_score_0_100": pre_edit_farol,
                "stage2_fused_score_0_100": stage2_fused,
                "stage2_tier": stage2_tier,
                "archived_mp4_path": archived_path,
                "vision": input.vision,
            }),
        )?;

        Ok(InspectOutput {
            channel_id,
            run_id,
            clip_id: input.clip_id,
            edit_status,
            edit_score_0_100: edit_score,
            talhe_pacing_score_0_100: talhe_pacing,
            pre_edit_farol_score_0_100: pre_edit_farol,
            stage2_fused_score_0_100: stage2_fused,
            stage2_tier,
            archived_mp4_path: archived_path,
            vram_released_before_inspect: vram_released,
            report,
        })
    }

    /// 4. `record_publish`: Links remote_id + inherits Vault metadata + logs Veio selected feedback.
    pub fn record_publish(&self, input: PublishInput) -> Result<PublishOutput> {
        let vault = self.open_vault()?;
        let prior = vault.get_clip_state(&input.clip_id)?;
        let channel_id = input
            .channel_id
            .as_deref()
            .map(|s| normalize_channel_id(Some(s)))
            .or_else(|| prior.as_ref().map(|p| p.channel_id.clone()))
            .unwrap_or_else(|| "primary".to_string());
        let run_id = input
            .run_id
            .or_else(|| prior.as_ref().and_then(|p| p.run_id.clone()));
        let source_lane = input
            .source_lane
            .or_else(|| prior.as_ref().and_then(|p| p.source_lane.clone()));
        let video_id = input
            .video_id
            .or_else(|| prior.as_ref().and_then(|p| p.video_id.clone()));
        let title = input
            .title
            .or_else(|| prior.as_ref().and_then(|p| p.title.clone()));
        let duration = input
            .duration_sec
            .or_else(|| prior.as_ref().and_then(|p| p.duration_sec));

        let mut args = vec![
            "--link-post".to_string(),
            "--channel".to_string(),
            channel_id.clone(),
            "--clip-id".to_string(),
            input.clip_id.clone(),
            "--remote-id".to_string(),
            input.remote_id.clone(),
        ];
        if let Some(ref url) = input.remote_url {
            args.extend(["--remote-url".into(), url.clone()]);
        }
        if let Some(ref lane) = source_lane {
            args.extend(["--source-lane".into(), lane.clone()]);
        }
        if let Some(ref vid) = video_id {
            // YouTube IDs may start with "-", so the value must be attached to its flag.
            args.push(format!("--source-group={vid}"));
        }
        if let Some(ref t) = title {
            args.extend(["--title".into(), t.clone()]);
        }
        if let Some(d) = duration {
            args.extend(["--duration".into(), format!("{d:.1}")]);
        }

        let telemetry = self.hub.run_json_script(false, "telemetry_db.py", &args)?;

        let mut veio_fb = false;
        if let Some(ref vid) = video_id {
            let fb_args = vec![
                "--feedback".into(),
                format!("--video-id={vid}"),
                "--decision".into(),
                "selected".into(),
            ];
            if self
                .hub
                .run_json_script(false, "lume_veio.py", &fb_args)
                .is_ok()
            {
                veio_fb = true;
            }
        }

        vault.upsert_clip_state(
            &input.clip_id,
            &channel_id,
            run_id.as_deref(),
            video_id.as_deref(),
            source_lane.as_deref(),
            title.as_deref(),
            duration,
            ClipStage::Published,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&input.remote_id),
        )?;
        vault.append_event(
            &channel_id,
            run_id.as_deref(),
            Some(&input.clip_id),
            video_id.as_deref(),
            ClipStage::Published,
            "lume-orchestrator",
            &json!({
                "channel_id": channel_id,
                "remote_id": input.remote_id,
                "source_lane": source_lane,
                "veio_feedback_logged": veio_fb,
            }),
        )?;

        Ok(PublishOutput {
            channel_id,
            clip_id: input.clip_id,
            remote_id: input.remote_id,
            source_lane,
            video_id,
            veio_feedback_logged: veio_fb,
            telemetry,
        })
    }

    /// 5. `engage_queue`: Releases GPU worker VRAM cleanly -> runs Lume Faísca reply queue.
    pub fn engage_queue(&self, input: EngageInput) -> Result<Value> {
        let vram_released = self.hub.worker().shutdown();
        let mut args = vec!["--queue".to_string()];
        if let Some(ref ch) = input.channel_id {
            let norm = normalize_channel_id(Some(ch));
            args.extend(["--channel".to_string(), norm]);
        }
        if input.generate {
            args.push("--generate".to_string());
        }
        let queue = self.hub.run_json_script(false, "reply_studio.py", &args)?;
        Ok(json!({
            "channel_id": input.channel_id.as_deref().map(|s| normalize_channel_id(Some(s))).unwrap_or_else(|| "primary".to_string()),
            "vram_released_before_ollama": vram_released,
            "faisca": queue,
        }))
    }

    /// 6. `vault_overview`: Fast (<1 ms) native Rust Vault & policy inspection.
    pub fn vault_overview(
        &self,
        clip_id: Option<&str>,
        limit: usize,
        channel_id: Option<&str>,
    ) -> Result<VaultOverview> {
        let vault = self.open_vault()?;
        let recent_runs = vault.recent_runs(limit, channel_id)?;
        let clip_trace = match clip_id {
            Some(cid) => Some(vault.trace_clip(cid)?),
            None => None,
        };
        Ok(VaultOverview {
            policy: self.policy.clone(),
            worker_alive: self.hub.worker().health().is_some(),
            recent_runs,
            clip_trace,
        })
    }
}

/// Stage-2 post-render pacing & acoustic energy score (0-100) dynamically calibrated from
/// `models/edit_policy.json` empirical correlations & rules when present (falling back to
/// `compute_talhe_pacing_score` defaults when absent).
pub fn compute_talhe_pacing_score_from_policy(root: &Path, report: &Value) -> Option<f64> {
    let pol_path = root.join("models").join("edit_policy.json");
    let pol: Option<Value> = fs::read_to_string(&pol_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    compute_talhe_pacing_score_inner(report, pol.as_ref())
}

#[cfg(test)]
pub fn compute_talhe_pacing_score(report: &Value) -> Option<f64> {
    compute_talhe_pacing_score_inner(report, None)
}

fn compute_talhe_pacing_score_inner(report: &Value, policy: Option<&Value>) -> Option<f64> {
    let m = report.get("metrics")?;
    let vpm = m.get("visual_changes_per_min").and_then(|v| v.as_f64())?;
    let static_s = m.get("longest_static_shot_sec").and_then(|v| v.as_f64())?;
    let sil = m
        .get("opening_3s_silence_ratio")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.08);
    let boost = m
        .get("opening_energy_boost_db")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let rules = policy.and_then(|p| p.get("rules"));
    let max_sil = rules
        .and_then(|r| r.get("max_opening_3s_silence_ratio"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.35)
        .max(0.15);
    let max_static = rules
        .and_then(|r| r.get("max_longest_static_shot_sec_lt60"))
        .and_then(|v| v.as_f64())
        .map(|x| x + 8.0)
        .unwrap_or(25.0);

    let s_vpm = ((vpm / 14.0) * 100.0).clamp(0.0, 100.0);
    let s_static =
        ((1.0 - (static_s - 3.0) / (max_static - 3.0).max(5.0)) * 100.0).clamp(0.0, 100.0);
    let s_sil = ((1.0 - sil / (max_sil * 1.4)) * 100.0).clamp(0.0, 100.0);
    let s_boost = (((boost + 3.0) / 6.0) * 100.0).clamp(0.0, 100.0);

    let (w_vpm, w_static, w_sil, w_boost) =
        if let Some(corrs) = policy.and_then(|p| p.get("empirical_correlations")) {
            let rv = corrs
                .get("visual_changes_per_min")
                .and_then(|c| c.get("rho_views"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.13)
                .max(0.04);
            let rs = (-corrs
                .get("longest_static_shot_sec")
                .and_then(|c| c.get("rho_views"))
                .and_then(|v| v.as_f64())
                .unwrap_or(-0.06))
            .max(0.04);
            let rsil = (-corrs
                .get("opening_3s_silence_ratio")
                .and_then(|c| c.get("rho_views"))
                .and_then(|v| v.as_f64())
                .unwrap_or(-0.14))
            .max(0.04);
            let rb = corrs
                .get("opening_energy_boost_db")
                .and_then(|c| c.get("rho_views"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.23)
                .max(0.04);
            let tot = rv + rs + rsil + rb;
            (rv / tot, rs / tot, rsil / tot, rb / tot)
        } else {
            (0.35, 0.30, 0.20, 0.15)
        };

    let score = w_vpm * s_vpm + w_static * s_static + w_sil * s_sil + w_boost * s_boost;
    Some((score * 10.0).round() / 10.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage2_talhe_pacing_rewards_dynamic_cuts_and_clean_opening() {
        let strong = json!({
            "metrics": {
                "visual_changes_per_min": 14.0,
                "longest_static_shot_sec": 3.5,
                "opening_3s_silence_ratio": 0.0,
                "opening_energy_boost_db": 2.4
            }
        });
        let weak = json!({
            "metrics": {
                "visual_changes_per_min": 1.5,
                "longest_static_shot_sec": 24.0,
                "opening_3s_silence_ratio": 0.32,
                "opening_energy_boost_db": -2.5
            }
        });
        let s_hi = compute_talhe_pacing_score(&strong).unwrap();
        let s_lo = compute_talhe_pacing_score(&weak).unwrap();
        assert!(s_hi > 90.0, "expected high pacing score, got {s_hi}");
        assert!(s_lo < 15.0, "expected low pacing score, got {s_lo}");
    }
}
