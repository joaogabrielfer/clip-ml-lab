use std::io::{self, BufRead, Write};
use std::path::Path;

use serde_json::{Value, json};

use crate::pipeline::{
    EngageInput, InspectInput, Orchestrator, PackageInput, PlanInput, PublishInput,
};

const PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "lume";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Returns the typed MCP tool catalog exposed by `./lume mcp`.
pub fn tool_definitions() -> Value {
    json!([
        {
            "name": "lume_plan_day",
            "description": "Start or resume a daily Lume production run: ensures warm GPU worker, runs Lume Veio 2.0 dual-head discovery (channels + catalog + PT-BR search + buzz + Empirical Bayes priors + real publish/live-end timestamps + automatic <24h next-day deferral queue), mines deduplicated <60s & >=60s peaks (captions first, ephemeral local Whisper ASR fallback when missing) with Bateia 1.3 + Farol 3.1 silver labels, and logs to The Vault. The `reach` block says how many clips to publish on each date, the source limits and how the channel is doing today (information only): follow it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "channel_id": { "type": "string", "description": "Target channel_id (default: primary; e.g. multi_voice_hub, everyday_econ_lab)" },
                    "run_id": { "type": "string", "description": "Optional session ID (default: run-YYYY-MM-DD[-channel_id])" },
                    "mine_top": { "type": "integer", "minimum": 0, "maximum": 10, "description": "Number of top ready episodes to mine peaks for (default: 3)" },
                    "warm_worker": { "type": "boolean", "description": "Ensure warm GPU worker is loaded before mining (default: true)" },
                    "no_buzz": { "type": "boolean", "description": "Disable public social buzz radar (default: false)" },
                    "embargo_hours": { "type": "number", "minimum": 0, "description": "Minimum hours after publish/live-end before cutting; younger episodes auto-queue for tomorrow (default: 24)" },
                    "whisper_fallback": { "type": "boolean", "description": "Transcribe top captionless episodes/lives locally via ephemeral faster-whisper (default: true)" }
                }
            }
        },
        {
            "name": "lume_package_clip",
            "description": "Pre-render quality gate & packaging: scores a candidate clip with Champion Lume Farol 3.1 (7-branch channel-conditioned primary/cross-creator profiles, 0-100, Tier A/B/C, 4-Beat Arc, 5-Dim Rubric, TikTok Studio FYP Gate, calibrated P>=3k breakout) and native Rust Lume Bateia 1.3, optionally rewrites titles via Lume Lapida 1.2 (reusing warm Qwen3-4B worker), MANDATORILY logs predictions to SQLite + The Vault, and blocks Tier C cuts before rendering.",
            "inputSchema": {
                "type": "object",
                "required": ["clip_id", "title", "transcript", "duration_sec"],
                "properties": {
                    "clip_id": { "type": "string", "description": "Canonical clip/folder ID (e.g. post-215-slug)" },
                    "channel_id": { "type": "string", "description": "Target channel_id (default: primary)" },
                    "title": { "type": "string", "description": "Proposed PT-BR cover title" },
                    "transcript": { "type": "string", "description": "Spoken clip transcript" },
                    "duration_sec": { "type": "number", "description": "Clip duration in seconds" },
                    "lang": { "type": "string", "description": "Language code (default: pt)" },
                    "run_id": { "type": "string" },
                    "video_id": { "type": "string", "description": "Source YouTube video ID" },
                    "source_lane": { "type": "string", "enum": ["timely_news", "personal_catalog", "debate_podcast", "social_buzz"] },
                    "rewrite_titles": { "type": "boolean", "description": "Generate Best-of-N grounded title variants via Lume Lapida 1.2 (default: false)" },
                    "warm_worker": { "type": "boolean", "description": "Auto-start warm GPU worker for ~200ms scoring (default: true)" },
                    "release_vram": { "type": "boolean", "description": "Free GPU worker VRAM immediately after scoring (default: false)" }
                }
            }
        },
        {
            "name": "lume_inspect_render",
            "description": "Post-render QA & archiving: audits rendered .mp4 with Lume Talhe 1.1 (data-learned thresholds, dead air, loudness, cuts/min, safe zones, opening-5s acoustic prosody, optional --vision VL) + native Rust Stage-2 Multimodal Fusion (70% Farol + 30% Talhe), mandatorily logs edit_metrics to SQLite + The Vault, and auto-archives passed .mp4s to CLIP_ML_MEDIA_ARCHIVE_DIR outside this repo.",
            "inputSchema": {
                "type": "object",
                "required": ["clip_id", "mp4_path"],
                "properties": {
                    "clip_id": { "type": "string" },
                    "channel_id": { "type": "string", "description": "Target channel_id (inherits Vault state if omitted; default: primary)" },
                    "mp4_path": { "type": "string", "description": "Absolute path to rendered .mp4 file" },
                    "run_id": { "type": "string" },
                    "vision": { "type": "boolean", "description": "Also run Qwen3.5-4B visual hook critique (auto-releases worker VRAM first)" },
                    "archive_on_pass": { "type": "boolean", "description": "Copy PASS/WARN render to external CLIP_ML_MEDIA_ARCHIVE_DIR (default: true)" }
                }
            }
        },
        {
            "name": "lume_record_publish",
            "description": "Close the telemetry loop after uploading: links remote_id & source_lane in SQLite, inherits Vault metadata automatically, logs Veio selected feedback for Lume Veio 2.0 training, and records the Published event in The Vault.",
            "inputSchema": {
                "type": "object",
                "required": ["clip_id", "remote_id"],
                "properties": {
                    "clip_id": { "type": "string" },
                    "channel_id": { "type": "string", "description": "Target channel_id (inherits Vault state if omitted; default: primary)" },
                    "remote_id": { "type": "string", "description": "Published TikTok/platform video ID" },
                    "remote_url": { "type": "string" },
                    "source_lane": { "type": "string", "enum": ["timely_news", "personal_catalog", "debate_podcast", "social_buzz"] },
                    "video_id": { "type": "string" },
                    "title": { "type": "string" },
                    "duration_sec": { "type": "number" },
                    "run_id": { "type": "string" }
                }
            }
        },
        {
            "name": "lume_engage_queue",
            "description": "Free GPU worker VRAM and build the daily Lume Faísca comment-reply queue (enforcing causal control_holdout safety).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "channel_id": { "type": "string", "description": "Target channel_id (default: primary)" },
                    "generate": { "type": "boolean", "description": "Generate natural PT-BR draft replies via local Ollama gemma2:9b (default: false)" }
                }
            }
        },
        {
            "name": "lume_propose_clips",
            "description": "100% local zero-token clip proposer replacing proprietary scouts: runs Veio 2.0 discovery (or explicit video_ids), exhaustively scans full transcripts across 4 scales with Bateia 1.3, snaps clip boundaries to clean PT-BR sentences/pauses, ranks with warm Champion Lume Farol 3.1 (channel-conditioned), drafts grounded titles with Lapida 1.2, and saves all Tier A/B ideas to the reusable SQLite clip_backlog.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "channel_id": { "type": "string", "description": "Target channel_id (default: primary)" },
                    "count": { "type": "integer", "minimum": 1, "maximum": 20, "description": "Number of balanced clips to propose (default: 9)" },
                    "mine_top": { "type": "integer", "minimum": 1, "maximum": 10, "description": "Top Veio episodes to scan (default: 4)" },
                    "video_ids": { "type": "array", "items": { "type": "string" }, "description": "Optional explicit YouTube video IDs to mine instead of full Veio discovery" },
                    "rewrite_titles": { "type": "boolean", "description": "Generate grounded PT-BR titles via warm Lapida 1.2 (default: true)" }
                }
            }
        },
        {
            "name": "lume_backlog",
            "description": "Read or claim Farol 3.1-ranked unused clip ideas from the persistent SQLite clip_backlog (populated by local Lume Propose runs and weekly Sonnet Low audits).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "channel_id": { "type": "string", "description": "Target channel_id (default: primary)" },
                    "bucket": { "type": "string", "enum": ["lt60", "ge60"], "description": "Optional duration bucket filter" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Max items to return (default: 20)" },
                    "claim_backlog_id": { "type": "string", "description": "Optional backlog_id to mark claimed" },
                    "clip_id": { "type": "string", "description": "Canonical clip_id when claiming a backlog item" }
                }
            }
        },
        {
            "name": "lume_vault_trace",
            "description": "Inspect The Vault (<1ms native Rust SQLite read): returns current hot policy, GPU worker status, recent production runs, and optional full event history for a specific clip_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "channel_id": { "type": "string", "description": "Optional channel_id filter for recent runs (omit or 'all' for all channels)" },
                    "clip_id": { "type": "string", "description": "Optional clip_id to trace full lifecycle events" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Recent runs to list (default: 10)" }
                }
            }
        }
    ])
}

/// Handles a single JSON-RPC 2.0 MCP message; returns `None` for notifications that need no reply.
pub fn handle_message(root: &Path, msg: &Value) -> Option<Value> {
    let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let id = msg.get("id").cloned();

    // JSON-RPC notifications have no `id`
    if id.is_none() || method.starts_with("notifications/") {
        return None;
    }
    let id = id.unwrap();

    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": { "tools": {} },
                "serverInfo": { "name": SERVER_NAME, "version": SERVER_VERSION }
            }
        })),
        "ping" => Some(json!({ "jsonrpc": "2.0", "id": id, "result": {} })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": tool_definitions() }
        })),
        "tools/call" => {
            let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
            let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let orch = Orchestrator::new(root);
            let call_res = dispatch_tool(&orch, tool_name, args);
            match call_res {
                Ok(val) => {
                    let pretty =
                        serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": pretty }],
                            "isError": false
                        }
                    }))
                }
                Err(err) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": format!("lume error: {err}") }],
                        "isError": true
                    }
                })),
            }
        }
        other => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": format!("Method not found: {other}") }
        })),
    }
}

fn dispatch_tool(orch: &Orchestrator, name: &str, args: Value) -> crate::error::Result<Value> {
    match name {
        "lume_plan_day" => {
            let input: PlanInput = serde_json::from_value(args)?;
            orch.plan_day(input)
        }
        "lume_package_clip" => {
            let input: PackageInput = serde_json::from_value(args)?;
            Ok(serde_json::to_value(orch.package_clip(input)?)?)
        }
        "lume_inspect_render" => {
            let input: InspectInput = serde_json::from_value(args)?;
            Ok(serde_json::to_value(orch.inspect_render(input)?)?)
        }
        "lume_record_publish" => {
            let input: PublishInput = serde_json::from_value(args)?;
            Ok(serde_json::to_value(orch.record_publish(input)?)?)
        }
        "lume_engage_queue" => {
            let input: EngageInput = serde_json::from_value(args)?;
            orch.engage_queue(input)
        }
        "lume_propose_clips" => {
            let _ = orch
                .hub
                .worker()
                .ensure_running(&orch.root, orch.policy.worker_idle_timeout_sec);
            let mut cli = vec!["--mode".to_string(), "propose".to_string()];
            if let Some(ch) = args.get("channel_id").and_then(|v| v.as_str()) {
                cli.push("--channel".into());
                cli.push(ch.into());
            }
            if let Some(c) = args.get("count").and_then(|v| v.as_u64()) {
                cli.push("--count".into());
                cli.push(c.to_string());
            }
            if let Some(m) = args.get("mine_top").and_then(|v| v.as_u64()) {
                cli.push("--mine-top".into());
                cli.push(m.to_string());
            }
            if let Some(arr) = args.get("video_ids").and_then(|v| v.as_array()) {
                for v in arr {
                    if let Some(s) = v.as_str() {
                        cli.push(format!("--video-id={s}"));
                    }
                }
            }
            if args.get("rewrite_titles").and_then(|v| v.as_bool()) == Some(false) {
                cli.push("--no-titles".into());
            }
            orch.hub.run_json_script(false, "lume_propose.py", &cli)
        }
        "lume_backlog" => {
            let mut cli = vec!["--mode".to_string(), "backlog".to_string()];
            if let Some(ch) = args.get("channel_id").and_then(|v| v.as_str()) {
                cli.push("--channel".into());
                cli.push(ch.into());
            }
            if let Some(b) = args.get("bucket").and_then(|v| v.as_str()) {
                cli.push("--bucket".into());
                cli.push(b.into());
            }
            if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                cli.push("--limit".into());
                cli.push(l.to_string());
            }
            if let Some(bid) = args.get("claim_backlog_id").and_then(|v| v.as_str()) {
                cli.push("--claim".into());
                cli.push(bid.into());
                if let Some(cid) = args.get("clip_id").and_then(|v| v.as_str()) {
                    cli.push("--clip-id".into());
                    cli.push(cid.into());
                }
            }
            orch.hub.run_json_script(false, "lume_propose.py", &cli)
        }
        "lume_vault_trace" => {
            let clip_id = args.get("clip_id").and_then(|v| v.as_str());
            let channel_id = args.get("channel_id").and_then(|v| v.as_str());
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
            Ok(serde_json::to_value(
                orch.vault_overview(clip_id, limit, channel_id)?,
            )?)
        }
        other => Err(crate::error::LumeError::NotFound(format!(
            "Unknown MCP tool: {other}"
        ))),
    }
}

/// Runs the newline-delimited JSON-RPC 2.0 MCP server over stdio.
pub fn run_stdio_server(root: &Path) -> i32 {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(trimmed) {
            Ok(msg) => handle_message(root, &msg),
            Err(e) => Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": format!("Parse error: {e}") }
            })),
        };
        if let Some(r) = resp
            && let Ok(out) = serde_json::to_string(&r)
        {
            let _ = writeln!(stdout, "{out}");
            let _ = stdout.flush();
        }
    }
    0
}
