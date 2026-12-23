mod error;
mod mcp;
mod models;
mod pipeline;
mod policy;
mod vault;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::error::ErrorKind;
use clap::{Args, CommandFactory, Parser, Subcommand};

use models::{ModelHub, venv_python};
use pipeline::{EngageInput, InspectInput, Orchestrator, PackageInput, PlanInput, PublishInput};

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Parser, Debug)]
#[command(
    name = "lume",
    version = VERSION,
    about = "Lume Harness — Type-Safe Rust ML Orchestrator, Vault & MCP Server",
    disable_help_subcommand = false
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Args, Debug)]
struct PassthroughArgs {
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    args: Vec<String>,
}

#[derive(Args, Debug)]
struct FastScoreArgs {
    #[arg(long, default_value = "")]
    title: String,
    #[arg(long, default_value = "")]
    transcript: String,
    #[arg(long)]
    transcript_file: Option<String>,
    #[arg(long, default_value_t = 60.0)]
    duration: f64,
}

#[derive(Args, Debug)]
struct PlanArgs {
    #[arg(long)]
    channel: Option<String>,
    #[arg(long)]
    run_id: Option<String>,
    #[arg(long)]
    mine_top: Option<usize>,
    #[arg(long)]
    embargo_hours: Option<f64>,
    #[arg(long)]
    no_worker: bool,
    #[arg(long)]
    no_buzz: bool,
    #[arg(long)]
    no_whisper_fallback: bool,
}

#[derive(Args, Debug)]
struct PackageArgs {
    #[arg(long)]
    clip_id: String,
    #[arg(long)]
    channel: Option<String>,
    #[arg(long, default_value = "")]
    title: String,
    #[arg(long, default_value = "")]
    transcript: String,
    #[arg(long)]
    transcript_file: Option<String>,
    #[arg(long, default_value_t = 60.0)]
    duration: f64,
    #[arg(long, default_value = "pt")]
    lang: String,
    #[arg(long)]
    run_id: Option<String>,
    #[arg(long, alias = "source-group", allow_hyphen_values = true)]
    video_id: Option<String>,
    #[arg(long)]
    source_lane: Option<String>,
    #[arg(long)]
    rewrite_titles: bool,
    #[arg(long)]
    no_worker: bool,
    #[arg(long)]
    release_vram: bool,
}

#[derive(Args, Debug)]
struct InspectArgs {
    mp4_path: String,
    #[arg(long)]
    clip_id: String,
    #[arg(long)]
    channel: Option<String>,
    #[arg(long)]
    run_id: Option<String>,
    #[arg(long)]
    vision: bool,
    #[arg(long)]
    no_archive: bool,
}

#[derive(Args, Debug)]
struct PublishArgs {
    #[arg(long)]
    clip_id: String,
    #[arg(long)]
    channel: Option<String>,
    #[arg(long)]
    remote_id: String,
    #[arg(long)]
    remote_url: Option<String>,
    #[arg(long)]
    source_lane: Option<String>,
    #[arg(long, alias = "source-group", allow_hyphen_values = true)]
    video_id: Option<String>,
    #[arg(long)]
    title: Option<String>,
    #[arg(long)]
    duration: Option<f64>,
    #[arg(long)]
    run_id: Option<String>,
}

#[derive(Args, Debug)]
struct EngageArgs {
    #[arg(long)]
    channel: Option<String>,
    #[arg(long)]
    generate: bool,
}

#[derive(Args, Debug)]
struct VaultArgs {
    #[arg(long)]
    clip_id: Option<String>,
    #[arg(long)]
    channel: Option<String>,
    #[arg(long, default_value_t = 10)]
    limit: usize,
}

#[derive(Args, Debug)]
struct SelfImproveArgs {
    #[arg(long)]
    train_challenger: bool,
    #[arg(long)]
    challenger_script: Option<String>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Print harness version
    Version,
    /// Start native Rust stdio MCP server (8 typed workflow tools)
    Mcp,
    /// Start daily run: warm GPU worker -> Veio discovery + Farol mining -> Vault
    Plan(PlanArgs),
    /// Today's reach plan: posts per day, channel heat & source limits (--evaluate heat|volume)
    Reach(PassthroughArgs),
    /// 100% local scout & clip proposer: sentence-snapped Bateia -> Farol -> Lapida -> Backlog
    Propose(PassthroughArgs),
    /// Inspect/claim Farol-ranked reusable video backlog (SQLite + staging JSON)
    Backlog(PassthroughArgs),
    /// Weekly Sonnet Low head-to-head benchmark & miss-audit logger
    ScoutAudit(PassthroughArgs),
    /// Pre-render gate: Farol + Bateia + optional Lapida + MANDATORY DB log
    Package(PackageArgs),
    /// Post-render QA: Talhe + Stage-2 Fusion + prosody_json + DB log + auto-archive .mp4
    Inspect(InspectArgs),
    /// Close loop: link remote_id + inherit Vault state + log Veio selected feedback
    Publish(PublishArgs),
    /// Free GPU VRAM -> Lume Faisca daily comment-reply queue (control_holdout safe)
    Engage(EngageArgs),
    /// Inspect The Vault (<1ms native SQLite: policy, runs & per-clip event trace)
    Vault(VaultArgs),
    /// Instant overview of Harness Policy, Champion, Gates & GPU Worker
    Status,
    /// List all Lume models & planned roadmap from models/registry.json
    Models,
    /// List or inspect configured multi-channel profiles (data/channels.json)
    Channels(PassthroughArgs),
    /// Run repo hygiene, sterilization & storage guard checks
    Doctor,
    /// Run full CI suite (audit + pytest + cargo test + real GPU worker startup)
    Check,
    /// Run repository integrity & sterilization audit
    Audit(PassthroughArgs),
    /// Run Python pytest suite
    Test,
    /// Purge caches & verify zero residual media files
    Clean,
    /// Lume Bateia Rust — <0.1ms native Rust scorer (zero Python startup!)
    FastScore(FastScoreArgs),
    /// Warm GPU daemon — Keeps Qwen3-4B loaded in VRAM (Farol + Lapida)
    Worker(PassthroughArgs),
    /// Modal GPU Teacher — Extract 8B/30B/35B embeddings on Modal cloud
    Cloud(PassthroughArgs),
    /// Cloud Bake-Off — Zero-leakage multi-teacher distillation evaluator
    CloudEval(PassthroughArgs),
    /// PMDC sampler — Highest-disagreement pairs (Farol vs Bateia)
    #[command(alias = "pmdc")]
    Disagreement(PassthroughArgs),
    /// Lume Veio — Dual-head discovery, real dates, 24h queue & Whisper fallback
    #[command(alias = "veio")]
    Scout(PassthroughArgs),
    /// Lume Bateia Scan — <0.2s sliding-window scanner on long transcripts
    Scan(PassthroughArgs),
    /// Lume Bateia — Teacher-distilled CPU filter (proposals, SRT, A/B)
    #[command(alias = "bateia")]
    Sieve(PassthroughArgs),
    /// Lume Farol — Champion local GPU viral predictor
    #[command(alias = "farol")]
    Score(PassthroughArgs),
    /// Lume Quilate — Head-to-head A/B semantic tie-breaker (GPU)
    #[command(alias = "quilate")]
    Duel(PassthroughArgs),
    /// Lume Lapida — Grounded hook/title writer & triage
    #[command(alias = "lapida")]
    Hook(PassthroughArgs),
    /// Lume Talhe — Data-learned post-edit .mp4 pacing, audio & prosody critic
    #[command(alias = "talhe")]
    Cut(PassthroughArgs),
    /// Lume Faisca — Grounded PT-BR comment replies & Target Scorer queue
    #[command(alias = "faisca")]
    Reply(PassthroughArgs),
    /// PrismBench 2.1 multi-track evaluation suite & promotion gates
    #[command(alias = "prova")]
    Bench(PassthroughArgs),
    /// Launch local web dashboard (Benchmarks, Models, Logs, Roadmap, Julgar)
    #[command(alias = "lab")]
    Web(PassthroughArgs),
    /// Jump straight into the human-in-the-loop judging view
    #[command(alias = "crivo")]
    Judge(PassthroughArgs),
    /// Daily telemetry snapshot & 1d/1w prediction grading
    Daily(PassthroughArgs),
    /// Intraday early-velocity telemetry snapshot
    Intraday(PassthroughArgs),
    /// Ingest TikTok Studio retention & active-hours analytics
    StudioIngest(PassthroughArgs),
    /// Show weekly views trajectory, retention coverage & audience peak hours
    Curves(PassthroughArgs),
    /// Grade matured predictions
    Grade,
    /// Twice-weekly external harvest & dataset refresh
    Harvest(PassthroughArgs),
    /// Full gate-protected continuous improvement cycle
    SelfImprove(SelfImproveArgs),
}

fn find_repo_root() -> PathBuf {
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("models").join("registry.json").exists() {
                return anc.to_path_buf();
            }
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("models").join("registry.json").exists() {
                return anc.to_path_buf();
            }
        }
        return cwd;
    }
    PathBuf::from(".")
}

fn run_cmd(root: &Path, bin: &str, args: &[&str]) -> i32 {
    match Command::new(bin).current_dir(root).args(args).status() {
        Ok(st) => st.code().unwrap_or(1),
        Err(e) => {
            eprintln!("lume: failed to run `{bin}`: {e}");
            1
        }
    }
}

fn run_py(root: &Path, use_venv: bool, script: &str, extra: &[String]) -> i32 {
    let bin = if use_venv {
        venv_python(root).to_string_lossy().to_string()
    } else {
        "python3".to_string()
    };
    let script_path = root.join("scripts").join(script);
    if !script_path.exists() {
        eprintln!("lume: script not found: {}", script_path.display());
        return 1;
    }
    let mut args = vec![script_path.to_string_lossy().to_string()];
    args.extend_from_slice(extra);
    match Command::new(&bin).current_dir(root).args(&args).status() {
        Ok(st) => st.code().unwrap_or(1),
        Err(e) => {
            eprintln!("lume: failed to launch `{bin}`: {e}");
            1
        }
    }
}

fn print_json_result<T: serde::Serialize>(res: error::Result<T>) -> i32 {
    match res {
        Ok(val) => {
            match serde_json::to_string_pretty(&val) {
                Ok(s) => println!("{s}"),
                Err(e) => {
                    eprintln!("lume: json serialize error: {e}");
                    return 1;
                }
            }
            0
        }
        Err(e) => {
            eprintln!("lume: {e}");
            1
        }
    }
}

fn cmd_status(root: &Path) -> i32 {
    let orch = Orchestrator::new(root);
    let reg = orch.hub.load_registry().ok();
    let lb = orch.hub.load_leaderboard().ok();
    let worker = orch.hub.worker().health();
    let venv_ok = root.join(".venv").join("bin").join("python").exists();
    let web_built = root.join("web").join("dist").join("index.html").exists();

    println!("============================================================");
    println!("  Lume Harness v{VERSION}  —  Type-Safe Rust ML Orchestrator");
    println!("============================================================");
    println!("  Workspace : {}", root.display());
    println!(
        "  Policy    : {} (block Tier C: {}, ceiling: {}/day)",
        orch.policy.policy_version,
        orch.policy.block_tier_c_before_render,
        orch.policy.daily_clip_ceiling
    );
    if let Some(r) = reg {
        println!(
            "  Registry  : {} models (updated {})",
            r.models.len(),
            r.updated_at_utc
        );
    }
    if let Some(l) = lb {
        println!(
            "  Benchmark : {} ({})",
            l.benchmark_version, l.generated_at_utc
        );
        println!("  Champion  : {}", l.active_champion);
        let g_tot = l.promotion_gates.gates.len();
        let g_ok = l.promotion_gates.gates.values().filter(|&&v| v).count();
        println!(
            "  Gates     : {}",
            if l.promotion_gates.all_passed {
                format!("ALL PASSED ({g_ok}/{g_tot})")
            } else {
                format!("CHECK REQUIRED ({g_ok}/{g_tot})")
            }
        );
    }
    match worker {
        Some(h) => println!(
            "  GPU Worker: WARM ({}, {} reqs served)",
            h.model_version, h.requests_served
        ),
        None => println!("  GPU Worker: idle/off (auto-starts on `./lume plan` or `package`)"),
    }
    println!(
        "  GPU Venv  : {}",
        if venv_ok {
            "ready (.venv/bin/python)"
        } else {
            "missing"
        }
    );
    println!(
        "  Web UI    : {}",
        if web_built {
            "built (run `./lume web`)"
        } else {
            "not built"
        }
    );
    println!("  MCP Server: `./lume mcp` (8 typed tools over stdio JSON-RPC 2.0)");
    println!("============================================================");
    0
}

fn cmd_models(root: &Path) -> i32 {
    let orch = Orchestrator::new(root);
    match orch.hub.load_registry() {
        Ok(reg) => {
            println!(
                "Lume Model Family ({} active/historical entries):\n",
                reg.models.len()
            );
            for m in &reg.models {
                println!(
                    "  {:<24} [{:<22}]  {:<18}  {}",
                    m.display_name,
                    m.id,
                    m.status,
                    m.cli.as_deref().unwrap_or("-")
                );
            }
            if !reg.planned_versions.is_empty() {
                println!("\nPlanned / Backlog:");
                for pv in &reg.planned_versions {
                    println!(
                        "  - {:<34} ({}) — {}",
                        pv.display_name, pv.target_window, pv.upgrade
                    );
                }
            }
            0
        }
        Err(e) => {
            eprintln!("lume models: {e}");
            1
        }
    }
}

fn cmd_fast_score(root: &Path, args: FastScoreArgs) -> i32 {
    let transcript = if let Some(path) = args.transcript_file {
        fs::read_to_string(&path).unwrap_or_default()
    } else {
        args.transcript
    };
    if transcript.trim().is_empty() {
        eprintln!("Usage: ./lume fast-score --title \"...\" --transcript \"...\" [--duration 60]");
        return 2;
    }
    let hub = ModelHub::new(root, policy::LumePolicy::load(root));
    print_json_result(hub.bateia_score(&args.title, &transcript, args.duration))
}

fn cmd_plan(root: &Path, args: PlanArgs) -> i32 {
    let orch = Orchestrator::new(root);
    print_json_result(orch.plan_day(PlanInput {
        channel_id: args.channel,
        run_id: args.run_id,
        mine_top: args.mine_top,
        warm_worker: !args.no_worker,
        no_buzz: args.no_buzz,
        embargo_hours: args.embargo_hours,
        whisper_fallback: !args.no_whisper_fallback,
    }))
}

fn cmd_package(root: &Path, args: PackageArgs) -> i32 {
    if !args.duration.is_finite() || args.duration <= 0.0 {
        eprintln!(
            "lume package: invalid --duration `{}` (expected positive number)",
            args.duration
        );
        return 2;
    }
    let transcript = if let Some(path) = args.transcript_file {
        match fs::read_to_string(&path) {
            Ok(content) => content,
            Err(err) => {
                eprintln!("lume package: failed to read --transcript-file `{path}`: {err}");
                return 2;
            }
        }
    } else {
        args.transcript
    };
    if args.clip_id.is_empty() || transcript.trim().is_empty() {
        eprintln!(
            "Usage: ./lume package --clip-id <id> --title \"...\" --transcript-file clip.txt --duration 65 [--video-id <yt>] [--source-lane <lane>] [--rewrite-titles] [--release-vram]"
        );
        return 2;
    }
    let orch = Orchestrator::new(root);
    print_json_result(orch.package_clip(PackageInput {
        clip_id: args.clip_id,
        channel_id: args.channel,
        title: args.title,
        transcript,
        duration_sec: args.duration,
        lang: args.lang,
        run_id: args.run_id,
        video_id: args.video_id,
        source_lane: args.source_lane,
        rewrite_titles: args.rewrite_titles,
        warm_worker: !args.no_worker,
        release_vram: args.release_vram,
    }))
}

fn cmd_inspect(root: &Path, args: InspectArgs) -> i32 {
    let orch = Orchestrator::new(root);
    print_json_result(orch.inspect_render(InspectInput {
        clip_id: args.clip_id,
        channel_id: args.channel,
        mp4_path: args.mp4_path,
        run_id: args.run_id,
        vision: args.vision,
        archive_on_pass: !args.no_archive,
    }))
}

fn cmd_publish(root: &Path, args: PublishArgs) -> i32 {
    let orch = Orchestrator::new(root);
    print_json_result(orch.record_publish(PublishInput {
        clip_id: args.clip_id,
        channel_id: args.channel,
        remote_id: args.remote_id,
        remote_url: args.remote_url,
        source_lane: args.source_lane,
        video_id: args.video_id,
        title: args.title,
        duration_sec: args.duration,
        run_id: args.run_id,
    }))
}

fn cmd_engage(root: &Path, args: EngageArgs) -> i32 {
    let orch = Orchestrator::new(root);
    print_json_result(orch.engage_queue(EngageInput {
        channel_id: args.channel,
        generate: args.generate,
    }))
}

fn cmd_vault(root: &Path, args: VaultArgs) -> i32 {
    let orch = Orchestrator::new(root);
    print_json_result(orch.vault_overview(
        args.clip_id.as_deref(),
        args.limit,
        args.channel.as_deref(),
    ))
}

fn cmd_doctor(root: &Path) -> i32 {
    println!("[lume doctor] Running repository hygiene, sterilization & zero-media audit...");
    let r1 = run_py(root, false, "audit_repo.py", &[]);
    let r2 = run_py(root, false, "storage_guard.py", &[]);
    if r1 != 0 { r1 } else { r2 }
}

fn cmd_check(root: &Path) -> i32 {
    println!("[lume check] 1/4 Repository audit...");
    let r1 = run_py(root, false, "audit_repo.py", &[]);
    if r1 != 0 {
        return r1;
    }

    println!("[lume check] 2/4 Python pytest suite...");
    let r2 = run_cmd(root, "python3", &["-m", "pytest", "-q"]);
    if r2 != 0 {
        return r2;
    }

    println!("[lume check] 3/4 Rust harness tests...");
    let r3 = run_cmd(
        root,
        "cargo",
        &["test", "--manifest-path", "harness/Cargo.toml"],
    );
    if r3 != 0 {
        return r3;
    }

    println!(
        "[lume check] 4/4 Real GPU worker startup (skipped when the GPU is absent or busy)..."
    );
    run_py(root, false, "smoke_worker.py", &[])
}

fn cmd_clean(root: &Path) -> i32 {
    println!("[lume clean] Purging forbidden/temporary media & Python caches...");
    let r1 = run_py(root, false, "storage_guard.py", &["--purge".into()]);
    let _ = run_cmd(
        root,
        "sh",
        &[
            "-c",
            "find lume_core scripts tests -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true",
        ],
    );
    r1
}

fn cmd_self_improve(root: &Path, args: SelfImproveArgs) -> i32 {
    let train_challenger = args.train_challenger || args.challenger_script.is_some();
    let challenger_script = args
        .challenger_script
        .unwrap_or_else(|| "train_lume_farol_3_1.py".to_string());

    println!("[lume self-improve] Step 1/5: Syncing telemetry & grading 1d/1w predictions...");
    let r1a = run_py(root, false, "telemetry_db.py", &["--daily-snapshot".into()]);
    if r1a != 0 {
        eprintln!("[lume self-improve] Step 1a (telemetry_db.py) failed with exit {r1a}.");
        return r1a;
    }
    let r1b = run_py(root, false, "lume_veio.py", &["--grade-outcomes".into()]);
    if r1b != 0 {
        eprintln!("[lume self-improve] Step 1b (lume_veio.py) failed with exit {r1b}.");
        return r1b;
    }

    println!(
        "[lume self-improve] Step 2/5: Refreshing local Qwen3-4B embeddings, 4-beat arc & viral rubric..."
    );
    let r2 = run_py(root, true, "extract_farol3_features.py", &[]);
    if r2 != 0 {
        eprintln!("[lume self-improve] Step 2 (extract_farol3_features.py) failed with exit {r2}.");
        return r2;
    }

    println!("[lume self-improve] Step 3/5: Auditing PMDC high-disagreement pairs...");
    let r3 = run_py(
        root,
        false,
        "lume_disagreement.py",
        &["--top".into(), "5".into()],
    );
    if r3 != 0 {
        eprintln!("[lume self-improve] Step 3 (lume_disagreement.py) failed with exit {r3}.");
        return r3;
    }

    if train_challenger {
        let staged_dir = root.join("data").join("challengers");
        if let Err(err) = fs::create_dir_all(&staged_dir) {
            eprintln!("[lume self-improve] Failed to create data/challengers/: {err}");
            return 1;
        }
        let script_path = root.join("scripts").join(&challenger_script);
        if !script_path.exists() {
            eprintln!(
                "[lume self-improve] Challenger script not found: {}",
                script_path.display()
            );
            return 2;
        }
        println!(
            "[lume self-improve] Step 3.5/5: Training staged challenger via scripts/{challenger_script} -> data/challengers/ (active models/ untouched)..."
        );
        let staged_out = staged_dir
            .join(format!(
                "challenger_{}.json",
                challenger_script.trim_end_matches(".py")
            ))
            .to_string_lossy()
            .to_string();
        let rc = run_py(
            root,
            true,
            &challenger_script,
            &["--out".into(), staged_out, "--no-promote".into()],
        );
        if rc != 0 {
            eprintln!("[lume self-improve] Challenger training failed with exit {rc}.");
            return rc;
        }
    }

    println!("[lume self-improve] Step 4/5: Running PrismBench benchmark & promotion gates...");
    let r4 = run_py(root, false, "prism_bench.py", &["--verify-gates".into()]);
    if r4 != 0 {
        eprintln!("[lume self-improve] Promotion gates failed — keeping current Champion.");
        return r4;
    }

    println!("[lume self-improve] Step 5/5: Running repository hygiene check...");
    cmd_doctor(root)
}

fn cmd_cloud(root: &Path, args: &[String]) -> i32 {
    let venv_modal = root.join(".venv").join("bin").join("modal");
    let modal_bin = if venv_modal.exists() {
        venv_modal.to_string_lossy().to_string()
    } else {
        "modal".to_string()
    };
    let mut cmd_args = vec!["run".to_string(), "scripts/modal_teacher.py".to_string()];
    cmd_args.extend_from_slice(args);
    match Command::new(&modal_bin)
        .current_dir(root)
        .args(&cmd_args)
        .status()
    {
        Ok(st) => st.code().unwrap_or(1),
        Err(_) => {
            eprintln!(
                "Modal CLI not found. One-time setup:\n  .venv/bin/pip install modal && .venv/bin/modal setup"
            );
            1
        }
    }
}

fn dispatch(root: &Path, args: &[String]) -> i32 {
    if args.is_empty() {
        let _ = Cli::command().print_help();
        println!();
        return 0;
    }

    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push("lume".to_string());
    argv.extend_from_slice(args);

    let cli = match Cli::try_parse_from(&argv) {
        Ok(c) => c,
        Err(e) => {
            let kind = e.kind();
            let _ = e.print();
            return match kind {
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => 0,
                _ => 2,
            };
        }
    };

    let Some(cmd) = cli.command else {
        let _ = Cli::command().print_help();
        println!();
        return 0;
    };

    match cmd {
        Commands::Version => {
            println!("lume {VERSION}");
            0
        }
        Commands::Mcp => mcp::run_stdio_server(root),
        Commands::Plan(a) => cmd_plan(root, a),
        Commands::Reach(p) => run_py(root, false, "channel_reach.py", &p.args),
        Commands::Propose(p) => {
            if !p.args.iter().any(|a| a == "--no-gpu") {
                let orch = Orchestrator::new(root);
                let _ = orch
                    .hub
                    .worker()
                    .ensure_running(root, orch.policy.worker_idle_timeout_sec);
            }
            let mut full = vec!["--mode".into(), "propose".into()];
            full.extend_from_slice(&p.args);
            run_py(root, false, "lume_propose.py", &full)
        }
        Commands::Backlog(p) => {
            let mut full = vec!["--mode".into(), "backlog".into()];
            full.extend_from_slice(&p.args);
            run_py(root, false, "lume_propose.py", &full)
        }
        Commands::ScoutAudit(p) => {
            let is_history = p.args.iter().any(|a| a == "--history");
            if !is_history && !p.args.iter().any(|a| a == "--no-gpu") {
                let orch = Orchestrator::new(root);
                let _ = orch
                    .hub
                    .worker()
                    .ensure_running(root, orch.policy.worker_idle_timeout_sec);
            }
            let mut full = vec![
                "--mode".into(),
                if is_history { "audit-history" } else { "audit" }.into(),
            ];
            for a in &p.args {
                if a != "--history" {
                    full.push(a.clone());
                }
            }
            run_py(root, false, "lume_propose.py", &full)
        }
        Commands::Package(a) => cmd_package(root, a),
        Commands::Inspect(a) => cmd_inspect(root, a),
        Commands::Publish(a) => cmd_publish(root, a),
        Commands::Engage(a) => cmd_engage(root, a),
        Commands::Vault(a) => cmd_vault(root, a),
        Commands::Status => cmd_status(root),
        Commands::Models => cmd_models(root),
        Commands::Channels(p) => run_py(root, false, "channels_config.py", &p.args),
        Commands::Doctor => cmd_doctor(root),
        Commands::Check => cmd_check(root),
        Commands::Audit(p) => run_py(root, false, "audit_repo.py", &p.args),
        Commands::Test => run_cmd(root, "python3", &["-m", "pytest", "-q"]),
        Commands::Clean => cmd_clean(root),
        Commands::FastScore(a) => cmd_fast_score(root, a),
        Commands::Worker(p) => run_py(root, true, "lume_worker.py", &p.args),
        Commands::Cloud(p) => cmd_cloud(root, &p.args),
        Commands::CloudEval(p) => run_py(root, false, "eval_cloud_teacher.py", &p.args),
        Commands::Disagreement(p) => run_py(root, false, "lume_disagreement.py", &p.args),
        Commands::Scout(p) => run_py(root, false, "lume_veio.py", &p.args),
        Commands::Scan(p) => run_py(root, false, "scan_transcript.py", &p.args),
        Commands::Sieve(p) => {
            let mut full = vec!["--model".into(), "models/ranker_v2.json".into()];
            full.extend_from_slice(&p.args);
            run_py(root, false, "score_candidates.py", &full)
        }
        Commands::Score(p) => run_py(root, true, "score_v2_0.py", &p.args),
        Commands::Duel(p) => run_py(root, true, "judge_v3.py", &p.args),
        Commands::Hook(p) => run_py(root, false, "hook_studio.py", &p.args),
        Commands::Cut(p) => run_py(root, false, "analyze_edit.py", &p.args),
        Commands::Reply(p) => run_py(root, false, "reply_studio.py", &p.args),
        Commands::Bench(p) => {
            let mut full = p.args.clone();
            if !full
                .iter()
                .any(|a| a == "--verify-gates" || a == "--no-save")
            {
                full.push("--verify-gates".into());
            }
            run_py(root, false, "prism_bench.py", &full)
        }
        Commands::Web(p) => {
            let mut full = vec!["--section".into(), "modelos".into()];
            full.extend_from_slice(&p.args);
            run_py(root, false, "judge_app.py", &full)
        }
        Commands::Judge(p) => {
            let mut full = vec!["--section".into(), "julgar".into()];
            full.extend_from_slice(&p.args);
            run_py(root, false, "judge_app.py", &full)
        }
        Commands::Daily(p) => {
            let mut full = vec!["--daily-snapshot".into()];
            full.extend_from_slice(&p.args);
            run_py(root, false, "telemetry_db.py", &full)
        }
        Commands::Intraday(p) => {
            let mut full = vec!["--intraday-snapshot".into()];
            full.extend_from_slice(&p.args);
            run_py(root, false, "telemetry_db.py", &full)
        }
        Commands::StudioIngest(p) => {
            let mut full = Vec::new();
            if let Some(first) = p.args.first()
                && !first.starts_with("--")
            {
                full.push("--ingest-studio".into());
            }
            full.extend_from_slice(&p.args);
            run_py(root, false, "telemetry_db.py", &full)
        }
        Commands::Curves(p) => {
            let mut full = vec!["--view-curves".into()];
            full.extend_from_slice(&p.args);
            run_py(root, false, "telemetry_db.py", &full)
        }
        Commands::Grade => run_py(root, false, "prediction_tracker.py", &["--grade".into()]),
        Commands::Harvest(p) => run_py(root, false, "weekly_harvest.py", &p.args),
        Commands::SelfImprove(a) => cmd_self_improve(root, a),
    }
}

fn main() -> ExitCode {
    let root = find_repo_root();
    let args: Vec<String> = env::args().skip(1).collect();
    let rc = dispatch(&root, &args);
    ExitCode::from(rc as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use vault::{ClipStage, Vault};

    #[test]
    fn loads_hot_policy_and_registry() {
        let root = find_repo_root();
        let pol = policy::LumePolicy::load(&root);
        assert_eq!(pol.policy_version, "lume-policy-2.0");
        assert!(pol.block_tier_c_before_render);
        let hub = ModelHub::new(&root, pol);
        let reg = hub.load_registry().expect("registry.json loads cleanly");
        assert_eq!(reg.family, "Lume");
        assert!(reg.models.iter().any(|m| m.id == "lume-farol-3.1"));
    }

    #[test]
    fn native_rust_bateia_scores_clip() {
        let root = find_repo_root();
        let hub = ModelHub::new(&root, policy::LumePolicy::load(&root));
        let sc = hub
            .bateia_score(
                "Salário de R$ 1.500 ou FIFA?",
                "Eu prefiro discutir o salário de R$ 1.500 no mercado do que jogar FIFA, você concorda ou discorda?",
                65.0,
            )
            .expect("Bateia native Rust scoring succeeds");
        assert_eq!(sc.engine, "rust-native");
        assert!(sc.model_version.starts_with("lume-bateia-"));
        assert!(sc.viral_score_0_100 >= 0.0 && sc.viral_score_0_100 <= 100.0);
    }

    #[test]
    fn vault_lifecycle_roundtrip() {
        let tmp = env::temp_dir().join(format!("lume_vault_test_{}.db", std::process::id()));
        let _ = fs::remove_file(&tmp);
        let v = Vault::open(&tmp).expect("open temp vault");
        v.ensure_run(
            "run-test-1",
            "primary",
            "lume-policy-2.0",
            Some(&json!({"k": 1})),
        )
        .unwrap();
        v.ensure_run("run-test-2", "multi_voice_hub", "lume-policy-2.0", None)
            .unwrap();
        v.record_prediction("clip_1", "primary", "lume-farol-3.0", 82.4, "A", Some(2.5))
            .unwrap();
        v.record_prediction(
            "clip_hub_1",
            "multi_voice_hub",
            "lume-farol-3.1",
            78.2,
            "A",
            None,
        )
        .unwrap();
        let hub_ch: String = rusqlite::Connection::open(&tmp)
            .unwrap()
            .query_row(
                "SELECT channel_id FROM predictions WHERE clip_id = 'clip_hub_1' AND model_version = 'lume-farol-3.1'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(hub_ch, "multi_voice_hub");
        v.upsert_clip_state(
            "clip_1",
            "primary",
            Some("run-test-1"),
            Some("yt123456789"),
            Some("debate_podcast"),
            Some("Test clip"),
            Some(68.0),
            ClipStage::Packaged,
            Some("lume-farol-3.0"),
            Some(82.4),
            Some("A"),
            Some(0.091),
            Some(74.0),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        v.append_event(
            "primary",
            Some("run-test-1"),
            Some("clip_1"),
            Some("yt123456789"),
            ClipStage::Packaged,
            "test",
            &json!({"ok": true}),
        )
        .unwrap();

        let trace = v.trace_clip("clip_1").unwrap();
        assert_eq!(trace.events.len(), 1);
        assert_eq!(trace.state.as_ref().unwrap().stage, "packaged");
        assert_eq!(trace.state.as_ref().unwrap().channel_id, "primary");
        assert_eq!(
            trace.state.as_ref().unwrap().farol_tier.as_deref(),
            Some("A")
        );
        assert_eq!(v.recent_runs(5, None).unwrap().len(), 2);
        assert_eq!(v.recent_runs(5, Some("multi_voice_hub")).unwrap().len(), 1);
        assert_eq!(
            v.count_run_packaged_clips("run-test-1", "primary").unwrap(),
            (1, 1)
        );
        assert_eq!(
            v.count_run_packaged_clips("run-test-1", "multi_voice_hub")
                .unwrap(),
            (0, 0)
        );
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn native_rust_bateia_matches_python_golden_fixture() {
        let root = find_repo_root();
        let hub = ModelHub::new(&root, policy::LumePolicy::load(&root));
        let fixture_path = root
            .join("tests")
            .join("fixtures")
            .join("bateia_parity_golden.json");
        let raw = fs::read_to_string(&fixture_path).expect("golden parity fixture exists");
        let cases: Vec<serde_json::Value> = serde_json::from_str(&raw).expect("valid golden JSON");
        assert!(!cases.is_empty());
        for c in cases {
            let name = c["name"].as_str().unwrap();
            let title = c["title"].as_str().unwrap();
            let transcript = c["transcript"].as_str().unwrap();
            let duration_sec = c["duration_sec"].as_f64().unwrap();
            let expected_raw = c["expected_raw_score"].as_f64().unwrap();
            let expected_pct = c["expected_viral_score_0_100"].as_f64().unwrap();
            let expected_tier = c["expected_tier"].as_str().unwrap();

            let sc = hub
                .bateia_score(title, transcript, duration_sec)
                .expect("Bateia native Rust scoring succeeds");
            assert!(
                (sc.raw_score - expected_raw).abs() < 1e-3,
                "{name}: raw_score drift rust={} vs python={expected_raw}",
                sc.raw_score
            );
            assert!(
                (sc.viral_score_0_100 - expected_pct).abs() < 1e-4,
                "{name}: score drift rust={} vs python={expected_pct}",
                sc.viral_score_0_100
            );
            assert_eq!(sc.tier, expected_tier, "{name}: tier mismatch");
        }
    }

    #[test]
    fn mcp_protocol_initialize_list_and_vault_call() {
        let tmp_root = env::temp_dir().join(format!("lume_mcp_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(tmp_root.join("data")).unwrap();
        let _ = Vault::open(&tmp_root.join("data").join("clip_telemetry.db")).unwrap();

        let init = mcp::handle_message(
            &tmp_root,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
        )
        .expect("initialize replies");
        assert_eq!(init["result"]["serverInfo"]["name"], "lume");

        let list = mcp::handle_message(
            &tmp_root,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        )
        .expect("tools/list replies");
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 8);
        assert!(tools.iter().any(|t| t["name"] == "lume_package_clip"));
        assert!(tools.iter().any(|t| t["name"] == "lume_propose_clips"));
        assert!(tools.iter().any(|t| t["name"] == "lume_backlog"));

        let call = mcp::handle_message(
            &tmp_root,
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "lume_vault_trace", "arguments": { "limit": 3 } }
            }),
        )
        .expect("tools/call replies");
        assert_eq!(call["result"]["isError"], false);

        let notif = mcp::handle_message(
            &tmp_root,
            &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        );
        assert!(notif.is_none());
        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn parse_trailing_json_handles_logs_and_rejects_malformed() {
        let with_logs = "Loading weights...\n{\"ok\": true, \"score\": 71.5}\n";
        let v: serde_json::Value =
            models::parse_trailing_json(with_logs).expect("valid trailing json");
        assert_eq!(v["ok"], true);
        assert_eq!(v["score"], 71.5);

        let bad = "Traceback (most recent call last):\nRuntimeError: boom";
        assert!(models::parse_trailing_json::<serde_json::Value>(bad).is_err());
    }

    #[test]
    fn unknown_command_and_help_behave() {
        let root = find_repo_root();
        assert_eq!(dispatch(&root, &["not-a-real-cmd".into()]), 2);
        assert_eq!(
            dispatch(&root, &["self-improve".into(), "--bad-flag".into()]),
            2
        );
        assert_eq!(dispatch(&root, &["--version".into()]), 0);
        assert_eq!(dispatch(&root, &["--help".into()]), 0);
    }

    #[test]
    fn clap_parses_typed_and_passthrough_subcommands() {
        let cli = Cli::try_parse_from([
            "lume",
            "package",
            "--clip-id",
            "c1",
            "--title",
            "Test",
            "--transcript",
            "Texto de teste",
            "--duration",
            "65",
            "--source-group",
            "yt123",
            "--rewrite-titles",
            "--release-vram",
        ])
        .expect("package flags parse");
        match cli.command {
            Some(Commands::Package(a)) => {
                assert_eq!(a.clip_id, "c1");
                assert_eq!(a.video_id.as_deref(), Some("yt123"));
                assert!(a.rewrite_titles);
                assert!(a.release_vram);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let publish = Cli::try_parse_from([
            "lume",
            "publish",
            "--clip-id",
            "c1",
            "--remote-id",
            "7",
            "--video-id",
            "-Ab1",
        ])
        .expect("video IDs may start with a dash");
        match publish.command {
            Some(Commands::Publish(a)) => assert_eq!(a.video_id.as_deref(), Some("-Ab1")),
            other => panic!("unexpected command: {other:?}"),
        }

        let alias_cli =
            Cli::try_parse_from(["lume", "farol", "--probe", "models/lume_farol_3_1.json"])
                .expect("farol alias parses passthrough args");
        match alias_cli.command {
            Some(Commands::Score(p)) => {
                assert_eq!(p.args, vec!["--probe", "models/lume_farol_3_1.json"]);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
