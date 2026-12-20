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

use models::{ModelHub, venv_python};
use pipeline::{EngageInput, InspectInput, Orchestrator, PackageInput, PlanInput, PublishInput};

const VERSION: &str = env!("CARGO_PKG_VERSION");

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

fn cmd_fast_score(root: &Path, args: &[String]) -> i32 {
    let mut title = String::new();
    let mut transcript = String::new();
    let mut duration_sec: f64 = 60.0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--title" if i + 1 < args.len() => {
                title = args[i + 1].clone();
                i += 2;
            }
            "--transcript" if i + 1 < args.len() => {
                transcript = args[i + 1].clone();
                i += 2;
            }
            "--transcript-file" if i + 1 < args.len() => {
                transcript = fs::read_to_string(&args[i + 1]).unwrap_or_default();
                i += 2;
            }
            "--duration" if i + 1 < args.len() => {
                duration_sec = args[i + 1].parse::<f64>().unwrap_or(60.0);
                i += 2;
            }
            unknown => {
                eprintln!("lume: unknown or incomplete flag `{unknown}`");
                return 2;
            }
        }
    }
    if transcript.trim().is_empty() {
        eprintln!("Usage: ./lume fast-score --title \"...\" --transcript \"...\" [--duration 60]");
        return 2;
    }
    let hub = ModelHub::new(root, policy::LumePolicy::load(root));
    print_json_result(hub.bateia_score(&title, &transcript, duration_sec))
}

fn cmd_plan(root: &Path, args: &[String]) -> i32 {
    let mut channel_id = None;
    let mut run_id = None;
    let mut mine_top = None;
    let mut warm_worker = true;
    let mut no_buzz = false;
    let mut embargo_hours = None;
    let mut whisper_fallback = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--channel" if i + 1 < args.len() => {
                channel_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--run-id" if i + 1 < args.len() => {
                run_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--mine-top" if i + 1 < args.len() => {
                mine_top = args[i + 1].parse::<usize>().ok();
                i += 2;
            }
            "--embargo-hours" if i + 1 < args.len() => {
                embargo_hours = args[i + 1].parse::<f64>().ok();
                i += 2;
            }
            "--no-worker" => {
                warm_worker = false;
                i += 1;
            }
            "--no-buzz" => {
                no_buzz = true;
                i += 1;
            }
            "--no-whisper-fallback" => {
                whisper_fallback = false;
                i += 1;
            }
            unknown => {
                eprintln!("lume: unknown or incomplete flag `{unknown}`");
                return 2;
            }
        }
    }
    let orch = Orchestrator::new(root);
    print_json_result(orch.plan_day(PlanInput {
        channel_id,
        run_id,
        mine_top,
        warm_worker,
        no_buzz,
        embargo_hours,
        whisper_fallback,
    }))
}

fn cmd_package(root: &Path, args: &[String]) -> i32 {
    let mut clip_id = String::new();
    let mut channel_id = None;
    let mut title = String::new();
    let mut transcript = String::new();
    let mut duration_sec: f64 = 60.0;
    let mut lang = "pt".to_string();
    let mut run_id = None;
    let mut video_id = None;
    let mut source_lane = None;
    let mut rewrite_titles = false;
    let mut warm_worker = true;
    let mut release_vram = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--clip-id" if i + 1 < args.len() => {
                clip_id = args[i + 1].clone();
                i += 2;
            }
            "--channel" if i + 1 < args.len() => {
                channel_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--title" if i + 1 < args.len() => {
                title = args[i + 1].clone();
                i += 2;
            }
            "--transcript" if i + 1 < args.len() => {
                transcript = args[i + 1].clone();
                i += 2;
            }
            "--transcript-file" if i + 1 < args.len() => {
                match fs::read_to_string(&args[i + 1]) {
                    Ok(content) => transcript = content,
                    Err(err) => {
                        eprintln!(
                            "lume package: failed to read --transcript-file `{}`: {err}",
                            args[i + 1]
                        );
                        return 2;
                    }
                }
                i += 2;
            }
            "--duration" if i + 1 < args.len() => {
                match args[i + 1].parse::<f64>() {
                    Ok(d) if d.is_finite() && d > 0.0 => duration_sec = d,
                    _ => {
                        eprintln!(
                            "lume package: invalid --duration `{}` (expected positive number)",
                            args[i + 1]
                        );
                        return 2;
                    }
                }
                i += 2;
            }
            "--lang" if i + 1 < args.len() => {
                lang = args[i + 1].clone();
                i += 2;
            }
            "--run-id" if i + 1 < args.len() => {
                run_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--video-id" | "--source-group" if i + 1 < args.len() => {
                video_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--source-lane" if i + 1 < args.len() => {
                source_lane = Some(args[i + 1].clone());
                i += 2;
            }
            "--rewrite-titles" => {
                rewrite_titles = true;
                i += 1;
            }
            "--no-worker" => {
                warm_worker = false;
                i += 1;
            }
            "--release-vram" => {
                release_vram = true;
                i += 1;
            }
            unknown => {
                eprintln!("lume package: unknown or incomplete flag `{unknown}`");
                return 2;
            }
        }
    }
    if clip_id.is_empty() || transcript.trim().is_empty() {
        eprintln!(
            "Usage: ./lume package --clip-id <id> --title \"...\" --transcript-file clip.txt --duration 65 [--video-id <yt>] [--source-lane <lane>] [--rewrite-titles] [--release-vram]"
        );
        return 2;
    }
    let orch = Orchestrator::new(root);
    print_json_result(orch.package_clip(PackageInput {
        clip_id,
        channel_id,
        title,
        transcript,
        duration_sec,
        lang,
        run_id,
        video_id,
        source_lane,
        rewrite_titles,
        warm_worker,
        release_vram,
    }))
}

fn cmd_inspect(root: &Path, args: &[String]) -> i32 {
    let mut clip_id = String::new();
    let mut channel_id = None;
    let mut mp4_path = String::new();
    let mut run_id = None;
    let mut vision = false;
    let mut archive_on_pass = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--clip-id" if i + 1 < args.len() => {
                clip_id = args[i + 1].clone();
                i += 2;
            }
            "--channel" if i + 1 < args.len() => {
                channel_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--run-id" if i + 1 < args.len() => {
                run_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--vision" => {
                vision = true;
                i += 1;
            }
            "--no-archive" => {
                archive_on_pass = false;
                i += 1;
            }
            other if !other.starts_with("--") && mp4_path.is_empty() => {
                mp4_path = other.to_string();
                i += 1;
            }
            unknown => {
                eprintln!("lume: unknown or incomplete flag `{unknown}`");
                return 2;
            }
        }
    }
    if clip_id.is_empty() || mp4_path.is_empty() {
        eprintln!(
            "Usage: ./lume inspect <clip.mp4> --clip-id <id> [--channel <id>] [--vision] [--no-archive]"
        );
        return 2;
    }
    let orch = Orchestrator::new(root);
    print_json_result(orch.inspect_render(InspectInput {
        clip_id,
        channel_id,
        mp4_path,
        run_id,
        vision,
        archive_on_pass,
    }))
}

fn cmd_publish(root: &Path, args: &[String]) -> i32 {
    let mut clip_id = String::new();
    let mut channel_id = None;
    let mut remote_id = String::new();
    let mut remote_url = None;
    let mut source_lane = None;
    let mut video_id = None;
    let mut title = None;
    let mut duration_sec = None;
    let mut run_id = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--clip-id" if i + 1 < args.len() => {
                clip_id = args[i + 1].clone();
                i += 2;
            }
            "--channel" if i + 1 < args.len() => {
                channel_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--remote-id" if i + 1 < args.len() => {
                remote_id = args[i + 1].clone();
                i += 2;
            }
            "--remote-url" if i + 1 < args.len() => {
                remote_url = Some(args[i + 1].clone());
                i += 2;
            }
            "--source-lane" if i + 1 < args.len() => {
                source_lane = Some(args[i + 1].clone());
                i += 2;
            }
            "--video-id" | "--source-group" if i + 1 < args.len() => {
                video_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--title" if i + 1 < args.len() => {
                title = Some(args[i + 1].clone());
                i += 2;
            }
            "--duration" if i + 1 < args.len() => {
                duration_sec = args[i + 1].parse::<f64>().ok();
                i += 2;
            }
            "--run-id" if i + 1 < args.len() => {
                run_id = Some(args[i + 1].clone());
                i += 2;
            }
            unknown => {
                eprintln!("lume: unknown or incomplete flag `{unknown}`");
                return 2;
            }
        }
    }
    if clip_id.is_empty() || remote_id.is_empty() {
        eprintln!(
            "Usage: ./lume publish --clip-id <id> --remote-id <id> [--channel <id>] [--source-lane <lane>] [--video-id <yt>]"
        );
        return 2;
    }
    let orch = Orchestrator::new(root);
    print_json_result(orch.record_publish(PublishInput {
        clip_id,
        channel_id,
        remote_id,
        remote_url,
        source_lane,
        video_id,
        title,
        duration_sec,
        run_id,
    }))
}

fn cmd_engage(root: &Path, args: &[String]) -> i32 {
    let mut channel_id = None;
    let mut generate = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--channel" if i + 1 < args.len() => {
                channel_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--generate" => {
                generate = true;
                i += 1;
            }
            unknown => {
                eprintln!("lume: unknown or incomplete flag `{unknown}`");
                return 2;
            }
        }
    }
    let orch = Orchestrator::new(root);
    print_json_result(orch.engage_queue(EngageInput {
        channel_id,
        generate,
    }))
}

fn cmd_vault(root: &Path, args: &[String]) -> i32 {
    let mut clip_id: Option<String> = None;
    let mut channel_id: Option<String> = None;
    let mut limit: usize = 10;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--clip-id" if i + 1 < args.len() => {
                clip_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--channel" if i + 1 < args.len() => {
                channel_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--limit" if i + 1 < args.len() => {
                limit = args[i + 1].parse().unwrap_or(10);
                i += 2;
            }
            unknown => {
                eprintln!("lume: unknown or incomplete flag `{unknown}`");
                return 2;
            }
        }
    }
    let orch = Orchestrator::new(root);
    print_json_result(orch.vault_overview(clip_id.as_deref(), limit, channel_id.as_deref()))
}

fn cmd_doctor(root: &Path) -> i32 {
    println!("[lume doctor] Running repository hygiene, sterilization & zero-media audit...");
    let r1 = run_py(root, false, "audit_repo.py", &[]);
    let r2 = run_py(root, false, "storage_guard.py", &[]);
    if r1 != 0 { r1 } else { r2 }
}

fn cmd_check(root: &Path) -> i32 {
    println!("[lume check] 1/3 Repository audit...");
    let r1 = run_py(root, false, "audit_repo.py", &[]);
    if r1 != 0 {
        return r1;
    }

    println!("[lume check] 2/3 Python pytest suite...");
    let r2 = run_cmd(root, "python3", &["-m", "pytest", "-q"]);
    if r2 != 0 {
        return r2;
    }

    println!("[lume check] 3/3 Rust harness tests...");
    run_cmd(
        root,
        "cargo",
        &["test", "--manifest-path", "harness/Cargo.toml"],
    )
}

fn cmd_clean(root: &Path) -> i32 {
    println!("[lume clean] Purging forbidden/temporary media & Python caches...");
    let r1 = run_py(root, false, "storage_guard.py", &["--purge".into()]);
    let _ = run_cmd(
        root,
        "sh",
        &[
            "-c",
            "find scripts tests -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true",
        ],
    );
    r1
}

fn cmd_self_improve(root: &Path, args: &[String]) -> i32 {
    let mut train_challenger = false;
    let mut challenger_script = "train_lume_farol_3_1.py".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--train-challenger" => {
                train_challenger = true;
                i += 1;
            }
            "--challenger-script" if i + 1 < args.len() => {
                challenger_script = args[i + 1].clone();
                train_challenger = true;
                i += 2;
            }
            unknown => {
                eprintln!("lume self-improve: unknown or incomplete flag `{unknown}`");
                return 2;
            }
        }
    }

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

fn print_help() {
    println!(
        r#"Lume Harness v{VERSION} — Type-Safe Rust ML Orchestrator & MCP Server

USAGE:
  ./lume <command> [args...]

UNIFIED ORCHESTRATOR (Single Front Door for Agents & Humans):
  mcp                    Start native Rust stdio MCP server (8 typed workflow tools)
  plan       [args...]   Start daily run: warm GPU worker -> Veio discovery + Farol mining -> Vault
  propose    [args...]   100% local scout & clip proposer: sentence-snapped Bateia -> Farol 3.1 -> Lapida 1.2 -> Backlog
  backlog    [args...]   Inspect/claim Farol-ranked reusable video backlog (SQLite + staging JSON)
  scout-audit [args...]  Weekly Sonnet Low head-to-head benchmark & miss-audit logger (saves winners to Backlog)
  package    [args...]   Pre-render gate: Farol 3.1 + Bateia 1.3 + optional Lapida 1.2 + MANDATORY DB log
  inspect    [args...]   Post-render QA: Talhe 1.1 + Stage-2 Fusion + prosody_json + DB log + auto-archive .mp4
  publish    [args...]   Close loop: link remote_id + inherit Vault state + log Veio selected feedback
  engage     [args...]   Free GPU VRAM -> Lume Faisca daily comment-reply queue (control_holdout safe)
  vault      [args...]   Inspect The Vault (<1ms native SQLite: policy, runs & per-clip event trace)

HUB & OVERVIEW:
  web   [--lan]          Launch local web dashboard (Benchmarks, Models, Logs, Roadmap, Julgar)
  judge [--lan]          Jump straight into the human-in-the-loop judging view
  status                 Instant overview of Harness Policy, Champion, Gates & GPU Worker
  models                 List all Lume models & planned roadmap from models/registry.json
  channels [--channel]   List or inspect configured multi-channel profiles (data/channels.json)

DIRECT MODEL TOOLS:
  scout      [args...]   Lume Veio 2.0     — Dual-head discovery, real dates, 24h queue & Whisper fallback
  scan       [args...]   Lume Bateia Scan  — <0.2s sliding-window scanner on long transcripts
  fast-score [args...]   Lume Bateia Rust  — <0.1ms native Rust scorer (zero Python startup!)
  sieve      [args...]   Lume Bateia 1.3   — Teacher-distilled CPU filter (proposals, SRT, A/B)
  score      [args...]   Lume Farol 3.1    — Champion 7-branch channel-conditioned GPU predictor + Studio FYP Gate
  worker     [--port]    Warm GPU daemon   — Keeps Qwen3-4B loaded in VRAM (Farol 3.1 + Lapida 1.2)
  duel       [args...]   Lume Quilate 1.1  — Head-to-head A/B semantic tie-breaker (GPU)
  hook       [args...]   Lume Lapida 1.2   — Grounded hook/title writer & triage (warm Qwen3-4B worker)
  cut        [args...]   Lume Talhe 1.1    — Data-learned post-edit .mp4 pacing, audio & prosody critic
  reply      [args...]   Lume Faisca 1.0   — Grounded PT-BR comment replies & Target Scorer queue

BENCHMARKING, CLOUD & CI:
  bench        [args...] Evaluation suite  — 7-track zero-leakage benchmark & 9 promotion gates
  cloud        [args...] Modal GPU Teacher — Extract 8B/35B embeddings on free $30/mo Modal tier
  cloud-eval   [args...] Cloud Bake-Off    — Zero-leakage multi-teacher distillation evaluator
  disagreement [args...] PMDC sampler      — Highest-disagreement pairs (Farol vs Bateia)
  self-improve [--train-challenger] [--challenger-script <name.py>]
                         Full gate-protected continuous improvement cycle (stages challenger in data/challengers/)
  check                  Run full CI suite (audit + pytest + cargo test)
  doctor                 Run repo hygiene, sterilization & storage guard checks
  clean                  Purge caches & verify zero residual media files
  daily | intraday | grade | harvest       Telemetry snapshot, grading & twice-weekly harvest
  studio-ingest <file> | curves            Ingest TikTok Studio retention/active-hours & show curves"#
    );
}

fn dispatch(root: &Path, args: &[String]) -> i32 {
    if args.is_empty() {
        print_help();
        return 0;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    match cmd {
        "-h" | "--help" | "help" => {
            print_help();
            0
        }
        "-V" | "--version" | "version" => {
            println!("lume {VERSION}");
            0
        }
        // Unified Orchestrator & MCP Server
        "mcp" => mcp::run_stdio_server(root),
        "plan" => cmd_plan(root, rest),
        "propose" => {
            if !rest.iter().any(|a| a == "--no-gpu") {
                let orch = Orchestrator::new(root);
                let _ = orch
                    .hub
                    .worker()
                    .ensure_running(root, orch.policy.worker_idle_timeout_sec);
            }
            let mut full = vec!["--mode".into(), "propose".into()];
            full.extend_from_slice(rest);
            run_py(root, false, "lume_propose.py", &full)
        }
        "backlog" => {
            let mut full = vec!["--mode".into(), "backlog".into()];
            full.extend_from_slice(rest);
            run_py(root, false, "lume_propose.py", &full)
        }
        "scout-audit" => {
            let is_history = rest.iter().any(|a| a == "--history");
            if !is_history && !rest.iter().any(|a| a == "--no-gpu") {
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
            for a in rest {
                if a != "--history" {
                    full.push(a.clone());
                }
            }
            run_py(root, false, "lume_propose.py", &full)
        }
        "package" => cmd_package(root, rest),
        "inspect" => cmd_inspect(root, rest),
        "publish" => cmd_publish(root, rest),
        "engage" => cmd_engage(root, rest),
        "vault" => cmd_vault(root, rest),
        // Hub & Hygiene
        "status" => cmd_status(root),
        "models" => cmd_models(root),
        "channels" => run_py(root, false, "channels_config.py", rest),
        "doctor" => cmd_doctor(root),
        "check" => cmd_check(root),
        "audit" => run_py(root, false, "audit_repo.py", rest),
        "test" => run_cmd(root, "python3", &["-m", "pytest", "-q"]),
        "clean" => cmd_clean(root),
        // Direct Model Tools
        "fast-score" => cmd_fast_score(root, rest),
        "worker" => run_py(root, true, "lume_worker.py", rest),
        "cloud" => cmd_cloud(root, rest),
        "cloud-eval" => run_py(root, false, "eval_cloud_teacher.py", rest),
        "disagreement" | "pmdc" => run_py(root, false, "lume_disagreement.py", rest),
        "scout" | "veio" => run_py(root, false, "lume_veio.py", rest),
        "scan" => run_py(root, false, "scan_transcript.py", rest),
        "sieve" | "bateia" => {
            let mut full = vec!["--model".into(), "models/ranker_v2.json".into()];
            full.extend_from_slice(rest);
            run_py(root, false, "score_candidates.py", &full)
        }
        "score" | "farol" => run_py(root, true, "score_v2_0.py", rest),
        "duel" | "quilate" => run_py(root, true, "judge_v3.py", rest),
        "hook" | "lapida" => run_py(root, false, "hook_studio.py", rest),
        "cut" | "talhe" => run_py(root, false, "analyze_edit.py", rest),
        "reply" | "faisca" => run_py(root, false, "reply_studio.py", rest),
        "prova" | "bench" => {
            let mut full = rest.to_vec();
            if !full
                .iter()
                .any(|a| a == "--verify-gates" || a == "--no-save")
            {
                full.push("--verify-gates".into());
            }
            run_py(root, false, "prism_bench.py", &full)
        }
        "web" | "lab" => {
            let mut full = vec!["--section".into(), "modelos".into()];
            full.extend_from_slice(rest);
            run_py(root, false, "judge_app.py", &full)
        }
        "judge" | "crivo" => {
            let mut full = vec!["--section".into(), "julgar".into()];
            full.extend_from_slice(rest);
            run_py(root, false, "judge_app.py", &full)
        }
        "daily" => {
            let mut full = vec!["--daily-snapshot".into()];
            full.extend_from_slice(rest);
            run_py(root, false, "telemetry_db.py", &full)
        }
        "intraday" => {
            let mut full = vec!["--intraday-snapshot".into()];
            full.extend_from_slice(rest);
            run_py(root, false, "telemetry_db.py", &full)
        }
        "studio-ingest" => {
            let mut full = Vec::new();
            if let Some(first) = rest.first()
                && !first.starts_with("--")
            {
                full.push("--ingest-studio".into());
            }
            full.extend_from_slice(rest);
            run_py(root, false, "telemetry_db.py", &full)
        }
        "curves" => {
            let mut full = vec!["--view-curves".into()];
            full.extend_from_slice(rest);
            run_py(root, false, "telemetry_db.py", &full)
        }
        "grade" => run_py(root, false, "prediction_tracker.py", &["--grade".into()]),
        "harvest" => run_py(root, false, "weekly_harvest.py", rest),
        "self-improve" => cmd_self_improve(root, rest),
        other => {
            eprintln!("lume: unknown command `{other}`. Run `./lume --help` for usage.");
            2
        }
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
        v.record_prediction("clip_1", "lume-farol-3.0", 82.4, "A", Some(2.5))
            .unwrap();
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
}
