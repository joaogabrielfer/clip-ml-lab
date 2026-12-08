//! Lume Harness — Unified Rust CLI Control Plane for the Lume ML Model Family.
//!
//! Architecture:
//!   - Native Rust control plane (zero external crate bloat, sub-millisecond startup, strict invariant checks)
//!   - Cleanly dispatches GPU/PyTorch workloads to `.venv/bin/python` and fast CPU scripts to `python3`
//!   - Exposes one cohesive, well-documented CLI for scouting, scoring, editing QA, replies, judging,
//!     benchmarking (`lume prova`), local web hub (`lume lab`), and gated self-improvement (`lume self-improve`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const VERSION: &str = "1.0.0";

fn find_repo_root() -> PathBuf {
    if let Ok(explicit) = env::var("LUME_REPO_ROOT") {
        let p = PathBuf::from(explicit);
        if p.join("models").join("registry.json").exists() {
            return p;
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("models").join("registry.json").exists() {
                return anc.to_path_buf();
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("models").join("registry.json").exists() {
                return anc.to_path_buf();
            }
        }
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn pick_python(root: &Path, prefer_venv: bool) -> String {
    if prefer_venv {
        let venv = root.join(".venv").join("bin").join("python");
        if venv.exists() {
            return venv.to_string_lossy().to_string();
        }
    }
    "python3".to_string()
}

fn run_py(root: &Path, prefer_venv: bool, script: &str, args: &[String]) -> i32 {
    let py = pick_python(root, prefer_venv);
    let script_path = root.join("scripts").join(script);
    let mut cmd = Command::new(&py);
    cmd.current_dir(root).arg(&script_path).args(args);
    let existing_pypath = env::var("PYTHONPATH").unwrap_or_default();
    let scripts_dir = root.join("scripts").to_string_lossy().to_string();
    let pypath = if existing_pypath.is_empty() {
        scripts_dir
    } else {
        format!("{scripts_dir}:{existing_pypath}")
    };
    cmd.env("PYTHONPATH", pypath);

    match cmd.status() {
        Ok(st) => st.code().unwrap_or(1),
        Err(err) => {
            eprintln!("lume: failed to execute `{py} {}`: {err}", script_path.display());
            1
        }
    }
}

/// Minimal string field extractor for clean status output without external crate dependencies.
fn extract_json_str(content: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let idx = content.find(&needle)?;
    let rest = &content[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let body = &after[1..];
    let end = body.find('"')?;
    Some(body[..end].to_string())
}

fn extract_json_bool(content: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{key}\"");
    let idx = content.find(&needle)?;
    let rest = &content[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if after.starts_with("true") {
        Some(true)
    } else if after.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn cmd_status(root: &Path) -> i32 {
    let reg_path = root.join("models").join("registry.json");
    let lb_path = root.join("models").join("prismbench_leaderboard.json");

    let reg = fs::read_to_string(&reg_path).unwrap_or_default();
    let family = extract_json_str(&reg, "family").unwrap_or_else(|| "Lume".into());
    let updated = extract_json_str(&reg, "updated_at_utc").unwrap_or_else(|| "unknown".into());

    println!("============================================================");
    println!("  {family} Harness v{VERSION}  —  Unified Clip ML Lab Control Plane");
    println!("============================================================");
    println!("  Workspace : {}", root.display());
    println!("  Registry  : {} (updated {})", reg_path.display(), updated);

    if let Ok(lb) = fs::read_to_string(&lb_path) {
        let bench_v = extract_json_str(&lb, "benchmark_version").unwrap_or_else(|| "Lume Prova 1.0".into());
        let champ = extract_json_str(&lb, "active_champion").unwrap_or_else(|| "lume-farol-2.1".into());
        let generated_at = extract_json_str(&lb, "generated_at_utc").unwrap_or_else(|| "—".into());
        let gates = extract_json_bool(&lb, "all_passed").unwrap_or(false);
        println!("  Benchmark : {bench_v} ({generated_at})");
        println!("  Champion  : {champ}");
        println!("  Gates     : {}", if gates { "ALL PASSED (8/8)" } else { "ACTION REQUIRED" });
    } else {
        println!("  Benchmark : not generated yet — run `lume prova`");
    }

    let venv_ok = root.join(".venv").join("bin").join("python").exists();
    let ui_ok = root.join("web").join("dist").join("index.html").exists();
    println!("  GPU Venv  : {}", if venv_ok { "ready (.venv/bin/python)" } else { "missing" });
    println!("  Web Hub   : {}", if ui_ok { "built (web/dist)" } else { "not built yet" });
    println!("============================================================");
    0
}

fn cmd_models(root: &Path) -> i32 {
    let code = r#"
import json
from pathlib import Path
reg = json.loads(Path("models/registry.json").read_text(encoding="utf-8"))
print(f"\n{reg.get('family', 'Lume')} Model Family ({len(reg.get('models', []))} models, {len(reg.get('tools', []))} tools)\n")
for section in ("models", "tools"):
    for m in reg.get(section, []):
        print(f"  {m['display_name']:<26} [{m['id']:<24}]  status={m.get('status')}")
        if m.get("cli"):
            print(f"      cli: {m['cli']}")
print("")
"#;
    let status = Command::new("python3")
        .current_dir(root)
        .args(["-c", code])
        .status();
    status.map(|s| s.code().unwrap_or(1)).unwrap_or(1)
}

fn cmd_doctor(root: &Path) -> i32 {
    println!("[lume doctor] Running repository hygiene, sterilization & zero-media audit...");
    let c1 = run_py(root, false, "audit_repo.py", &[]);
    if c1 != 0 {
        return c1;
    }
    let c2 = run_py(root, false, "cleanup_media.py", &[]);
    if c2 != 0 {
        return c2;
    }
    run_py(root, false, "storage_guard.py", &[])
}

fn cmd_self_improve(root: &Path) -> i32 {
    let steps: Vec<(&str, &str, Vec<String>)> = vec![
        ("1/7 Pre-flight storage guard", "storage_guard.py", vec![]),
        ("2/7 Grade 1d/1w prospective predictions", "prediction_tracker.py", vec!["--grade".into()]),
        ("3/7 Update Lume Crivo learned trust weights", "judge_weights.py", vec!["--update".into()]),
        ("4/7 Check Lume Talhe adaptive edit policy", "analyze_edit.py", vec!["--learn-policy".into()]),
        ("5/7 Gate-checked Lume Faisca Target Scorer", "train_reply_target.py", vec![]),
        ("6/7 Gate-checked Lume Faisca Quality Ranker", "train_reply_ranker.py", vec![]),
        ("7/7 Lume Prova 1.0 full benchmark & 8-gate verification", "prism_bench.py", vec!["--verify-gates".into()]),
    ];

    for (label, script, args) in steps {
        println!("\n[lume self-improve] {label}...");
        let rc = run_py(root, false, script, &args);
        if rc != 0 {
            eprintln!("[lume self-improve] Stopped at `{label}` (exit code {rc}).");
            return rc;
        }
    }
    println!("\n[lume self-improve] Final zero-media audit...");
    run_py(root, false, "cleanup_media.py", &[])
}

fn print_help() {
    println!(
        r#"lume {VERSION} — Unified Rust Harness for the Lume Short-Form Video ML Family

USAGE:
  lume <command> [args...]

CORE COMMANDS:
  status                 Instant overview of Champion, Lume Prova gates, and environment
  models                 List all models & tools in the Lume registry
  doctor                 Run repo audit, zero-media check, and storage guard

DISCOVERY & PRE-EDIT PIPELINE:
  scout [args...]        Lume Veio 1.0     — Discover channels/search episodes & mine peak timestamps
  scan  [args...]        Lume Bateia Scan  — <0.2s sliding-window scanner on long transcripts
  sieve [args...]        Lume Bateia 1.2   — Fast CPU coarse filter (sifts Tier C noise in <1ms)
  score [args...]        Lume Farol 2.1    — Champion GPU viral & comment-spark predictor
  duel  [args...]        Lume Quilate 1.0  — Head-to-head A/B semantic tie-breaker (GPU)
  hook  [args...]        Lume Lapida 1.0   — Grounded hook/title rewriter & EN-export advisor

POST-EDIT, ENGAGEMENT & LOCAL HUB:
  cut   [args...]        Lume Talhe 1.0    — Post-edit .mp4 pacing, audio & UI safe-zone critic
  reply [args...]        Lume Faisca 1.0   — Grounded PT-BR comment replies & Target Scorer queue
  lab   [--lan]          Lume Lab Hub      — Open unified local web hub (Modelos & Lume Prova)
  judge [--lan]          Lume Crivo 1.0    — Open human-in-the-loop judging view directly

BENCHMARKING, TELEMETRY & SELF-IMPROVEMENT:
  prova [args...]        Lume Prova 1.0    — Run 6-track zero-leakage benchmark & 8 promotion gates
  daily                  Run daily SQLite views/comments snapshot & lock 1d/1w grades
  intraday               Run 3x/day intraday snapshot & lock Lume Faisca checkpoints
  grade                  Grade logged pre-publication predictions at 1d / 1w
  harvest [args...]      Run twice-weekly corpus harvest, ephemeral ASR & comment sync
  self-improve           Run full gate-protected continuous improvement & verification cycle

EXAMPLES:
  ./lume status
  ./lume scout --mine-top 3
  ./lume score --clip-id post-210 --title "..." --transcript-file clip.txt --duration 68 --log-prediction
  ./lume cut rendered.mp4 --clip-id post-210 --log-db
  ./lume prova --verify-gates
  ./lume lab --lan"#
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
        "status" => cmd_status(root),
        "models" => cmd_models(root),
        "doctor" => cmd_doctor(root),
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
            if !full.iter().any(|a| a == "--verify-gates" || a == "--no-save") {
                full.push("--verify-gates".into());
            }
            run_py(root, false, "prism_bench.py", &full)
        }
        "lab" => {
            let mut full = vec!["--section".into(), "modelos".into()];
            full.extend_from_slice(rest);
            run_py(root, false, "judge_app.py", &full)
        }
        "judge" | "crivo" => {
            let mut full = vec!["--section".into(), "julgar".into()];
            full.extend_from_slice(rest);
            run_py(root, false, "judge_app.py", &full)
        }
        "daily" => run_py(root, false, "telemetry_db.py", &["--daily-snapshot".into()]),
        "intraday" => run_py(root, false, "telemetry_db.py", &["--intraday-snapshot".into()]),
        "grade" => run_py(root, false, "prediction_tracker.py", &["--grade".into()]),
        "harvest" => run_py(root, false, "weekly_harvest.py", rest),
        "self-improve" => cmd_self_improve(root),
        other => {
            eprintln!("lume: unknown command `{other}`. Run `lume --help` for usage.");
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

    #[test]
    fn parses_json_string_and_bool() {
        let sample = r#"{"family": "Lume", "all_passed": true, "active_champion": "lume-farol-2.1"}"#;
        assert_eq!(extract_json_str(sample, "family").as_deref(), Some("Lume"));
        assert_eq!(extract_json_str(sample, "active_champion").as_deref(), Some("lume-farol-2.1"));
        assert_eq!(extract_json_bool(sample, "all_passed"), Some(true));
        assert_eq!(extract_json_bool(sample, "missing"), None);
    }

    #[test]
    fn unknown_command_returns_2() {
        let root = find_repo_root();
        let rc = dispatch(&root, &["not-a-real-cmd".to_string()]);
        assert_eq!(rc, 2);
    }

    #[test]
    fn version_and_help_succeed() {
        let root = find_repo_root();
        assert_eq!(dispatch(&root, &["--version".to_string()]), 0);
        assert_eq!(dispatch(&root, &["--help".to_string()]), 0);
    }
}
