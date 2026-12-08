//! Lume Harness 1.1 — Single Unified Rust CLI Control Plane for the Lume ML Family.
//!
//! Co-optimized hybrid architecture:
//!   - Native Rust control plane (<1ms startup, zero external crate bloat)
//!   - Native Rust sub-millisecond `Lume Bateia` scorer (`lume fast-score`)
//!   - Transparent warm GPU worker (`lume worker` -> ~200ms `Lume Farol 2.1` scoring)
//!   - One single CLI replacing Makefile, ./judge, ./lab, and scattered scripts:
//!     `./lume web`, `./lume scout`, `./lume score`, `./lume cut`, `./lume prova`,
//!     `./lume check`, `./lume clean`, `./lume self-improve`, `./lume doctor`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

const VERSION: &str = "1.1.0";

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

fn run_cmd(root: &Path, program: &str, args: &[&str]) -> i32 {
    match Command::new(program).current_dir(root).args(args).status() {
        Ok(st) => st.code().unwrap_or(1),
        Err(err) => {
            eprintln!("lume: failed to run `{program}`: {err}");
            1
        }
    }
}

// --- Minimal zero-dependency JSON field readers -----------------------------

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

fn extract_json_f64_array(content: &str, key: &str) -> Option<Vec<f64>> {
    let needle = format!("\"{key}\"");
    let idx = content.find(&needle)?;
    let rest = &content[idx + needle.len()..];
    let lb = rest.find('[')?;
    let rb = rest[lb..].find(']')?;
    let body = &rest[lb + 1..lb + rb];
    let mut vals = Vec::new();
    for tok in body.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(v) = t.parse::<f64>() {
            vals.push(v);
        }
    }
    Some(vals)
}

fn extract_json_str_array(content: &str, key: &str) -> Option<Vec<String>> {
    let needle = format!("\"{key}\"");
    let idx = content.find(&needle)?;
    let rest = &content[idx + needle.len()..];
    let lb = rest.find('[')?;
    let rb = rest[lb..].find(']')?;
    let body = &rest[lb + 1..lb + rb];
    let mut vals = Vec::new();
    for tok in body.split(',') {
        let t = tok.trim().trim_matches('"');
        if !t.is_empty() {
            vals.push(t.to_string());
        }
    }
    Some(vals)
}

fn extract_json_f64(content: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\"");
    let idx = content.find(&needle)?;
    let rest = &content[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != 'e' && c != 'E' && c != '+')
        .unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

// --- Native Rust sub-millisecond Lume Bateia scorer -------------------------

fn count_phrase_hits(text_l: &str, phrases: &[&str]) -> f64 {
    phrases.iter().filter(|p| text_l.contains(**p)).count() as f64
}

fn native_feature_value(name: &str, title: &str, transcript: &str, duration_sec: f64) -> Option<f64> {
    let words: Vec<&str> = transcript.split_whitespace().collect();
    let f5_words: Vec<&str> = words.iter().take(18).copied().collect();
    let f5 = f5_words.join(" ");
    let f5_l = f5.to_lowercase();
    let full_l = format!("{} {}", title.to_lowercase(), transcript.to_lowercase());
    let n_words = words.len() as f64;
    let avg_word_len = if words.is_empty() {
        0.0
    } else {
        words.iter().map(|w| w.chars().filter(|c| c.is_alphanumeric()).count() as f64).sum::<f64>() / n_words
    };
    let has_num_f5 = if f5.chars().any(|c| c.is_ascii_digit()) { 1.0 } else { 0.0 };
    let has_q_f5 = if f5.contains('?') { 1.0 } else { 0.0 };
    let has_money = if full_l.contains("r$") || full_l.contains("dólar") || full_l.contains("salário") || full_l.contains("bilh") || full_l.contains("milh") {
        1.0
    } else {
        0.0
    };
    let pop_hits = count_phrase_hits(&full_l, &["fifa", "playstation", "xbox", "netflix", "futebol", "flamengo", "corinthians", "iphone", "mc ", "funk", "rap", "novela", "bbb", "anime"]);
    let dry_jargon = count_phrase_hits(&full_l, &["epistemol", "ontol", "hermenêut", "dialétic", "fenomenol", "neoliberal", "hegemoni", "paradigma", "metodolog", "infraestrutura", "superestrutura", "burocrac", "institucional"]);
    let starts_filler = if ["então", "bom", "olha", "tipo", "assim", "né", "eh", "ah", "cara"]
        .iter()
        .any(|p| f5_l.starts_with(p))
    {
        1.0
    } else {
        0.0
    };
    let opinion_hits = count_phrase_hits(&full_l, &["eu acho", "eu prefiro", "não tem como", "absurdo", "verdade", "mentira", "concordo", "discordo", "pior", "melhor", "errado", "certo"]);
    let binary_debate = if full_l.contains(" ou ") && (full_l.contains('?') || opinion_hits > 0.0) { 1.0 } else { 0.0 };
    let everyday = count_phrase_hits(&full_l, &["trabalho", "aluguel", "mercado", "ônibus", "salário", "escola", "hospital", "fila", "conta", "supermercado", "café", "arroz", "feijão"]);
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

fn cmd_fast_score(root: &Path, args: &[String]) -> i32 {
    let t0 = Instant::now();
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
            _ => i += 1,
        }
    }
    if transcript.trim().is_empty() {
        eprintln!("Usage: lume fast-score --title \"...\" --transcript \"...\" [--duration 68]");
        return 2;
    }

    let model_path = root.join("models").join("ranker_v2.json");
    let raw_json = match fs::read_to_string(&model_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("lume fast-score: cannot read {}: {e}", model_path.display());
            return 1;
        }
    };

    let feats = extract_json_str_array(&raw_json, "feature_names").unwrap_or_default();
    let meds = extract_json_f64_array(&raw_json, "medians").unwrap_or_default();
    let means = extract_json_f64_array(&raw_json, "means").unwrap_or_default();
    let stds = extract_json_f64_array(&raw_json, "stds").unwrap_or_default();
    let weights = extract_json_f64_array(&raw_json, "weights").unwrap_or_default();
    let oof = extract_json_f64_array(&raw_json, "oof_sorted_scores").unwrap_or_default();
    let tier_a = extract_json_f64(&raw_json, "tier_a_min_raw").unwrap_or(0.02);
    let tier_b = extract_json_f64(&raw_json, "tier_b_min_raw").unwrap_or(-0.02);

    let mut raw_score = 0.0_f64;
    for (idx, fname) in feats.iter().enumerate() {
        let med = *meds.get(idx).unwrap_or(&0.0);
        let val = native_feature_value(fname, &title, &transcript, duration_sec).unwrap_or(med);
        let mu = *means.get(idx).unwrap_or(&0.0);
        let sd = *stds.get(idx).unwrap_or(&1.0);
        let z = (val - mu) / if sd.abs() < 1e-8 { 1.0 } else { sd };
        let w = *weights.get(idx).unwrap_or(&0.0);
        raw_score += z * w;
    }

    let pct = if oof.is_empty() {
        50.0
    } else {
        let pos = oof.partition_point(|&v| v <= raw_score);
        100.0 * (pos as f64) / (oof.len() as f64)
    };
    let tier = if raw_score >= tier_a {
        "A"
    } else if raw_score >= tier_b {
        "B"
    } else {
        "C"
    };
    let model_ver = extract_json_str(&raw_json, "model_version").unwrap_or_else(|| "lume-bateia-1.3".to_string());
    let latency_us = t0.elapsed().as_micros();

    println!(
        "{{\n  \"engine\": \"rust-native\",\n  \"model_version\": \"{model_ver}\",\n  \"viral_score_0_100\": {:.1},\n  \"tier\": \"{tier}\",\n  \"raw_score\": {:.5},\n  \"duration_sec\": {:.1},\n  \"latency_us\": {latency_us}\n}}",
        pct, raw_score, duration_sec
    );
    0
}

// --- Core Control-Plane Commands --------------------------------------------

fn cmd_status(root: &Path) -> i32 {
    let reg_path = root.join("models").join("registry.json");
    let lb_path = root.join("models").join("prismbench_leaderboard.json");

    let reg = fs::read_to_string(&reg_path).unwrap_or_default();
    let family = extract_json_str(&reg, "family").unwrap_or_else(|| "Lume".into());
    let updated = extract_json_str(&reg, "updated_at_utc").unwrap_or_else(|| "unknown".into());

    println!("============================================================");
    println!("  {family} Harness v{VERSION}  —  Single Unified ML Control Plane");
    println!("============================================================");
    println!("  Workspace : {}", root.display());
    println!("  Registry  : {} (updated {})", reg_path.display(), updated);

    if let Ok(lb) = fs::read_to_string(&lb_path) {
        let bench_v = extract_json_str(&lb, "benchmark_version").unwrap_or_else(|| "Lume Bench 1.0".into());
        let champ = extract_json_str(&lb, "active_champion").unwrap_or_else(|| "lume-farol-2.1".into());
        let generated_at = extract_json_str(&lb, "generated_at_utc").unwrap_or_else(|| "—".into());
        let gates = extract_json_bool(&lb, "all_passed").unwrap_or(false);
        println!("  Benchmark : {bench_v} ({generated_at})");
        println!("  Champion  : {champ}");
        println!("  Gates     : {}", if gates { "ALL PASSED (8/8)" } else { "ACTION REQUIRED" });
    } else {
        println!("  Benchmark : not generated yet — run `./lume prova`");
    }

    let venv_ok = root.join(".venv").join("bin").join("python").exists();
    let ui_ok = root.join("web").join("dist").join("index.html").exists();
    println!("  GPU Venv  : {}", if venv_ok { "ready (.venv/bin/python)" } else { "missing" });
    println!("  Web UI    : {}", if ui_ok { "built (run `./lume web`)" } else { "not built yet" });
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
    run_cmd(root, "python3", &["-c", code])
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

fn cmd_check(root: &Path) -> i32 {
    println!("[lume check] 1/3 Repository audit...");
    let c1 = run_py(root, false, "audit_repo.py", &[]);
    if c1 != 0 {
        return c1;
    }
    println!("[lume check] 2/3 Python pytest suite...");
    let c2 = run_cmd(root, "python3", &["-m", "pytest", "-q"]);
    if c2 != 0 {
        return c2;
    }
    println!("[lume check] 3/3 Rust harness tests...");
    run_cmd(root, "cargo", &["test", "--manifest-path", "harness/Cargo.toml"])
}

fn cmd_clean(root: &Path) -> i32 {
    let rc = run_py(root, false, "cleanup_media.py", &[]);
    for rel in ["scripts/__pycache__", "tests/__pycache__", ".pytest_cache"] {
        let p = root.join(rel);
        if p.exists() {
            let _ = fs::remove_dir_all(&p);
        }
    }
    rc
}

fn cmd_self_improve(root: &Path) -> i32 {
    let steps: Vec<(&str, &str, Vec<String>)> = vec![
        ("1/8 Pre-flight storage guard", "storage_guard.py", vec![]),
        ("2/8 Grade 1d/1w prospective predictions", "prediction_tracker.py", vec!["--grade".into()]),
        ("3/8 Update human judging learned trust weights", "judge_weights.py", vec!["--update".into()]),
        ("4/8 Check Lume Talhe adaptive edit policy", "analyze_edit.py", vec!["--learn-policy".into()]),
        ("5/8 Gate-checked Lume Faisca Target Scorer", "train_reply_target.py", vec![]),
        ("6/8 Gate-checked Lume Faisca Quality Ranker", "train_reply_ranker.py", vec![]),
        ("7/8 PMDC Inter-Model Disagreement Analysis", "lume_disagreement.py", vec!["--top".into(), "5".into()]),
        ("8/8 Full 6-track benchmark & 8-gate verification", "prism_bench.py", vec!["--verify-gates".into()]),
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
        r#"lume {VERSION} — Single Unified Rust CLI for the Lume ML Ecosystem

USAGE:
  ./lume <command> [args...]

HUB & OVERVIEW:
  web   [--lan]          Launch local web dashboard (Benchmarks, Models, Logs, Roadmap, Julgar)
  judge [--lan]          Jump straight into the human-in-the-loop judging view
  status                 Instant overview of Champion, promotion gates, and environment
  models                 List all Lume models in models/registry.json

DISCOVERY & SCORING PIPELINE:
  scout      [args...]   Lume Veio 1.0     — Adaptive channels + search + social buzz + caption mining
  scan       [args...]   Lume Bateia Scan  — <0.2s sliding-window scanner on long transcripts
  fast-score [args...]   Lume Bateia Rust  — <0.1ms native Rust scorer (zero Python startup!)
  sieve      [args...]   Lume Bateia 1.3   — Teacher-distilled CPU filter (proposals, SRT, A/B)
  score      [args...]   Lume Farol 2.3    — Champion GPU predictor + P(>=3k) breakout (uses worker!)
  worker     [--port]    Warm GPU daemon   — Keeps Qwen3-4B loaded in VRAM (~200ms/clip scoring)
  duel       [args...]   Lume Quilate 1.0  — Head-to-head A/B semantic tie-breaker (GPU)
  hook       [args...]   Lume Lapida 1.1   — Grounded hook/title writer (Farol-reranked via worker)

POST-EDIT & ENGAGEMENT:
  cut        [args...]   Lume Talhe 1.0    — Post-edit .mp4 pacing, audio & UI safe-zone critic
  reply      [args...]   Lume Faisca 1.0   — Grounded PT-BR comment replies & Target Scorer queue

BENCHMARKING, SELF-IMPROVEMENT & DEV CI:
  bench        [args...] Evaluation suite  — 6-track zero-leakage benchmark & 8 promotion gates
  cloud        [args...] Modal GPU Teacher — Extract 8B/35B embeddings on free $30/mo Modal tier
  cloud-eval   [args...] Cloud Bake-Off    — Zero-leakage comparison & teacher->student distillation
  disagreement [args...] PMDC sampler      — Highest-disagreement pairs (Farol vs Bateia) for judging
  self-improve           Full gate-protected continuous improvement & verification cycle
  check                  Run full CI suite (audit + pytest + cargo test)
  doctor                 Run repo hygiene, sterilization & storage guard checks
  clean                  Purge caches & verify zero residual media files
  daily | intraday | grade | harvest       Telemetry snapshot, grading & twice-weekly harvest"#
    );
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
    match Command::new(&modal_bin).current_dir(root).args(&cmd_args).status() {
        Ok(st) => st.code().unwrap_or(1),
        Err(_) => {
            eprintln!("Modal CLI not found. One-time setup (Modal Starter gives $30/month free):\n  .venv/bin/pip install modal\n  .venv/bin/modal setup\nThen run:\n  ./lume cloud --model Qwen/Qwen3-Embedding-8B --gpu L40S");
            1
        }
    }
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
        "check" => cmd_check(root),
        "audit" => run_py(root, false, "audit_repo.py", rest),
        "test" => run_cmd(root, "python3", &["-m", "pytest", "-q"]),
        "clean" => cmd_clean(root),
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
            if !full.iter().any(|a| a == "--verify-gates" || a == "--no-save") {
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
        "daily" => run_py(root, false, "telemetry_db.py", &["--daily-snapshot".into()]),
        "intraday" => run_py(root, false, "telemetry_db.py", &["--intraday-snapshot".into()]),
        "grade" => run_py(root, false, "prediction_tracker.py", &["--grade".into()]),
        "harvest" => run_py(root, false, "weekly_harvest.py", rest),
        "self-improve" => cmd_self_improve(root),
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

    #[test]
    fn parses_json_primitives_and_arrays() {
        let sample = r#"{"family": "Lume", "all_passed": true, "weights": [0.1, -0.25, 1.5], "feature_names": ["a", "b"]}"#;
        assert_eq!(extract_json_str(sample, "family").as_deref(), Some("Lume"));
        assert_eq!(extract_json_bool(sample, "all_passed"), Some(true));
        assert_eq!(extract_json_f64_array(sample, "weights"), Some(vec![0.1, -0.25, 1.5]));
        assert_eq!(extract_json_str_array(sample, "feature_names"), Some(vec!["a".into(), "b".into()]));
    }

    #[test]
    fn native_rust_bateia_scores_clip() {
        let root = find_repo_root();
        let rc = dispatch(
            &root,
            &[
                "fast-score".into(),
                "--title".into(),
                "Salário de R$ 1.500 ou FIFA?".into(),
                "--transcript".into(),
                "Eu prefiro discutir o salário de R$ 1.500 no mercado do que jogar FIFA, você concorda ou discorda?".into(),
                "--duration".into(),
                "65".into(),
            ],
        );
        assert_eq!(rc, 0);
    }

    #[test]
    fn unknown_command_returns_2() {
        let root = find_repo_root();
        assert_eq!(dispatch(&root, &["not-a-real-cmd".into()]), 2);
    }

    #[test]
    fn version_and_help_succeed() {
        let root = find_repo_root();
        assert_eq!(dispatch(&root, &["--version".into()]), 0);
        assert_eq!(dispatch(&root, &["--help".into()]), 0);
    }
}
