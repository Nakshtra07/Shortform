//! AutoShorts 11.0 — Movie Intelligence Isolated Tauri Bridge
//!
//! Exclusively triggers the Movie Intelligence Pipeline (Dual-Stream + Universal Guardian)
//! without mixing or impacting any podcast pipeline subsystems.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MovieCandidate {
    pub id: String,
    pub rank: usize,
    pub title: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_sec: f64,
    pub virality_score: f64,
    pub category: String,
    pub hook: String,
    pub rationale: String,
    pub closure_score: f64,
}

fn resolve_python_and_script() -> Result<(PathBuf, PathBuf), String> {
    // 1. Check fixed project root
    let root = PathBuf::from(r"D:\College\Autoshorts 11.0");
    let python = root.join(".venv").join("Scripts").join("python.exe");
    let script = root.join("movie_intelligence").join("run_movie_pipeline.py");
    if python.exists() && script.exists() {
        return Ok((python, script));
    }

    // 2. Fallback relative to current working directory or executable
    let mut check_dirs = Vec::new();
    if let Ok(cur) = std::env::current_dir() {
        check_dirs.push(cur.clone());
        if let Some(p) = cur.parent() {
            check_dirs.push(p.to_path_buf());
            if let Some(pp) = p.parent() {
                check_dirs.push(pp.to_path_buf());
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            check_dirs.push(p.to_path_buf());
            if let Some(pp) = p.parent() {
                check_dirs.push(pp.to_path_buf());
            }
        }
    }

    for dir in check_dirs {
        let p = dir.join(".venv").join("Scripts").join("python.exe");
        let s = dir.join("movie_intelligence").join("run_movie_pipeline.py");
        if p.exists() && s.exists() {
            return Ok((p, s));
        }
    }

    Err("Could not locate Python virtual environment (.venv) or run_movie_pipeline.py".to_string())
}

/// Invokes the Movie Intelligence Pipeline for a movie file.
/// Streams all logs live to the terminal stdout/stderr so the user sees the real-time backend progress.
#[tauri::command]
pub async fn analyze_movie_pipeline(
    movie_path: String,
    top_k: Option<usize>,
    offset: Option<usize>,
    temperature: Option<f64>,
) -> Result<Vec<MovieCandidate>, String> {
    let (python, script) = resolve_python_and_script()?;
    let movie_file = PathBuf::from(&movie_path);
    if !movie_file.exists() {
        return Err(format!("Movie file does not exist: {}", movie_path));
    }

    println!("\n=================================================================");
    println!("   [TAURI BACKEND] EXECUTING MOVIE INTELLIGENCE PIPELINE        ");
    println!("   Target Movie: {}", movie_path);
    println!("   Top-K: {:?}, Offset: {:?}, Temp: {:?}", top_k, offset, temperature);
    println!("=================================================================\n");

    let temp_json = std::env::temp_dir().join(format!("movie_candidates_{}.json", uuid::Uuid::new_v4()));

    let movie_intel_dir = script.parent().ok_or_else(|| "Could not determine movie_intelligence folder".to_string())?;
    let project_root = movie_intel_dir.parent().unwrap_or(movie_intel_dir).to_path_buf();

    let mut cmd = std::process::Command::new(&python);
    cmd.current_dir(&project_root);
    cmd.arg("-u")
        .arg(&script)
        .arg("--movie")
        .arg(&movie_path)
        .arg("--output-json")
        .arg(&temp_json);

    let k = match top_k {
        Some(val) if val > 0 => val,
        _ => 48,
    };
    cmd.arg("--top-k").arg(k.to_string());
    cmd.arg("--offset").arg(offset.unwrap_or(0).to_string());
    cmd.arg("--temperature").arg(format!("{:.2}", temperature.unwrap_or(0.0)));

    // Stream logs live to user's terminal
    cmd.stdout(std::process::Stdio::inherit());
    cmd.stderr(std::process::Stdio::inherit());

    // Run blocking inside spawn_blocking to keep async runtime responsive
    let status = tokio::task::spawn_blocking(move || cmd.status())
        .await
        .map_err(|e| format!("Task spawn error: {}", e))?
        .map_err(|e| format!("Failed to execute movie intelligence runner: {}", e))?;

    if !status.success() {
        return Err(format!(
            "Movie intelligence runner failed with exit code: {:?}",
            status.code()
        ));
    }

    if !temp_json.exists() {
        return Err("Movie pipeline completed successfully but candidates JSON was not created".to_string());
    }

    let json_content = std::fs::read_to_string(&temp_json)
        .map_err(|e| format!("Failed to read candidates output file: {}", e))?;
    let _ = std::fs::remove_file(&temp_json);

    let candidates: Vec<MovieCandidate> = serde_json::from_str(&json_content)
        .map_err(|e| format!("Failed to parse movie candidates JSON: {}", e))?;

    println!("\n[TAURI BACKEND] Movie Intelligence analysis completed. Discovered {} scenes.", candidates.len());
    Ok(candidates)
}

/// Cuts a single movie candidate scene into a vertical 9:16 short with blurred wings.
#[tauri::command]
pub async fn cut_movie_candidate(
    movie_path: String,
    start_sec: f64,
    duration_sec: f64,
    rank: usize,
) -> Result<String, String> {
    let (python, script) = resolve_python_and_script()?;
    let movie_file = PathBuf::from(&movie_path);
    if !movie_file.exists() {
        return Err(format!("Movie file does not exist: {}", movie_path));
    }

    let movie_intel_dir = script.parent().ok_or_else(|| "Could not determine movie_intelligence folder".to_string())?;
    let project_root = movie_intel_dir.parent().unwrap_or(movie_intel_dir).to_path_buf();

    let render_script = movie_intel_dir.join("render_movie_candidate.py");
    if !render_script.exists() {
        return Err(format!("render_movie_candidate.py not found at {}", render_script.display()));
    }

    let safe_stem = movie_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("movie");
    let out_dir = project_root.join("movie_intelligence").join("output");
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("Failed to create output dir: {}", e))?;

    let out_file = out_dir.join(format!("movie_short_rank{}_{}.mp4", rank, safe_stem));

    println!("\n=================================================================");
    println!("   [TAURI BACKEND] CUTTING MOVIE CANDIDATE SHORT                ");
    println!("   Movie: {}", movie_path);
    println!("   Rank #{}, Start: {:.2}s, Duration: {:.2}s", rank, start_sec, duration_sec);
    println!("   Target Output: {}", out_file.display());
    println!("=================================================================\n");

    let mut cmd = std::process::Command::new(&python);
    cmd.current_dir(&project_root);
    cmd.arg("-u")
        .arg(&render_script)
        .arg("--movie")
        .arg(&movie_path)
        .arg("--start")
        .arg(format!("{:.3}", start_sec))
        .arg("--duration")
        .arg(format!("{:.3}", duration_sec))
        .arg("--rank")
        .arg(rank.to_string())
        .arg("--output")
        .arg(&out_file);

    let output = tokio::task::spawn_blocking(move || cmd.output())
        .await
        .map_err(|e| format!("Task spawn error: {}", e))?
        .map_err(|e| format!("Failed to execute clip cutter: {}", e))?;

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let stderr_str = String::from_utf8_lossy(&output.stderr);
    if !stdout_str.is_empty() {
        println!("{}", stdout_str);
    }
    if !stderr_str.is_empty() {
        eprintln!("{}", stderr_str);
    }

    if !output.status.success() {
        let msg = if !stderr_str.trim().is_empty() {
            stderr_str.trim().to_string()
        } else {
            stdout_str.trim().to_string()
        };
        return Err(format!("Clip cutter failed (exit code {:?}): {}", output.status.code(), msg));
    }

    if !out_file.exists() {
        return Err(format!("Clip rendered but output file not found at {}", out_file.display()));
    }

    println!("\n[TAURI BACKEND] Candidate #{} rendered successfully -> {}\n", rank, out_file.display());
    Ok(out_file.to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_python_and_script_exists() {
        let (python, script) = resolve_python_and_script().expect("resolve_python_and_script failed");
        assert!(python.exists(), "python must exist at {:?}", python);
        assert!(script.exists(), "run_movie_pipeline.py must exist at {:?}", script);
    }

    #[test]
    fn test_render_movie_candidate_script_exists() {
        let (_python, script) = resolve_python_and_script().expect("resolve_python_and_script failed");
        let movie_intel_dir = script.parent().expect("script must have parent");
        let render_script = movie_intel_dir.join("render_movie_candidate.py");
        assert!(render_script.exists(), "render_movie_candidate.py must exist at {:?}", render_script);
    }
}
