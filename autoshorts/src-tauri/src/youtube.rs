use std::{
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
    sync::Mutex,
    time::Instant,
};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct YoutubeDownloadProgress {
    pub percent: f64,
    pub stage: String,
    pub speed: Option<String>,
    pub eta: Option<String>,
    pub downloaded: Option<String>,
    pub total: Option<String>,
    pub status_text: String,
}

pub fn format_bytes_human(bytes: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    if bytes as f64 >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else if bytes as f64 >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else {
        format!("{:.0} KiB", (bytes as f64 / 1024.0).max(1.0))
    }
}

fn clean_ytdlp_field(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("na")
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("unknown")
    {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Parses a structured `YT_PROGRESS|...` line emitted by `yt-dlp --progress-template`.
pub fn parse_ytdlp_progress_line(line: &str, needs_merge: bool) -> Option<YoutubeDownloadProgress> {
    let trimmed = line.trim();
    if !trimmed.starts_with("YT_PROGRESS|") {
        return None;
    }
    let parts: Vec<&str> = trimmed.split('|').collect();
    if parts.len() < 3 {
        return None;
    }

    match parts[1] {
        "dl" if parts.len() >= 11 => {
            let status = parts[2].trim();
            let dl_bytes = parts[6].trim().parse::<u64>().ok();
            let tot_bytes = parts[7]
                .trim()
                .parse::<u64>()
                .ok()
                .or_else(|| parts[8].trim().parse::<u64>().ok());

            let stream_pct = parts[3]
                .trim()
                .trim_end_matches('%')
                .trim()
                .parse::<f64>()
                .ok()
                .or_else(|| match (dl_bytes, tot_bytes) {
                    (Some(d), Some(t)) if t > 0 => Some((d as f64 / t as f64) * 100.0),
                    _ => None,
                })
                .unwrap_or(if status == "finished" { 100.0 } else { 0.0 })
                .clamp(0.0, 100.0);

            let speed = clean_ytdlp_field(parts[4]);
            let eta = clean_ytdlp_field(parts[5]);
            let downloaded = dl_bytes.map(format_bytes_human);
            let total = tot_bytes.map(format_bytes_human);

            let vcodec = parts[9].trim();
            let acodec = parts[10].trim();
            let has_video = !vcodec.is_empty() && vcodec != "none" && vcodec != "NA";
            let has_audio = !acodec.is_empty() && acodec != "none" && acodec != "NA";

            let (percent, stage, status_text) = if !needs_merge || (has_video && has_audio) {
                let mapped = stream_pct * 0.98;
                let msg = if status == "finished" {
                    "Download finished, finalizing file...".to_string()
                } else {
                    "Downloading video & audio...".to_string()
                };
                (mapped, "downloading".to_string(), msg)
            } else if has_video && !has_audio {
                let mapped = stream_pct * 0.85;
                let msg = if status == "finished" {
                    "Video stream complete. Fetching audio track...".to_string()
                } else {
                    "Downloading video stream...".to_string()
                };
                (mapped, "downloading_video".to_string(), msg)
            } else if !has_video && has_audio {
                let mapped = 85.0 + stream_pct * 0.10;
                let msg = if status == "finished" {
                    "Audio stream complete. Preparing FFmpeg merge...".to_string()
                } else {
                    "Downloading audio track...".to_string()
                };
                (mapped, "downloading_audio".to_string(), msg)
            } else {
                let mapped = stream_pct * 0.95;
                (
                    mapped,
                    "downloading".to_string(),
                    "Downloading media stream...".to_string(),
                )
            };

            Some(YoutubeDownloadProgress {
                percent,
                stage,
                speed,
                eta,
                downloaded,
                total,
                status_text,
            })
        }
        "pp" if parts.len() >= 4 => {
            let pp_status = parts[2].trim();
            let pp_name = parts[3].trim();
            if pp_name.contains("Merger") || pp_name.contains("FFmpeg") {
                let (percent, status_text) = if pp_status == "finished" {
                    (98.0, "FFmpeg merge finished. Moving file...".to_string())
                } else {
                    (96.0, "Merging video & audio streams (FFmpeg)...".to_string())
                };
                Some(YoutubeDownloadProgress {
                    percent,
                    stage: "merging".to_string(),
                    speed: None,
                    eta: None,
                    downloaded: None,
                    total: None,
                    status_text,
                })
            } else if pp_name.contains("MoveFiles") {
                Some(YoutubeDownloadProgress {
                    percent: 99.0,
                    stage: "finalizing".to_string(),
                    speed: None,
                    eta: None,
                    downloaded: None,
                    total: None,
                    status_text: "Saving final video file...".to_string(),
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

struct StreamedCmdOutput {
    status: ExitStatus,
    stdout: String,
    stderr: String,
}

fn run_ytdlp_with_progress<F>(
    ytdlp_path: &Path,
    args: &[String],
    needs_merge: bool,
    on_progress: &F,
) -> Result<StreamedCmdOutput, String>
where
    F: Fn(YoutubeDownloadProgress) + Send + Sync,
{
    let mut child = Command::new(ytdlp_path)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            format!(
                "Failed to execute yt-dlp binary at {}: {}",
                ytdlp_path.display(),
                e
            )
        })?;

    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| "Failed to capture yt-dlp stdout".to_string())?;
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| "Failed to capture yt-dlp stderr".to_string())?;

    let emit_guard = Mutex::new((Instant::now(), String::new(), -1.0f64));
    let maybe_emit = |prog: YoutubeDownloadProgress| {
        if let Ok(mut guard) = emit_guard.lock() {
            let (ref mut last_time, ref mut last_stage, ref mut last_pct) = *guard;
            let stage_changed = prog.stage != *last_stage;
            let monotonic_pct = prog.percent.max(*last_pct).clamp(0.0, 100.0);
            let elapsed_ms = last_time.elapsed().as_millis();
            let delta = (monotonic_pct - *last_pct).abs();
            if stage_changed || delta >= 0.5 || elapsed_ms >= 150 || monotonic_pct >= 98.0 {
                *last_time = Instant::now();
                *last_stage = prog.stage.clone();
                *last_pct = monotonic_pct;
                let mut adjusted = prog;
                adjusted.percent = monotonic_pct;
                drop(guard);
                on_progress(adjusted);
            }
        }
    };

    let (stdout_str, stderr_str) = std::thread::scope(|scope| {
        let stderr_handle = scope.spawn(|| {
            let mut collected = Vec::new();
            let reader = BufReader::new(stderr_pipe);
            for line_res in reader.lines() {
                if let Ok(line) = line_res {
                    if let Some(prog) = parse_ytdlp_progress_line(&line, needs_merge) {
                        maybe_emit(prog);
                    } else {
                        collected.push(line);
                    }
                }
            }
            collected.join("\n")
        });

        let mut stdout_collected = Vec::new();
        let reader = BufReader::new(stdout_pipe);
        for line_res in reader.lines() {
            if let Ok(line) = line_res {
                if let Some(prog) = parse_ytdlp_progress_line(&line, needs_merge) {
                    maybe_emit(prog);
                } else {
                    stdout_collected.push(line);
                }
            }
        }

        let err_str = stderr_handle.join().unwrap_or_default();
        (stdout_collected.join("\n"), err_str)
    });

    let status = child
        .wait()
        .map_err(|e| format!("Failed waiting on yt-dlp process: {e}"))?;

    Ok(StreamedCmdOutput {
        status,
        stdout: stdout_str,
        stderr: stderr_str,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CopyrightCheckResult {
    pub is_safe: bool,
    pub license: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioTrackInfo {
    pub format_id: String,
    pub language: Option<String>,
    pub language_name: String,
    pub format_note: Option<String>,
    pub is_original: bool,
    pub bitrate_kbps: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct VideoQualityOption {
    pub height: u32,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct YoutubeProbeResult {
    pub is_safe: bool,
    pub license: Option<String>,
    pub title: Option<String>,
    pub duration: Option<f64>,
    pub audio_tracks: Vec<AudioTrackInfo>,
    pub default_audio_format_id: Option<String>,
    pub available_qualities: Vec<VideoQualityOption>,
    pub best_quality_label: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum YoutubeAuthMode {
    Auto,
    Browser(String),
    CookieFile(PathBuf),
    None,
}

/// Normalizes YouTube video URLs, YouTube Shorts, mobile URLs, and shortlinks.
/// - https://www.youtube.com/watch?v=ywd-Ve8a8Tc
/// - https://youtu.be/ywd-Ve8a8Tc?si=xyz -> https://www.youtube.com/watch?v=ywd-Ve8a8Tc
/// - https://www.youtube.com/shorts/ywd-Ve8a8Tc -> https://www.youtube.com/watch?v=ywd-Ve8a8Tc
/// - https://m.youtube.com/watch?v=ywd-Ve8a8Tc -> https://www.youtube.com/watch?v=ywd-Ve8a8Tc
pub fn normalize_youtube_url(raw_url: &str) -> String {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let mut video_id: Option<String> = None;

    if trimmed.contains("youtu.be/") {
        if let Some(after) = trimmed.split("youtu.be/").nth(1) {
            let id = after.split(&['?', '&', '/', '#'][..]).next().unwrap_or("");
            if !id.is_empty() {
                video_id = Some(id.to_string());
            }
        }
    } else if trimmed.contains("/shorts/") {
        if let Some(after) = trimmed.split("/shorts/").nth(1) {
            let id = after.split(&['?', '&', '/', '#'][..]).next().unwrap_or("");
            if !id.is_empty() {
                video_id = Some(id.to_string());
            }
        }
    } else if trimmed.contains("/embed/") {
        if let Some(after) = trimmed.split("/embed/").nth(1) {
            let id = after.split(&['?', '&', '/', '#'][..]).next().unwrap_or("");
            if !id.is_empty() {
                video_id = Some(id.to_string());
            }
        }
    } else if trimmed.contains("v=") {
        if let Some(after) = trimmed.split("v=").nth(1) {
            let id = after.split(&['&', '#', '/'][..]).next().unwrap_or("");
            if !id.is_empty() {
                video_id = Some(id.to_string());
            }
        }
    }

    if let Some(id) = video_id {
        format!("https://www.youtube.com/watch?v={}", id)
    } else {
        trimmed.to_string()
    }
}

/// Resolves user or environment authentication preferences.
pub fn resolve_auth_mode(
    browser_pref: Option<&str>,
    cookie_path_pref: Option<&str>,
) -> YoutubeAuthMode {
    // 1. Explicit cookie file path
    if let Some(path_str) = cookie_path_pref {
        let trimmed = path_str.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            if path.exists() {
                return YoutubeAuthMode::CookieFile(path);
            }
        }
    }
    if let Ok(env_cookies) = std::env::var("YTDLP_COOKIES_PATH") {
        let trimmed = env_cookies.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            if path.exists() {
                return YoutubeAuthMode::CookieFile(path);
            }
        }
    }

    // 2. Explicit browser preference
    let browser_raw = browser_pref
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("AUTOSHORTS_YOUTUBE_BROWSER").ok())
        .or_else(|| std::env::var("YTDLP_COOKIES_BROWSER").ok())
        .unwrap_or_else(|| "auto".to_string());

    match browser_raw.to_lowercase().as_str() {
        "none" | "unauthenticated" => YoutubeAuthMode::None,
        "auto" => YoutubeAuthMode::Auto,
        other => YoutubeAuthMode::Browser(other.to_string()),
    }
}

/// Determines whether stderr contains YouTube bot verification / sign-in challenges.
pub fn is_bot_verification_error(stderr: &str) -> bool {
    let lower = stderr.to_lowercase();
    lower.contains("sign in to confirm you’re not a bot")
        || lower.contains("sign in to confirm you're not a bot")
        || lower.contains("confirm you’re not a bot")
        || lower.contains("confirm you're not a bot")
        || lower.contains("sign in to confirm your age")
        || lower.contains("use --cookies-from-browser or --cookies")
        || lower.contains("bot detection")
        || lower.contains("http error 429")
}

/// Determines whether stderr indicates browser cookie database locking or DPAPI decryption failure.
pub fn is_cookie_lock_or_access_error(stderr: &str) -> (bool, Option<&'static str>) {
    let lower = stderr.to_lowercase();
    if lower.contains("could not copy chrome cookie database")
        || lower.contains("could not copy edge cookie database")
    {
        (true, Some("Browser database is currently locked by a running browser instance. Please completely close the browser and try again."))
    } else if lower.contains("failed to decrypt with dpapi") {
        (true, Some("Windows DPAPI cookie decryption failed for this browser. Please use Firefox, or export cookies to a cookies.txt file."))
    } else if lower.contains("unsupported browser specified") {
        (true, Some("The specified browser is not supported by yt-dlp. Supported browsers: chrome, firefox, edge, brave, opera, safari, vivaldi, chromium."))
    } else if lower.contains("could not extract cookies") {
        (true, Some("Could not extract YouTube cookies from this browser profile. Please ensure you are logged into YouTube in this browser."))
    } else if (lower.contains("could not find") || lower.contains("cannot find"))
        && lower.contains("cookies database")
    {
        (true, Some("Could not find browser cookie database. Please ensure the browser is installed and has a valid user profile."))
    } else {
        (false, None)
    }
}

/// Detects FFmpeg muxing / postprocessing or out-of-disk-space errors in yt-dlp stderr.
pub fn is_postprocessing_or_disk_error(stderr: &str) -> bool {
    let lower = stderr.to_lowercase();
    lower.contains("postprocessing: conversion failed")
        || lower.contains("conversion failed!")
        || lower.contains("no space left on device")
        || lower.contains("not enough space")
        || lower.contains("errno 28")
        || lower.contains("error writing trailer")
}

/// Returns free disk space (in bytes) available for `path`, if queryable.
#[cfg(windows)]
pub fn available_disk_bytes(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            lpDirectoryName: *const u16,
            lpFreeBytesAvailableToCaller: *mut u64,
            lpTotalNumberOfBytes: *mut u64,
            lpTotalNumberOfFreeBytes: *mut u64,
        ) -> i32;
    }

    let mut target = path;
    while !target.exists() {
        match target.parent() {
            Some(p) => target = p,
            None => break,
        }
    }

    let wide: Vec<u16> = target
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut free_to_caller: u64 = 0;
    let mut total: u64 = 0;
    let mut total_free: u64 = 0;
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_to_caller,
            &mut total,
            &mut total_free,
        )
    };
    if ok != 0 {
        Some(free_to_caller)
    } else {
        None
    }
}

#[cfg(not(windows))]
pub fn available_disk_bytes(_path: &Path) -> Option<u64> {
    None
}

/// Generates a structured, actionable error message for the user.
pub fn format_actionable_error(stderr: &str, attempted_auths: &[String]) -> String {
    let (is_lock, lock_hint) = is_cookie_lock_or_access_error(stderr);
    let is_bot = is_bot_verification_error(stderr);
    let is_pp = is_postprocessing_or_disk_error(stderr);

    let mut msg = String::new();

    if is_bot {
        msg.push_str("YouTube Authentication / Bot Verification Required:\n");
        msg.push_str("YouTube is requiring sign-in verification for this video.\n\n");
        msg.push_str("Actionable Steps to Resolve:\n");
        msg.push_str(
            "1. Open your browser (e.g. Firefox, Chrome, Edge, or Brave) and log into YouTube.\n",
        );
        msg.push_str("2. In AutoShorts API Settings, select your browser under 'YouTube Authentication Browser'.\n");
        msg.push_str("3. If using Chrome or Edge on Windows, close the browser before downloading so yt-dlp can access cookies.\n");
        msg.push_str("4. Alternatively, use a Firefox profile or provide a 'cookies.txt' file in Settings.\n");
    } else if is_lock {
        msg.push_str("Browser Cookie Extraction Error:\n");
        if let Some(hint) = lock_hint {
            msg.push_str(&format!("{}\n\n", hint));
        }
        msg.push_str("Steps to Resolve:\n");
        msg.push_str(
            "1. Close all open windows of the selected browser to release the database lock.\n",
        );
        msg.push_str(
            "2. Or switch the YouTube Authentication Browser to 'Firefox' or 'Auto' in Settings.\n",
        );
    } else if is_pp {
        msg.push_str("YouTube Remux / Postprocessing Failed (Often Caused by Low Disk Space in Downloads):\n");
        msg.push_str("FFmpeg failed while merging the video and audio streams.\n\n");
        msg.push_str("Likely Causes & Steps to Resolve:\n");
        msg.push_str("1. Free up space on your C: drive (merging separate streams temporarily requires ~2.2x the video size).\n");
        msg.push_str("2. Lower target resolution via AUTOSHORTS_YOUTUBE_MAX_HEIGHT=1080 or 720 if disk space is limited.\n\n");
        msg.push_str("Raw yt-dlp output:\n");
        msg.push_str(stderr.trim());
    } else {
        msg.push_str("YouTube Download / Metadata Request Failed:\n");
        msg.push_str(stderr.trim());
    }

    if !attempted_auths.is_empty() {
        msg.push_str(&format!(
            "\n\n(Authentication attempts made: {})",
            attempted_auths.join(" -> ")
        ));
    }

    msg
}

/// Build yt-dlp arguments for authentication
fn build_auth_args(auth: &YoutubeAuthMode) -> Vec<String> {
    match auth {
        YoutubeAuthMode::Browser(b) => vec!["--cookies-from-browser".to_string(), b.clone()],
        YoutubeAuthMode::CookieFile(path) => {
            vec!["--cookies".to_string(), path.to_string_lossy().to_string()]
        }
        YoutubeAuthMode::Auto | YoutubeAuthMode::None => Vec::new(),
    }
}

/// Build yt-dlp arguments for network configuration.
/// By default, yt-dlp uses system-native IPv4/IPv6 resolution.
/// `--force-ipv4` is only added if explicitly requested via AUTOSHORTS_YOUTUBE_FORCE_IPV4=1,
/// because forcing IPv4 frequently triggers YouTube HTTP 429 rate-limiting and bot captchas on ISP IPv4 ranges.
pub fn build_network_args() -> Vec<String> {
    if let Ok(val) = std::env::var("AUTOSHORTS_YOUTUBE_FORCE_IPV4") {
        if matches!(val.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on") {
            return vec!["--force-ipv4".to_string()];
        }
    }
    Vec::new()
}

/// Build yt-dlp arguments for extractor settings.
/// Note: Do NOT hardcode "youtube:player_client=default,tv,web_embedded,mweb,android".
/// Forcing mweb (requires GVS PO Token) and android (SABR experiment) blocks DASH formats
/// and forces yt-dlp down to format 18 (360p progressive).
/// Modern yt-dlp automatically negotiates optimal clients (including visionos and web).
/// Custom extractor args can be supplied via AUTOSHORTS_YOUTUBE_EXTRACTOR_ARGS.
pub fn build_extractor_args() -> Vec<String> {
    if let Ok(val) = std::env::var("AUTOSHORTS_YOUTUBE_EXTRACTOR_ARGS") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return vec!["--extractor-args".to_string(), trimmed.to_string()];
        }
    }
    Vec::new()
}

/// Redact arguments for safe logging without leaking tokens or private file paths
fn sanitize_args_for_logging(args: &[String]) -> String {
    let mut sanitized = Vec::new();
    let mut skip_next = false;

    for (i, arg) in args.iter().enumerate() {
        if skip_next {
            skip_next = false;
            continue;
        }
        if arg == "--cookies" {
            sanitized.push("--cookies [REDACTED_COOKIE_PATH]".to_string());
            skip_next = true;
        } else if arg == "--cookies-from-browser" {
            if let Some(browser) = args.get(i + 1) {
                sanitized.push(format!("--cookies-from-browser {}", browser));
                skip_next = true;
            } else {
                sanitized.push(arg.clone());
            }
        } else {
            sanitized.push(arg.clone());
        }
    }

    sanitized.join(" ")
}

/// Determines the sequence of authentication strategies to try for a request.
/// - If `Auto`: tries Unauthenticated first. If bot verification is detected, tries available browser sessions (`firefox`, `chrome`, `edge`, `brave`) in a single clean pass.
/// - If explicit `Browser`: tries that browser directly.
/// - If explicit `CookieFile`: tries that cookie file directly.
/// - If `None`: tries unauthenticated only.
fn get_auth_strategy_chain(mode: &YoutubeAuthMode) -> Vec<YoutubeAuthMode> {
    match mode {
        YoutubeAuthMode::Auto => {
            vec![
                YoutubeAuthMode::None,
                YoutubeAuthMode::Browser("firefox".to_string()),
                YoutubeAuthMode::Browser("chrome".to_string()),
                YoutubeAuthMode::Browser("edge".to_string()),
                YoutubeAuthMode::Browser("brave".to_string()),
            ]
        }
        YoutubeAuthMode::Browser(b) => vec![YoutubeAuthMode::Browser(b.clone())],
        YoutubeAuthMode::CookieFile(p) => vec![YoutubeAuthMode::CookieFile(p.clone())],
        YoutubeAuthMode::None => vec![YoutubeAuthMode::None],
    }
}

/// Runs yt-dlp metadata probe to check copyright / license with authentication support.
pub fn check_copyright(
    url: &str,
    browser_pref: Option<&str>,
    cookie_path_pref: Option<&str>,
) -> Result<CopyrightCheckResult, String> {
    let ytdlp_path = crate::media::find_ytdlp_cmd().ok_or_else(|| {
        "yt-dlp executable was not found. Please ensure yt-dlp is installed and available on your PATH.".to_string()
    })?;

    let normalized_url = normalize_youtube_url(url);
    let auth_mode = resolve_auth_mode(browser_pref, cookie_path_pref);
    let strategy_chain = get_auth_strategy_chain(&auth_mode);

    let mut last_stderr = String::new();
    let mut attempted_auths: Vec<String> = Vec::new();

    for auth in &strategy_chain {
        let auth_label = match auth {
            YoutubeAuthMode::None => "Unauthenticated".to_string(),
            YoutubeAuthMode::Browser(b) => format!("Browser ({b})"),
            YoutubeAuthMode::CookieFile(_) => "CookieFile".to_string(),
            YoutubeAuthMode::Auto => "Auto".to_string(),
        };
        attempted_auths.push(auth_label.clone());

        let args = build_probe_args(&normalized_url, auth);

        println!(
            "[YouTube Copyright Check] Executing: {} {}",
            ytdlp_path.display(),
            sanitize_args_for_logging(&args)
        );

        let output = match Command::new(&ytdlp_path).args(&args).output() {
            Ok(out) => out,
            Err(e) => {
                return Err(format!(
                    "Failed to execute yt-dlp at {}: {}",
                    ytdlp_path.display(),
                    e
                ));
            }
        };

        if output.status.success() {
            let json_str = String::from_utf8_lossy(&output.stdout);
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&json_str) {
                let license = parsed
                    .get("license")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let is_safe = if let Some(lic) = &license {
                    let lower = lic.to_lowercase();
                    lower.contains("creative commons") || lower.contains("reuse allowed")
                } else {
                    false
                };

                println!("[YouTube Copyright Check] Succeeded with auth: {auth_label}. License: {:?}, is_safe: {}", license, is_safe);
                return Ok(CopyrightCheckResult { is_safe, license });
            }
        }

        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        last_stderr = stderr.clone();

        println!(
            "[YouTube Copyright Check] Auth '{}' failed (status {}). Stderr: {}",
            auth_label,
            output.status,
            stderr.trim()
        );

        // If this wasn't an auth / bot / lock issue (e.g. invalid URL or private video), don't keep cycling through browsers
        if !is_bot_verification_error(&stderr) && !is_cookie_lock_or_access_error(&stderr).0 {
            break;
        }
    }

    Err(format_actionable_error(&last_stderr, &attempted_auths))
}

pub fn resolve_language_display_name(lang_code: Option<&str>, format_note: Option<&str>, is_original: bool) -> String {
    let lower_lang = lang_code.map(|s| s.to_lowercase());
    let lang_prefix = lower_lang.as_deref().and_then(|s| s.split(&['-', '_'][..]).next());
    let base_name = match lang_prefix {
        Some("hi") | Some("hin") => "Hindi",
        Some("en") | Some("eng") => "English",
        Some("es") | Some("spa") => "Spanish",
        Some("fr") | Some("fra") | Some("fre") => "French",
        Some("de") | Some("deu") | Some("ger") => "German",
        Some("ja") | Some("jpn") => "Japanese",
        Some("ko") | Some("kor") => "Korean",
        Some("pt") | Some("por") => "Portuguese",
        Some("ru") | Some("rus") => "Russian",
        Some("zh") | Some("zho") | Some("chi") => "Chinese",
        Some("ar") | Some("ara") => "Arabic",
        Some("bn") | Some("ben") => "Bengali",
        Some("id") | Some("ind") => "Indonesian",
        Some("it") | Some("ita") => "Italian",
        Some("tr") | Some("tur") => "Turkish",
        Some("vi") | Some("vie") => "Vietnamese",
        Some(other) => other,
        None => "Original / Default",
    };

    if is_original {
        format!("{} [Original]", base_name)
    } else if let Some(note) = format_note {
        let note_lower = note.to_lowercase();
        if note_lower.contains("dub") || note_lower.contains("translation") || note_lower.contains("auto") {
            format!("{} [Dubbed]", base_name)
        } else {
            base_name.to_string()
        }
    } else {
        base_name.to_string()
    }
}

pub fn parse_audio_tracks_from_formats(formats: &[serde_json::Value]) -> Vec<AudioTrackInfo> {
    let mut tracks: Vec<AudioTrackInfo> = Vec::new();

    for f in formats {
        let ext = f.get("ext").and_then(|e| e.as_str()).unwrap_or("");
        let vcodec = f.get("vcodec").and_then(|v| v.as_str()).unwrap_or("");
        let acodec = f.get("acodec").and_then(|a| a.as_str()).unwrap_or("");
        let note = f.get("format_note").and_then(|n| n.as_str()).unwrap_or("");

        if ext == "mhtml" || vcodec == "images" || note.to_lowercase().contains("storyboard") {
            continue;
        }

        if (vcodec == "none" || vcodec.is_empty()) && acodec != "none" && !acodec.is_empty() {
            let format_id = f.get("format_id").and_then(|id| id.as_str()).unwrap_or("").to_string();
            if format_id.is_empty() {
                continue;
            }

            let language = f.get("language").and_then(|l| l.as_str()).map(|s| s.to_string());
            let format_note = if note.is_empty() { None } else { Some(note.to_string()) };
            let lang_pref = f.get("language_preference").and_then(|lp| lp.as_i64()).unwrap_or(-1);
            let note_lower = note.to_lowercase();
            let is_original = note_lower.contains("original") || lang_pref >= 10;
            let bitrate_kbps = f.get("tbr").and_then(|b| b.as_f64()).or_else(|| f.get("abr").and_then(|b| b.as_f64()));

            let language_name = resolve_language_display_name(language.as_deref(), format_note.as_deref(), is_original);

            // Deduplicate: If an audio track with the same language and is_original state exists, keep the one with higher bitrate
            if let Some(existing) = tracks.iter_mut().find(|t| t.language == language && (t.is_original == is_original || language.is_some())) {
                if bitrate_kbps.unwrap_or(0.0) > existing.bitrate_kbps.unwrap_or(0.0) {
                    existing.format_id = format_id;
                    existing.format_note = format_note;
                    existing.bitrate_kbps = bitrate_kbps;
                }
            } else {
                tracks.push(AudioTrackInfo {
                    format_id,
                    language,
                    language_name,
                    format_note,
                    is_original,
                    bitrate_kbps,
                });
            }
        }
    }

    if tracks.len() == 1 {
        tracks[0].is_original = true;
    } else if !tracks.is_empty() && !tracks.iter().any(|t| t.is_original) {
        if let Some(first_non_dub) = tracks.iter_mut().find(|t| !t.language_name.contains("Dubbed")) {
            first_non_dub.is_original = true;
            first_non_dub.language_name = format!("{} [Original]", first_non_dub.language_name);
        } else {
            tracks[0].is_original = true;
        }
    }

    tracks.sort_by(|a, b| {
        b.is_original.cmp(&a.is_original)
            .then_with(|| a.language_name.cmp(&b.language_name))
    });

    tracks
}

pub fn build_format_selector(audio_format_id: Option<&str>) -> String {
    if let Some(aid) = audio_format_id {
        let trimmed = aid.trim();
        if !trimmed.is_empty() {
            return format!("bestvideo+{id}/bestvideo*+{id}/best", id = trimmed);
        }
    }
    "bestvideo+bestaudio[format_note*=original]/bestvideo+bestaudio/best".to_string()
}

/// Builds a tier-aware yt-dlp `--format` selector respecting both custom audio tracks and an
/// optional maximum video height ceiling (`max_height`).
/// Crucially, `FormatFallbackTier::BestCombined` always prefers a single pre-muxed progressive
/// stream (no FFmpeg merge or 2x remux disk space needed), even when an `audio_format_id` is set.
pub fn build_tier_format_selector(
    tier: FormatFallbackTier,
    audio_format_id: Option<&str>,
    max_height: Option<u32>,
) -> String {
    let h = max_height
        .map(|v| format!("[height<={}]", v))
        .unwrap_or_default();
    let aid_clean = audio_format_id
        .map(str::trim)
        .filter(|s| !s.is_empty());

    match tier {
        FormatFallbackTier::BestCombined => {
            if let Some(m) = max_height {
                format!("best[ext=mp4][height<={m}]/best[height<={m}]/best[ext=mp4]/best")
            } else {
                "best[ext=mp4]/best".to_string()
            }
        }
        FormatFallbackTier::BestSeparateMp4 | FormatFallbackTier::BestSeparateMkv => {
            if let Some(id) = aid_clean {
                format!(
                    "bestvideo{h}+{id}/bestvideo*{h}+{id}/best{h}/best",
                    h = h,
                    id = id
                )
            } else {
                format!(
                    "bestvideo{h}+bestaudio[format_note*=original]/bestvideo{h}+bestaudio/bestvideo*{h}+bestaudio/bestvideo{h}+bestaudio*/best{h}/best",
                    h = h
                )
            }
        }
    }
}

pub fn probe_media(
    url: &str,
    browser_pref: Option<&str>,
    cookie_path_pref: Option<&str>,
) -> Result<YoutubeProbeResult, String> {
    let ytdlp_path = crate::media::find_ytdlp_cmd().ok_or_else(|| {
        "yt-dlp executable was not found. Please ensure yt-dlp is installed and available on your PATH.".to_string()
    })?;

    let normalized_url = normalize_youtube_url(url);
    let auth_mode = resolve_auth_mode(browser_pref, cookie_path_pref);
    let strategy_chain = get_auth_strategy_chain(&auth_mode);

    let mut last_stderr = String::new();
    let mut attempted_auths: Vec<String> = Vec::new();

    for auth in &strategy_chain {
        let auth_label = match auth {
            YoutubeAuthMode::None => "Unauthenticated".to_string(),
            YoutubeAuthMode::Browser(b) => format!("Browser ({b})"),
            YoutubeAuthMode::CookieFile(_) => "CookieFile".to_string(),
            YoutubeAuthMode::Auto => "Auto".to_string(),
        };
        attempted_auths.push(auth_label.clone());

        let args = build_probe_args(&normalized_url, auth);

        println!(
            "[YouTube Media Probe] Executing: {} {}",
            ytdlp_path.display(),
            sanitize_args_for_logging(&args)
        );

        let output = match Command::new(&ytdlp_path).args(&args).output() {
            Ok(out) => out,
            Err(e) => {
                return Err(format!(
                    "Failed to execute yt-dlp at {}: {}",
                    ytdlp_path.display(),
                    e
                ));
            }
        };

        if output.status.success() {
            let json_str = String::from_utf8_lossy(&output.stdout);
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&json_str) {
                let license = parsed
                    .get("license")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let is_safe = if let Some(lic) = &license {
                    let lower = lic.to_lowercase();
                    lower.contains("creative commons") || lower.contains("reuse allowed")
                } else {
                    false
                };
                let title = parsed.get("title").and_then(|v| v.as_str()).map(|s| s.to_string());
                let duration = parsed.get("duration").and_then(|v| v.as_f64());
                let formats = parsed.get("formats").and_then(|v| v.as_array()).map(|a| a.as_slice()).unwrap_or(&[]);
                let audio_tracks = parse_audio_tracks_from_formats(formats);
                let default_audio_format_id = audio_tracks.first().map(|t| t.format_id.clone());
                let (available_qualities, best_quality_label) = parse_video_quality_options_from_formats(formats);

                println!(
                    "[YouTube Media Probe] Success: Title: {:?}, Best Quality: {:?}, Quality Options: {}, Audio Tracks: {}, Default Format: {:?}",
                    title,
                    best_quality_label,
                    available_qualities.len(),
                    audio_tracks.len(),
                    default_audio_format_id
                );

                return Ok(YoutubeProbeResult {
                    is_safe,
                    license,
                    title,
                    duration,
                    audio_tracks,
                    default_audio_format_id,
                    available_qualities,
                    best_quality_label,
                });
            }
        }

        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        last_stderr = stderr.clone();

        if !is_bot_verification_error(&stderr) && !is_cookie_lock_or_access_error(&stderr).0 {
            break;
        }
    }

    Err(format_actionable_error(&last_stderr, &attempted_auths))
}

/// Extracts YouTube video ID from normalized or raw URLs.
pub fn extract_video_id(raw_url: &str) -> Option<String> {
    let normalized = normalize_youtube_url(raw_url);
    if let Some(pos) = normalized.find("v=") {
        let id_part = &normalized[pos + 2..];
        let id = id_part.split(&['&', '#', '/'][..]).next().unwrap_or("");
        if !id.is_empty() {
            return Some(id.to_string());
        }
    }
    None
}

/// Parses video frame rate from ffprobe fraction strings (e.g. "30/1", "24000/1001").
pub fn parse_frame_rate(s: &str) -> Option<f64> {
    let parts: Vec<&str> = s.split('/').collect();
    if parts.len() == 2 {
        let num: f64 = parts[0].trim().parse().ok()?;
        let den: f64 = parts[1].trim().parse().ok()?;
        if den > 0.0 {
            return Some(num / den);
        }
    } else if let Ok(val) = s.trim().parse::<f64>() {
        return Some(val);
    }
    None
}

/// Comprehensive verified quality metadata for a downloaded or cached YouTube video file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownloadedQualityMetadata {
    pub source_url: String,
    pub video_id: Option<String>,
    pub file_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: Option<f64>,
    pub video_codec: Option<String>,
    pub audio_codec: Option<String>,
    pub duration_sec: Option<f64>,
    pub bitrate: Option<u64>,
    pub container: Option<String>,
    pub file_size_bytes: u64,
}

/// Probes media stream properties via ffprobe to rigorously verify actual downloaded quality.
pub fn probe_downloaded_quality(
    path: &Path,
    source_url: &str,
) -> Result<DownloadedQualityMetadata, String> {
    let ffprobe_bin = crate::media::find_ffprobe_cmd()
        .ok_or_else(|| "ffprobe is not installed or not available on PATH".to_string())?;

    let path_str = path.to_string_lossy().to_string();
    let mut cmd = Command::new(&ffprobe_bin);
    cmd.args([
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        &path_str,
    ]);

    let output = cmd
        .output()
        .map_err(|e| format!("Failed to execute ffprobe at {}: {}", ffprobe_bin.display(), e))?;

    if !output.status.success() {
        return Err(format!(
            "ffprobe failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let json: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("Failed to parse ffprobe JSON output: {}", e))?;

    let streams = json
        .get("streams")
        .and_then(|s| s.as_array())
        .ok_or_else(|| "ffprobe JSON missing 'streams' array".to_string())?;

    let video_stream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("video"));

    let audio_stream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("audio"));

    let format_obj = json.get("format");

    let width = video_stream
        .and_then(|s| s.get("width"))
        .and_then(|w| w.as_u64())
        .unwrap_or(0) as u32;

    let height = video_stream
        .and_then(|s| s.get("height"))
        .and_then(|h| h.as_u64())
        .unwrap_or(0) as u32;

    let fps = video_stream.and_then(|s| {
        s.get("r_frame_rate")
            .and_then(|r| r.as_str())
            .and_then(parse_frame_rate)
            .or_else(|| {
                s.get("avg_frame_rate")
                    .and_then(|r| r.as_str())
                    .and_then(parse_frame_rate)
            })
    });

    let video_codec = video_stream
        .and_then(|s| s.get("codec_name"))
        .and_then(|c| c.as_str())
        .map(|s| s.to_string());

    let audio_codec = audio_stream
        .and_then(|s| s.get("codec_name"))
        .and_then(|c| c.as_str())
        .map(|s| s.to_string());

    let duration_sec = format_obj
        .and_then(|f| f.get("duration"))
        .and_then(|d| d.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| {
            video_stream
                .and_then(|s| s.get("duration"))
                .and_then(|d| d.as_str())
                .and_then(|s| s.parse::<f64>().ok())
        });

    let bitrate = format_obj
        .and_then(|f| f.get("bit_rate"))
        .and_then(|b| b.as_str())
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| {
            video_stream
                .and_then(|s| s.get("bit_rate"))
                .and_then(|b| b.as_str())
                .and_then(|s| s.parse::<u64>().ok())
        });

    let container = format_obj
        .and_then(|f| f.get("format_name"))
        .and_then(|fmt| fmt.as_str())
        .map(|fmt| {
            if fmt.contains("mp4") || fmt.contains("mov") {
                "mp4".to_string()
            } else if fmt.contains("matroska") {
                "mkv".to_string()
            } else if fmt.contains("webm") {
                "webm".to_string()
            } else {
                fmt.to_string()
            }
        })
        .or_else(|| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .map(|s| s.to_string())
        });

    let file_size_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let video_id = extract_video_id(source_url);

    Ok(DownloadedQualityMetadata {
        source_url: source_url.to_string(),
        video_id,
        file_path: path.to_path_buf(),
        width,
        height,
        fps,
        video_codec,
        audio_codec,
        duration_sec,
        bitrate,
        container,
        file_size_bytes,
    })
}

pub const QUALITY_CACHE_VERSION: &str = "autoshorts_best_quality_v2";

/// Metadata sidecar recording verified quality information for downloaded or cached files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredQualityMetadata {
    pub version: String,
    pub source_url: String,
    pub video_id: Option<String>,
    pub file_path: String,
    pub width: u32,
    pub height: u32,
    pub fps: Option<f64>,
    pub video_codec: Option<String>,
    pub audio_codec: Option<String>,
    pub duration_sec: Option<f64>,
    pub bitrate: Option<u64>,
    pub container: Option<String>,
    pub file_size_bytes: u64,
    pub tier_used: String,
    pub max_available_height: Option<u32>,
    pub downloaded_at: String,
}

pub fn quality_metadata_path(target_dir: &Path, vid: &str) -> PathBuf {
    target_dir.join(format!("AutoShorts_{}.quality.json", vid))
}

pub fn save_quality_metadata(
    meta: &DownloadedQualityMetadata,
    tier: FormatFallbackTier,
    max_avail_h: Option<u32>,
    target_dir: &Path,
) -> Result<PathBuf, String> {
    let vid = meta.video_id.as_deref().unwrap_or("unknown");
    let json_path = quality_metadata_path(target_dir, vid);
    let stored = StoredQualityMetadata {
        version: QUALITY_CACHE_VERSION.to_string(),
        source_url: meta.source_url.clone(),
        video_id: meta.video_id.clone(),
        file_path: meta.file_path.to_string_lossy().to_string(),
        width: meta.width,
        height: meta.height,
        fps: meta.fps,
        video_codec: meta.video_codec.clone(),
        audio_codec: meta.audio_codec.clone(),
        duration_sec: meta.duration_sec,
        bitrate: meta.bitrate,
        container: meta.container.clone(),
        file_size_bytes: meta.file_size_bytes,
        tier_used: tier.description().to_string(),
        max_available_height: max_avail_h,
        downloaded_at: chrono::Utc::now().to_rfc3339(),
    };
    let json_str = serde_json::to_string_pretty(&stored)
        .map_err(|e| format!("Failed to serialize quality metadata: {e}"))?;
    std::fs::write(&json_path, json_str)
        .map_err(|e| format!("Failed to write quality metadata to {}: {e}", json_path.display()))?;
    Ok(json_path)
}

pub fn read_quality_metadata(target_dir: &Path, vid: &str) -> Option<StoredQualityMetadata> {
    let json_path = quality_metadata_path(target_dir, vid);
    if json_path.exists() {
        if let Ok(content) = std::fs::read_to_string(&json_path) {
            if let Ok(stored) = serde_json::from_str::<StoredQualityMetadata>(&content) {
                return Some(stored);
            }
        }
    }
    None
}

/// Discovered resolution capability from YouTube format metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AvailableQuality {
    pub max_height: u32,
    pub max_width: u32,
    pub max_fps: Option<f64>,
    pub best_vcodec: Option<String>,
    pub best_acodec: Option<String>,
    pub format_id: Option<String>,
}

impl AvailableQuality {
    pub fn is_higher_than(&self, width: u32, height: u32) -> bool {
        if self.max_height == 0 && self.max_width == 0 {
            return false;
        }
        if width == 0 || height == 0 {
            return true;
        }
        let available_area = (self.max_width as u64) * (self.max_height as u64);
        let current_area = (width as u64) * (height as u64);
        if available_area > current_area {
            return true;
        }
        self.max_height > height || (self.max_width > width && self.max_height >= height)
    }
}

/// Fallback format selection tiers for robust highest-quality YouTube ingestion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FormatFallbackTier {
    /// Tier 1: Best separate video + best audio stream, losslessly remuxed into MP4.
    BestSeparateMp4,
    /// Tier 2: Best separate video + best audio stream, losslessly remuxed into MKV (resilient container).
    BestSeparateMkv,
    /// Tier 3: Best combined stream (single progressive stream, no merge needed).
    BestCombined,
}

impl FormatFallbackTier {
    pub fn all() -> &'static [FormatFallbackTier] {
        &[
            FormatFallbackTier::BestSeparateMp4,
            FormatFallbackTier::BestSeparateMkv,
            FormatFallbackTier::BestCombined,
        ]
    }

    pub fn format_selector(&self) -> &'static str {
        match self {
            FormatFallbackTier::BestSeparateMp4 | FormatFallbackTier::BestSeparateMkv => {
                "bestvideo+bestaudio[format_note*=original]/bestvideo+bestaudio/bestvideo*+bestaudio/bestvideo+bestaudio*/best"
            }
            FormatFallbackTier::BestCombined => "best/bestvideo+bestaudio",
        }
    }

    pub fn format_sort(&self) -> &'static str {
        // Deterministic format-sort: prioritize hardware-decodable VP9 and H.264 (AVC)
        // for NVIDIA Turing NVDEC (GTX 1650 lacks AV1 ASIC decode).
        "res,fps,+codec:vp9,+codec:avc,size,br"
    }

    pub fn merge_output_format(&self) -> Option<&'static str> {
        match self {
            FormatFallbackTier::BestSeparateMp4 => Some("mp4"),
            FormatFallbackTier::BestSeparateMkv => Some("mkv"),
            FormatFallbackTier::BestCombined => None,
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            FormatFallbackTier::BestSeparateMp4 => {
                "Tier 1: Best available video + audio (lossless remux to MP4)"
            }
            FormatFallbackTier::BestSeparateMkv => {
                "Tier 2: Best available video + audio (lossless remux to MKV)"
            }
            FormatFallbackTier::BestCombined => {
                "Tier 3: Best available combined progressive stream"
            }
        }
    }
}

/// Builds standardized yt-dlp arguments for metadata probing and format discovery.
/// Guarantees that probe commands (`probe_media`, `query_available_quality`, `check_copyright`)
/// use the exact same format sorting (`--format-sort res,fps,+codec:vp9,+codec:avc,size,br`) as download commands,
/// ensuring that synthetic format IDs (e.g. `140-0`, `140-1`, `251-0`) map 1:1 identically between
/// media probing and download execution.
pub fn build_probe_args(url: &str, auth: &YoutubeAuthMode) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "--ignore-config".to_string(),
        "--no-update".to_string(),
    ];
    args.extend(build_network_args());
    args.extend(build_extractor_args());
    args.extend(vec![
        "--dump-json".to_string(),
        "--no-playlist".to_string(),
        "--format-sort".to_string(),
        FormatFallbackTier::BestSeparateMp4.format_sort().to_string(),
    ]);
    args.extend(build_auth_args(auth));
    args.push(url.to_string());
    args
}

/// Determines whether a filename matches intermediate yt-dlp temporary or stream part patterns.
pub fn is_intermediate_or_part_file(name: &str) -> bool {
    let lower = name.to_lowercase();
    if lower.ends_with(".part")
        || lower.ends_with(".ytdl")
        || lower.contains(".temp.")
        || lower.ends_with(".temp")
    {
        return true;
    }
    // Check for intermediate stream part files like .f251.webm, .f313.mp4, .f137.mp4
    if let Some(pos) = lower.find(".f") {
        let after = &lower[pos + 2..];
        if let Some(dot_pos) = after.find('.') {
            let format_id_candidate = &after[..dot_pos];
            if !format_id_candidate.is_empty()
                && format_id_candidate.chars().all(|c| c.is_ascii_alphanumeric())
            {
                let ext = &after[dot_pos + 1..];
                if ["mp4", "webm", "m4a", "mkv"].contains(&ext) {
                    return true;
                }
            }
        }
    }
    false
}

/// Inspects parsed yt-dlp format metadata to determine the best available video quality.
/// Filters out storyboard/image placeholders and audio-only streams.
pub fn parse_available_quality_from_formats(formats: &[serde_json::Value]) -> Option<AvailableQuality> {
    let mut best_height = 0u32;
    let mut best_width = 0u32;
    let mut best_fps: Option<f64> = None;
    let mut best_vcodec: Option<String> = None;
    let mut best_acodec: Option<String> = None;
    let mut best_format_id: Option<String> = None;
    let mut best_area = 0u64;

    for f in formats {
        let ext = f.get("ext").and_then(|e| e.as_str()).unwrap_or("");
        let vcodec = f.get("vcodec").and_then(|v| v.as_str()).unwrap_or("");
        let note = f.get("format_note").and_then(|n| n.as_str()).unwrap_or("");

        if ext == "mhtml"
            || vcodec == "images"
            || vcodec == "none"
            || note.to_lowercase().contains("storyboard")
        {
            continue;
        }

        let height = f.get("height").and_then(|h| h.as_u64()).unwrap_or(0) as u32;
        let width = f.get("width").and_then(|w| w.as_u64()).unwrap_or(0) as u32;
        let area = (height as u64) * (width as u64);

        if area > best_area || (area == best_area && height > best_height) {
            best_area = area;
            best_height = height;
            best_width = width;
            best_fps = f.get("fps").and_then(|fps| fps.as_f64());
            best_vcodec = Some(vcodec.to_string());
            best_acodec = f.get("acodec").and_then(|a| a.as_str()).map(|s| s.to_string());
            best_format_id = f.get("format_id").and_then(|id| id.as_str()).map(|s| s.to_string());
        }
    }

    if best_height > 0 || best_width > 0 {
        Some(AvailableQuality {
            max_height: best_height,
            max_width: best_width,
            max_fps: best_fps,
            best_vcodec,
            best_acodec,
            format_id: best_format_id,
        })
    } else {
        None
    }
}

/// Inspects parsed yt-dlp format metadata to determine if higher video quality (> current_height) is available.
/// Returns Some(max_height) if higher quality exists, or None if current_height is already the highest available.
#[allow(dead_code)]
pub fn parse_higher_quality_from_formats(
    formats: &[serde_json::Value],
    current_height: u32,
) -> Option<u32> {
    let avail = parse_available_quality_from_formats(formats)?;
    if avail.max_height > current_height {
        Some(avail.max_height)
    } else {
        None
    }
}

/// Parses yt-dlp metadata JSON string to detect if higher video quality (> current_height) is available.
/// Returns Some(max_height) if higher quality exists, or None if current_height is already highest available or parsing fails.
#[allow(dead_code)]
pub fn parse_higher_quality_from_json(json_str: &str, current_height: u32) -> Option<u32> {
    let parsed: serde_json::Value = serde_json::from_str(json_str).ok()?;
    let formats = parsed.get("formats")?.as_array()?;
    parse_higher_quality_from_formats(formats, current_height)
}

/// Maps a nominal resolution short-side height (e.g., 2160, 1440, 1080, 720) to a clean, size-free user label.
pub fn quality_label_for_height(nominal_height: u32) -> String {
    if nominal_height >= 4320 {
        "8K (4320p)".to_string()
    } else if nominal_height >= 2160 {
        "4K (2160p)".to_string()
    } else if nominal_height >= 1440 {
        "2K (1440p)".to_string()
    } else if nominal_height >= 1080 {
        "Full HD (1080p)".to_string()
    } else if nominal_height >= 720 {
        "HD (720p)".to_string()
    } else if nominal_height >= 480 {
        "SD (480p)".to_string()
    } else {
        format!("{}p", nominal_height)
    }
}

/// Extracts selectable video quality choices (highest first, without file sizes) and the best detected quality label
/// from yt-dlp `formats` metadata. Uses short-side resolution so portrait 1080x1920 isn't mislabeled as 2K.
pub fn parse_video_quality_options_from_formats(
    formats: &[serde_json::Value],
) -> (Vec<VideoQualityOption>, Option<String>) {
    let Some(avail) = parse_available_quality_from_formats(formats) else {
        return (Vec::new(), None);
    };

    let is_portrait = avail.max_width > 0 && avail.max_height > avail.max_width;
    let nominal_best = if avail.max_width > 0 && avail.max_height > 0 {
        avail.max_width.min(avail.max_height)
    } else {
        avail.max_height
    };

    let best_label = quality_label_for_height(nominal_best);
    let mut options: Vec<VideoQualityOption> = Vec::new();

    if nominal_best >= 2160 {
        if nominal_best >= 4320 {
            options.push(VideoQualityOption {
                height: avail.max_height,
                label: "8K (4320p)".to_string(),
            });
            options.push(VideoQualityOption {
                height: if is_portrait { 3840 } else { 2160 },
                label: "4K (2160p)".to_string(),
            });
        } else {
            options.push(VideoQualityOption {
                height: avail.max_height,
                label: "4K (2160p)".to_string(),
            });
        }
        options.push(VideoQualityOption {
            height: if is_portrait { 1920 } else { 1080 },
            label: "Full HD (1080p)".to_string(),
        });
    } else if nominal_best >= 1440 {
        options.push(VideoQualityOption {
            height: avail.max_height,
            label: "2K (1440p)".to_string(),
        });
        options.push(VideoQualityOption {
            height: if is_portrait { 1920 } else { 1080 },
            label: "Full HD (1080p)".to_string(),
        });
    } else {
        options.push(VideoQualityOption {
            height: avail.max_height,
            label: best_label.clone(),
        });
    }

    (options, Some(best_label))
}

/// Estimated download footprint across resolution brackets from yt-dlp metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct FormatSizeProfile {
    pub available: AvailableQuality,
    pub duration_sec: Option<f64>,
    /// Pairs of `(max_height_bracket, estimated_video_plus_audio_bytes)` sorted descending by height.
    pub tier_sizes: Vec<(u32, u64)>,
}

fn estimate_format_bytes(fmt: &serde_json::Value, duration_sec: Option<f64>) -> Option<u64> {
    if let Some(sz) = fmt.get("filesize").and_then(|v| v.as_u64()) {
        if sz > 0 {
            return Some(sz);
        }
    }
    if let Some(approx) = fmt.get("filesize_approx").and_then(|v| v.as_u64()) {
        if approx > 0 {
            return Some(approx);
        }
    }
    if let (Some(tbr_kbps), Some(dur)) = (fmt.get("tbr").and_then(|v| v.as_f64()), duration_sec) {
        if tbr_kbps > 0.0 && dur > 0.0 {
            return Some(((tbr_kbps * 1000.0 / 8.0) * dur) as u64);
        }
    }
    None
}

/// Extracts `AvailableQuality`, duration, and estimated download sizes by resolution bracket from parsed yt-dlp JSON.
pub fn parse_format_size_profile(parsed: &serde_json::Value) -> Option<FormatSizeProfile> {
    let formats = parsed.get("formats")?.as_array()?;
    let available = parse_available_quality_from_formats(formats)?;
    let duration_sec = parsed.get("duration").and_then(|d| d.as_f64());

    // Estimate audio stream footprint (typical best/m4a stream like format 140/251).
    let mut best_audio_bytes = 0u64;
    for f in formats {
        let vcodec = f.get("vcodec").and_then(|v| v.as_str()).unwrap_or("");
        let acodec = f.get("acodec").and_then(|a| a.as_str()).unwrap_or("");
        if vcodec == "none" && acodec != "none" && !acodec.is_empty() {
            if let Some(sz) = estimate_format_bytes(f, duration_sec) {
                if sz > best_audio_bytes {
                    best_audio_bytes = sz;
                }
            }
        }
    }
    if best_audio_bytes == 0 {
        if let Some(dur) = duration_sec {
            // Fallback ~128 kbps audio estimate
            best_audio_bytes = (dur * 16_000.0) as u64;
        }
    }

    // Brackets matching `--format-sort res,fps,+codec:vp9,+codec:avc,size,br`
    let brackets: &[(u32, u32)] = &[
        (1441, 2160),
        (1081, 1440),
        (721, 1080),
        (481, 720),
        (361, 480),
        (1, 360),
    ];

    let mut tier_sizes = Vec::new();
    for &(min_h, max_h) in brackets {
        // Mirror format_sort preference: prefer vp9/avc https streams over av1 or m3u8 bloat when estimating
        let mut selected_bytes: Option<(u8, u64)> = None;
        for f in formats {
            let ext = f.get("ext").and_then(|e| e.as_str()).unwrap_or("");
            let vcodec = f.get("vcodec").and_then(|v| v.as_str()).unwrap_or("");
            if ext == "mhtml" || vcodec == "images" || vcodec == "none" || vcodec.is_empty() {
                continue;
            }
            let h = f.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            if h < min_h || h > max_h {
                continue;
            }
            let Some(v_bytes) = estimate_format_bytes(f, duration_sec) else {
                continue;
            };
            let proto = f.get("protocol").and_then(|p| p.as_str()).unwrap_or("");
            let is_direct = !proto.contains("m3u8");
            let codec_rank: u8 = if vcodec.contains("vp9") || vcodec.contains("vp09") {
                if is_direct { 4 } else { 2 }
            } else if vcodec.contains("avc") {
                if is_direct { 3 } else { 1 }
            } else {
                0
            };
            let total_bytes = v_bytes + best_audio_bytes;
            match selected_bytes {
                None => selected_bytes = Some((codec_rank, total_bytes)),
                Some((best_rank, best_sz)) => {
                    if codec_rank > best_rank || (codec_rank == best_rank && total_bytes > best_sz) {
                        selected_bytes = Some((codec_rank, total_bytes));
                    }
                }
            }
        }
        if let Some((_, sz)) = selected_bytes {
            tier_sizes.push((max_h, sz));
        }
    }

    Some(FormatSizeProfile {
        available,
        duration_sec,
        tier_sizes,
    })
}

/// Determines the safest maximum video height ceiling given video duration, estimated sizes,
/// and free disk space (separate-stream remux requires ~2.2x source size + 512 MiB headroom).
pub fn determine_safe_max_height(
    duration_sec: Option<f64>,
    tier_sizes: &[(u32, u64)],
    free_disk_bytes: Option<u64>,
) -> (Option<u32>, String) {
    if let Ok(env_val) = std::env::var("AUTOSHORTS_YOUTUBE_MAX_HEIGHT") {
        if let Ok(h) = env_val.trim().parse::<u32>() {
            if h > 0 {
                return (Some(h), format!("AUTOSHORTS_YOUTUBE_MAX_HEIGHT={h}"));
            }
        }
    }

    let allow_4k_longform = std::env::var("AUTOSHORTS_YOUTUBE_ALLOW_4K_LONGFORM")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
        .unwrap_or(false);

    // Long podcasts (> 30 min) take 1+ hour and several GBs in 4K while AutoShorts renders 1080x1920 shorts.
    let mut cap: Option<u32> = if !allow_4k_longform && duration_sec.unwrap_or(0.0) > 1800.0 {
        Some(1080)
    } else {
        None
    };
    let mut reason = if cap == Some(1080) {
        format!(
            "long-form efficiency cap ({:.0}m > 30m)",
            duration_sec.unwrap_or(0.0) / 60.0
        )
    } else {
        "best available quality".to_string()
    };

    if let Some(free) = free_disk_bytes {
        const REMUX_MULTIPLIER: f64 = 2.2;
        const HEADROOM_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB buffer

        if !tier_sizes.is_empty() {
            let mut chosen: Option<(u32, u64)> = None;
            for &(h, est_bytes) in tier_sizes {
                if let Some(c) = cap {
                    if h > c {
                        continue;
                    }
                }
                let required = (est_bytes as f64 * REMUX_MULTIPLIER) as u64 + HEADROOM_BYTES;
                if required <= free {
                    chosen = Some((h, est_bytes));
                    break;
                }
            }

            if let Some((h, est_bytes)) = chosen {
                if cap.map(|c| h < c).unwrap_or(true) {
                    // Only report disk-space downgrade if it stepped below the highest tier
                    if let Some(&(top_h, _)) = tier_sizes.first() {
                        if h < top_h && cap.map(|c| h < c).unwrap_or(true) {
                            reason = format!(
                                "disk-space guard ({:.2} GB free; {}p ~{:.2} GB fits 2.2x remux)",
                                free as f64 / (1024.0 * 1024.0 * 1024.0),
                                h,
                                est_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                            );
                        }
                    }
                    cap = Some(h);
                }
            } else if let Some(&(lowest_h, _)) = tier_sizes.last() {
                cap = Some(cap.map(|c| c.min(lowest_h)).unwrap_or(lowest_h));
                reason = format!(
                    "critical low disk space ({:.2} GB free)",
                    free as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
        } else if free < 3 * 1024 * 1024 * 1024 {
            cap = Some(cap.map(|c| c.min(720)).unwrap_or(720));
            reason = format!(
                "low disk space guard ({:.2} GB free)",
                free as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        } else if free < 10 * 1024 * 1024 * 1024 && duration_sec.unwrap_or(0.0) > 600.0 {
            cap = Some(cap.map(|c| c.min(1080)).unwrap_or(1080));
            reason = format!(
                "disk-space safety guard ({:.2} GB free)",
                free as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
    }

    (cap, reason)
}

/// Steps down the maximum target height after a remux/postprocessing failure.
pub fn step_down_max_height(current: Option<u32>, available_max: Option<u32>) -> u32 {
    let effective = current.or(available_max).unwrap_or(2160);
    if effective > 1080 {
        1080
    } else if effective > 720 {
        720
    } else if effective > 480 {
        480
    } else {
        360
    }
}

/// Removes intermediate `.f*`, `.part`, `.ytdl`, `.temp.*` files matching `file_prefix` inside `target_dir`.
/// Never removes completed `.mp4`/`.mkv`/`.webm` output files.
pub fn cleanup_intermediate_download_files(target_dir: &Path, file_prefix: &str) -> usize {
    let mut removed = 0usize;
    let Ok(entries) = std::fs::read_dir(target_dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if fname.starts_with(file_prefix) && is_intermediate_or_part_file(fname) {
            if std::fs::remove_file(&path).is_ok() {
                println!(
                    "[YouTube Cleanup] Removed intermediate file after failed tier: {}",
                    path.display()
                );
                removed += 1;
            }
        }
    }
    removed
}

/// Queries yt-dlp metadata to determine available video quality and estimated format sizes.
pub fn query_available_quality_with_sizes(
    ytdlp_path: &Path,
    normalized_url: &str,
    auth_mode: &YoutubeAuthMode,
) -> Result<FormatSizeProfile, String> {
    let strategy_chain = get_auth_strategy_chain(auth_mode);
    let mut last_err = String::new();

    for auth in &strategy_chain {
        let args = build_probe_args(normalized_url, auth);

        let output = match Command::new(ytdlp_path).args(&args).output() {
            Ok(out) => out,
            Err(e) => return Err(format!("Failed to execute yt-dlp: {}", e)),
        };

        if output.status.success() {
            let json_str = String::from_utf8_lossy(&output.stdout);
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&json_str) {
                if let Some(profile) = parse_format_size_profile(&parsed) {
                    return Ok(profile);
                }
            }
        }
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        last_err = stderr.clone();

        if !is_bot_verification_error(&stderr) && !is_cookie_lock_or_access_error(&stderr).0 {
            break;
        }
    }

    Err(last_err)
}

/// Queries yt-dlp metadata to determine available video quality using the configured authentication strategy chain.
pub fn query_available_quality(
    ytdlp_path: &Path,
    normalized_url: &str,
    auth_mode: &YoutubeAuthMode,
) -> Result<AvailableQuality, String> {
    query_available_quality_with_sizes(ytdlp_path, normalized_url, auth_mode).map(|p| p.available)
}

/// Queries yt-dlp metadata to detect if higher video quality (> current_height) is available on YouTube.
/// Returns Some(max_height) if higher quality exists, or None if current_height is already highest available or query fails.
#[allow(dead_code)]
pub fn detect_higher_quality_available(
    ytdlp_path: &Path,
    normalized_url: &str,
    auth: &YoutubeAuthMode,
    current_height: u32,
) -> Option<u32> {
    let avail = query_available_quality(ytdlp_path, normalized_url, auth).ok()?;
    if avail.max_height > current_height {
        Some(avail.max_height)
    } else {
        None
    }
}

/// Resolves the target maximum video height ceiling, honoring explicit user quality choices
/// while blocking choices (such as 4K) that physically cannot fit separate-stream remuxing on disk.
pub fn resolve_target_max_height(
    explicit_max_height: Option<u32>,
    duration_sec: Option<f64>,
    tier_sizes: &[(u32, u64)],
    free_disk_bytes: Option<u64>,
) -> Result<(Option<u32>, String), String> {
    let Some(req_h) = explicit_max_height.filter(|&h| h > 0) else {
        return Ok(determine_safe_max_height(duration_sec, tier_sizes, free_disk_bytes));
    };

    const REMUX_MULTIPLIER: f64 = 2.2;
    const HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
    let label = quality_label_for_height(req_h);

    if let Some(free) = free_disk_bytes {
        if let Some(&(matched_h, est_bytes)) = tier_sizes.iter().find(|&&(h, _)| h <= req_h) {
            let required = (est_bytes as f64 * REMUX_MULTIPLIER) as u64 + HEADROOM_BYTES;
            if required > free {
                let req_gb = required as f64 / (1024.0 * 1024.0 * 1024.0);
                let free_gb = free as f64 / (1024.0 * 1024.0 * 1024.0);
                let advice = if req_h > 1080 {
                    "Please choose Full HD (1080p) or free up space on the drive."
                } else {
                    "Please free up space on the drive before downloading."
                };
                return Err(format!(
                    "Not enough free space in Downloads for {} remux (~{:.1} GB peak needed including temporary merge files, {:.2} GB free). {}",
                    label, req_gb, free_gb, advice
                ));
            }
            return Ok((
                Some(req_h),
                format!(
                    "user selected {} ({:.2} GB free, {}p fits)",
                    label,
                    free as f64 / (1024.0 * 1024.0 * 1024.0),
                    matched_h
                ),
            ));
        }
    }

    Ok((Some(req_h), format!("user selected {}", label)))
}

/// Runs yt-dlp to download the YouTube video with live progress callbacks, authenticated browser cookies,
/// optional custom audio track selection, and robust post-download verification.
pub fn download_video_with_audio_track_progress<F>(
    url: &str,
    target_dir: &Path,
    audio_format_id: Option<&str>,
    browser_pref: Option<&str>,
    cookie_path_pref: Option<&str>,
    on_progress: F,
) -> Result<PathBuf, String>
where
    F: Fn(YoutubeDownloadProgress) + Send + Sync,
{
    download_video_with_options(
        url,
        target_dir,
        audio_format_id,
        None,
        browser_pref,
        cookie_path_pref,
        on_progress,
    )
}

/// Runs yt-dlp to download the YouTube video with live progress callbacks, authenticated browser cookies,
/// optional custom audio track selection, optional explicit max resolution ceiling (`max_height_override`),
/// and robust post-download verification.
pub fn download_video_with_options<F>(
    url: &str,
    target_dir: &Path,
    audio_format_id: Option<&str>,
    max_height_override: Option<u32>,
    browser_pref: Option<&str>,
    cookie_path_pref: Option<&str>,
    on_progress: F,
) -> Result<PathBuf, String>
where
    F: Fn(YoutubeDownloadProgress) + Send + Sync,
{
    let ytdlp_path = crate::media::find_ytdlp_cmd().ok_or_else(|| {
        "yt-dlp executable was not found. Please ensure yt-dlp is installed and available on your PATH.".to_string()
    })?;

    std::fs::create_dir_all(target_dir)
        .map_err(|e| format!("Failed to create download target dir: {e}"))?;

    on_progress(YoutubeDownloadProgress {
        percent: 2.0,
        stage: "probing".to_string(),
        speed: None,
        eta: None,
        downloaded: None,
        total: None,
        status_text: "Checking disk space & best video quality...".to_string(),
    });

    let normalized_url = normalize_youtube_url(url);
    let video_id = extract_video_id(&normalized_url);
    let auth_mode = resolve_auth_mode(browser_pref, cookie_path_pref);
    let strategy_chain = get_auth_strategy_chain(&auth_mode);

    let audio_tag = audio_format_id
        .map(|aid| format!("_{}", aid.replace(['/', '\\', ':', '*', '?', '"', '<', '>', '|'], "_")))
        .unwrap_or_default();

    let free_disk = available_disk_bytes(target_dir);
    println!(
        "[YouTube Download] Target directory: {} (Free disk space: {})",
        target_dir.display(),
        free_disk
            .map(|b| format!("{:.2} GB", b as f64 / (1024.0 * 1024.0 * 1024.0)))
            .unwrap_or_else(|| "unknown".to_string())
    );

    if let Some(free) = free_disk {
        if free < 200 * 1024 * 1024 {
            return Err(format!(
                "Insufficient disk space in {} ({:.1} MB free). Free up space on this drive before downloading.",
                target_dir.display(),
                free as f64 / (1024.0 * 1024.0)
            ));
        }
    }

    // Query available quality + sizes once upfront if possible
    let size_profile = query_available_quality_with_sizes(&ytdlp_path, &normalized_url, &auth_mode).ok();
    let mut available_target = size_profile.as_ref().map(|p| p.available.clone());
    let (initial_max_height, height_reason) = match &size_profile {
        Some(p) => resolve_target_max_height(max_height_override, p.duration_sec, &p.tier_sizes, free_disk)?,
        None => resolve_target_max_height(max_height_override, None, &[], free_disk)?,
    };
    println!(
        "[YouTube Download] Format ceiling: {:?} ({})",
        initial_max_height
            .map(|h| format!("{h}p"))
            .unwrap_or_else(|| "uncapped".to_string()),
        height_reason
    );

    // 0. Cache Inspection & Invalidation:
    if let Some(ref vid) = video_id {
        let possible_cached = if !audio_tag.is_empty() {
            vec![
                target_dir.join(format!("AutoShorts_{}{}.mp4", vid, audio_tag)),
                target_dir.join(format!("AutoShorts_{}{}.mkv", vid, audio_tag)),
                target_dir.join(format!("AutoShorts_{}{}.webm", vid, audio_tag)),
            ]
        } else {
            vec![
                target_dir.join(format!("AutoShorts_{}.mp4", vid)),
                target_dir.join(format!("AutoShorts_{}.mkv", vid)),
                target_dir.join(format!("AutoShorts_{}.webm", vid)),
            ]
        };

        for candidate in &possible_cached {
            if candidate.exists() && candidate.metadata().map(|m| m.len() > 0).unwrap_or(false) {
                if let Ok(cached_meta) = probe_downloaded_quality(candidate, &normalized_url) {
                    if cached_meta.height > 0 && cached_meta.duration_sec.unwrap_or(0.0) > 0.0 {
                        let sidecar = read_quality_metadata(target_dir, vid);
                        let is_v2_verified = sidecar.as_ref()
                            .map(|s| s.version == QUALITY_CACHE_VERSION && s.width == cached_meta.width && s.height == cached_meta.height)
                            .unwrap_or(false);

                        if let Some(ref avail) = available_target {
                            let target_cap = initial_max_height.unwrap_or(u32::MAX);
                            let upgrade_wanted = avail.max_height.min(target_cap) > cached_meta.height
                                && avail.is_higher_than(cached_meta.width, cached_meta.height);
                            if upgrade_wanted {
                                println!(
                                    "[YouTube Cache] Existing file {} ({}x{}) is lower quality than target ({}p). Invalidating cache to upgrade.",
                                    candidate.display(),
                                    cached_meta.width,
                                    cached_meta.height,
                                    avail.max_height.min(target_cap)
                                );
                                let _ = std::fs::remove_file(candidate);
                                let _ = std::fs::remove_file(quality_metadata_path(target_dir, vid));
                                continue;
                            }
                        }

                        // Not invalidated: valid cache hit!
                        println!(
                            "[YouTube Cache] Valid cache hit: Existing file {} already satisfies target resolution ({}x{}). Reusing.",
                            candidate.display(),
                            cached_meta.width,
                            cached_meta.height
                        );
                        if !is_v2_verified {
                            let _ = save_quality_metadata(
                                &cached_meta,
                                FormatFallbackTier::BestSeparateMp4,
                                available_target.as_ref().map(|a| a.max_height),
                                target_dir,
                            );
                        }
                        on_progress(YoutubeDownloadProgress {
                            percent: 100.0,
                            stage: "complete".to_string(),
                            speed: None,
                            eta: None,
                            downloaded: Some(format_bytes_human(cached_meta.file_size_bytes)),
                            total: Some(format_bytes_human(cached_meta.file_size_bytes)),
                            status_text: "Found cached video at target quality!".to_string(),
                        });
                        return Ok(candidate.clone());
                    }
                }
            }
        }
    }

    let file_prefix = if let Some(ref vid) = video_id {
        format!("AutoShorts_{vid}{audio_tag}")
    } else {
        format!("AutoShorts_%(id)s{audio_tag}")
    };
    let cleanup_prefix = if let Some(ref vid) = video_id {
        format!("AutoShorts_{vid}{audio_tag}")
    } else {
        "AutoShorts_".to_string()
    };
    let output_template = target_dir.join(format!("{}.%(ext)s", file_prefix));
    let output_template_str = output_template.to_string_lossy().to_string();

    let mut last_stderr = String::new();
    let mut attempted_auths: Vec<String> = Vec::new();

    for auth in &strategy_chain {
        let auth_label = match auth {
            YoutubeAuthMode::None => "Unauthenticated".to_string(),
            YoutubeAuthMode::Browser(b) => format!("Browser ({b})"),
            YoutubeAuthMode::CookieFile(_) => "CookieFile".to_string(),
            YoutubeAuthMode::Auto => "Auto".to_string(),
        };
        attempted_auths.push(auth_label.clone());

        let mut auth_failed_with_challenge = false;
        let mut fallback_candidate: Option<(PathBuf, DownloadedQualityMetadata, FormatFallbackTier)> = None;
        let mut current_max_height = initial_max_height;

        for tier in FormatFallbackTier::all() {
            println!(
                "[YouTube Download] Attempting auth: '{}', Tier: {} (max_height={:?})",
                auth_label,
                tier.description(),
                current_max_height
            );

            let format_str = build_tier_format_selector(*tier, audio_format_id, current_max_height);

            let mut args: Vec<String> = vec![
                "--ignore-config".to_string(),
                "--no-update".to_string(),
                "--newline".to_string(),
                "--progress".to_string(),
                "--progress-template".to_string(),
                "download:YT_PROGRESS|dl|%(progress.status)s|%(progress._percent_str)s|%(progress._speed_str)s|%(progress._eta_str)s|%(progress.downloaded_bytes)s|%(progress.total_bytes)s|%(progress.total_bytes_estimate)s|%(info.vcodec)s|%(info.acodec)s".to_string(),
                "--progress-template".to_string(),
                "postprocess:YT_PROGRESS|pp|%(progress.status)s|%(progress.postprocessor)s".to_string(),
            ];
            args.extend(build_network_args());
            args.extend(build_extractor_args());
            args.extend(vec![
                "--format".to_string(),
                format_str,
                "--format-sort".to_string(),
                tier.format_sort().to_string(),
            ]);

            if let Some(merge_fmt) = tier.merge_output_format() {
                args.push("--merge-output-format".to_string());
                args.push(merge_fmt.to_string());
            }

            args.extend(vec![
                "-o".to_string(),
                output_template_str.clone(),
                "--print".to_string(),
                "after_move:filepath".to_string(),
                "--print".to_string(),
                "after_move:FORMAT_META:%(vcodec)s|%(resolution)s|%(fps)s|%(acodec)s|%(format_id)s|%(ext)s".to_string(),
                "--no-simulate".to_string(),
                "--no-playlist".to_string(),
            ]);

            if let Some(ffmpeg_path) = crate::media::find_ffmpeg_cmd() {
                if ffmpeg_path.is_absolute() && ffmpeg_path.exists() {
                    args.push("--ffmpeg-location".to_string());
                    args.push(ffmpeg_path.to_string_lossy().to_string());
                }
            }

            args.extend(build_auth_args(auth));
            args.push(normalized_url.clone());

            println!(
                "[YouTube Download] Executing: {} {}",
                ytdlp_path.display(),
                sanitize_args_for_logging(&args)
            );

            on_progress(YoutubeDownloadProgress {
                percent: 5.0,
                stage: "starting".to_string(),
                speed: None,
                eta: None,
                downloaded: None,
                total: None,
                status_text: format!(
                    "Starting {}...",
                    current_max_height
                        .map(|h| format!("up to {h}p download"))
                        .unwrap_or_else(|| "video download".to_string())
                ),
            });

            let needs_merge = tier.merge_output_format().is_some();
            let output = run_ytdlp_with_progress(&ytdlp_path, &args, needs_merge, &on_progress)?;

            let stdout = output.stdout.as_str();
            let stderr = output.stderr.as_str();
            last_stderr = output.stderr.clone();

            if output.status.success() {
                let mut candidates: Vec<PathBuf> = Vec::new();
                let mut format_meta_line: Option<String> = None;

                for line in stdout.lines().rev() {
                    let trimmed = line.trim();
                    if trimmed.starts_with("FORMAT_META:") {
                        if format_meta_line.is_none() {
                            format_meta_line =
                                Some(trimmed.trim_start_matches("FORMAT_META:").to_string());
                        }
                    } else if !trimmed.is_empty() {
                        let p = PathBuf::from(trimmed);
                        if p.exists() && !candidates.contains(&p) {
                            candidates.push(p);
                        }
                    }
                }

                // Canonical expected targets strictly for this video ID
                if let Some(ref vid) = video_id {
                    for ext in &["mp4", "mkv", "webm"] {
                        let p = target_dir.join(format!("AutoShorts_{}.{}", vid, ext));
                        if p.exists() && !candidates.contains(&p) {
                            candidates.push(p);
                        }
                    }
                }

                // Filter and probe candidate:
                // Must exist, non-empty, strictly match video ID (if known), not be intermediate part file,
                // and ffprobe probe must confirm valid video track (height > 0)
                let mut tier_selection: Option<(PathBuf, DownloadedQualityMetadata)> = None;

                for cand in candidates {
                    if !cand.exists() {
                        continue;
                    }
                    if let Some(ref vid) = video_id {
                        let fname = cand.file_name().and_then(|n| n.to_str()).unwrap_or("");
                        let expected = format!("AutoShorts_{}", vid);
                        if !fname.starts_with(&expected) {
                            continue;
                        }
                    }
                    if let Some(fname) = cand.file_name().and_then(|n| n.to_str()) {
                        if is_intermediate_or_part_file(fname) {
                            continue;
                        }
                    }
                    let file_size = std::fs::metadata(&cand).map(|m| m.len()).unwrap_or(0);
                    if file_size == 0 {
                        continue;
                    }

                    if let Ok(meta) = probe_downloaded_quality(&cand, &normalized_url) {
                        if meta.height > 0 && meta.video_codec.is_some() {
                            tier_selection = Some((cand, meta));
                            break;
                        }
                    }
                }

                if let Some((downloaded_file, meta)) = tier_selection {
                    // If available_target was not resolved upfront, try querying quality with the current working auth
                    if available_target.is_none() {
                        available_target = query_available_quality(&ytdlp_path, &normalized_url, auth).ok();
                    }

                    // Check if downloaded stream achieves the effective target height
                    let effective_avail_max = match (available_target.as_ref(), current_max_height) {
                        (Some(avail), Some(cap)) => avail.max_height.min(cap),
                        (Some(avail), None) => avail.max_height,
                        (None, Some(cap)) => cap,
                        (None, None) => 0,
                    };
                    let higher_exists = if let Some(ref avail) = available_target {
                        if let Some(cap) = current_max_height {
                            meta.height < avail.max_height.min(cap)
                        } else {
                            avail.is_higher_than(meta.width, meta.height)
                        }
                    } else {
                        false
                    };

                    if (higher_exists || (meta.height <= 480 && effective_avail_max >= 720))
                        && *tier == FormatFallbackTier::BestSeparateMp4
                    {
                        // Tier 1 (MP4) produced a lower resolution than target.
                        // Keep Tier 1 as fallback_candidate and attempt Tier 2 (MKV).
                        println!(
                            "[YouTube Download] Tier 1 MP4 downloaded {}x{} (meta: {:?}), but higher target resolution is available ({}p). Trying Tier 2 MKV...",
                            meta.width, meta.height, format_meta_line, effective_avail_max
                        );
                        fallback_candidate = Some((downloaded_file, meta, *tier));
                        continue;
                    }

                    // Clean up earlier lower fallback candidate if present and this tier is better or equal
                    if let Some((old_file, old_meta, _)) = fallback_candidate.take() {
                        if meta.height >= old_meta.height && downloaded_file != old_file {
                            let _ = std::fs::remove_file(&old_file);
                        }
                    }

                    println!(
                        "[YouTube Download] SUCCESS with auth '{}' (Tier: {})!\n  Path: {}\n  Resolution: {}x{}\n  FPS: {:?}\n  Bitrate: {:?}\n  Size: {:.2} MB\n  Duration: {:.1}s\n  Container: {:?}\n  Video Codec: {:?}\n  Audio Codec: {:?}\n  Raw Format Meta: {:?}",
                        auth_label,
                        tier.description(),
                        downloaded_file.display(),
                        meta.width,
                        meta.height,
                        meta.fps,
                        meta.bitrate,
                        meta.file_size_bytes as f64 / (1024.0 * 1024.0),
                        meta.duration_sec.unwrap_or(0.0),
                        meta.container,
                        meta.video_codec,
                        meta.audio_codec,
                        format_meta_line
                    );

                    let _ = save_quality_metadata(
                        &meta,
                        *tier,
                        available_target.as_ref().map(|a| a.max_height),
                        target_dir,
                    );
                    on_progress(YoutubeDownloadProgress {
                        percent: 100.0,
                        stage: "complete".to_string(),
                        speed: None,
                        eta: None,
                        downloaded: Some(format_bytes_human(meta.file_size_bytes)),
                        total: Some(format_bytes_human(meta.file_size_bytes)),
                        status_text: format!("Download complete ({}x{})!", meta.width, meta.height),
                    });
                    return Ok(downloaded_file);
                }
            } else {
                println!(
                    "[YouTube Download] Auth '{}' Tier '{}' failed (status {}). Stderr: {}",
                    auth_label,
                    tier.description(),
                    output.status,
                    stderr.trim()
                );

                if is_bot_verification_error(&stderr) || is_cookie_lock_or_access_error(&stderr).0 {
                    auth_failed_with_challenge = true;
                    break;
                }

                // Clean up failed intermediate stream/temp/part files and step down resolution if postprocessing/disk failed
                if is_postprocessing_or_disk_error(&stderr) {
                    cleanup_intermediate_download_files(target_dir, &cleanup_prefix);
                    let next_h = step_down_max_height(
                        current_max_height,
                        available_target.as_ref().map(|a| a.max_height),
                    );
                    println!(
                        "[YouTube Download] Postprocessing/conversion failed (free space now {:?}). Stepping down next tier max height to {}p.",
                        available_disk_bytes(target_dir)
                            .map(|b| format!("{:.2} GB", b as f64 / (1024.0 * 1024.0 * 1024.0))),
                        next_h
                    );
                    current_max_height = Some(next_h);
                }
            }
        }

        // If we had a fallback candidate from an earlier tier (e.g. Tier 1 succeeded at 1080p, but Tier 2 failed),
        // preserve and return that fallback candidate rather than failing!
        if let Some((fallback_file, fallback_meta, fallback_tier)) = fallback_candidate {
            println!(
                "[YouTube Download] Preserving best achievable fallback {}x{} (Tier: {})",
                fallback_meta.width, fallback_meta.height, fallback_tier.description()
            );
            let _ = save_quality_metadata(
                &fallback_meta,
                fallback_tier,
                available_target.as_ref().map(|a| a.max_height),
                target_dir,
            );
            on_progress(YoutubeDownloadProgress {
                percent: 100.0,
                stage: "complete".to_string(),
                speed: None,
                eta: None,
                downloaded: Some(format_bytes_human(fallback_meta.file_size_bytes)),
                total: Some(format_bytes_human(fallback_meta.file_size_bytes)),
                status_text: format!(
                    "Download complete ({}x{})!",
                    fallback_meta.width, fallback_meta.height
                ),
            });
            return Ok(fallback_file);
        }

        if !auth_failed_with_challenge
            && !is_bot_verification_error(&last_stderr)
            && !is_cookie_lock_or_access_error(&last_stderr).0
        {
            break;
        }
    }

    cleanup_intermediate_download_files(target_dir, &cleanup_prefix);
    Err(format_actionable_error(&last_stderr, &attempted_auths))
}

/// Runs yt-dlp to download the YouTube video with authenticated browser cookies, optional custom audio track selection, and robust post-download verification.
pub fn download_video_with_audio_track(
    url: &str,
    target_dir: &Path,
    audio_format_id: Option<&str>,
    browser_pref: Option<&str>,
    cookie_path_pref: Option<&str>,
) -> Result<PathBuf, String> {
    download_video_with_audio_track_progress(
        url,
        target_dir,
        audio_format_id,
        browser_pref,
        cookie_path_pref,
        |_| {},
    )
}

/// Backwards-compatible 4-parameter wrapper for downloading YouTube video with default best audio.
pub fn download_video(
    url: &str,
    target_dir: &Path,
    browser_pref: Option<&str>,
    cookie_path_pref: Option<&str>,
) -> Result<PathBuf, String> {
    download_video_with_audio_track(url, target_dir, None, browser_pref, cookie_path_pref)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Heavy live-network E2E (downloads a full video, ~264 MB). Run explicitly: cargo test --lib test_real_youtube_download_e2e_venv_ytdlp -- --ignored --nocapture
    fn test_real_youtube_download_e2e_venv_ytdlp() {
        // E2E: exercises the full download path (find_ytdlp_cmd discovery ->
        // normalize -> auth chain -> yt-dlp execution -> file verification).
        // Uses a short Creative Commons video to keep the download small.
        let url = "https://www.youtube.com/watch?v=ywd-Ve8a8Tc";
        let target_dir = std::env::temp_dir().join("autoshorts_ytdlp_e2e_test");
        let _ = std::fs::remove_dir_all(&target_dir);
        std::fs::create_dir_all(&target_dir).expect("must create temp download dir");

        let res = download_video(url, &target_dir, Some("auto"), None);
        assert!(res.is_ok(), "download_video failed: {:?}", res.err());

        let downloaded = res.unwrap();
        assert!(
            downloaded.exists(),
            "Downloaded file must exist: {}",
            downloaded.display()
        );
        let size = std::fs::metadata(&downloaded).map(|m| m.len()).unwrap_or(0);
        assert!(size > 0, "Downloaded file must be non-empty");
        println!(
            "[E2E YouTube Download] OK: {} ({} bytes)",
            downloaded.display(),
            size
        );

        let _ = std::fs::remove_dir_all(&target_dir);
    }

    #[test]
    fn test_normalize_youtube_url() {
        assert_eq!(
            normalize_youtube_url("https://www.youtube.com/watch?v=ywd-Ve8a8Tc"),
            "https://www.youtube.com/watch?v=ywd-Ve8a8Tc"
        );
        assert_eq!(
            normalize_youtube_url("https://youtu.be/ywd-Ve8a8Tc?si=abc123xyz"),
            "https://www.youtube.com/watch?v=ywd-Ve8a8Tc"
        );
        assert_eq!(
            normalize_youtube_url("https://www.youtube.com/shorts/ywd-Ve8a8Tc"),
            "https://www.youtube.com/watch?v=ywd-Ve8a8Tc"
        );
        assert_eq!(
            normalize_youtube_url("https://m.youtube.com/watch?v=ywd-Ve8a8Tc&feature=shared"),
            "https://www.youtube.com/watch?v=ywd-Ve8a8Tc"
        );
    }

    #[test]
    fn test_is_bot_verification_error() {
        assert!(is_bot_verification_error("ERROR: [youtube] ywd-Ve8a8Tc: Sign in to confirm you’re not a bot. Use --cookies-from-browser or --cookies"));
        assert!(is_bot_verification_error(
            "ERROR: [youtube] 12345: Sign in to confirm you're not a bot."
        ));
        assert!(is_bot_verification_error(
            "ERROR: [youtube] 12345: Sign in to confirm your age"
        ));
        assert!(!is_bot_verification_error(
            "ERROR: [youtube] 12345: Video unavailable"
        ));
    }

    #[test]
    fn test_is_cookie_lock_or_access_error() {
        let (locked, hint) =
            is_cookie_lock_or_access_error("ERROR: Could not copy Chrome cookie database.");
        assert!(locked);
        assert!(hint.is_some());

        let (dpapi, hint2) = is_cookie_lock_or_access_error("ERROR: Failed to decrypt with DPAPI. See https://github.com/yt-dlp/yt-dlp/issues/10927");
        assert!(dpapi);
        assert!(hint2.is_some());

        let (missing1, hint3) =
            is_cookie_lock_or_access_error("ERROR: could not find Chrome cookies database");
        assert!(missing1);
        assert!(hint3.is_some());

        let (missing2, hint4) = is_cookie_lock_or_access_error(
            "ERROR: cannot find firefox cookies database in profile",
        );
        assert!(missing2);
        assert!(hint4.is_some());
    }

    #[test]
    fn test_resolve_auth_mode() {
        assert_eq!(
            resolve_auth_mode(Some("chrome"), None),
            YoutubeAuthMode::Browser("chrome".to_string())
        );
        assert_eq!(resolve_auth_mode(Some("none"), None), YoutubeAuthMode::None);
        assert_eq!(resolve_auth_mode(Some("auto"), None), YoutubeAuthMode::Auto);
    }

    #[test]
    fn test_format_actionable_error() {
        let err = format_actionable_error(
            "ERROR: [youtube] ywd-Ve8a8Tc: Sign in to confirm you’re not a bot. Use --cookies-from-browser or --cookies",
            &["Unauthenticated".to_string(), "Browser (firefox)".to_string()],
        );
        assert!(err.contains("YouTube Authentication / Bot Verification Required"));
        assert!(err.contains("Actionable Steps to Resolve"));
        assert!(err.contains("Authentication attempts made"));
    }

    #[test]
    fn test_real_youtube_metadata_probe_on_previously_failing_url() {
        // Test copyright check on the previously failing URL
        let url = "https://www.youtube.com/watch?v=ywd-Ve8a8Tc";
        let res = check_copyright(url, Some("auto"), None);
        assert!(
            res.is_ok(),
            "check_copyright on {} failed: {:?}",
            url,
            res.err()
        );
    }

    #[test]
    fn test_query_available_quality_discovers_1080p_on_reported_url() {
        let ytdlp_path = match crate::media::find_ytdlp_cmd() {
            Some(p) => p,
            None => return,
        };
        let url = "https://www.youtube.com/watch?v=1nvcZaD8vQk";
        let avail = query_available_quality(&ytdlp_path, url, &YoutubeAuthMode::Auto)
            .expect("query_available_quality must succeed on 1nvcZaD8vQk");
        println!(
            "[Available Quality for 1nvcZaD8vQk] {}x{} (format_id: {:?})",
            avail.max_width, avail.max_height, avail.format_id
        );
        assert!(
            avail.max_height >= 1080,
            "Expected 1080p or higher available for 1nvcZaD8vQk, got {}",
            avail.max_height
        );
    }

    #[test]
    fn test_format_selection_string_integrity() {
        let tier1 = FormatFallbackTier::BestSeparateMp4;
        assert!(tier1.format_selector().contains("bestvideo+bestaudio"));
        assert!(tier1.format_selector().contains("best"));
    }

    #[test]
    fn test_format_sort_string_integrity() {
        let tier1 = FormatFallbackTier::BestSeparateMp4;
        assert!(tier1.format_sort().contains("res"));
        assert!(tier1.format_sort().contains("fps"));
        assert!(tier1.format_sort().contains("codec"));
        assert!(tier1.format_sort().contains("size"));
        assert!(tier1.format_sort().contains("br"));
    }

    #[test]
    fn test_extractor_and_network_args_defaults() {
        let ext_args = build_extractor_args();
        assert!(
            ext_args.is_empty() || !ext_args.iter().any(|a| a.contains("mweb") || a.contains("android")),
            "Default extractor args must not force mweb/android which drop DASH streams"
        );

        let net_args = build_network_args();
        assert!(
            !net_args.contains(&"--force-ipv4".to_string()) || std::env::var("AUTOSHORTS_YOUTUBE_FORCE_IPV4").is_ok(),
            "Default network args should not unconditionally force IPv4"
        );
    }

    #[test]
    fn test_network_and_extractor_env_overrides() {
        std::env::set_var("AUTOSHORTS_YOUTUBE_FORCE_IPV4", "1");
        assert_eq!(build_network_args(), vec!["--force-ipv4".to_string()]);
        std::env::remove_var("AUTOSHORTS_YOUTUBE_FORCE_IPV4");
        assert!(build_network_args().is_empty());

        std::env::set_var("AUTOSHORTS_YOUTUBE_EXTRACTOR_ARGS", "youtube:player_client=ios");
        assert_eq!(
            build_extractor_args(),
            vec!["--extractor-args".to_string(), "youtube:player_client=ios".to_string()]
        );
        std::env::remove_var("AUTOSHORTS_YOUTUBE_EXTRACTOR_ARGS");
        assert!(build_extractor_args().is_empty());
    }

    #[test]
    fn test_detect_higher_quality_on_regression_url() {
        let regression_metadata = r#"{
            "id": "kbKldiDOgEE",
            "title": "Regression Invariant Test",
            "formats": [
                {"format_id": "18", "ext": "mp4", "height": 360, "width": 640},
                {"format_id": "134", "ext": "mp4", "height": 360, "width": 640},
                {"format_id": "135", "ext": "mp4", "height": 480, "width": 854},
                {"format_id": "136", "ext": "mp4", "height": 720, "width": 1280},
                {"format_id": "137", "ext": "mp4", "height": 1080, "width": 1920}
            ]
        }"#;

        let higher = parse_higher_quality_from_json(regression_metadata, 360);
        assert!(
            higher.is_some(),
            "detect_higher_quality_available should find higher than 360p on kbKldiDOgEE"
        );
        assert!(
            higher.unwrap() >= 720,
            "Higher quality should be at least 720p or 1080p, got {:?}",
            higher
        );
        assert_eq!(
            higher.unwrap(),
            1080,
            "Expected max available height to be 1080"
        );

        assert_eq!(
            parse_higher_quality_from_json(regression_metadata, 1080),
            None
        );

        let low_res_metadata = r#"{
            "id": "kbKldiDOgEE_low_only",
            "formats": [
                {"format_id": "18", "ext": "mp4", "height": 360, "width": 640}
            ]
        }"#;
        assert_eq!(parse_higher_quality_from_json(low_res_metadata, 360), None);
    }

    #[test]
    fn test_extract_video_id() {
        assert_eq!(
            extract_video_id("https://www.youtube.com/watch?v=ywd-Ve8a8Tc"),
            Some("ywd-Ve8a8Tc".to_string())
        );
        assert_eq!(
            extract_video_id("https://youtu.be/QhcY-XE0byw?si=123"),
            Some("QhcY-XE0byw".to_string())
        );
        assert_eq!(
            extract_video_id("https://www.youtube.com/shorts/w6uX9jamcwQ"),
            Some("w6uX9jamcwQ".to_string())
        );
        assert_eq!(
            extract_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ"),
            Some("dQw4w9WgXcQ".to_string())
        );
        assert_eq!(extract_video_id("https://example.com/video.mp4"), None);
    }

    #[test]
    fn test_parse_frame_rate() {
        assert_eq!(parse_frame_rate("30/1"), Some(30.0));
        assert_eq!(parse_frame_rate("25/1"), Some(25.0));
        assert_eq!(parse_frame_rate("60/1"), Some(60.0));
        let fps24 = parse_frame_rate("24000/1001").unwrap();
        assert!((fps24 - 23.976).abs() < 0.01);
        assert_eq!(parse_frame_rate("29.97"), Some(29.97));
        assert_eq!(parse_frame_rate("0/0"), None);
        assert_eq!(parse_frame_rate("invalid"), None);
    }

    #[test]
    fn test_fallback_tiers_properties() {
        let tiers = FormatFallbackTier::all();
        assert_eq!(tiers.len(), 3);

        // Tier 1
        assert_eq!(tiers[0], FormatFallbackTier::BestSeparateMp4);
        assert!(tiers[0].format_selector().contains("bestvideo+bestaudio"));
        assert!(tiers[0].format_sort().contains("res,fps"));
        assert_eq!(tiers[0].merge_output_format(), Some("mp4"));

        // Tier 2
        assert_eq!(tiers[1], FormatFallbackTier::BestSeparateMkv);
        assert!(tiers[1].format_selector().contains("bestvideo+bestaudio"));
        assert_eq!(tiers[1].merge_output_format(), Some("mkv"));

        // Tier 3
        assert_eq!(tiers[2], FormatFallbackTier::BestCombined);
        assert!(tiers[2].format_selector().contains("best"));
        assert_eq!(tiers[2].merge_output_format(), None);
    }

    #[test]
    fn test_detect_higher_quality_1080p_maximum_fixture() {
        let max_1080p_metadata = r#"{
            "id": "vid_1080p_max",
            "title": "1080p Max Video",
            "formats": [
                {"format_id": "18", "ext": "mp4", "height": 360, "width": 640, "vcodec": "avc1"},
                {"format_id": "136", "ext": "mp4", "height": 720, "width": 1280, "vcodec": "avc1"},
                {"format_id": "137", "ext": "mp4", "height": 1080, "width": 1920, "vcodec": "avc1"}
            ]
        }"#;

        assert_eq!(parse_higher_quality_from_json(max_1080p_metadata, 720), Some(1080));
        assert_eq!(parse_higher_quality_from_json(max_1080p_metadata, 1080), None);
    }

    #[test]
    fn test_detect_higher_quality_1440p_max_fixture() {
        let max_1440p_metadata = r#"{
            "id": "QhcY-XE0byw",
            "title": "1440p Max Video",
            "formats": [
                {"format_id": "136", "ext": "mp4", "height": 720, "width": 1280, "vcodec": "avc1"},
                {"format_id": "137", "ext": "mp4", "height": 1080, "width": 1920, "vcodec": "avc1"},
                {"format_id": "271", "ext": "webm", "height": 1440, "width": 2560, "vcodec": "vp9"}
            ]
        }"#;

        assert_eq!(parse_higher_quality_from_json(max_1440p_metadata, 1080), Some(1440));
        assert_eq!(parse_higher_quality_from_json(max_1440p_metadata, 1440), None);
    }

    #[test]
    fn test_detect_higher_quality_4k_and_1440p_fixtures() {
        let multi_res_metadata = r#"{
            "id": "multi_res_4k",
            "title": "4K and 1440p Test Video",
            "formats": [
                {"format_id": "18", "ext": "mp4", "height": 360, "width": 640, "vcodec": "avc1.42001E"},
                {"format_id": "137", "ext": "mp4", "height": 1080, "width": 1920, "vcodec": "avc1.640028"},
                {"format_id": "271", "ext": "webm", "height": 1440, "width": 2560, "vcodec": "vp9"},
                {"format_id": "313", "ext": "webm", "height": 2160, "width": 3840, "vcodec": "vp9"},
                {"format_id": "sb0", "ext": "mhtml", "height": 180, "width": 320, "vcodec": "images"},
                {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2"}
            ]
        }"#;

        // When current is 720p -> detects up to 2160p
        let higher_from_720 = parse_higher_quality_from_json(multi_res_metadata, 720);
        assert_eq!(higher_from_720, Some(2160));

        // When current is 1080p -> detects up to 2160p
        let higher_from_1080 = parse_higher_quality_from_json(multi_res_metadata, 1080);
        assert_eq!(higher_from_1080, Some(2160));

        // When current is 1440p -> detects up to 2160p
        let higher_from_1440 = parse_higher_quality_from_json(multi_res_metadata, 1440);
        assert_eq!(higher_from_1440, Some(2160));

        // When current is 2160p -> already at max quality, returns None
        let higher_from_2160 = parse_higher_quality_from_json(multi_res_metadata, 2160);
        assert_eq!(higher_from_2160, None);
    }

    #[test]
    fn test_separate_video_and_audio_streams_selection_fixture() {
        let fixture = r#"{
            "id": "sep_test",
            "formats": [
                {"format_id": "137", "ext": "mp4", "height": 1080, "width": 1920, "vcodec": "avc1.640028", "acodec": "none"},
                {"format_id": "248", "ext": "webm", "height": 1080, "width": 1920, "vcodec": "vp9", "acodec": "none"},
                {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "abr": 128},
                {"format_id": "251", "ext": "webm", "vcodec": "none", "acodec": "opus", "abr": 160}
            ]
        }"#;

        let parsed: serde_json::Value = serde_json::from_str(fixture).unwrap();
        let formats = parsed.get("formats").unwrap().as_array().unwrap();
        let avail = parse_available_quality_from_formats(formats).unwrap();

        assert_eq!(avail.max_height, 1080);
        assert_eq!(avail.max_width, 1920);
        assert!(avail.best_vcodec.is_some());
    }

    #[test]
    fn test_multiple_codecs_resolution_and_codec_preference_fixture() {
        let multi_codec_json = r#"{
            "id": "multi_codec",
            "formats": [
                {"format_id": "137", "ext": "mp4", "height": 1080, "width": 1920, "vcodec": "avc1.640028"},
                {"format_id": "271", "ext": "webm", "height": 1440, "width": 2560, "vcodec": "vp9"},
                {"format_id": "401", "ext": "mp4", "height": 2160, "width": 3840, "vcodec": "av01.0.12M.08"}
            ]
        }"#;

        let parsed: serde_json::Value = serde_json::from_str(multi_codec_json).unwrap();
        let formats = parsed.get("formats").unwrap().as_array().unwrap();
        let avail = parse_available_quality_from_formats(formats).unwrap();

        assert_eq!(avail.max_height, 2160);
        assert_eq!(avail.max_width, 3840);
        assert_eq!(avail.best_vcodec.as_deref(), Some("av01.0.12M.08"));
    }

    #[test]
    fn test_no_suitable_separate_streams_tier3_combined_fallback() {
        let combined_only_json = r#"{
            "id": "combined_only",
            "formats": [
                {"format_id": "18", "ext": "mp4", "height": 360, "width": 640, "vcodec": "avc1", "acodec": "mp4a.40.2"},
                {"format_id": "22", "ext": "mp4", "height": 720, "width": 1280, "vcodec": "avc1", "acodec": "mp4a.40.2"}
            ]
        }"#;

        let parsed: serde_json::Value = serde_json::from_str(combined_only_json).unwrap();
        let formats = parsed.get("formats").unwrap().as_array().unwrap();
        let avail = parse_available_quality_from_formats(formats).unwrap();

        assert_eq!(avail.max_height, 720);
        assert_eq!(avail.max_width, 1280);

        // Verify Tier 3 combined format selector accepts progressive stream
        let tier3 = FormatFallbackTier::BestCombined;
        assert_eq!(tier3.merge_output_format(), None);
        assert!(tier3.format_selector().contains("best"));
    }

    #[test]
    fn test_fallback_format_required_tier_progression() {
        let tiers = FormatFallbackTier::all();
        assert_eq!(tiers[0], FormatFallbackTier::BestSeparateMp4);
        assert_eq!(tiers[1], FormatFallbackTier::BestSeparateMkv);
        assert_eq!(tiers[2], FormatFallbackTier::BestCombined);

        // Tier 1 uses MP4 container
        assert_eq!(tiers[0].merge_output_format(), Some("mp4"));
        // Tier 2 uses MKV container for resilient AV1/VP9/Opus remuxing
        assert_eq!(tiers[1].merge_output_format(), Some("mkv"));
        // Tier 3 does not remux (progressive direct download)
        assert_eq!(tiers[2].merge_output_format(), None);
    }

    #[test]
    fn test_browser_cookies_unavailable_graceful_handling() {
        let stderr_lock = "ERROR: Could not copy Chrome cookie database. Database is locked.";
        let (is_lock, hint) = is_cookie_lock_or_access_error(stderr_lock);
        assert!(is_lock);
        assert!(hint.is_some());

        let attempted = vec!["Browser (chrome)".to_string(), "Unauthenticated".to_string()];
        let actionable = format_actionable_error(stderr_lock, &attempted);
        assert!(actionable.contains("Browser Cookie Extraction Error"));
        assert!(actionable.contains("Authentication attempts made"));
    }

    #[test]
    fn test_download_failure_explicit_error_diagnostics() {
        let fatal_stderr = "ERROR: [youtube] invalid_id: Video unavailable";
        let attempted = vec!["Unauthenticated".to_string()];
        let err_msg = format_actionable_error(fatal_stderr, &attempted);
        assert!(err_msg.contains("YouTube Download / Metadata Request Failed"));
        assert!(err_msg.contains("Video unavailable"));
        assert!(err_msg.contains("Unauthenticated"));
    }

    #[test]
    fn test_ffmpeg_merge_failure_resilience() {
        // Test that Tier 2 provides an MKV fallback when MP4 remux fails
        let tier2 = FormatFallbackTier::BestSeparateMkv;
        assert_eq!(tier2.merge_output_format(), Some("mkv"));
        assert!(tier2.format_selector().contains("bestvideo+bestaudio"));
    }

    #[test]
    fn test_ffprobe_validation_failure_rejection() {
        let non_existent = PathBuf::from("target/non_existent_video_file_xyz.mp4");
        let probe = probe_downloaded_quality(&non_existent, "https://youtube.com/watch?v=123");
        assert!(probe.is_err(), "Probing non-existent file must return Err");
    }

    #[test]
    fn test_quality_cache_version_semantics_and_sidecar_metadata() {
        let temp_dir = std::env::temp_dir().join("autoshorts_test_cache_version");
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).unwrap();

        let dummy_meta = DownloadedQualityMetadata {
            source_url: "https://www.youtube.com/watch?v=test123".to_string(),
            video_id: Some("test123".to_string()),
            file_path: temp_dir.join("AutoShorts_test123.mp4"),
            width: 3840,
            height: 2160,
            fps: Some(60.0),
            video_codec: Some("av01".to_string()),
            audio_codec: Some("opus".to_string()),
            duration_sec: Some(42.0),
            bitrate: Some(15000000),
            container: Some("mp4".to_string()),
            file_size_bytes: 50000000,
        };

        let saved_path = save_quality_metadata(
            &dummy_meta,
            FormatFallbackTier::BestSeparateMp4,
            Some(2160),
            &temp_dir,
        ).expect("Must save quality metadata");
        assert!(saved_path.exists());

        let read_meta = read_quality_metadata(&temp_dir, "test123").expect("Must read saved metadata");
        assert_eq!(read_meta.version, QUALITY_CACHE_VERSION);
        assert_eq!(read_meta.width, 3840);
        assert_eq!(read_meta.height, 2160);
        assert_eq!(read_meta.video_codec.as_deref(), Some("av01"));
        assert_eq!(read_meta.audio_codec.as_deref(), Some("opus"));
        assert_eq!(read_meta.max_available_height, Some(2160));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_aspect_ratio_ultrawide_and_vertical_shorts_higher_quality_detection() {
        let avail_ultrawide = AvailableQuality {
            max_height: 1080,
            max_width: 2560,
            max_fps: Some(60.0),
            best_vcodec: Some("vp9".to_string()),
            best_acodec: Some("opus".to_string()),
            format_id: Some("271".to_string()),
        };

        // 2560x1080 (ultrawide) is higher than standard 1080p (1920x1080)
        assert!(avail_ultrawide.is_higher_than(1920, 1080));
        // Equal resolution is not higher
        assert!(!avail_ultrawide.is_higher_than(2560, 1080));
        // 4K is higher than ultrawide 1080p
        assert!(!avail_ultrawide.is_higher_than(3840, 2160));

        // Vertical YouTube Short: 1080x1920
        let avail_short = AvailableQuality {
            max_height: 1920,
            max_width: 1080,
            max_fps: Some(30.0),
            best_vcodec: Some("avc1".to_string()),
            best_acodec: Some("mp4a".to_string()),
            format_id: Some("137".to_string()),
        };
        // 1080x1920 is higher than 720x1280
        assert!(avail_short.is_higher_than(720, 1280));
        assert!(!avail_short.is_higher_than(1080, 1920));
    }

    #[test]
    fn test_is_intermediate_or_part_file() {
        assert!(is_intermediate_or_part_file("AutoShorts_abc.f251.webm"));
        assert!(is_intermediate_or_part_file("AutoShorts_abc.f313.mp4"));
        assert!(is_intermediate_or_part_file("AutoShorts_abc.part"));
        assert!(is_intermediate_or_part_file("AutoShorts_abc.ytdl"));
        assert!(is_intermediate_or_part_file("AutoShorts_abc.temp.mp4"));
        assert!(!is_intermediate_or_part_file("AutoShorts_abc.mp4"));
        assert!(!is_intermediate_or_part_file("AutoShorts_abc.mkv"));
        assert!(!is_intermediate_or_part_file("AutoShorts_abc.webm"));
    }

    #[test]
    fn test_probe_downloaded_quality_real_or_fixture() {
        let test_file = PathBuf::from("target/test_1440p_QhcY-XE0byw.mp4");
        if test_file.exists() {
            let meta = probe_downloaded_quality(&test_file, "https://www.youtube.com/watch?v=QhcY-XE0byw");
            assert!(meta.is_ok(), "probe_downloaded_quality failed: {:?}", meta.err());
            let m = meta.unwrap();
            assert_eq!(m.width, 2560);
            assert_eq!(m.height, 1440);
            assert_eq!(m.video_codec, Some("vp9".to_string()));
            assert_eq!(m.audio_codec, Some("opus".to_string()));
            assert_eq!(m.container, Some("mp4".to_string()));
            assert!(m.file_size_bytes > 0);
        }
    }

    #[test]
    #[ignore] // Live 1440p download test: cargo test --lib test_real_youtube_download_1440p_e2e -- --ignored --nocapture
    fn test_real_youtube_download_1440p_e2e() {
        let url = "https://www.youtube.com/watch?v=QhcY-XE0byw";
        let target_dir = std::env::temp_dir().join("autoshorts_1440p_test");
        let _ = std::fs::remove_dir_all(&target_dir);
        std::fs::create_dir_all(&target_dir).expect("must create temp dir");

        let res = download_video(url, &target_dir, Some("auto"), None);
        assert!(res.is_ok(), "1440p download failed: {:?}", res.err());
        let file = res.unwrap();
        assert!(file.exists());

        let meta = probe_downloaded_quality(&file, url).expect("probe must succeed");
        assert_eq!(meta.height, 1440, "Expected 1440p resolution, got {}x{}", meta.width, meta.height);
        assert_eq!(meta.width, 2560);
        println!("[1440p E2E VERIFIED] {}x{} | {:?} | {:?} | {} bytes", meta.width, meta.height, meta.video_codec, meta.audio_codec, meta.file_size_bytes);

        let _ = std::fs::remove_dir_all(&target_dir);
    }

    #[test]
    #[ignore] // Live 4K download test: cargo test --lib test_real_youtube_download_4k_e2e -- --ignored --nocapture
    fn test_real_youtube_download_4k_e2e() {
        let url = "https://www.youtube.com/watch?v=w6uX9jamcwQ";
        let target_dir = std::env::temp_dir().join("autoshorts_4k_test");
        let _ = std::fs::remove_dir_all(&target_dir);
        std::fs::create_dir_all(&target_dir).expect("must create temp dir");

        let res = download_video(url, &target_dir, Some("auto"), None);
        assert!(res.is_ok(), "4K download failed: {:?}", res.err());
        let file = res.unwrap();
        assert!(file.exists());

        let meta = probe_downloaded_quality(&file, url).expect("probe must succeed");
        assert!(meta.width >= 3840 || meta.height >= 1920, "Expected 4K resolution (>=3840 wide or >=1920 high), got {}x{}", meta.width, meta.height);
        println!("[4K E2E VERIFIED] {}x{} | {:?} | {:?} | {} bytes", meta.width, meta.height, meta.video_codec, meta.audio_codec, meta.file_size_bytes);

        let _ = std::fs::remove_dir_all(&target_dir);
    }

    #[test]
    fn test_parse_audio_tracks_multi_language() {
        let formats_json = serde_json::json!([
            {
                "format_id": "137",
                "vcodec": "avc1.640028",
                "acodec": "none",
                "width": 1920,
                "height": 1080,
                "ext": "mp4"
            },
            {
                "format_id": "251-en",
                "vcodec": "none",
                "acodec": "opus",
                "language": "en",
                "format_note": "medium, English translation",
                "tbr": 160.0,
                "ext": "webm"
            },
            {
                "format_id": "251-hi",
                "vcodec": "none",
                "acodec": "opus",
                "language": "hi",
                "format_note": "medium, original",
                "language_preference": 10,
                "tbr": 128.0,
                "ext": "webm"
            },
            {
                "format_id": "251-es",
                "vcodec": "none",
                "acodec": "opus",
                "language": "es",
                "format_note": "medium, Spanish dub",
                "tbr": 128.0,
                "ext": "webm"
            }
        ]);

        let formats = formats_json.as_array().unwrap();
        let tracks = parse_audio_tracks_from_formats(formats);

        assert_eq!(tracks.len(), 3);
        // Original track (Hindi) must be sorted first!
        assert_eq!(tracks[0].format_id, "251-hi");
        assert!(tracks[0].is_original);
        assert!(tracks[0].language_name.to_lowercase().contains("hindi") || tracks[0].language_name.to_lowercase().contains("original"));

        // Other tracks follow
        let en_track = tracks.iter().find(|t| t.format_id == "251-en").unwrap();
        assert!(!en_track.is_original);
        assert_eq!(en_track.language.as_deref(), Some("en"));
    }

    #[test]
    fn test_parse_audio_tracks_single_standard() {
        let formats_json = serde_json::json!([
            {
                "format_id": "137",
                "vcodec": "avc1.640028",
                "acodec": "none",
                "width": 1920,
                "height": 1080,
                "ext": "mp4"
            },
            {
                "format_id": "140",
                "vcodec": "none",
                "acodec": "mp4a.40.2",
                "format_note": "medium",
                "tbr": 128.0,
                "ext": "m4a"
            }
        ]);

        let formats = formats_json.as_array().unwrap();
        let tracks = parse_audio_tracks_from_formats(formats);

        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].format_id, "140");
        assert!(tracks[0].is_original);
    }

    #[test]
    fn test_build_format_selector_with_audio_track() {
        let selector_custom = build_format_selector(Some("251-hi"));
        assert!(selector_custom.contains("251-hi"));

        let selector_default = build_format_selector(None);
        assert!(selector_default.contains("format_note*=original") || selector_default.contains("bestaudio"));
    }

    #[test]
    fn test_youtube_probe_result_serialization_camel_case() {
        let probe = YoutubeProbeResult {
            is_safe: true,
            license: Some("Creative Commons".to_string()),
            title: Some("Sample Video".to_string()),
            duration: Some(120.0),
            audio_tracks: vec![AudioTrackInfo {
                format_id: "251-hi".to_string(),
                language: Some("hi".to_string()),
                language_name: "Hindi [Original]".to_string(),
                format_note: Some("medium, original".to_string()),
                is_original: true,
                bitrate_kbps: Some(128.0),
            }],
            default_audio_format_id: Some("251-hi".to_string()),
            available_qualities: vec![
                VideoQualityOption {
                    height: 2160,
                    label: "4K (2160p)".to_string(),
                },
                VideoQualityOption {
                    height: 1080,
                    label: "Full HD (1080p)".to_string(),
                },
            ],
            best_quality_label: Some("4K (2160p)".to_string()),
        };

        let json = serde_json::to_string(&probe).unwrap();
        assert!(json.contains("\"isSafe\":true"), "Expected camelCase isSafe, got {}", json);
        assert!(json.contains("\"audioTracks\":["), "Expected camelCase audioTracks, got {}", json);
        assert!(json.contains("\"defaultAudioFormatId\":\"251-hi\""), "Expected camelCase defaultAudioFormatId, got {}", json);
        assert!(json.contains("\"formatId\":\"251-hi\""), "Expected camelCase formatId, got {}", json);
        assert!(json.contains("\"isOriginal\":true"), "Expected camelCase isOriginal, got {}", json);
        assert!(json.contains("\"availableQualities\":["), "Expected camelCase availableQualities, got {}", json);
        assert!(json.contains("\"bestQualityLabel\":\"4K (2160p)\""), "Expected camelCase bestQualityLabel, got {}", json);
    }

    #[test]
    fn test_build_probe_args_includes_deterministic_format_sort() {
        let auth = YoutubeAuthMode::None;
        let args = build_probe_args("https://www.youtube.com/watch?v=MNCHAAupzBo", &auth);

        let format_sort_pos = args.iter().position(|a| a == "--format-sort");
        assert!(format_sort_pos.is_some(), "build_probe_args must include --format-sort");
        let sort_val = &args[format_sort_pos.unwrap() + 1];
        assert_eq!(sort_val, FormatFallbackTier::BestSeparateMp4.format_sort());
        assert_eq!(sort_val, "res,fps,+codec:vp9,+codec:avc,size,br");
        assert!(args.contains(&"--dump-json".to_string()));
        assert!(args.contains(&"--no-playlist".to_string()));
    }

    #[test]
    fn test_tier_format_selector_prefers_original() {
        let selector = FormatFallbackTier::BestSeparateMp4.format_selector();
        assert!(selector.contains("bestaudio[format_note*=original]"));
    }


    #[test]
    fn test_resolve_language_display_name_non_dubbed_note_not_marked_dubbed() {
        // Track without dub note and is_original=false should NOT be marked [Dubbed]
        let name_medium = resolve_language_display_name(Some("en"), Some("medium"), false);
        assert_eq!(name_medium, "English");

        // Track with dub note should be marked [Dubbed]
        let name_dub = resolve_language_display_name(Some("es"), Some("Spanish dub"), false);
        assert_eq!(name_dub, "Spanish [Dubbed]");

        // Track with original should be marked [Original]
        let name_orig = resolve_language_display_name(Some("en"), Some("medium"), true);
        assert_eq!(name_orig, "English [Original]");
    }
    #[test]
    fn test_build_probe_args_prefers_hardware_codecs() {
        let args = build_probe_args("https://www.youtube.com/watch?v=MNCHAAupzBo", &YoutubeAuthMode::None);
        let sort_arg_idx = args.iter().position(|a| a == "--format-sort")
            .expect("--format-sort must be present");
        let sort_val = &args[sort_arg_idx + 1];
        assert!(
            sort_val.contains("+codec:vp9") && sort_val.contains("+codec:avc"),
            "format-sort must prioritize hardware decodable codecs (vp9, avc) for Turing NVDEC: got {}",
            sort_val
        );
    }

    #[test]
    fn test_download_video_signatures_compile() {
        let _fn4: fn(&str, &Path, Option<&str>, Option<&str>) -> Result<PathBuf, String> = download_video;
        let _fn5: fn(&str, &Path, Option<&str>, Option<&str>, Option<&str>) -> Result<PathBuf, String> = download_video_with_audio_track;
    }

    #[test]
    fn test_build_tier_format_selector_respects_tier3_and_height_cap() {
        // Tier 1 with audio track "140" and 1080p height cap
        let t1 = build_tier_format_selector(FormatFallbackTier::BestSeparateMp4, Some("140"), Some(1080));
        assert!(t1.contains("bestvideo[height<=1080]+140"));

        // Tier 3 (BestCombined) must NOT force separate bestvideo+140 merge even if audio_format_id="140" is supplied
        let t3 = build_tier_format_selector(FormatFallbackTier::BestCombined, Some("140"), Some(1080));
        assert!(!t3.contains("bestvideo+140"));
        assert!(t3.contains("best[ext=mp4][height<=1080]"));
        assert!(t3.contains("/best"));
    }

    #[test]
    fn test_is_postprocessing_or_disk_error_and_actionable_message() {
        let stderr = "WARNING: Your yt-dlp version is older than 90 days!\nERROR: Postprocessing: Conversion failed!";
        assert!(is_postprocessing_or_disk_error(stderr));

        let msg = format_actionable_error(stderr, &["Unauthenticated".to_string()]);
        assert!(msg.contains("YouTube Remux / Postprocessing Failed"));
        assert!(msg.contains("2.2x"));

        assert!(!is_postprocessing_or_disk_error("ERROR: Video unavailable"));
    }

    #[test]
    fn test_parse_format_size_profile_and_safe_max_height() {
        let fixture = serde_json::json!({
            "id": "Jd80_EKVb1A",
            "duration": 4598.0,
            "formats": [
                {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "filesize": 74407060},
                {"format_id": "248", "ext": "webm", "height": 1080, "width": 1920, "vcodec": "vp9", "protocol": "https", "filesize": 510373724},
                {"format_id": "271", "ext": "webm", "height": 1440, "width": 2560, "vcodec": "vp9", "protocol": "https", "filesize": 1449551462},
                {"format_id": "313", "ext": "webm", "height": 2160, "width": 3840, "vcodec": "vp9", "protocol": "https", "filesize": 4481652413u64}
            ]
        });

        let profile = parse_format_size_profile(&fixture).expect("must parse profile");
        assert_eq!(profile.available.max_height, 2160);
        assert_eq!(profile.duration_sec, Some(4598.0));
        assert!(profile.tier_sizes.iter().any(|&(h, sz)| h == 2160 && sz > 4_000_000_000));
        assert!(profile.tier_sizes.iter().any(|&(h, sz)| h == 1080 && sz < 700_000_000));

        // 7.84 GB free disk space + 76-min longform video -> must pick 1080p (~584 MB), NEVER 4K (4.55 GB -> 10.5 GB peak > 7.84 GB!)
        let free_7_84gb = (7.84 * 1024.0 * 1024.0 * 1024.0) as u64;
        let (cap_long, _reason) = determine_safe_max_height(profile.duration_sec, &profile.tier_sizes, Some(free_7_84gb));
        assert_eq!(cap_long, Some(1080));

        // Even for a 20-min video (<= 30m) on a tight 7.84 GB disk, 4K requires 10.5 GB peak so disk guard must reject 4K -> picks 1440p
        let (cap_disk_tight, _) = determine_safe_max_height(Some(1200.0), &profile.tier_sizes, Some(free_7_84gb));
        assert_eq!(cap_disk_tight, Some(1440));

        // Short 60s video (~20 MB 4K) on 7.84 GB disk -> fits easily -> allows full 2160p
        let short_sizes = vec![(2160, 20_000_000), (1080, 6_000_000)];
        let (cap_short, _) = determine_safe_max_height(Some(60.0), &short_sizes, Some(free_7_84gb));
        assert!(cap_short.is_none() || cap_short == Some(2160));
    }

    #[test]
    fn test_step_down_max_height_and_cleanup_intermediate() {
        assert_eq!(step_down_max_height(None, Some(2160)), 1080);
        assert_eq!(step_down_max_height(Some(1440), None), 1080);
        assert_eq!(step_down_max_height(Some(1080), None), 720);
        assert_eq!(step_down_max_height(Some(720), None), 480);
        assert_eq!(step_down_max_height(Some(480), None), 360);

        let dir = std::env::temp_dir().join(format!("autoshorts_yt_cleanup_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let part1 = dir.join("AutoShorts_Jd80_EKVb1A_140.f313.webm");
        let part2 = dir.join("AutoShorts_Jd80_EKVb1A_140.f140.m4a.part");
        let temp_mux = dir.join("AutoShorts_Jd80_EKVb1A_140.temp.mp4");
        let completed_other = dir.join("AutoShorts_other123.mp4");
        for p in [&part1, &part2, &temp_mux, &completed_other] {
            std::fs::write(p, b"data").unwrap();
        }

        let removed = cleanup_intermediate_download_files(&dir, "AutoShorts_Jd80_EKVb1A_140");
        assert_eq!(removed, 3);
        assert!(!part1.exists());
        assert!(!part2.exists());
        assert!(!temp_mux.exists());
        assert!(completed_other.exists(), "Completed unrelated files must never be removed");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_available_disk_bytes_returns_positive_on_valid_dir() {
        let dir = std::env::temp_dir();
        if let Some(free) = available_disk_bytes(&dir) {
            assert!(free > 0, "Temp drive should report non-zero free bytes");
        }
    }

    #[test]
    fn test_parse_ytdlp_progress_line_all_stages() {
        // 1. Video stream download line (mapped to 0%..85%)
        let vid_line = "YT_PROGRESS|dl|downloading| 50.0%|  5.20MiB/s|00:45|262144000|524288000|NA|vp9|none";
        let vid_prog = parse_ytdlp_progress_line(vid_line, true).expect("must parse video progress");
        assert!((vid_prog.percent - 42.5).abs() < 0.01);
        assert_eq!(vid_prog.stage, "downloading_video");
        assert_eq!(vid_prog.speed.as_deref(), Some("5.20MiB/s"));
        assert_eq!(vid_prog.eta.as_deref(), Some("00:45"));
        assert_eq!(vid_prog.downloaded.as_deref(), Some("250.0 MiB"));
        assert_eq!(vid_prog.total.as_deref(), Some("500.0 MiB"));

        // 2. Audio stream download line (mapped to 85%..95%)
        let aud_line = "YT_PROGRESS|dl|downloading| 50.0%|  1.50MiB/s|00:10|36700160|73400320|NA|none|mp4a.40.2";
        let aud_prog = parse_ytdlp_progress_line(aud_line, true).expect("must parse audio progress");
        assert!((aud_prog.percent - 90.0).abs() < 0.01);
        assert_eq!(aud_prog.stage, "downloading_audio");

        // 3. Combined progressive stream (Tier 3: needs_merge = false, mapped to 0%..98%)
        let comb_line = "YT_PROGRESS|dl|downloading|100.0%|  4.00MiB/s|00:00|104857600|104857600|NA|avc1|mp4a.40.2";
        let comb_prog = parse_ytdlp_progress_line(comb_line, false).expect("must parse combined progress");
        assert!((comb_prog.percent - 98.0).abs() < 0.01);
        assert_eq!(comb_prog.stage, "downloading");

        // 4. FFmpeg Merger postprocess lines
        let pp_start = parse_ytdlp_progress_line("YT_PROGRESS|pp|started|Merger", true).unwrap();
        assert_eq!(pp_start.stage, "merging");
        assert!((pp_start.percent - 96.0).abs() < 0.01);

        let pp_move = parse_ytdlp_progress_line("YT_PROGRESS|pp|started|MoveFiles", true).unwrap();
        assert_eq!(pp_move.stage, "finalizing");
        assert!((pp_move.percent - 99.0).abs() < 0.01);

        // 5. Non-progress lines must be ignored
        assert!(parse_ytdlp_progress_line("FORMAT_META:vp9|1920x1080|24|mp4a.40.2|248+140|mp4", true).is_none());
        assert!(parse_ytdlp_progress_line(r"C:\Users\naksh\Downloads\AutoShorts_abc.mp4", true).is_none());
    }

    #[test]
    fn test_parse_video_quality_options_no_sizes_and_best_detection() {
        // Case 1: 4K landscape video -> returns Best="4K (2160p)" and choices [4K (2160p), Full HD (1080p)]
        let formats_4k = vec![
            serde_json::json!({ "format_id": "313", "ext": "webm", "vcodec": "vp9", "width": 3840, "height": 2160, "filesize": 4_481_652_413u64 }),
            serde_json::json!({ "format_id": "248", "ext": "webm", "vcodec": "vp9", "width": 1920, "height": 1080, "filesize": 510_000_000u64 }),
            serde_json::json!({ "format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "filesize": 74_407_060u64 }),
        ];
        let (opts_4k, best_4k) = parse_video_quality_options_from_formats(&formats_4k);
        assert_eq!(best_4k.as_deref(), Some("4K (2160p)"));
        assert_eq!(
            opts_4k,
            vec![
                VideoQualityOption { height: 2160, label: "4K (2160p)".to_string() },
                VideoQualityOption { height: 1080, label: "Full HD (1080p)".to_string() },
            ]
        );
        // Must NEVER include file size units in labels
        for opt in &opts_4k {
            assert!(!opt.label.contains("GB") && !opt.label.contains("MB"), "Unexpected size in label: {}", opt.label);
        }

        // Case 2: 2K (1440p) landscape video -> returns Best="2K (1440p)" and choices [2K (1440p), Full HD (1080p)]
        let formats_2k = vec![
            serde_json::json!({ "format_id": "271", "ext": "webm", "vcodec": "vp9", "width": 2560, "height": 1440 }),
            serde_json::json!({ "format_id": "137", "ext": "mp4", "vcodec": "avc1", "width": 1920, "height": 1080 }),
        ];
        let (opts_2k, best_2k) = parse_video_quality_options_from_formats(&formats_2k);
        assert_eq!(best_2k.as_deref(), Some("2K (1440p)"));
        assert_eq!(
            opts_2k,
            vec![
                VideoQualityOption { height: 1440, label: "2K (1440p)".to_string() },
                VideoQualityOption { height: 1080, label: "Full HD (1080p)".to_string() },
            ]
        );

        // Case 3: Portrait 1080p Short (1080x1920) -> short side 1080 => Full HD (1080p), not 2K!
        let formats_portrait_hd = vec![
            serde_json::json!({ "format_id": "248", "ext": "webm", "vcodec": "vp9", "width": 1080, "height": 1920 }),
        ];
        let (opts_phd, best_phd) = parse_video_quality_options_from_formats(&formats_portrait_hd);
        assert_eq!(best_phd.as_deref(), Some("Full HD (1080p)"));
        assert_eq!(opts_phd.len(), 1);
        assert_eq!(opts_phd[0].height, 1920);
        assert_eq!(opts_phd[0].label, "Full HD (1080p)");
    }

    #[test]
    fn test_resolve_target_max_height_respects_user_choice_and_blocks_impossible_4k_disk() {
        let tier_sizes = vec![
            (2160, 4_556_059_473u64), // ~4.24 GiB -> needs ~10.5 GB remux headroom
            (1080, 584_407_060u64),   // ~557 MiB -> needs ~1.7 GB remux headroom
        ];
        let free_7_84gb = (7.84 * 1024.0 * 1024.0 * 1024.0) as u64;
        let free_20gb = 20u64 * 1024 * 1024 * 1024;

        // Explicit 4K on tight 7.84 GB drive -> fails upfront cleanly advising Full HD (1080p)
        let err_4k_tight = resolve_target_max_height(Some(2160), Some(4598.0), &tier_sizes, Some(free_7_84gb))
            .expect_err("4K on 7.84 GB free drive must fail upfront before exhausting disk");
        assert!(err_4k_tight.contains("Full HD (1080p)"));

        // Explicit Full HD on 7.84 GB drive -> allowed and capped at 1080
        let (ok_1080, _) = resolve_target_max_height(Some(1080), Some(4598.0), &tier_sizes, Some(free_7_84gb))
            .expect("1080p on 7.84 GB drive must be allowed");
        assert_eq!(ok_1080, Some(1080));

        // Explicit 4K on spacious 20 GB drive -> honored even if video > 30 min (no silent 1080p downgrade)
        let (ok_4k_spacious, _) = resolve_target_max_height(Some(2160), Some(4598.0), &tier_sizes, Some(free_20gb))
            .expect("Explicit 4K on spacious drive must be honored");
        assert_eq!(ok_4k_spacious, Some(2160));
    }
}
