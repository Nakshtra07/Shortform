use std::collections::BTreeSet;

use anyhow::{anyhow, Context, Result};
use serde_json::Value;

use crate::models::{NormalizedTranscript, TranscriptSegment, TranscriptWord};

/// Unified sentence terminators supporting English, Hindi (Purna Viram U+0964, Deergh Viram U+0965), and common punctuation
pub const SENTENCE_TERMINATORS: [char; 7] = ['.', '!', '?', ';', ':', '।', '॥'];

pub fn ends_with_sentence_terminator(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.ends_with(SENTENCE_TERMINATORS)
}

fn contains_english_indicators(words: &[TranscriptWord]) -> bool {
    const ENGLISH_STOPWORDS: &[&str] = &[
        "the", "and", "to", "of", "in", "that", "you", "it", "with", "as", "for", "on", "are",
        "this", "be", "at", "from", "was", "have", "not", "what", "is", "we", "can", "your",
        "our", "business", "they", "people", "would", "about", "there", "all", "which", "if",
        "so", "my", "one", "do", "like", "tell", "give", "me", "how", "up", "out", "an",
    ];
    let mut english_matches = 0;
    for w in words {
        let cleaned = w.text.to_lowercase();
        let cleaned = cleaned.trim_matches(|c: char| !c.is_alphabetic());
        if ENGLISH_STOPWORDS.contains(&cleaned) {
            english_matches += 1;
            if english_matches >= 2 {
                return true;
            }
        }
    }
    false
}

fn contains_roman_hindi_indicators(words: &[TranscriptWord]) -> bool {
    const HINDI_ROMAN_STOPWORDS: &[&str] = &[
        "hai", "hain", "kya", "yeh", "woh", "hota", "hoti", "hote", "karte", "karti",
        "karta", "hum", "aap", "tum", "mera", "meri", "mere", "apna", "apni", "apne",
        "nahi", "nahin", "tha", "thi", "the", "ka", "ki", "ke", "ko", "se", "mein",
        "bhi", "par", "toh", "aur", "lekin", "kyun", "kaise", "kuch",
    ];
    let mut hindi_matches = 0;
    for w in words {
        let cleaned = w.text.to_lowercase();
        let cleaned = cleaned.trim_matches(|c: char| !c.is_alphabetic());
        if HINDI_ROMAN_STOPWORDS.contains(&cleaned) {
            hindi_matches += 1;
            if hindi_matches >= 2 {
                return true;
            }
        }
    }
    false
}

/// Multi-signal Language & Script Classifier
/// Combines ASR metadata + Devanagari Unicode character count + Latin token count
/// to categorize transcript into: ENGLISH, HINDI, HINGLISH, or MULTILINGUAL
/// and script into: devanagari, latin, mixed, or roman_hindi
pub fn classify_language_and_script(asr_lang: &str, words: &[TranscriptWord]) -> (String, String) {
    if words.is_empty() {
        return (
            if asr_lang.to_lowercase().starts_with("hi") {
                "HINDI".to_string()
            } else {
                "ENGLISH".to_string()
            },
            "latin".to_string(),
        );
    }

    let mut devanagari_chars = 0usize;
    let mut latin_chars = 0usize;
    let mut total_chars = 0usize;

    for w in words {
        for ch in w.text.chars() {
            if ch.is_whitespace() || ch.is_ascii_punctuation() || ch == '।' || ch == '॥' {
                continue;
            }
            total_chars += 1;
            if ('\u{0900}'..='\u{097F}').contains(&ch) {
                devanagari_chars += 1;
            } else if ch.is_ascii_alphabetic() {
                latin_chars += 1;
            }
        }
    }

    if total_chars == 0 {
        return ("ENGLISH".to_string(), "latin".to_string());
    }

    let devanagari_ratio = devanagari_chars as f64 / total_chars as f64;
    let latin_ratio = latin_chars as f64 / total_chars as f64;

    let has_english_indicators = contains_english_indicators(words);
    let has_roman_hindi_indicators = contains_roman_hindi_indicators(words);

    let (lang, script) = if devanagari_ratio > 0.60 {
        // Clear majority Devanagari script -> Hindi
        ("HINDI".to_string(), "devanagari".to_string())
    } else if devanagari_ratio >= 0.15 && latin_ratio >= 0.15 {
        // Genuine mix of Devanagari and Latin -> Hinglish
        ("HINGLISH".to_string(), "mixed".to_string())
    } else if devanagari_ratio >= 0.25 {
        // Substantial Devanagari without matched Latin
        ("MULTILINGUAL".to_string(), "mixed".to_string())
    } else if latin_ratio >= 0.70 && has_english_indicators {
        // Predominantly Latin text containing standard English vocabulary -> English.
        // Guards against stray Devanagari ASR hallucinations or misleading asr_lang metadata.
        ("ENGLISH".to_string(), "latin".to_string())
    } else if asr_lang.to_lowercase().starts_with("hi") && has_roman_hindi_indicators && !has_english_indicators {
        // Explicitly Hindi ASR with verified Roman Hindi vocabulary
        ("HINGLISH".to_string(), "roman_hindi".to_string())
    } else if asr_lang.to_lowercase().starts_with("hi") && devanagari_ratio > 0.10 {
        ("HINGLISH".to_string(), "mixed".to_string())
    } else {
        ("ENGLISH".to_string(), "latin".to_string())
    };

    (lang, script)
}

/// Transcription Quality Gate
/// Detects corrupted/hallucinated ASR output (e.g. repetitive word loops like "right right right",
/// or severe word loss where a 60s speech audio yields only 10 words).
pub fn validate_transcript_quality(transcript: &NormalizedTranscript) -> Result<(), String> {
    if transcript.duration > 15.0 && transcript.words.is_empty() {
        return Err("Transcription failed: 0 words detected in non-empty audio.".to_string());
    }

    let duration_sec = transcript.duration.max(1.0);
    let word_count = transcript.words.len();
    let words_per_sec = word_count as f64 / duration_sec;

    // Check for repetitive word loops (e.g., ASR hallucinating same token 6+ times in a row)
    let mut repeat_streak = 1;
    let mut max_repeat_streak = 1;
    for i in 1..transcript.words.len() {
        let prev = transcript.words[i - 1]
            .text
            .to_lowercase()
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_string();
        let curr = transcript.words[i]
            .text
            .to_lowercase()
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_string();
        if !curr.is_empty() && curr == prev {
            repeat_streak += 1;
            if repeat_streak > max_repeat_streak {
                max_repeat_streak = repeat_streak;
            }
        } else {
            repeat_streak = 1;
        }
    }

    if max_repeat_streak >= 5 && word_count < 50 {
        return Err(format!("Transcription failed quality gate: detected repetitive hallucination loop (repeated {max_repeat_streak} times)."));
    }

    // If audio is over 45s and word density is less than 0.20 words/sec, ASR likely dropped speech
    if duration_sec > 45.0 && words_per_sec < 0.20 {
        return Err(format!("Transcription failed quality gate: abnormally low word density ({words_per_sec:.2} words/sec over {duration_sec:.1}s audio)."));
    }

    Ok(())
}

/// Maximum payload size before switching to chunked transcription.
/// Deepgram edge servers enforce an upload stream timeout (~60-120s); payloads over 20 MB
/// risk HTTP 408 SLOW_UPLOAD timeouts on consumer connections.
pub const DEEPGRAM_DIRECT_MAX_BYTES: u64 = 20 * 1024 * 1024; // 20 MB

/// Maximum audio duration (seconds) before switching to chunked transcription.
pub const DEEPGRAM_DIRECT_MAX_DURATION_SEC: f64 = 1200.0; // 20 minutes

/// Nominal duration of each sliced audio chunk during chunked transcription.
pub const DEEPGRAM_CHUNK_DURATION_SEC: f64 = 900.0; // 15 minutes

/// Calculates non-overlapping sequential chunks for long audio transcription.
pub fn calculate_transcription_chunks(duration: f64, max_chunk_sec: f64) -> Vec<(f64, f64)> {
    let mut chunks = Vec::new();
    if duration <= 0.0 {
        return chunks;
    }
    let chunk_size = if max_chunk_sec <= 0.0 { 900.0 } else { max_chunk_sec };
    let mut cursor = 0.0;
    while cursor < duration {
        let end = (cursor + chunk_size).min(duration);
        chunks.push((cursor, end - cursor));
        cursor = end;
    }
    chunks
}

/// Helper that posts a single audio payload to Deepgram, attempting Nova-3 first and falling back to Nova-2.
async fn transcribe_deepgram_payload(
    client: &reqwest::Client,
    bytes: &[u8],
    content_type: &str,
    api_key: &str,
    lang_query: &str,
    log_prefix: &str,
) -> Result<NormalizedTranscript> {
    // Attempt 1: Primary Nova-3
    let primary_url = format!(
        "https://api.deepgram.com/v1/listen?model=nova-3&{}&smart_format=true&diarize=true&punctuate=true&filler_words=true",
        lang_query
    );
    println!("{log_prefix} Calling primary endpoint: Nova-3 ({lang_query})...");

    let primary_response = client
        .post(&primary_url)
        .header("Authorization", format!("Token {api_key}"))
        .header("Content-Type", content_type)
        .header("Content-Length", bytes.len().to_string())
        .body(bytes.to_vec())
        .send()
        .await;

    let mut final_value = None;
    let mut is_slow_upload = false;

    if let Ok(resp) = primary_response {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<Value>().await {
                if let Ok(candidate_transcript) = normalize_deepgram(val.clone()) {
                    if let Ok(()) = validate_transcript_quality(&candidate_transcript) {
                        println!(
                            "{log_prefix} Primary Nova-3 transcription succeeded with {} words.",
                            candidate_transcript.words.len()
                        );
                        return Ok(candidate_transcript);
                    } else {
                        println!("{log_prefix} [Quality Gate] Nova-3 transcript failed quality check. Trying fallback endpoint...");
                        final_value = Some(val);
                    }
                }
            }
        } else {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if status == reqwest::StatusCode::REQUEST_TIMEOUT || body.contains("SLOW_UPLOAD") {
                is_slow_upload = true;
            }
            println!("{log_prefix} [Warning] Primary Nova-3 request failed ({status}): {body}. Attempting fallback endpoint...");
        }
    }

    if is_slow_upload {
        return Err(anyhow!("SLOW_UPLOAD: Deepgram upload timed out (408 Request Timeout)"));
    }

    // Attempt 2: Fallback to Nova-2
    let fallback_url = format!(
        "https://api.deepgram.com/v1/listen?model=nova-2&{}&smart_format=true&diarize=true&punctuate=true&filler_words=true",
        lang_query
    );
    println!("{log_prefix} Calling fallback endpoint: Nova-2 ({lang_query})...");

    let fallback_response = client
        .post(&fallback_url)
        .header("Authorization", format!("Token {api_key}"))
        .header("Content-Type", content_type)
        .header("Content-Length", bytes.len().to_string())
        .body(bytes.to_vec())
        .send()
        .await
        .context("calling Deepgram fallback")?;

    if !fallback_response.status().is_success() {
        let status = fallback_response.status();
        let body = fallback_response.text().await.unwrap_or_default();
        if status == reqwest::StatusCode::REQUEST_TIMEOUT || body.contains("SLOW_UPLOAD") {
            return Err(anyhow!("SLOW_UPLOAD: Deepgram fallback upload timed out (408 Request Timeout)"));
        }
        if let Some(val) = final_value {
            println!("{log_prefix} [Warning] Fallback failed ({status}): {body}. Returning initial transcript.");
            return normalize_deepgram(val);
        }
        return Err(anyhow!("Deepgram transcription failed ({status}): {body}"));
    }

    let val: Value = fallback_response
        .json()
        .await
        .context("parsing Deepgram fallback response")?;
    normalize_deepgram(val)
}

/// Slices and transcribes long audio in manageable chunks, re-basing timestamps to global video time.
pub async fn transcribe_deepgram_chunked(
    audio_path: &str,
    api_key: &str,
    total_duration: f64,
    lang_query: &str,
) -> Result<NormalizedTranscript> {
    let audio_file = std::path::Path::new(audio_path);
    let audio_dir = audio_file.parent().unwrap_or_else(|| std::path::Path::new("."));
    let ext = audio_file
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_else(|| "mp3".to_string());

    let content_type = match ext.as_str() {
        "mp3" => "audio/mp3",
        "m4a" | "mp4" => "audio/m4a",
        "ogg" | "opus" => "audio/ogg",
        "flac" => "audio/flac",
        "wav" => "audio/wav",
        _ => "audio/mp3",
    };

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .connect_timeout(std::time::Duration::from_secs(30))
        .tcp_keepalive(Some(std::time::Duration::from_secs(30)))
        .pool_idle_timeout(Some(std::time::Duration::from_secs(90)))
        .build()
        .context("building HTTP client for Deepgram")?;

    let effective_duration = if total_duration > 0.0 {
        total_duration
    } else {
        crate::media::probe_media(audio_path)
            .ok()
            .and_then(|p| p.duration_sec)
            .unwrap_or(0.0)
    };

    let chunks = calculate_transcription_chunks(effective_duration, DEEPGRAM_CHUNK_DURATION_SEC);
    if chunks.is_empty() {
        return Err(anyhow!("Cannot chunk audio: invalid duration {effective_duration}s"));
    }

    println!("\n================================================================================");
    println!(
        "[Deepgram Chunked] Partitioning long audio ({:.1} min) into {} chunks (~{:.1} min each) for 100% reliable upload",
        effective_duration / 60.0,
        chunks.len(),
        DEEPGRAM_CHUNK_DURATION_SEC / 60.0
    );
    println!("================================================================================\n");

    let ffmpeg_bin = crate::media::find_ffmpeg_cmd().unwrap_or_else(|| std::path::PathBuf::from("ffmpeg"));
    let run_uuid = uuid::Uuid::new_v4().to_string();
    let short_uuid = &run_uuid[..8];

    let mut all_words = Vec::new();
    let mut all_speakers = BTreeSet::new();
    let mut dominant_lang = String::new();
    let mut failed_chunks = 0;

    for (idx, &(chunk_start, chunk_len)) in chunks.iter().enumerate() {
        let chunk_filename = format!("dg_chunk_{}_{:03}.{}", short_uuid, idx, ext);
        let chunk_path = audio_dir.join(&chunk_filename);

        // 1. Slice audio chunk using FFmpeg stream copy
        let mut slice_cmd = std::process::Command::new(&ffmpeg_bin);
        slice_cmd.args([
            "-y",
            "-ss",
            &format!("{:.3}", chunk_start),
            "-t",
            &format!("{:.3}", chunk_len),
            "-i",
            audio_path,
            "-c",
            "copy",
        ])
        .arg(&chunk_path);

        let slice_out = crate::proc_guard::run_bounded(
            &mut slice_cmd,
            std::time::Duration::from_secs(60),
            "deepgram/slice_chunk",
        );

        let copy_failed = slice_out.as_ref().map(|o| !o.success).unwrap_or(true)
            || !chunk_path.exists()
            || std::fs::metadata(&chunk_path).map(|m| m.len() == 0).unwrap_or(true);

        if copy_failed {
            let mut transcode_cmd = std::process::Command::new(&ffmpeg_bin);
            transcode_cmd.args([
                "-y",
                "-ss",
                &format!("{:.3}", chunk_start),
                "-t",
                &format!("{:.3}", chunk_len),
                "-i",
                audio_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
            ]);
            if ext == "opus" {
                transcode_cmd.args(["-c:a", "libopus", "-b:a", "24k"]);
            } else {
                transcode_cmd.args(["-c:a", "libmp3lame", "-b:a", "32k"]);
            }
            transcode_cmd.arg(&chunk_path);
            let _ = crate::proc_guard::run_bounded(
                &mut transcode_cmd,
                std::time::Duration::from_secs(120),
                "deepgram/slice_transcode",
            );
        }

        let chunk_bytes = match tokio::fs::read(&chunk_path).await {
            Ok(b) => b,
            Err(e) => {
                println!(
                    "[Deepgram Chunked Warning] Failed to read chunk {}/{}: {e}. Skipping.",
                    idx + 1,
                    chunks.len()
                );
                failed_chunks += 1;
                let _ = tokio::fs::remove_file(&chunk_path).await;
                continue;
            }
        };

        println!(
            "[Deepgram Chunked] Uploading chunk {}/{} (start: {:.1}s, dur: {:.1}s, size: {:.2} MB)...",
            idx + 1,
            chunks.len(),
            chunk_start,
            chunk_len,
            chunk_bytes.len() as f64 / 1_048_576.0
        );

        let mut chunk_result = None;
        for attempt in 1..=3 {
            let prefix = format!("[Deepgram Chunked][{}/{}]", idx + 1, chunks.len());
            match transcribe_deepgram_payload(&client, &chunk_bytes, content_type, api_key, lang_query, &prefix).await {
                Ok(t) => {
                    chunk_result = Some(t);
                    break;
                }
                Err(e) => {
                    println!(
                        "[Deepgram Chunked Warning] Chunk {}/{} attempt {} failed: {e}",
                        idx + 1,
                        chunks.len(),
                        attempt
                    );
                    if attempt < 3 {
                        tokio::time::sleep(std::time::Duration::from_secs(attempt as u64)).await;
                    }
                }
            }
        }

        let _ = tokio::fs::remove_file(&chunk_path).await;

        if let Some(t) = chunk_result {
            if dominant_lang.is_empty() && !t.language.is_empty() {
                dominant_lang = t.language;
            }
            for spk in t.speakers {
                all_speakers.insert(spk);
            }
            for mut word in t.words {
                word.start += chunk_start;
                word.end += chunk_start;
                all_words.push(word);
            }
        } else {
            failed_chunks += 1;
        }
    }

    if all_words.is_empty() {
        return Err(anyhow!(
            "Chunked transcription failed: all {} chunks produced 0 words (failed_chunks={})",
            chunks.len(),
            failed_chunks
        ));
    }

    all_words.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal));
    all_words.dedup_by(|a, b| {
        (a.start - b.start).abs() < 0.05
            && (a.end - b.end).abs() < 0.05
            && a.text.eq_ignore_ascii_case(&b.text)
    });

    let (classified_lang, _script) = classify_language_and_script(&dominant_lang, &all_words);
    let final_language = if classified_lang == "ENGLISH" {
        "en".to_string()
    } else if classified_lang == "HINDI" {
        "hi".to_string()
    } else if classified_lang == "HINGLISH" || classified_lang == "MULTILINGUAL" {
        "hi-en".to_string()
    } else {
        dominant_lang
    };

    let segments = build_segments(&all_words);
    let final_duration = if effective_duration > 0.0 {
        effective_duration
    } else {
        all_words.last().map(|w| w.end).unwrap_or(0.0)
    };

    println!(
        "[Deepgram Chunked] Complete! Stitched {} chunks into {} words across {:.1}s (language: {}).",
        chunks.len(),
        all_words.len(),
        final_duration,
        final_language
    );

    Ok(NormalizedTranscript {
        language: final_language,
        duration: final_duration,
        speakers: all_speakers.into_iter().collect(),
        words: all_words,
        segments,
        raw_words: None,
        correction_metadata: None,
    })
}

pub async fn transcribe_deepgram(audio_path: &str, api_key: &str) -> Result<NormalizedTranscript> {
    let audio_file = std::path::Path::new(audio_path);
    let ext = audio_file
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_else(|| "mp3".to_string());

    let content_type = match ext.as_str() {
        "mp3" => "audio/mp3",
        "m4a" | "mp4" => "audio/m4a",
        "ogg" | "opus" => "audio/ogg",
        "flac" => "audio/flac",
        "wav" => "audio/wav",
        _ => "audio/mp3",
    };

    let file_size = std::fs::metadata(audio_path).map(|m| m.len()).unwrap_or(0);
    let probed_duration = crate::media::probe_media(audio_path)
        .ok()
        .and_then(|p| p.duration_sec)
        .unwrap_or(0.0);

    // Resolve language parameter: allow env override (e.g. DEEPGRAM_LANGUAGE or AUTOSHORTS_TRANSCRIPTION_LANG).
    // By default, use "detect_language=true" for automatic detection instead of hardcoding "language=multi" or "language=hi".
    let lang_query = std::env::var("AUTOSHORTS_TRANSCRIPTION_LANG")
        .or_else(|_| std::env::var("DEEPGRAM_LANGUAGE"))
        .ok()
        .map(|l| format!("language={}", l.trim()))
        .unwrap_or_else(|| "detect_language=true".to_string());

    let should_chunk = file_size > DEEPGRAM_DIRECT_MAX_BYTES
        || (probed_duration > DEEPGRAM_DIRECT_MAX_DURATION_SEC && probed_duration > 0.0);

    if should_chunk {
        println!(
            "[Deepgram] Long-form audio detected ({:.1} min, {:.1} MB > threshold {:.1} min / {:.1} MB). Using chunked transcription pipeline.",
            probed_duration / 60.0,
            file_size as f64 / 1_048_576.0,
            DEEPGRAM_DIRECT_MAX_DURATION_SEC / 60.0,
            DEEPGRAM_DIRECT_MAX_BYTES as f64 / 1_048_576.0
        );
        return transcribe_deepgram_chunked(audio_path, api_key, probed_duration, &lang_query).await;
    }

    println!(
        "[Deepgram] Uploading audio payload: {} ({} bytes, Content-Type: {})",
        audio_path,
        file_size,
        content_type
    );

    let bytes = tokio::fs::read(audio_path)
        .await
        .with_context(|| format!("reading audio file {audio_path}"))?;

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .connect_timeout(std::time::Duration::from_secs(30))
        .tcp_keepalive(Some(std::time::Duration::from_secs(30)))
        .pool_idle_timeout(Some(std::time::Duration::from_secs(90)))
        .build()
        .context("building HTTP client for Deepgram")?;

    match transcribe_deepgram_payload(&client, &bytes, content_type, api_key, &lang_query, "[Deepgram]").await {
        Ok(t) => Ok(t),
        Err(e) => {
            let err_str = e.to_string();
            if err_str.contains("SLOW_UPLOAD") {
                println!(
                    "[Deepgram Warning] Monolithic upload encountered SLOW_UPLOAD (408). Automatically switching to chunked transcription pipeline..."
                );
                transcribe_deepgram_chunked(audio_path, api_key, probed_duration, &lang_query).await
            } else {
                Err(e)
            }
        }
    }
}

fn normalize_deepgram(value: Value) -> Result<NormalizedTranscript> {
    let alternative = value
        .pointer("/results/channels/0/alternatives/0")
        .ok_or_else(|| anyhow!("Deepgram response did not include an alternative transcript"))?;

    let detected_lang = value
        .pointer("/results/channels/0/detected_language")
        .and_then(Value::as_str)
        .or_else(|| value.pointer("/metadata/language").and_then(Value::as_str))
        .unwrap_or("en")
        .to_string();

    let duration = value
        .pointer("/metadata/duration")
        .and_then(Value::as_f64)
        .unwrap_or_default();

    let raw_words = alternative
        .get("words")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("Deepgram response did not include word timestamps"))?;

    let mut speakers = BTreeSet::new();
    let mut words = Vec::with_capacity(raw_words.len());

    for word in raw_words {
        let text = word
            .get("punctuated_word")
            .or_else(|| word.get("word"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if text.is_empty() {
            continue;
        }

        let speaker = word
            .get("speaker")
            .and_then(Value::as_i64)
            .map(|speaker| format!("S{}", speaker + 1));
        if let Some(speaker) = &speaker {
            speakers.insert(speaker.clone());
        }

        words.push(TranscriptWord {
            text,
            start: word
                .get("start")
                .and_then(Value::as_f64)
                .unwrap_or_default(),
            end: word.get("end").and_then(Value::as_f64).unwrap_or_default(),
            speaker,
        });
    }

    let (classified_lang, _script) = classify_language_and_script(&detected_lang, &words);
    let language = if classified_lang == "ENGLISH" {
        "en".to_string()
    } else if classified_lang == "HINDI" {
        "hi".to_string()
    } else if classified_lang == "HINGLISH" || classified_lang == "MULTILINGUAL" {
        "hi-en".to_string()
    } else {
        detected_lang
    };

    let segments = build_segments(&words);

    Ok(NormalizedTranscript {
        language,
        duration,
        speakers: speakers.into_iter().collect(),
        words,
        segments,
        raw_words: None,
        correction_metadata: None,
    })
}

pub fn build_segments(words: &[TranscriptWord]) -> Vec<TranscriptSegment> {
    let mut segments = Vec::new();
    let mut current: Option<TranscriptSegment> = None;

    for word in words {
        let should_break = current.as_ref().map_or(false, |segment| {
            let pause = word.start - segment.end;
            let speaker_changed = segment.speaker != word.speaker;
            let sentence_end = ends_with_sentence_terminator(&segment.text);
            pause > 0.85 || speaker_changed || sentence_end
        });

        if should_break {
            if let Some(segment) = current.take() {
                segments.push(segment);
            }
        }

        match &mut current {
            Some(segment) => {
                segment.end = word.end;
                segment.text.push(' ');
                segment.text.push_str(&word.text);
            }
            None => {
                current = Some(TranscriptSegment {
                    start: word.start,
                    end: word.end,
                    speaker: word.speaker.clone(),
                    text: word.text.clone(),
                });
            }
        }
    }

    if let Some(segment) = current {
        segments.push(segment);
    }

    segments
}

pub fn find_python_command() -> Option<String> {
    let candidates: &[&str] = if cfg!(windows) {
        &["python", "py", "python3"]
    } else {
        &["python3", "python"]
    };

    let probe_budget = std::time::Duration::from_secs(3);
    for &cmd_name in candidates {
        let mut cmd = std::process::Command::new(cmd_name);
        cmd.args(["-c", "import whisper"]);
        if let Ok(out) = crate::proc_guard::run_bounded(&mut cmd, probe_budget, "probe/python_whisper") {
            if out.success {
                return Some(cmd_name.to_string());
            }
        }
    }
    for &cmd_name in candidates {
        let mut cmd = std::process::Command::new(cmd_name);
        cmd.arg("--version");
        if let Ok(out) = crate::proc_guard::run_bounded(&mut cmd, probe_budget, "probe/python_version") {
            if out.success {
                return Some(cmd_name.to_string());
            }
        }
    }
    None
}

pub fn whisper_cli_exists() -> bool {
    let candidates: &[&str] = if cfg!(windows) {
        &["whisper", "whisper.exe"]
    } else {
        &["whisper"]
    };

    let probe_budget = std::time::Duration::from_secs(3);
    for &cmd_name in candidates {
        let mut cmd = std::process::Command::new(cmd_name);
        cmd.arg("--help");
        if let Ok(out) = crate::proc_guard::run_bounded(&mut cmd, probe_budget, "probe/whisper_cli") {
            if out.success {
                return true;
            }
        }
    }
    false
}

pub fn whisper_python_exists() -> bool {
    let candidates: &[&str] = if cfg!(windows) {
        &["python", "py", "python3"]
    } else {
        &["python3", "python"]
    };

    let probe_budget = std::time::Duration::from_secs(3);
    for &cmd_name in candidates {
        let mut cmd = std::process::Command::new(cmd_name);
        cmd.args(["-c", "import whisper"]);
        if let Ok(out) = crate::proc_guard::run_bounded(&mut cmd, probe_budget, "probe/whisper_python") {
            if out.success {
                return true;
            }
        }
    }
    false
}

fn normalize_whisper_raw_json(raw: serde_json::Value) -> Result<NormalizedTranscript> {
    let language = raw
        .get("language")
        .and_then(|v| v.as_str())
        .unwrap_or("en")
        .to_string();

    let segments_arr = raw
        .get("segments")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("Missing 'segments' in Whisper JSON"))?;

    let duration = segments_arr
        .last()
        .and_then(|s| s.get("end").and_then(|e| e.as_f64()))
        .unwrap_or(0.0);

    let mut segments = Vec::new();
    let mut words = Vec::new();

    for seg in segments_arr {
        let start = seg.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let end = seg.get("end").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let text = seg
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        segments.push(TranscriptSegment {
            start,
            end,
            speaker: Some("S1".to_string()),
            text,
        });

        if let Some(words_arr) = seg.get("words").and_then(|v| v.as_array()) {
            for w in words_arr {
                let word_text = w
                    .get("word")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let word_start = w.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let word_end = w.get("end").and_then(|v| v.as_f64()).unwrap_or(0.0);

                words.push(TranscriptWord {
                    text: word_text,
                    start: word_start,
                    end: word_end,
                    speaker: Some("S1".to_string()),
                });
            }
        }
    }

    let (classified_lang, _script) = classify_language_and_script(&language, &words);
    let language = if classified_lang == "ENGLISH" {
        "en".to_string()
    } else if classified_lang == "HINDI" {
        "hi".to_string()
    } else if classified_lang == "HINGLISH" || classified_lang == "MULTILINGUAL" {
        "hi-en".to_string()
    } else {
        language
    };

    Ok(NormalizedTranscript {
        language,
        duration,
        speakers: vec!["S1".to_string()],
        words,
        segments,
        raw_words: None,
        correction_metadata: None,
    })
}

pub async fn transcribe_local(audio_path: &str, model_path: &str) -> Result<NormalizedTranscript> {
    let audio_path = audio_path.to_string();
    let model_path = model_path.to_string();

    if whisper_cli_exists() {
        let audio_path_buf = std::path::Path::new(&audio_path);
        let audio_dir = audio_path_buf
            .parent()
            .ok_or_else(|| anyhow!("Invalid audio path parent"))?;
        let audio_stem = audio_path_buf
            .file_stem()
            .ok_or_else(|| anyhow!("Invalid audio file stem"))?
            .to_string_lossy();

        let output_json_path = audio_dir.join(format!("{}.json", audio_stem));
        let output_json_path_str = output_json_path.to_string_lossy().to_string();
        let audio_dir_str = audio_dir.to_string_lossy().to_string();
        let audio_dir_clone = audio_dir.to_path_buf();
        let audio_stem_clone = audio_stem.to_string();

        tokio::task::spawn_blocking(move || {
            let output = std::process::Command::new("whisper")
                .arg(&audio_path)
                .args(["--model", "base"])
                .args(["--output_format", "json"])
                .args(["--output_dir", &audio_dir_str])
                .args(["--word_timestamps", "True"])
                .output()
                .context("executing whisper CLI")?;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr).to_string();
                let stdout = String::from_utf8_lossy(&output.stdout).to_string();
                return Err(anyhow!(
                    "Whisper CLI failed:\nStderr: {}\nStdout: {}",
                    stderr,
                    stdout
                ));
            }

            let json_bytes = std::fs::read(&output_json_path_str)
                .context("reading output transcript JSON from CLI")?;
            let raw_json: serde_json::Value =
                serde_json::from_slice(&json_bytes).context("parsing output transcript JSON")?;

            // Clean up the output JSON file
            let _ = std::fs::remove_file(&output_json_path_str);

            // Clean up any extra formats whisper CLI might have written (it sometimes generates them by default)
            for ext in &["txt", "srt", "vtt", "tsv"] {
                let extra_file = audio_dir_clone.join(format!("{}.{}", audio_stem_clone, ext));
                if extra_file.exists() {
                    let _ = std::fs::remove_file(extra_file);
                }
            }

            normalize_whisper_raw_json(raw_json)
        })
        .await
        .context("spawn_blocking failed")?
    } else {
        // Resolve the directory where the model lives. We'll put transcribe.py there.
        let model_dir = std::path::Path::new(&model_path)
            .parent()
            .ok_or_else(|| anyhow!("Invalid model path"))?;

        let script_path = model_dir.join("transcribe.py");
        if !script_path.exists() {
            let script_content = r#"import sys
import json
import whisper

def main():
    if len(sys.argv) < 3:
        print("Usage: transcribe.py <audio_path> <output_json_path> [model_name]")
        sys.exit(1)
        
    audio_path = sys.argv[1]
    output_json_path = sys.argv[2]
    model_name = sys.argv[3] if len(sys.argv) > 3 else "base"
    
    # Load model. Automatically uses MPS on Apple Silicon if PyTorch supports it.
    model = whisper.load_model(model_name)
    
    # Transcribe with word-level timestamps without forcing English translation
    result = model.transcribe(audio_path, word_timestamps=True, task="transcribe")
    
    normalized = {
        "language": result.get("language", "en"),
        "duration": result.get("segments", [])[-1]["end"] if result.get("segments") else 0.0,
        "speakers": ["S1"],
        "words": [],
        "segments": []
    }
    
    for segment in result.get("segments", []):
        normalized["segments"].append({
            "start": segment["start"],
            "end": segment["end"],
            "speaker": "S1",
            "text": segment["text"].strip()
        })
        
        for word in segment.get("words", []):
            cleaned_text = word["word"].strip()
            normalized["words"].append({
                "text": cleaned_text,
                "start": word["start"],
                "end": word["end"],
                "speaker": "S1"
            })
            
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(normalized, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
"#;
            std::fs::write(&script_path, script_content).context("writing transcribe.py script")?;
        }

        let output_json_path =
            model_dir.join(format!("temp_transcript_{}.json", uuid::Uuid::new_v4()));
        let script_path_str = script_path.to_string_lossy().to_string();
        let output_json_path_str = output_json_path.to_string_lossy().to_string();

        tokio::task::spawn_blocking(move || {
            let python_bin = find_python_command().unwrap_or_else(|| "python".to_string());
            let mut cmd = std::process::Command::new(&python_bin);
            cmd.arg("-B");
            crate::media::configure_python_command(&mut cmd);
            let output = cmd
                .arg(&script_path_str)
                .arg(&audio_path)
                .arg(&output_json_path_str)
                .arg("base") // default model size
                .output()
                .context("executing python transcribe.py")?;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr).to_string();
                let stdout = String::from_utf8_lossy(&output.stdout).to_string();
                return Err(anyhow!(
                    "Python transcription script failed:\nStderr: {}\nStdout: {}",
                    stderr,
                    stdout
                ));
            }

            let json_bytes =
                std::fs::read(&output_json_path_str).context("reading output transcript JSON")?;
            let mut transcript: NormalizedTranscript =
                serde_json::from_slice(&json_bytes).context("parsing output transcript JSON")?;

            // Cleanup temp file
            let _ = std::fs::remove_file(&output_json_path_str);

            let (classified_lang, _script) =
                classify_language_and_script(&transcript.language, &transcript.words);
            transcript.language = if classified_lang == "ENGLISH" {
                "en".to_string()
            } else if classified_lang == "HINDI" {
                "hi".to_string()
            } else if classified_lang == "HINGLISH" || classified_lang == "MULTILINGUAL" {
                "hi-en".to_string()
            } else {
                transcript.language
            };

            Ok(transcript)
        })
        .await
        .context("spawn_blocking failed")?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_deepgram_word_timestamps_and_speakers() {
        let sample_json: serde_json::Value = serde_json::json!({
            "metadata": {
                "language": "en",
                "duration": 12.5
            },
            "results": {
                "channels": [
                    {
                        "alternatives": [
                            {
                                "transcript": "Hello world. How are you today?",
                                "words": [
                                    {
                                        "word": "hello",
                                        "punctuated_word": "Hello",
                                        "start": 0.0,
                                        "end": 0.5,
                                        "speaker": 0
                                    },
                                    {
                                        "word": "world",
                                        "punctuated_word": "world.",
                                        "start": 0.5,
                                        "end": 1.0,
                                        "speaker": 0
                                    },
                                    {
                                        "word": "how",
                                        "punctuated_word": "How",
                                        "start": 1.5,
                                        "end": 1.8,
                                        "speaker": 1
                                    },
                                    {
                                        "word": "are",
                                        "punctuated_word": "are",
                                        "start": 1.8,
                                        "end": 2.0,
                                        "speaker": 1
                                    },
                                    {
                                        "word": "you",
                                        "punctuated_word": "you",
                                        "start": 2.0,
                                        "end": 2.2,
                                        "speaker": 1
                                    },
                                    {
                                        "word": "today",
                                        "punctuated_word": "today?",
                                        "start": 2.2,
                                        "end": 2.8,
                                        "speaker": 1
                                    }
                                ]
                            }
                        ]
                    }
                ]
            }
        });

        let normalized =
            normalize_deepgram(sample_json).expect("Failed to normalize Deepgram JSON");
        assert_eq!(normalized.language, "en");
        assert_eq!(normalized.duration, 12.5);
        assert_eq!(normalized.words.len(), 6);
        assert_eq!(normalized.speakers.len(), 2);
        assert!(normalized.speakers.contains(&"S1".to_string()));
        assert!(normalized.speakers.contains(&"S2".to_string()));
        assert_eq!(normalized.words[0].text, "Hello");
        assert_eq!(normalized.words[1].text, "world.");
        assert_eq!(normalized.words[1].speaker, Some("S1".to_string()));
        assert_eq!(normalized.words[5].text, "today?");
        assert_eq!(normalized.words[5].speaker, Some("S2".to_string()));
        assert!(!normalized.segments.is_empty());
    }

    #[test]
    fn test_classify_language_and_script_multilingual() {
        // 1. Pure English
        let en_words = vec![
            TranscriptWord {
                text: "The".to_string(),
                start: 0.0,
                end: 0.3,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "future".to_string(),
                start: 0.3,
                end: 0.8,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "of".to_string(),
                start: 0.8,
                end: 1.0,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "technology.".to_string(),
                start: 1.0,
                end: 1.8,
                speaker: Some("S1".to_string()),
            },
        ];
        let (cat, script) = classify_language_and_script("en", &en_words);
        assert_eq!(cat, "ENGLISH");
        assert_eq!(script, "latin");

        // 2. Pure Hindi (Devanagari)
        let hi_words = vec![
            TranscriptWord {
                text: "यह".to_string(),
                start: 0.0,
                end: 0.3,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "एक".to_string(),
                start: 0.3,
                end: 0.6,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "बहुत".to_string(),
                start: 0.6,
                end: 0.9,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "बड़ा".to_string(),
                start: 0.9,
                end: 1.2,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "फैसला".to_string(),
                start: 1.2,
                end: 1.6,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "था।".to_string(),
                start: 1.6,
                end: 2.0,
                speaker: Some("S1".to_string()),
            },
        ];
        let (cat, script) = classify_language_and_script("hi", &hi_words);
        assert_eq!(cat, "HINDI");
        assert_eq!(script, "devanagari");

        // 3. Hinglish (Mixed Code-Switching)
        let hinglish_words = vec![
            TranscriptWord {
                text: "यह".to_string(),
                start: 0.0,
                end: 0.3,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "startup".to_string(),
                start: 0.3,
                end: 0.8,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "का".to_string(),
                start: 0.8,
                end: 1.0,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "turning".to_string(),
                start: 1.0,
                end: 1.4,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "point".to_string(),
                start: 1.4,
                end: 1.8,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "था।".to_string(),
                start: 1.8,
                end: 2.2,
                speaker: Some("S1".to_string()),
            },
        ];
        let (cat, script) = classify_language_and_script("hi", &hinglish_words);
        assert_eq!(cat, "HINGLISH");
        assert_eq!(script, "mixed");

        // 4. Roman Hindi (Latin Script Hindi)
        let roman_hi_words = vec![
            TranscriptWord {
                text: "Mujhe".to_string(),
                start: 0.0,
                end: 0.3,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "lagta".to_string(),
                start: 0.3,
                end: 0.6,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "hai".to_string(),
                start: 0.6,
                end: 0.9,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "ki".to_string(),
                start: 0.9,
                end: 1.1,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "yeh".to_string(),
                start: 1.1,
                end: 1.4,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "sahi".to_string(),
                start: 1.4,
                end: 1.7,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "decision".to_string(),
                start: 1.7,
                end: 2.2,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "tha.".to_string(),
                start: 2.2,
                end: 2.6,
                speaker: Some("S1".to_string()),
            },
        ];
        let (cat, script) = classify_language_and_script("hi", &roman_hi_words);
        assert_eq!(cat, "HINGLISH");
        assert_eq!(script, "roman_hindi");
    }

    #[test]
    fn test_validate_transcript_quality_and_repetition_loop() {
        // Valid transcript
        let valid_words = vec![
            TranscriptWord {
                text: "Aapko".to_string(),
                start: 0.0,
                end: 0.4,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "kya".to_string(),
                start: 0.4,
                end: 0.8,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "lagta".to_string(),
                start: 0.8,
                end: 1.2,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "hai?".to_string(),
                start: 1.2,
                end: 1.6,
                speaker: Some("S1".to_string()),
            },
        ];
        let t_valid = NormalizedTranscript {
            language: "hi".to_string(),
            duration: 5.0,
            speakers: vec!["S1".to_string()],
            words: valid_words,
            segments: vec![],
            raw_words: None,
            correction_metadata: None,
        };
        assert!(validate_transcript_quality(&t_valid).is_ok());

        // Repetition loop defect
        let loop_words = vec![
            TranscriptWord {
                text: "right".to_string(),
                start: 0.0,
                end: 0.5,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "right".to_string(),
                start: 0.5,
                end: 1.0,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "right".to_string(),
                start: 1.0,
                end: 1.5,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "right".to_string(),
                start: 1.5,
                end: 2.0,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "right".to_string(),
                start: 2.0,
                end: 2.5,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "right".to_string(),
                start: 2.5,
                end: 3.0,
                speaker: Some("S1".to_string()),
            },
        ];
        let t_loop = NormalizedTranscript {
            language: "en".to_string(),
            duration: 10.0,
            speakers: vec!["S1".to_string()],
            words: loop_words,
            segments: vec![],
            raw_words: None,
            correction_metadata: None,
        };
        let err = validate_transcript_quality(&t_loop).unwrap_err();
        assert!(err.contains("repetitive hallucination loop"));
    }

    #[test]
    fn test_ends_with_sentence_terminator_hindi() {
        assert!(ends_with_sentence_terminator("था।"));
        assert!(ends_with_sentence_terminator("फैसला॥"));
        assert!(ends_with_sentence_terminator("Hello."));
        assert!(ends_with_sentence_terminator("Why?"));
        assert!(ends_with_sentence_terminator("Awesome!"));
        assert!(!ends_with_sentence_terminator("comma,"));
        assert!(!ends_with_sentence_terminator("word"));
    }

    #[test]
    fn test_classify_language_and_script_english_with_hi_asr_lang() {
        let words = vec![
            TranscriptWord {
                text: "What".to_string(),
                start: 0.0,
                end: 0.3,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "is".to_string(),
                start: 0.3,
                end: 0.5,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "your".to_string(),
                start: 0.5,
                end: 0.8,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "business".to_string(),
                start: 0.8,
                end: 1.4,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "model?".to_string(),
                start: 1.4,
                end: 1.9,
                speaker: Some("S1".to_string()),
            },
        ];
        // Even if ASR metadata reported "hi", the vocabulary and script are clearly English
        let (cat, script) = classify_language_and_script("hi", &words);
        assert_eq!(cat, "ENGLISH");
        assert_eq!(script, "latin");
    }

    #[test]
    fn test_classify_language_and_script_english_with_minor_stray_devanagari() {
        let words = vec![
            TranscriptWord {
                text: "We".to_string(),
                start: 0.0,
                end: 0.2,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "can".to_string(),
                start: 0.2,
                end: 0.4,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "build".to_string(),
                start: 0.4,
                end: 0.8,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "this".to_string(),
                start: 0.8,
                end: 1.0,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "product".to_string(),
                start: 1.0,
                end: 1.5,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "और".to_string(), // stray 1-word hallucination
                start: 1.5,
                end: 1.7,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "scale".to_string(),
                start: 1.7,
                end: 2.1,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "fast.".to_string(),
                start: 2.1,
                end: 2.5,
                speaker: Some("S1".to_string()),
            },
        ];
        let (cat, script) = classify_language_and_script("en", &words);
        assert_eq!(cat, "ENGLISH");
        assert_eq!(script, "latin");
    }

    #[test]
    fn test_normalize_deepgram_english_with_hi_detected_lang() {
        let sample_json: serde_json::Value = serde_json::json!({
            "metadata": {
                "language": "hi", // Deepgram wrongly claimed hi
                "duration": 5.0
            },
            "results": {
                "channels": [
                    {
                        "detected_language": "hi",
                        "alternatives": [
                            {
                                "transcript": "What is your main strategy for growth?",
                                "words": [
                                    { "word": "what", "punctuated_word": "What", "start": 0.0, "end": 0.3, "speaker": 0 },
                                    { "word": "is", "punctuated_word": "is", "start": 0.3, "end": 0.5, "speaker": 0 },
                                    { "word": "your", "punctuated_word": "your", "start": 0.5, "end": 0.8, "speaker": 0 },
                                    { "word": "main", "punctuated_word": "main", "start": 0.8, "end": 1.1, "speaker": 0 },
                                    { "word": "strategy", "punctuated_word": "strategy", "start": 1.1, "end": 1.6, "speaker": 0 },
                                    { "word": "for", "punctuated_word": "for", "start": 1.6, "end": 1.8, "speaker": 0 },
                                    { "word": "growth", "punctuated_word": "growth?", "start": 1.8, "end": 2.2, "speaker": 0 }
                                ]
                            }
                        ]
                    }
                ]
            }
        });

        let normalized = normalize_deepgram(sample_json).expect("Failed to normalize Deepgram JSON");
        // Must be normalized to "en" despite the erroneous "hi" in metadata
        assert_eq!(normalized.language, "en");
    }

    #[test]
    fn test_calculate_transcription_chunks_long_and_short() {
        // 1. Long 7008s video (Dr. Daniel Amen podcast that triggered 408 SLOW_UPLOAD)
        let long_chunks = calculate_transcription_chunks(7008.0, 900.0);
        assert_eq!(long_chunks.len(), 8);
        assert_eq!(long_chunks[0], (0.0, 900.0));
        assert_eq!(long_chunks[1], (900.0, 900.0));
        assert_eq!(long_chunks[6], (5400.0, 900.0));
        assert_eq!(long_chunks[7], (6300.0, 708.0));

        let mut total_covered = 0.0;
        for &(start, dur) in &long_chunks {
            assert_eq!(start, total_covered);
            total_covered += dur;
        }
        assert_eq!(total_covered, 7008.0);

        // 2. Short 5-minute video (fits in single 900s chunk)
        let short_chunks = calculate_transcription_chunks(300.0, 900.0);
        assert_eq!(short_chunks.len(), 1);
        assert_eq!(short_chunks[0], (0.0, 300.0));

        // 3. Edge case: 0 duration
        let zero_chunks = calculate_transcription_chunks(0.0, 900.0);
        assert!(zero_chunks.is_empty());
    }

    #[test]
    fn test_chunked_words_rebasing_and_segment_continuity() {
        let chunk0_words = vec![
            TranscriptWord {
                text: "Welcome".to_string(),
                start: 0.0,
                end: 0.5,
                speaker: Some("S1".to_string()),
            },
            TranscriptWord {
                text: "everyone.".to_string(),
                start: 0.5,
                end: 1.0,
                speaker: Some("S1".to_string()),
            },
        ];

        let chunk1_words_raw = vec![
            TranscriptWord {
                text: "This".to_string(),
                start: 0.2, // relative to chunk1 start
                end: 0.6,
                speaker: Some("S2".to_string()),
            },
            TranscriptWord {
                text: "is".to_string(),
                start: 0.6,
                end: 0.9,
                speaker: Some("S2".to_string()),
            },
            TranscriptWord {
                text: "chapter".to_string(),
                start: 0.9,
                end: 1.4,
                speaker: Some("S2".to_string()),
            },
            TranscriptWord {
                text: "two.".to_string(),
                start: 1.4,
                end: 1.8,
                speaker: Some("S2".to_string()),
            },
        ];

        let chunk1_offset = 900.0;
        let mut all_words = chunk0_words;
        for mut w in chunk1_words_raw {
            w.start += chunk1_offset;
            w.end += chunk1_offset;
            all_words.push(w);
        }

        assert_eq!(all_words.len(), 6);
        assert_eq!(all_words[2].text, "This");
        assert!((all_words[2].start - 900.2).abs() < 1e-6);
        assert!((all_words[2].end - 900.6).abs() < 1e-6);
        assert!((all_words[5].end - 901.8).abs() < 1e-6);

        let segments = build_segments(&all_words);
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Welcome everyone.");
        assert_eq!(segments[1].text, "This is chapter two.");
        assert!((segments[1].start - 900.2).abs() < 1e-6);
    }
}
