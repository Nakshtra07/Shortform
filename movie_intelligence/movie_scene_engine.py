"""
Movie Intelligence Engine — Tier 1 & Tier 2 End-to-End Scene Discovery Pipeline
File: movie_scene_engine.py
Dependencies:
    pip install numpy scipy torch onnxruntime soundfile opencv-python
System Requirement:
    FFmpeg and FFprobe installed on system PATH (with NVDEC support).
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, savgol_filter, sosfilt, sosfilt_zi, sosfiltfilt, stft


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class ShotRecord:
    shot_index: int
    start_frame: int
    end_frame: int
    start_ms: int
    end_ms: int
    cut_confidence: float
    active_y1: int
    active_y2: int
    mean_motion: float = 0.0
    rms_db: float = -60.0
    lfe_db: float = -60.0
    spectral_flux: float = 0.0
    vad_ratio: float = 0.0
    color_hist: Optional[np.ndarray] = None  # 24-d / 64-d normalized histogram


@dataclass
class CandidateSceneWindow:
    scene_index: int
    start_shot_index: int
    end_shot_index: int
    raw_start_ms: int
    raw_end_ms: int
    trimmed_start_ms: int
    trimmed_end_ms: int
    hook_score: float
    escalation_score: float
    payoff_score: float
    acoustic_impact: float
    tier2_composite: float


# ============================================================================
# TIER 0 & TIER 1: HARDWARE DEMUX, BLACK-BAR DETECTION & TRANSNETV2 SHOT ENGINE
# ============================================================================

class MovieSceneEngine:
    """
    Executes Tier 1 (Shot Detection + Acoustic/Visual Telemetry + 2Hz Tension Curve)
    and Tier 2 (Semantic Scene Grouping + Hook-Escalation-Payoff Arc Scoring).
    """

    def __init__(
        self,
        db_path: Path | str,
        schema_sql_path: Optional[Path] = None,
        transnet_onnx_path: Optional[Path] = None,
        work_dir: Path = Path("./.movie_intel_cache"),
    ):
        self.db_path = Path(db_path) if db_path != ":memory:" else ":memory:"
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.transnet_onnx_path = transnet_onnx_path
        self._ort_session = None

        if schema_sql_path and Path(schema_sql_path).exists() and self.db_path != ":memory:":
            with sqlite3.connect(self.db_path) as conn:
                conn.executescript(Path(schema_sql_path).read_text(encoding="utf-8"))

        if self.transnet_onnx_path and Path(self.transnet_onnx_path).exists():
            try:
                import onnxruntime as ort
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self._ort_session = ort.InferenceSession(str(self.transnet_onnx_path), providers=providers)
            except Exception:
                self._ort_session = None

    # ------------------------------------------------------------------------
    # STEP 1: FFPROBE METADATA & ACTIVE CANVAS LETTERBOX DETECTION
    # ------------------------------------------------------------------------
    def probe_movie_and_active_canvas(self, video_path: Path) -> Dict:
        """Extracts stream metadata and detects hardcoded top/bottom black letterbox bars."""
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,duration,nb_frames",
            "-of", "json",
            str(video_path),
        ]
        probe_out = json.loads(subprocess.check_output(cmd, text=True))
        stream = probe_out["streams"][0]

        width = int(stream["width"])
        height = int(stream["height"])
        num, den = map(int, stream["r_frame_rate"].split("/"))
        fps = round(num / max(1, den), 4)
        duration_sec = float(stream.get("duration", 0.0))
        total_frames = int(stream.get("nb_frames") or round(duration_sec * fps))

        # Sample 12 timestamps across the middle 80% of the film to detect hardcoded black bars
        sample_times = np.linspace(duration_sec * 0.10, duration_sec * 0.90, 12)
        y1_samples, y2_samples = [], []
        crop_regex = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")

        for t in sample_times:
            crop_cmd = [
                "ffmpeg", "-ss", f"{t:.2f}",
                "-i", str(video_path),
                "-vframes", "10",
                "-vf", "cropdetect=limit=24:round=2:reset=0",
                "-f", "null", "-",
            ]
            proc = subprocess.run(crop_cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
            matches = crop_regex.findall(proc.stderr)
            if matches:
                _, h_crop, _, y_off = map(int, matches[-1])
                if h_crop >= int(height * 0.35):
                    y1_samples.append(y_off)
                    y2_samples.append(y_off + h_crop)

        active_y1 = int(np.median(y1_samples)) if y1_samples else 0
        active_y2 = int(np.median(y2_samples)) if y2_samples else height
        # Ensure even coordinates for YUV420p
        active_y1 -= active_y1 % 2
        active_y2 -= active_y2 % 2
        active_h = max(2, active_y2 - active_y1)

        return {
            "width": width,
            "height": height,
            "fps": fps,
            "duration_ms": int(round(duration_sec * 1000)),
            "total_frames": total_frames,
            "active_x1": 0,
            "active_y1": active_y1,
            "active_x2": width,
            "active_y2": active_y2,
            "source_aspect_ratio": round(width / active_h, 2),
        }

    # ------------------------------------------------------------------------
    # STEP 2: TRANSNETV2 ATOMIC SHOT DETECTION + MOTION & COLOR TELEMETRY
    # ------------------------------------------------------------------------
    def detect_shots_and_visual_features(
        self, video_path: Path, meta: Dict, threshold: float = 0.45
    ) -> List[ShotRecord]:
        """
        Streams low-res 48x27 RGB frames via FFmpeg pipe into TransNetV2 (sliding 100-frame windows
        with 50-frame stride) while simultaneously computing frame-to-frame motion and color histograms.
        """
        import sys
        shots_cache_path = self.work_dir / f"{video_path.stem}_shots.json"
        if shots_cache_path.exists():
            try:
                with open(shots_cache_path, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                cached_shots = []
                for s in cached_data:
                    c_hist = np.array(s["color_hist"], dtype=np.float32) if s.get("color_hist") else None
                    cached_shots.append(
                        ShotRecord(
                            shot_index=s["shot_index"],
                            start_frame=s["start_frame"],
                            end_frame=s["end_frame"],
                            start_ms=s["start_ms"],
                            end_ms=s["end_ms"],
                            cut_confidence=s["cut_confidence"],
                            active_y1=s["active_y1"],
                            active_y2=s["active_y2"],
                            mean_motion=s.get("mean_motion", 0.0),
                            rms_db=s.get("rms_db", -60.0),
                            lfe_db=s.get("lfe_db", -60.0),
                            spectral_flux=s.get("spectral_flux", 0.0),
                            vad_ratio=s.get("vad_ratio", 0.0),
                            color_hist=c_hist,
                        )
                    )
                sys.stderr.write(f"[Shot Detection] Loaded {len(cached_shots)} shots from cache: {shots_cache_path}\n")
                sys.stderr.flush()
                return cached_shots
            except Exception as e:
                sys.stderr.write(f"[Shot Detection] Cache read error ({e}), recomputing...\n")

        fps = meta["fps"]
        total_frames = meta["total_frames"]
        y1_norm = meta["active_y1"] / meta["height"]
        y2_norm = meta["active_y2"] / meta["height"]
        r1 = max(0, int(round(y1_norm * 27)))
        r2 = min(27, max(r1 + 2, int(round(y2_norm * 27))))

        # Prefer CUDA GPU acceleration for decoding and downscaling
        ffmpeg_cmd = [
            "ffmpeg", "-hwaccel", "cuda",
            "-i", str(video_path),
            "-vf", "scale=48:27:flags=fast_bilinear",
            "-pix_fmt", "rgb24",
            "-f", "rawvideo", "-",
        ]
        proc = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**7)

        frame_bytes = 48 * 27 * 3
        buffer_frames: List[np.ndarray] = []
        cut_probs: List[float] = []
        frame_motions: List[float] = []
        prev_luma: Optional[np.ndarray] = None

        # Keep lightweight per-frame 24-bin RGB/chromatic histograms for shot clustering
        frame_hists: List[np.ndarray] = []

        sys.stderr.write(f"[Shot Detection] Decoding {total_frames} frames via FFmpeg (NVDEC GPU)...\n")
        sys.stderr.flush()

        while True:
            raw = proc.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((27, 48, 3))
            active_crop = frame[r1:r2, :, :]

            # 1. Compute active-region luminance motion magnitude
            luma = (
                0.299 * active_crop[:, :, 0]
                + 0.587 * active_crop[:, :, 1]
                + 0.114 * active_crop[:, :, 2]
            ).astype(np.float32)

            if prev_luma is not None:
                motion = float(np.mean(np.abs(luma - prev_luma)))
            else:
                motion = 0.0
            prev_luma = luma
            frame_motions.append(motion)

            # 2. Compact 24-bin normalized color histogram (8 bins x 3 channels)
            hist_r, _ = np.histogram(active_crop[:, :, 0], bins=8, range=(0, 256), density=True)
            hist_g, _ = np.histogram(active_crop[:, :, 1], bins=8, range=(0, 256), density=True)
            hist_b, _ = np.histogram(active_crop[:, :, 2], bins=8, range=(0, 256), density=True)
            frame_hists.append(np.concatenate([hist_r, hist_g, hist_b]).astype(np.float32))

            buffer_frames.append(frame)

            if len(frame_motions) % 25000 == 0:
                pct = (len(frame_motions) / max(1, total_frames)) * 100
                sys.stderr.write(f"[Shot Detection] Processed {len(frame_motions)}/{total_frames} frames ({pct:.1f}%)\n")
                sys.stderr.flush()

            # Run TransNetV2 inference in 100-frame windows (valid center = 50 frames: indices 25..75)
            if len(buffer_frames) == 100:
                window_np = np.stack(buffer_frames, axis=0)[np.newaxis, ...]  # [1, 100, 27, 48, 3]
                probs_50 = self._infer_transnet_window(window_np, frame_motions[-75:-25])
                if len(cut_probs) == 0:
                    cut_probs.extend([0.0] * 25)
                cut_probs.extend(probs_50)
                buffer_frames = buffer_frames[50:]

        proc.wait()

        # Flush remaining tail frames
        n_read = len(frame_motions)
        while len(cut_probs) < n_read:
            cut_probs.append(0.0)

        cut_probs_arr = np.array(cut_probs[:n_read], dtype=np.float32)
        motions_arr = np.array(frame_motions[:n_read], dtype=np.float32)

        # Suppress cut spikes within a minimum shot length of 12 frames (0.5s)
        cut_indices = [0]
        for idx in range(12, n_read - 12):
            if cut_probs_arr[idx] >= threshold and cut_probs_arr[idx] == np.max(cut_probs_arr[idx - 6 : idx + 7]):
                if idx - cut_indices[-1] >= 12:
                    cut_indices.append(idx)
        cut_indices.append(n_read)

        shots: List[ShotRecord] = []
        for s_idx in range(len(cut_indices) - 1):
            f_start = cut_indices[s_idx]
            f_end = cut_indices[s_idx + 1] - 1
            inner_start = min(f_end, f_start + 1)
            inner_end = max(inner_start + 1, f_end)

            mean_mot = float(np.mean(motions_arr[inner_start:inner_end]))
            mean_hist = np.mean(frame_hists[inner_start:inner_end], axis=0)
            norm = np.linalg.norm(mean_hist) + 1e-8
            mean_hist = (mean_hist / norm).astype(np.float32)

            shots.append(
                ShotRecord(
                    shot_index=s_idx,
                    start_frame=f_start,
                    end_frame=f_end,
                    start_ms=int(round((f_start / fps) * 1000)),
                    end_ms=int(round(((f_end + 1) / fps) * 1000)),
                    cut_confidence=float(cut_probs_arr[f_start]) if f_start > 0 else 1.0,
                    active_y1=meta["active_y1"],
                    active_y2=meta["active_y2"],
                    mean_motion=mean_mot,
                    color_hist=mean_hist,
                )
            )

        # Save to cache
        try:
            cache_payload = [
                {
                    "shot_index": s.shot_index,
                    "start_frame": s.start_frame,
                    "end_frame": s.end_frame,
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms,
                    "cut_confidence": s.cut_confidence,
                    "active_y1": s.active_y1,
                    "active_y2": s.active_y2,
                    "mean_motion": s.mean_motion,
                    "color_hist": s.color_hist.tolist() if s.color_hist is not None else None,
                }
                for s in shots
            ]
            with open(shots_cache_path, "w", encoding="utf-8") as f:
                json.dump(cache_payload, f)
            sys.stderr.write(f"[Shot Detection] Saved {len(shots)} shots to cache: {shots_cache_path}\n")
            sys.stderr.flush()
        except Exception as e:
            sys.stderr.write(f"[Shot Detection] Warning: Failed to write cache: {e}\n")

        return shots

    def _infer_transnet_window(self, window_uint8: np.ndarray, fallback_motions: List[float]) -> List[float]:
        """Executes TransNetV2 ONNX session if present, else adaptive histogram/luminance cut detector."""
        if self._ort_session is not None:
            input_name = self._ort_session.get_inputs()[0].name
            outputs = self._ort_session.run(None, {input_name: window_uint8})
            single_frame_logits = outputs[0][0, 25:75, 0]
            probs = 1.0 / (1.0 + np.exp(-single_frame_logits))
            return probs.tolist()

        # High-speed adaptive z-score fallback if ONNX weights are not yet downloaded
        m = np.array(fallback_motions, dtype=np.float32)
        med = np.median(m) + 1e-5
        mad = np.median(np.abs(m - med)) + 1.5
        z = (m - med) / mad
        probs = np.clip((z - 3.5) / 6.0, 0.0, 1.0)
        return probs.tolist()

    # ------------------------------------------------------------------------
    # STEP 3: ACOUSTIC TELEMETRY (RMS, 20-80Hz LFE SUB-BASS, SPECTRAL FLUX & VAD)
    # ------------------------------------------------------------------------
    def extract_audio_and_compute_telemetry(
        self, video_path: Path, duration_ms: int
    ) -> Tuple[Path, Dict[str, np.ndarray]]:
        """
        Extracts 16kHz mono PCM audio and computes 2Hz (500ms step) acoustic curves:
          - `rms_db`: Broadband short-term energy
          - `lfe_db`: 20-80Hz 4th-order Butterworth sub-bass tension rumble
          - `spectral_flux`: Musical onset/dissonance flux
          - `vad_speech`: Speech-band (300-3400Hz) harmonic energy ratio
        """
        wav_path = self.work_dir / f"{video_path.stem}_16k.wav"
        telemetry_cache = self.work_dir / f"{video_path.stem}_audio_curves.npz"
        if telemetry_cache.exists():
            try:
                data = np.load(str(telemetry_cache))
                return wav_path, {
                    "rms_db": data["rms_db"],
                    "lfe_db": data["lfe_db"],
                    "spectral_flux": data["spectral_flux"],
                    "vad_speech": data["vad_speech"],
                }
            except Exception:
                pass

        if not wav_path.exists():
            cmd = [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(wav_path),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        # Stream audio via SoundFile in 500ms bins with O(1) memory
        with sf.SoundFile(str(wav_path)) as sf_file:
            sr = sf_file.samplerate
            step_samples = int(sr * 0.5)  # 500ms bins (2 Hz)
            n_bins = max(1, int(np.ceil(duration_ms / 500.0)))

            rms_db = np.full(n_bins, -60.0, dtype=np.float32)
            lfe_db = np.full(n_bins, -60.0, dtype=np.float32)
            spec_flux = np.zeros(n_bins, dtype=np.float32)
            vad_speech = np.zeros(n_bins, dtype=np.float32)

            # 4th-order Butterworth Bandpass filters with continuous filter states (zi)
            sos_lfe = butter(4, [20.0, 80.0], btype="bandpass", fs=sr, output="sos")
            zi_lfe = sosfilt_zi(sos_lfe)

            sos_vad = butter(4, [300.0, 3400.0], btype="bandpass", fs=sr, output="sos")
            zi_vad = sosfilt_zi(sos_vad)

            prev_mag: Optional[np.ndarray] = None

            for b in range(n_bins):
                chunk = sf_file.read(step_samples, dtype="float32")
                if len(chunk) == 0:
                    break
                if chunk.ndim > 1:
                    chunk = np.mean(chunk, axis=1)
                if len(chunk) < 256:
                    break

                # Stream filter chunk with continuous state zi (O(1) memory complexity, zero 1GB+ allocations)
                chunk_lfe, zi_lfe = sosfilt(sos_lfe, chunk, zi=zi_lfe)
                chunk_vad, zi_vad = sosfilt(sos_vad, chunk, zi=zi_vad)

                rms_val = np.sqrt(np.mean(chunk ** 2) + 1e-12)
                lfe_val = np.sqrt(np.mean(chunk_lfe ** 2) + 1e-12)
                vad_val = np.sqrt(np.mean(chunk_vad ** 2) + 1e-12)

                rms_db[b] = float(max(-60.0, 20.0 * np.log10(rms_val)))
                lfe_db[b] = float(max(-60.0, 20.0 * np.log10(lfe_val)))

                # Speech ratio: vocal-band energy relative to total energy when above noise floor
                if rms_db[b] > -42.0:
                    vad_speech[b] = float(np.clip((vad_val / (rms_val + 1e-6)), 0.0, 1.0))

                # Spectral flux via STFT magnitude difference
                nperseg = min(512, len(chunk))
                noverlap = min(256, nperseg // 2)
                _, _, zxx = stft(chunk, fs=sr, nperseg=nperseg, noverlap=noverlap)
                mag = np.mean(np.abs(zxx), axis=1)
                mag /= (np.linalg.norm(mag) + 1e-8)
                if prev_mag is not None:
                    spec_flux[b] = float(np.sum(np.maximum(0.0, mag - prev_mag)))
                prev_mag = mag

        try:
            np.savez_compressed(
                str(telemetry_cache),
                rms_db=rms_db,
                lfe_db=lfe_db,
                spectral_flux=spec_flux,
                vad_speech=vad_speech,
            )
        except Exception:
            pass

        return wav_path, {
            "rms_db": rms_db,
            "lfe_db": lfe_db,
            "spectral_flux": spec_flux,
            "vad_speech": vad_speech,
        }

    # ------------------------------------------------------------------------
    # STEP 4: 2Hz MULTIMODAL TENSION FUNCTION T(t)
    # ------------------------------------------------------------------------
    def compute_2hz_tension_curve(
        self,
        shots: List[ShotRecord],
        audio_curves: Dict[str, np.ndarray],
        duration_ms: int,
        conv_tension: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Fuses acoustic energy, LFE sub-bass, spectral flux, Gaussian cutting pace density,
        and visual motion into the smoothed 2Hz Multimodal Tension Curve T(t).
        """
        n_bins = len(audio_curves["rms_db"])
        timestamps_ms = np.arange(n_bins, dtype=np.int32) * 500

        cut_impulses = np.zeros(n_bins, dtype=np.float32)
        visual_motion_2hz = np.zeros(n_bins, dtype=np.float32)

        for shot in shots:
            b0 = max(0, min(n_bins - 1, shot.start_ms // 500))
            b1 = max(b0 + 1, min(n_bins, (shot.end_ms + 499) // 500))
            cut_impulses[b0] = 1.0
            visual_motion_2hz[b0:b1] = shot.mean_motion

            shot.rms_db = float(np.mean(audio_curves["rms_db"][b0:b1]))
            shot.lfe_db = float(np.mean(audio_curves["lfe_db"][b0:b1]))
            shot.spectral_flux = float(np.mean(audio_curves["spectral_flux"][b0:b1]))
            shot.vad_ratio = float(np.mean(audio_curves["vad_speech"][b0:b1] > 0.48))

        # Local Cutting Pace Density via Gaussian smoothing (sigma = 4 bins = 2.0 seconds)
        cut_density = gaussian_filter1d(cut_impulses, sigma=4.0)

        def _robust_z(arr: np.ndarray) -> np.ndarray:
            med = np.median(arr)
            iqr = np.percentile(arr, 75) - np.percentile(arr, 25) + 1e-5
            return np.clip((arr - med) / (iqr * 0.7413), -2.5, 4.0)

        rms_z = _robust_z(audio_curves["rms_db"])
        lfe_z = _robust_z(audio_curves["lfe_db"])
        flux_z = _robust_z(audio_curves["spectral_flux"])
        cut_z = _robust_z(cut_density)
        mot_z = _robust_z(visual_motion_2hz)

        # Weighted Multimodal Tension Formula: Kinetic + Conversational Dual-Stream
        if conv_tension is not None and len(conv_tension) == len(rms_z):
            conv_z = _robust_z(conv_tension)
            raw_tension = (
                0.20 * rms_z
                + 0.15 * lfe_z
                + 0.15 * flux_z
                + 0.15 * cut_z
                + 0.15 * mot_z
                + 0.20 * conv_z
            )
        else:
            raw_tension = (
                0.25 * rms_z
                + 0.20 * lfe_z
                + 0.20 * flux_z
                + 0.20 * cut_z
                + 0.15 * mot_z
            )

        win = min(len(raw_tension) if len(raw_tension) % 2 == 1 else len(raw_tension) - 1, 9)
        tension_smoothed = (
            savgol_filter(raw_tension, window_length=win, polyorder=2)
            if win >= 5
            else raw_tension
        )

        return {
            "timestamps_ms": timestamps_ms,
            "rms_z": rms_z.astype(np.float32),
            "lfe_z": lfe_z.astype(np.float32),
            "flux_z": flux_z.astype(np.float32),
            "cut_z": cut_z.astype(np.float32),
            "mot_z": mot_z.astype(np.float32),
            "vad_speech": audio_curves["vad_speech"].astype(np.float32),
            "tension": tension_smoothed.astype(np.float32),
        }

    # ------------------------------------------------------------------------
    # STEP 5: TIER 2 SCENE SEGMENTATION & "HOOK -> ESCALATION -> PAYOFF" SCORER
    # (WITH MACRO-SCENE TRANSITION SNAPPING)
    # ------------------------------------------------------------------------
    def discover_and_rank_candidate_scenes(
        self,
        shots: List[ShotRecord],
        telemetry: Dict[str, np.ndarray],
        min_duration_ms: int = 30_000,
        max_duration_ms: int = 210_000,
        top_k: int = 20,
        max_time_ms: Optional[int] = None,
    ) -> List[CandidateSceneWindow]:
        """
        1. Detects semantic scene boundaries using contextual shot similarity (color + audio continuity + black fades).
        2. Evaluates candidate windows [30s..210s] against the 3-Phase Hook -> Escalation -> Payoff model.
        3. Snaps the scene ending to true Macro-Scene Transitions (preventing mid-fight amputations).
        """
        n_shots = len(shots)
        if n_shots == 0:
            return []

        # 1. Contextual Shot Boundary Probability (Sliding window K=4 shots for A-B-A-B dialogue)
        boundary_scores = np.zeros(n_shots, dtype=np.float32)
        for i in range(1, n_shots - 1):
            pre_hists = [shots[j].color_hist for j in range(max(0, i - 4), i) if shots[j].color_hist is not None]
            post_hists = [shots[j].color_hist for j in range(i, min(n_shots, i + 4)) if shots[j].color_hist is not None]
            if pre_hists and post_hists:
                sim_matrix = np.dot(np.stack(pre_hists), np.stack(post_hists).T)
                visual_continuity = float(np.max(sim_matrix))
            else:
                visual_continuity = 0.5

            audio_jump = abs(shots[i].rms_db - shots[i - 1].rms_db) / 25.0
            
            # Detect fade to black / dark transitions
            is_fade = 0.0
            if shots[i].color_hist is not None and len(shots[i].color_hist) >= 3:
                # First few bins correspond to lowest intensity/dark pixels
                if np.sum(shots[i].color_hist[:3]) > 0.75:
                    is_fade = 0.40

            boundary_scores[i] = float(np.clip((1.0 - visual_continuity) + 0.35 * audio_jump + is_fade, 0.0, 1.0))

        candidate_windows: List[CandidateSceneWindow] = []
        tension = telemetry["tension"]
        lfe_z = telemetry["lfe_z"]
        flux_z = telemetry["flux_z"]
        vad = telemetry["vad_speech"]
        n_bins = len(tension)

        anchor_starts = [0] + [
            i for i in range(1, n_shots - 2) if boundary_scores[i] >= np.percentile(boundary_scores, 60)
        ]

        scene_counter = 0
        for s_start in anchor_starts:
            t_start_raw = shots[s_start].start_ms
            if max_time_ms is not None and t_start_raw >= max_time_ms:
                break
            best_window_for_anchor: Optional[CandidateSceneWindow] = None

            for s_end in range(s_start + 2, n_shots):
                t_end_raw = shots[s_end].end_ms
                if max_time_ms is not None and t_end_raw > (max_time_ms + 8_000):
                    break
                dur_raw = t_end_raw - t_start_raw
                if dur_raw < min_duration_ms:
                    continue
                if dur_raw > max_duration_ms + 15_000:
                    break

                scored = self._score_and_trim_window(
                    scene_idx=scene_counter,
                    shots=shots,
                    s_start=s_start,
                    s_end=s_end,
                    boundary_scores=boundary_scores,
                    tension=tension,
                    lfe_z=lfe_z,
                    flux_z=flux_z,
                    vad=vad,
                    n_bins=n_bins,
                    min_duration_ms=min_duration_ms,
                    max_duration_ms=max_duration_ms,
                )
                if scored is not None:
                    if (
                        best_window_for_anchor is None
                        or scored.tier2_composite > best_window_for_anchor.tier2_composite
                    ):
                        best_window_for_anchor = scored

            if best_window_for_anchor is not None:
                candidate_windows.append(best_window_for_anchor)
                scene_counter += 1

        # Non-Maximum Suppression (NMS) over temporal IoU > 0.25
        candidate_windows.sort(key=lambda w: w.tier2_composite, reverse=True)
        selected: List[CandidateSceneWindow] = []

        for cand in candidate_windows:
            overlaps = False
            for kept in selected:
                inter_start = max(cand.trimmed_start_ms, kept.trimmed_start_ms)
                inter_end = min(cand.trimmed_end_ms, kept.trimmed_end_ms)
                inter = max(0, inter_end - inter_start)
                union = (
                    (cand.trimmed_end_ms - cand.trimmed_start_ms)
                    + (kept.trimmed_end_ms - kept.trimmed_start_ms)
                    - inter
                )
                if inter / max(1, union) > 0.25:
                    overlaps = True
                    break
            if not overlaps:
                selected.append(cand)
                if top_k is not None and top_k > 0 and len(selected) >= top_k:
                    break

        return selected

    def _score_and_trim_window(
        self,
        scene_idx: int,
        shots: List[ShotRecord],
        s_start: int,
        s_end: int,
        boundary_scores: np.ndarray,
        tension: np.ndarray,
        lfe_z: np.ndarray,
        flux_z: np.ndarray,
        vad: np.ndarray,
        n_bins: int,
        min_duration_ms: int,
        max_duration_ms: int,
    ) -> Optional[CandidateSceneWindow]:
        """Applies Hook Trimming, Macro-Scene Payoff Snapping, and computes the 3-Phase Arc Score."""
        trimmed_s_start = s_start
        while trimmed_s_start < s_end - 2:
            sh = shots[trimmed_s_start]
            if (sh.start_ms - shots[s_start].start_ms) > 15_000:
                break
            b0 = min(n_bins - 1, sh.start_ms // 500)
            b1 = min(n_bins, max(b0 + 1, sh.end_ms // 500))
            if np.max(tension[b0:b1]) >= -0.15 or sh.vad_ratio >= 0.35:
                break
            trimmed_s_start += 1

        t_a = shots[trimmed_s_start].start_ms
        t_b = shots[s_end].end_ms
        if not (min_duration_ms <= (t_b - t_a) <= max_duration_ms):
            return None

        b_start = max(0, min(n_bins - 1, t_a // 500))
        b_end = max(b_start + 10, min(n_bins, t_b // 500))
        win_t = tension[b_start:b_end]
        L = len(win_t)
        if L < 10:
            return None

        # 2. Evaluate Phase 1: Hook Score (first 15% or 4.5s)
        hook_len = max(2, min(9, int(round(0.15 * L))))
        hook_peak = float(np.max(win_t[:hook_len]))
        hook_slope = float(win_t[hook_len - 1] - win_t[0])
        hook_score = float(np.clip(50.0 + 22.0 * hook_peak + 12.0 * hook_slope, 0.0, 100.0))

        # 3. Evaluate Phase 2: Conflict & Escalation [0.15 .. 0.85]
        esc_slice = win_t[int(0.15 * L) : int(0.85 * L)]
        if len(esc_slice) >= 4:
            x_norm = np.linspace(0.0, 1.0, len(esc_slice))
            slope = float(np.polyfit(x_norm, esc_slice, 1)[0])
            dynamic_range = float(np.percentile(esc_slice, 90) - np.percentile(esc_slice, 15))
        else:
            slope, dynamic_range = 0.0, 0.0
        escalation_score = float(np.clip(40.0 + 25.0 * max(0.0, slope) + 18.0 * dynamic_range, 0.0, 100.0))

        # 4. Evaluate Phase 3: Climax Zone [0.65 .. 0.96] & Macro-Scene Payoff Snapping
        peak_idx = int(np.argmax(win_t))
        peak_tau = peak_idx / float(L)
        in_climax_zone = 1.0 if (0.65 <= peak_tau <= 0.96) else 0.60
        climax_val = float(win_t[peak_idx])
        resolution_drop = float(climax_val - np.mean(win_t[-3:]))
        
        # Macro-Scene Boundary reward & Premature Cut penalty
        next_shot_idx = min(len(shots) - 1, s_end + 1)
        next_is_boundary = float(boundary_scores[next_shot_idx]) if next_shot_idx < len(boundary_scores) else 1.0
        last_shot_motion = shots[s_end].mean_motion
        next_shot_motion = shots[next_shot_idx].mean_motion

        # Bonus if the scene ends right as the movie makes a macro-scene transition
        macro_boundary_bonus = 18.0 * next_is_boundary

        # Penalty if ending while action is actively continuing in the same scene
        premature_cut_penalty = 1.0
        if next_shot_idx < len(shots) and next_is_boundary < 0.35 and next_shot_motion > 4.5:
            # Action still ongoing in the exact same location!
            premature_cut_penalty = 0.72

        # Kinetic Motion Arrest bonus: motion plummets at the end of the clip
        kinetic_drop = max(0.0, climax_val - last_shot_motion / 5.0)
        kinetic_bonus = 8.0 * min(1.5, kinetic_drop)

        payoff_score = float(
            np.clip(
                premature_cut_penalty * in_climax_zone * (
                    40.0 + 18.0 * climax_val + 14.0 * max(0.0, resolution_drop) + macro_boundary_bonus + kinetic_bonus
                ),
                0.0,
                100.0,
            )
        )

        # 5. Acoustic Impact
        win_lfe = lfe_z[b_start:b_end]
        win_flux = flux_z[b_start:b_end]
        dynamic_jump = float(np.max(win_t[3:] - win_t[:-3])) if L > 4 else 0.0
        acoustic_impact = float(
            np.clip(
                40.0
                + 18.0 * float(np.percentile(win_lfe, 85))
                + 18.0 * float(np.percentile(win_flux, 85))
                + 15.0 * dynamic_jump,
                0.0,
                100.0,
            )
        )

        # Emptiness filter: Reject pure orchestral swells / credits / atmospheric drift
        window_shots = shots[trimmed_s_start : s_end + 1]
        mean_vad = float(np.mean([sh.vad_ratio for sh in window_shots]))
        mean_mot = float(np.mean([sh.mean_motion for sh in window_shots]))
        if mean_vad < 0.12 and mean_mot < 2.5:
            # Pure orchestral swell without spoken dialogue or kinetic combat
            return None

        end_shot_vad_penalty = 0.82 if shots[s_end].vad_ratio > 0.75 else 1.0

        composite = end_shot_vad_penalty * (
            0.28 * hook_score
            + 0.24 * escalation_score
            + 0.28 * payoff_score
            + 0.20 * acoustic_impact
        )

        return CandidateSceneWindow(
            scene_index=scene_idx,
            start_shot_index=trimmed_s_start,
            end_shot_index=s_end,
            raw_start_ms=shots[s_start].start_ms,
            raw_end_ms=shots[s_end].end_ms,
            trimmed_start_ms=t_a,
            trimmed_end_ms=t_b,
            hook_score=round(hook_score, 2),
            escalation_score=round(escalation_score, 2),
            payoff_score=round(payoff_score, 2),
            acoustic_impact=round(acoustic_impact, 2),
            tier2_composite=round(float(composite), 2),
        )

    # ------------------------------------------------------------------------
    # STEP 6: FULL END-TO-END ORCHESTRATOR & SQLITE PERSISTENCE
    # ------------------------------------------------------------------------
    def process_movie(
        self, video_path: Path, title: str, top_k_candidates: int = 20
    ) -> Tuple[str, List[CandidateSceneWindow]]:
        """Runs Tier 1 & Tier 2 end-to-end, writes all telemetry to SQLite, and returns top candidates."""
        video_path = Path(video_path).resolve()
        movie_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(video_path)))

        meta = self.probe_movie_and_active_canvas(video_path)
        shots = self.detect_shots_and_visual_features(video_path, meta)
        wav_path, audio_curves = self.extract_audio_and_compute_telemetry(video_path, meta["duration_ms"])
        telemetry = self.compute_2hz_tension_curve(shots, audio_curves, meta["duration_ms"])
        candidates = self.discover_and_rank_candidate_scenes(shots, telemetry, top_k=top_k_candidates)

        if self.db_path != ":memory:":
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    INSERT OR REPLACE INTO movie_projects (
                        movie_id, title, file_path, duration_ms, fps, total_frames,
                        container_width, container_height, active_x1, active_y1, active_x2, active_y2,
                        source_aspect_ratio, audio_wav_path, pipeline_stage
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 2)
                    """,
                    (
                        movie_id, title, str(video_path), meta["duration_ms"], meta["fps"],
                        meta["total_frames"], meta["width"], meta["height"],
                        meta["active_x1"], meta["active_y1"], meta["active_x2"], meta["active_y2"],
                        meta["source_aspect_ratio"], str(wav_path),
                    ),
                )

                cur.executemany(
                    """
                    INSERT OR REPLACE INTO atomic_shots (
                        movie_id, shot_index, start_frame, end_frame, start_ms, end_ms,
                        cut_confidence, shot_active_y1, shot_active_y2, mean_motion_mag,
                        rms_energy_db, lfe_subbass_db, spectral_flux, vad_speech_ratio, emb_color_hist_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            movie_id, s.shot_index, s.start_frame, s.end_frame, s.start_ms, s.end_ms,
                            s.cut_confidence, s.active_y1, s.active_y2, s.mean_motion,
                            s.rms_db, s.lfe_db, s.spectral_flux, s.vad_ratio,
                            s.color_hist.tobytes() if s.color_hist is not None else None,
                        )
                        for s in shots
                    ],
                )

                cur.executemany(
                    """
                    INSERT OR REPLACE INTO tension_timeseries (
                        movie_id, time_ms, rms_db_z, lfe_bass_z, spectral_flux_z,
                        cut_density_z, visual_motion_z, vad_activity, tension_score
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            movie_id,
                            int(telemetry["timestamps_ms"][i]),
                            float(telemetry["rms_z"][i]),
                            float(telemetry["lfe_z"][i]),
                            float(telemetry["flux_z"][i]),
                            float(telemetry["cut_z"][i]),
                            float(telemetry["mot_z"][i]),
                            float(telemetry["vad_speech"][i]),
                            float(telemetry["tension"][i]),
                        )
                        for i in range(len(telemetry["timestamps_ms"]))
                    ],
                )

                cur.executemany(
                    """
                    INSERT INTO scene_groupings (
                        movie_id, scene_index, start_shot_index, end_shot_index,
                        raw_start_ms, raw_end_ms, trimmed_start_ms, trimmed_end_ms,
                        hook_score, escalation_score, payoff_score, acoustic_impact,
                        tier2_composite, promoted_to_vlm
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    [
                        (
                            movie_id, c.scene_index, c.start_shot_index, c.end_shot_index,
                            c.raw_start_ms, c.raw_end_ms, c.trimmed_start_ms, c.trimmed_end_ms,
                            c.hook_score, c.escalation_score, c.payoff_score,
                            c.acoustic_impact, c.tier2_composite,
                        )
                        for c in candidates
                    ],
                )
                conn.commit()

        return movie_id, candidates
