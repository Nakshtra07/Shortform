import pytest
import numpy as np
import soundfile as sf
from pathlib import Path
from unittest.mock import patch

from movie_intelligence.movie_scene_engine import MovieSceneEngine

def test_extract_audio_and_compute_telemetry_streaming(tmp_path):
    """
    TDD Test: Verify audio telemetry processes in streaming chunks with O(1) memory
    and does NOT call monolithic sosfiltfilt on the full-length audio array.
    """
    engine = MovieSceneEngine(db_path=":memory:", work_dir=tmp_path)
    
    # Create a 6-second synthetic WAV file with 16kHz sample rate:
    # 0-2s: 50Hz sub-bass sine wave (LFE rumble)
    # 2-4s: 1000Hz vocal formant tone (Speech band)
    # 4-6s: Silence (-60 dB)
    sr = 16000
    t = np.linspace(0, 6.0, 6 * sr, endpoint=False, dtype=np.float32)
    audio = np.zeros_like(t)
    audio[0 : 2 * sr] = 0.5 * np.sin(2 * np.pi * 50 * t[0 : 2 * sr])
    audio[2 * sr : 4 * sr] = 0.5 * np.sin(2 * np.pi * 1000 * t[2 * sr : 4 * sr])
    
    fake_video = tmp_path / "synthetic_film.mp4"
    wav_path = tmp_path / "synthetic_film_16k.wav"
    sf.write(str(wav_path), audio, sr)
    fake_video.touch()
    
    duration_ms = 6000
    expected_bins = 12 # 6000ms / 500ms
    
    # We enforce that monolithic sosfiltfilt on the entire audio is NOT called,
    # as that causes numpy.core._exceptions.ArrayMemoryError (1.02 GiB) on 140+ min feature films.
    with patch("movie_intelligence.movie_scene_engine.sosfiltfilt", side_effect=AssertionError("Monolithic sosfiltfilt must not be called!")):
        result_wav, telemetry = engine.extract_audio_and_compute_telemetry(fake_video, duration_ms)
        
    assert result_wav == wav_path
    assert "rms_db" in telemetry
    assert "lfe_db" in telemetry
    assert "spectral_flux" in telemetry
    assert "vad_speech" in telemetry
    
    assert len(telemetry["rms_db"]) == expected_bins
    assert len(telemetry["lfe_db"]) == expected_bins
    assert len(telemetry["vad_speech"]) == expected_bins
    assert len(telemetry["spectral_flux"]) == expected_bins
    
    # Verification of acoustic properties:
    # Bins 0-3 (0-2s): LFE sub-bass should be high (>-20 dB), significantly higher than silence
    assert np.mean(telemetry["lfe_db"][0:4]) > -25.0
    # Bins 4-7 (2-4s): VAD speech should detect vocal formant tone
    assert np.mean(telemetry["vad_speech"][4:8]) > 0.5
    # Bins 8-11 (4-6s): Silence should be at noise floor (-60 dB)
    assert np.all(telemetry["rms_db"][8:12] <= -55.0)

def test_long_film_audio_telemetry_streaming(tmp_path):
    """
    Stress Test: Verify that telemetry calculation on a longer audio file executes
    without any memory issues and produces correctly dimensioned telemetry arrays.
    """
    engine = MovieSceneEngine(db_path=":memory:", work_dir=tmp_path)
    sr = 16000
    duration_sec = 30 # 30s = 60 bins
    audio = (0.1 * np.random.randn(duration_sec * sr)).astype(np.float32)
    
    fake_video = tmp_path / "long_film.mp4"
    wav_path = tmp_path / "long_film_16k.wav"
    sf.write(str(wav_path), audio, sr)
    fake_video.touch()
    
    result_wav, telemetry = engine.extract_audio_and_compute_telemetry(fake_video, duration_sec * 1000)
    assert len(telemetry["rms_db"]) == 60
    assert np.all(np.isfinite(telemetry["rms_db"]))
    assert np.all(np.isfinite(telemetry["lfe_db"]))
    assert np.all(np.isfinite(telemetry["vad_speech"]))

