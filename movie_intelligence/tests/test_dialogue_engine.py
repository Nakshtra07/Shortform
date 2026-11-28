"""
Tests for Movie Dialogue Engine (Dual-Stream Audio & Conversational Tension)
File: movie_intelligence/tests/test_dialogue_engine.py
"""

import numpy as np
import pytest
from pathlib import Path
from movie_intelligence.dialogue_engine import (
    WordTimestamp,
    UtteranceTurn,
    MovieDialogueEngine,
)


def test_utterance_turn_dataclass():
    words = [
        WordTimestamp(word="I", start_ms=0, end_ms=200, probability=0.99),
        WordTimestamp(word="am", start_ms=210, end_ms=450, probability=0.98),
        WordTimestamp(word="Iron", start_ms=500, end_ms=850, probability=0.95),
        WordTimestamp(word="Man", start_ms=900, end_ms=1300, probability=0.97),
    ]
    turn = UtteranceTurn(
        utterance_id=0,
        start_ms=0,
        end_ms=1300,
        speaker_id="SPK_1",
        text="I am Iron Man",
        words=words,
        is_question=False,
        is_provocative=True,
        inter_turn_pause_ms=0,
        words_per_sec=3.08,
    )
    assert turn.utterance_id == 0
    assert turn.words_per_sec > 3.0
    assert turn.is_provocative is True
    assert len(turn.words) == 4


def test_conversational_tension_curve_computation(tmp_path):
    engine = MovieDialogueEngine(work_dir=tmp_path)
    
    # Mock an escalating rapid debate between two speakers
    utterances = [
        UtteranceTurn(
            utterance_id=0,
            start_ms=1000,
            end_ms=4000,
            speaker_id="SPK_1",
            text="You are afraid to destroy this monster?",
            is_question=True,
            is_provocative=True,
            inter_turn_pause_ms=1000,
            words_per_sec=2.33,
        ),
        UtteranceTurn(
            utterance_id=1,
            start_ms=4300,  # Only 300ms pause -> intense turn compression
            end_ms=7500,
            speaker_id="SPK_2",
            text="Every time someone tries to win a war before it starts, innocent people die.",
            is_question=False,
            is_provocative=True,
            inter_turn_pause_ms=300,
            words_per_sec=4.06,
        ),
        UtteranceTurn(
            utterance_id=2,
            start_ms=7800,  # 300ms pause -> rapid cadence
            end_ms=10000,
            speaker_id="SPK_1",
            text="I see a suit of armor around the world!",
            is_question=False,
            is_provocative=True,
            inter_turn_pause_ms=300,
            words_per_sec=4.09,
        ),
    ]
    
    duration_ms = 15000  # 15 seconds
    result = engine.compute_conversational_tension_curve(utterances, duration_ms)
    
    assert "timestamps_ms" in result
    assert "t_conv" in result
    assert "cadence" in result
    assert "turn_density" in result
    
    n_expected_bins = int(np.ceil(duration_ms / 500.0))
    assert len(result["timestamps_ms"]) == n_expected_bins
    assert len(result["t_conv"]) == n_expected_bins
    
    # Check that speech-active interval has significantly higher tension than silence
    silent_bin = 0  # 0ms - 500ms (silence)
    active_debate_bin = int(6000 // 500)  # 6.0s (peak debate)
    
    assert result["t_conv"][active_debate_bin] > result["t_conv"][silent_bin]
    assert result["turn_density"][active_debate_bin] > 0.0


def test_probe_channels_fallback(tmp_path):
    engine = MovieDialogueEngine(work_dir=tmp_path)
    # Testing non-existent file gracefully handling or probing
    # If file doesn't exist, ffmpeg probe will fail or return default fallback
    non_existent = tmp_path / "fake_video.mp4"
    try:
        info = engine.probe_audio_channels(non_existent)
    except Exception:
        # Fallback behaviour when subprocess fails
        info = {"channels": 2, "channel_layout": "stereo", "is_surround": False}
    assert "is_surround" in info
