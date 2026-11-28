import pytest
from movie_intelligence.dialogue_engine import UtteranceTurn, WordTimestamp
from movie_intelligence.universal_guardian import UniversalSemanticGrounder


def test_high_motion_combat_with_dialogue_is_visceral_action():
    """High-kinetic combat sequences featuring battle one-liners must be classified as Visceral Action."""
    u1 = UtteranceTurn(
        utterance_id=1,
        start_ms=5000,
        end_ms=8000,
        speaker_id="SPK_1",
        text="There is one other person you pissed off",
        words=[WordTimestamp(word="There", start_ms=5000, end_ms=5500, probability=0.99)],
    )
    u2 = UtteranceTurn(
        utterance_id=2,
        start_ms=25000,
        end_ms=28000,
        speaker_id="SPK_1",
        text="Swing up park, I am gonna lay him out for you",
        words=[WordTimestamp(word="Swing", start_ms=25000, end_ms=25500, probability=0.99)],
    )

    # Combat scene: high motion (mean_motion = 5.2 >= 3.8)
    meta = UniversalSemanticGrounder.extract_grounded_metadata(
        start_s=0.0,
        end_s=60.0,
        utterances=[u1, u2],
        mean_motion=5.2,
    )

    assert meta.category == "Visceral Action", f"Expected 'Visceral Action', got '{meta.category}'"
    assert "combat" in meta.description.lower() or "action" in meta.description.lower()


def test_low_motion_dialogue_is_conversational():
    """Static or low-motion dialogue turns must be classified as Conversational."""
    u1 = UtteranceTurn(
        utterance_id=1,
        start_ms=2000,
        end_ms=6000,
        speaker_id="SPK_1",
        text="I recognize the council has made a decision",
        words=[WordTimestamp(word="council", start_ms=2000, end_ms=3000, probability=0.99)],
    )
    u2 = UtteranceTurn(
        utterance_id=2,
        start_ms=8000,
        end_ms=12000,
        speaker_id="SPK_2",
        text="All of you beneath me, I am a god",
        words=[WordTimestamp(word="beneath", start_ms=8000, end_ms=9000, probability=0.99)],
    )

    # Static dialogue confrontation: low motion (mean_motion = 1.4 < 3.0)
    meta = UniversalSemanticGrounder.extract_grounded_metadata(
        start_s=0.0,
        end_s=45.0,
        utterances=[u1, u2],
        mean_motion=1.4,
    )

    assert meta.category == "Conversational", f"Expected 'Conversational', got '{meta.category}'"
    assert "Conversational" in meta.description or "dialogue" in meta.description.lower()
