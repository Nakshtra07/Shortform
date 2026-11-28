import pytest
from pydantic import ValidationError

from movie_intelligence.vlm_gemini_evaluator import (
    GeminiSceneEvaluation,
    NarrativeArcTimestamps,
    GEMINI_SYSTEM_PROMPT,
)

def test_vlm_prompt_contains_mandatory_rules():
    assert "THE 3-SECOND HOOK LAW" in GEMINI_SYSTEM_PROMPT
    assert "SELF-CONTAINED NARRATIVE ARC" in GEMINI_SYSTEM_PROMPT
    assert "CLEAN PAYOFF RESOLUTION" in GEMINI_SYSTEM_PROMPT
    assert "VIEWPORT ASPECT SELECTION" in GEMINI_SYSTEM_PROMPT
    assert "4:3" in GEMINI_SYSTEM_PROMPT
    assert "3:4" in GEMINI_SYSTEM_PROMPT

def test_vlm_evaluation_schema_valid():
    valid_data = {
        "is_viral_worthy": True,
        "scene_category": "DRAMATIC_CONFRONTATION",
        "recommended_viewport_aspect": "4:3",
        "recommended_wing_style": "BLUR_WINGS",
        "refined_start_sec": 12.5,
        "refined_end_sec": 65.0,
        "start_shot_index": 4,
        "end_shot_index": 18,
        "arc_timestamps": {
            "hook_onset_sec": 12.5,
            "escalation_turn_sec": 28.0,
            "climax_peak_sec": 58.2,
            "payoff_end_sec": 64.5,
        },
        "vlm_hook_score": 92.5,
        "standalone_clarity_score": 38.0,
        "payoff_satisfaction_score": 32.0,
        "rewatch_shareability_score": 24.0,
        "exposition_penalty_multiplier": 1.0,
        "cut_integrity_multiplier": 1.0,
        "top_wing_hook_title": "THE INTERROGATION BREAKDOWN",
        "social_post_caption": "He had no idea what was coming next...",
        "editorial_rationale": "High-tension dialogue with complete payoff and zero prior context needed.",
    }
    eval_obj = GeminiSceneEvaluation.model_validate(valid_data)
    assert eval_obj.is_viral_worthy is True
    assert eval_obj.recommended_viewport_aspect == "4:3"
    assert eval_obj.refined_end_sec - eval_obj.refined_start_sec == 52.5

def test_vlm_evaluation_schema_validation_error():
    invalid_data = {
        "is_viral_worthy": True,
        # Invalid category
        "scene_category": "INVALID_GENRE",
        "recommended_viewport_aspect": "16:9", # Invalid aspect
        "refined_start_sec": 12.5,
    }
    with pytest.raises(ValidationError):
        GeminiSceneEvaluation.model_validate(invalid_data)
