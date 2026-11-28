"""
Tests for Movie Narrative Closure Verifier (Causal Promise & Lookahead Audit)
File: movie_intelligence/tests/test_narrative_closure_verifier.py
"""

import pytest
from pathlib import Path
from movie_intelligence.narrative_closure_verifier import (
    CausalPromiseAudit,
    NarrativeClosureEvaluation,
    NarrativeClosureVerifier,
)


def test_causal_promise_audit_schema():
    audit = CausalPromiseAudit(
        hook_promise_statement="Hawkeye gives Wanda an ultimatum to step outside and fight as an Avenger.",
        expected_fulfillment_condition="Wanda kicks open the door and unleashes hex blast on Ultron sentries.",
        is_fulfilled_at_proposed_end=False,
        fulfillment_found_in_lookahead=True,
        fulfillment_timestamp_sec=7420.5,
    )
    assert audit.is_fulfilled_at_proposed_end is False
    assert audit.fulfillment_found_in_lookahead is True
    assert audit.fulfillment_timestamp_sec == 7420.5


def test_narrative_closure_evaluation_schema():
    eval_res = NarrativeClosureEvaluation(
        closure_diagnosis="EXTENDED_TO_CAPTURE_PAYOFF",
        amputation_failure_mode="UNFULFILLED_SPEECH_OR_ULTIMATUM",
        causal_audit=CausalPromiseAudit(
            hook_promise_statement="Iron Man initiates Veronica armor deployment to contain rampant Hulk.",
            expected_fulfillment_condition="Total collapse of skyscraper building and Hulk knocked unconscious.",
            is_fulfilled_at_proposed_end=False,
            fulfillment_found_in_lookahead=True,
            fulfillment_timestamp_sec=3538.5,
        ),
        optimal_start_sec=3344.76,
        optimal_start_shot_index=420,
        optimal_end_sec=3539.37,
        optimal_end_shot_index=485,
        recommended_tail_hold_ms=1200,
        narrative_closure_score=95.5,
        conversational_vs_kinetic_balance=0.85,
        editorial_explanation="Extended +18.2s into lookahead buffer to capture building collapse KO.",
    )
    assert eval_res.closure_diagnosis == "EXTENDED_TO_CAPTURE_PAYOFF"
    assert eval_res.optimal_end_sec > eval_res.optimal_start_sec
    assert eval_res.recommended_tail_hold_ms == 1200
    assert eval_res.narrative_closure_score > 90.0


def test_algorithmic_fallback_closure_verifier(tmp_path):
    # Initialize without API key to trigger algorithmic fallback
    verifier = NarrativeClosureVerifier(api_key=None)
    
    # Run audit on a mock video/boundary
    fake_video = tmp_path / "mock_vid.mp4"
    result = verifier.audit_and_refine_boundary(
        video_path=fake_video,
        clip_start_s=100.0,
        proposed_end_s=145.0,
        start_shot_idx=10,
        end_shot_idx=25,
        lookahead_sec=25.0,
        work_dir=tmp_path,
    )
    
    assert isinstance(result, NarrativeClosureEvaluation)
    assert result.optimal_start_sec == 100.0
    assert result.optimal_end_sec == 145.0
    assert result.optimal_start_shot_index == 10
    assert result.optimal_end_shot_index == 25
    assert result.narrative_closure_score >= 80.0
    assert result.recommended_tail_hold_ms >= 500
