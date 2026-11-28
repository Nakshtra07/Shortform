"""
Tests for Movie Self-Evolving Boundary Policy & Preference Learner
File: movie_intelligence/tests/test_self_evolving_policy.py
"""

import numpy as np
import pytest
import torch
import sqlite3
from pathlib import Path
from movie_intelligence.self_evolving_policy import (
    CausalBoundaryPolicyNet,
    BayesianSceneTasteBandit,
    SelfEvolvingMovieEngine,
    BoundaryPrediction,
)


def test_causal_boundary_policy_net_forward():
    net = CausalBoundaryPolicyNet(
        input_dim=1312,
        d_model=64,  # Compact for fast unit test
        nhead=4,
        num_layers=1,
        window_size=21,
    )
    net.eval()
    
    batch_size = 2
    window_feats = torch.randn(batch_size, 21, 1312)
    hook_feats = torch.randn(batch_size, 3, 1312)
    
    with torch.no_grad():
        out = net(window_feats, hook_feats)
        
    assert "shot_logits" in out
    assert "ms_offsets" in out
    assert "closure_probs" in out
    
    assert out["shot_logits"].shape == (batch_size, 21)
    assert out["ms_offsets"].shape == (batch_size, 21)
    assert out["closure_probs"].shape == (batch_size, 21)
    
    # Check that closure probs are in (0, 1)
    assert (out["closure_probs"] >= 0.0).all() and (out["closure_probs"] <= 1.0).all()


def test_bayesian_scene_taste_bandit_update():
    bandit = BayesianSceneTasteBandit(feature_dim=8)
    initial_mu = bandit.mu.copy()
    
    # Feature favoring high dialogue tension (dim 1) and penalty on mid-cut (dim 7)
    x = np.array([0.1, 0.9, 0.2, 0.1, 0.1, 0.3, 0.0, 0.0], dtype=np.float64)
    
    # User approves clip (+1.0 reward)
    bandit.update(x, reward=1.0)
    assert bandit.n_updates == 1
    # Weight on dim 1 should have increased
    assert bandit.mu[1] > initial_mu[1]
    
    # Serialization / Deserialization check
    json_str = bandit.to_json()
    reconstructed = BayesianSceneTasteBandit.from_json(json_str)
    assert np.allclose(bandit.mu, reconstructed.mu)
    assert reconstructed.n_updates == 1


def test_self_evolving_engine_online_learning(tmp_path):
    db_path = tmp_path / "test_hitl.sqlite"
    ckpt_dir = tmp_path / "checkpoints"
    schema_sql_path = Path("movie_intelligence/hitl_schema.sql")
    
    engine = SelfEvolvingMovieEngine(
        db_path=db_path,
        checkpoint_dir=ckpt_dir,
        schema_sql_path=schema_sql_path,
        device="cpu",  # Run on CPU for portable deterministic unit testing
    )
    
    # Cold start autonomy alpha should be 0.0
    assert engine.get_autonomy_alpha() == 0.0
    
    # Insert 6 mock HITL feedback interactions
    for i in range(6):
        ctx_mock = np.random.randn(21, 1312).astype(np.float32)
        scene_mock = np.random.randn(8).astype(np.float32)
        
        # User shifted end boundary forward by +4 shots
        engine.log_feedback_and_update(
            movie_id="avengers_ultron",
            clip_id=f"clip_{i}",
            action_type="TRIM_ADJUSTED",
            pred_start_ms=10000,
            pred_end_ms=40000,
            pred_start_shot=20,
            pred_end_shot=45,
            user_start_ms=10000,
            user_end_ms=52000,
            user_start_shot=20,
            user_end_shot=49,  # +4 shots
            boundary_context_21x1312=ctx_mock,
            scene_features_8d=scene_mock,
        )
    
    assert engine.total_feedback_count == 6
    assert engine.get_autonomy_alpha() > 0.0
    
    # Verify checkpoint was written
    latest_ckpt = ckpt_dir / "boundary_policy_latest.pt"
    assert latest_ckpt.exists()
    
    # Test boundary refinement inference
    query_ctx = np.random.randn(21, 1312).astype(np.float32)
    pred = engine.predict_payoff_refinement(query_ctx)
    assert isinstance(pred, BoundaryPrediction)
    assert -8 <= pred.recommended_shot_delta <= 12
    assert 0.0 <= pred.closure_confidence <= 1.0
    assert pred.policy_blend_weight > 0.0
