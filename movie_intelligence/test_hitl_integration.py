"""
Integration Test: Self-Evolving HITL Policy on SQLite
File: movie_intelligence/test_hitl_integration.py
"""

import sys
import sqlite3
from pathlib import Path
import numpy as np

# Ensure root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from movie_intelligence.self_evolving_policy import SelfEvolvingMovieEngine

def main():
    db_path = Path("movie_intelligence/movie_intel.sqlite")
    ckpt_dir = Path("movie_intelligence/checkpoints")
    schema_sql_path = Path("movie_intelligence/hitl_schema.sql")

    print("=================================================================")
    print("      HITL CONTINUOUS LEARNING & BOUNDARY POLICY TEST            ")
    print("=================================================================")

    # 1. Initialize DB tables from hitl_schema.sql
    with sqlite3.connect(db_path) as conn:
        conn.executescript(schema_sql_path.read_text(encoding="utf-8"))
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        print(f"Tables in database: {tables}")

    # 2. Instantiate SelfEvolvingMovieEngine
    engine = SelfEvolvingMovieEngine(
        db_path=db_path,
        checkpoint_dir=ckpt_dir,
        schema_sql_path=schema_sql_path,
        device="auto",
    )
    print(f"Engine device: {engine.device}")
    print(f"Initial feedback count: {engine.total_feedback_count}")
    print(f"Initial Autonomy Alpha: {engine.get_autonomy_alpha():.3f}")

    # 3. Simulate User Feedback on Avengers clips
    # Clip 1: User approved (Vision Awakening)
    print("\n[Simulating Feedback 1] Vision Awakening -> APPROVED_EXPORT")
    engine.log_feedback_and_update(
        movie_id="avengers_ultron",
        clip_id="avengers_clip1_vision_birth",
        action_type="APPROVED_EXPORT",
        pred_start_ms=5516930,
        pred_end_ms=5592090,
        pred_start_shot=1620,
        pred_end_shot=1658,
        boundary_context_21x1312=np.random.randn(21, 1312).astype(np.float32),
        scene_features_8d=np.array([0.25, 0.20, 0.15, 0.10, 0.10, 0.20, 0.0, 0.0], dtype=np.float32),
    )

    # Clip 2: User extended Hulkbuster end by +6 shots because building collapse was slightly cut
    print("[Simulating Feedback 2] Hulkbuster -> TRIM_ADJUSTED (+6 shots)")
    engine.log_feedback_and_update(
        movie_id="avengers_ultron",
        clip_id="avengers_clip2_hulkbuster_climax",
        action_type="TRIM_ADJUSTED",
        pred_start_ms=3344760,
        pred_end_ms=3520000,
        pred_start_shot=420,
        pred_end_shot=479,
        user_start_ms=3344760,
        user_end_ms=3539370,
        user_start_shot=420,
        user_end_shot=485,  # +6 shots
        boundary_context_21x1312=np.random.randn(21, 1312).astype(np.float32),
        scene_features_8d=np.array([0.35, 0.05, 0.25, 0.20, 0.05, 0.10, 0.0, 0.0], dtype=np.float32),
    )

    # Clip 3: User rejected a clip because it cut mid-combat
    print("[Simulating Feedback 3] Mid-fight candidate -> REJECTED_MID_CUT")
    engine.log_feedback_and_update(
        movie_id="avengers_ultron",
        clip_id="avengers_clip_candidate_midcut",
        action_type="REJECTED_MID_CUT",
        pred_start_ms=2000000,
        pred_end_ms=2050000,
        pred_start_shot=210,
        pred_end_shot=235,
        boundary_context_21x1312=np.random.randn(21, 1312).astype(np.float32),
        scene_features_8d=np.array([0.40, 0.00, 0.30, 0.20, 0.00, 0.10, -0.5, -0.5], dtype=np.float32),
    )

    # Clip 4: User approved Hawkeye Speech
    print("[Simulating Feedback 4] Hawkeye Speech -> APPROVED_EXPORT")
    engine.log_feedback_and_update(
        movie_id="avengers_ultron",
        clip_id="avengers_clip3_hawkeye_speech",
        action_type="APPROVED_EXPORT",
        pred_start_ms=6292900,
        pred_end_ms=6368700,
        pred_start_shot=1900,
        pred_end_shot=1939,
        boundary_context_21x1312=np.random.randn(21, 1312).astype(np.float32),
        scene_features_8d=np.array([0.05, 0.45, 0.15, 0.10, 0.10, 0.15, 0.0, 0.0], dtype=np.float32),
    )

    # Clip 5: User approved Wanda Hex Explosion
    print("[Simulating Feedback 5] Wanda Hex Explosion -> APPROVED_EXPORT")
    engine.log_feedback_and_update(
        movie_id="avengers_ultron",
        clip_id="avengers_clip4_wanda_hex_explosion",
        action_type="APPROVED_EXPORT",
        pred_start_ms=7248000,
        pred_end_ms=7328000,
        pred_start_shot=2180,
        pred_end_shot=2220,
        boundary_context_21x1312=np.random.randn(21, 1312).astype(np.float32),
        scene_features_8d=np.array([0.30, 0.15, 0.25, 0.20, 0.05, 0.05, 0.0, 0.0], dtype=np.float32),
    )

    # Clip 6: User extended Seoul Highway chase by +3 shots
    print("[Simulating Feedback 6] Seoul Highway Duel -> TRIM_ADJUSTED (+3 shots)")
    result = engine.log_feedback_and_update(
        movie_id="avengers_ultron",
        clip_id="avengers_clip5_seoul_highway_duel",
        action_type="TRIM_ADJUSTED",
        pred_start_ms=4750000,
        pred_end_ms=4815000,
        pred_start_shot=1400,
        pred_end_shot=1430,
        user_start_ms=4750000,
        user_end_ms=4825000,
        user_start_shot=1400,
        user_end_shot=1433,  # +3 shots
        boundary_context_21x1312=np.random.randn(21, 1312).astype(np.float32),
        scene_features_8d=np.array([0.35, 0.10, 0.20, 0.20, 0.05, 0.10, 0.0, 0.0], dtype=np.float32),
    )

    print("\n[Online DPO Training Result]")
    print(f"  Status: {result.get('status')}")
    print(f"  Total HITL Samples in Model: {result.get('total_samples')}")
    print(f"  Autonomy Alpha: {result.get('autonomy_alpha')}")
    print(f"  Final DPO + Huber Loss: {result.get('final_loss')}")
    print(f"  Checkpoint Saved: {result.get('checkpoint')}")

    # 4. Test Autonomous Refinement Prediction on a new candidate
    test_boundary_ctx = np.random.randn(21, 1312).astype(np.float32)
    pred = engine.predict_payoff_refinement(test_boundary_ctx)
    print("\n[Inference: Autonomous Payoff Boundary Prediction]")
    print(f"  Recommended Shot Delta: {pred.recommended_shot_delta:+d} shots")
    print(f"  Recommended ms Offset: {pred.recommended_ms_offset:+.1f} ms")
    print(f"  Closure Confidence: {pred.closure_confidence * 100:.1f}%")
    print(f"  Policy Blend Weight: {pred.policy_blend_weight}")

    # Check database rows
    with sqlite3.connect(db_path) as conn:
        n_events = conn.execute("SELECT count(*) FROM hitl_feedback_events").fetchone()[0]
        n_ckpts = conn.execute("SELECT count(*) FROM learned_policy_checkpoints").fetchone()[0]
        latest_bandit = conn.execute("SELECT bandit_state_json FROM learned_policy_checkpoints ORDER BY version_id DESC LIMIT 1").fetchone()
        print(f"\n[Database Persistence]")
        print(f"  Total logged feedback events: {n_events}")
        print(f"  Total policy checkpoints: {n_ckpts}")
        if latest_bandit:
            bandit_dict = eval(latest_bandit[0].replace("null", "None"))
            print(f"  Learned Bayesian Taste Weights (mu): {[round(w, 3) for w in bandit_dict['mu']]}")

    print("\n>> HITL INTEGRATION TEST COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
