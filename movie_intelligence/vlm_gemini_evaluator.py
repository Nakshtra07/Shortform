"""
Movie Intelligence Engine — Tier 3A Gemini 2.5 Flash Evaluator & Boundary Refiner
Dependencies: pip install google-genai pydantic
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Literal, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field


GEMINI_SYSTEM_PROMPT = """You are an elite Hollywood Film Editor and Viral Short-Form Producer.
You are evaluating a candidate feature film scene (30s to 120s) for extraction into a vertical short-form video container (1080x1920) where the movie itself is presented in a centered 4:3 (1080x810) or 3:4 (1080x1440) viewport with blurred background wings.

You are given:
1. The candidate video clip (with native audio and burned-in `[MM:SS.d]` relative timestamps).
2. The ATOMIC SHOT BOUNDARY TABLE listing exact camera cut timestamps `[shot_index: start_sec -> end_sec]`.
3. The 2Hz MULTIMODAL TENSION & ACOUSTIC TELEMETRY (LFE sub-bass, score crescendos, and speech segments).

### MANDATORY EDITORIAL RULES:
1. THE 3-SECOND HOOK LAW (`refined_start_sec`):
   Viewers swipe immediately if a clip opens on dead air, slow establishing shots, or mundane small talk. Advance `refined_start_sec` to the exact `shot_start_sec` where an inciting action, visual anomaly, threat, or high-tension line of dialogue begins.

2. SELF-CONTAINED NARRATIVE ARC (HOOK -> ESCALATION -> PAYOFF):
   Judge whether a viewer who has NEVER seen this movie can understand the stakes of this scene within 5 seconds.
   - Apply a severe penalty (`exposition_penalty_multiplier` between 0.3 and 0.6) if the scene requires confusing external lore or unintroduced character names to make sense.
   - Reward scenes with universal human/physical stakes that build tension and deliver an unmistakable payoff (verbal mic-drop, twist reveal, emotional breakdown, or physical climax).

3. CLEAN PAYOFF RESOLUTION (`refined_end_sec`):
   - NEVER cut off a speaker mid-sentence.
   - Snap `refined_end_sec` to a clean `shot_end_sec` boundary 0.8s to 2.0s after the climax payoff beat resolves.
   - Ensure `refined_end_sec - refined_start_sec` is between 28.0 and 120.0 seconds.

4. VIEWPORT ASPECT SELECTION (`recommended_viewport_aspect`):
   - Select `"4:3"` (1080x810, wider horizontal view) for action sequences, ensemble blocking, car chases, or wide two-character confrontations.
   - Select `"3:4"` (1080x1440, taller portrait view) for intimate single-character monologues, tight emotional close-ups, or vertical action."""


class NarrativeArcTimestamps(BaseModel):
    hook_onset_sec: float = Field(..., description="Timestamp (seconds from clip start) of the opening hook.")
    escalation_turn_sec: float = Field(..., description="Timestamp where conflict or suspense actively escalates.")
    climax_peak_sec: float = Field(..., description="Timestamp of maximum dramatic or kinetic intensity.")
    payoff_end_sec: float = Field(..., description="Timestamp where the payoff resolves cleanly.")


class GeminiSceneEvaluation(BaseModel):
    """Strict structured output schema enforced by Gemini 2.5 Flash."""

    is_viral_worthy: bool = Field(
        ..., description="True only if the scene has a complete, gripping standalone arc."
    )
    scene_category: Literal[
        "DRAMATIC_CONFRONTATION",
        "KINETIC_ACTION_SEQUENCE",
        "SUSPENSE_THRILLER_ESCALATION",
        "EMOTIONAL_CLIMAX_REVEAL",
        "SHARP_COMEDIC_BEAT",
        "ICONIC_MONOLOGUE",
        "REJECT_LOW_IMPACT_OR_CONFUSING",
    ]
    recommended_viewport_aspect: Literal["4:3", "3:4"] = Field(
        ..., description="'4:3' (1080x810) for wide blocking/action/two-shots; '3:4' (1080x1440) for tight close-ups."
    )
    recommended_wing_style: Literal["BLUR_WINGS", "DARK_LETTERBOX"] = Field(
        ..., description="'BLUR_WINGS' for vibrant/kinetic scenes; 'DARK_LETTERBOX' for dark/noir/horror scenes."
    )

    # Exact Shot-Snapped Trim Boundaries
    refined_start_sec: float = Field(..., description="Trimmed start time in seconds, snapped to a shot boundary.")
    refined_end_sec: float = Field(..., description="Trimmed end time in seconds, snapped to a shot boundary.")
    start_shot_index: int = Field(..., description="Exact shot_index corresponding to refined_start_sec.")
    end_shot_index: int = Field(..., description="Exact shot_index corresponding to refined_end_sec.")
    arc_timestamps: NarrativeArcTimestamps

    # Calibrated Rubric Sub-Scores
    vlm_hook_score: float = Field(..., ge=0.0, le=100.0, description="0-100: Gripping power of the first 3.5 seconds.")
    standalone_clarity_score: float = Field(..., ge=0.0, le=40.0, description="0-40: Clarity to a cold viewer with zero lore.")
    payoff_satisfaction_score: float = Field(..., ge=0.0, le=35.0, description="0-35: Impact of the climax and ending beat.")
    rewatch_shareability_score: float = Field(..., ge=0.0, le=25.0, description="0-25: Quotability and visual memorability.")

    # Multipliers
    exposition_penalty_multiplier: float = Field(..., ge=0.2, le=1.0)
    cut_integrity_multiplier: float = Field(..., ge=0.2, le=1.0)

    # Typography Outputs for Top Wing & Social Post
    top_wing_hook_title: str = Field(
        ..., max_length=55,
        description="Punchy 4-8 word header displayed in the top wing above the 4:3 viewport."
    )
    social_post_caption: str = Field(..., max_length=180)
    editorial_rationale: str = Field(..., max_length=320)


class GeminiMovieEvaluator:
    """Client wrapper for evaluating candidate clips with Gemini 2.5 Flash."""

    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-2.5-flash"):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY must be provided or set in environment.")
        self.client = genai.Client(api_key=key)
        self.model_name = model_name

    def evaluate_candidate_clip(
        self,
        video_proxy_path: Path,
        clip_id: str,
        raw_duration_sec: float,
        source_aspect_ratio: float,
        shot_table_markdown: str,
        telemetry_summary_text: str,
    ) -> GeminiSceneEvaluation:
        """Uploads the 480p candidate clip to the Gemini File API and returns structured evaluation."""
        uploaded_file = self.client.files.upload(file=str(video_proxy_path))
        try:
            # Wait for video processing to become ACTIVE
            while uploaded_file.state.name == "PROCESSING":
                time.sleep(1.5)
                uploaded_file = self.client.files.get(name=uploaded_file.name)

            if uploaded_file.state.name != "ACTIVE":
                raise RuntimeError(f"Gemini video ingestion failed with state: {uploaded_file.state.name}")

            user_prompt = (
                f"### CANDIDATE CLIP ID: {clip_id}\n"
                f"- Raw Window Duration: {raw_duration_sec:.1f}s\n"
                f"- Source Widescreen Aspect Ratio: {source_aspect_ratio:.2f}:1\n\n"
                f"### ATOMIC SHOT BOUNDARIES (Snap `refined_start_sec` and `refined_end_sec` to these cuts):\n"
                f"{shot_table_markdown}\n\n"
                f"### 2Hz ACOUSTIC & TENSION TELEMETRY:\n"
                f"{telemetry_summary_text}\n"
            )

            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[uploaded_file, user_prompt],
                config=types.GenerateContentConfig(
                    system_instruction=GEMINI_SYSTEM_PROMPT,
                    temperature=0.15,
                    response_mime_type="application/json",
                    response_schema=GeminiSceneEvaluation,
                ),
            )
            return GeminiSceneEvaluation.model_validate_json(response.text)
        finally:
            # Always clean up remote file storage immediately after inference
            try:
                self.client.files.delete(name=uploaded_file.name)
            except Exception:
                pass
