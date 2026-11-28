import pytest
import numpy as np
from pathlib import Path

# Will import from viewport_composer once created
from movie_intelligence.viewport_composer import (
    ViewportGeometry,
    DampedViewportCameraSolver,
    generate_ffmpeg_sendcmd_and_filtergraph,
)

def test_viewport_geometry_4_3():
    geom = ViewportGeometry.compute(
        aspect_mode="4:3",
        src_width=3840,
        src_active_y1=277,
        src_active_y2=1883,
    )
    assert geom.aspect_mode == "4:3"
    assert geom.canvas_w == 1080
    assert geom.canvas_h == 1920
    assert geom.vp_w == 1080
    assert geom.vp_h == 810
    assert geom.vp_y_offset == 555
    assert geom.top_wing_h == 555
    assert geom.bottom_wing_y == 1365
    assert geom.src_crop_h == 1606
    # 1606 * (4/3) = 2141.33 -> even = 2140 or 2141
    assert geom.src_crop_w in (2140, 2141)
    assert geom.max_pan_travel_px == 3840 - geom.src_crop_w

def test_viewport_geometry_3_4():
    geom = ViewportGeometry.compute(
        aspect_mode="3:4",
        src_width=3840,
        src_active_y1=277,
        src_active_y2=1883,
    )
    assert geom.aspect_mode == "3:4"
    assert geom.vp_w == 1080
    assert geom.vp_h == 1440
    assert geom.vp_y_offset == 240
    assert geom.top_wing_h == 240
    assert geom.bottom_wing_y == 1680
    assert geom.src_crop_h == 1606
    # 1606 * (3/4) = 1204.5 -> even = 1204
    assert geom.src_crop_w in (1204, 1205)

def test_camera_solver_static_lock():
    geom = ViewportGeometry.compute(
        aspect_mode="4:3",
        src_width=3840,
        src_active_y1=277,
        src_active_y2=1883,
    )
    solver = DampedViewportCameraSolver(deadband_ratio=0.14)
    # Focal center steady at middle with minor noise
    n_frames = 48
    focal_cx = np.full(n_frames, 1920.0) + np.random.uniform(-10, 10, n_frames)
    conf = np.ones(n_frames, dtype=np.float32)
    
    crop_x, is_static = solver.solve_shot_crop_x(focal_cx, conf, geom, fps=24.0)
    assert is_static is True
    assert len(crop_x) == n_frames
    assert np.ptp(crop_x) == 0.0
    assert 0 <= crop_x[0] <= geom.max_pan_travel_px

def test_camera_solver_gentle_pan():
    geom = ViewportGeometry.compute(
        aspect_mode="4:3",
        src_width=3840,
        src_active_y1=277,
        src_active_y2=1883,
    )
    solver = DampedViewportCameraSolver(deadband_ratio=0.10)
    n_frames = 96
    # Focal center moves from left (1200) to right (2600)
    focal_cx = np.linspace(1200.0, 2600.0, n_frames)
    conf = np.ones(n_frames, dtype=np.float32)
    
    crop_x, is_static = solver.solve_shot_crop_x(focal_cx, conf, geom, fps=24.0)
    assert len(crop_x) == n_frames
    assert np.all(crop_x >= 0.0)
    assert np.all(crop_x <= geom.max_pan_travel_px)

def test_ffmpeg_filtergraph_and_sendcmd_generation(tmp_path):
    geom = ViewportGeometry.compute(
        aspect_mode="4:3",
        src_width=3840,
        src_active_y1=277,
        src_active_y2=1883,
    )
    sendcmd_file = tmp_path / "test_sendcmd.txt"
    per_shot_crop_x = [
        (0, 48, np.full(48, 850.0, dtype=np.float32)),
        (48, 96, np.full(48, 920.0, dtype=np.float32)),
    ]
    
    filter_complex, cmd = generate_ffmpeg_sendcmd_and_filtergraph(
        clip_start_sec=10.0,
        clip_duration_sec=4.0,
        fps=24.0,
        geom=geom,
        per_shot_crop_x=per_shot_crop_x,
        sendcmd_output_path=sendcmd_file,
        movie_title_header="OPPENHEIMER (2023)",
        wing_style="BLUR_WINGS",
    )
    
    assert sendcmd_file.exists()
    sendcmd_content = sendcmd_file.read_text(encoding="utf-8")
    assert "crop@fg_crop x 850" in sendcmd_content
    assert "crop@fg_crop x 920" in sendcmd_content
    
    assert "[bg_canvas]" in filter_complex
    assert "[fg_viewport]" in filter_complex
    assert "setsar=1" in filter_complex
    assert "OPPENHEIMER" in filter_complex
    assert "ffmpeg" in cmd[0]
    assert "-aspect" in cmd
    aspect_idx = cmd.index("-aspect")
    assert cmd[aspect_idx + 1] == "9:16"
