"""
Movie Intelligence Engine — 4:3 & 3:4 Centered Viewport Solver & FFmpeg Filtergraph Builder
Dependencies: pip install numpy scipy cvxpy
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import cvxpy as cp
import numpy as np
from scipy.signal import savgol_filter


ViewportAspect = Literal["4:3", "3:4"]
WingStyle = Literal["BLUR_WINGS", "DARK_LETTERBOX"]


@dataclass(frozen=True)
class ViewportGeometry:
    """Exact pixel geometry mapping source widescreen coordinates to the 1080x1920 canvas."""
    aspect_mode: ViewportAspect
    canvas_w: int = 1080
    canvas_h: int = 1920
    vp_w: int = 1080
    vp_h: int = 810                    # 810 for 4:3, 1440 for 3:4
    vp_y_offset: int = 555             # 555 for 4:3, 240 for 3:4
    top_wing_h: int = 555
    bottom_wing_y: int = 1365
    # Source crop dimensions in active movie frame pixels
    src_w: int = 3840
    src_active_y1: int = 277
    src_active_y2: int = 1883
    src_crop_w: int = 2141
    src_crop_h: int = 1606
    max_pan_travel_px: int = 1699      # src_w - src_crop_w
    # Typography safe zones in 1080x1920 canvas
    title_y_center: int = 380
    caption_margin_v: int = 260

    @classmethod
    def compute(
        cls,
        aspect_mode: ViewportAspect,
        src_width: int,
        src_active_y1: int,
        src_active_y2: int,
    ) -> "ViewportGeometry":
        active_h = max(2, src_active_y2 - src_active_y1)
        # Ensure even pixel dimensions for YUV420p hardware chroma subsampling
        active_h = active_h - (active_h % 2)

        if aspect_mode == "4:3":
            vp_w, vp_h = 1080, 810
            ratio = 4.0 / 3.0
            vp_y_offset = (1920 - 810) // 2        # 555
            title_y = 395                          # Positioned cleanly above top viewport border
            caption_margin_v = 280                 # Positioned cleanly below bottom viewport border
        else:  # "3:4"
            vp_w, vp_h = 1080, 1440
            ratio = 3.0 / 4.0
            vp_y_offset = (1920 - 1440) // 2       # 240
            title_y = 140
            caption_margin_v = 110

        src_crop_w = int(round(active_h * ratio))
        src_crop_w = min(src_width, src_crop_w - (src_crop_w % 2))
        max_travel = max(0, src_width - src_crop_w)

        return cls(
            aspect_mode=aspect_mode,
            vp_w=vp_w,
            vp_h=vp_h,
            vp_y_offset=vp_y_offset,
            top_wing_h=vp_y_offset,
            bottom_wing_y=vp_y_offset + vp_h,
            src_w=src_width,
            src_active_y1=src_active_y1,
            src_active_y2=src_active_y1 + active_h,
            src_crop_w=src_crop_w,
            src_crop_h=active_h,
            max_pan_travel_px=max_travel,
            title_y_center=title_y,
            caption_margin_v=caption_margin_v,
        )


class DampedViewportCameraSolver:
    """
    Computes gentle, heavily-damped horizontal crop trajectories x_crop(t)
    for a 4:3 or 3:4 viewport inside a 2.39:1 / 16:9 widescreen frame.
    """

    def __init__(
        self,
        deadband_ratio: float = 0.14,         # +/- 14% of crop_width (28% central safe zone!)
        lambda_velocity_l1: float = 32.0,     # Strong L1 penalty -> tripod lock by default
        lambda_accel_l1: float = 140.0,       # Ultra-smooth constant velocity glides
        max_pan_speed_widths_per_sec: float = 0.22,  # Gentle max pan speed
    ):
        self.deadband_ratio = deadband_ratio
        self.lambda_v = lambda_velocity_l1
        self.lambda_a = lambda_accel_l1
        self.max_pan_speed_ratio = max_pan_speed_widths_per_sec

    def solve_shot_crop_x(
        self,
        focal_center_x: np.ndarray,
        confidence: np.ndarray,
        geom: ViewportGeometry,
        fps: float = 24.0,
    ) -> Tuple[np.ndarray, bool]:
        """
        Given raw horizontal subject/action center coordinates `focal_center_x` in [0, src_w],
        returns:
          - `top_left_crop_x`: Float32 array [N_frames] in [0, geom.max_pan_travel_px]
          - `is_static_lock`: True if the camera remains completely stationary across the shot.
        """
        n = len(focal_center_x)
        if geom.max_pan_travel_px <= 4 or n <= 4:
            mid_x = float(np.clip(np.median(focal_center_x) - geom.src_crop_w / 2.0, 0, geom.max_pan_travel_px))
            return np.full(n, mid_x, dtype=np.float32), True

        # Convert focal center X to desired top-left crop X in [0, max_pan_travel_px]
        desired_crop_x = np.clip(
            focal_center_x - (geom.src_crop_w / 2.0),
            0.0,
            float(geom.max_pan_travel_px),
        )

        # Fast check: If the 90th percentile deviation from median is inside our deadband,
        # lock the shot 100% static at the weighted median position.
        deadband_px = self.deadband_ratio * geom.src_crop_w
        weighted_median_x = float(np.median(desired_crop_x))
        if np.percentile(np.abs(desired_crop_x - weighted_median_x), 90) <= deadband_px:
            return np.full(n, round(weighted_median_x), dtype=np.float32), True

        # Solve Convex L1-Trend problem with deadband slack variable
        scale = float(geom.src_crop_w)
        r_norm = desired_crop_x / scale
        eps_norm = self.deadband_ratio
        w_norm = np.clip(confidence, 0.15, 1.0)
        max_x_norm = geom.max_pan_travel_px / scale
        v_max_norm = (self.max_pan_speed_ratio * geom.src_w / fps) / scale

        x = cp.Variable(n)
        u = cp.Variable(n, nonneg=True)
        d1 = x[1:] - x[:-1]
        d2 = x[2:] - 2 * x[1:-1] + x[:-2]

        objective = cp.Minimize(
            cp.sum(cp.multiply(w_norm, cp.square(u)))
            + self.lambda_v * cp.norm1(d1)
            + self.lambda_a * cp.norm1(d2)
        )
        constraints = [
            x >= 0.0,
            x <= max_x_norm,
            u >= (x - r_norm) - eps_norm,
            u >= -(x - r_norm) - eps_norm,
            cp.abs(d1) <= v_max_norm,
        ]

        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-4, tol_gap_rel=1e-4, verbose=False)
        except Exception:
            pass

        if x.value is None:
            win = min(n if n % 2 == 1 else n - 1, max(5, int(fps) // 2 * 2 + 1))
            solved_px = savgol_filter(desired_crop_x, window_length=win, polyorder=2)
        else:
            solved_px = np.array(x.value, dtype=np.float64) * scale

        # Apply 0.5-second Hanning ease-in/ease-out polish
        hanning_len = int(round(0.5 * fps)) | 1
        if n > hanning_len >= 5:
            kernel = np.hanning(hanning_len)
            kernel /= kernel.sum()
            pad = hanning_len // 2
            solved_px = np.convolve(np.pad(solved_px, (pad, pad), mode="edge"), kernel, mode="valid")

        solved_px = np.clip(solved_px, 0.0, float(geom.max_pan_travel_px)).astype(np.float32)
        is_static = bool(np.ptp(solved_px) < 3.0)
        if is_static:
            solved_px[:] = np.round(np.median(solved_px))

        return solved_px, is_static


def generate_ffmpeg_sendcmd_and_filtergraph(
    clip_start_sec: float,
    clip_duration_sec: float,
    fps: float,
    geom: ViewportGeometry,
    per_shot_crop_x: List[Tuple[int, int, np.ndarray]],  # List of (rel_start_frame, rel_end_frame, crop_x_array)
    sendcmd_output_path: Path,
    movie_title_header: Optional[str] = None,
    ass_subtitle_path: Optional[Path] = None,
    wing_style: WingStyle = "BLUR_WINGS",
    font_file_path: str = "C\\:/Windows/Fonts/arialbd.ttf",
) -> Tuple[str, List[str]]:
    """
    Writes the frame-accurate FFmpeg `sendcmd` trajectory file and returns:
      1. The complete `-filter_complex` string for 4:3 or 3:4 centered viewport rendering.
      2. The full FFmpeg CLI argument list utilizing NVDEC + h264_nvenc.
    """
    # 1. Write frame-accurate crop X coordinates to sendcmd file
    lines: List[str] = []
    for start_f, end_f, x_arr in per_shot_crop_x:
        for idx, x_val in enumerate(x_arr):
            frame_num = start_f + idx
            t_sec = frame_num / fps
            # Target the named crop filter `fg_crop` inside the filtergraph
            lines.append(f"{t_sec:.4f} [enter] crop@fg_crop x {int(round(float(x_val)))};")

    sendcmd_output_path.write_text("\n".join(lines), encoding="utf-8")
    escaped_cmd_path = str(sendcmd_output_path.resolve()).replace("\\", "/").replace(":", "\\:")

    # 2. Construct Background Canvas Branch (1080x1920)
    if wing_style == "BLUR_WINGS":
        # Crop active widescreen canvas -> Scale to 1080x1920 -> Heavy Gaussian Blur + Darken + Vignette
        bg_branch = (
            f"[0:v]crop=w={geom.src_w}:h={geom.src_crop_h}:x=0:y={geom.src_active_y1},"
            f"scale=1080:1920:flags=bilinear,"
            f"gblur=sigma=52:steps=3,"
            f"eq=brightness=-0.36:saturation=0.60:contrast=0.90,"
            f"vignette=angle=PI/4[bg_canvas]"
        )
    else:
        # Clean studio dark letterboxing (pure #0A0A0C matte canvas)
        bg_branch = f"color=c=0x0A0A0C:s=1080x1920:r={fps}:d={clip_duration_sec:.3f}[bg_canvas]"

    # 3. Construct Foreground 4:3 / 3:4 Damped Viewport Branch
    # Uses `sendcmd` to update `crop@fg_crop` horizontal coordinate `x` smoothly per frame
    fg_branch = (
        f"[0:v]sendcmd=f='{escaped_cmd_path}',"
        f"crop@fg_crop=w={geom.src_crop_w}:h={geom.src_crop_h}:x=0:y={geom.src_active_y1},"
        f"scale={geom.vp_w}:{geom.vp_h}:flags=lanczos,"
        f"unsharp=3:3:0.35:3:3:0.0,"
        # Add subtle 2px top and bottom specular border lines to frame the 4:3 or 3:4 viewport
        f"pad=w={geom.vp_w}:h={geom.vp_h + 4}:x=0:y=2:color=0xFFFFFF@0.18[fg_viewport]"
    )

    # 4. Overlay Foreground Viewport onto Centered Y_offset (No identifying movie title text burned in)
    # Force setsar=1:1 to guarantee exact 9:16 vertical DAR (1080x1920) and prevent source movie SAR distortion
    overlay_chain = f"[bg_canvas][fg_viewport]overlay=x=0:y={geom.vp_y_offset - 2}:shortest=1,setsar=1"

    if movie_title_header and movie_title_header.strip():
        escaped_title = movie_title_header.strip().replace("'", "\\'").replace(":", "\\:")
        overlay_chain += (
            f",drawtext=fontfile='{font_file_path}':text='{escaped_title}':"
            f"fontcolor=white:fontsize=42:x=(w-text_w)/2:y={geom.title_y_center}:"
            f"shadowcolor=black@0.85:shadowx=0:shadowy=4"
        )

    if ass_subtitle_path is not None and ass_subtitle_path.exists():
        escaped_ass = str(ass_subtitle_path.resolve()).replace("\\", "/").replace(":", "\\:")
        overlay_chain += f",subtitles='{escaped_ass}'[v_out]"
    else:
        overlay_chain += "[v_out]"

    filter_complex = f"{bg_branch};{fg_branch};{overlay_chain}"

    # 5. Complete NVENC Hardware Render Command
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-hwaccel", "cuda",
        "-ss", f"{clip_start_sec:.3f}",
        "-t", f"{clip_duration_sec:.3f}",
        "-i", "INPUT_MOVIE_PATH",
        "-filter_complex", filter_complex,
        "-map", "[v_out]",
        "-map", "0:a:0",
        "-c:v", "h264_nvenc",
        "-preset", "p5",
        "-tune", "hq",
        "-rc", "vbr",
        "-cq", "19",
        "-b:v", "12M",
        "-maxrate", "16M",
        "-pix_fmt", "yuv420p",
        "-aspect", "9:16",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ac", "2",
        "OUTPUT_CLIP_PATH",
    ]

    return filter_complex, ffmpeg_cmd
