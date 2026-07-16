"""Pillow-based pitch snapshots and short tracking animations for visual audit."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .data_loader import TrackingMatch
from .gravity import AnalysisResult


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["Arial Bold.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["Arial.ttf", "DejaVuSans.ttf"]
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str,
    width: int,
) -> None:
    draw.line([start, end], fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    length = max(8, width * 2.5)
    for offset in (-0.55, 0.55):
        tip = (
            end[0] - length * math.cos(angle + offset),
            end[1] - length * math.sin(angle + offset),
        )
        draw.line([end, tip], fill=color, width=width)


def _player_name(metadata: pd.DataFrame, player_id: str) -> str:
    rows = metadata.loc[metadata["player_id"].astype(str) == str(player_id)]
    if rows.empty:
        return str(player_id)
    row = rows.iloc[0]
    return str(row.get("short_name") or row.get("player_name") or player_id)


def render_pitch_frame(
    result: AnalysisResult,
    match: TrackingMatch,
    metadata: pd.DataFrame,
    period: int,
    frame: int,
    *,
    category: str,
    phase_type: str = "phase label unavailable",
    output_path: str | Path | None = None,
    size: tuple[int, int] = (1600, 1000),
) -> Image.Image:
    """Render every requested audit layer for one model frame."""

    frame_rows = result.frames.loc[
        (result.frames["period"] == period) & (result.frames["frame"] == frame)
    ]
    if frame_rows.empty:
        raise ValueError(f"frame {period}:{frame} is not in the player's tracked interval")
    metric = frame_rows.iloc[0]
    details = result.defenders.loc[
        (result.defenders["period"] == period) & (result.defenders["frame"] == frame)
    ].copy()
    attack = match.team_data(result.team)
    defending_team = "away" if result.team == "home" else "home"
    defense = match.team_data(defending_team)
    key_mask_a = (attack["period"] == period) & (attack["frame"] == frame)
    key_mask_d = (defense["period"] == period) & (defense["frame"] == frame)
    attack_row = attack.loc[key_mask_a].iloc[0]
    defense_row = defense.loc[key_mask_d].iloc[0]

    width, height = size
    scale = width / 1600.0
    pitch_left = int(42 * scale)
    pitch_top = int(145 * scale)
    pitch_width = int(1180 * scale)
    pitch_height = int(pitch_width * match.pitch_width_m / match.pitch_length_m)
    pitch_bottom = pitch_top + pitch_height
    side_left = pitch_left + pitch_width + int(28 * scale)
    image = Image.new("RGB", size, "#101614")
    draw = ImageDraw.Draw(image)

    def xy(x: float, y: float) -> tuple[float, float]:
        return (
            pitch_left + pitch_width * x / match.pitch_length_m,
            pitch_bottom - pitch_height * y / match.pitch_width_m,
        )

    line_w = max(2, int(3 * scale))
    draw.rounded_rectangle(
        [pitch_left, pitch_top, pitch_left + pitch_width, pitch_bottom],
        radius=max(4, int(7 * scale)),
        fill="#1f7447",
        outline="#e9f1eb",
        width=line_w,
    )
    half_x = xy(match.pitch_length_m / 2.0, 0)[0]
    draw.line([(half_x, pitch_top), (half_x, pitch_bottom)], fill="#d9e8dc", width=line_w)
    center = xy(match.pitch_length_m / 2.0, match.pitch_width_m / 2.0)
    radius_px = pitch_width * 9.15 / match.pitch_length_m
    draw.ellipse(
        [center[0] - radius_px, center[1] - radius_px, center[0] + radius_px, center[1] + radius_px],
        outline="#d9e8dc",
        width=line_w,
    )
    draw.ellipse([center[0] - 3, center[1] - 3, center[0] + 3, center[1] + 3], fill="#d9e8dc")
    for goal_x, direction in ((0.0, 1), (match.pitch_length_m, -1)):
        box_near = goal_x + direction * 16.5
        x1, y1 = xy(goal_x, match.pitch_width_m / 2.0 - 20.16)
        x2, y2 = xy(box_near, match.pitch_width_m / 2.0 + 20.16)
        draw.rectangle([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)], outline="#d9e8dc", width=line_w)
        small_near = goal_x + direction * 5.5
        x1, y1 = xy(goal_x, match.pitch_width_m / 2.0 - 9.16)
        x2, y2 = xy(small_near, match.pitch_width_m / 2.0 + 9.16)
        draw.rectangle([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)], outline="#d9e8dc", width=line_w)

    title_font = _font(max(22, int(34 * scale)), bold=True)
    body_font = _font(max(14, int(20 * scale)))
    small_font = _font(max(11, int(15 * scale)))
    draw.text((pitch_left, int(28 * scale)), f"{_player_name(metadata, result.player)} — {category}", fill="#f5f7f5", font=title_font)
    draw.text(
        (pitch_left, int(78 * scale)),
        f"P{period}  {float(metric['time_s'])/60:.2f} min  •  frame {frame}  •  {phase_type}",
        fill="#b9c9c0",
        font=body_font,
    )

    selected_x, selected_y = float(metric["attacker_x"]), float(metric["attacker_y"])
    selected_px = xy(selected_x, selected_y)
    for radius_m, color in ((12, "#6ec8ff"), (8, "#8dd6ff"), (5, "#b9e6ff"), (3, "#e2f6ff")):
        r = pitch_width * radius_m / match.pitch_length_m
        draw.ellipse(
            [selected_px[0] - r, selected_px[1] - r, selected_px[0] + r, selected_px[1] + r],
            outline=color,
            width=max(1, int(2 * scale)),
        )

    marker_r = max(7, int(11 * scale))
    for teammate in match.players(result.team):
        x_value, y_value = attack_row.get(f"{teammate}_x"), attack_row.get(f"{teammate}_y")
        if not np.isfinite(x_value) or not np.isfinite(y_value):
            continue
        point = xy(float(x_value), float(y_value))
        detected = attack_row.get(f"{teammate}_is_detected") is True or attack_row.get(f"{teammate}_is_detected") == 1
        fill = "#f6bd3b" if teammate == result.player else "#4aa6ff"
        draw.ellipse([point[0]-marker_r, point[1]-marker_r, point[0]+marker_r, point[1]+marker_r], fill=fill if detected else None, outline="#ffffff", width=max(2, int(2*scale)))
        if not detected:
            draw.line([point[0]-marker_r, point[1]-marker_r, point[0]+marker_r, point[1]+marker_r], fill="#ffffff", width=2)
            draw.line([point[0]-marker_r, point[1]+marker_r, point[0]+marker_r, point[1]-marker_r], fill="#ffffff", width=2)

    for detail in details.itertuples():
        if not np.isfinite(detail.defender_x) or not np.isfinite(detail.defender_y):
            continue
        point = xy(float(detail.defender_x), float(detail.defender_y))
        committed = bool(detail.defender_committed)
        detected = bool(detail.defender_is_detected) if pd.notna(detail.defender_is_detected) else False
        fill = "#ff4d5a" if committed else "#f6f7f6"
        outline = "#ffdc73" if committed else "#1b2530"
        draw.ellipse([point[0]-marker_r, point[1]-marker_r, point[0]+marker_r, point[1]+marker_r], fill=fill if detected else None, outline=outline, width=max(2, int(3*scale)))
        if not detected:
            draw.line([point[0]-marker_r, point[1]-marker_r, point[0]+marker_r, point[1]+marker_r], fill="#ffdc73", width=2)
            draw.line([point[0]-marker_r, point[1]+marker_r, point[0]+marker_r, point[1]-marker_r], fill="#ffdc73", width=2)
        if np.isfinite(detail.defender_vx) and np.isfinite(detail.defender_vy):
            end = xy(float(detail.defender_x + 1.5 * detail.defender_vx), float(detail.defender_y + 1.5 * detail.defender_vy))
            _arrow(draw, point, end, "#ffdc73" if committed else "#b7c0bb", max(2, int(3*scale)))
        draw.text((point[0]+marker_r+2, point[1]-marker_r), _player_name(metadata, str(detail.defender)), fill="#ffffff", font=small_font)

    if np.isfinite(metric["ball_x"]) and np.isfinite(metric["ball_y"]):
        ball = xy(float(metric["ball_x"]), float(metric["ball_y"]))
        br = max(5, int(7 * scale))
        draw.ellipse([ball[0]-br, ball[1]-br, ball[0]+br, ball[1]+br], fill="#ffffff", outline="#111111", width=2)
        if np.isfinite(metric["ball_vx_mps"]) and np.isfinite(metric["ball_vy_mps"]):
            end = xy(float(metric["ball_x"] + 0.65 * metric["ball_vx_mps"]), float(metric["ball_y"] + 0.65 * metric["ball_vy_mps"]))
            _arrow(draw, ball, end, "#ffffff", max(2, int(4*scale)))

    if np.isfinite(metric["defensive_centroid_x"]) and np.isfinite(metric["defensive_centroid_y"]):
        centroid = xy(float(metric["defensive_centroid_x"]), float(metric["defensive_centroid_y"]))
        cr = max(6, int(9 * scale))
        draw.polygon([(centroid[0], centroid[1]-cr), (centroid[0]+cr, centroid[1]), (centroid[0], centroid[1]+cr), (centroid[0]-cr, centroid[1])], fill="#c77dff", outline="#ffffff")
        if np.isfinite(metric["defensive_block_vx_mps"]) and np.isfinite(metric["defensive_block_vy_mps"]):
            end = xy(float(metric["defensive_centroid_x"] + 2.0 * metric["defensive_block_vx_mps"]), float(metric["defensive_centroid_y"] + 2.0 * metric["defensive_block_vy_mps"]))
            _arrow(draw, centroid, end, "#c77dff", max(2, int(4*scale)))

    raw = metric["raw_gravity"]
    expected = metric["expected_gravity"]
    above = metric["gravity_above_expectation"]
    eligible = bool(metric["is_gravity_eligible"] and metric["valid_frame"])
    score = "N/A" if not eligible else f"{float(raw):.3f}"
    expected_text = "N/A" if not eligible else f"{float(expected):.3f}"
    above_text = "N/A" if not eligible else f"{float(above):+.3f}"
    lines = [
        ("RAW GRAVITY", score, "#65e096"),
        ("EXPECTED", expected_text, "#80c7ff"),
        ("ABOVE EXPECTATION", above_text, "#ffce69"),
        ("STATE", str(metric["gravity_state"]), "#ffffff"),
        ("ELIGIBLE", "YES" if eligible else "NO", "#65e096" if eligible else "#ff717c"),
        ("REASON", str(metric["attacking_phase_exclusion_reason"]), "#d9dedb"),
        ("COMMITTED", str(int(metric["committed_defenders"])), "#ffffff"),
        ("CLOSING", str(int(metric["closing_defenders"])), "#ffffff"),
        ("CONFIDENCE", f"{float(metric['frame_data_confidence']):.2f}", "#ffffff"),
    ]
    y = pitch_top
    draw.rounded_rectangle([side_left-int(10*scale), y-int(12*scale), width-int(25*scale), min(height-int(28*scale), y+int(560*scale))], radius=int(10*scale), fill="#18211e", outline="#425149", width=2)
    for label, value, color in lines:
        draw.text((side_left, y), label, fill="#8fa29a", font=small_font)
        y += int(22 * scale)
        max_chars = 27 if width >= 1400 else 20
        wrapped = [value[i:i+max_chars] for i in range(0, len(value), max_chars)] or [""]
        for text_line in wrapped:
            draw.text((side_left, y), text_line.replace("_", " "), fill=color, font=body_font)
            y += int(27 * scale)
        y += int(13 * scale)
    legend_y = pitch_bottom + int(16 * scale)
    if legend_y < height - int(20 * scale):
        draw.text((pitch_left, legend_y), "● selected  ● teammate  ● defender  ● player-directed  ◇ defensive centroid  × extrapolated", fill="#c9d4cf", font=small_font)
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination)
    return image


def render_involvement_animation(
    result: AnalysisResult,
    match: TrackingMatch,
    metadata: pd.DataFrame,
    period: int,
    peak_time_s: float,
    output_path: str | Path,
    phase_lookup: Mapping[int, str] | None = None,
) -> None:
    """Create an approximately four-second, five-fps GIF around a peak."""

    candidates = result.frames.loc[
        (result.frames["period"] == period)
        & result.frames["time_s"].between(peak_time_s - 2.0, peak_time_s + 2.0)
    ].iloc[::2]
    images: list[Image.Image] = []
    for row in candidates.itertuples():
        phase = (phase_lookup or {}).get(int(row.frame), "phase label unavailable")
        images.append(
            render_pitch_frame(
                result,
                match,
                metadata,
                period,
                int(row.frame),
                category="top involvement sequence",
                phase_type=phase,
                size=(1200, 750),
            )
        )
    if not images:
        return
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        destination,
        save_all=True,
        append_images=images[1:],
        duration=200,
        loop=0,
        optimize=False,
    )
