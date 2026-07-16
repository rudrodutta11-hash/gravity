"""Matplotlib visualisations for defensive attention."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Arc, Circle, Rectangle

from .gravity import AnalysisResult


plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "#111111",
        "axes.labelcolor": "#111111",
        "axes.edgecolor": "#333333",
        "xtick.color": "#111111",
        "ytick.color": "#111111",
    }
)


def _draw_pitch(ax: Axes, length: float, width: float) -> None:
    ax.add_patch(Rectangle((0, 0), length, width, fill=False, color="#3b3b3b"))
    ax.plot([length / 2, length / 2], [0, width], color="#3b3b3b", lw=1)
    ax.add_patch(Circle((length / 2, width / 2), 9.15, fill=False, color="#3b3b3b"))
    ax.add_patch(Circle((length / 2, width / 2), 0.25, color="#3b3b3b"))
    penalty_width = 40.32
    for x, direction in ((0, 1), (length, -1)):
        box_x = x if direction == 1 else x - 16.5
        six_x = x if direction == 1 else x - 5.5
        ax.add_patch(
            Rectangle(
                (box_x, (width - penalty_width) / 2),
                16.5,
                penalty_width,
                fill=False,
                color="#3b3b3b",
            )
        )
        ax.add_patch(
            Rectangle(
                (six_x, (width - 18.32) / 2),
                5.5,
                18.32,
                fill=False,
                color="#3b3b3b",
            )
        )
        spot_x = x + direction * 11
        ax.add_patch(Circle((spot_x, width / 2), 0.2, color="#3b3b3b"))
        arc_center = (spot_x, width / 2)
        theta1, theta2 = (-53, 53) if direction == 1 else (127, 233)
        ax.add_patch(
            Arc(arc_center, 18.3, 18.3, theta1=theta1, theta2=theta2, color="#3b3b3b")
        )
    ax.set_xlim(-1, length + 1)
    ax.set_ylim(-1, width + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_attention_over_time(result: AnalysisResult, path: Path) -> None:
    frames = result.frames
    included = frames["included"]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(
        frames["time_s"] / 60.0,
        frames["raw_gravity"].where(included),
        lw=1,
        color="#355070",
    )
    ax.scatter(
        frames.loc[included, "time_s"] / 60.0,
        frames.loc[included, "raw_gravity"],
        s=5,
        color="#e56b6f",
        label="Included frames",
    )
    ax.set(title=f"Raw Gravity — eligible attacks only — {result.player}", xlabel="Match time (min)", ylabel="Raw Gravity")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_gravity_over_time(result: AnalysisResult, path: Path) -> None:
    frames = result.frames
    time = frames["time_s"] / 60.0
    gravity = frames["raw_gravity"].where(frames["included"])
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(time, gravity, lw=1, color="#355070")
    ax.fill_between(time, gravity, 0, where=gravity >= 0, color="#2a9d8f", alpha=0.35)
    ax.axhline(0, color="#222222", lw=0.8)
    ax.set(title=f"Raw Football Gravity — eligible attacks only — {result.player}", xlabel="Match time (min)", ylabel="Raw Gravity")
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_actual_vs_expected(result: AnalysisResult, path: Path) -> None:
    frames = result.frames
    included = frames["included"]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(frames["time_s"] / 60.0, frames["raw_gravity"].where(included), label="Raw Gravity", color="#355070", lw=1.2)
    ax.plot(frames["time_s"] / 60.0, frames["expected_gravity"].where(included), label="Expected Gravity", color="#e56b6f", lw=1.2)
    ax.set(title="Raw vs Expected Gravity — eligible attacks only", xlabel="Match time (min)", ylabel="Gravity")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_attention_heatmap(
    result: AnalysisResult, path: Path, length: float, width: float
) -> None:
    frames = result.frames.loc[result.frames["included"]].dropna(
        subset=["attacker_x", "attacker_y", "raw_gravity"]
    )
    fig, ax = plt.subplots(figsize=(12, 8))
    _draw_pitch(ax, length, width)
    if not frames.empty:
        heat = ax.hist2d(
            frames["attacker_x"],
            frames["attacker_y"],
            bins=(30, 20),
            range=((0, length), (0, width)),
            weights=frames["raw_gravity"],
            cmap="magma",
            alpha=0.78,
            cmin=1e-12,
        )
        fig.colorbar(heat[3], ax=ax, shrink=0.72, label="Summed attention")
    ax.set_title(f"Attention-weighted locations — {result.player}")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_defender_distance(result: AnalysisResult, path: Path) -> None:
    frames = result.frames
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(
        frames["time_s"] / 60.0,
        frames["closest_defender_distance_m"].where(frames["included"]),
        color="#6d597a",
        lw=1,
    )
    ax.axhline(3, color="#e56b6f", ls="--", lw=0.8, label="3 m")
    ax.axhline(5, color="#eaac8b", ls="--", lw=0.8, label="5 m")
    ax.set(xlabel="Match time (min)", ylabel="Distance (m)", title="Closest defender distance — eligible attacks only")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_pitch_snapshot(
    result: AnalysisResult,
    path: Path,
    length: float,
    width: float,
    frame_number: int | None = None,
) -> None:
    candidates = result.frames.loc[result.frames["included"]]
    if candidates.empty:
        return
    selected = (
        candidates.nlargest(1, "raw_gravity").iloc[0]
        if frame_number is None
        else candidates.loc[candidates["frame"] == frame_number].iloc[0]
    )
    defenders = result.defenders.loc[
        (result.defenders["period"] == selected["period"])
        & (result.defenders["frame"] == selected["frame"])
    ]
    fig, ax = plt.subplots(figsize=(12, 8))
    _draw_pitch(ax, length, width)
    ax.scatter(
        selected["attacker_x"],
        selected["attacker_y"],
        s=160,
        color="#e63946",
        edgecolor="white",
        zorder=5,
        label=result.player,
    )
    if np.isfinite(selected["ball_x"]) and np.isfinite(selected["ball_y"]):
        ax.scatter(selected["ball_x"], selected["ball_y"], s=35, color="black", zorder=6, label="Ball")
    valid = defenders.dropna(subset=["defender_x", "defender_y"])
    points = ax.scatter(
        valid["defender_x"],
        valid["defender_y"],
        c=valid["attention"],
        cmap="viridis",
        s=100,
        edgecolor="white",
        zorder=4,
        label="Defenders",
    )
    moving = valid.dropna(subset=["defender_vx", "defender_vy"])
    ax.quiver(
        moving["defender_x"],
        moving["defender_y"],
        moving["defender_vx"],
        moving["defender_vy"],
        angles="xy",
        scale_units="xy",
        scale=1,
        color="#222222",
        width=0.003,
        zorder=3,
    )
    if not valid.empty:
        fig.colorbar(points, ax=ax, shrink=0.72, label="Individual attention")
    ax.set_title(
        f"High-gravity snapshot — {selected['time_s']:.2f}s, "
        f"Raw {selected['raw_gravity']:.3f}, Expected {selected['expected_gravity']:.3f}, "
        f"Above Expectation {selected['gravity_above_expectation']:.3f}"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_gravity_above_expectation(result: AnalysisResult, path: Path) -> None:
    """Plot the signed diagnostic separately from non-negative Raw Gravity."""

    frames = result.frames
    time = frames["time_s"] / 60.0
    value = frames["gravity_above_expectation"].where(frames["included"])
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(time, value, lw=1, color="#355070")
    ax.fill_between(time, value, 0, where=value >= 0, color="#2a9d8f", alpha=0.35)
    ax.fill_between(time, value, 0, where=value < 0, color="#e76f51", alpha=0.30)
    ax.axhline(0, color="#222222", lw=0.8)
    ax.set(
        title=f"Gravity Above Expectation — secondary diagnostic — {result.player}",
        xlabel="Match time (min)",
        ylabel="Raw − Expected",
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def create_visualisations(
    result: AnalysisResult,
    output_directory: str | Path,
    pitch_length_m: float,
    pitch_width_m: float,
) -> list[Path]:
    """Create all required Phase 1 PNG plots."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    paths = [
        output / "raw_gravity_scatter.png",
        output / "raw_gravity_over_time.png",
        output / "raw_vs_expected_gravity.png",
        output / "raw_gravity_heatmap.png",
        output / "closest_defender_distance.png",
        output / "peak_raw_gravity_snapshot.png",
        output / "gravity_above_expectation.png",
    ]
    plot_attention_over_time(result, paths[0])
    plot_gravity_over_time(result, paths[1])
    plot_actual_vs_expected(result, paths[2])
    plot_attention_heatmap(result, paths[3], pitch_length_m, pitch_width_m)
    plot_defender_distance(result, paths[4])
    plot_pitch_snapshot(result, paths[5], pitch_length_m, pitch_width_m)
    plot_gravity_above_expectation(result, paths[6])
    return [path for path in paths if path.exists()]
