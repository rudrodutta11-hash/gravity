"""Dependency-light PNG charts for validation reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def histogram(
    values: np.ndarray,
    output_path: str | Path,
    title: str,
    x_label: str,
    *,
    bins: int = 30,
    color: str = "#58d68d",
) -> None:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return
    low, high = float(finite.min()), float(finite.max())
    if low == high:
        low -= 0.5
        high += 0.5
    counts, edges = np.histogram(finite, bins=bins, range=(low, high))
    width, height = 1200, 720
    image = Image.new("RGB", (width, height), "#111714")
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = 95, 105, 1145, 610
    draw.line([(left, top), (left, bottom), (right, bottom)], fill="#cbd7d1", width=3)
    max_count = max(1, int(counts.max()))
    bar_width = (right - left) / bins
    for index, count in enumerate(counts):
        x0 = left + index * bar_width + 1
        x1 = left + (index + 1) * bar_width - 1
        y0 = bottom - (bottom - top) * count / max_count
        draw.rectangle([x0, y0, x1, bottom], fill=color)
    title_font = _font(34, bold=True)
    body = _font(20)
    small = _font(17)
    draw.text((left, 34), title, fill="#f4f7f5", font=title_font)
    draw.text((left, 642), x_label, fill="#cbd7d1", font=body)
    for fraction in np.linspace(0, 1, 6):
        x = left + fraction * (right - left)
        value = low + fraction * (high - low)
        draw.line([(x, bottom), (x, bottom + 8)], fill="#cbd7d1", width=2)
        draw.text((x - 22, bottom + 12), f"{value:.2f}", fill="#aebdb6", font=small)
    for fraction in np.linspace(0, 1, 5):
        y = bottom - fraction * (bottom - top)
        value = int(round(fraction * max_count))
        draw.line([(left - 8, y), (left, y)], fill="#cbd7d1", width=2)
        draw.text((28, y - 10), str(value), fill="#aebdb6", font=small)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


def horizontal_bars(
    labels: list[str],
    values: list[float],
    output_path: str | Path,
    title: str,
    x_label: str,
    *,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> None:
    width = 1200
    height = max(560, 150 + 58 * len(labels))
    image = Image.new("RGB", (width, height), "#111714")
    draw = ImageDraw.Draw(image)
    title_font, body, small = _font(34, True), _font(20), _font(17)
    draw.text((50, 30), title, fill="#f4f7f5", font=title_font)
    left, right, top = 330, 1130, 110
    for index, (label, value) in enumerate(zip(labels, values)):
        y = top + index * 58
        draw.text((50, y), label, fill="#d8e1dc", font=body)
        draw.rectangle([left, y + 2, right, y + 30], fill="#26312c")
        fraction = np.clip((value - minimum) / max(maximum - minimum, 1e-9), 0.0, 1.0)
        draw.rectangle([left, y + 2, left + fraction * (right - left), y + 30], fill="#5bcf8b")
        draw.text((right - 60, y + 5), f"{value:.2f}", fill="#ffffff", font=small)
    draw.text((left, height - 52), x_label, fill="#9fb0a8", font=small)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
