"""Mini generador de curvas SVG sin dependencias externas."""

from pathlib import Path

COLORS = ("#ef233c", "#38bdf8")


def save_line_svg(series: dict[str, list[float]], title: str, path: Path) -> None:
    width, height = 820, 420
    left, top, plot_w, plot_h = 75, 65, 690, 290
    values = [v for points in series.values() for v in points]
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    low, high = low - span * 0.08, high + span * 0.08
    span = high - low
    count = max(len(points) for points in series.values())
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif">',
        '<rect width="100%" height="100%" fill="#111111"/>',
        f'<text x="{left}" y="32" fill="#ffffff" font-size="19" font-weight="bold">{title}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#666"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#666"/>',
    ]
    for step in range(count):
        x = left + plot_w * step / max(count - 1, 1)
        parts.append(f'<text x="{x:.1f}" y="{top + plot_h + 24}" fill="#ccc" text-anchor="middle" font-size="12">Época {step + 1}</text>')
    for i in range(5):
        y = top + plot_h - plot_h * i / 4
        value = low + span * i / 4
        parts.append(f'<text x="{left - 10}" y="{y + 4:.1f}" fill="#ccc" text-anchor="end" font-size="11">{value:.3f}</text>')
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#222"/>')
    for index, (label, points) in enumerate(series.items()):
        color = COLORS[index % len(COLORS)]
        coords = []
        for step, value in enumerate(points):
            x = left + plot_w * step / max(count - 1, 1)
            y = top + plot_h - (value - low) / span * plot_h
            coords.append(f"{x:.1f},{y:.1f}")
        parts.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        parts.append(f'<rect x="{left + index * 190}" y="{height - 28}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{left + 18 + index * 190}" y="{height - 17}" fill="#eee" font-size="12">{label}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
