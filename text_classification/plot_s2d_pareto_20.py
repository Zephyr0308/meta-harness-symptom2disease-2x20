"""Plot Pareto vs non-Pareto candidates from the first 20 S2D evolution rounds.

Inputs:
  logs/symptom_qwen8b_2x20/evolution_summary.jsonl
  logs/symptom_qwen8b_2x20/Symptom2Disease/<system>/qwen3-8b/val.json

Outputs:
  figures/s2d_pareto_20.csv
  figures/s2d_pareto_20.svg
  figures/s2d_pareto_20.png  (when Pillow is available)
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def is_pareto(row: dict[str, Any], rows: list[dict[str, Any]]) -> bool:
    acc = row["accuracy_pct"]
    ctx = row["ctx_chars"]
    for other in rows:
        if other is row:
            continue
        better_or_equal = other["accuracy_pct"] >= acc and other["ctx_chars"] <= ctx
        strictly_better = other["accuracy_pct"] > acc or other["ctx_chars"] < ctx
        if better_or_equal and strictly_better:
            return False
    return True


def load_points(logs_dir: Path, max_iteration: int) -> list[dict[str, Any]]:
    summary_path = logs_dir / "evolution_summary.jsonl"
    summary = [
        row
        for row in read_jsonl(summary_path)
        if int(row.get("iteration", 0)) <= max_iteration
    ]
    points: list[dict[str, Any]] = []
    for row in summary:
        system = row["system"]
        val_path = logs_dir / "Symptom2Disease" / system / "qwen3-8b" / "val.json"
        if not val_path.exists():
            raise FileNotFoundError(f"Missing validation result for {system}: {val_path}")
        val = json.loads(val_path.read_text(encoding="utf-8"))
        points.append(
            {
                "iteration": int(row["iteration"]),
                "system": system,
                "axis": row.get("axis", ""),
                "accuracy_pct": float(val["accuracy"]) * 100.0,
                "correct": int(val["correct"]),
                "total": int(val["total"]),
                "ctx_chars": int(val.get("memory_context_chars", 0)),
                "llm_calls": int(val.get("llm_calls", 0)),
                "runtime_seconds": float(val.get("runtime_seconds", 0.0)),
            }
        )
    for point in points:
        point["is_pareto"] = is_pareto(point, points)
    return points


def write_csv(points: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "iteration",
        "system",
        "axis",
        "accuracy_pct",
        "correct",
        "total",
        "ctx_chars",
        "llm_calls",
        "runtime_seconds",
        "is_pareto",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in sorted(points, key=lambda r: (r["iteration"], r["system"])):
            writer.writerow({k: row[k] for k in fields})


def _scale_log(value: float, lo: float, hi: float, out_lo: float, out_hi: float) -> float:
    value = max(value, 1.0)
    lo = max(lo, 1.0)
    return out_lo + (math.log10(value) - math.log10(lo)) * (out_hi - out_lo) / (
        math.log10(hi) - math.log10(lo)
    )


def _scale_linear(value: float, lo: float, hi: float, out_lo: float, out_hi: float) -> float:
    return out_lo + (value - lo) * (out_hi - out_lo) / (hi - lo)


def _format_system(name: str) -> str:
    return name.replace("_", " ")


def render_svg(points: list[dict[str, Any]], path: Path) -> None:
    width, height = 1280, 840
    left, right, top, bottom = 110, 70, 70, 120
    plot_w = width - left - right
    plot_h = height - top - bottom

    min_ctx = min(p["ctx_chars"] for p in points)
    max_ctx = max(p["ctx_chars"] for p in points)
    y_lo = max(0.0, math.floor(min(p["accuracy_pct"] for p in points) / 5) * 5 - 2)
    y_hi = min(100.0, math.ceil(max(p["accuracy_pct"] for p in points) / 5) * 5 + 2)
    if y_hi <= y_lo:
        y_hi = y_lo + 1

    def x_pos(ctx: float) -> float:
        return _scale_log(ctx, min_ctx * 0.9, max_ctx * 1.1, left, left + plot_w)

    def y_pos(acc: float) -> float:
        return _scale_linear(acc, y_lo, y_hi, top + plot_h, top)

    pareto = sorted(
        [p for p in points if p["is_pareto"]],
        key=lambda p: (p["ctx_chars"], p["accuracy_pct"]),
    )

    # Small deterministic offsets keep identical points visible without changing data.
    groups = Counter((p["ctx_chars"], round(p["accuracy_pct"], 6)) for p in points)
    seen: Counter = Counter()
    offsets: dict[str, tuple[float, float]] = {}
    for p in sorted(points, key=lambda r: (r["ctx_chars"], r["accuracy_pct"], r["system"])):
        key = (p["ctx_chars"], round(p["accuracy_pct"], 6))
        idx = seen[key]
        seen[key] += 1
        n = groups[key]
        if n == 1:
            offsets[p["system"]] = (0.0, 0.0)
        else:
            angle = 2 * math.pi * idx / n
            radius = 6 + 2 * (idx % 3)
            offsets[p["system"]] = (math.cos(angle) * radius, math.sin(angle) * radius)

    x_ticks = [1500, 3000, 6000, 10000, 20000, 30000]
    x_ticks = [v for v in x_ticks if min_ctx * 0.8 <= v <= max_ctx * 1.2]
    y_ticks = list(range(int(math.ceil(y_lo / 5) * 5), int(y_hi) + 1, 5))

    elems: list[str] = []
    elems.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    )
    elems.append('<rect width="100%" height="100%" fill="#ffffff"/>')
    elems.append(
        '<style>'
        'text{font-family:Arial,Helvetica,sans-serif;fill:#222}'
        '.axis{stroke:#222;stroke-width:1.5}'
        '.grid{stroke:#e6e6e6;stroke-width:1}'
        '.non{fill:#b9c0c9;stroke:#77808c;stroke-width:1;opacity:.82}'
        '.pareto{fill:#2563eb;stroke:#0f2d78;stroke-width:1.5}'
        '.frontier{fill:none;stroke:#2563eb;stroke-width:2.5;stroke-linejoin:round}'
        '</style>'
    )
    elems.append(
        f'<text x="{width / 2}" y="38" font-size="26" font-weight="700" text-anchor="middle">'
        'Symptom2Disease Evolution Candidates: Pareto vs Non-Pareto</text>'
    )
    elems.append(
        f'<text x="{width / 2}" y="64" font-size="15" text-anchor="middle" fill="#555">'
        'First 20 rounds, validation accuracy vs additional context chars</text>'
    )

    for tick in y_ticks:
        y = y_pos(tick)
        elems.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}"/>')
        elems.append(f'<text x="{left - 14}" y="{y + 5:.1f}" font-size="13" text-anchor="end">{tick}</text>')
    for tick in x_ticks:
        x = x_pos(tick)
        elems.append(f'<line class="grid" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}"/>')
        label = f"{tick / 1000:.1f}k" if tick >= 1000 else str(tick)
        elems.append(f'<text x="{x:.1f}" y="{top + plot_h + 24}" font-size="13" text-anchor="middle">{label}</text>')

    elems.append(f'<line class="axis" x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}"/>')
    elems.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}"/>')
    elems.append(
        f'<text x="{left + plot_w / 2}" y="{height - 44}" font-size="17" font-weight="700" text-anchor="middle">'
        'Ctx: additional context chars per validation query (log scale)</text>'
    )
    elems.append(
        f'<text transform="translate(35 {top + plot_h / 2}) rotate(-90)" font-size="17" font-weight="700" text-anchor="middle">'
        'Validation accuracy (%)</text>'
    )

    if len(pareto) >= 2:
        coords = " ".join(f'{x_pos(p["ctx_chars"]):.1f},{y_pos(p["accuracy_pct"]):.1f}' for p in pareto)
        elems.append(f'<polyline class="frontier" points="{coords}"/>')

    for p in sorted(points, key=lambda r: r["is_pareto"]):
        x = x_pos(p["ctx_chars"]) + offsets[p["system"]][0]
        y = y_pos(p["accuracy_pct"]) + offsets[p["system"]][1]
        klass = "pareto" if p["is_pareto"] else "non"
        radius = 7 if p["is_pareto"] else 5
        title = (
            f'{p["system"]}: iter {p["iteration"]}, '
            f'acc {p["accuracy_pct"]:.1f}%, ctx {p["ctx_chars"]}'
        )
        elems.append(f'<circle class="{klass}" cx="{x:.1f}" cy="{y:.1f}" r="{radius}"><title>{html.escape(title)}</title></circle>')

    pareto_groups: dict[tuple[int, float], list[dict[str, Any]]] = {}
    for p in pareto:
        pareto_groups.setdefault((p["ctx_chars"], p["accuracy_pct"]), []).append(p)
    for (ctx, acc), group in sorted(pareto_groups.items()):
        x = x_pos(ctx)
        y = y_pos(acc)
        if len(group) == 1:
            label = _format_system(group[0]["system"])
            elems.append(
                f'<text x="{x + 12:.1f}" y="{y - 12:.1f}" font-size="12" font-weight="600">'
                f'{html.escape(label)}</text>'
            )
        else:
            label1 = f"{len(group)} Pareto systems"
            label2 = f"{acc:.1f}%, {ctx / 1000:.1f}k ctx"
            elems.append(
                f'<text x="{x + 16:.1f}" y="{y - 18:.1f}" font-size="12" font-weight="700">'
                f'{html.escape(label1)}</text>'
            )
            elems.append(
                f'<text x="{x + 16:.1f}" y="{y - 4:.1f}" font-size="12" font-weight="600">'
                f'{html.escape(label2)}</text>'
            )

    non_count = sum(1 for p in points if not p["is_pareto"])
    pareto_count = sum(1 for p in points if p["is_pareto"])
    legend_x, legend_y = left + 18, top + 22
    elems.append(f'<circle class="pareto" cx="{legend_x}" cy="{legend_y}" r="7"/>')
    elems.append(f'<text x="{legend_x + 16}" y="{legend_y + 5}" font-size="14">Pareto ({pareto_count})</text>')
    elems.append(f'<circle class="non" cx="{legend_x}" cy="{legend_y + 26}" r="5"/>')
    elems.append(f'<text x="{legend_x + 16}" y="{legend_y + 31}" font-size="14">Non-Pareto ({non_count})</text>')
    elems.append("</svg>")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elems), encoding="utf-8")


def render_png_from_points(points: list[dict[str, Any]], path: Path) -> bool:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False

    # Render from SVG-like coordinates directly with Pillow for portability.
    width, height = 1280, 840
    left, right, top, bottom = 110, 70, 70, 120
    plot_w = width - left - right
    plot_h = height - top - bottom
    min_ctx = min(p["ctx_chars"] for p in points)
    max_ctx = max(p["ctx_chars"] for p in points)
    y_lo = max(0.0, math.floor(min(p["accuracy_pct"] for p in points) / 5) * 5 - 2)
    y_hi = min(100.0, math.ceil(max(p["accuracy_pct"] for p in points) / 5) * 5 + 2)

    def x_pos(ctx: float) -> float:
        return _scale_log(ctx, min_ctx * 0.9, max_ctx * 1.1, left, left + plot_w)

    def y_pos(acc: float) -> float:
        return _scale_linear(acc, y_lo, y_hi, top + plot_h, top)

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    try:
        font_big = ImageFont.truetype("arial.ttf", 26)
        font_mid = ImageFont.truetype("arial.ttf", 17)
        font_small = ImageFont.truetype("arial.ttf", 13)
        font_label = ImageFont.truetype("arialbd.ttf", 12)
    except OSError:
        font_big = font_mid = font_small = font_label = font

    title = "Symptom2Disease Evolution Candidates: Pareto vs Non-Pareto"
    tw = draw.textlength(title, font=font_big)
    draw.text(((width - tw) / 2, 28), title, fill="#222222", font=font_big)
    subtitle = "First 20 rounds, validation accuracy vs additional context chars"
    sw = draw.textlength(subtitle, font=font_small)
    draw.text(((width - sw) / 2, 58), subtitle, fill="#555555", font=font_small)

    x_ticks = [1500, 3000, 6000, 10000, 20000, 30000]
    x_ticks = [v for v in x_ticks if min_ctx * 0.8 <= v <= max_ctx * 1.2]
    y_ticks = list(range(int(math.ceil(y_lo / 5) * 5), int(y_hi) + 1, 5))
    for tick in y_ticks:
        y = y_pos(tick)
        draw.line((left, y, left + plot_w, y), fill="#e6e6e6", width=1)
        draw.text((left - 45, y - 7), str(tick), fill="#222222", font=font_small)
    for tick in x_ticks:
        x = x_pos(tick)
        draw.line((x, top, x, top + plot_h), fill="#e6e6e6", width=1)
        label = f"{tick / 1000:.1f}k" if tick >= 1000 else str(tick)
        lw = draw.textlength(label, font=font_small)
        draw.text((x - lw / 2, top + plot_h + 12), label, fill="#222222", font=font_small)
    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill="#222222", width=2)
    draw.line((left, top, left, top + plot_h), fill="#222222", width=2)

    x_label = "Ctx: additional context chars per validation query (log scale)"
    lw = draw.textlength(x_label, font=font_mid)
    draw.text((left + (plot_w - lw) / 2, height - 56), x_label, fill="#222222", font=font_mid)
    draw.text((left, top - 28), "Validation accuracy (%)", fill="#222222", font=font_mid)

    pareto = sorted([p for p in points if p["is_pareto"]], key=lambda p: (p["ctx_chars"], p["accuracy_pct"]))
    if len(pareto) >= 2:
        coords = [(x_pos(p["ctx_chars"]), y_pos(p["accuracy_pct"])) for p in pareto]
        draw.line(coords, fill="#2563eb", width=3, joint="curve")

    groups = Counter((p["ctx_chars"], round(p["accuracy_pct"], 6)) for p in points)
    seen: Counter = Counter()
    offsets: dict[str, tuple[float, float]] = {}
    for p in sorted(points, key=lambda r: (r["ctx_chars"], r["accuracy_pct"], r["system"])):
        key = (p["ctx_chars"], round(p["accuracy_pct"], 6))
        idx = seen[key]
        seen[key] += 1
        n = groups[key]
        if n == 1:
            offsets[p["system"]] = (0.0, 0.0)
        else:
            angle = 2 * math.pi * idx / n
            radius = 6 + 2 * (idx % 3)
            offsets[p["system"]] = (math.cos(angle) * radius, math.sin(angle) * radius)

    for p in sorted(points, key=lambda r: r["is_pareto"]):
        x = x_pos(p["ctx_chars"]) + offsets[p["system"]][0]
        y = y_pos(p["accuracy_pct"]) + offsets[p["system"]][1]
        if p["is_pareto"]:
            color, outline, r = "#2563eb", "#0f2d78", 7
        else:
            color, outline, r = "#b9c0c9", "#77808c", 5
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=outline, width=1)

    pareto_groups: dict[tuple[int, float], list[dict[str, Any]]] = {}
    for p in pareto:
        pareto_groups.setdefault((p["ctx_chars"], p["accuracy_pct"]), []).append(p)
    for (ctx, acc), group in sorted(pareto_groups.items()):
        x = x_pos(ctx)
        y = y_pos(acc)
        if len(group) == 1:
            draw.text((x + 12, y - 14), _format_system(group[0]["system"]), fill="#222222", font=font_label)
        else:
            draw.text((x + 16, y - 24), f"{len(group)} Pareto systems", fill="#222222", font=font_label)
            draw.text((x + 16, y - 10), f"{acc:.1f}%, {ctx / 1000:.1f}k ctx", fill="#222222", font=font_label)

    pareto_count = sum(1 for p in points if p["is_pareto"])
    non_count = len(points) - pareto_count
    draw.ellipse((left + 12, top + 12, left + 26, top + 26), fill="#2563eb", outline="#0f2d78")
    draw.text((left + 34, top + 11), f"Pareto ({pareto_count})", fill="#222222", font=font_small)
    draw.ellipse((left + 14, top + 40, left + 24, top + 50), fill="#b9c0c9", outline="#77808c")
    draw.text((left + 34, top + 36), f"Non-Pareto ({non_count})", fill="#222222", font=font_small)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", default="logs/symptom_qwen8b_2x20")
    parser.add_argument("--max-iteration", type=int, default=20)
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    out_dir = Path(args.out_dir)
    points = load_points(logs_dir, args.max_iteration)
    write_csv(points, out_dir / "s2d_pareto_20.csv")
    render_svg(points, out_dir / "s2d_pareto_20.svg")
    png_ok = render_png_from_points(points, out_dir / "s2d_pareto_20.png")

    pareto = sorted(
        [p for p in points if p["is_pareto"]],
        key=lambda p: (-p["accuracy_pct"], p["ctx_chars"], p["system"]),
    )
    print(f"Loaded {len(points)} candidates from first {args.max_iteration} iterations")
    print(f"Pareto: {len(pareto)}, Non-Pareto: {len(points) - len(pareto)}")
    for p in pareto:
        print(f"  {p['system']}: acc={p['accuracy_pct']:.1f} ctx={p['ctx_chars']}")
    print(f"Wrote {out_dir / 's2d_pareto_20.csv'}")
    print(f"Wrote {out_dir / 's2d_pareto_20.svg'}")
    if png_ok:
        print(f"Wrote {out_dir / 's2d_pareto_20.png'}")
    else:
        print("Pillow not available; PNG was skipped")


if __name__ == "__main__":
    main()
