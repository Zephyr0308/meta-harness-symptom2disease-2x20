"""Plot context length vs validation accuracy for the first 20 S2D iterations."""

from __future__ import annotations

import argparse
import csv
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


def load_points(logs_dir: Path, max_iteration: int) -> list[dict[str, Any]]:
    points = []
    for row in read_jsonl(logs_dir / "evolution_summary.jsonl"):
        iteration = int(row.get("iteration", 0))
        if iteration <= 0 or iteration > max_iteration:
            continue
        system = row["system"]
        val_path = logs_dir / "Symptom2Disease" / system / "qwen3-8b" / "val.json"
        val = json.loads(val_path.read_text(encoding="utf-8"))
        points.append(
            {
                "iteration": iteration,
                "system": system,
                "axis": row.get("axis", ""),
                "accuracy_pct": float(val["accuracy"]) * 100,
                "ctx_chars": int(val.get("memory_context_chars", 0)),
            }
        )

    for p in points:
        p["is_pareto"] = True
        for q in points:
            if p is q:
                continue
            dominates = (
                q["accuracy_pct"] >= p["accuracy_pct"]
                and q["ctx_chars"] <= p["ctx_chars"]
                and (
                    q["accuracy_pct"] > p["accuracy_pct"]
                    or q["ctx_chars"] < p["ctx_chars"]
                )
            )
            if dominates:
                p["is_pareto"] = False
                break
    return points


def write_csv(points: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        fields = ["iteration", "system", "axis", "accuracy_pct", "ctx_chars", "is_pareto"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for p in sorted(points, key=lambda x: (x["iteration"], x["system"])):
            writer.writerow({k: p[k] for k in fields})


def render_png(points: list[dict[str, Any]], path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1280, 760
    left, right, top, bottom = 100, 58, 50, 92
    plot_w = width - left - right
    plot_h = height - top - bottom
    min_ctx = min(p["ctx_chars"] for p in points)
    max_ctx = max(p["ctx_chars"] for p in points)
    y_min = max(0, int(min(p["accuracy_pct"] for p in points) // 5 * 5) - 2)
    y_max = min(100, int((max(p["accuracy_pct"] for p in points) + 4) // 5 * 5) + 2)

    def x_pos(ctx: float) -> float:
        lo = math.log10(max(1, min_ctx * 0.9))
        hi = math.log10(max_ctx * 1.1)
        return left + (math.log10(max(1, ctx)) - lo) * plot_w / (hi - lo)

    def y_pos(acc: float) -> float:
        return top + (y_max - acc) * plot_h / (y_max - y_min)

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    try:
        font_mid = ImageFont.truetype("arial.ttf", 16)
        font_small = ImageFont.truetype("arial.ttf", 13)
        font_bold = ImageFont.truetype("arialbd.ttf", 13)
    except OSError:
        font_mid = font_small = font_bold = font

    for acc in range((y_min + 4) // 5 * 5, y_max + 1, 5):
        y = y_pos(acc)
        draw.line((left, y, left + plot_w, y), fill="#e5e7eb")
        draw.text((left - 42, y - 7), str(acc), fill="#222222", font=font_small)

    x_ticks = [1500, 3000, 6000, 10000, 20000, 30000]
    for tick in x_ticks:
        if min_ctx * 0.8 <= tick <= max_ctx * 1.2:
            x = x_pos(tick)
            draw.line((x, top, x, top + plot_h), fill="#eeeeee")
            label = f"{tick / 1000:.1f}k"
            tw = draw.textlength(label, font=font_small)
            draw.text((x - tw / 2, top + plot_h + 14), label, fill="#222222", font=font_small)

    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill="#222222", width=2)
    draw.line((left, top, left, top + plot_h), fill="#222222", width=2)
    draw.text((left, top - 28), "Validation accuracy (%)", fill="#222222", font=font_mid)
    xlabel = "Ctx: additional context chars per validation query (log scale)"
    tw = draw.textlength(xlabel, font=font_mid)
    draw.text((left + (plot_w - tw) / 2, height - 48), xlabel, fill="#222222", font=font_mid)

    pareto = sorted(
        [p for p in points if p["is_pareto"]],
        key=lambda p: (p["ctx_chars"], p["accuracy_pct"]),
    )
    if len(pareto) > 1:
        draw.line(
            [(x_pos(p["ctx_chars"]), y_pos(p["accuracy_pct"])) for p in pareto],
            fill="#2563eb",
            width=3,
        )

    groups = Counter((p["ctx_chars"], round(p["accuracy_pct"], 6)) for p in points)
    seen: Counter = Counter()
    offsets = {}
    for p in sorted(points, key=lambda x: (x["ctx_chars"], x["accuracy_pct"], x["system"])):
        key = (p["ctx_chars"], round(p["accuracy_pct"], 6))
        idx = seen[key]
        seen[key] += 1
        n = groups[key]
        if n == 1:
            offsets[p["system"]] = (0, 0)
        else:
            angle = 2 * math.pi * idx / n
            offsets[p["system"]] = (math.cos(angle) * 7, math.sin(angle) * 7)

    for p in sorted(points, key=lambda x: x["is_pareto"]):
        x = x_pos(p["ctx_chars"]) + offsets[p["system"]][0]
        y = y_pos(p["accuracy_pct"]) + offsets[p["system"]][1]
        if p["is_pareto"]:
            fill, outline, r = "#2563eb", "#0f2d78", 7
        else:
            fill, outline, r = "#b9c0c9", "#77808c", 5
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline)

    pareto_groups: dict[tuple[int, float], list[dict[str, Any]]] = {}
    for p in pareto:
        pareto_groups.setdefault((p["ctx_chars"], p["accuracy_pct"]), []).append(p)
    for (ctx, acc), group in sorted(pareto_groups.items()):
        x = x_pos(ctx)
        y = y_pos(acc)
        if len(group) == 1:
            label = group[0]["system"].replace("_", " ")
            draw.text((x + 12, y - 14), label, fill="#222222", font=font_bold)
        else:
            draw.text((x + 14, y - 24), f"{len(group)} Pareto systems", fill="#222222", font=font_bold)
            draw.text((x + 14, y - 10), f"{acc:.1f}%, {ctx / 1000:.1f}k ctx", fill="#222222", font=font_bold)

    lx, ly = left + 18, top + 18
    pareto_count = sum(1 for p in points if p["is_pareto"])
    non_count = len(points) - pareto_count
    draw.ellipse((lx, ly, lx + 14, ly + 14), fill="#2563eb", outline="#0f2d78")
    draw.text((lx + 24, ly - 1), f"Pareto ({pareto_count})", fill="#222222", font=font_small)
    draw.ellipse((lx, ly + 26, lx + 10, ly + 36), fill="#b9c0c9", outline="#77808c")
    draw.text((lx + 24, ly + 23), f"Non-Pareto ({non_count})", fill="#222222", font=font_small)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", default="logs/symptom_qwen8b_2x20")
    parser.add_argument("--max-iteration", type=int, default=20)
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()

    points = load_points(Path(args.logs_dir), args.max_iteration)
    out_dir = Path(args.out_dir)
    write_csv(points, out_dir / "s2d_ctx_accuracy_20.csv")
    render_png(points, out_dir / "s2d_ctx_accuracy_20.png")
    print(f"Loaded {len(points)} candidates")
    print(f"Wrote {out_dir / 's2d_ctx_accuracy_20.csv'}")
    print(f"Wrote {out_dir / 's2d_ctx_accuracy_20.png'}")


if __name__ == "__main__":
    main()
