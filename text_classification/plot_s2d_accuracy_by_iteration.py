"""Plot validation accuracy over the first 20 S2D evolution iterations.

The plot shows every generated candidate plus two summary curves:
  - iteration best: best candidate within that round
  - best so far: running best across completed rounds
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_rows(logs_dir: Path, max_iteration: int) -> list[dict[str, Any]]:
    summary = read_jsonl(logs_dir / "evolution_summary.jsonl")
    rows = []
    for idx, row in enumerate(summary):
        iteration = int(row.get("iteration", 0))
        if iteration <= 0 or iteration > max_iteration:
            continue
        rows.append(
            {
                "iteration": iteration,
                "system": row["system"],
                "axis": row.get("axis", ""),
                "accuracy_pct": float(row["avg_val"]),
                "candidate_index": idx,
            }
        )
    return rows


def add_summaries(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_iter: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_iter[row["iteration"]].append(row)

    iter_best = []
    running = []
    best = None
    for iteration in sorted(by_iter):
        best_row = max(
            by_iter[iteration],
            key=lambda r: (r["accuracy_pct"], -r["candidate_index"]),
        )
        iter_best.append(
            {
                "iteration": iteration,
                "accuracy_pct": best_row["accuracy_pct"],
                "system": best_row["system"],
            }
        )
        if best is None or best_row["accuracy_pct"] > best["accuracy_pct"]:
            best = best_row
        running.append(
            {
                "iteration": iteration,
                "accuracy_pct": best["accuracy_pct"],
                "system": best["system"],
            }
        )

    iter_best_map = {r["iteration"]: r for r in iter_best}
    running_map = {r["iteration"]: r for r in running}
    for row in rows:
        row["is_iteration_best"] = row["system"] == iter_best_map[row["iteration"]]["system"]
        row["best_so_far_after_iteration"] = running_map[row["iteration"]]["accuracy_pct"]
    return iter_best, running


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "iteration",
        "system",
        "axis",
        "accuracy_pct",
        "is_iteration_best",
        "best_so_far_after_iteration",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["iteration"], r["candidate_index"])):
            writer.writerow({k: row[k] for k in fields})


def render_png(
    rows: list[dict[str, Any]],
    iter_best: list[dict[str, Any]],
    running: list[dict[str, Any]],
    path: Path,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1280, 760
    left, right, top, bottom = 92, 54, 54, 94
    plot_w = width - left - right
    plot_h = height - top - bottom
    min_iter = min(r["iteration"] for r in rows)
    max_iter = max(r["iteration"] for r in rows)
    y_min = max(0, int(min(r["accuracy_pct"] for r in rows) // 5 * 5) - 2)
    y_max = min(100, int((max(r["accuracy_pct"] for r in rows) + 4) // 5 * 5) + 2)

    def x_pos(iteration: float) -> float:
        return left + (iteration - min_iter) * plot_w / (max_iter - min_iter)

    def y_pos(acc: float) -> float:
        return top + (y_max - acc) * plot_h / (y_max - y_min)

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    try:
        font_title = ImageFont.truetype("arial.ttf", 27)
        font_mid = ImageFont.truetype("arial.ttf", 16)
        font_small = ImageFont.truetype("arial.ttf", 13)
        font_bold = ImageFont.truetype("arialbd.ttf", 13)
    except OSError:
        font_title = font_mid = font_small = font_bold = font

    # Grid and axes.
    for acc in range((y_min + 4) // 5 * 5, y_max + 1, 5):
        y = y_pos(acc)
        draw.line((left, y, left + plot_w, y), fill="#e6e6e6", width=1)
        draw.text((left - 42, y - 7), str(acc), fill="#222222", font=font_small)
    for iteration in range(min_iter, max_iter + 1):
        x = x_pos(iteration)
        if iteration % 2 == 0 or iteration in (min_iter, max_iter):
            draw.line((x, top, x, top + plot_h), fill="#eeeeee", width=1)
            label = str(iteration)
            lw = draw.textlength(label, font=font_small)
            draw.text((x - lw / 2, top + plot_h + 14), label, fill="#222222", font=font_small)

    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill="#222222", width=2)
    draw.line((left, top, left, top + plot_h), fill="#222222", width=2)
    x_label = "Iteration"
    xlw = draw.textlength(x_label, font=font_mid)
    draw.text((left + (plot_w - xlw) / 2, height - 48), x_label, fill="#222222", font=font_mid)
    draw.text((left, top - 26), "Validation accuracy (%)", fill="#222222", font=font_mid)

    # Lines.
    best_line = [(x_pos(r["iteration"]), y_pos(r["accuracy_pct"])) for r in iter_best]
    running_line = [(x_pos(r["iteration"]), y_pos(r["accuracy_pct"])) for r in running]
    draw.line(best_line, fill="#2563eb", width=3)
    draw.line(running_line, fill="#16a34a", width=4)

    # Candidate points with a small deterministic horizontal jitter.
    by_iter: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_iter[row["iteration"]].append(row)
    for iteration, candidates in by_iter.items():
        candidates = sorted(candidates, key=lambda r: (r["axis"], r["system"]))
        for i, row in enumerate(candidates):
            jitter = (i - (len(candidates) - 1) / 2) * 0.16
            x = x_pos(iteration + jitter)
            y = y_pos(row["accuracy_pct"])
            if row["axis"] == "exploitation":
                fill = "#f97316"
            elif row["axis"] == "exploration":
                fill = "#9333ea"
            else:
                fill = "#64748b"
            radius = 6 if row["is_iteration_best"] else 5
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill, outline="#222222", width=1)

    # Mark improvement events on the running best line.
    prev = None
    for row in running:
        if prev is None or row["accuracy_pct"] > prev:
            x = x_pos(row["iteration"])
            y = y_pos(row["accuracy_pct"])
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#16a34a", outline="#064e3b", width=2)
            if row["iteration"] in (1, 4, 6, 7, 12):
                label = f"{row['accuracy_pct']:.0f}%"
                draw.text((x + 8, y - 22), label, fill="#064e3b", font=font_bold)
            prev = row["accuracy_pct"]

    # Legend.
    lx, ly = left + 20, top + 18
    draw.line((lx, ly, lx + 34, ly), fill="#2563eb", width=3)
    draw.text((lx + 44, ly - 8), "iteration best", fill="#222222", font=font_small)
    draw.line((lx, ly + 26, lx + 34, ly + 26), fill="#16a34a", width=4)
    draw.text((lx + 44, ly + 18), "best so far", fill="#222222", font=font_small)
    draw.ellipse((lx + 3, ly + 45, lx + 15, ly + 57), fill="#f97316", outline="#222222")
    draw.text((lx + 44, ly + 43), "exploitation candidate", fill="#222222", font=font_small)
    draw.ellipse((lx + 3, ly + 71, lx + 15, ly + 83), fill="#9333ea", outline="#222222")
    draw.text((lx + 44, ly + 69), "exploration candidate", fill="#222222", font=font_small)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", default="logs/symptom_qwen8b_2x20")
    parser.add_argument("--max-iteration", type=int, default=20)
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    out_dir = Path(args.out_dir)
    rows = load_rows(logs_dir, args.max_iteration)
    iter_best, running = add_summaries(rows)
    write_csv(rows, out_dir / "s2d_accuracy_by_iteration.csv")
    render_png(rows, iter_best, running, out_dir / "s2d_accuracy_by_iteration.png")

    print(f"Loaded {len(rows)} candidates across {len(iter_best)} iterations")
    print(f"Final best-so-far: {running[-1]['accuracy_pct']:.1f}% ({running[-1]['system']})")
    print(f"Wrote {out_dir / 's2d_accuracy_by_iteration.csv'}")
    print(f"Wrote {out_dir / 's2d_accuracy_by_iteration.png'}")


if __name__ == "__main__":
    main()
