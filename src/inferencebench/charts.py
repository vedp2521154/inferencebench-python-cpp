"""Render small, dependency-free SVG charts from experiment summary CSV files."""

from __future__ import annotations

import argparse
import csv
from html import escape
from pathlib import Path


def read_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns in {path}: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty summary: {path}")
    return rows


def horizontal_bars(title: str, subtitle: str, unit: str, bars: list[tuple[str, float, str]]) -> str:
    if not bars or any(value < 0 for _, value, _ in bars):
        raise ValueError("Chart needs non-negative values")
    width, left, right, row_height = 900, 290, 105, 42
    height = 120 + len(bars) * row_height + 42
    plot_width = width - left - right
    scale = max(value for _, value, _ in bars) * 1.1 or 1.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             f'<text x="24" y="34" font-family="Arial,sans-serif" font-size="22" font-weight="700" fill="#152238">{escape(title)}</text>',
             f'<text x="24" y="59" font-family="Arial,sans-serif" font-size="13" fill="#506078">{escape(subtitle)}</text>',
             f'<text x="{left}" y="82" font-family="Arial,sans-serif" font-size="12" fill="#506078">{escape(unit)} · axis starts at zero</text>']
    for index, (label, value, variant) in enumerate(bars):
        y = 102 + index * row_height
        color = "#167a78" if variant == "int8" else "#405b9a"
        length = value / scale * plot_width
        parts += [f'<text x="{left - 12}" y="{y + 18}" text-anchor="end" font-family="Arial,sans-serif" font-size="13" fill="#152238">{escape(label)}</text>',
                  f'<rect x="{left}" y="{y}" width="{length:.2f}" height="24" fill="{color}" rx="3"/>',
                  f'<text x="{left + length + 8:.2f}" y="{y + 18}" font-family="Arial,sans-serif" font-size="13" fill="#152238">{value:.2f}</text>']
    parts += [f'<line x1="{left}" y1="94" x2="{left}" y2="{height - 37}" stroke="#738197"/>',
              f'<text x="24" y="{height - 15}" font-family="Arial,sans-serif" font-size="12" fill="#506078">Blue: FP32 or baseline runner · Teal: INT8 where applicable</text>',
              '</svg>']
    return "\n".join(parts) + "\n"


def render(m3_path: Path, m4_path: Path, output_dir: Path) -> tuple[Path, Path]:
    m3 = read_rows(m3_path, {"batch_size", "intra_threads", "concurrency", "runner", "median_images_per_second"})
    m4 = read_rows(m4_path, {"intra_threads", "runner", "variant", "median_p50_ms"})
    m3_bars = []
    m3_settings = [(1, 1), (max(int(row["batch_size"]) for row in m3),
                             max(int(row["intra_threads"]) for row in m3))]
    for batch, threads in dict.fromkeys(m3_settings):
        for runner in ("python", "cpp"):
            matches = [row for row in m3 if int(row["batch_size"]) == batch and int(row["intra_threads"]) == threads
                       and int(row["concurrency"]) == 1 and row["runner"] == runner]
            if len(matches) != 1:
                raise ValueError(f"Expected one Milestone 3 row for batch={batch}, threads={threads}, runner={runner}")
            m3_bars.append((f"Batch {batch}, {threads} thread, {runner}", float(matches[0]["median_images_per_second"]), "fp32"))
    m4_bars = []
    for threads in sorted({int(row["intra_threads"]) for row in m4}):
        for runner in ("python", "cpp"):
            for variant in ("fp32", "int8"):
                matches = [row for row in m4 if int(row["intra_threads"]) == threads and row["runner"] == runner
                           and row["variant"] == variant]
                if len(matches) != 1:
                    raise ValueError(f"Expected one Milestone 4 row for threads={threads}, runner={runner}, model={variant}")
                m4_bars.append((f"{threads} thread, {runner}, {variant.upper()}", float(matches[0]["median_p50_ms"]), variant))
    output_dir.mkdir(parents=True, exist_ok=True)
    first, second = output_dir / "milestone3-throughput.svg", output_dir / "milestone4-latency.svg"
    m3_repetitions = min(int(row["repetitions"]) for row in m3)
    m4_repetitions = min(int(row["repetitions"]) for row in m4)
    first.write_text(horizontal_bars("Batch throughput", f"Milestone 3 · median of {m3_repetitions} runs · concurrency 1", "Images per second", m3_bars), encoding="utf-8")
    second.write_text(horizontal_bars("FP32 versus INT8 latency", f"Milestone 4 · median of {m4_repetitions} runs · batch 1", "Median p50 inference latency (ms); lower is better", m4_bars), encoding="utf-8")
    return first, second


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--milestone3-summary", type=Path, required=True)
    parser.add_argument("--milestone4-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = render(args.milestone3_summary, args.milestone4_summary, args.output_dir)
    print("Generated charts: " + ", ".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
