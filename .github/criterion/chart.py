"""Plot the sweep's bench-<ISA>-<shard>/times.csv artifacts and print a job summary."""

import argparse
import csv
import subprocess
from html import escape
from pathlib import Path
from statistics import quantiles
from typing import NamedTuple


SHARDS = ("Core", "Math", "Examples", "Image", "Cuckoo", "BTree", "Sort")
ISAS = ("NEON", "AVX2", "AVX2_INTEL", "AVX3_SPR")


def label(isa):
    return {"AVX2": "AVX2 · CI", "AVX2_INTEL": "AVX2 · Intel", "AVX3_SPR": "AVX3 SPR"}.get(isa, isa)


class Stats(NamedTuple):
    count: int
    low: float
    median: float
    high: float


def measure(path):
    with path.open(newline="", encoding="utf-8") as f:
        # Give each case equal weight, using the unrounded Criterion means.
        saved = [
            100 * (1 - float(row["fairway_ns"]) / float(row["highway_ns"]))
            for row in csv.DictReader(f)
        ]
    return Stats(len(saved), *quantiles(saved, n=4, method="inclusive"))


def pct(value):
    return f"{value:+.1f}%".replace("-", "−") if round(value, 1) else "0.0%"


def summary(counts, data):
    print("## Fairway vs. Highway\n")
    print("Median time saved per case (25th to 75th percentile). Negative values mean Fairway took longer.\n")
    print("| Suite | " + " | ".join(map(label, counts)) + " |")
    print("| :--- |" + " ---: |" * len(counts))
    for shard in SHARDS:
        cells = []
        for isa in counts:
            s = data[isa, shard]
            cells.append(f"**{pct(s.median)}** ({pct(s.low)} to {pct(s.high)})")
        print(f"| {shard} | " + " | ".join(cells) + " |")
    print("| Paired cases | " + " | ".join(f"{n:,}" for n in counts.values()) + " |\n")


def scale(data, width):
    # Keep parity and all quartiles on the same scale in every column.
    low = min(0, min(s.low for s in data.values())) - 5
    high = max(0, max(s.high for s in data.values())) + 5

    def x(value):
        return round(width * (value - low) / (high - low), 2)

    return x


STYLE = """
    .bg { fill: #fff }
    text {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI Variable", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
      font-size: 20px;
      font-variant-numeric: lining-nums tabular-nums;
      letter-spacing: -.05px;
      fill: #192631;
    }
    .header { font-size: 22px; font-weight: 600; letter-spacing: -.35px }
    .suite { font-weight: 450 }
    .value { font-size: 23px; font-weight: 500; letter-spacing: -.15px; text-anchor: end }
    .unit { font-size: 18px; font-weight: 400; fill: #415567 }
    .note { font-size: 17px; fill: #63707c; letter-spacing: 0 }
    .rule { stroke: #dee4e9 }
    .zero { stroke: #c8d1da; stroke-dasharray: 3 4 }
    .band { stroke: #b7dbf2; stroke-width: 8; stroke-linecap: round }
    .dot { fill: #096fb8; stroke: #fff; stroke-width: 2.25 }
    .slower .band { stroke: #f3d5ba }
    .slower .dot { fill: #b8571c }
    @media (prefers-color-scheme: dark) {
      .bg { fill: #0d1117 }
      text { fill: #eef2f7 }
      .unit { fill: #c0cad4 }
      .note { fill: #a5b0bc }
      .rule { stroke: #303946 }
      .zero { stroke: #485767 }
      .band { stroke: #385f79 }
      .dot { fill: #65c0ff; stroke: #0d1117 }
      .slower .band { stroke: #795439 }
      .slower .dot { fill: #ffb66f }
    }
"""


def chart(counts, data, versions, source):
    inset, labels, gap = 14, 156, 48
    margins = 2 * inset + labels + gap * (len(counts) - 1)
    column = max(256, (832 - margins) // len(counts))
    width = margins + column * len(counts)
    x = scale(data, column - 92)  # Reserve space for right-aligned percentages.
    top, row = 62, 46
    bottom = top + row * len(SHARDS)
    height = bottom + 54
    lines = [f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="title desc">
  <title id="title">Fairway vs. Highway — {sum(counts.values()):,} paired Criterion cases</title>
  <desc id="desc">Each dot shows the median of 100 × (1 − Fairway time / Highway time). Bars span the 25th to 75th percentiles. The dashed line marks equal time. Negative values favor Highway. {versions}.</desc>
  <metadata>{escape(source)}</metadata>
  <style>{STYLE}  </style>
  <rect class="bg" width="100%" height="100%"/>
  <text class="header" x="{inset}" y="39"><tspan class="unit">vs.</tspan> Highway</text>
  <path class="rule" d="M{inset} 58.5H{width - inset}"/>"""]
    rows = {shard: top + row // 2 + j * row for j, shard in enumerate(SHARDS)}
    for shard, y in rows.items():
        lines.append(f'  <text class="suite" x="{inset}" y="{y + 7}">{shard}</text>')
    for i, isa in enumerate(counts):
        left = inset + labels + i * (column + gap)
        lines.append(f"""  <g transform="translate({left} 0)">
    <text class="header" y="39">{label(isa)}</text>
    <text class="note" x="{column}" y="39" text-anchor="end">{counts[isa]:,} cases</text>
    <path class="zero" d="M{x(0)} 59V{bottom}"/>""")
        for shard, y in rows.items():
            s = data[isa, shard]
            median = pct(s.median)
            style = ' class="slower"' if s.median < 0 else ""
            lines.append(f"""    <g{style} transform="translate(0 {y})">
      <title>{shard} · {label(isa)}: {s.count:,} cases, median {median}, middle 50% from {pct(s.low)} to {pct(s.high)}</title>
      <path class="band" d="M{x(s.low)} 0H{x(s.high)}"/>
      <circle class="dot" cx="{x(s.median)}" r="6.4"/>
      <text class="value" x="{column}" y="7">{median[:-1]}<tspan class="unit" dx="1.3">%</tspan></text>
    </g>""")
        lines.append("  </g>")
    lines.append(f"""  <text class="note" x="{inset}" y="{bottom + 34}">Dots show median time saved. Bars span the middle 50%.</text>
  <text class="note" x="{width - inset}" y="{bottom + 34}" text-anchor="end">Negative values favor Highway.</text>
</svg>
""")
    return "\n".join(lines)


def revision(ref):
    return subprocess.check_output(["git", "rev-parse", ref], text=True).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("isas", nargs="+", choices=ISAS)
    parser.add_argument("--ref", default="HEAD", help="Fairway commit benchmarked")
    parser.add_argument("--source", required=True, help="Run URL or measurement provenance")
    args = parser.parse_args()
    data = {
        (isa, shard): measure(args.reports / f"bench-{isa}-{shard.lower()}" / "times.csv")
        for isa in args.isas
        for shard in SHARDS
    }
    counts = {isa: sum(data[isa, shard].count for shard in SHARDS) for isa in args.isas}
    versions = f"Fairway {revision(args.ref)[:7]}  ·  Highway {revision(args.ref + ':upstream/highway')[:8]}"
    args.output.write_text(chart(counts, data, versions, args.source), encoding="utf-8")
    summary(counts, data)
