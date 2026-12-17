"""Summarize only matched Fairway/Highway original Criterion measurements."""

import csv
import json
import re
import sys
from pathlib import Path
from statistics import median

EXPECTED_PAIRS = {"copy-if": 3 * 7, "unique": 4 * (6 + 7)}
CASE = re.compile(
    r"(?P<key>algo/(?P<kind>copy-if|unique)/10000/(?P<isa>[^/]+)/.+)/(?P<engine>Fairway|Highway)$"
)
BASE64_CASE = re.compile(
    r"(?P<key>base64/(?P<kind>test-derived)/(?P<isa>[^/]+)/.+)/(?P<engine>Fairway|Highway)$"
)
BIT_PACK_CASE = re.compile(
    r"(?P<key>(?P<kind>bit-pack)/(?P<isa>[^/]+)/.+)/(?P<engine>Fairway|Highway)$"
)
SORT_CASE = re.compile(
    r"Original-(?P<isa>[^/]+)/(?P<engine>Fairway|Highway)/(?P<key>sort/(?P<kind>direct|parallel|base|partition)/.+)$"
)
MATH_EXP_CASE = re.compile(
    r"(?P<key>(?P<kind>math-exp-simd)/(?P<isa>[^/]+)/.+)/(?P<engine>Fairway|Highway)$"
)
MATH_LOG_CASE = re.compile(
    r"(?P<key>(?P<kind>math-log-simd)/(?P<isa>[^/]+)/.+)/(?P<engine>Fairway|Highway)$"
)
MATH_HYPER_CASE = re.compile(
    r"(?P<key>(?P<kind>math-hyper-simd)/(?P<isa>[^/]+)/.+)/(?P<engine>Fairway|Highway)$"
)
MATH_TAN_CASE = re.compile(
    r"(?P<key>(?P<kind>math-tan-simd)/(?P<isa>[^/]+)/.+)/(?P<engine>Fairway|Highway)$"
)
MATH_ATAN_CASE = re.compile(
    r"(?P<key>(?P<kind>math-atan-simd)/(?P<isa>[^/]+)/.+)/(?P<engine>Fairway|Highway)$"
)
LEMAC_CASE = re.compile(
    r"(?P<key>(?P<kind>lemac)/native-vs-(?P<isa>[^/]+)/.+)/(?P<engine>Fairway|Highway)$"
)
INTEGER_HASH_CASE = re.compile(
    r"(?P<key>(?P<kind>integer-hash)/simd-vs-(?P<isa>[^/]+)/.+)/(?P<engine>Fairway|Highway)$"
)
IGUANA_CASE = re.compile(
    r"(?P<key>(?P<kind>iguana)/dickens/(?P<isa>[^/]+)/.+)/(?P<engine>Fairway|Highway)$"
)
TUTORIAL_SIMD_CASE = re.compile(
    r"(?P<key>(?P<kind>mixed-dot-tutorial|advanced-sum|unrolled-dot)/(?P<isa>[^/]+)/.+)"
    r"/(?P<engine>Fairway|Highway)$"
)
SUITES = {
    "Algo": (CASE, EXPECTED_PAIRS),
    "Base64": (BASE64_CASE, {"test-derived": 5}),
    "BitPack": (BIT_PACK_CASE, {"bit-pack": 4}),
    "LeMac": (LEMAC_CASE, {"lemac": 16}),
    "IntegerHash": (INTEGER_HASH_CASE, {"integer-hash": 8}),
    "Iguana": (IGUANA_CASE, {"iguana": 7}),
    "TutorialsSimd": (TUTORIAL_SIMD_CASE, {"mixed-dot-tutorial": 1, "advanced-sum": 2, "unrolled-dot": 3}),
    "Sort": (SORT_CASE, {"direct": 3}),
    "LargeSort": (SORT_CASE, {"parallel": 1}),
    "SortMicro": (SORT_CASE, {"base": 1, "partition": 2}),
    "MathExp": (MATH_EXP_CASE, {"math-exp-simd": 4}),
    "MathLog": (MATH_LOG_CASE, {"math-log-simd": 8}),
    "MathTan": (MATH_TAN_CASE, {"math-tan-simd": 4}),
    "MathAtan": (MATH_ATAN_CASE, {"math-atan-simd": 10}),
    "MathHyper": (MATH_HYPER_CASE, {"math-hyper-simd": 4}),
}
HEADER = (
    "criterion_id",
    "fairway_mean_ns",
    "fairway_ci95_lower_ns",
    "fairway_ci95_upper_ns",
    "highway_mean_ns",
    "highway_ci95_lower_ns",
    "highway_ci95_upper_ns",
    "fairway_over_highway",
)


def measurements(root, pattern=CASE):
    cases = {}
    for artifact in sorted(root.rglob("new/benchmark.json")):
        case = pattern.fullmatch(json.loads(artifact.read_text())["full_id"])
        if case is None:
            raise ValueError(f"Unexpected original Criterion ID: {artifact}")
        key, kind, isa, engine = case.group("key", "kind", "isa", "engine")
        if isa != root.name:
            raise ValueError(f"Mixed ISA in {artifact}")
        estimate = json.loads(artifact.with_name("estimates.json").read_text())["mean"]
        ci = estimate["confidence_interval"]
        entries = cases.setdefault((kind, key), {})
        if engine in entries:
            raise ValueError(f"Duplicate original Criterion result: {key}/{engine}")
        entries[engine] = (estimate["point_estimate"], ci["lower_bound"], ci["upper_bound"])
    return cases


def summarize(root, platform, suite="Algo"):
    pattern, expected_pairs = SUITES[suite]
    unit, scale = ("ns", 1) if suite in ("MathExp", "MathLog", "MathHyper", "MathTan", "MathAtan", "LeMac", "IntegerHash") else ("ms", 1e6)
    print(f"## Original {suite} Criterion · {platform}")
    print("Fairway and Highway are paired on the same runner and in the same run. "
          "Negative deltas mean Fairway is faster; these are not cross-runner thresholds.")
    if (root / "avx3-skipped.txt").is_file():
        print("\n**AVX3 not measured:** the runner did not admit an exact native AVX3 target.")

    iss = sorted(path for path in root.glob("*") if path.is_dir())
    if not iss:
        print("\nNo Criterion measurements were produced.")
    for directory in iss:
        cases = measurements(directory, pattern)
        rows = [
            (kind, key, engines["Fairway"], engines["Highway"],
             engines["Fairway"][0] / engines["Highway"][0])
            for (kind, key), engines in cases.items()
            if {"Fairway", "Highway"} <= engines.keys()
        ]
        with (directory / "paired.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(HEADER)
            for _, key, fairway, highway, ratio in sorted(rows):
                writer.writerow((key, *fairway, *highway, ratio))

        print(f"\n### {directory.name}")
        for kind, expected in expected_pairs.items():
            group = [ratio for op, _, _, _, ratio in rows if op == kind]
            status = f"; median {(median(group) - 1):+.1%}" if group else ""
            print(f"- {kind}: {len(group)}/{expected} paired workloads{status}")
        if rows:
            print("\n| Largest Fairway / Highway ratios | Fairway | Highway | Delta |")
            print("| --- | ---: | ---: | ---: |")
            for _, key, f, h, ratio in sorted(rows, key=lambda row: row[-1], reverse=True)[:5]:
                print(f"| `{key.removeprefix('algo/')}` | {f[0] / scale:.3f} {unit} "
                      f"| {h[0] / scale:.3f} {unit} | {ratio - 1:+.1%} |")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), *sys.argv[2:])
