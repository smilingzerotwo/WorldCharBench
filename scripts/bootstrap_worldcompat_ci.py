from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.analyze_unknown_threshold_sensitivity import enrich_rows, overall_decision_accuracy
from scripts.evaluate_worldcompat_benchmark import summarize
from worlddiffsim.worldcompat_utils import save_json_utf8, write_csv_utf8


DEFAULT_METRICS = [
    "top1_accuracy",
    "top3_accuracy",
    "top5_accuracy",
    "mrr",
    "unknown_rejection_accuracy",
    "false_acceptance_rate",
    "overall_decision_accuracy",
    "auroc",
]


def percentile(values: List[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def sample_rows(rows: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    return [rng.choice(rows) for _ in range(len(rows))]


def summarize_with_overall(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary = summarize(rows)
    summary["overall_decision_accuracy"] = overall_decision_accuracy(rows)
    return summary


def run(args: argparse.Namespace) -> None:
    rows = enrich_rows(args.ranking_csv, args.queries_json)
    if not rows:
        raise ValueError("No rows found in ranking_csv")

    rng = random.Random(args.seed)
    point = summarize_with_overall(rows)
    samples: List[Dict[str, Any]] = []
    metric_values: Dict[str, List[float]] = {metric: [] for metric in DEFAULT_METRICS}

    skipped = 0
    for iteration in range(args.num_bootstrap):
        sampled = sample_rows(rows, rng)
        try:
            summary = summarize_with_overall(sampled)
        except Exception as exc:
            skipped += 1
            if args.strict:
                raise
            continue
        sample_row = {"iteration": iteration, **summary}
        samples.append(sample_row)
        for metric in DEFAULT_METRICS:
            value = summary.get(metric)
            if value is not None:
                metric_values[metric].append(float(value))

    ci_rows: List[Dict[str, Any]] = []
    alpha = (1.0 - args.confidence) / 2.0
    for metric in DEFAULT_METRICS:
        values = metric_values[metric]
        ci_rows.append(
            {
                "metric": metric,
                "point_estimate": point.get(metric),
                "ci_low": percentile(values, alpha),
                "ci_high": percentile(values, 1.0 - alpha),
                "num_bootstrap_values": len(values),
                "confidence": args.confidence,
            }
        )

    if args.output_json:
        save_json_utf8(
            args.output_json,
            {
                "ranking_csv": args.ranking_csv,
                "queries_json": args.queries_json,
                "seed": args.seed,
                "num_bootstrap": args.num_bootstrap,
                "confidence": args.confidence,
                "point_estimate": point,
                "confidence_intervals": ci_rows,
                "skipped_bootstrap_samples": skipped,
            },
        )
    if args.output_csv:
        write_csv_utf8(
            args.output_csv,
            ci_rows,
            ["metric", "point_estimate", "ci_low", "ci_high", "num_bootstrap_values", "confidence"],
        )
    if args.output_samples_csv:
        sample_fields = ["iteration"] + DEFAULT_METRICS
        write_csv_utf8(args.output_samples_csv, samples, sample_fields)

    print(json.dumps(ci_rows, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap confidence intervals for world compatibility metrics.")
    parser.add_argument("--ranking_csv", required=True)
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--output_csv", default="")
    parser.add_argument("--output_json", default="")
    parser.add_argument("--output_samples_csv", default="")
    parser.add_argument("--num_bootstrap", type=int, default=10000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
