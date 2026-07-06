from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.analyze_unknown_threshold_sensitivity import apply_threshold, overall_decision_accuracy
from scripts.evaluate_worldcompat_benchmark import load_query_meta, read_csv_utf8, safe_float, summarize
from worlddiffsim.worldcompat_utils import ensure_dir_for_file, load_queries


METHODS = {
    "01": "01_worlddiffsim_style_ranking.csv",
    "03": "03_vlm_decomposed_ranking.csv",
    "04": "04_fusion_ranking.csv",
    "05": "05_vlm_semantic_style_ranking.csv",
    "06": "06_worlddiffsim_semantic_fusion_ranking.csv",
    "07": "07_worlddiffsim_guided_vlm_semantic_reranking.csv",
    "08": "08_worlddiffsim_top5_guided_vlm_reranking.csv",
}

EVAL_FILES = {
    "05": "eval_05_vlm_semantic_style.json",
    "06": "eval_06_worlddiffsim_semantic_fusion.json",
    "07": "eval_07_worlddiffsim_guided_vlm_semantic_reranking.json",
    "08": "eval_08_worlddiffsim_top5_guided_vlm_reranking.json",
}


def read_rows(path: Path) -> List[Dict[str, Any]] | None:
    if not path.exists():
        return None
    return read_csv_utf8(str(path))


def write_text(path: Path, text: str) -> None:
    ensure_dir_for_file(str(path))
    path.write_text(text, encoding="utf-8")


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "MISSING"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value) if str(value) else "MISSING"


def parse_ranking(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    try:
        parsed = json.loads(row.get("ranking_json", "") or "[]")
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def accepted_worlds(row: Dict[str, Any]) -> List[str]:
    gt_world_id = str(row.get("gt_world_id", ""))
    raw = row.get("acceptable_world_ids", "")
    ids: List[str] = []
    if isinstance(raw, list):
        for item in raw:
            text = str(item)
            if text:
                ids.append(text)
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                for item in parsed:
                    text = str(item)
                    if text:
                        ids.append(text)
            else:
                ids = [part.strip() for part in raw.split(";") if part.strip()]
        except json.JSONDecodeError:
            ids = [part.strip() for part in raw.split(";") if part.strip()]
    if gt_world_id and gt_world_id not in ids:
        ids.insert(0, gt_world_id)
    return ids


def row_by_id(rows: List[Dict[str, Any]] | None) -> Dict[str, Dict[str, Any]]:
    if not rows:
        return {}
    return {str(row.get("character_id", row.get("query_id", ""))): row for row in rows}


def enrich_rows(rows: List[Dict[str, Any]], queries_json: Path) -> List[Dict[str, Any]]:
    meta = load_query_meta(str(queries_json))
    enriched: List[Dict[str, Any]] = []
    for row in rows:
        query = meta.get(str(row.get("character_id", "")), {})
        enriched.append(
            {
                **row,
                "gt_world_id": row.get("gt_world_id") or query.get("gt_world_id", ""),
                "acceptable_world_ids": row.get("acceptable_world_ids")
                or json.dumps(query.get("acceptable_world_ids", []), ensure_ascii=False),
                "gt_label": query.get("gt_label", row.get("gt_label", "")),
                "mismatch_type": query.get("mismatch_type", row.get("mismatch_type", "")),
            }
        )
    return enriched


def is_unknown_query(row: Dict[str, Any]) -> bool:
    accepted = set(accepted_worlds(row))
    return row.get("gt_label") == "unknown" or row.get("gt_world_id") == "unknown" or "unknown" in accepted


def is_correct_decision(row: Dict[str, Any]) -> bool:
    accepted = set(accepted_worlds(row))
    pred = str(row.get("pred_world_id", ""))
    if is_unknown_query(row):
        return pred == "unknown" or row.get("is_unknown") == "1"
    return pred in accepted


def metric_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    known_rows = [row for row in rows if not is_unknown_query(row)]
    unknown_rows = [row for row in rows if is_unknown_query(row)]

    top1 = None
    top5 = None
    if known_rows:
        top1 = sum(1 for row in known_rows if str(row.get("pred_world_id", "")) in set(accepted_worlds(row))) / len(known_rows)
        top5_hits = 0
        for row in known_rows:
            ranking = [item for item in parse_ranking(row) if isinstance(item, dict)]
            worlds: set[str] = set()
            for item in ranking[:5]:
                worlds.add(str(item.get("world_id", "")))
            if worlds & set(accepted_worlds(row)):
                top5_hits += 1
        top5 = top5_hits / len(known_rows)

    unknown_rejection = None
    false_accept = None
    if unknown_rows:
        unknown_rejection = sum(
            1 for row in unknown_rows if row.get("pred_world_id") == "unknown" or row.get("is_unknown") == "1"
        ) / len(unknown_rows)
        false_accept = sum(
            1 for row in unknown_rows if row.get("pred_world_id") != "unknown" and row.get("is_unknown") != "1"
        ) / len(unknown_rows)

    return {
        "top1_accuracy": top1,
        "top5_accuracy": top5,
        "unknown_rejection_accuracy": unknown_rejection,
        "false_acceptance_rate": false_accept,
    }


def bootstrap_ci(rows: List[Dict[str, Any]], *, n: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    metrics = ["top1_accuracy", "top5_accuracy", "unknown_rejection_accuracy", "false_acceptance_rate"]
    values: Dict[str, List[float]] = {metric: [] for metric in metrics}
    point = metric_summary(rows)
    for _ in range(n):
        sampled = [rng.choice(rows) for _ in range(len(rows))]
        summary = metric_summary(sampled)
        for metric in metrics:
            value = summary.get(metric)
            if value is not None:
                values[metric].append(float(value))

    def percentile(vals: List[float], q: float) -> float | None:
        if not vals:
            return None
        ordered = sorted(vals)
        if len(ordered) == 1:
            return ordered[0]
        pos = (len(ordered) - 1) * q
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        w = pos - lo
        return ordered[lo] * (1 - w) + ordered[hi] * w

    result: List[Dict[str, Any]] = []
    for metric in metrics:
        vals = values[metric]
        result.append(
            {
                "metric": metric,
                "point": point.get(metric),
                "ci_low": percentile(vals, 0.025),
                "ci_high": percentile(vals, 0.975),
                "num_values": len(vals),
            }
        )
    return result


def make_threshold_material(out_dir: Path, outputs_dir: Path, queries_json: Path) -> None:
    path = outputs_dir / METHODS["08"]
    rows = read_rows(path)
    lines: List[str] = ["# Unknown Threshold Sensitivity", ""]
    lines.append(f"Source ranking: `{path.as_posix()}`")
    lines.append("")
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7]
    if rows is None:
        lines.append("MISSING: 08 ranking CSV was not found, so threshold sensitivity could not be recomputed.")
        write_text(out_dir / "unknown_threshold_sensitivity.md", "\n".join(lines) + "\n")
        return
    enriched = enrich_rows(rows, queries_json)
    t2_base = next((row for row in enriched if row.get("character_id") == "t2"), None)
    lines.extend(
        [
            "Threshold sensitivity is recomputed from the 08 ranking CSV by changing only the unknown decision threshold.",
            "Known-world Top-5 is ranking-based and therefore does not change with the threshold.",
            "",
            "| threshold | known-world Top-1 | known-world Top-5 | unknown rejection | false accept | overall decision accuracy | t2 decision | t2 mis-rejected as unknown? |",
            "|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for threshold in thresholds:
        adjusted = apply_threshold(enriched, threshold)
        summary = summarize(adjusted)
        overall = overall_decision_accuracy(adjusted)
        t2_row = next((row for row in adjusted if row.get("character_id") == "t2"), None)
        t2_decision = str(t2_row.get("pred_world_id", "MISSING")) if t2_row else "MISSING"
        t2_misreject = "MISSING"
        if t2_row:
            t2_misreject = "yes" if t2_decision == "unknown" else "no"
        lines.append(
            "| "
            + " | ".join(
                [
                    fmt(threshold, 2),
                    fmt(summary.get("top1_accuracy")),
                    fmt(summary.get("top5_accuracy")),
                    fmt(summary.get("unknown_rejection_accuracy")),
                    fmt(summary.get("false_acceptance_rate")),
                    fmt(overall),
                    t2_decision,
                    t2_misreject,
                ]
            )
            + " |"
        )
    lines.extend(["", "## t2 note", ""])
    if t2_base:
        lines.append(
            "t2 is the key failure case. In 08, the correct world is `darling_in_the_franxx`, "
            f"but the top reranked candidate score is {fmt(t2_base.get('top1_score'))}. "
            "When the threshold is 0.45 or higher, t2 is rejected as `unknown`."
        )
    else:
        lines.append("MISSING: t2 row not found in 08 ranking CSV.")
    write_text(out_dir / "unknown_threshold_sensitivity.md", "\n".join(lines) + "\n")


def make_bootstrap_material(out_dir: Path, outputs_dir: Path, queries_json: Path, n_bootstrap: int) -> None:
    lines: List[str] = ["# Bootstrap Confidence Intervals", ""]
    lines.append(
        "These confidence intervals use query-level bootstrap resampling. The benchmark currently has only 10 query cases, "
        "so the intervals should be treated as pilot uncertainty estimates, not as strong statistical significance evidence."
    )
    lines.append("")
    lines.append(f"Bootstrap resamples: {n_bootstrap}")
    lines.append("")
    lines.append("| method | metric | point estimate | 95% CI low | 95% CI high | bootstrap values |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for method_id in ["01", "03", "04", "08"]:
        path = outputs_dir / METHODS[method_id]
        rows = read_rows(path)
        if rows is None:
            lines.append(f"| {method_id} | MISSING | MISSING | MISSING | MISSING | 0 |")
            continue
        enriched = enrich_rows(rows, queries_json)
        for item in bootstrap_ci(enriched, n=n_bootstrap, seed=13):
            lines.append(
                "| "
                + " | ".join(
                    [
                        method_id,
                        str(item["metric"]),
                        fmt(item["point"]),
                        fmt(item["ci_low"]),
                        fmt(item["ci_high"]),
                        str(item["num_values"]),
                    ]
                )
                + " |"
            )
    write_text(out_dir / "bootstrap_ci.md", "\n".join(lines) + "\n")


def top_worlds(row: Dict[str, Any] | None, k: int = 5) -> str:
    if row is None:
        return "MISSING"
    ranking = parse_ranking(row)
    if not ranking:
        return "MISSING"
    return ", ".join(str(item.get("world_id", "MISSING")) for item in ranking[:k])


def target_in_topk(query: Dict[str, Any], ranking_row: Dict[str, Any] | None, k: int = 5) -> str:
    if ranking_row is None:
        return "MISSING"
    accepted = set(accepted_worlds(query))
    if "unknown" in accepted:
        return "N/A"
    topk = {str(item.get("world_id", "")) for item in parse_ranking(ranking_row)[:k]}
    return "yes" if accepted & topk else "no"


def failure_reason(query: Dict[str, Any], row03: Dict[str, Any] | None, row08: Dict[str, Any] | None, correct: bool) -> str:
    qid = query["character_id"]
    if qid == "t2":
        return "KEY FAILURE: correct world is in WorldDiffSim Top-5, but 08 rejects the query as unknown at threshold 0.45."
    if correct:
        return "correct"
    if row08 is None:
        return "MISSING 08 prediction"
    if row08.get("pred_world_id") == "unknown" and not is_unknown_query({**query, **row08}):
        return "known query rejected as unknown"
    if is_unknown_query({**query, **row08}) and row08.get("pred_world_id") != "unknown":
        return "unknown query falsely accepted"
    return "wrong world prediction"


def query_type(query: Dict[str, Any]) -> str:
    mismatch = str(query.get("mismatch_type", ""))
    if mismatch == "none":
        return "compatible"
    if mismatch:
        return mismatch
    return str(query.get("gt_label", "MISSING")) or "MISSING"


def make_per_query_material(out_dir: Path, outputs_dir: Path, queries_json: Path) -> None:
    queries = load_queries(str(queries_json))
    rows01 = row_by_id(read_rows(outputs_dir / METHODS["01"]))
    rows03 = row_by_id(read_rows(outputs_dir / METHODS["03"]))
    rows08 = row_by_id(read_rows(outputs_dir / METHODS["08"]))
    lines = ["# Per-Query Result Table", ""]
    lines.append("| query_id | target_world | label | query_type | mismatch_type | WorldDiffSim Top-5 candidates | target in Top-5? | 03 predicted world/score | 08 final decision | correct? | failure reason |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for query in queries:
        qid = query["character_id"]
        row01 = rows01.get(qid)
        row03 = rows03.get(qid)
        row08 = rows08.get(qid)
        merged08 = {**query, **(row08 or {})}
        correct = is_correct_decision(merged08) if row08 else False
        pred03 = "MISSING"
        if row03:
            pred03 = f"{row03.get('pred_world_id', 'MISSING')} / {fmt(row03.get('top1_score'))}"
        decision08 = "MISSING"
        if row08:
            decision08 = f"{row08.get('pred_world_id', 'MISSING')} / {fmt(row08.get('top1_score'))}"
        lines.append(
            "| "
            + " | ".join(
                [
                    qid,
                    str(query.get("gt_world_id", "MISSING")),
                    str(query.get("gt_label", "MISSING")),
                    query_type(query),
                    str(query.get("mismatch_type", "MISSING")),
                    top_worlds(row01, 5),
                    target_in_topk(query, row01, 5),
                    pred03,
                    decision08,
                    "yes" if correct else "no",
                    failure_reason(query, row03, row08, correct),
                ]
            )
            + " |"
        )
    write_text(out_dir / "per_query_result_table.md", "\n".join(lines) + "\n")


def make_ablation_material(out_dir: Path, outputs_dir: Path, queries_json: Path) -> None:
    evals: Dict[str, Dict[str, Any]] = {}
    for mid in ["05", "06", "07", "08"]:
        eval_path = outputs_dir / EVAL_FILES[mid]
        if eval_path.exists():
            evals[mid] = json.loads(eval_path.read_text(encoding="utf-8-sig"))
    rows07 = row_by_id(read_rows(outputs_dir / METHODS["07"]))
    rows08 = row_by_id(read_rows(outputs_dir / METHODS["08"]))
    queries = load_queries(str(queries_json))

    def result_line(mid: str, label: str) -> str:
        data = evals.get(mid)
        if not data:
            return f"| {mid} {label} | MISSING | MISSING | MISSING | MISSING |"
        return (
            f"| {mid} {label} | {fmt(data.get('top1_accuracy'))} | {fmt(data.get('top5_accuracy'))} | "
            f"{fmt(data.get('unknown_rejection_accuracy'))} | {fmt(data.get('false_acceptance_rate'))} |"
        )

    lines = ["# Ablation Summary", ""]
    lines.append("## 07 vs 08: candidate recall")
    lines.append("")
    lines.append("| method | Top-1 | Top-5 | unknown rejection | false accept |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(result_line("07", "WorldDiffSim Top-3 + VLM rerank"))
    lines.append(result_line("08", "WorldDiffSim Top-5 + VLM rerank"))
    lines.append("")
    lines.append("07 uses WorldDiffSim Top-3 candidates before VLM reranking. 08 uses WorldDiffSim Top-5 candidates before VLM reranking.")
    lines.append("")
    lines.append("| query_id | target_world | in 07 candidates? | in 08 candidates? | 07 decision | 08 decision |")
    lines.append("|---|---|---|---|---|---|")
    for query in queries:
        qid = query["character_id"]
        row07 = rows07.get(qid)
        row08 = rows08.get(qid)
        lines.append(
            "| "
            + " | ".join(
                [
                    qid,
                    str(query.get("gt_world_id", "")),
                    target_in_topk(query, row07, 3),
                    target_in_topk(query, row08, 5),
                    str(row07.get("pred_world_id", "MISSING")) if row07 else "MISSING",
                    str(row08.get("pred_world_id", "MISSING")) if row08 else "MISSING",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Observation: 07 has a candidate recall bottleneck because t2 and t6 are not recovered in the WorldDiffSim Top-3 candidate set. 08 expands the candidate set to Top-5, which recovers t6 and keeps the correct target world for t2 in the candidate set. The remaining t2 error is therefore not a candidate-recall failure in 08; it is an unknown-threshold/reranking-score failure.",
            "",
            "## 05/06 strict prompt ablation",
            "",
            "| method | Top-1 | Top-5 | unknown rejection | false accept |",
            "|---|---:|---:|---:|---:|",
            result_line("05", "strict VLM split prompt"),
            result_line("06", "WorldDiffSim + strict semantic fusion"),
            "",
            "05/06 underperform the current 03/04/08 line in this pilot. A conservative interpretation is that the strict split prompt may penalize missing visual evidence more heavily, but the current materials do not include enough prompt-output evidence to prove this mechanism.",
            "",
            "TODO: inspect representative prompt outputs before making a stronger claim about why strict prompt splitting hurts performance.",
        ]
    )
    write_text(out_dir / "ablation_summary.md", "\n".join(lines) + "\n")


def run(args: argparse.Namespace) -> None:
    outputs_dir = Path(args.outputs_dir)
    queries_json = Path(args.queries_json)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    make_threshold_material(out_dir, outputs_dir, queries_json)
    make_bootstrap_material(out_dir, outputs_dir, queries_json, args.num_bootstrap)
    make_per_query_material(out_dir, outputs_dir, queries_json)
    make_ablation_material(out_dir, outputs_dir, queries_json)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build paper-facing experimental credibility materials.")
    parser.add_argument("--outputs_dir", default="outputs/worldcompat_experiments/t1-t10")
    parser.add_argument("--queries_json", default="data/manifests/queries.json")
    parser.add_argument("--output_dir", default="paper_materials")
    parser.add_argument("--num_bootstrap", type=int, default=5000)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
