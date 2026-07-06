from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "paper_worldcharbench" / "results" / "t1-t10-multiimage"
QUERIES_JSON = ROOT / "data" / "manifests" / "queries.json"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
PAPER_MATERIALS = ROOT / "paper_materials"

METHODS = [
    ("01", "WorldDiffSim style-only", "eval_01_style.json", "Style-only candidate retrieval."),
    ("02", "VLM joint judging", "eval_02_joint.json", "Direct joint compatibility ranking."),
    ("03", "Decomposed VLM judging", "eval_03_decomposed.json", "Separate style and semantic scoring."),
    ("04", "WorldDiffSim + decomposed VLM fusion", "eval_04_fusion.json", "Score-level fusion with decomposed VLM score."),
    ("05", "WorldDiffSim Top-5 + decomposed VLM reranking", "eval_08_worlddiffsim_top5_guided_vlm_reranking.json", "Top-5 reranking with decomposed score."),
    ("06", "WorldDiffSim Top-5 + joint VLM reranking", "eval_09_worlddiffsim_top5_guided_vlm_joint_reranking.json", "Main joint reranking setting."),
    ("07", "WorldDiffSim + joint VLM fusion", "eval_09_worlddiffsim_vlm_joint_fusion.json", "Score-level fusion with joint VLM score."),
    ("08", "WorldDiffSim Top-5 + joint semantic reranking", "eval_10_worlddiffsim_top5_joint_semantic_reranking.json", "Supplementary semantic reranking variant."),
    ("09", "WorldDiffSim Top-5 + VLM semantic reranking", "eval_10_worlddiffsim_top5_vlm_semantic_reranking.json", "Supplementary semantic reranking variant."),
]

RANKING_FILES = {
    "01": "01_worlddiffsim_style_ranking.csv",
    "02": "02_vlm_joint_ranking.csv",
    "03": "03_vlm_decomposed_ranking.csv",
    "04": "04_fusion_ranking.csv",
    "05": "08_worlddiffsim_top5_guided_vlm_reranking.csv",
    "06": "09_worlddiffsim_top5_guided_vlm_joint_reranking.csv",
    "07": "09_worlddiffsim_vlm_joint_fusion_ranking.csv",
    "08": "10_worlddiffsim_top5_joint_semantic_reranking.csv",
    "09": "10_worlddiffsim_top5_vlm_semantic_reranking.csv",
}


def ensure_dirs() -> None:
    for path in [TABLES, FIGURES, PAPER_MATERIALS]:
        path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, Any]], headers: List[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "TODO"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value) if str(value) else "TODO"
    if math.isnan(number):
        return "TODO"
    return f"{number:.{digits}f}"


def latex_escape(value: Any) -> str:
    text = str(value)
    for old, new in {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }.items():
        text = text.replace(old, new)
    return text


def markdown_table(headers: List[str], rows: List[List[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def latex_table(caption: str, label: str, headers: List[str], rows: List[List[Any]], alignment: str) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(latex_escape(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(latex_escape(cell) for cell in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def result_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for method_id, method_name, eval_file, notes in METHODS:
        data = read_json(RESULTS / eval_file)
        rows.append(
            {
                "method_id": method_id,
                "method_name": method_name,
                "top1": data.get("top1_accuracy"),
                "top3": data.get("top3_accuracy"),
                "top5": data.get("top5_accuracy"),
                "mrr": data.get("mrr"),
                "unknown_rejection": data.get("unknown_rejection_accuracy"),
                "false_accept": data.get("false_acceptance_rate"),
                "auroc": data.get("auroc"),
                "notes": notes,
            }
        )
    return rows


def final_metric_counts(method_id: str) -> Dict[str, Any]:
    queries = read_json(QUERIES_JSON)
    ranking_rows = row_by_query(RESULTS / RANKING_FILES[method_id])
    comp = compatible_queries(queries)
    mismatches = mismatch_queries(queries)
    open_world = open_world_queries(queries)
    reject_all = mismatches + open_world
    comp_hit = sum(1 for query in comp if final_decision_correct(query, ranking_rows.get(query["character_id"])))
    mismatch_hit = sum(1 for query in mismatches if final_decision_correct(query, ranking_rows.get(query["character_id"])))
    open_hit = sum(1 for query in open_world if final_decision_correct(query, ranking_rows.get(query["character_id"])))
    return {
        "compatible_hit": comp_hit,
        "compatible_total": len(comp),
        "mismatch_hit": mismatch_hit,
        "mismatch_total": len(mismatches),
        "open_hit": open_hit,
        "open_total": len(open_world),
        "all_reject_hit": mismatch_hit + open_hit,
        "all_reject_total": len(reject_all),
        "overall_hit": comp_hit + mismatch_hit + open_hit,
        "overall_total": len(queries),
    }


def retrieval_metric_values(method_id: str) -> Dict[str, float]:
    queries = read_json(QUERIES_JSON)
    known = known_queries(queries)
    ranking_rows = row_by_query(RESULTS / RANKING_FILES[method_id])
    ranks: List[int | None] = [exact_target_rank(query, ranking_rows.get(query["character_id"])) for query in known]
    return {
        "top1": sum(1 for rank in ranks if rank == 1) / len(known),
        "top3": sum(1 for rank in ranks if rank is not None and rank <= 3) / len(known),
        "top5": sum(1 for rank in ranks if rank is not None and rank <= 5) / len(known),
        "mrr": sum((1.0 / rank) if rank else 0.0 for rank in ranks) / len(known),
    }


def main_summary_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for method_id, method_name, _eval_file, notes in METHODS:
        retrieval = retrieval_metric_values(method_id)
        decision = final_metric_counts(method_id)
        rows.append(
            {
                "method_id": method_id,
                "method_name": method_name,
                "target_top1": retrieval["top1"],
                "target_top5": retrieval["top5"],
                "target_mrr": retrieval["mrr"],
                "compatible_selection": decision["compatible_hit"] / decision["compatible_total"],
                "mismatch_rejection": decision["mismatch_hit"] / decision["mismatch_total"],
                "open_world_rejection": decision["open_hit"] / decision["open_total"],
                "overall_decision": decision["overall_hit"] / decision["overall_total"],
                "notes": notes,
            }
        )
    return rows


def write_main_result_table() -> None:
    headers = [
        "method_id",
        "method_name",
        "Target Top-1",
        "Target Top-5",
        "Target MRR",
        "Compatible selection",
        "Mismatch rejection",
        "Open-world rejection",
        "Overall decision",
        "notes",
    ]
    rows = [
        [
            row["method_id"],
            row["method_name"],
            fmt(row["target_top1"]),
            fmt(row["target_top5"]),
            fmt(row["target_mrr"]),
            fmt(row["compatible_selection"]),
            fmt(row["mismatch_rejection"]),
            fmt(row["open_world_rejection"]),
            fmt(row["overall_decision"]),
            row["notes"],
        ]
        for row in main_summary_rows()
    ]
    note = (
        "Source: corrected multi-image VLM run in `paper_worldcharbench/results/t1-t10-multiimage`. "
        "This summary follows the final task definition: target-world retrieval is evaluated on `t1`--`t7`, "
        "while the final decision evaluates compatible-world selection for `t1`--`t3` and rejection for `t4`--`t10`. "
        "The earlier single-image VLM ablations 05--07 are not mixed into this corrected main table.\n"
    )
    (TABLES / "main_result_table.md").write_text(
        "# Main Result Summary Table\n\n" + note + "\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )
    (TABLES / "main_result_table.tex").write_text(
        latex_table(
            "Corrected multi-image pilot results under the final WorldCharBench protocol.",
            "tab:main-results",
            headers,
            rows,
            "llrrrrrrrl",
        ),
        encoding="utf-8",
    )


def accepted_worlds(query: Dict[str, Any]) -> List[str]:
    gt = str(query.get("gt_world_id", ""))
    raw = query.get("acceptable_world_ids", [])
    ids: List[str] = []
    if isinstance(raw, list):
        ids = [str(item) for item in raw if str(item)]
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            ids = [str(item) for item in parsed if str(item)]
        else:
            ids = [part.strip() for part in raw.split(";") if part.strip()]
    if gt and gt not in ids:
        ids.insert(0, gt)
    return ids


def parse_ranking(row: Dict[str, Any] | None) -> List[Dict[str, Any]]:
    if not row:
        return []
    try:
        ranking = json.loads(row.get("ranking_json", "") or "[]")
    except json.JSONDecodeError:
        return []
    return ranking if isinstance(ranking, list) else []


def row_by_query(path: Path) -> Dict[str, Dict[str, str]]:
    return {row["character_id"]: row for row in read_csv(path)}


def row_by_query_world(path: Path) -> Dict[tuple[str, str], Dict[str, str]]:
    return {(row["character_id"], row["world_id"]): row for row in read_csv(path)}


def is_unknown_query(query: Dict[str, Any]) -> bool:
    return query.get("gt_label") == "unknown" or query.get("gt_world_id") == "unknown" or "unknown" in accepted_worlds(query)


def is_correct(query: Dict[str, Any], row: Dict[str, str] | None) -> bool:
    if not row:
        return False
    pred = row.get("pred_world_id", "")
    if is_unknown_query(query):
        return pred == "unknown" or row.get("is_unknown") == "1"
    return pred in set(accepted_worlds(query))


def query_type(query: Dict[str, Any]) -> str:
    mismatch = str(query.get("mismatch_type", ""))
    return "compatible" if mismatch == "none" else mismatch or str(query.get("gt_label", ""))


def top_worlds(row: Dict[str, str] | None, k: int = 5) -> str:
    ranking = parse_ranking(row)
    if not ranking:
        return "MISSING"
    return ", ".join(str(item.get("world_id", "")) for item in ranking[:k])


def target_in_top5(query: Dict[str, Any], row: Dict[str, str] | None) -> str:
    if is_unknown_query(query):
        return "N/A"
    top5 = {str(item.get("world_id", "")) for item in parse_ranking(row)[:5]}
    return "yes" if top5 & set(accepted_worlds(query)) else "no"


def decision(row: Dict[str, str] | None) -> str:
    if not row:
        return "MISSING"
    return f"{row.get('pred_world_id', 'MISSING')} / {fmt(row.get('top1_score'))}"


def top1_decision(row: Dict[str, str] | None) -> str:
    if not row:
        return "MISSING"
    return f"{row.get('top1_world_id', 'MISSING')} / {fmt(row.get('top1_score'))}"


def vlm_binary_label(row: Dict[str, str] | None) -> str:
    if not row:
        return "MISSING"
    label = str(row.get("final_label", "")).strip()
    if label in {"compatible", "partially_compatible"}:
        return "compatible"
    if label == "incompatible":
        return "incompatible"
    return "MISSING"


def target_compatibility_decision(row: Dict[str, str] | None) -> str:
    if not row:
        return "MISSING"
    return (
        f"{row.get('final_label', 'MISSING')} "
        f"(style={fmt(row.get('vlm_style_score'))}, semantic={fmt(row.get('semantic_score'))}, score={fmt(row.get('compatible_score'))})"
    )


def expected_compatibility(query: Dict[str, Any]) -> str:
    if is_unknown_query(query):
        return "open_world"
    return "compatible" if query.get("gt_label") == "compatible" else "incompatible"


def compatibility_correct(query: Dict[str, Any], target_score_row: Dict[str, str] | None) -> str:
    expected = expected_compatibility(query)
    if expected == "open_world":
        return "N/A"
    return "yes" if vlm_binary_label(target_score_row) == expected else "no"


def open_rejection_correct(query: Dict[str, Any], row: Dict[str, str] | None) -> str:
    if not is_unknown_query(query):
        return "N/A"
    if not row:
        return "no"
    return "yes" if row.get("pred_world_id") == "unknown" or row.get("is_unknown") == "1" else "no"


def diagnostic_note(query: Dict[str, Any], target_score_row: Dict[str, str] | None, row09: Dict[str, str] | None) -> str:
    qid = query["character_id"]
    if is_unknown_query(query):
        return "open-world rejection correct" if open_rejection_correct(query, row09) == "yes" else "unknown falsely accepted"
    compat_hit = compatibility_correct(query, target_score_row) == "yes"
    top1_hit = bool(row09 and row09.get("top1_world_id") in set(accepted_worlds(query)))
    final_hit = bool(row09 and row09.get("pred_world_id") in set(accepted_worlds(query)))
    if compat_hit and final_hit:
        return "target world and compatibility both correct"
    if compat_hit and top1_hit and not final_hit:
        return "compatibility correct; final unknown threshold conflicts with known mismatch case"
    if compat_hit and not top1_hit:
        return "compatibility correct for target pair; ranked-world top1 is wrong"
    if qid == "t4":
        return "style_mismatch missed: target-world pair judged compatible"
    if qid == "t5":
        return "attribute_mismatch missed: target-world pair judged compatible"
    return "target-world compatibility judgment is wrong"


def failure_reason(query: Dict[str, Any], row: Dict[str, str] | None) -> str:
    if is_correct(query, row):
        return "correct"
    if not row:
        return "missing prediction"
    if row.get("pred_world_id") == "unknown" and not is_unknown_query(query):
        return "known query rejected as unknown"
    if is_unknown_query(query) and row.get("pred_world_id") != "unknown":
        return "unknown query falsely accepted"
    return "wrong world prediction"


def write_per_query_tables() -> None:
    queries = read_json(QUERIES_JSON)
    style_rows = row_by_query(RESULTS / "01_worlddiffsim_style_ranking.csv")
    joint_rows = row_by_query(RESULTS / "02_vlm_joint_ranking.csv")
    decomp_rows = row_by_query(RESULTS / "03_vlm_decomposed_ranking.csv")
    rerank_rows = row_by_query(RESULTS / "09_worlddiffsim_top5_guided_vlm_joint_reranking.csv")
    joint_score_rows = row_by_query_world(RESULTS / "02_vlm_joint_scores.csv")
    headers = [
        "query_id",
        "target_world",
        "expected compatibility",
        "mismatch_type",
        "WorldDiffSim Top-5 target?",
        "06 top1 world before threshold",
        "06 final world/open decision",
        "target-world VLM judgment",
        "compatibility correct?",
        "open rejection correct?",
        "diagnostic note",
    ]
    rows: List[List[Any]] = []
    material_rows: List[List[Any]] = []
    for query in queries:
        qid = query["character_id"]
        row09 = rerank_rows.get(qid)
        target_world = str(query.get("gt_world_id", ""))
        target_score = None if is_unknown_query(query) else joint_score_rows.get((qid, target_world))
        row = [
            qid,
            target_world,
            expected_compatibility(query),
            query.get("mismatch_type", ""),
            target_in_top5(query, style_rows.get(qid)),
            top1_decision(row09),
            decision(row09),
            "N/A" if is_unknown_query(query) else target_compatibility_decision(target_score),
            compatibility_correct(query, target_score),
            open_rejection_correct(query, row09),
            diagnostic_note(query, target_score, row09),
        ]
        rows.append(row)
        material_rows.append(
            [
                qid,
                target_world,
                query.get("gt_label", ""),
                query_type(query),
                query.get("mismatch_type", ""),
                top_worlds(style_rows.get(qid), 5),
                target_in_top5(query, style_rows.get(qid)),
                decision(joint_rows.get(qid)),
                decision(decomp_rows.get(qid)),
                top1_decision(row09),
                decision(row09),
                "N/A" if is_unknown_query(query) else target_compatibility_decision(target_score),
                compatibility_correct(query, target_score),
                open_rejection_correct(query, row09),
                diagnostic_note(query, target_score, row09),
            ]
        )
    (TABLES / "per_query_result_table.md").write_text(
        "# Per-Query Result Table\n\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )
    (TABLES / "per_query_result_table.tex").write_text(
        latex_table(
            "Per-query diagnostic results for Method 06.",
            "tab:per-query-results",
            headers,
            rows,
            "lllllllllll",
        ),
        encoding="utf-8",
    )
    material_headers = [
        "query_id",
        "target_world",
        "label",
        "query_type",
        "mismatch_type",
        "WorldDiffSim Top-5 candidates",
        "target in Top-5?",
        "02 joint decision",
        "03 decomposed decision",
        "06 top1 world before threshold",
        "06 final decision",
        "target-world VLM judgment",
        "compatibility correct?",
        "open rejection correct?",
        "diagnostic note",
    ]
    (PAPER_MATERIALS / "per_query_result_table.md").write_text(
        "# Per-Query Result Table\n\n" + markdown_table(material_headers, material_rows) + "\n",
        encoding="utf-8",
    )


def write_compatibility_summary() -> None:
    queries = read_json(QUERIES_JSON)
    style_rows = row_by_query(RESULTS / "01_worlddiffsim_style_ranking.csv")
    rerank_rows = row_by_query(RESULTS / "09_worlddiffsim_top5_guided_vlm_joint_reranking.csv")
    joint_score_rows = row_by_query_world(RESULTS / "02_vlm_joint_scores.csv")

    known = [q for q in queries if not is_unknown_query(q)]
    unknown = [q for q in queries if is_unknown_query(q)]
    compatible = [q for q in known if q.get("gt_label") == "compatible"]
    incompatible = [q for q in known if q.get("gt_label") == "incompatible"]

    def target_score(query: Dict[str, Any]) -> Dict[str, str] | None:
        return joint_score_rows.get((query["character_id"], str(query.get("gt_world_id", ""))))

    def compat_hit(query: Dict[str, Any]) -> bool:
        return compatibility_correct(query, target_score(query)) == "yes"

    def top1_hit(query: Dict[str, Any]) -> bool:
        row = rerank_rows.get(query["character_id"])
        return bool(row and row.get("top1_world_id") in set(accepted_worlds(query)))

    def top5_hit(query: Dict[str, Any]) -> bool:
        return target_in_top5(query, style_rows.get(query["character_id"])) == "yes"

    def open_hit(query: Dict[str, Any]) -> bool:
        return open_rejection_correct(query, rerank_rows.get(query["character_id"])) == "yes"

    metrics = [
        ["WorldDiffSim target Top-5 recall", "known queries t1-t7", sum(top5_hit(q) for q in known), len(known)],
        ["06 pre-threshold target Top-1", "known queries t1-t7", sum(top1_hit(q) for q in known), len(known)],
        ["Target-world compatibility accuracy", "known queries t1-t7", sum(compat_hit(q) for q in known), len(known)],
        ["Compatible-case accuracy", "t1-t3", sum(compat_hit(q) for q in compatible), len(compatible)],
        ["Incompatible-case accuracy", "t4-t7", sum(compat_hit(q) for q in incompatible), len(incompatible)],
        ["Open-world rejection accuracy", "t8-t10", sum(open_hit(q) for q in unknown), len(unknown)],
        [
            "Target-conditioned compatibility/open accuracy",
            "t1-t10; target world given for t1-t7",
            sum(compat_hit(q) for q in known) + sum(open_hit(q) for q in unknown),
            len(queries),
        ],
    ]
    rows = [[name, scope, f"{hit}/{total}", fmt(hit / total if total else None)] for name, scope, hit, total in metrics]
    headers = ["metric", "scope", "count", "score"]
    text = [
        "# Compatibility-Aware Evaluation Summary",
        "",
        "This table separates the true task axes: world retrieval, target-world compatibility classification, and open-world rejection. Incompatible known-world cases t4--t7 are not unknown cases; they should be evaluated as target-world compatibility failures or successes.",
        "",
        markdown_table(headers, rows),
        "",
        "Key correction: t6 and t7 are target-world compatibility successes under the joint VLM target-pair judgment. The current compatibility failures are t4 style_mismatch and t5 attribute_mismatch, which the joint VLM incorrectly judges as compatible.",
    ]
    (PAPER_MATERIALS / "compatibility_evaluation_summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    (TABLES / "compatibility_evaluation_table.md").write_text(
        "# Compatibility-Aware Evaluation Table\n\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )
    (TABLES / "compatibility_evaluation_table.tex").write_text(
        latex_table(
            "Compatibility-aware evaluation separating retrieval, target-world compatibility, and open-world rejection.",
            "tab:compatibility-aware-results",
            headers,
            rows,
            "llll",
        ),
        encoding="utf-8",
    )


def apply_threshold(rows: List[Dict[str, Any]], threshold: float) -> List[Dict[str, Any]]:
    adjusted: List[Dict[str, Any]] = []
    for row in rows:
        next_row = dict(row)
        score = float(row.get("top1_score") or 0.0)
        if score < threshold:
            next_row["pred_world_id"] = "unknown"
            next_row["is_unknown"] = "1"
        else:
            next_row["pred_world_id"] = row.get("top1_world_id", "")
            next_row["is_unknown"] = "0"
        adjusted.append(next_row)
    return adjusted


def metric_summary(rows: List[Dict[str, Any]], queries: Dict[str, Dict[str, Any]]) -> Dict[str, float | None]:
    pairs = [(queries[row["character_id"]], row) for row in rows if row.get("character_id") in queries]

    def ratio(predicate) -> float | None:
        selected = [(query, row) for query, row in pairs if predicate(query)]
        if not selected:
            return None
        return sum(1 for query, row in selected if final_decision_correct(query, row)) / len(selected)

    overall = None
    if pairs:
        overall = sum(1 for query, row in pairs if final_decision_correct(query, row)) / len(pairs)
    return {
        "compatible_selection": ratio(lambda query: query.get("gt_label") == "compatible"),
        "mismatch_rejection": ratio(lambda query: query.get("gt_label") == "incompatible"),
        "open_world_rejection": ratio(lambda query: query.get("gt_label") == "unknown"),
        "all_rejection": ratio(lambda query: query.get("gt_label") in {"incompatible", "unknown"}),
        "overall_decision": overall,
    }


def write_threshold_and_bootstrap() -> None:
    queries = {row["character_id"]: row for row in read_json(QUERIES_JSON)}
    base_rows = read_csv(RESULTS / "09_worlddiffsim_top5_guided_vlm_joint_reranking.csv")
    thresholds = [0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70]
    headers = [
        "threshold",
        "compatible selection",
        "mismatch rejection",
        "open-world rejection",
        "all rejection",
        "overall decision",
        "t7 decision",
    ]
    rows: List[List[Any]] = []
    csv_rows: List[Dict[str, Any]] = []
    for threshold in thresholds:
        adjusted = apply_threshold(base_rows, threshold)
        summary = metric_summary(adjusted, queries)
        t7 = next(row for row in adjusted if row["character_id"] == "t7")
        row = [
            fmt(threshold, 2),
            fmt(summary["compatible_selection"]),
            fmt(summary["mismatch_rejection"]),
            fmt(summary["open_world_rejection"]),
            fmt(summary["all_rejection"]),
            fmt(summary["overall_decision"]),
            t7.get("pred_world_id", ""),
        ]
        rows.append(row)
        csv_rows.append(dict(zip(headers, row)))
    (PAPER_MATERIALS / "unknown_threshold_sensitivity.md").write_text(
        "# Unknown Threshold Sensitivity\n\n"
        "Source ranking: `paper_worldcharbench/results/t1-t10-multiimage/09_worlddiffsim_top5_guided_vlm_joint_reranking.csv`\n\n"
        "The sweep changes only the unknown decision threshold for Method 06, the corrected joint-reranking pipeline. "
        "The metrics follow the final task definition: compatible queries should be accepted into the target world, while mismatch and open-world queries should be rejected as no compatible world.\n\n"
        + markdown_table(headers, rows)
        + "\n\nAt the default threshold 0.45, all compatible queries and open-world queries are handled correctly, while only one of four mismatch queries is rejected.\n",
        encoding="utf-8",
    )
    write_csv(PAPER_MATERIALS / "unknown_threshold_sensitivity.csv", csv_rows, headers)

    rng = random.Random(13)
    lines = [
        "# Bootstrap Confidence Intervals",
        "",
        "Query-level bootstrap over Method 06, the corrected joint-reranking output. With only 10 queries, these are pilot uncertainty estimates.",
        "",
        "| metric | point estimate | 95% CI low | 95% CI high | bootstrap values |",
        "|---|---:|---:|---:|---:|",
    ]
    point = metric_summary(base_rows, queries)
    values: Dict[str, List[float]] = {key: [] for key in point}
    for _ in range(5000):
        sampled = [rng.choice(base_rows) for _ in range(len(base_rows))]
        summary = metric_summary(sampled, queries)
        for key, value in summary.items():
            if value is not None:
                values[key].append(float(value))

    def percentile(vals: List[float], q: float) -> float | None:
        if not vals:
            return None
        ordered = sorted(vals)
        pos = (len(ordered) - 1) * q
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        weight = pos - lo
        return ordered[lo] * (1 - weight) + ordered[hi] * weight

    for key, vals in values.items():
        lines.append(
            f"| {key} | {fmt(point.get(key))} | {fmt(percentile(vals, 0.025))} | {fmt(percentile(vals, 0.975))} | {len(vals)} |"
        )
    (PAPER_MATERIALS / "bootstrap_ci.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_mermaid() -> None:
    (FIGURES / "method_overview.mmd").write_text(
        """flowchart TB
    Q["Query images + candidate worlds"]
    Q --> A["01 WorldDiffSim style-only ranking"]
    Q --> B["02 VLM joint multi-image judge"]
    Q --> C["03 VLM decomposed multi-image judge"]
    A --> D["04 Fusion with decomposed semantic score"]
    C --> D
    A --> E["08 Top-5 rerank with decomposed VLM score"]
    C --> E
    A --> F["06 Top-5 rerank with joint VLM score"]
    B --> F
    F --> G["Main corrected decision or unknown rejection"]
""",
        encoding="utf-8",
    )


def write_plots() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    results = main_summary_rows()
    ids = [row["method_id"] for row in results]
    retrieval_metrics = [
        ("Target Top-1", [row["target_top1"] for row in results], "#4C78A8"),
        ("Target Top-5", [row["target_top5"] for row in results], "#59A14F"),
    ]
    decision_metrics = [
        ("Compatible selection", [row["compatible_selection"] for row in results], "#4C78A8"),
        ("Mismatch rejection", [row["mismatch_rejection"] for row in results], "#F28E2B"),
        ("Open-world rejection", [row["open_world_rejection"] for row in results], "#59A14F"),
        ("Overall decision", [row["overall_decision"] for row in results], "#9C755F"),
    ]
    x = np.arange(len(ids))
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.6), sharey=True)
    width = 0.32
    for idx, (label, values, color) in enumerate(retrieval_metrics):
        axes[0].bar(x + (idx - 0.5) * width, [float(v) for v in values], width, label=label, color=color)
    axes[0].set_title("Target-World Retrieval")
    axes[0].set_xlabel("Method ID")
    axes[0].set_ylabel("Score")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ids, fontsize=10)
    axes[0].set_ylim(0, 1.08)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    width = 0.18
    for idx, (label, values, color) in enumerate(decision_metrics):
        axes[1].bar(x + (idx - 1.5) * width, [float(v) for v in values], width, label=label, color=color)
    axes[1].set_title("Final Compatible-World Decision")
    axes[1].set_xlabel("Method ID")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ids, fontsize=10)
    axes[1].set_ylim(0, 1.08)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("Corrected Multi-Image Pilot Results on WorldCharBench", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    fig.savefig(FIGURES / "main_result_bar_chart.png", dpi=240)
    fig.savefig(FIGURES / "main_result_bar_chart.pdf")
    plt.close(fig)

    threshold_rows = read_csv(PAPER_MATERIALS / "unknown_threshold_sensitivity.csv")
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    for label, color in [
        ("compatible selection", "#4C78A8"),
        ("mismatch rejection", "#F28E2B"),
        ("open-world rejection", "#59A14F"),
        ("overall decision", "#9C755F"),
    ]:
        ax.plot(
            [float(row["threshold"]) for row in threshold_rows],
            [float(row[label]) for row in threshold_rows],
            marker="o",
            label=label,
            color=color,
        )
    ax.set_title("Unknown Threshold Sensitivity for Method 06")
    ax.set_xlabel("Unknown threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout(rect=[0, 0, 0.80, 1])
    fig.savefig(FIGURES / "threshold_sensitivity_plot.png", dpi=240)
    fig.savefig(FIGURES / "threshold_sensitivity_plot.pdf")
    plt.close(fig)


def known_queries(queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [query for query in queries if str(query.get("gt_world_id", "")) != "unknown"]


def compatible_queries(queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [query for query in queries if query.get("gt_label") == "compatible"]


def mismatch_queries(queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [query for query in queries if query.get("gt_label") == "incompatible"]


def open_world_queries(queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [query for query in queries if query.get("gt_label") == "unknown"]


def exact_target_rank(query: Dict[str, Any], row: Dict[str, str] | None) -> int | None:
    target = str(query.get("gt_world_id", ""))
    for idx, item in enumerate(parse_ranking(row), start=1):
        if str(item.get("world_id", "")) == target:
            return idx
    return None


def final_pred(row: Dict[str, str] | None) -> str:
    if not row:
        return "MISSING"
    if row.get("pred_world_id"):
        return str(row.get("pred_world_id"))
    return str(row.get("top1_world_id", "MISSING"))


def final_rejected(row: Dict[str, str] | None) -> bool:
    if not row:
        return False
    return final_pred(row) == "unknown" or str(row.get("is_unknown", "")) == "1"


def expected_final_decision(query: Dict[str, Any]) -> str:
    if query.get("gt_label") == "compatible":
        return str(query.get("gt_world_id", ""))
    return "unknown"


def final_decision_correct(query: Dict[str, Any], row: Dict[str, str] | None) -> bool:
    expected = expected_final_decision(query)
    if expected == "unknown":
        return final_rejected(row)
    return final_pred(row) == expected


def write_world_retrieval_table() -> None:
    queries = read_json(QUERIES_JSON)
    known = known_queries(queries)
    headers = ["method_id", "method_name", "Top-1", "Top-3", "Top-5", "MRR", "notes"]
    rows: List[List[Any]] = []
    for method_id, method_name, _eval_file, notes in METHODS:
        ranking_rows = row_by_query(RESULTS / RANKING_FILES[method_id])
        ranks: List[int | None] = [exact_target_rank(query, ranking_rows.get(query["character_id"])) for query in known]
        top1 = sum(1 for rank in ranks if rank == 1) / len(known)
        top3 = sum(1 for rank in ranks if rank is not None and rank <= 3) / len(known)
        top5 = sum(1 for rank in ranks if rank is not None and rank <= 5) / len(known)
        mrr = sum((1.0 / rank) if rank else 0.0 for rank in ranks) / len(known)
        rows.append([method_id, method_name, fmt(top1), fmt(top3), fmt(top5), fmt(mrr), notes])
    intro = (
        "This table evaluates whether the target world is retrieved for known-world queries `t1`--`t7`. "
        "Diagnostic mismatch queries `t4`--`t7` still have target worlds and are included here. "
        "The metric uses the exact `target_world`, not the final compatibility decision.\n"
    )
    (TABLES / "world_retrieval_table.md").write_text(
        "# World Retrieval Table\n\n" + intro + "\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )
    (TABLES / "world_retrieval_table.tex").write_text(
        latex_table(
            "Target-world retrieval performance on known-world queries.",
            "tab:world-retrieval",
            headers,
            rows,
            "llrrrrl",
        ),
        encoding="utf-8",
    )


def write_decision_result_table() -> None:
    queries = read_json(QUERIES_JSON)
    comp = compatible_queries(queries)
    mismatches = mismatch_queries(queries)
    open_world = open_world_queries(queries)
    reject_all = mismatches + open_world
    headers = [
        "method_id",
        "method_name",
        "compatible selection",
        "mismatch rejection",
        "open-world rejection",
        "all rejection",
        "overall decision",
        "notes",
    ]
    rows: List[List[Any]] = []
    for method_id, method_name, _eval_file, notes in METHODS:
        ranking_rows = row_by_query(RESULTS / RANKING_FILES[method_id])
        comp_hit = sum(1 for query in comp if final_decision_correct(query, ranking_rows.get(query["character_id"])))
        mismatch_hit = sum(1 for query in mismatches if final_decision_correct(query, ranking_rows.get(query["character_id"])))
        open_hit = sum(1 for query in open_world if final_decision_correct(query, ranking_rows.get(query["character_id"])))
        reject_hit = mismatch_hit + open_hit
        overall_hit = comp_hit + mismatch_hit + open_hit
        rows.append(
            [
                method_id,
                method_name,
                f"{comp_hit}/{len(comp)} ({fmt(comp_hit / len(comp))})",
                f"{mismatch_hit}/{len(mismatches)} ({fmt(mismatch_hit / len(mismatches))})",
                f"{open_hit}/{len(open_world)} ({fmt(open_hit / len(open_world))})",
                f"{reject_hit}/{len(reject_all)} ({fmt(reject_hit / len(reject_all))})",
                f"{overall_hit}/{len(queries)} ({fmt(overall_hit / len(queries))})",
                notes,
            ]
        )
    intro = (
        "This table evaluates the final compatibility decision. For `t1`--`t3`, the expected output is the correct compatible world. "
        "For `t4`--`t7`, the expected output is rejection/unknown because these are incompatible known-world-like queries. "
        "For `t8`--`t10`, the expected output is also rejection/unknown because they are open-world queries.\n"
    )
    (TABLES / "decision_result_table.md").write_text(
        "# Final Decision and Rejection Table\n\n" + intro + "\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )
    (TABLES / "decision_result_table.tex").write_text(
        latex_table(
            "Final compatible-world selection and rejection performance.",
            "tab:decision-results",
            headers,
            rows,
            "llllllll",
        ),
        encoding="utf-8",
    )
    # Keep the previous compatibility table path from pointing to stale semantics.
    (TABLES / "compatibility_evaluation_table.md").write_text(
        "# Final Decision and Rejection Table\n\n" + intro + "\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )
    (TABLES / "compatibility_evaluation_table.tex").write_text(
        latex_table(
            "Final compatible-world selection and rejection performance.",
            "tab:compatibility-aware-results",
            headers,
            rows,
            "llllllll",
        ),
        encoding="utf-8",
    )


def write_final_per_query_table() -> None:
    queries = read_json(QUERIES_JSON)
    style_rows = row_by_query(RESULTS / "01_worlddiffsim_style_ranking.csv")
    rows09 = row_by_query(RESULTS / "09_worlddiffsim_top5_guided_vlm_joint_reranking.csv")
    joint_score_rows = row_by_query_world(RESULTS / "02_vlm_joint_scores.csv")
    headers = [
        "query_id",
        "target/reference world",
        "case type",
        "expected final decision",
        "WorldDiffSim Top-5 target?",
        "06 pre-threshold top1",
        "06 final decision",
        "target-world VLM judgment",
        "correct?",
        "analysis",
    ]
    rows: List[List[Any]] = []
    for query in queries:
        qid = query["character_id"]
        row09 = rows09.get(qid)
        target_world = str(query.get("gt_world_id", ""))
        target_score = None if target_world == "unknown" else joint_score_rows.get((qid, target_world))
        correct = final_decision_correct(query, row09)
        if query.get("gt_label") == "compatible":
            analysis = "compatible world selected" if correct else "compatible query not assigned to target world"
        elif query.get("gt_label") == "unknown":
            analysis = "open-world rejected" if correct else "open-world falsely accepted"
        else:
            if correct:
                analysis = f"{query.get('mismatch_type')} rejected"
            else:
                analysis = f"{query.get('mismatch_type')} not rejected"
        rows.append(
            [
                qid,
                target_world,
                query_type(query),
                expected_final_decision(query),
                target_in_top5(query, style_rows.get(qid)),
                top1_decision(row09),
                final_pred(row09),
                "N/A" if target_world == "unknown" else target_compatibility_decision(target_score),
                "yes" if correct else "no",
                analysis,
            ]
        )
    intro = (
        "This table uses the final task decision: compatible cases should be assigned to their target world, while mismatch and open-world cases should be rejected as unknown/no compatible world.\n"
    )
    (TABLES / "per_query_result_table.md").write_text(
        "# Per-Query Final Decision Table\n\n" + intro + "\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )
    (TABLES / "per_query_result_table.tex").write_text(
        latex_table(
            "Per-query final decisions for Method 06.",
            "tab:per-query-results",
            headers,
            rows,
            "llllllllll",
        ),
        encoding="utf-8",
    )
    (PAPER_MATERIALS / "per_query_result_table.md").write_text(
        "# Per-Query Final Decision Table\n\n" + intro + "\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )


def write_final_evaluation_protocol() -> None:
    protocol = """# Evaluation Protocol for Corrected WorldCharBench Experiments

The final experiment is reported with two primary quantitative tables and one qualitative diagnostic analysis.

## 1. World Retrieval Performance

This table asks whether the target/reference world is retrieved for known-world queries `t1`--`t7`.

- `t1`--`t3` are compatible target-world queries.
- `t4`--`t7` are incompatible but still have target/reference worlds.
- `t8`--`t10` are excluded because their target is `unknown`.

Metrics: Top-1, Top-3, Top-5, and MRR using the exact `target_world`.

Current key result:

- WorldDiffSim target Top-5 recall is `7/7 = 1.0000`.
- Method 06 pre-threshold target Top-1 is `6/7 = 0.8571`.

## 2. Final Compatible-World Selection and Rejection

This table evaluates the final task decision.

- For `t1`--`t3`, the expected final decision is the correct target world.
- For `t4`--`t7`, the expected final decision is `unknown` / no compatible world, because they are incompatible with their target/reference worlds.
- For `t8`--`t10`, the expected final decision is also `unknown`, because they are open-world queries.

Metrics:

- Compatible selection: `t1`--`t3`
- Mismatch rejection: `t4`--`t7`
- Open-world rejection: `t8`--`t10`
- All rejection: `t4`--`t10`
- Overall decision accuracy: `t1`--`t10`

Current Method 06 result:

- Compatible selection: `3/3 = 1.0000`
- Mismatch rejection: `1/4 = 0.2500`
- Open-world rejection: `3/3 = 1.0000`
- All rejection: `4/7 = 0.5714`
- Overall decision: `7/10 = 0.7000`

## 3. Mismatch-Type Case Analysis

The current system does not explicitly output mismatch type labels. Therefore, `style_mismatch`, `attribute_mismatch`, `scene_mismatch`, and `rule_mismatch` should be discussed as case analysis rather than as a fully supervised four-way classification.

Current Method 06 case results:

- `t4 style_mismatch`: not rejected; failure.
- `t5 attribute_mismatch`: not rejected; failure.
- `t6 scene_mismatch`: not rejected; failure.
- `t7 rule_mismatch`: rejected as unknown/no compatible world; success.

## Recommended Framing

The paper should not collapse all results into a single Top-1 score. Report:

1. world retrieval performance,
2. final compatible-world selection and rejection,
3. open-world rejection,
4. mismatch-type case analysis.
"""
    (PAPER_MATERIALS / "evaluation_protocol.md").write_text(protocol, encoding="utf-8")


def write_final_mismatch_case_analysis() -> None:
    text = """# Mismatch-Type Case Analysis

This note summarizes `t4`--`t7` under the final decision protocol: mismatch queries should be rejected as `unknown` / no compatible world.

| query | target/reference world | mismatch type | Method 06 final decision | result | interpretation |
|---|---|---|---|---|---|
| t4 | dragon_ball | style_mismatch | dragon_ball | failure | The style mismatch is not rejected. |
| t5 | jujutsu_kaisen | attribute_mismatch | jujutsu_kaisen | failure | The attribute mismatch is not rejected. |
| t6 | steins_gate | scene_mismatch | hunter_x_hunter | failure | The scene mismatch is not rejected; reranking selects a different world. |
| t7 | kurokos_basketball | rule_mismatch | unknown | success | The rule mismatch is rejected as no compatible world. |

## Interpretation

Method 06 succeeds on the rule-mismatch case but fails to reject the style, attribute, and scene mismatch cases. This shows that the current joint VLM reranking strategy can handle some world-rule conflicts but remains weak on style-only mismatch, fine-grained character-attribute mismatch, and scene mismatch.

## Paper-Facing Wording

The diagnostic cases reveal uneven rejection behavior. The rule-mismatch query `t7` is successfully rejected, suggesting that the VLM can penalize explicit world-rule violations. However, `t4`, `t5`, and `t6` are not rejected, indicating that visual style mismatch, fine-grained attribute mismatch, and scene mismatch remain challenging under the current scoring and thresholding strategy.
"""
    (PAPER_MATERIALS / "mismatch_case_analysis.md").write_text(text, encoding="utf-8")


def write_final_decision_summary() -> None:
    text = """# Final Decision Evaluation Summary

This summary uses the final task protocol:

- `t1`--`t3`: select the correct compatible world.
- `t4`--`t7`: reject as `unknown` / no compatible world because they are incompatible with their target/reference worlds.
- `t8`--`t10`: reject as `unknown` because they are open-world queries.

| metric | scope | count | score |
|---|---|---:|---:|
| Compatible-world selection | t1--t3 | 3/3 | 1.0000 |
| Mismatch rejection | t4--t7 | 1/4 | 0.2500 |
| Open-world rejection | t8--t10 | 3/3 | 1.0000 |
| All rejection | t4--t10 | 4/7 | 0.5714 |
| Overall final decision | t1--t10 | 7/10 | 0.7000 |

Key observation:

Method 06 is strong at selecting compatible worlds and rejecting open-world queries, but it only rejects one of four designed mismatch cases. The remaining failures are `t4`, `t5`, and `t6`.
"""
    (PAPER_MATERIALS / "compatibility_evaluation_summary.md").write_text(text, encoding="utf-8")


def write_checklist() -> None:
    source = "paper_worldcharbench/results/t1-t10-multiimage"
    items = [
        ["tables/world_retrieval_table.md", "Chapter 6 Results", "Results and Diagnostic Analysis", f"{source}/*ranking.csv; data/manifests/queries.json", "yes", "Primary table for target-world Top-K retrieval on t1--t7."],
        ["tables/world_retrieval_table.tex", "Chapter 6 Results", "Results and Diagnostic Analysis", f"{source}/*ranking.csv; data/manifests/queries.json", "yes", "May need resizing in final LaTeX."],
        ["tables/decision_result_table.md", "Chapter 6 Results", "Results and Diagnostic Analysis", f"{source}/*ranking.csv; data/manifests/queries.json", "yes", "Primary final-decision table: t1--t3 select world, t4--t10 reject."],
        ["tables/decision_result_table.tex", "Chapter 6 Results", "Results and Diagnostic Analysis", f"{source}/*ranking.csv; data/manifests/queries.json", "yes", "May need resizing in final LaTeX."],
        ["tables/per_query_result_table.md", "Chapter 6 Results or Appendix", "Results and Diagnostic Analysis", f"{source}/09*.csv; data/manifests/queries.json", "yes", "Per-query Method 06 final decision table."],
        ["tables/per_query_result_table.tex", "Chapter 6 Results or Appendix", "Results and Diagnostic Analysis", f"{source}/09*.csv; data/manifests/queries.json", "yes", "Likely needs landscape or smaller font in final LaTeX."],
        ["paper_materials/compatibility_evaluation_summary.md", "Chapter 6 Results", "Results and Diagnostic Analysis", f"{source}/09*.csv; data/manifests/queries.json", "yes", "Final decision summary under the user's task definition."],
        ["paper_materials/evaluation_protocol.md", "Chapter 5 Experiments", "Experiments", "task definition and corrected metric design", "yes", "Use this to explain the two main tables and mismatch case analysis."],
        ["paper_materials/mismatch_case_analysis.md", "Chapter 6 Results or Discussion", "Results and Diagnostic Analysis", f"{source}/09*.csv; data/manifests/queries.json", "yes", "Use as qualitative diagnostic analysis for t4--t7."],
        ["figures/main_result_bar_chart.png", "Chapter 6 Results", "Results and Diagnostic Analysis", "tables/main_result_table.md", "yes", "Two-panel chart: target retrieval and final decision metrics."],
        ["figures/main_result_bar_chart.pdf", "Chapter 6 Results", "Results and Diagnostic Analysis", "tables/main_result_table.md", "yes", "Use PDF in LaTeX if supported."],
        ["figures/threshold_sensitivity_plot.png", "Chapter 6 Robustness Checks", "Results and Diagnostic Analysis", "paper_materials/unknown_threshold_sensitivity.csv", "yes", "This plot is for Method 06."],
        ["figures/threshold_sensitivity_plot.pdf", "Chapter 6 Robustness Checks", "Results and Diagnostic Analysis", "paper_materials/unknown_threshold_sensitivity.csv", "yes", "Use PDF in LaTeX if supported."],
        ["figures/method_overview.mmd", "Chapter 4 Methods", "Methods", "corrected method design", "yes", "Render Mermaid to static figure if required by thesis template."],
    ]
    headers = ["file path", "suggested placement", "chapter", "data source", "completed", "manual check needed"]
    (PAPER_MATERIALS / "figure_table_checklist.md").write_text(
        "# Figure and Table Checklist\n\n" + markdown_table(headers, items) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    ensure_dirs()
    write_main_result_table()
    write_world_retrieval_table()
    write_decision_result_table()
    write_final_per_query_table()
    write_final_evaluation_protocol()
    write_final_mismatch_case_analysis()
    write_final_decision_summary()
    write_threshold_and_bootstrap()
    write_mermaid()
    write_plots()
    write_checklist()


if __name__ == "__main__":
    main()
