from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs" / "worldcompat_experiments" / "t1-t10"
MANIFESTS = ROOT / "data" / "manifests"
PAPER_MATERIALS = ROOT / "paper_materials"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"


METHODS = [
    ("01", "WorldDiffSim style-only", "eval_01_style.json", "Style-only baseline"),
    ("02", "VLM joint judge", "eval_02_joint.json", "Joint VLM prompt"),
    ("03", "VLM decomposed judge", "eval_03_decomposed.json", "Decomposed VLM style/semantic scoring"),
    ("04", "WorldDiffSim + VLM fusion", "eval_04_fusion.json", "Style-semantic fusion"),
    ("05", "Strict VLM split prompt", "eval_05_vlm_semantic_style.json", "Strict split-prompt ablation"),
    ("06", "WorldDiffSim + strict semantic fusion", "eval_06_worlddiffsim_semantic_fusion.json", "Strict semantic fusion ablation"),
    ("07", "WorldDiffSim Top-3 + VLM rerank", "eval_07_worlddiffsim_guided_vlm_semantic_reranking.json", "Top-3 candidate-reranking ablation"),
    ("08", "WorldDiffSim Top-5 + VLM rerank", "eval_08_worlddiffsim_top5_guided_vlm_reranking.json", "Current recommended pipeline"),
]


def ensure_dirs() -> None:
    for directory in [PAPER_MATERIALS, TABLES, FIGURES]:
        directory.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fmt(value: Any) -> str:
    if value is None:
        return "TODO"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value) if str(value) else "TODO"
    if math.isnan(number):
        return "TODO"
    return f"{number:.4f}"


def latex_escape(text: Any) -> str:
    s = str(text)
    replacements = {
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
    }
    for old, new in replacements.items():
        s = s.replace(old, new)
    return s


def markdown_table(headers: List[str], rows: List[List[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def latex_table(
    *,
    caption: str,
    label: str,
    headers: List[str],
    rows: List[List[Any]],
    alignment: str,
    tabularx: bool = False,
) -> str:
    env = r"tabularx}{\textwidth}" if tabularx else "tabular"
    begin = rf"\begin{{{env}}}{{{alignment}}}"
    end_env = "tabularx" if tabularx else "tabular"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        begin,
        r"\toprule",
        " & ".join(latex_escape(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(latex_escape(item) for item in row) + r" \\")
    lines.extend([r"\bottomrule", rf"\end{{{end_env}}}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main_results() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for method_id, method_name, eval_file, notes in METHODS:
        data = read_json(OUTPUTS / eval_file)
        rows.append(
            {
                "method_id": method_id,
                "method_name": method_name,
                "top1": None if data is None else data.get("top1_accuracy"),
                "top3": None if data is None else data.get("top3_accuracy"),
                "top5": None if data is None else data.get("top5_accuracy"),
                "mrr": None if data is None else data.get("mrr"),
                "unknown_rejection": None if data is None else data.get("unknown_rejection_accuracy"),
                "false_accept": None if data is None else data.get("false_acceptance_rate"),
                "auroc": None if data is None else data.get("auroc"),
                "notes": notes if data is not None else "MISSING eval JSON",
            }
        )
    return rows


def write_main_result_table() -> None:
    headers = [
        "method_id",
        "method_name",
        "Top-1",
        "Top-3",
        "Top-5",
        "MRR",
        "Unknown rejection",
        "False accept",
        "AUROC",
        "notes",
    ]
    rows = [
        [
            row["method_id"],
            row["method_name"],
            fmt(row["top1"]),
            fmt(row["top3"]),
            fmt(row["top5"]),
            fmt(row["mrr"]),
            fmt(row["unknown_rejection"]),
            fmt(row["false_accept"]),
            fmt(row["auroc"]),
            row["notes"],
        ]
        for row in main_results()
    ]
    (TABLES / "main_result_table.md").write_text(
        "# Main Result Table\n\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )
    (TABLES / "main_result_table.tex").write_text(
        latex_table(
            caption="Main pilot results on WorldCharBench.",
            label="tab:main-results",
            headers=headers,
            rows=rows,
            alignment="llrrrrrrrl",
        ),
        encoding="utf-8",
    )


def write_benchmark_overview_table() -> None:
    rows = [
        ["Candidate worlds", "10"],
        ["Reference images", "293"],
        ["References per world", "24 to 43, average 29.3"],
        ["Query cases", "10"],
        ["Compatible queries", "3"],
        ["Incompatible queries", "4"],
        ["Unknown queries", "3"],
        ["Mismatch distribution", "none = 3; style_mismatch = 1; attribute_mismatch = 1; scene_mismatch = 1; rule_mismatch = 1; open_world = 3"],
    ]
    headers = ["Item", "Value"]
    (TABLES / "benchmark_overview_table.md").write_text(
        "# Benchmark Overview Table\n\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )
    (TABLES / "benchmark_overview_table.tex").write_text(
        latex_table(
            caption="Overview of the WorldCharBench pilot benchmark.",
            label="tab:benchmark-overview",
            headers=headers,
            rows=rows,
            alignment="lX",
            tabularx=True,
        ),
        encoding="utf-8",
    )


def write_query_taxonomy_table() -> None:
    headers = [
        "query type",
        "definition",
        "diagnostic target",
        "example query",
        "expected challenge for style-only method",
        "expected challenge for VLM-based method",
    ]
    rows = [
        [
            "compatible",
            "The query matches the target world in visual style, character attributes, scene setting, and world rules.",
            "Positive world compatibility",
            "t1, t2, t3",
            "May confuse visually similar anime worlds.",
            "Must verify both visual and semantic compatibility without over-rejecting.",
        ],
        [
            "style_mismatch",
            "The target-world semantics are plausible, but the visual style is inconsistent.",
            "Visual style compatibility",
            "t4",
            "Should reject if style cues are inconsistent.",
            "May accept based on semantic/world-card cues despite style mismatch.",
        ],
        [
            "attribute_mismatch",
            "The style may be close, but clothing, weapons, body traits, or other character attributes conflict.",
            "Character attribute compatibility",
            "t5",
            "May accept due to similar style.",
            "Must inspect fine-grained character attributes.",
        ],
        [
            "scene_mismatch",
            "The character may be plausible, but the background or scene does not fit the target world.",
            "Scene/world setting compatibility",
            "t6",
            "May focus on the foreground character and ignore scene mismatch.",
            "Must reason about background and setting consistency.",
        ],
        [
            "rule_mismatch",
            "The image contains elements that violate basic fictional world rules.",
            "World-rule compatibility",
            "t7",
            "Cannot directly model fictional rules from style alone.",
            "Must connect visible elements to world-rule constraints.",
        ],
        [
            "open_world",
            "The query should not belong to any candidate world.",
            "Unknown rejection",
            "t8, t9, t10",
            "Nearest-neighbor style matching may force an incorrect world.",
            "Must reject rather than always assign a candidate world.",
        ],
    ]
    (TABLES / "query_taxonomy_table.md").write_text(
        "# Query Taxonomy Table\n\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )
    (TABLES / "query_taxonomy_table.tex").write_text(
        latex_table(
            caption="Diagnostic query taxonomy used in WorldCharBench.",
            label="tab:query-taxonomy",
            headers=headers,
            rows=rows,
            alignment="lXXXXX",
            tabularx=True,
        ),
        encoding="utf-8",
    )


def parse_markdown_table(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip().startswith("|")]
    if len(lines) < 3:
        return []
    headers = [cell.strip() for cell in lines[0].strip("|").split("|")]
    rows: List[Dict[str, str]] = []
    for line in lines[2:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) == len(headers):
            rows.append(dict(zip(headers, cells)))
    return rows


def write_per_query_table() -> None:
    source_rows = parse_markdown_table(PAPER_MATERIALS / "per_query_result_table.md")
    headers = [
        "query_id",
        "target_world",
        "query_type",
        "expected label",
        "WorldDiffSim Top-5 contains target?",
        "08 final decision",
        "correct?",
        "failure reason",
    ]
    rows: List[List[str]] = []
    for row in source_rows:
        rows.append(
            [
                row.get("query_id", "MISSING"),
                row.get("target_world", "MISSING"),
                row.get("query_type", "MISSING"),
                row.get("label", "MISSING"),
                row.get("target in Top-5?", "MISSING"),
                row.get("08 final decision", "MISSING"),
                row.get("correct?", "MISSING"),
                row.get("failure reason", "MISSING"),
            ]
        )
    if not rows:
        rows = [["MISSING", "MISSING", "MISSING", "MISSING", "MISSING", "MISSING", "MISSING", "MISSING"]]
    (TABLES / "per_query_result_table.md").write_text(
        "# Per-Query Result Table\n\n" + markdown_table(headers, rows) + "\n",
        encoding="utf-8",
    )
    (TABLES / "per_query_result_table.tex").write_text(
        latex_table(
            caption="Per-query diagnostic results for the current 08 pipeline.",
            label="tab:per-query-results",
            headers=headers,
            rows=rows,
            alignment="llllllll",
        ),
        encoding="utf-8",
    )


def write_mermaid_files() -> None:
    (FIGURES / "worlddiffsim_pipeline.mmd").write_text(
        """flowchart LR
    A["Query images"] --> C["Diffusion feature extraction"]
    B["World reference images"] --> C
    C --> D["Pairwise style similarity"]
    D --> E["Top-k aggregation"]
    E --> F["World style score"]
    F --> G["Candidate ranking"]
""",
        encoding="utf-8",
    )
    (FIGURES / "benchmark_pipeline.mmd").write_text(
        """flowchart LR
    A["Select candidate worlds"] --> B["Collect reference images"]
    B --> C["Build world cards"]
    C --> D["Design diagnostic queries"]
    D --> E["Assign labels"]
    E --> F["Run ranking and unknown rejection evaluation"]
""",
        encoding="utf-8",
    )
    (FIGURES / "method_overview.mmd").write_text(
        """flowchart TB
    Q["Query images + candidate worlds"]
    Q --> A["01 Style-only branch: WorldDiffSim ranking"]
    Q --> B["02 VLM joint branch: compatibility score"]
    Q --> C["03 Decomposed VLM branch: style score + semantic score"]
    A --> D["04 Fusion branch: normalized style score + VLM semantic score"]
    C --> D
    A --> E["07/08 Reranking branch: WorldDiffSim Top-k candidates"]
    C --> E
    E --> F["Final world decision or unknown rejection"]
""",
        encoding="utf-8",
    )


def parse_threshold_material() -> List[Dict[str, str]]:
    return parse_markdown_table(PAPER_MATERIALS / "unknown_threshold_sensitivity.md")


def make_plots() -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        (FIGURES / "plot_generation_TODO.md").write_text(
            f"TODO: matplotlib/numpy unavailable, so plots were not generated. Error: {exc}\n",
            encoding="utf-8",
        )
        return

    results = main_results()
    ids = [row["method_id"] for row in results]
    metrics = [
        ("Top-1", [row["top1"] for row in results]),
        ("Top-5", [row["top5"] for row in results]),
        ("Unknown rejection", [row["unknown_rejection"] for row in results]),
        ("False accept", [row["false_accept"] for row in results]),
    ]
    x = np.arange(len(ids))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colors = ["#4C78A8", "#59A14F", "#F28E2B", "#E15759"]
    for idx, (label, values) in enumerate(metrics):
        y = [float(v) if v is not None else np.nan for v in values]
        ax.bar(x + (idx - 1.5) * width, y, width, label=label, color=colors[idx])
    ax.set_title("Main Pilot Results on WorldCharBench")
    ax.set_xlabel("Method ID")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(ids)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "main_result_bar_chart.png", dpi=240)
    fig.savefig(FIGURES / "main_result_bar_chart.pdf")
    plt.close(fig)

    threshold_rows = parse_threshold_material()
    if not threshold_rows:
        (FIGURES / "threshold_sensitivity_plot_TODO.md").write_text(
            "TODO: `paper_materials/unknown_threshold_sensitivity.md` is missing or has no parseable table.\n",
            encoding="utf-8",
        )
        return
    required = [
        "threshold",
        "known-world Top-1",
        "unknown rejection",
        "false accept",
        "overall decision accuracy",
    ]
    if any(key not in threshold_rows[0] for key in required):
        (FIGURES / "threshold_sensitivity_plot_TODO.md").write_text(
            "TODO: threshold sensitivity table is missing one or more required columns: "
            + ", ".join(required)
            + "\n",
            encoding="utf-8",
        )
        return
    thresholds = [float(row["threshold"]) for row in threshold_rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for label, color in [
        ("known-world Top-1", "#4C78A8"),
        ("unknown rejection", "#59A14F"),
        ("false accept", "#E15759"),
        ("overall decision accuracy", "#F28E2B"),
    ]:
        ax.plot(thresholds, [float(row[label]) for row in threshold_rows], marker="o", label=label, color=color)
    ax.set_title("Unknown Threshold Sensitivity for the 08 Pipeline")
    ax.set_xlabel("Unknown threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "threshold_sensitivity_plot.png", dpi=240)
    fig.savefig(FIGURES / "threshold_sensitivity_plot.pdf")
    plt.close(fig)


def write_checklist() -> None:
    items = [
        ["tables/main_result_table.md", "Chapter 6 Results", "Results and Diagnostic Analysis", "outputs/worldcompat_experiments/t1-t10/eval_*.json; experiment_log.md", "yes", "Check whether all AUROC values should be shown in main text or appendix."],
        ["tables/main_result_table.tex", "Chapter 6 Results", "Results and Diagnostic Analysis", "outputs/worldcompat_experiments/t1-t10/eval_*.json; experiment_log.md", "yes", "May need resizing if the thesis template has narrow margins."],
        ["tables/benchmark_overview_table.md", "Chapter 3 Benchmark", "Benchmark Definition and Construction", "data/manifests; confirmed benchmark scale", "yes", "Verify final dataset scale before submission."],
        ["tables/benchmark_overview_table.tex", "Chapter 3 Benchmark", "Benchmark Definition and Construction", "data/manifests; confirmed benchmark scale", "yes", "Verify final dataset scale before submission."],
        ["tables/query_taxonomy_table.md", "Chapter 3 Benchmark", "Benchmark Definition and Construction", "query taxonomy from project design", "yes", "Definitions are paper-facing summaries; review wording."],
        ["tables/query_taxonomy_table.tex", "Chapter 3 Benchmark", "Benchmark Definition and Construction", "query taxonomy from project design", "yes", "May need resizing due to long text."],
        ["tables/per_query_result_table.md", "Chapter 6 Results or Appendix", "Results and Diagnostic Analysis", "paper_materials/per_query_result_table.md", "yes", "t2 is marked as key failure; check if table should move to appendix."],
        ["tables/per_query_result_table.tex", "Chapter 6 Results or Appendix", "Results and Diagnostic Analysis", "paper_materials/per_query_result_table.md", "yes", "Likely needs landscape or smaller font in final LaTeX."],
        ["figures/main_result_bar_chart.png", "Chapter 6 Results", "Results and Diagnostic Analysis", "outputs/worldcompat_experiments/t1-t10/eval_*.json", "yes", "Check visual size in final PDF."],
        ["figures/main_result_bar_chart.pdf", "Chapter 6 Results", "Results and Diagnostic Analysis", "outputs/worldcompat_experiments/t1-t10/eval_*.json", "yes", "Use PDF for thesis if LaTeX supports it."],
        ["figures/threshold_sensitivity_plot.png", "Chapter 6 Robustness Checks", "Results and Diagnostic Analysis", "paper_materials/unknown_threshold_sensitivity.md", "yes", "Check if threshold sweep should be appendix instead."],
        ["figures/threshold_sensitivity_plot.pdf", "Chapter 6 Robustness Checks", "Results and Diagnostic Analysis", "paper_materials/unknown_threshold_sensitivity.md", "yes", "Use PDF for thesis if LaTeX supports it."],
        ["figures/worlddiffsim_pipeline.mmd", "Chapter 4 Methods", "Methods", "method design", "yes", "Render Mermaid to image if final thesis requires static figure."],
        ["figures/benchmark_pipeline.mmd", "Chapter 3 Benchmark", "Benchmark Definition and Construction", "benchmark construction plan", "yes", "Render Mermaid to image if final thesis requires static figure."],
        ["figures/method_overview.mmd", "Chapter 4 Methods", "Methods", "method design and experiment lines 01-08", "yes", "Render Mermaid to image if final thesis requires static figure."],
    ]
    headers = ["file path", "suggested placement", "chapter", "data source", "completed", "manual check needed"]
    (PAPER_MATERIALS / "figure_table_checklist.md").write_text(
        "# Figure and Table Checklist\n\n" + markdown_table(headers, items) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    ensure_dirs()
    write_main_result_table()
    write_benchmark_overview_table()
    write_query_taxonomy_table()
    write_per_query_table()
    write_mermaid_files()
    make_plots()
    write_checklist()


if __name__ == "__main__":
    main()
