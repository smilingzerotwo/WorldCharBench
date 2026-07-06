# Figure and Table Checklist

| file path | suggested placement | chapter | data source | completed | manual check needed |
|---|---|---|---|---|---|
| tables/world_retrieval_table.md | Chapter 6 Results | Results and Diagnostic Analysis | paper_worldcharbench/results/t1-t10-multiimage/*ranking.csv; data/manifests/queries.json | yes | Primary table for target-world Top-K retrieval on t1--t7. |
| tables/world_retrieval_table.tex | Chapter 6 Results | Results and Diagnostic Analysis | paper_worldcharbench/results/t1-t10-multiimage/*ranking.csv; data/manifests/queries.json | yes | May need resizing in final LaTeX. |
| tables/decision_result_table.md | Chapter 6 Results | Results and Diagnostic Analysis | paper_worldcharbench/results/t1-t10-multiimage/*ranking.csv; data/manifests/queries.json | yes | Primary final-decision table: t1--t3 select world, t4--t10 reject. |
| tables/decision_result_table.tex | Chapter 6 Results | Results and Diagnostic Analysis | paper_worldcharbench/results/t1-t10-multiimage/*ranking.csv; data/manifests/queries.json | yes | May need resizing in final LaTeX. |
| tables/per_query_result_table.md | Chapter 6 Results or Appendix | Results and Diagnostic Analysis | paper_worldcharbench/results/t1-t10-multiimage/09*.csv; data/manifests/queries.json | yes | Per-query Method 06 final decision table. |
| tables/per_query_result_table.tex | Chapter 6 Results or Appendix | Results and Diagnostic Analysis | paper_worldcharbench/results/t1-t10-multiimage/09*.csv; data/manifests/queries.json | yes | Likely needs landscape or smaller font in final LaTeX. |
| paper_materials/compatibility_evaluation_summary.md | Chapter 6 Results | Results and Diagnostic Analysis | paper_worldcharbench/results/t1-t10-multiimage/09*.csv; data/manifests/queries.json | yes | Final decision summary under the user's task definition. |
| paper_materials/evaluation_protocol.md | Chapter 5 Experiments | Experiments | task definition and corrected metric design | yes | Use this to explain the two main tables and mismatch case analysis. |
| paper_materials/mismatch_case_analysis.md | Chapter 6 Results or Discussion | Results and Diagnostic Analysis | paper_worldcharbench/results/t1-t10-multiimage/09*.csv; data/manifests/queries.json | yes | Use as qualitative diagnostic analysis for t4--t7. |
| figures/main_result_bar_chart.png | Chapter 6 Results | Results and Diagnostic Analysis | tables/main_result_table.md | yes | Two-panel chart: target retrieval and final decision metrics. |
| figures/main_result_bar_chart.pdf | Chapter 6 Results | Results and Diagnostic Analysis | tables/main_result_table.md | yes | Use PDF in LaTeX if supported. |
| figures/threshold_sensitivity_plot.png | Chapter 6 Robustness Checks | Results and Diagnostic Analysis | paper_materials/unknown_threshold_sensitivity.csv | yes | This plot is for Method 06. |
| figures/threshold_sensitivity_plot.pdf | Chapter 6 Robustness Checks | Results and Diagnostic Analysis | paper_materials/unknown_threshold_sensitivity.csv | yes | Use PDF in LaTeX if supported. |
| figures/method_overview.mmd | Chapter 4 Methods | Methods | corrected method design | yes | Render Mermaid to static figure if required by thesis template. |
