```{raw:typst}
#set page(margin: auto)
```

# BEGE results with the stabilized density (superseded 2026-12-21)

On 2026-12-21 the user replaced the BEGE results estimated with the stabilized (saddlepoint-guarded) density by the results estimated with the exact density (`BEGE_GARCH/BEGE_Density/BEGE_density_exact.py`). The exact density is now the default, and every BEGE estimator imposes the variance band during estimation. This archive keeps the superseded report and the summary-level results:

- `Inflation-Dynamics.pdf`: the report built on 2026-12-19 from the stabilized-density results.
- `BEGE_GARCH/model_selection/`: the AIC/BIC model selection (`README.md`, `README_monthly.md`, `results/`, `results_monthly/`). The density evaluation (`BEGE_GARCH/BEGE_Density/BEGE_Density_Exact.md`, written by `BEGE_GARCH/BEGE_Density/new_method_test/write_exact_appendix.py`) reads these tables for its paired comparison of the two densities.
- `BEGE_GARCH/<specification>/`: each specification's README and its `best_model.md` and `best_loglik_with_se.csv` (also `constant_bege_initial_shapes_by_mean.csv` for Constant BEGE), quarterly (`results/`) and monthly (`results_monthly/`).

The complete stabilized-density result folders (all estimations, by-mean CSVs, diagnostics) are in git commit `6d826e4` (2026-12-19), where they are identical to these files. The raw per-seed output is on scratch, in `/scratch/hs3370/Inflation_Dynamics/BEGE_GARCH/<specification>/output_<frequency>_2026-10-20`; scratch has no backup and purges old files.

These estimates used the same data vintage (2026-10-20), effective samples, mean processes, random starts and admissibility checks as the current results. Only the density differs, except for BEGE-EGARCH, whose current search also imposes the variance band during estimation. Every estimate here lies inside the variance band.
