"""Summarize the discarded first exact-density BEGE-EGARCH search (2026-12-20).

That search ran before the large-shape route of BEGE_density_exact.py and
without the variance band. Its collected diagnostics were moved to
/scratch/hs3370/Inflation_Dynamics/BEGE_GARCH/BEGE_EGARCH/repo_results_exact_unbanded/
(raw output beside them in output_<frequency>_2026-10-20_exact_unbanded). Writes
outputs/egarch_first_exact_search.json for the density evaluation (BEGE_Density_Exact.md).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from common import OUTPUT_DIR

SOURCE = Path("/scratch/hs3370/Inflation_Dynamics/BEGE_GARCH/BEGE_EGARCH/repo_results_exact_unbanded")
LOG_SHAPE_CAP = 50.0


def main():
    out = {}
    for frequency, folder in (("quarterly", "results_exact"), ("monthly", "results_exact_monthly")):
        d = pd.read_csv(SOURCE / folder / "selection_diagnostics.csv")
        at_cap = d.selection_shape_max >= 0.99 * math.exp(LOG_SHAPE_CAP)
        best = d[d.selection_eligible == True].sort_values("loglik", ascending=False).groupby("mean_type").head(1)
        out[frequency] = dict(
            draws=int(len(d)),
            draws_at_log_shape_cap=int(at_cap.sum()),
            max_loglik=float(d.loglik.max()),
            min_loglik_of_cap_draws=float(d.loglik[at_cap].min()),
            min_path_max_cond_var_of_cap_draws=float(d.selection_cond_var_max[at_cap].min()),
            best_per_mean_at_cap=int((best.selection_shape_max >= 0.99 * math.exp(LOG_SHAPE_CAP)).sum()),
            means=int(best.mean_type.nunique()),
        )
    (OUTPUT_DIR / "egarch_first_exact_search.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
