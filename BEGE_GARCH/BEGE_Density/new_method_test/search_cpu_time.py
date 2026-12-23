"""CPU time of the BEGE random searches with the stabilized and the exact density.

For every specification and frequency, the seed jobs whose output files make up the raw
search (on scratch, `output_<frequency>_<vintage>` and `..._exact`) are found from the SGE
logs in `job-outs/*/id_*/`: each log names the CSV it saved, and when a file was saved by
several jobs the last one counts. Their CPU and wall-clock times come from the SGE accounting
file. The stabilized search ran as a six-mean job and a later Zero-mean job per seed; the
exact search runs all seven means in one job per seed. Writes outputs/search_cpu_time.csv.

    python3 search_cpu_time.py
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pandas as pd

from common import OUTPUT_DIR

SCRATCH = Path("/scratch/hs3370/Inflation_Dynamics/BEGE_GARCH")
VINTAGE = "2026-10-20"
ACCOUNTING = Path(os.environ.get("SGE_ROOT", "/opt/n1ge")) / "default/common/accounting"
CACHE = SCRATCH / "accounting_hs3370.txt"
SPECS = {
    "Constant_BEGE": "Constant BEGE", "Symmetric_BEGE": "Symmetric BEGE", "BadGood_BEGE": "BadGood BEGE",
    "InflationDeflation_BEGE": "Inflation-Deflation BEGE", "Full_BEGE": "Full BEGE",
    "ConstantP_BEGE": "Constant-p BEGE", "ConstantN_BEGE": "Constant-n BEGE", "BEGE_EGARCH": "BEGE-EGARCH",
    "SymmetricP_BEGE": "Symmetric-p BEGE", "PositiveOnlyP_BEGE": "Positive-only-p BEGE",
}
SAVED = re.compile(r"[Ss]aved .*?to:? (\S+\.csv)")


def accounting() -> pd.DataFrame:
    """The user's finished jobs: number, failed flag, exit status, wall clock, slots, CPU."""
    if not CACHE.exists() or CACHE.stat().st_mtime < ACCOUNTING.stat().st_mtime - 3600:
        user = os.environ.get("USER", "hs3370")
        with open(CACHE, "w") as out:
            subprocess.run(["awk", "-F:", f'$4=="{user}" && $6>=8900000 {{print $6":"$12":"$13":"$14":"$35":"$37}}',
                            str(ACCOUNTING)], stdout=out, check=True)
    acc = pd.read_csv(CACHE, sep=":", header=None, names=["job", "failed", "exit", "wall", "slots", "cpu"])
    return acc.drop_duplicates("job", keep="last").set_index("job")


def seed_jobs(output_dir: Path) -> dict[str, int]:
    """Saved CSV name -> job number of the last job that saved it."""
    saved: dict[str, int] = {}
    for log in sorted(output_dir.glob("job-outs/*/id_*/*.o[0-9]*")):
        job = int(log.suffix.lstrip(".o"))
        for path in SAVED.findall(log.read_text(errors="replace")):
            name = Path(path).name
            saved[name] = max(saved.get(name, 0), job)
    return saved


def main():
    acc = accounting()
    rows = []
    for folder, label in SPECS.items():
        for frequency in ("quarterly", "monthly"):
            for density, suffix in (("stabilized", ""), ("exact", "_exact")):
                out = SCRATCH / folder / f"output_{frequency}_{VINTAGE}{suffix}"
                if not out.is_dir():
                    continue
                jobs = sorted(set(seed_jobs(out).values()))
                found = acc.reindex(jobs).dropna()
                rows.append(dict(
                    specification=label, folder=folder, frequency=frequency, density=density,
                    files=len(seed_jobs(out)), jobs=len(jobs), jobs_accounted=len(found),
                    failed_or_nonzero_exit=int(((found.failed != 0) | (found["exit"] != 0)).sum()),
                    cpu_hours=found.cpu.sum() / 3600, wall_hours_max=found.wall.max() / 3600 if len(found) else None,
                    slots=",".join(str(int(s)) for s in sorted(found.slots.unique())),
                ))
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "search_cpu_time.csv", index=False, float_format="%.4f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
