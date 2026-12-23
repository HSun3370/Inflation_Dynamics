#!/bin/bash
# Scheduler helpers for the Columbia CBS Research Grid, sourced by the BEGE submit scripts.
#
# The Grid runs Sun Grid Engine behind the grid_run wrapper (CBS_ResearchComputing_2023.md):
#   grid_run --grid_submit=batch --grid_ncpus=N --grid_mem=M [--grid_hold=IDS] /abs/path/job.sh
# becomes "qsub -cwd -V -b y -pe threaded N -l h_vmem=M/N ...", which means:
#   * #$ directives inside job scripts are ignored, so every resource request goes on the command line;
#   * --grid_mem is the TOTAL memory of the job, split evenly across its cores;
#   * the job name is the basename of the job script;
#   * SGE writes <job name>.o<job id> / .e<job id> into the directory grid_run is called from;
#   * --grid_hold takes comma-separated job ids and releases once they finish, whatever their exit status;
#   * regular jobs may run up to 480 hours, so there is no wall-time request.

# Directory whose python3 runs the jobs: the private env built from requirements.txt with
#   conda create -p ~/.conda/envs/inflation_dynamics -c conda-forge --override-channels python=3.12 pip
#   ~/.conda/envs/inflation_dynamics/bin/python -m pip install -r requirements.txt
PYTHON_ENV_BIN="${PYTHON_ENV_BIN:-${HOME}/.conda/envs/inflation_dynamics/bin}"

# Intermediate output (raw per-seed CSVs, job logs, generated job scripts) lives on /scratch,
# which has no backup and purges old files; collected results stay under each model's results/.
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/$(whoami)/Inflation_Dynamics}"

python_setup_block() {
    cat <<EOF
export PATH="${PYTHON_ENV_BIN}:\${PATH}"
# One BLAS/OpenMP thread per process: on 128-core hosts the default thread pools of the
# main process and its start workers reserve enough virtual memory to exceed h_vmem.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
echo "Python: \$(command -v python3) (\$(python3 --version 2>&1)), NSLOTS=\${NSLOTS:-unset}"
EOF
    # A BEGE seed job restricted to some mean processes (e.g. BEGE_MEAN_TYPES=zero) writes
    # draw_<seed>_<means>.csv beside the full search's seed files; the collector merges both.
    if [ -n "${BEGE_MEAN_TYPES:-}" ]; then
        printf 'export BEGE_MEAN_TYPES=%q\n' "${BEGE_MEAN_TYPES}"
    fi
    # Every job states its density. The exact density (BEGE_density_exact.py) is compiled
    # by Numba; each job keeps its compiled cache in its own temporary folder, since
    # hundreds of jobs share the repo.
    printf 'export BEGE_DENSITY=%q\n' "${BEGE_DENSITY}"
    if [ "${BEGE_DENSITY}" = "exact" ]; then
        printf '%s\n' 'export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/bege_numba_cache_${JOB_ID:-$$}"'
    fi
}

# BEGE likelihood density, read by BEGE_density.BEGE_log_density:
#   exact       closed form with the certified Tricomi-U evaluator of BEGE_density_exact.py;
#               the default and the committed results (user decision 2026-12-21);
#   stabilized  guarded closed form of BEGE_density.py, used for the results reported
#               before 2026-12-21 (archived in Archive/StabilizedDensity_20261221).
# Raw output on /scratch: output_<frequency>_<vintage>_exact (exact) or
# output_<frequency>_<vintage> (stabilized; the folders of the earlier searches).
# Collected results: results/ and results_monthly/ (exact) or results_stabilized/ and
# results_stabilized_monthly/ (stabilized), so the two densities never mix.
BEGE_DENSITY="${BEGE_DENSITY:-exact}"

# bege_density_tag: raw-output folder suffix of the selected density ("_exact" or "").
bege_density_tag() {
    case "${BEGE_DENSITY}" in
        exact) printf '_exact\n' ;;
        stabilized) printf '\n' ;;
        *) printf "BEGE_DENSITY must be exact or stabilized, not '%s'.\n" "${BEGE_DENSITY}" >&2; return 1 ;;
    esac
}

# bege_results_tag: collected-results folder suffix of the selected density ("" or "_stabilized").
bege_results_tag() {
    case "${BEGE_DENSITY}" in
        exact) printf '\n' ;;
        stabilized) printf '_stabilized\n' ;;
        *) printf "BEGE_DENSITY must be exact or stabilized, not '%s'.\n" "${BEGE_DENSITY}" >&2; return 1 ;;
    esac
}

# bege_results_dir SCRIPT_DIR FREQUENCY
# Collected BEGE results folder: results/ for quarterly, results_monthly/ for monthly
# (results_stabilized/ and results_stabilized_monthly/ when BEGE_DENSITY=stabilized).
bege_results_dir() {
    local tag
    tag=$(bege_results_tag) || return 1
    case "$2" in
        quarterly) printf '%s\n' "$1/results${tag}" ;;
        monthly) printf '%s\n' "$1/results${tag}_monthly" ;;
        *) printf "FREQUENCY must be quarterly or monthly, not '%s'.\n" "$2" >&2; return 1 ;;
    esac
}

# bege_data_vintage PROJECT_ROOT
# Data vintage date from DataSummary/data_vintage.json; it names the raw-output folder so a
# data update never resumes from, or collects, seed files estimated on an older vintage.
bege_data_vintage() {
    sed -n 's/^ *"vintage": *"\([^"]*\)".*/\1/p' "$1/DataSummary/data_vintage.json"
}

# grid_submit_batch LOG_DIR JOB_SCRIPT NCPUS MEM [HOLD_JOB_IDS]
# Submits JOB_SCRIPT as a batch job from LOG_DIR and prints the SGE job id.
grid_submit_batch() {
    local log_dir="$1"
    local job_script="$2"
    local ncpus="$3"
    local mem="$4"
    local hold="${5:-}"
    local grid_args=(--grid_submit=batch "--grid_ncpus=${ncpus}" "--grid_mem=${mem}")
    if [ -n "${hold}" ]; then
        grid_args+=("--grid_hold=${hold}")
    fi

    if [ ! -x "${PYTHON_ENV_BIN}/python3" ]; then
        printf 'No python3 in PYTHON_ENV_BIN=%s; build the env from requirements.txt first.\n' "${PYTHON_ENV_BIN}" >&2
        return 1
    fi

    chmod +x "${job_script}"
    local reply
    if ! reply=$(cd "${log_dir}" && grid_run "${grid_args[@]}" "${job_script}" 2>&1); then
        printf 'grid_run failed for %s:\n%s\n' "${job_script}" "${reply}" >&2
        return 1
    fi

    local job_id
    job_id=$(printf '%s\n' "${reply}" | sed -n 's/^Your job \([0-9][0-9]*\) .*has been submitted.*/\1/p')
    if [ -z "${job_id}" ]; then
        printf 'Could not read a job id from the grid_run reply for %s:\n%s\n' "${job_script}" "${reply}" >&2
        return 1
    fi
    printf '%s\n' "${job_id}"
}

# grid_python_now MEM SCRIPT [ARGS...]
# Runs a Python script now on a worker node (interactive grid_run) instead of the login node.
grid_python_now() {
    local mem="$1"
    shift
    grid_run "--grid_mem=${mem}" "${PYTHON_ENV_BIN}/python3" -u "$@"
}
