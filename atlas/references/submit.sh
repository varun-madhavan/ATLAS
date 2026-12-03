#!/bin/bash
# Central ATLAS SLURM compute script. The orchestrator invokes sbatch and passes
# the simulation directory as the only argument.

set -euo pipefail

SIM_DIR="${1:-}"
if [ -z "$SIM_DIR" ]; then
    echo "Usage: submit.sh <simulation_directory>" >&2
    exit 2
fi

cd "$SIM_DIR"

if [ -f "./atlas_submit_env.sh" ]; then
    # shellcheck source=/dev/null
    source "./atlas_submit_env.sh"
else
    echo "ERROR: atlas_submit_env.sh is missing in $SIM_DIR" >&2
    exit 1
fi

initialize_module_command() {
    if command -v module >/dev/null 2>&1; then
        return 0
    fi
    set +u
    for init_script in \
        "/etc/profile.d/modules.sh" \
        "/usr/share/lmod/lmod/init/bash" \
        "/usr/share/Modules/init/bash"; do
        if [ -f "$init_script" ]; then
            # shellcheck source=/dev/null
            source "$init_script"
            if command -v module >/dev/null 2>&1; then
                set -u
                return 0
            fi
        fi
    done
    set -u
    return 1
}

initialize_conda_base() {
    local env_name="${ATLAS_CONDA_ENV:-base}"
    local conda_sh="${ATLAS_CONDA_SH:-}"
    local candidate
    local status

    if [ -n "$conda_sh" ] && [ ! -f "$conda_sh" ]; then
        echo "Warning: ATLAS_CONDA_SH is set but not found: $conda_sh" >&2
        conda_sh=""
    fi

    if [ -z "$conda_sh" ]; then
        for candidate in \
            "${HOME:-}/miniconda3/etc/profile.d/conda.sh" \
            "${HOME:-}/anaconda3/etc/profile.d/conda.sh"; do
            if [ -n "$candidate" ] && [ -f "$candidate" ]; then
                conda_sh="$candidate"
                break
            fi
        done
    fi

    if [ -n "$conda_sh" ]; then
        set +u
        # shellcheck source=/dev/null
        source "$conda_sh"
        conda activate "$env_name"
        status=$?
        set -u
        return "$status"
    fi

    if command -v conda >/dev/null 2>&1; then
        set +u
        conda activate "$env_name"
        status=$?
        set -u
        return "$status"
    fi

    echo "ERROR: conda was not found; cannot activate '$env_name'" >&2
    return 1
}

if initialize_module_command; then
    module purge
    while IFS= read -r module_command; do
        [ -z "$module_command" ] && continue
        eval "$module_command" || echo "Warning: module command '$module_command' returned non-zero status $?" >&2
    done <<< "${ATLAS_MODULE_COMMANDS:-}"
fi

initialize_conda_base

# Apply calculator-specific threads/commands after module and conda setup.
eval "${ATLAS_JOB_ENVIRONMENT:-}"

echo "atlas job started at $(date)"
echo "working directory: $PWD"
echo "slurm job id: ${SLURM_JOB_ID:-unknown}"
echo "conda environment: ${CONDA_DEFAULT_ENV:-not active}"
echo "python executable: $(command -v python || true)"
echo "atlas requested parameters:"
echo "  job_name: ${ATLAS_JOB_NAME:-unknown}"
echo "  group_id: ${ATLAS_GROUP_ID:-unknown}"
echo "  calculation_path: ${ATLAS_CALCULATION_PATH:-unknown}"
echo "  requested_nodes: ${ATLAS_REQUESTED_NODES:-unknown}"
echo "  requested_ntasks_per_node: ${ATLAS_REQUESTED_NTASKS_PER_NODE:-unknown}"
echo "  requested_time_limit: ${ATLAS_REQUESTED_TIME_LIMIT:-unknown}"
echo "  projected_cpu_hours: ${ATLAS_PROJECTED_CPU_HOURS:-unknown}"
echo "  launch_mode: ${ATLAS_LAUNCH_MODE:-direct}"
echo "  mpi_launcher: ${ATLAS_MPI_LAUNCHER:-mpirun}"
echo "  command: ${ATLAS_COMMAND[*]:-unknown}"
echo "slurm allocation:"
echo "  SLURM_JOB_NAME: ${SLURM_JOB_NAME:-unknown}"
echo "  SLURM_NNODES: ${SLURM_NNODES:-unknown}"
echo "  SLURM_NTASKS_PER_NODE: ${SLURM_NTASKS_PER_NODE:-unknown}"
echo "  SLURM_NTASKS: ${SLURM_NTASKS:-unknown}"
echo "  SLURM_CPUS_PER_TASK: ${SLURM_CPUS_PER_TASK:-unknown}"
echo "  SLURM_JOB_PARTITION: ${SLURM_JOB_PARTITION:-unknown}"
echo "  SLURM_JOB_ACCOUNT: ${SLURM_JOB_ACCOUNT:-unknown}"

LAUNCH_MODE="${ATLAS_LAUNCH_MODE:-direct}"
MPI_LAUNCHER="${ATLAS_MPI_LAUNCHER:-mpirun}"
NTASKS="${SLURM_NTASKS:-${SLURM_NTASKS_PER_NODE:-1}}"

if ! declare -p ATLAS_COMMAND >/dev/null 2>&1; then
    echo "ERROR: ATLAS_COMMAND is missing" >&2
    exit 1
fi

if [ "${#ATLAS_COMMAND[@]}" -eq 0 ]; then
    echo "ERROR: ATLAS_COMMAND is empty" >&2
    exit 1
fi

case "$LAUNCH_MODE" in
    mpi)
        echo "execution command: $MPI_LAUNCHER -np $NTASKS ${ATLAS_COMMAND[*]}"
        exec "$MPI_LAUNCHER" -np "$NTASKS" "${ATLAS_COMMAND[@]}"
        ;;
    direct)
        echo "execution command: ${ATLAS_COMMAND[*]}"
        exec "${ATLAS_COMMAND[@]}"
        ;;
    *)
        echo "ERROR: unsupported ATLAS_LAUNCH_MODE '$LAUNCH_MODE'" >&2
        exit 1
        ;;
esac
