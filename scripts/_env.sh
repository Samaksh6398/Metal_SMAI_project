# Sourced by every scripts/NN_*.sh. Runs from the repo root, in the active env (conda activate metal_viz), with nothing
# leaking in from ~/.local or ROS. Override any variable on the command line, e.g. JOBS=4 scripts/06_flights.sh pi
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export PYTHONNOUSERSITE=1 PYTHONPATH=          # ~/.local and ROS packages must not shadow the env's
export MUJOCO_GL=${MUJOCO_GL:-egl}             # offscreen rendering for headless runs (osmesa also works)
export NTHREADS=${NTHREADS:-2}                 # torch threads per process (all reported runs used 2)
PY=${PY:-python}
PY="$PY -W ignore"
OUT=${OUT:-rerun}                              # reproductions go here; results/ keeps what the slides used
JOBS=${JOBS:-$(( $(nproc) > 3 ? $(nproc) - 2 : 1 ))}
mkdir -p "$OUT"

run() { echo "+ $*" >&2; "$@"; }

# main <default stages...> -- "$@": run the stages named on the command line (or "all" = the defaults), in order
main() {
    local defaults=() s
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do defaults+=("$1"); shift; done
    shift
    local todo=("$@")
    if [ ${#todo[@]} -eq 0 ]; then
        sed -n '2,/^source/p' "$0" | grep '^#' | sed 's/^# \{0,1\}//'; exit 1
    fi
    [ "${todo[0]}" = all ] && todo=("${defaults[@]}")
    for s in "${todo[@]}"; do
        declare -F "stage_$s" > /dev/null || { echo "unknown stage: $s (stages: ${defaults[*]})" >&2; exit 2; }
        echo "=== $s ($(date +%H:%M))" >&2
        "stage_$s"
    done
}
