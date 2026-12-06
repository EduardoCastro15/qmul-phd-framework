#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode="${1:-}"
output_root="${2:-}"
model="${3:-traits}"
train_ratio="${4:-90}"
if [[ $# -lt 2 || $# -gt 4 || ( "$mode" != pilot && "$mode" != full ) || "$output_root" != /* || \
      ( "$model" != traits && "$model" != substructures ) || \
      ! "$train_ratio" =~ ^[1-9]0$ || ( "$model" == traits && "$train_ratio" != 90 ) ]]; then
    echo "Usage: bash launch_wlnm_pr_curve_audit.sh {pilot|full} /absolute/output/root [traits|substructures] [10-90 in steps of 10; traits: 90 only]" >&2
    exit 64
fi
if [[ -e "$output_root" ]]; then
    echo "Choose a fresh output root: $output_root" >&2
    exit 73
fi
command -v sbatch >/dev/null

export WLNM_RUN_MODE="$mode"
export WLNM_OUTPUT_ROOT="$output_root"
export WLNM_MAT_FOLDER=data/foodwebs_mat
export WLNM_FOODWEB_CSV=data/foodwebs_mat/foodweb_metrics_ecosystem.csv
export WLNM_TRAIN_RATIO_RANGE="0.${train_ratio}"
export WLNM_NUM_EXPERIMENTS=100
export WLNM_K_RANGE=10
unset WLNM_EXPORT_AP WLNM_PR_CURVE_AREA_DIR
if [[ "$model" == traits ]]; then
    export WLNM_VERSION=WLNM_dir_neg_node_ecology
    export WLNM_PR_CURVE_AREA_DIR="$output_root/pr_curve_areas"
    template=sbatch_wlnm_dir_neg_node_ecology_array.sbatch
else
    export WLNM_VERSION=WLNM_dir_neg
    export WLNM_EXPORT_AP=true
    template=sbatch_wlnm_dir_neg_trophic100_array.sbatch
fi
if [[ "$mode" == pilot ]]; then
    export WLNM_EXPERIMENT_ID_LIST=1,2,3
    export WLNM_PARALLEL_WORKERS=3
    array=1,285,289
    resources=(--partition=compute --ntasks=4 --mem-per-cpu=8G --time=02:00:00)
else
    unset WLNM_EXPERIMENT_ID_LIST
    export WLNM_PARALLEL_WORKERS=32
    array=1-290%4
    resources=(--ntasks=33 --mem-per-cpu=4G)
fi

mkdir -p "$output_root/completion_markers" "$output_root/slurm"
job=$(sbatch --parsable --hold --export=ALL --job-name="WLNM_PR${train_ratio}_${model}_${mode}" --array="$array" \
    "${resources[@]}" --output="$output_root/slurm/%A_%a.out" --error="$output_root/slurm/%A_%a.err" \
    "$template")
printf 'Job %s is held. Model=%s Mode=%s TrainRatio=%s Array=%s CPUs=%s Output=%s\n' \
    "${job%%;*}" "$model" "$mode" "$train_ratio" "$array" "$((WLNM_PARALLEL_WORKERS + 1))" "$output_root"
