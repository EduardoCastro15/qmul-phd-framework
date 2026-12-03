#!/bin/bash

set -euo pipefail

mode="${1:-}"
variant="${2:-baseline}"
if [[ $# -gt 2 || ( "$mode" != "smoke" && "$mode" != "full" ) ]]; then
    echo "Usage: $0 smoke|full [baseline|interaction_types|metabolic_types]" >&2
    exit 64
fi

version="WLNM_dir_neg_node_ecology"
node_dim=70
masking_protocol="binary_and_weighted_candidate_mask_v1"
case "$variant" in
    baseline)
        input_dim=160
        default_mat_folder="data/foodwebs_mat"
        ;;
    interaction_types)
        input_dim=880
        masking_protocol="binary_weighted_and_interaction_candidate_mask_v1"
        ;;
    metabolic_types)
        node_dim=170
        input_dim=260
        ;;
    *)
        echo "ERROR: Unknown WLNM variant: $variant" >&2
        exit 64
        ;;
esac
if [[ "$variant" != "baseline" ]]; then
    version+="_${variant}"
    default_mat_folder="data/foodwebs_mat_node_ecology_types"
fi
version_key=$(printf '%s' "$version" | tr '[:upper:]' '[:lower:]')
mat_folder="${WLNM_MAT_FOLDER:-$default_mat_folder}"

matlab_dir="$(pwd -P)"
project_root="$(cd ../.. && pwd -P)"
template="sbatch_wlnm_dir_neg_node_ecology_array.sbatch"
foodweb_csv="data/foodwebs_mat/foodweb_metrics_ecosystem.csv"
result_base="${WLNM_RESULT_BASE:-data}"
slurm_log_dir="${project_root}/slurm_logs"
source_commit="${WLNM_SOURCE_COMMIT:-$(git rev-parse --short=10 HEAD 2>/dev/null || echo unknown)}"
timestamp="$(date +%Y%m%d_%H%M%S)"

for required in "$template" "$foodweb_csv"; do
    [[ -f "$required" ]] || { echo "ERROR: Missing ${required}" >&2; exit 66; }
done

full_foodweb_count=$(( $(wc -l < "$foodweb_csv") - 1 ))
if [[ "$full_foodweb_count" -ne 290 ]]; then
    echo "ERROR: Expected 290 food webs, found ${full_foodweb_count}." >&2
    exit 65
fi

first_foodweb=$(python3 -c '
import csv, sys
with open(sys.argv[1], newline="", encoding="utf-8-sig") as handle:
    print(next(csv.DictReader(handle))["Foodweb"])
' "$foodweb_csv")
if [[ "$first_foodweb" != "SF1M2_tax_mass" ]]; then
    echo "ERROR: Smoke task 1 must resolve SF1M2_tax_mass, got ${first_foodweb}." >&2
    exit 65
fi

if [[ "$variant" != "baseline" ]]; then
    if [[ ! -f "$mat_folder/DATA_MANIFEST.json" ]]; then
        echo "ERROR: Missing $mat_folder/DATA_MANIFEST.json. Run python3 build_wlnm_node_ecology_type_mats.py first." >&2
        exit 66
    fi
    data_provenance=$(python3 - "$mat_folder" "$foodweb_csv" <<'PY'
import csv
import hashlib
import json
import sys
from pathlib import Path

folder, cohort = map(Path, sys.argv[1:])
manifest = json.loads((folder / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
if manifest["schema_version"] != "gateway_node_ecology_types_v1":
    raise SystemExit(f"Invalid type schema in {folder}")
if manifest["foodweb_csv_sha256"] != hashlib.sha256(cohort.read_bytes()).hexdigest():
    raise SystemExit(f"Type MATs in {folder} were built for a different food web list")
with cohort.open(newline="", encoding="utf-8-sig") as stream:
    names = [row["Foodweb"] for row in csv.DictReader(stream)]
if manifest["foodweb_count"] != len(names):
    raise SystemExit(f"Wrong number of food webs in {folder}/DATA_MANIFEST.json")
missing = [name for name in names if not (folder / f"{name}.mat").is_file()]
if missing:
    raise SystemExit(f"Missing type MATs in {folder}: {', '.join(missing)}")
print(f"TypeDataSchema={manifest['schema_version']}")
print(f"TypeDataSourceSHA256={manifest['raw_csv_sha256']}")
PY
)
fi

if [[ "$mode" == "smoke" ]]; then
    foodweb_count=1
    experiments=1
    workers=1
    ratios="0.60"
    array_spec="1-1%1"
    smoke_foodwebs="$first_foodweb"
    if [[ "$variant" != "baseline" ]]; then
        smoke_foodwebs="SF1M2_tax_mass,FloridaIslandE3_tax_mass,Weddell Sea_tax_mass"
        foodweb_count=3
        ratios="0.90"
        array_indices=$(python3 - "$foodweb_csv" "$smoke_foodwebs" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="", encoding="utf-8-sig") as stream:
    indices = {row["Foodweb"]: index for index, row in enumerate(csv.DictReader(stream), 1)}
print(",".join(str(indices[name]) for name in sys.argv[2].split(",")))
PY
)
        array_spec="${array_indices}%1"
    fi
    ratio_count=1
    expected_rows=1
    output_root="${result_base}/result_${version_key}_smoke_prauc_ap_v1_${timestamp}"
    resource_args=(--array="$array_spec" --ntasks=2 --partition=compute --mem-per-cpu=4G --time=02:00:00)
else
    foodweb_count=290
    experiments=100
    # Apocrita highmem provides at most 64 CPUs on one node. Reserve one
    # process for the MATLAB client and use the remaining CPUs as workers.
    workers="${WLNM_PARALLEL_WORKERS:-63}"
    if [[ ! "$workers" =~ ^[1-9][0-9]?$ ]] || (( workers > 63 )); then
        echo "ERROR: WLNM_PARALLEL_WORKERS must be between 1 and 63." >&2
        exit 64
    fi
    ratios="0.10:0.10:0.90"
    ratio_count=9
    array_spec="1-290%4"
    expected_rows=900
    output_root="${result_base}/result_${version_key}_100x290_train10-90_prauc_ap_v1_Apocrita_${timestamp}"
    resource_args=(--array="$array_spec" --ntasks="$((workers + 1))")
fi

[[ ! -e "$output_root" ]] || {
    echo "ERROR: Output root already exists: ${output_root}" >&2
    exit 73
}
mkdir -p "$slurm_log_dir" "$output_root/completion_markers"

{
    echo "RunMode=${mode}"
    echo "Version=${version}"
    echo "NodeEcologyFeatureDim=${node_dim}"
    echo "ModelInputDim=${input_dim}"
    echo "TrainingEpochs=200"
    echo "MassPreprocessingProtocol=ln_train_subgraph_median_mean_std_v1"
    echo "TargetMaskingProtocol=${masking_protocol}"
    echo "NodeAlignmentProtocol=canonical_node_order_node_major_padding0_v1"
    echo "NegativeRoleSource=train_positive_adjacency_v1"
    echo "FoodWebCSV=${foodweb_csv}"
    echo "MatFolder=${mat_folder}"
    echo "ParallelWorkers=${workers}"
    if [[ "$variant" != "baseline" ]]; then
        printf '%s\n' "$data_provenance"
    fi
    if [[ "$mode" == "smoke" ]]; then
        echo "SmokeFoodWebs=${smoke_foodwebs}"
    fi
    echo "FoodWebs=${foodweb_count}"
    echo "NumExperiments=${experiments}"
    echo "TrainRatioRange=${ratios}"
    echo "SubgraphK=10"
    echo "ClassificationThreshold=0.50"
    echo "ThresholdMode=fixed"
    echo "ThresholdSweep=false"
    echo "PRAUCProtocol=average_precision_noninterpolated_v1"
    echo "NegativeEligibilityMode=role_only"
    echo "NegativePositiveRatio=2"
    echo "NegativeSamplingStrategy=uniform_without_replacement"
    echo "NegativeTopupPolicy=uniform_remaining_nonlinks"
    echo "NegativeMassEligibilityEnabled=false"
    echo "ExpectedModels=$((foodweb_count * experiments * ratio_count))"
    echo "ExpectedPredictionCSVs=${foodweb_count}"
    echo "ExpectedTerminalLogs=${foodweb_count}"
    echo "ExpectedCompletionMarkers=${foodweb_count}"
    echo "ExpectedRowsPerCSV=${expected_rows}"
    echo "SourceCommit=${source_commit}"
    echo "CreatedAt=$(date '+%Y-%m-%dT%H:%M:%S%z')"
    echo "SubmissionState=HOLD"
} > "${output_root}/RUN_MANIFEST.txt"

export WLNM_RUN_MODE="$mode"
export WLNM_VERSION="$version"
export WLNM_MAT_FOLDER="$mat_folder"
export WLNM_OUTPUT_ROOT="$output_root"
export WLNM_NUM_EXPERIMENTS="$experiments"
export WLNM_PARALLEL_WORKERS="$workers"
export WLNM_TRAIN_RATIO_RANGE="$ratios"
export WLNM_FOODWEB_CSV="$foodweb_csv"

job_name="NE_${mode}"
ledger_prefix="wlnm_node_ecology"
if [[ "$variant" != "baseline" ]]; then
    job_name="NE_${variant}_${mode}"
    ledger_prefix="$version_key"
fi
submission=$(sbatch --parsable --hold --chdir="$matlab_dir" \
    --output="${slurm_log_dir}/%x.%A_%a.out" \
    --error="${slurm_log_dir}/%x.%A_%a.err" \
    --job-name="$job_name" \
    --export=ALL "${resource_args[@]}" "$template")
job_id="${submission%%;*}"
if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
    echo "ERROR: Invalid sbatch response: ${submission}" >&2
    exit 70
fi

echo "JobID=${job_id}" >> "${output_root}/RUN_MANIFEST.txt"
submission_file="${slurm_log_dir}/${ledger_prefix}_${mode}_${timestamp}.tsv"
printf 'JobID\tRunMode\tOutputRoot\tScript\n' > "$submission_file"
printf '%s\t%s\t%s\t%s\n' "$job_id" "$mode" "$output_root" "$template" >> "$submission_file"

echo "Submitted ${mode} node-ecology array in HOLD state."
echo "Output root: ${output_root}"
echo "Submission ledger: ${submission_file}"
echo "Job ID: ${job_id}"
echo "Inspect manifest, then release with: scontrol release ${job_id}"
echo "After completion: python3 validate_wlnm_dir_neg_node_ecology_outputs.py ${output_root}"
