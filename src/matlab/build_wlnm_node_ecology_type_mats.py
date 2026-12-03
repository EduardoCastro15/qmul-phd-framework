#!/usr/bin/env python3
"""Build the GATEWAy type annotations aligned to the existing WLNM MATs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


MATLAB_ROOT = Path(__file__).resolve().parent
DATA_ROOT = MATLAB_ROOT / "data"
RAW_CSV = (
    MATLAB_ROOT.parents[1] / "data/raw/283_3_Dataset/283_2_FoodWebDataBase_2018_12_10.csv"
)
SCHEMA_VERSION = "gateway_node_ecology_types_v1"
METABOLIC_TYPES = (
    "dead organic material", "detritus", "ectotherm vertebrate",
    "endotherm vertebrate", "heterotrophic bacteria", "heterotrophic fungi",
    "invertebrate", "other", "primary producer", "unknown",
)
INTERACTION_TYPES = (
    "bacterivorous", "detritivorous", "fungivorous", "herbivorous",
    "parasitic", "parasitoid", "predacious", "unknown",
)
MISSING = {"", "na", "n/a", "nan", "none", "-999", "unknown"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def category(value: str, vocabulary: tuple[str, ...]) -> str | None:
    value = value.strip().lower()
    if value in MISSING:
        return None
    if value not in vocabulary:
        raise ValueError(f"Unexpected category {value!r} in GATEWAy CSV")
    return value


def read_annotations(path: Path):
    metabolic = defaultdict(lambda: defaultdict(set))
    interaction = defaultdict(lambda: defaultdict(set))
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            web = row["foodweb.name"].strip()
            resource = row["res.taxonomy"].strip()
            consumer = row["con.taxonomy"].strip()
            for taxon, prefix in ((resource, "res"), (consumer, "con")):
                labels = metabolic[web][taxon]
                label = category(row[f"{prefix}.metabolic.type"], METABOLIC_TYPES)
                if label is not None:
                    labels.add(label)
            labels = interaction[web][resource, consumer]
            label = category(row["interaction.type"], INTERACTION_TYPES)
            if label is not None:
                labels.add(label)
    return metabolic, interaction


def taxon_key(value) -> str:
    while isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError("Expected one taxonomy label per MAT cell")
        value = value.item()
    return str(value).strip()


def build_web(source: Path, destination: Path, metabolic, interaction) -> dict:
    web = source.stem.removesuffix("_tax_mass").strip()
    fields = {key: value for key, value in loadmat(source).items() if not key.startswith("__")}
    ids = [taxon_key(value) for value in fields["taxonomy"].ravel(order="F")]
    n = len(ids)
    adjacency = fields["net"]
    if adjacency.shape != (n, n) or n != len(set(ids)) or "" in ids:
        raise ValueError(f"{source.name}: invalid taxonomy/adjacency alignment")
    if web not in interaction:
        raise ValueError(f"{source.name}: no matching GATEWAy foodweb.name")
    unmatched_taxa = set(ids) - metabolic[web].keys()
    if unmatched_taxa:
        raise ValueError(f"{source.name}: unmatched taxa {sorted(unmatched_taxa)}")

    node_channels = np.zeros((n, len(METABOLIC_TYPES)), dtype=np.uint8)
    metabolic_conflicts = 0
    for index, taxon in enumerate(ids):
        labels = metabolic[web][taxon]
        metabolic_conflicts += len(labels) > 1
        label = next(iter(labels)) if len(labels) == 1 else "unknown"
        node_channels[index, METABOLIC_TYPES.index(label)] = 1

    resources, consumers = adjacency.nonzero()
    pairs = np.array(
        [(i, j) for i, j in zip(resources, consumers) if i != j], dtype=np.int32
    ).reshape(-1, 2)
    edge_channels = np.zeros((len(pairs), len(INTERACTION_TYPES)), dtype=np.uint8)
    multi_type_pairs = 0
    for index, (i, j) in enumerate(pairs):
        key = (ids[i], ids[j])
        if key not in interaction[web]:
            raise ValueError(f"{source.name}: unmatched directed edge {key!r}")
        labels = interaction[web][key]
        multi_type_pairs += len(labels) > 1
        for label in labels or {"unknown"}:
            edge_channels[index, INTERACTION_TYPES.index(label)] = 1

    fields.update(
        node_ecology_types_schema=SCHEMA_VERSION,
        metabolic_type_one_hot=node_channels,
        interaction_type_pairs=pairs + 1,
        interaction_type_multi_hot=edge_channels,
    )
    savemat(destination, fields, do_compression=True)
    return {
        "Foodweb": source.stem,
        "OriginalMatSHA256": sha256(source),
        "EnrichedMatSHA256": sha256(destination),
        "Nodes": n,
        "KnownMetabolicTypeNodes": n - int(node_channels[:, -1].sum()),
        "ConflictingMetabolicTypeNodes": metabolic_conflicts,
        "DirectedEdgesWithoutLoops": len(pairs),
        "KnownInteractionTypeEdges": len(pairs) - int(edge_channels[:, -1].sum()),
        "MultiTypeEdges": multi_type_pairs,
    }


def build(raw_csv: Path, mat_dir: Path, cohort_csv: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    with cohort_csv.open(newline="", encoding="utf-8-sig") as handle:
        names = [row["Foodweb"] for row in csv.DictReader(handle)]
    if not names or len(set(names)) != len(names):
        raise ValueError("The cohort must contain unique MAT names")

    metabolic, interaction = read_annotations(raw_csv)
    raw_hash = sha256(raw_csv)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}.", dir=output_dir.parent) as tmp:
        stage = Path(tmp) / output_dir.name
        stage.mkdir()
        coverage = [
            build_web(mat_dir / f"{name}.mat", stage / f"{name}.mat", metabolic, interaction)
            for name in names
        ]
        with (stage / "coverage.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(coverage[0]))
            writer.writeheader()
            writer.writerows(coverage)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "raw_csv": raw_csv.name,
            "raw_csv_sha256": raw_hash,
            "foodweb_count": len(names),
            "foodweb_csv_sha256": sha256(cohort_csv),
            "orientation": "resource_to_consumer",
            "matlab_pair_index_base": 1,
            "metabolic_types": METABOLIC_TYPES,
            "interaction_types": INTERACTION_TYPES,
        }
        (stage / "DATA_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output_dir)
    print(f"Built {len(names)} enriched MATs in {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-csv", type=Path, default=RAW_CSV)
    parser.add_argument("--mat-dir", type=Path, default=DATA_ROOT / "foodwebs_mat")
    parser.add_argument("--cohort-csv", type=Path, default=DATA_ROOT / "foodwebs_mat/foodweb_metrics_ecosystem.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA_ROOT / "foodwebs_mat_node_ecology_types")
    args = parser.parse_args()
    build(args.raw_csv, args.mat_dir, args.cohort_csv, args.output_dir)


if __name__ == "__main__":
    main()
