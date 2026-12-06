"""Validate WLNM average precision replays and plot the 90% trait-model curves."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


DATA = Path(__file__).resolve().parent / "data"
HISTORICAL = DATA / "result_wlnm_dir_neg_node_ecology_100x290_train10-90_Apocrita_20261109_193213"
AP = DATA / "result_wlnm_dir_neg_node_ecology_100x290_train10-90_prauc_ap_v1_Apocrita_20261117_211536"
SUBSTRUCTURES = DATA / "result_wlnm_dir_neg_roleonly_trophicv2_100x290_train10-90_Apocrita_20260910_011848"
PILOT = [1, 285, 289]
REPLAY_METRICS = [
    "Seed",
    "Precision", "Recall", "TestMCC", "ROC_AUC", "TestTP", "TestFP", "TestTN", "TestFN",
]
IDENTITY = [*REPLAY_METRICS, "PositiveSplitHash", "NegativeSplitHash"]
RECALL_EDGES = np.linspace(0, 1, 201)


def read_metrics(campaign, web, ids, *, substructures=False, train_ratio=90):
    variant = "wlnm_dir_neg" if substructures else "wlnm_dir_neg_node_ecology"
    name = f"{web}_results_random_{variant}.csv"
    csv = campaign / "prediction_scores_logs" / name
    identity = REPLAY_METRICS if substructures else IDENTITY
    columns = ["TrainRatio", "Threshold", "K", "ExperimentID", "PR_AUC", *identity]
    data = pd.read_csv(csv, usecols=columns)
    runs = data.loc[data.TrainRatio.eq(train_ratio) & data.Threshold.eq(0.5) & data.K.eq(10), columns]
    runs = runs[runs.ExperimentID.isin(ids)].set_index("ExperimentID").sort_index()
    if not np.array_equal(runs.index.to_numpy(), ids) or runs.isna().any().any():
        raise ValueError(f"{csv} has missing, duplicate or incomplete runs.")
    return runs


def campaign_selection(pilot):
    web_file = DATA / "foodwebs_mat/foodweb_metrics_ecosystem.csv"
    cohort = pd.read_csv(web_file, usecols=["Foodweb"])["Foodweb"]
    if len(cohort) != 290 or not cohort.is_unique:
        raise ValueError("Expected the original 290 unique food webs.")
    return (cohort.iloc[np.array(PILOT) - 1] if pilot else cohort, np.arange(1, 4 if pilot else 101))


def require_exports(replay, webs, folder, suffix):
    directory = replay / folder
    ready = [
        web for web in webs if (directory / f"{web}{suffix}").is_file()
        and (replay / "completion_markers" / f"{web}.complete").is_file()
    ]
    if len(ready) != len(webs):
        raise FileNotFoundError(
            f"Only {len(ready)} of {len(webs)} complete {folder} exports exist under {replay}. "
            "Finish the replay and sync its output before plotting."
        )
    return directory


def validate_substructures(replay, *, pilot=False, train_ratio=90):
    """Verify the historical scalar metrics and the separate AP exports."""
    replay = Path(replay)
    webs, ids = campaign_selection(pilot)
    directory = require_exports(replay, webs, "average_precision", ".csv")
    for web in webs:
        source = directory / f"{web}.csv"
        ap = pd.read_csv(source, usecols=["ExperimentID", "Seed", "AP"]).set_index("ExperimentID").sort_index()
        if not np.array_equal(ap.index.to_numpy(), ids) or not ap["AP"].between(0, 1).all():
            raise ValueError(f"Missing, duplicate or invalid AP rows in {source}.")
        old = read_metrics(SUBSTRUCTURES, web, ids, substructures=True, train_ratio=train_ratio)
        runs = read_metrics(replay, web, ids, substructures=True, train_ratio=train_ratio)
        different = [key for key in REPLAY_METRICS if not runs[key].eq(old[key]).all()]
        if different:
            raise ValueError(f"{web} differs from the historical campaign in {', '.join(different)}.")
        if not ap["Seed"].eq(runs["Seed"]).all():
            raise ValueError(f"AP exports and replay metrics have different seeds for {web}.")
        np.testing.assert_allclose(runs["PR_AUC"], old["PR_AUC"], rtol=0, atol=1e-8, err_msg=web)
    print(f"Verified AP and historical metric parity at {train_ratio}% for {len(webs) * len(ids):,} runs in {len(webs)} food webs.")


def validate_campaign(replay, *, pilot=False):
    """Return one area vector per method after validating every paired run."""
    replay = Path(replay)
    webs, ids = campaign_selection(pilot)
    directory = require_exports(replay, webs, "pr_curve_areas", ".mat")

    means = []
    for web in webs:
        source = directory / f"{web}.mat"
        arrays = loadmat(source)
        if not np.array_equal(arrays["experiment_id"].ravel(), ids):
            raise ValueError(f"Unexpected experiment IDs in {source}.")
        np.testing.assert_allclose(arrays["recall_edges"].ravel(), RECALL_EDGES, rtol=0, atol=1e-14)
        ap, historical, first = [arrays[name] for name in ("ap_area", "historical_area", "first_area")]
        if any(values.shape != (len(ids), 200) or not np.isfinite(values).all()
               or values.min() < -1e-12 for values in (ap, historical, first)):
            raise ValueError(f"Invalid recall-bin areas in {source}.")
        if np.any(first > ap + 1e-12):
            raise ValueError(f"The first interval exceeds the AP area in {source}.")

        old = read_metrics(HISTORICAL, web, ids)
        new = read_metrics(AP, web, ids)
        runs = read_metrics(replay, web, ids)
        for archive in (old, new):
            different = [column for column in IDENTITY if not runs[column].eq(archive[column]).all()]
            if different:
                raise ValueError(f"{web} differs from the archived runs in {', '.join(different)}.")
        if not np.array_equal(arrays["seed"].ravel(), runs["Seed"].to_numpy()):
            raise ValueError(f"Curve exports and replay metrics have different seeds for {web}.")
        for observed, archived in [
            (ap.sum(axis=1), new["PR_AUC"]), (ap.sum(axis=1), runs["PR_AUC"]),
            (historical.sum(axis=1), old["PR_AUC"]),
        ]:
            np.testing.assert_allclose(observed, archived, rtol=0, atol=1e-8, err_msg=web)
        means.append(np.stack([values.mean(axis=0) for values in (ap, historical, first)]))

    macro_areas = np.mean(means, axis=0)
    ap, historical, first = macro_areas.sum(axis=1)
    print(f"Verified {len(webs) * len(ids):,} runs in {len(webs)} food webs.")
    print(f"AP={ap:.9f}, historical PR-AUC={historical:.9f}, first interval={first:.9f}, "
          f"remaining difference={ap - historical - first:+.9f}")
    return macro_areas


def plot_campaign(replay, output_dir):
    import matplotlib.pyplot as plt

    macro_areas = validate_campaign(replay)
    ap_total, historical_total, first_total = macro_areas.sum(axis=1)
    remainder = ap_total - historical_total - first_total
    ap, historical, first = macro_areas / np.diff(RECALL_EDGES)
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 5.3), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.085, right=0.97, top=0.77, bottom=0.23, wspace=0.13)
        fig.suptitle("Where the average precision–recall area changes", y=0.97, fontsize=16, fontweight="bold")
        fig.text(0.5, 0.895, "WLNM with traits · 90% training · 290 food webs × 100 runs", ha="center")

        left.stairs(ap, RECALL_EDGES, fill=True, color="#1F78B4", alpha=0.24)
        left.stairs(ap, RECALL_EDGES, baseline=None, color="#1F78B4")
        left.set_title(f"Mean non-interpolated AP = {ap_total:.6f}", fontweight="bold")

        right.stairs(historical, RECALL_EDGES, fill=True, color="#D47620", alpha=0.28)
        right.stairs(historical, RECALL_EDGES, baseline=None, color="#D47620", label="Integrated area")
        right.stairs(
            historical + first, RECALL_EDGES, baseline=historical, fill=True,
            facecolor="#F2F3F5", edgecolor="#798392", hatch="////", linewidth=0.6,
            label=f"First interval omitted ({first_total:.3f})",
        )
        right.set_title(f"Mean historical PR-AUC = {historical_total:.6f}", fontweight="bold")
        right.legend(loc="lower right", frameon=False, fontsize=9)
        for ax in (left, right):
            ax.set(xlim=(0, 1), ylim=(0, 1.045), xlabel="Recall")
            ax.grid(color="#DCE0E5", linewidth=0.55, alpha=0.7)
            ax.set_axisbelow(True)
        left.set_ylabel("Mean precision contributing to area")
        fig.text(
            0.5, 0.103,
            f"Mean difference {ap_total - historical_total:+.6f} = "
            f"first interval {first_total:.6f} + remaining difference ({remainder:+.6f})",
            ha="center", fontsize=10,
        )
        fig.text(
            0.5, 0.055, "Equal weight per food web. Area averaged within 200 recall intervals.",
            ha="center", fontsize=10, color="#465365",
        )
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = output_dir / "wlnm_pr_curve_areas_macro_train90"
        fig.savefig(stem.with_suffix(".pdf"))
        fig.savefig(stem.with_suffix(".png"), dpi=210)
        plt.close(fig)
    return stem.with_suffix(".png")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--substructures", action="store_true")
    parser.add_argument("--train-ratio", type=int, choices=range(10, 91, 10), default=90)
    args = parser.parse_args()
    if args.substructures:
        validate_substructures(args.replay, pilot=args.pilot, train_ratio=args.train_ratio)
    else:
        if args.train_ratio != 90:
            parser.error("Train ratios other than 90 require --substructures.")
        validate_campaign(args.replay, pilot=args.pilot)
