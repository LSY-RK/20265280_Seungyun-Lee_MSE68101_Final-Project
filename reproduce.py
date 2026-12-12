"""Reproduce the sequential and batch OER benchmarks in one command."""
import argparse
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from batch import evaluate_batches
from config import ROOT, SEEDS, START, load_pool
from sequential import evaluate_sequential


def summarize_sequential(log, maximum):
    report = log.assign(found_pool_maximum=log.best_current_density.eq(maximum))
    return report.groupby(["method", "query"], sort=False).agg(
        mean_best_j_mA_cm2=("best_current_density", "mean"),
        sd_best_j_mA_cm2=("best_current_density", "std"),
        exact_max_hits=("found_pool_maximum", "sum"),
    ).reset_index()


def summarize_batches(log):
    return log.groupby(["within_batch_min_distance", "policy", "queries"], sort=False).agg(
        mean_best_j_mA_cm2=("best_j_mA_cm2", "mean"),
        sd_best_j_mA_cm2=("best_j_mA_cm2", "std"),
        exact_max_hits=("measured_pool_maximum_found", "sum"),
    ).reset_index()


def plot_sequential(curves, maximum, folder):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method, color in (("GP-UCB", "#135E63"), ("Random", "#9B4B2B")):
        d = curves.loc[curves.method.eq(method)]
        ax[0].step(d["query"], d.mean_best_j_mA_cm2, where="post", label=method, color=color)
        ax[1].step(d["query"], d.exact_max_hits, where="post", label=method, color=color)
    ax[0].axhline(maximum, color="0.55", linestyle=":")
    ax[0].set_ylabel("Mean best current density (mA cm⁻²)")
    ax[1].set_ylabel("Runs reaching the pool maximum")
    for panel in ax:
        panel.set_xlabel("Measurements queried")
        panel.legend(frameon=False)
    fig.savefig(folder / "sequential_comparison.png", dpi=180)
    plt.close(fig)


def plot_batch(curves, folder):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    panels = [(0, "No composition spacing"), (0.05, "Common within-batch spacing")]
    for panel, (distance, title) in zip(ax, panels):
        block = curves.loc[curves.within_batch_min_distance.eq(distance)]
        for method, color in (("Mixed 5/0.1", "#135E63"), ("Fixed 2", "#9B4B2B")):
            d = block.loc[block.policy.eq(method)]
            panel.plot(d.queries, d.mean_best_j_mA_cm2, marker="o", ms=3, label=method, color=color)
        panel.set(xlabel="Measurements queried", title=title)
        panel.legend(frameon=False)
    ax[0].set_ylabel("Mean best current density (mA cm⁻²)")
    fig.savefig(folder / "batch_kappa_comparison.png", dpi=180)
    plt.close(fig)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--quick", action="store_true", help="Run only seed 0 for a smoke test.")
    seeds = SEEDS[:1] if args.parse_args().quick else SEEDS
    folder = ROOT / ("results_quick" if len(seeds) == 1 else "results")
    folder.mkdir(exist_ok=True)
    x, y = load_pool()
    maximum = y.max()
    print(f"Pool: {len(y):,} measured rows", flush=True)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        sequential = evaluate_sequential(x, y, seeds)
        batches = evaluate_batches(x, y, seeds)
    paired = sequential[sequential["query"].le(START)].pivot(
        index=["seed", "query"], columns="method", values="row_index"
    )
    if not paired["GP-UCB"].eq(paired.Random).all():
        raise RuntimeError("GP-UCB and random search must start from the same rows.")

    seq = summarize_sequential(sequential, maximum)
    batch = summarize_batches(batches)
    cutoff = np.quantile(y, .95)
    hits = sequential[
        sequential["query"].le(50) & sequential.best_current_density.ge(cutoff)
    ].groupby(["method", "seed"])["query"].min()
    first_hits = hits.unstack("method").reindex(index=seeds, columns=["GP-UCB", "Random"])
    top5 = pd.DataFrame({
        "hits_by_query_50": first_hits.count(),
        "median_first_query_through_50": first_hits.fillna(51).median().where(
            first_hits.count() > len(seeds) / 2
        ),
    }).rename_axis("method")
    top5.to_csv(folder / "sequential_top5_at_50.csv")
    sequential.to_csv(folder / "sequential_query_log.csv", index=False)
    batches.to_csv(folder / "batch_per_seed.csv", index=False)
    seq.to_csv(folder / "sequential_summary.csv", index=False, float_format="%.8f")
    batch.to_csv(folder / "batch_summary.csv", index=False, float_format="%.8f")
    plot_sequential(seq, maximum, folder)
    plot_batch(batch, folder)

    print(f"Measured pool maximum: {maximum:.4f} mA cm^-2")
    print(f"Top-five-percent cutoff: {cutoff:.4f} mA cm^-2")
    print(f"Sequential benchmark over {len(seeds)} seed(s):")
    print(seq[seq["query"].isin((50, 100))].round(4).to_string(index=False))
    print(top5.to_string())
    batch_30 = batch[batch.queries.eq(30)].pivot(
        index="within_batch_min_distance", columns="policy", values="mean_best_j_mA_cm2"
    )
    for distance, row in batch_30.iterrows():
        print(f"Batch gain at query 30 (distance {distance:g}): "
              f"{row['Mixed 5/0.1'] - row['Fixed 2']:+.4f} mA cm^-2")
    counts = batch[batch.queries.eq(100) & batch.within_batch_min_distance.eq(0)].set_index("policy")
    print(f"Batch exact-max counts at query 100 (no spacing): "
          f"{counts.loc['Mixed 5/0.1', 'exact_max_hits']}/{len(seeds)} mixed, "
          f"{counts.loc['Fixed 2', 'exact_max_hits']}/{len(seeds)} fixed at 2")
    print(f"Output: {folder}")


if __name__ == "__main__":
    main()
