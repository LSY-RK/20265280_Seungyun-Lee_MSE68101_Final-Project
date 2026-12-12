"""Sequential GP-UCB and matched random search."""
import numpy as np
import pandas as pd

from config import BUDGET, START, SEQUENTIAL_KAPPA, fit_gp


def select_with_gp(features, oracle, start, budget=BUDGET):
    """Fit only to revealed labels and score the remaining composition rows."""
    selected = list(start)
    observed = [oracle(int(row)) for row in selected]
    available = np.ones(len(features), dtype=bool)
    available[selected] = False

    for _ in range(len(start), budget):
        gp = fit_gp(features[selected], observed)
        candidates = np.flatnonzero(available)
        mean, sd = gp.predict(features[candidates], return_std=True)
        next_row = int(candidates[np.argmax(mean + SEQUENTIAL_KAPPA * sd)])
        selected.append(next_row)
        available[next_row] = False
        observed.append(oracle(next_row))
    return selected


def evaluate_sequential(features, labels, seeds):
    records = []
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(len(labels))
        gp_rows = select_with_gp(features, labels.__getitem__, order[:START])
        for method, rows in (("GP-UCB", gp_rows), ("Random", order[:BUDGET])):
            if len(set(rows)) != BUDGET:
                raise RuntimeError("A candidate was queried more than once.")
            observed = labels[rows]
            for query, row, value, best in zip(
                range(1, BUDGET + 1), rows, observed, np.maximum.accumulate(observed)
            ):
                records.append((method, seed, query, row, value, best))
        print(f"Sequential seed {seed} finished", flush=True)
    return pd.DataFrame(records, columns=[
        "method", "seed", "query", "row_index", "current_density", "best_current_density",
    ])


