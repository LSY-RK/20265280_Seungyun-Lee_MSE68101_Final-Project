"""Fixed and mixed UCB weights for matched ten-candidate batches."""
import numpy as np
import pandas as pd

from config import BUDGET, START, BATCH_SIZE, BATCH_DISTANCES, BATCH_POLICIES, fit_gp


def choose_batch(x, mean, sd, candidates, policy, min_distance):
    chosen = []
    used = np.zeros(len(x), dtype=bool)
    for kappa, count in policy:
        rank = candidates[np.argsort(-(mean + kappa * sd), kind="stable")]
        target_size = len(chosen) + count
        for row in rank:
            if used[row]:
                continue
            if min_distance and chosen and (np.linalg.norm(x[chosen] - x[row], axis=1) <= min_distance).any():
                continue
            used[row] = True
            chosen.append(int(row))
            if len(chosen) == target_size:
                break
        if len(chosen) != target_size:
            raise RuntimeError("Not enough candidates for fixed batch size.")
    return chosen

def select_batchwise(x, oracle, start, policy, min_distance, budget=BUDGET):
    selected = list(start)
    observed = [oracle(int(row)) for row in selected]
    available = np.ones(len(x), dtype=bool)
    available[selected] = False
    for _ in range(len(start), budget, BATCH_SIZE):
        gp = fit_gp(x[selected], observed)
        candidates = np.flatnonzero(available)
        mu, sigma = gp.predict(x[candidates], return_std=True)
        chosen = choose_batch(x, mu, sigma, candidates, policy, min_distance)
        selected.extend(chosen)
        available[chosen] = False
        observed.extend(oracle(row) for row in chosen)
    assert len(set(selected)) == budget
    return selected

def evaluate_batches(features, labels, seeds):
    records = []
    pool_maximum = labels.max()
    for seed in seeds:
        start = np.random.default_rng(seed).permutation(len(labels))[:START]
        for distance in BATCH_DISTANCES:
            for method, policy in BATCH_POLICIES.items():
                selected = select_batchwise(features, labels.__getitem__, start, policy, distance)
                measured = labels[selected]
                best = np.maximum.accumulate(measured)
                for query in range(START, BUDGET + 1, BATCH_SIZE):
                    value = best[query - 1]
                    records.append((seed, distance, method, query, value, bool(value == pool_maximum)))
        print(f"Batch seed {seed} finished", flush=True)
    return pd.DataFrame(records, columns=[
        "seed", "within_batch_min_distance", "policy", "queries", "best_j_mA_cm2",
        "measured_pool_maximum_found",
    ])
