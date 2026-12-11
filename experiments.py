"""
In-depth evaluation of the three parts:
- Min and LRU are simulated on Zipf request sequences for every combination of
  alpha, repository size and cache size, with RUNS runs per combination.
- For every combination we compute the mean hit rate and its 95% confidence interval.
- The LRU simulation is compared with the Che approximation, both for the global
  hit rate and for the hit probability of every content.
"""
import os
import csv
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fast_policies import min_policy_fast, lru_policy_fast
from che_approximation import zipf_popularity, che_approximation


# Parameters of the subject
ALPHAS = [0.8, 1.0, 1.2]
REPO_SIZES = [100, 1000, 10000]
CACHE_RATIOS = [0.01, 0.10, 0.20]
RUNS = 10
Z = 1.96  # 95% confidence

# The first 10% of every sequence only fills the cache and is not counted:
# Che describes the cache in steady state, not while it is still empty.
WARMUP_RATIO = 0.10

RESULTS_DIR = "results"


def num_requests(R):
    # on average at least 10 requests per content
    return max(10000, 10 * R)


def generate_requests(R, alpha, size, rng):
    """
    Same as the example of Appendix 2, with a seeded generator so that
    every run can be reproduced.
    """
    ranked_items = np.arange(1, R + 1)
    probs = zipf_popularity(R, alpha)
    return rng.choice(ranked_items, size=size, p=probs, replace=True).tolist()


def confidence_interval(values):
    """
    IC = mean +/- z * sigma / sqrt(n)  (Appendix 1)
    Returns (mean, half width).
    """
    values = np.array(values)
    mean = values.mean()
    sigma = values.std(ddof=1)
    return mean, Z * sigma / np.sqrt(len(values))


def to_array(item_dict, R):
    arr = np.zeros(R)
    for item, count in item_dict.items():
        arr[item - 1] = count
    return arr


def run_combination(alpha, R, ratio, seed):
    C = max(1, round(ratio * R))
    n = num_requests(R)
    warmup = int(WARMUP_RATIO * n)

    hit_rates = {"Min": [], "LRU": []}
    item_hits = {"Min": np.zeros(R), "LRU": np.zeros(R)}
    item_requests = np.zeros(R)

    for run in range(RUNS):
        rng = np.random.default_rng(seed + run)
        sequence = generate_requests(R, alpha, n, rng)

        # same sequence for both policies, so the comparison is fair
        for name, policy in (("Min", min_policy_fast), ("LRU", lru_policy_fast)):
            requests, hits = policy(sequence, C, warmup=warmup)
            hit_rates[name].append(sum(hits.values()) / sum(requests.values()))
            item_hits[name] += to_array(hits, R)
        item_requests += to_array(requests, R)

    che_items, che_hit = che_approximation(R, C, alpha, verbose=False)

    # hit probability of every content over all the runs (nan if never requested)
    per_item = {"Che": che_items}
    with np.errstate(divide="ignore", invalid="ignore"):
        for name in ("Min", "LRU"):
            per_item[name] = item_hits[name] / item_requests

    return C, hit_rates, che_hit, per_item


def plot_global(summary):
    fig, axes = plt.subplots(len(REPO_SIZES), len(ALPHAS), figsize=(13, 11), sharey=True)
    x = [r * 100 for r in CACHE_RATIOS]

    for i, R in enumerate(REPO_SIZES):
        for j, alpha in enumerate(ALPHAS):
            ax = axes[i][j]
            for name, style in (("Min", "o-"), ("LRU", "s-")):
                means = [summary[(alpha, R, r)][name][0] * 100 for r in CACHE_RATIOS]
                errs = [summary[(alpha, R, r)][name][1] * 100 for r in CACHE_RATIOS]
                ax.errorbar(x, means, yerr=errs, fmt=style, capsize=4, label=f"{name} (simulation)")
            che = [summary[(alpha, R, r)]["Che"] * 100 for r in CACHE_RATIOS]
            ax.plot(x, che, "k--", label="Che (LRU)")

            ax.set_title(f"R = {R}, alpha = {alpha}")
            ax.set_xticks(x)
            ax.grid(alpha=0.3)
            if i == len(REPO_SIZES) - 1:
                ax.set_xlabel("Cache size (% of R)")
            if j == 0:
                ax.set_ylabel("Hit rate (%)")

    axes[0][0].legend()
    fig.suptitle(f"Hit rate of Min and LRU ({RUNS} runs, 95% CI) and Che approximation")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "hit_rate_global.png"), dpi=120)
    plt.close(fig)


def plot_per_item(R, per_item_results):
    fig, axes = plt.subplots(len(ALPHAS), len(CACHE_RATIOS), figsize=(13, 11), sharey=True)
    ranks = np.arange(1, R + 1)

    for i, alpha in enumerate(ALPHAS):
        for j, ratio in enumerate(CACHE_RATIOS):
            ax = axes[i][j]
            C, per_item = per_item_results[(alpha, ratio)]
            ax.plot(ranks, per_item["Min"], ".", ms=3, alpha=0.5, label="Min (simulation)")
            ax.plot(ranks, per_item["LRU"], ".", ms=3, alpha=0.5, label="LRU (simulation)")
            ax.plot(ranks, per_item["Che"], "k-", lw=1.5, label="Che h(n)")

            ax.set_xscale("log")
            ax.set_title(f"alpha = {alpha}, C = {C}")
            ax.grid(alpha=0.3)
            if i == len(ALPHAS) - 1:
                ax.set_xlabel("Content rank n")
            if j == 0:
                ax.set_ylabel("Hit probability")

    axes[0][0].legend(markerscale=3)
    fig.suptitle(f"Hit probability of every content, R = {R}")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, f"hit_rate_per_item_R{R}.png"), dpi=120)
    plt.close(fig)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary = {}
    rows = []
    seed = 0

    print(f"{'alpha':>5} {'R':>6} {'C':>5} | {'Min (%)':>15} | {'LRU (%)':>15} | {'Che (%)':>7} | Che in LRU CI")
    print("-" * 82)

    for R in REPO_SIZES:
        per_item_results = {}
        for alpha in ALPHAS:
            for ratio in CACHE_RATIOS:
                C, hit_rates, che_hit, per_item = run_combination(alpha, R, ratio, seed)
                seed += RUNS

                min_ci = confidence_interval(hit_rates["Min"])
                lru_ci = confidence_interval(hit_rates["LRU"])
                inside = abs(che_hit - lru_ci[0]) <= lru_ci[1]
                summary[(alpha, R, ratio)] = {"Min": min_ci, "LRU": lru_ci, "Che": che_hit}
                per_item_results[(alpha, ratio)] = (C, per_item)

                print(f"{alpha:>5} {R:>6} {C:>5} | "
                      f"{min_ci[0] * 100:6.2f} +/- {min_ci[1] * 100:4.2f} | "
                      f"{lru_ci[0] * 100:6.2f} +/- {lru_ci[1] * 100:4.2f} | "
                      f"{che_hit * 100:7.2f} | {'yes' if inside else 'no'}")

                for name, (mean, half) in (("Min", min_ci), ("LRU", lru_ci)):
                    rows.append([alpha, R, C, name, mean, mean - half, mean + half])
                rows.append([alpha, R, C, "Che", che_hit, che_hit, che_hit])

        plot_per_item(R, per_item_results)

    with open(os.path.join(RESULTS_DIR, "summary.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha", "R", "cache_size", "policy", "hit_rate", "ci_low", "ci_high"])
        writer.writerows(rows)

    plot_global(summary)
    print(f"\nResults saved in '{RESULTS_DIR}/'")


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"Total time: {time.time() - start:.1f} s")
