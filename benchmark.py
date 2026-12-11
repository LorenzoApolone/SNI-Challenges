"""
Benchmark of the original policies (main.py) against the optimized ones
(fast_policies.py):
- execution time when the sequence length grows (fixed cache size)
- execution time when the cache size grows (fixed sequence length)
Every measure is the best of REPEATS executions (less sensitive to noise).
Before timing, we check that both versions give exactly the same hits per item.
"""
import os
import csv
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from main import min_policy, lru_policy
from fast_policies import min_policy_fast, lru_policy_fast
from che_approximation import zipf_popularity


R = 1000
ALPHA = 0.8
REPEATS = 3
SEQ_LENGTHS = [2500, 5000, 10000, 20000]   # with cache size FIXED_CACHE
FIXED_CACHE = 100
CACHE_SIZES = [10, 50, 100, 200, 500]       # with FIXED_LENGTH requests
FIXED_LENGTH = 10000

RESULTS_DIR = "results"

VERSIONS = {
    "Min original": lambda s, c: min_policy(s, c, verbose=False),
    "Min fast": lambda s, c: min_policy_fast(s, c),
    "LRU original": lambda s, c: lru_policy(s, c, verbose=False),
    "LRU fast": lambda s, c: lru_policy_fast(s, c),
}


def best_time(func, sequence, size):
    best = float("inf")
    for _ in range(REPEATS):
        start = time.perf_counter()
        func(sequence, size)
        best = min(best, time.perf_counter() - start)
    return best


def check_same_results(sequence, size):
    assert VERSIONS["Min original"](sequence, size) == VERSIONS["Min fast"](sequence, size)
    assert VERSIONS["LRU original"](sequence, size) == VERSIONS["LRU fast"](sequence, size)


def run(sequences, sizes, label, x_values, rows):
    times = {name: [] for name in VERSIONS}
    for x, sequence, size in zip(x_values, sequences, sizes):
        check_same_results(sequence, size)
        line = f"{label} = {x:>6} |"
        for name, func in VERSIONS.items():
            t = best_time(func, sequence, size)
            times[name].append(t)
            rows.append([label, x, name, t])
            line += f" {name}: {t:8.4f} s |"
        print(line)
    return times


def plot(ax, x_values, times, xlabel):
    for name, style in (("Min original", "o-"), ("Min fast", "o--"),
                        ("LRU original", "s-"), ("LRU fast", "s--")):
        ax.plot(x_values, times[name], style, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Execution time (s)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng = np.random.default_rng(42)
    probs = zipf_popularity(R, ALPHA)
    items = np.arange(1, R + 1)
    rows = []

    print(f"R = {R}, alpha = {ALPHA}, best of {REPEATS} runs\n")

    print(f"Sequence length (cache size = {FIXED_CACHE}):")
    sequences = [rng.choice(items, size=n, p=probs).tolist() for n in SEQ_LENGTHS]
    times_len = run(sequences, [FIXED_CACHE] * len(SEQ_LENGTHS), "length", SEQ_LENGTHS, rows)

    print(f"\nCache size ({FIXED_LENGTH} requests):")
    sequence = rng.choice(items, size=FIXED_LENGTH, p=probs).tolist()
    times_cache = run([sequence] * len(CACHE_SIZES), CACHE_SIZES, "cache", CACHE_SIZES, rows)

    print("\nSpeedup of the fast version (original time / fast time):")
    for policy in ("Min", "LRU"):
        sp_len = [o / f for o, f in zip(times_len[f"{policy} original"], times_len[f"{policy} fast"])]
        sp_cache = [o / f for o, f in zip(times_cache[f"{policy} original"], times_cache[f"{policy} fast"])]
        print(f"{policy}: length {SEQ_LENGTHS} -> " + ", ".join(f"{s:.1f}x" for s in sp_len))
        print(f"{policy}: cache  {CACHE_SIZES} -> " + ", ".join(f"{s:.1f}x" for s in sp_cache))

    with open(os.path.join(RESULTS_DIR, "benchmark.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["varying", "value", "version", "time_s"])
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot(axes[0], SEQ_LENGTHS, times_len, f"Sequence length (cache size = {FIXED_CACHE})")
    plot(axes[1], CACHE_SIZES, times_cache, f"Cache size ({FIXED_LENGTH} requests)")
    fig.suptitle(f"Original vs optimized policies (R = {R}, alpha = {ALPHA})")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "benchmark.png"), dpi=120)
    plt.close(fig)
    print(f"\nResults saved in '{RESULTS_DIR}/'")


if __name__ == "__main__":
    main()
