# SNI_Challenges

Mini project: Evaluation and Analysis of Caching Policies.

The version submitted first (implementation of the three parts) is tagged
[`submission`](https://github.com/LorenzoApolone/SNI-Challenges/tree/submission).
The in-depth evaluation and the benchmark were added afterwards, with the help of AI tools.

## Files

- `main.py`: Part 1 (Min policy) and Part 2 (LRU policy). For each policy it prints the
  hit and miss rate, and the number of requests, hits and hit probability of every element.
- `che_approximation.py`: Part 3, Che approximation for LRU (Zipf popularity, Newton-Raphson
  to find t_C, hit rate h(n) of each object).
- `fast_policies.py`: optimized versions of Min and LRU, with exactly the same results
  (used for the experiments, where the original Min is too slow for R = 10000).
- `experiments.py`: in-depth evaluation of the three parts.
- `benchmark.py`: execution time of the original policies against the optimized ones.

Requirements: `numpy`, `matplotlib`

```
python3 main.py
python3 che_approximation.py
python3 experiments.py
python3 benchmark.py
```

Results (CSV and plots) are saved in `results/`.

## In-depth evaluation

Parameters (from the subject):

- Zipf alpha: 0.8, 1.0, 1.2
- repository size R: 100, 1000, 10000
- cache size: 1%, 10%, 20% of R
- 10 runs per combination, 95% confidence interval: mean +/- 1.96 * sigma / sqrt(n)

Choices not fixed by the subject:

- every run uses max(10000, 10 * R) requests, so on average at least 10 requests per content
- the first 10% of the requests only fill the cache and are not counted (warm up), because
  Che describes the cache in steady state
- Min and LRU are run on the same sequence in every run, so the comparison is fair
- seeds are fixed, so the results can be reproduced

Output:

- `results/summary.csv`: mean hit rate and confidence interval for every combination and policy
- `results/hit_rate_global.png`: hit rate as a function of the cache size, Min / LRU / Che
- `results/hit_rate_per_item_R{100,1000,10000}.png`: hit probability of every content (by rank),
  simulations compared with Che h(n)

### Observations

- Min is always better than LRU, as expected since it knows the future requests. The gap is
  larger when alpha is small (popularity less concentrated): for R = 1000 and a 10% cache,
  62.8% for Min against 37.7% for LRU with alpha = 0.8, and 86.4% against 75.7% with alpha = 1.2.
- The hit rate grows with the cache size and with alpha. For the same cache ratio it also grows
  with R, because the cache contains more popular contents in absolute terms.
- With a cache of a single element (R = 100, 1%) Min and LRU give the same result: the only
  element in the cache is always the one replaced, so the two policies make the same choices.
- The Che approximation is very close to the LRU simulation: in 20 of the 27 combinations it is
  inside the 95% confidence interval. Outside the C = 1 cases the difference is always below
  0.35 percentage points; the largest differences (up to 0.7 points) are for C = 1, where the
  approximation is known to be less precise.
- Per content, the LRU simulation follows the h(n) curve of Che. The points of the less popular
  contents are more spread because they receive few requests.
- The confidence intervals are narrow (below 0.5 points), so 10 runs are enough to
  distinguish the policies clearly.

## Benchmark

`benchmark.py` compares the original policies of `main.py` with `fast_policies.py`
(R = 1000, alpha = 0.8, best of 3 executions). Before timing, it checks that both versions
give the same hits for every element.

- **Min**: the original version calls `item not in jobs` and `jobs.index(item)` for every element
  of the cache at each eviction, scanning the rest of the sequence. The fast version computes the
  position of the next request of every element once (one backward pass) and keeps the cache in a
  max-heap ordered by next request. Speedup: about 135x with 100 elements in cache, growing with
  the cache size (16x with 10 elements, 400x with 500), because the original cost is proportional
  to the cache size while the fast one is almost independent of it.
- **LRU**: the list version has O(C) `in`, `remove()` and `pop(0)`; the OrderedDict version is O(1).
  For very small caches the list is slightly faster (0.7x with 10 elements), from 50 elements
  the OrderedDict wins, up to 13x with 500 elements.

Output: `results/benchmark.csv`, `results/benchmark.png`.
