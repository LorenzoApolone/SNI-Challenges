# SNI_Challenges

Mini project: Evaluation and Analysis of Caching Policies.

- `main.py`: Part 1 (Min policy) and Part 2 (LRU policy). For each policy it prints the
  hit and miss rate, and the number of requests, hits and hit probability of every element.
- `che_approximation.py`: Part 3, Che approximation for LRU (Zipf popularity, Newton-Raphson
  to find t_C, hit rate h(n) of each object).

Requirements: `numpy`

```
python3 main.py
python3 che_approximation.py
```
