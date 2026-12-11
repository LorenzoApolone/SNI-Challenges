import numpy as np

def zipf_popularity(N, alpha):
    """
    Computes the Zipf popularity distribution q(n) for N objects.
    """
    ranks = np.arange(1, N + 1)
    weights = 1.0 / (ranks ** alpha)
    return weights / np.sum(weights)


def find_tc_newton_raphson(q, C, t0=1.0, tol=1e-6, max_iter=1000):
    """
    Finds the characteristic time t_C using the Newton-Raphson method.
    - Solves f(t_C) = sum(1 - exp(-q * t_C)) - C = 0.
    - Uses vectorized NumPy operations for both f(t) and its derivative f'(t).
    """
    t_c = t0

    for _ in range(max_iter):
        exp_term = np.exp(-q * t_c)
        
        # Function f(t_C) and its first derivative f'(t_C)
        f_val = np.sum(1.0 - exp_term) - C
        f_prime = np.sum(q * exp_term)

        # Avoid division by zero if derivative becomes too small
        if f_prime == 0:
            break

        # Newton-Raphson update step
        t_next = t_c - (f_val / f_prime)

        # Stop when the change is below the specified tolerance
        if abs(t_next - t_c) < tol:
            return t_next

        t_c = t_next

    return t_c


def che_approximation(N, C, alpha, verbose=True):
    """
    Estimates per-item hit rates h(n) and the overall cache hit rate
    using the Che approximation for an LRU cache.
    """
    # 1. Compute popularity distribution q(n)
    q = zipf_popularity(N, alpha)

    # 2. Find the characteristic time t_C
    # Using C as the initial guess t0 ensures fast and safe convergence
    t_c = find_tc_newton_raphson(q, C, t0=float(C))

    # 3. Compute hit rates h(n) for each object and overall hit probability
    hit_rates = 1.0 - np.exp(-q * t_c)
    overall_hit_rate = np.sum(q * hit_rates)

    if verbose:
        print("--- CHE APPROXIMATION (LRU) ---")
        print(f"Characteristic time (t_C): {t_c:.4f}")
        print(f"Estimated Cache Hit: {overall_hit_rate * 100:.2f}%")
        print(f"Estimated Cache Miss: {(1.0 - overall_hit_rate) * 100:.2f}%")

    return hit_rates, overall_hit_rate


# Example usage (e.g., N=1000 items, Cache size C=10% of N, alpha=1.0)
if __name__ == "__main__":
    N = 1000
    C = int(0.10 * N)
    alpha = 1.0

    che_approximation(N, C, alpha)