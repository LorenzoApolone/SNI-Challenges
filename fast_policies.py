import heapq
from collections import OrderedDict


def min_policy_fast(jobs_queue, size, warmup=0):
    """
    Optimized version of min_policy (same results, see benchmark.py).
    - The original version calls 'item not in jobs' and 'jobs.index(item)' for every
      item of the cache at every eviction: each call scans the remaining sequence,
      so one eviction costs O(cache size * sequence length).
    - Here the sequence is scanned once backwards to know, for every position i,
      the position of the next request of the same item (next_req[i]).
    - The cache is a dict item -> position of its next request, and a max-heap
      (negative positions) gives the item requested furthest in the future in
      O(log N). Old heap entries are skipped when popped (lazy deletion).
    - Requests before 'warmup' are served but not counted.
    Returns (item_requests, item_hits) like min_policy.
    """
    n = len(jobs_queue)
    never = n  # position used for items that are never requested again

    next_req = [never] * n
    seen = {}
    for i in range(n - 1, -1, -1):
        job = jobs_queue[i]
        next_req[i] = seen.get(job, never)
        seen[job] = i

    cache = {}
    heap = []
    item_requests = {}
    item_hits = {}

    for i, job in enumerate(jobs_queue):
        hit = job in cache

        if not hit and len(cache) >= size:
            # pop until we find an entry that is still valid
            while True:
                neg_pos, item = heapq.heappop(heap)
                if cache.get(item) == -neg_pos:
                    break
            del cache[item]

        cache[job] = next_req[i]
        heapq.heappush(heap, (-next_req[i], job))

        if i >= warmup:
            item_requests[job] = item_requests.get(job, 0) + 1
            if hit:
                item_hits[job] = item_hits.get(job, 0) + 1

    return item_requests, item_hits


def lru_policy_fast(jobs_queue, size, warmup=0):
    """
    Optimized version of lru_policy (same results, see benchmark.py).
    - With a list, 'job in cache', remove() and pop(0) are O(cache size).
    - OrderedDict keeps the same order (least recently used first, most recently
      used last) but lookup, move_to_end() and popitem() are O(1).
    - Requests before 'warmup' are served but not counted.
    Returns (item_requests, item_hits) like lru_policy.
    """
    cache = OrderedDict()
    item_requests = {}
    item_hits = {}

    for i, job in enumerate(jobs_queue):
        hit = job in cache

        if hit:
            cache.move_to_end(job)
        else:
            if len(cache) >= size:
                cache.popitem(last=False)
            cache[job] = True

        if i >= warmup:
            item_requests[job] = item_requests.get(job, 0) + 1
            if hit:
                item_hits[job] = item_hits.get(job, 0) + 1

    return item_requests, item_hits
