from collections import deque

def min_policy(jobs_queue, size):
    """
    Implements the Min (Belady) caching policy.
    - 'deque' is used to efficiently pop incoming requests from the front in O(1) time.
    - 'set' is used for the cache to guarantee unique items and fast O(1) lookups.
    """
    jobs = deque(jobs_queue)
    cache = set()
    cache_hit = 0
    total_requests = len(jobs_queue)

    while jobs: 
        job = jobs.popleft()
        
        # Case 1: Cache Hit (item is already in the cache)
        if job in cache: 
            cache_hit += 1
            
        # Case 2: Cache Miss with available space (insert directly)
        elif len(cache) < size: 
            cache.add(job)
            
        # Case 3: Cache Miss when full (evict the item needed furthest in the future)
        else: 
            farthest_item = None
            max_distance = -1

            for item in cache:
                if item not in jobs:
                    farthest_item = item
                    break
                else:
                    distance = jobs.index(item)
                    if distance > max_distance:
                        max_distance = distance
                        farthest_item = item

            cache.remove(farthest_item)
            cache.add(job)

    cache_miss = total_requests - cache_hit
    hit_percentage = (cache_hit / total_requests) * 100
    miss_percentage = (cache_miss / total_requests) * 100

    print("--- MIN POLICY ---")
    print(f"Cache Hit: {hit_percentage:.2f}%")
    print(f"Cache Miss: {miss_percentage:.2f}%\n")


def lru_policy(jobs_queue, size):
    """
    Implements the Least Recently Used (LRU) caching policy.
    - 'deque' is used to pop incoming requests from the front in O(1) time.
    - 'list' is used for the cache (instead of a set) to preserve access order:
      the oldest (least recently used) item stays at index 0, while the most
      recently used item is always moved to the end of the list via append().
    """
    jobs = deque(jobs_queue)
    cache = []
    cache_hit = 0
    total_requests = len(jobs_queue)

    while jobs:
        job = jobs.popleft()

        # Case 1: Cache Hit (update recency by moving the item to the end of the list)
        if job in cache:
            cache_hit += 1
            cache.remove(job)
            cache.append(job)

        # Case 2: Cache Miss with available space (append as the most recently used)
        elif len(cache) < size:
            cache.append(job)

        # Case 3: Cache Miss when full (evict the least recently used at index 0, then append new job)
        else:
            cache.pop(0)
            cache.append(job)

    cache_miss = total_requests - cache_hit
    hit_percentage = (cache_hit / total_requests) * 100
    miss_percentage = (cache_miss / total_requests) * 100

    print("--- LRU POLICY ---")
    print(f"Cache Hit: {hit_percentage:.2f}%")
    print(f"Cache Miss: {miss_percentage:.2f}%")


# Example usage
jobs_queue = [1, 5, 1, 7, 9, 0, 10]
size = 3

min_policy(jobs_queue, size)
lru_policy(jobs_queue, size)