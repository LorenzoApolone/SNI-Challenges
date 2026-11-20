from collections import deque

def min_policy(jobs_queue, size):
    """
    Implements the Min caching policy.
    - 'deque' is used to efficiently pop incoming requests from the front.
    - 'set' is used for the cache to guarantee unique items .
    """
    jobs = deque(jobs_queue)
    cache = set()
    cache_hit = 0
    total_requests = len(jobs_queue)

    while jobs: 
        job = jobs.popleft()
        
        # Case 1: Cache Hit 
        if job in cache: 
            cache_hit += 1
            
        # Case 2: Cache Miss with available space 
        elif len(cache) < size: 
            cache.add(job)
            
        # Case 3: Cache Miss when full 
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

    print(f"Cache Hit: {hit_percentage:.2f}%")
    print(f"Cache Miss: {miss_percentage:.2f}%")

jobs_queue = [1, 5, 1, 7, 9, 0, 10]
size = 3
min_policy(jobs_queue, size)