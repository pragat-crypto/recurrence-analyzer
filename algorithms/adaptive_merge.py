"""
Adaptive Merge Algorithm
Recurrence: T(n) = T(n/2) + T(n/4) + n

This algorithm demonstrates an adaptive partitioning strategy
where splits are of different sizes.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from profiler.profiler import profile_decorator

@profile_decorator
def adaptive_merge(n):
    """
    Recursive algorithm with adaptive merge strategy.
    
    Recurrence relation: T(n) = T(n/2) + T(n/4) + n
    
    Args:
        n: Input size
    
    Returns:
        int: Result of computation
    """
    # Base case
    if n <= 1:
        return 1
    
    # Recursive calls with different split sizes
    half = adaptive_merge(n // 2)
    quarter = adaptive_merge(n // 4)
    
    # Simulate merge work proportional to n
    work = sum(range(n % 50))
    
    return half + quarter + work + n

def run(n):
    """
    Public interface for running the algorithm.
    
    Args:
        n: Input size
    
    Returns:
        Result of adaptive_merge(n)
    """
    return adaptive_merge(n)

# For testing
if __name__ == "__main__":
    from profiler.profiler import run_and_profile, save_to_csv
    
    print("Testing Adaptive Merge Algorithm")
    print("=" * 50)
    
    test_sizes = [16, 32, 64, 128, 256]
    
    for n in test_sizes:
        result = run_and_profile(adaptive_merge, n, "adaptive_merge")
        print(f"\nn = {n}")
        print(f"  Time: {result['time_ms']:.4f} ms")
        print(f"  Calls: {result['calls']}")
        print(f"  Memory: {result['peak_mem_bytes']:,} bytes")
        
        save_to_csv(result)
    
    print("\n" + "=" * 50)
    print("✓ Results saved to data/runs.csv")