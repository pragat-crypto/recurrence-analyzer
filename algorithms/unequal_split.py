"""
Unequal Split Algorithm
Recurrence: T(n) = T(n/2) + T(n/3) + n

This algorithm demonstrates a divide-and-conquer approach with 
unequal partition sizes.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from profiler.profiler import profile_decorator

@profile_decorator
def unequal_split(n):
    """
    Recursive algorithm with unequal splits.
    
    Recurrence relation: T(n) = T(n/2) + T(n/3) + n
    
    Args:
        n: Input size
    
    Returns:
        int: Result of computation
    """
    # Base case
    if n <= 1:
        return 1
    
    # Recursive calls with unequal splits
    left = unequal_split(n // 2)
    right = unequal_split(n // 3)
    
    # Simulate work proportional to n
    # Using modulo to keep it reasonable for large n
    work = sum(range(n % 50))
    
    return left + right + work + n

def run(n):
    """
    Public interface for running the algorithm.
    
    Args:
        n: Input size
    
    Returns:
        Result of unequal_split(n)
    """
    return unequal_split(n)

# For testing
if __name__ == "__main__":
    from profiler.profiler import run_and_profile, save_to_csv
    
    print("Testing Unequal Split Algorithm")
    print("=" * 50)
    
    # Test with small values
    test_sizes = [16, 32, 64, 128, 256]
    
    for n in test_sizes:
        result = run_and_profile(unequal_split, n, "unequal_split")
        print(f"\nn = {n}")
        print(f"  Time: {result['time_ms']:.4f} ms")
        print(f"  Calls: {result['calls']}")
        print(f"  Memory: {result['peak_mem_bytes']:,} bytes")
        
        # Save to CSV
        save_to_csv(result)
    
    print("\n" + "=" * 50)
    print("✓ Results saved to data/runs.csv")