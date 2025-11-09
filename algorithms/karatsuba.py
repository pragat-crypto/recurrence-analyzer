"""
Karatsuba Multiplication Algorithm
Recurrence: T(n) = 3T(n/2) + Θ(n)

Classic divide-and-conquer integer multiplication algorithm.
Expected complexity: O(n^log₂3) ≈ O(n^1.585)
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from profiler.profiler import profile_decorator

@profile_decorator
def karatsuba(n):
    """
    Simulated Karatsuba multiplication algorithm.
    
    Recurrence relation: T(n) = 3T(n/2) + Θ(n)
    
    In reality, this multiplies two n-digit numbers using 3 recursive
    multiplications of n/2-digit numbers instead of 4.
    
    Args:
        n: Input size (number of digits)
    
    Returns:
        int: Result of computation
    """
    # Base case
    if n <= 1:
        return 1
    
    # Three recursive calls (the key optimization of Karatsuba)
    # Instead of 4 multiplications, we use only 3
    m = n // 2
    
    result1 = karatsuba(m)
    result2 = karatsuba(m)
    result3 = karatsuba(m)
    
    # Linear work for combining results
    # (addition, subtraction, shifts)
    work = sum(range(n % 50))
    
    return result1 + result2 + result3 + work + n

def run(n):
    """
    Public interface for running the algorithm.
    
    Args:
        n: Input size (number of digits)
    
    Returns:
        Result of karatsuba(n)
    """
    return karatsuba(n)

# For testing
if __name__ == "__main__":
    from profiler.profiler import run_and_profile, save_to_csv
    
    print("Testing Karatsuba Algorithm")
    print("=" * 50)
    print("Expected complexity: O(n^1.585)")
    print()
    
    test_sizes = [16, 32, 64, 128, 256]
    
    for n in test_sizes:
        result = run_and_profile(karatsuba, n, "karatsuba")
        print(f"n = {n}")
        print(f"  Time: {result['time_ms']:.4f} ms")
        print(f"  Calls: {result['calls']}")
        print(f"  Memory: {result['peak_mem_bytes']:,} bytes")
        
        save_to_csv(result)
    
    print("\n" + "=" * 50)
    print("✓ Results saved to data/runs.csv")