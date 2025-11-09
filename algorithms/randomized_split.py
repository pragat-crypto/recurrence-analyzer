"""
Randomized Split Algorithm
Recurrence: T(n) = T(n*X) + T(n*(1-X)) + n, where X ~ Uniform(0,1)

This algorithm demonstrates a randomized divide-and-conquer approach
where the split point is chosen randomly.
"""

import sys
import random
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from profiler.profiler import profile_decorator

@profile_decorator
def randomized_split(n, seed=None):
    """
    Recursive algorithm with randomized partition.
    
    The recurrence depends on a random variable X in (0,1):
    T(n) = T(n*X) + T(n*(1-X)) + n
    
    Args:
        n: Input size
        seed: Random seed for reproducibility (optional)
    
    Returns:
        int: Result of computation
    """
    # Base case
    if n <= 1:
        return 1
    
    # Generate random split point between 0.2 and 0.8
    # (avoid too unbalanced splits)
    if seed is not None:
        random.seed(seed + n)  # Use n to vary seed at each level
    
    split_ratio = random.uniform(0.3, 0.7)
    
    # Calculate split sizes
    left_size = max(1, int(n * split_ratio))
    right_size = max(1, int(n * (1 - split_ratio)))
    
    # Recursive calls
    left = randomized_split(left_size, seed)
    right = randomized_split(right_size, seed)
    
    # Simulate work proportional to n
    work = sum(range(n % 50))
    
    return left + right + work + n

def run(n, seed=42):
    """
    Public interface for running the algorithm.
    
    Args:
        n: Input size
        seed: Random seed for reproducibility
    
    Returns:
        Result of randomized_split(n)
    """
    return randomized_split(n, seed)

# For testing
if __name__ == "__main__":
    from profiler.profiler import run_and_profile, save_to_csv
    import statistics
    
    print("Testing Randomized Split Algorithm")
    print("=" * 50)
    print("Note: Results vary due to randomization")
    print()
    
    test_sizes = [16, 32, 64, 128, 256]
    num_runs = 10  # Multiple runs to see variance
    
    for n in test_sizes:
        times = []
        calls_list = []
        
        print(f"n = {n} (running {num_runs} times):")
        
        for run_idx in range(num_runs):
            result = run_and_profile(
                lambda x: randomized_split(x, seed=42 + run_idx),
                n,
                "randomized_split"
            )
            times.append(result['time_ms'])
            calls_list.append(result['calls'])
            
            if run_idx == 0:  # Save first run
                save_to_csv(result)
        
        # Print statistics
        mean_time = statistics.mean(times)
        std_time = statistics.stdev(times) if len(times) > 1 else 0
        mean_calls = statistics.mean(calls_list)
        
        print(f"  Time: {mean_time:.4f} ± {std_time:.4f} ms")
        print(f"  Calls: {mean_calls:.1f} (avg)")
        print()
    
    print("=" * 50)
    print("✓ Sample results saved to data/runs.csv")