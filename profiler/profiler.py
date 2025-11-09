"""
Profiler module for measuring recursive algorithm performance.
Provides decorator and run_and_profile function for data collection.
"""

import time
import tracemalloc
import functools
import csv
import json
from pathlib import Path

# Global state for tracking recursion
_recursion_state = {
    'calls': 0,
    'sizes': []
}

def reset_state():
    """Reset the global recursion tracking state."""
    global _recursion_state
    _recursion_state = {'calls': 0, 'sizes': []}

def profile_decorator(func):
    """
    Decorator that tracks recursive calls and input sizes.
    
    Usage:
        @profile_decorator
        def my_algorithm(n):
            # ... recursive logic
    """
    @functools.wraps(func)
    def wrapper(n, *args, **kwargs):
        global _recursion_state
        _recursion_state['calls'] += 1
        _recursion_state['sizes'].append(n)
        return func(n, *args, **kwargs)
    return wrapper

def run_and_profile(func, n, algorithm_name=None):
    """
    Profile a recursive function and return performance metrics.
    
    Args:
        func: The function to profile (should be decorated with @profile_decorator)
        n: Input size
        algorithm_name: Name for identification (defaults to func.__name__)
    
    Returns:
        dict: {
            'algorithm': str,
            'n': int,
            'time_ms': float,
            'calls': int,
            'peak_mem_bytes': int,
            'sizes_dict': dict (histogram of recursion sizes)
        }
    """
    # Reset state
    reset_state()
    
    # Get algorithm name
    if algorithm_name is None:
        algorithm_name = func.__name__
    
    # Start memory tracking
    tracemalloc.start()
    
    # Start timer
    start_time = time.perf_counter()
    
    # Run the function
    try:
        result = func(n)
    except Exception as e:
        print(f"Error running {algorithm_name} with n={n}: {e}")
        tracemalloc.stop()
        return None
    
    # Stop timer
    end_time = time.perf_counter()
    elapsed_ms = (end_time - start_time) * 1000  # Convert to milliseconds
    
    # Get peak memory
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    # Create size histogram (count occurrences of each size)
    sizes_histogram = {}
    for size in _recursion_state['sizes']:
        sizes_histogram[size] = sizes_histogram.get(size, 0) + 1
    
    # Build result dictionary
    profile_data = {
        'algorithm': algorithm_name,
        'n': n,
        'time_ms': round(elapsed_ms, 4),
        'calls': _recursion_state['calls'],
        'peak_mem_bytes': peak,
        'sizes_dict': sizes_histogram
    }
    
    return profile_data

def save_to_csv(profile_data, csv_path='data/runs.csv'):
    """
    Save profiling data to CSV file.
    
    Args:
        profile_data: Dictionary returned by run_and_profile
        csv_path: Path to CSV file
    """
    csv_file = Path(csv_path)
    
    # Create directory if it doesn't exist
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Check if file exists and has headers
    file_exists = csv_file.exists() and csv_file.stat().st_size > 0
    
    # Open file in append mode
    with open(csv_file, 'a', newline='', encoding='utf-8') as f:
        fieldnames = ['algorithm', 'n', 'time_ms', 'calls', 'peak_mem_bytes', 'sizes_dict']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        # Write header if file is new
        if not file_exists:
            writer.writeheader()
        
        # Convert sizes_dict to JSON string for CSV storage
        row = profile_data.copy()
        row['sizes_dict'] = json.dumps(row['sizes_dict'])
        
        writer.writerow(row)
    
    print(f"✓ Saved to {csv_path}: {profile_data['algorithm']} (n={profile_data['n']})")

def run_experiments(func, n_values, algorithm_name=None, save=True):
    """
    Run multiple experiments for different input sizes.
    
    Args:
        func: Function to profile
        n_values: List of input sizes to test
        algorithm_name: Name for the algorithm
        save: Whether to save results to CSV
    
    Returns:
        list: List of profile_data dictionaries
    """
    results = []
    
    for n in n_values:
        print(f"Running {algorithm_name or func.__name__} with n={n}...")
        profile_data = run_and_profile(func, n, algorithm_name)
        
        if profile_data:
            results.append(profile_data)
            if save:
                save_to_csv(profile_data)
    
    return results

# Example usage demonstration
if __name__ == "__main__":
    # Example decorated function
    @profile_decorator
    def example_recurrence(n):
        if n <= 1:
            return 1
        # Simulate some work
        _ = sum(range(n % 50))
        # Recursive calls
        left = example_recurrence(n // 2)
        right = example_recurrence(n // 2)
        return left + right + n
    
    # Profile it
    result = run_and_profile(example_recurrence, 128, "example")
    print("\nProfile Result:")
    print(f"  Algorithm: {result['algorithm']}")
    print(f"  Input size: {result['n']}")
    print(f"  Time: {result['time_ms']:.4f} ms")
    print(f"  Calls: {result['calls']}")
    print(f"  Peak memory: {result['peak_mem_bytes']:,} bytes")
    print(f"  Size distribution: {result['sizes_dict']}")
    
    # Save it
    save_to_csv(result)