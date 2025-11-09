"""
Comparator Module
Compares empirical measurements with theoretical predictions
and provides recommendations.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import json

sys.path.append(str(Path(__file__).parent.parent))

from analyzer.empirical_fit import fit_all_models
from analyzer.akra_bazzi import solve_for_p, akra_bazzi_predict as akra_bazzi_solution


def compute_percent_error(empirical, theoretical):
    """
    Compute percentage error between empirical and theoretical values.
    
    Args:
        empirical: Measured value
        theoretical: Predicted value
    
    Returns:
        float: Percentage error
    """
    if empirical == 0:
        return float('inf')
    return abs(empirical - theoretical) / empirical * 100

def infer_recurrence_from_sizes(sizes_dict):
    """
    Infer a_i and b_i values from recursion size histogram.
    
    Args:
        sizes_dict: Dictionary of {size: count} from profiler
    
    Returns:
        dict: {
            'a_list': list of coefficients,
            'b_list': list of fractions,
            'confidence': confidence score (0-1)
        }
    """
    if not sizes_dict:
        return None
    
    # Convert JSON string if needed
    if isinstance(sizes_dict, str):
        sizes_dict = json.loads(sizes_dict)
    
    # Get the maximum size (typically the initial call)
    max_size = max(int(k) for k in sizes_dict.keys())
    
    if max_size <= 1:
        return None
    
    # Look for common patterns
    a_list = []
    b_list = []
    
    # Check for n/2
    half = max_size // 2
    if str(half) in sizes_dict or str(half + 1) in sizes_dict:
        count = sizes_dict.get(str(half), 0) + sizes_dict.get(str(half + 1), 0)
        if count > 0:
            a_list.extend([1] * count)
            b_list.extend([0.5] * count)
    
    # Check for n/3
    third = max_size // 3
    if str(third) in sizes_dict or str(third + 1) in sizes_dict:
        count = sizes_dict.get(str(third), 0) + sizes_dict.get(str(third + 1), 0)
        if count > 0:
            a_list.extend([1] * count)
            b_list.extend([1/3] * count)
    
    # Check for n/4
    quarter = max_size // 4
    if str(quarter) in sizes_dict or str(quarter + 1) in sizes_dict:
        count = sizes_dict.get(str(quarter), 0) + sizes_dict.get(str(quarter + 1), 0)
        if count > 0:
            a_list.extend([1] * count)
            b_list.extend([0.25] * count)
    
    if not a_list:
        return None
    
    # Simplify by grouping same fractions
    from collections import Counter
    b_counter = Counter(b_list)
    
    simplified_a = []
    simplified_b = []
    for b, count in b_counter.items():
        simplified_a.append(count)
        simplified_b.append(b)
    
    # Confidence based on coverage
    total_calls = sum(sizes_dict.values())
    identified_calls = sum(a_list)
    confidence = min(identified_calls / total_calls, 1.0)
    
    return {
        'a_list': simplified_a,
        'b_list': simplified_b,
        'confidence': confidence
    }

def compare_empirical_theoretical(empirical_fit, a_list, b_list, n_values, time_values):
    """
    Compare empirical fit with Akra-Bazzi theoretical prediction.
    
    Args:
        empirical_fit: Result from empirical_fit module
        a_list: Coefficients for Akra-Bazzi
        b_list: Fractions for Akra-Bazzi
        n_values: Input sizes
        time_values: Measured times
    
    Returns:
        dict: Comparison results with errors and recommendation
    """
    # Get theoretical p
    try:
        p_theoretical = solve_for_p(a_list, b_list)
    except Exception as e:
        return {
            'error': f"Could not solve Akra-Bazzi: {e}",
            'recommendation': 'Use empirical fit only'
        }
    
    # Get empirical alpha (if power law)
    p_empirical = empirical_fit.get('alpha', None)
    
    # Compute percent errors for each data point
    g_func = lambda u: u  # Assume linear work
    errors = []
    
    for n, t_emp in zip(n_values, time_values):
        try:
            result = akra_bazzi_solution(a_list, b_list, g_func, n)
            t_theory = result['T_x']
            error = compute_percent_error(t_emp, t_theory)
            errors.append(error)
        except:
            errors.append(float('inf'))
    
    avg_error = np.mean([e for e in errors if e != float('inf')])
    
    # Generate recommendation
    if avg_error < 10:
        recommendation = "Excellent match - Akra-Bazzi prediction is accurate"
    elif avg_error < 25:
        recommendation = "Good match - Theory aligns with empirical data"
    elif avg_error < 50:
        recommendation = "Moderate match - Consider constants and overhead"
    else:
        recommendation = "Poor match - Use empirical fit; check recurrence specification"
    
    return {
        'p_theoretical': p_theoretical,
        'p_empirical': p_empirical,
        'avg_percent_error': avg_error,
        'errors_per_n': list(zip(n_values, errors)),
        'recommendation': recommendation,
        'empirical_better': avg_error > 30
    }

def analyze_algorithm_from_csv(algorithm_name, csv_path='data/runs.csv'):
    """
    Complete analysis of an algorithm from CSV data.
    
    Args:
        algorithm_name: Name of algorithm to analyze
        csv_path: Path to runs.csv
    
    Returns:
        dict: Complete analysis with fits, theoretical predictions, and comparison
    """
    # Load data
    df = pd.read_csv(csv_path)
    df = df[df['algorithm'] == algorithm_name].sort_values('n')
    
    if len(df) < 3:
        return {'error': 'Need at least 3 data points'}
    
    n_values = df['n'].values
    time_values = df['time_ms'].values
    
    # Empirical fitting
    empirical_fits = fit_all_models(n_values, time_values)
    best_fit = empirical_fits[0]
    
    # Try to infer recurrence from first row's sizes
    first_row = df.iloc[0]
    sizes_dict = first_row['sizes_dict']
    recurrence_info = infer_recurrence_from_sizes(sizes_dict)
    
    result = {
        'algorithm': algorithm_name,
        'n_values': n_values.tolist(),
        'time_values': time_values.tolist(),
        'empirical_fit': best_fit,
        'all_fits': empirical_fits
    }
    
    # Theoretical analysis if recurrence was inferred
    if recurrence_info and recurrence_info['confidence'] > 0.5:
        comparison = compare_empirical_theoretical(
            best_fit,
            recurrence_info['a_list'],
            recurrence_info['b_list'],
            n_values,
            time_values
        )
        result['recurrence'] = recurrence_info
        result['theoretical'] = comparison
    else:
        result['theoretical'] = {
            'error': 'Could not infer recurrence pattern automatically'
        }
    
    return result

def generate_comparison_table(analysis_result):
    """
    Generate a formatted comparison table.
    
    Args:
        analysis_result: Result from analyze_algorithm_from_csv
    
    Returns:
        str: Formatted table
    """
    lines = []
    lines.append("=" * 80)
    lines.append(f"Algorithm: {analysis_result['algorithm']}")
    lines.append("=" * 80)
    
    # Empirical fit
    emp = analysis_result['empirical_fit']
    lines.append(f"\nBest Empirical Fit: {emp['type']}")
    lines.append(f"  Equation: {emp['equation']}")
    lines.append(f"  R²: {emp['r_squared']:.6f}")
    lines.append(f"  RMSE: {emp['rmse']:.4f}")
    
    # Theoretical
    if 'theoretical' in analysis_result and 'p_theoretical' in analysis_result['theoretical']:
        theo = analysis_result['theoretical']
        lines.append(f"\nTheoretical (Akra-Bazzi):")
        lines.append(f"  p = {theo['p_theoretical']:.6f}")
        lines.append(f"  Avg Error: {theo['avg_percent_error']:.2f}%")
        lines.append(f"  Recommendation: {theo['recommendation']}")
    
    # Data table
    lines.append(f"\n{'n':>10} {'Time (ms)':>15} {'% Error':>12}")
    lines.append("-" * 40)
    
    if 'theoretical' in analysis_result and 'errors_per_n' in analysis_result['theoretical']:
        for n, error in analysis_result['theoretical']['errors_per_n']:
            idx = list(analysis_result['n_values']).index(n)
            time = analysis_result['time_values'][idx]
            error_str = f"{error:.2f}%" if error != float('inf') else "N/A"
            lines.append(f"{n:>10} {time:>15.4f} {error_str:>12}")
    
    lines.append("=" * 80)
    
    return "\n".join(lines)

# For testing
if __name__ == "__main__":
    print("Testing Comparator Module")
    print("=" * 60)
    
    try:
        # Analyze algorithms from CSV
        algorithms = ['unequal_split', 'adaptive_merge', 'karatsuba']
        
        for algo in algorithms:
            print(f"\nAnalyzing {algo}...")
            result = analyze_algorithm_from_csv(algo)
            
            if 'error' not in result:
                table = generate_comparison_table(result)
                print(table)
            else:
                print(f"  Error: {result['error']}")
    
    except FileNotFoundError:
        print("CSV file not found. Run algorithms first:")
        print("  python -m algorithms.unequal_split")
        print("  python -m algorithms.adaptive_merge")
        print("  python -m algorithms.karatsuba")