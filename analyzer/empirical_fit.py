"""
Empirical Fit Module
Fits experimental data to candidate complexity functions:
- Power law: T(n) = c * n^α
- n log n: T(n) = c * n * log(n)
- Exponential: T(n) = c * a^n
"""

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
import pandas as pd

def fit_power_law(n_values, time_values):
    """
    Fit data to power law: T(n) = c * n^α
    Uses log-log linear regression.
    
    Args:
        n_values: Array of input sizes
        time_values: Array of measured times
    
    Returns:
        dict: {
            'type': 'power_law',
            'c': coefficient,
            'alpha': exponent,
            'r_squared': R² value,
            'rmse': root mean squared error,
            'equation': string representation
        }
    """
    # Convert to numpy arrays
    n = np.array(n_values, dtype=float)
    t = np.array(time_values, dtype=float)
    
    # Log-log transformation
    log_n = np.log(n)
    log_t = np.log(t)
    
    # Linear regression on log-log data
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_n, log_t)
    
    # Extract parameters
    alpha = slope
    c = np.exp(intercept)
    r_squared = r_value ** 2
    
    # Calculate RMSE on original scale
    predicted = c * (n ** alpha)
    rmse = np.sqrt(np.mean((t - predicted) ** 2))
    
    return {
        'type': 'power_law',
        'c': c,
        'alpha': alpha,
        'r_squared': r_squared,
        'rmse': rmse,
        'equation': f"T(n) = {c:.4f} * n^{alpha:.4f}"
    }

def fit_n_log_n(n_values, time_values):
    """
    Fit data to n log n: T(n) = c * n * log(n)
    
    Args:
        n_values: Array of input sizes
        time_values: Array of measured times
    
    Returns:
        dict: Similar to fit_power_law
    """
    n = np.array(n_values, dtype=float)
    t = np.array(time_values, dtype=float)
    
    # Create n*log(n) values
    n_log_n = n * np.log2(n)
    
    # Linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(n_log_n, t)
    
    c = slope
    const = intercept
    r_squared = r_value ** 2
    
    # Calculate RMSE
    predicted = c * n_log_n + const
    rmse = np.sqrt(np.mean((t - predicted) ** 2))
    
    return {
        'type': 'n_log_n',
        'c': c,
        'constant': const,
        'r_squared': r_squared,
        'rmse': rmse,
        'equation': f"T(n) = {c:.4f} * n*log(n) + {const:.4f}"
    }

def fit_exponential(n_values, time_values):
    """
    Fit data to exponential: T(n) = c * a^n
    Uses log transformation.
    
    Args:
        n_values: Array of input sizes
        time_values: Array of measured times
    
    Returns:
        dict: Similar to fit_power_law
    """
    n = np.array(n_values, dtype=float)
    t = np.array(time_values, dtype=float)
    
    # Log transformation: log(T) = log(c) + n*log(a)
    log_t = np.log(t)
    
    # Linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(n, log_t)
    
    a = np.exp(slope)  # base
    c = np.exp(intercept)  # coefficient
    r_squared = r_value ** 2
    
    # Calculate RMSE on original scale
    predicted = c * (a ** n)
    rmse = np.sqrt(np.mean((t - predicted) ** 2))
    
    return {
        'type': 'exponential',
        'c': c,
        'a': a,
        'r_squared': r_squared,
        'rmse': rmse,
        'equation': f"T(n) = {c:.4f} * {a:.4f}^n"
    }

def fit_linear(n_values, time_values):
    """
    Fit data to linear: T(n) = c * n + b
    
    Args:
        n_values: Array of input sizes
        time_values: Array of measured times
    
    Returns:
        dict: Similar to fit_power_law
    """
    n = np.array(n_values, dtype=float)
    t = np.array(time_values, dtype=float)
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(n, t)
    
    c = slope
    b = intercept
    r_squared = r_value ** 2
    
    predicted = c * n + b
    rmse = np.sqrt(np.mean((t - predicted) ** 2))
    
    return {
        'type': 'linear',
        'c': c,
        'b': b,
        'r_squared': r_squared,
        'rmse': rmse,
        'equation': f"T(n) = {c:.4f} * n + {b:.4f}"
    }

def fit_all_models(n_values, time_values):
    """
    Fit all candidate models and return results sorted by R².
    
    Args:
        n_values: Array of input sizes
        time_values: Array of measured times
    
    Returns:
        list: List of fit results, sorted by R² (best first)
    """
    results = []
    
    try:
        results.append(fit_power_law(n_values, time_values))
    except Exception as e:
        print(f"Power law fit failed: {e}")
    
    try:
        results.append(fit_n_log_n(n_values, time_values))
    except Exception as e:
        print(f"n log n fit failed: {e}")
    
    try:
        results.append(fit_linear(n_values, time_values))
    except Exception as e:
        print(f"Linear fit failed: {e}")
    
    try:
        results.append(fit_exponential(n_values, time_values))
    except Exception as e:
        print(f"Exponential fit failed: {e}")
    
    # Sort by R² (descending)
    results.sort(key=lambda x: x['r_squared'], reverse=True)
    
    return results

def load_and_fit_from_csv(csv_path='data/runs.csv', algorithm_name=None):
    """
    Load data from CSV and fit models.
    
    Args:
        csv_path: Path to runs.csv
        algorithm_name: Filter by specific algorithm (optional)
    
    Returns:
        dict: {algorithm_name: [fit_results]}
    """
    df = pd.read_csv(csv_path)
    
    if algorithm_name:
        df = df[df['algorithm'] == algorithm_name]
    
    results = {}
    
    for algo in df['algorithm'].unique():
        algo_data = df[df['algorithm'] == algo].sort_values('n')
        n_vals = algo_data['n'].values
        time_vals = algo_data['time_ms'].values
        
        if len(n_vals) >= 3:  # Need at least 3 points for fitting
            fits = fit_all_models(n_vals, time_vals)
            results[algo] = fits
    
    return results

# For testing
if __name__ == "__main__":
    # Test with sample data
    print("Testing Empirical Fit Module")
    print("=" * 60)
    
    # Generate sample power-law data: T(n) = 0.001 * n^1.5
    n_sample = np.array([16, 32, 64, 128, 256, 512])
    t_sample = 0.001 * (n_sample ** 1.5) + np.random.normal(0, 0.5, len(n_sample))
    
    print("\nSample data (simulating n^1.5):")
    for n, t in zip(n_sample, t_sample):
        print(f"  n={n:4d}, t={t:8.4f} ms")
    
    print("\nFitting all models...")
    print("-" * 60)
    
    fits = fit_all_models(n_sample, t_sample)
    
    for i, fit in enumerate(fits, 1):
        print(f"\n{i}. {fit['type'].upper()}")
        print(f"   Equation: {fit['equation']}")
        print(f"   R²: {fit['r_squared']:.6f}")
        print(f"   RMSE: {fit['rmse']:.4f}")
    
    print("\n" + "=" * 60)
    print(f"✓ Best fit: {fits[0]['type']} (R² = {fits[0]['r_squared']:.6f})")
    
    # Try loading from CSV if it exists
    try:
        print("\n\nLoading data from CSV...")
        csv_results = load_and_fit_from_csv()
        
        for algo, fits in csv_results.items():
            print(f"\n{algo}:")
            print(f"  Best fit: {fits[0]['equation']}")
            print(f"  R² = {fits[0]['r_squared']:.6f}")
    except FileNotFoundError:
        print("  (No CSV file found yet - run algorithms first)")