"""
Improved Akra-Bazzi Theorem Solver with Robust Numerical Methods
Handles edge cases and provides detailed diagnostics
"""

import numpy as np
from scipy.optimize import fsolve, brentq, newton
import warnings

def solve_for_p(a_list, b_list, method='auto', verbose=False):
    """
    Solve for p in: Σ aᵢ * bᵢ^p = 1
    
    Args:
        a_list: List of coefficients [a₁, a₂, ...]
        b_list: List of fractions [b₁, b₂, ...]
        method: 'auto', 'brentq', 'newton', 'fsolve'
        verbose: Print diagnostic information
    
    Returns:
        float: The value of p
    """
    # Input validation
    if len(a_list) != len(b_list):
        raise ValueError(f"Length mismatch: a_list={len(a_list)}, b_list={len(b_list)}")
    
    if len(a_list) == 0:
        raise ValueError("Empty coefficient lists")
    
    for i, a in enumerate(a_list):
        if a <= 0:
            raise ValueError(f"a[{i}] = {a} must be positive")
    
    for i, b in enumerate(b_list):
        if not (0 < b < 1):
            raise ValueError(f"b[{i}] = {b} must be in (0, 1)")
    
    # Convert to numpy arrays
    a = np.array(a_list, dtype=float)
    b = np.array(b_list, dtype=float)
    
    # Define the equation: f(p) = Σ aᵢbᵢ^p - 1 = 0
    def equation(p):
        return np.sum(a * (b ** p)) - 1
    
    # Define derivative for Newton's method
    def equation_derivative(p):
        return np.sum(a * (b ** p) * np.log(b))
    
    if verbose:
        print(f"Solving: {' + '.join([f'{ai:.4f}*{bi:.4f}^p' for ai, bi in zip(a, b)])} = 1")
    
    # Try multiple methods
    methods_to_try = []
    
    if method == 'auto':
        methods_to_try = ['brentq', 'newton', 'fsolve']
    else:
        methods_to_try = [method]
    
    last_error = None
    
    for m in methods_to_try:
        try:
            if m == 'brentq':
                # Bracketing method - most reliable
                # Find p such that sum(a*b^p) = 1
                # When p=0: sum(a) 
                # When p=large: sum approaches 0
                
                # Determine search bounds
                sum_a = np.sum(a)
                
                if sum_a > 1:
                    # Need p > 0 to decrease sum
                    p_low = 0.001
                    p_high = 10.0
                elif sum_a < 1:
                    # Need p < 0 to increase sum (rare case)
                    p_low = -10.0
                    p_high = -0.001
                else:
                    # sum_a = 1, so p = 0
                    return 0.0
                
                # Verify we have a bracket
                f_low = equation(p_low)
                f_high = equation(p_high)
                
                if f_low * f_high > 0:
                    # Adjust bounds
                    if f_low > 0:
                        p_high = p_low
                        p_low = -20.0
                    else:
                        p_low = p_high
                        p_high = 20.0
                
                p_solution = brentq(equation, p_low, p_high, xtol=1e-10)
                
                if verbose:
                    print(f"✓ brentq succeeded: p = {p_solution:.10f}")
                    print(f"  Verification: Σaᵢbᵢ^p = {equation(p_solution) + 1:.10f}")
                
                return p_solution
                
            elif m == 'newton':
                # Newton's method with good initial guess
                # Initial guess based on geometric mean
                b_mean = np.exp(np.mean(np.log(b)))
                a_total = np.sum(a)
                
                if a_total > 0:
                    p_guess = np.log(1.0 / a_total) / np.log(b_mean)
                else:
                    p_guess = 1.0
                
                p_solution = newton(equation, p_guess, fprime=equation_derivative, 
                                   tol=1e-10, maxiter=100)
                
                if verbose:
                    print(f"✓ newton succeeded: p = {p_solution:.10f}")
                    print(f"  Verification: Σaᵢbᵢ^p = {equation(p_solution) + 1:.10f}")
                
                return p_solution
                
            elif m == 'fsolve':
                # General solver
                # Try multiple initial guesses
                for p_init in [0.5, 1.0, 1.5, 2.0, 0.1]:
                    p_solution = fsolve(equation, p_init, full_output=True, xtol=1e-10)
                    
                    if p_solution[2] == 1:  # Solution found
                        p = p_solution[0][0]
                        
                        # Verify solution
                        if abs(equation(p)) < 1e-6:
                            if verbose:
                                print(f"✓ fsolve succeeded: p = {p:.10f}")
                                print(f"  Verification: Σaᵢbᵢ^p = {equation(p) + 1:.10f}")
                            return p
                
        except Exception as e:
            last_error = e
            if verbose:
                print(f"✗ {m} failed: {e}")
            continue
    
    # All methods failed
    raise RuntimeError(f"Could not solve for p. Last error: {last_error}")

def compute_integral_simple(p, n_value):
    """
    Simplified integral computation for g(u) = u (linear work).
    
    For g(u) = u, the integral ∫₁ⁿ u/u^(p+1) du = ∫₁ⁿ u^(-p) du
    
    This has closed form:
    - If p ≠ 1: [u^(1-p) / (1-p)]₁ⁿ = (n^(1-p) - 1) / (1-p)
    - If p = 1: [ln(u)]₁ⁿ = ln(n)
    
    Args:
        p: Exponent from Akra-Bazzi
        n_value: Upper limit
    
    Returns:
        float: Value of integral
    """
    if abs(p - 1.0) < 1e-6:
        # Special case: p ≈ 1
        return np.log(n_value)
    else:
        # General case
        return (n_value ** (1 - p) - 1) / (1 - p)

def akra_bazzi_predict(a_list, b_list, n_value, verbose=False):
    """
    Compute Akra-Bazzi prediction for given n.
    
    Assumes g(u) = u (linear work at each level).
    
    Args:
        a_list: Coefficients
        b_list: Fractions
        n_value: Input size to predict
        verbose: Print details
    
    Returns:
        dict: {
            'p': exponent,
            'integral': integral value,
            'T_n': predicted complexity,
            'formula': string representation
        }
    """
    # Solve for p
    p = solve_for_p(a_list, b_list, verbose=verbose)
    
    # Compute integral (assuming g(u) = u)
    integral = compute_integral_simple(p, n_value)
    
    # Compute T(n) = n^p * (1 + integral)
    T_n = (n_value ** p) * (1 + integral)
    
    # Determine complexity class
    if abs(p - 1.0) < 0.01:
        complexity = "Θ(n log n)"
    elif abs(integral) < 0.1:
        complexity = f"Θ(n^{p:.4f})"
    else:
        complexity = f"Θ(n^{p:.4f} * (1 + integral))"
    
    result = {
        'p': p,
        'integral': integral,
        'T_n': T_n,
        'complexity': complexity,
        'formula': f"T(n) ≈ {T_n:.4f}"
    }
    
    if verbose:
        print(f"\nAkra-Bazzi Solution:")
        print(f"  p = {p:.6f}")
        print(f"  Integral term = {integral:.6f}")
        print(f"  T({n_value}) ≈ {T_n:.2f}")
        print(f"  Complexity: {complexity}")
    
    return result

def predict_for_multiple_n(a_list, b_list, n_values, verbose=False):
    """
    Predict T(n) for multiple input sizes.
    
    Args:
        a_list: Coefficients
        b_list: Fractions
        n_values: List of input sizes
        verbose: Print details
    
    Returns:
        list: [(n, T(n)), ...]
    """
    predictions = []
    
    # Solve for p once
    p = solve_for_p(a_list, b_list, verbose=verbose)
    
    for n in n_values:
        result = akra_bazzi_predict(a_list, b_list, n, verbose=False)
        predictions.append((n, result['T_n']))
    
    return predictions

def analyze_recurrence(name, a_list, b_list, test_n=256):
    """
    Complete analysis of a recurrence relation.
    
    Args:
        name: Name of the recurrence
        a_list: Coefficients
        b_list: Fractions
        test_n: Test value for prediction
    """
    print(f"\n{'='*60}")
    print(f"Analyzing: {name}")
    print(f"{'='*60}")
    
    # Display recurrence
    terms = [f"T({b}n)" if a == 1 else f"{a}T({b}n)" 
             for a, b in zip(a_list, b_list)]
    print(f"Recurrence: T(n) = {' + '.join(terms)} + g(n)")
    print(f"Parameters: a = {a_list}, b = {b_list}")
    
    try:
        # Solve for p
        p = solve_for_p(a_list, b_list, verbose=True)
        
        # Predict for test value
        result = akra_bazzi_predict(a_list, b_list, test_n, verbose=True)
        
        # Show scaling
        print(f"\nScaling behavior:")
        for n in [64, 128, 256, 512, 1024]:
            T_n = (n ** p) * (1 + compute_integral_simple(p, n))
            print(f"  n={n:4d}: T(n) ≈ {T_n:10.2f}")
        
    except Exception as e:
        print(f"✗ Error: {e}")

# Testing
if __name__ == "__main__":
    print("Testing Improved Akra-Bazzi Solver")
    print("=" * 60)
    
    # Test 1: Merge Sort - T(n) = 2T(n/2) + n
    analyze_recurrence("Merge Sort", [2], [0.5], 256)
    
    # Test 2: Karatsuba - T(n) = 3T(n/2) + n
    analyze_recurrence("Karatsuba", [3], [0.5], 256)
    
    # Test 3: Unequal Split - T(n) = T(n/2) + T(n/3) + n
    analyze_recurrence("Unequal Split", [1, 1], [0.5, 1/3], 256)
    
    # Test 4: Adaptive Merge - T(n) = T(n/2) + T(n/4) + n
    analyze_recurrence("Adaptive Merge", [1, 1], [0.5, 0.25], 256)
    
    # Test 5: Three-way - T(n) = T(n/3) + T(n/3) + T(n/3) + n
    analyze_recurrence("Three-way Split", [1, 1, 1], [1/3, 1/3, 1/3], 256)
    
    # Test 6: Strassen - T(n) = 7T(n/2) + n²
    # Note: For n² work, integral will be different
    analyze_recurrence("Strassen (approx)", [7], [0.5], 256)
    
    print("\n" + "=" * 60)
    print("✓ All tests complete")