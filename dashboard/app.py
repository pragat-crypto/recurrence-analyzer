"""
Recurrence Analyzer Dashboard - COMPLETE WORKING VERSION
Shows Akra-Bazzi theoretical calculations properly
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from profiler.profiler import run_and_profile, save_to_csv
from analyzer.empirical_fit import fit_all_models

# FIXED IMPORT - Using the correct function name
try:
    from analyzer.akra_bazzi import solve_for_p, akra_bazzi_predict
    AKRA_BAZZI_AVAILABLE = True
except ImportError as e:
    st.error(f"Akra-Bazzi import failed: {e}")
    AKRA_BAZZI_AVAILABLE = False

from analyzer.comparator import analyze_algorithm_from_csv, infer_recurrence_from_sizes

# Import algorithms
from algorithms.unequal_split import unequal_split
from algorithms.adaptive_merge import adaptive_merge
from algorithms.karatsuba import karatsuba
from algorithms.randomized_split import randomized_split

# Page config
st.set_page_config(
    page_title="Recurrence Analyzer",
    page_icon="📊",
    layout="wide"
)

# Title
st.title("🔬 Recurrence Analyzer Dashboard")
st.markdown("*Analyze recursive algorithm complexity through empirical testing and theoretical predictions*")

# Sidebar
st.sidebar.header("⚙️ Experiment Settings")

# Algorithm selection
algorithm_map = {
    "Unequal Split: T(n)=T(n/2)+T(n/3)+n": ("unequal_split", unequal_split),
    "Adaptive Merge: T(n)=T(n/2)+T(n/4)+n": ("adaptive_merge", adaptive_merge),
    "Karatsuba: T(n)=3T(n/2)+n": ("karatsuba", karatsuba),
    "Randomized Split: T(n)=T(nX)+T(n(1-X))+n": ("randomized_split", randomized_split)
}

selected_algo_name = st.sidebar.selectbox(
    "Select Algorithm",
    list(algorithm_map.keys())
)

algo_name, algo_func = algorithm_map[selected_algo_name]

# Input size settings
st.sidebar.subheader("Input Sizes")
n_min = st.sidebar.number_input("Minimum n", min_value=8, max_value=2048, value=16, step=8)
n_max = st.sidebar.number_input("Maximum n", min_value=16, max_value=4096, value=512, step=16)
n_step_type = st.sidebar.radio("Step Type", ["Powers of 2", "Linear"])

if n_step_type == "Powers of 2":
    n_values = []
    n = n_min
    while n <= n_max:
        n_values.append(n)
        n *= 2
else:
    n_step = st.sidebar.number_input("Step Size", min_value=8, max_value=256, value=32, step=8)
    n_values = list(range(n_min, n_max + 1, n_step))

st.sidebar.write(f"Will test {len(n_values)} values: {n_values[:5]}{'...' if len(n_values) > 5 else ''}")

# Run settings
num_runs = st.sidebar.number_input("Runs per size", min_value=1, max_value=10, value=1)
random_seed = st.sidebar.number_input("Random Seed", min_value=0, max_value=10000, value=42)

# Run button
run_experiment = st.sidebar.button("🚀 Run Experiment", type="primary")

# Clear data button
if st.sidebar.button("🗑️ Clear All Data"):
    csv_path = Path("data/runs.csv")
    if csv_path.exists():
        csv_path.unlink()
        st.sidebar.success("Data cleared!")
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("**Status:** Ready")

# Main content - 5 tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Live Results", 
    "📊 Analysis", 
    "📋 Data Table", 
    "🧮 Akra-Bazzi Calculator", 
    "ℹ️ About"
])

# Tab 1: Live Results
with tab1:
    if run_experiment:
        st.header(f"Running {selected_algo_name}")
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        results_container = st.container()
        
        results = []
        
        for idx, n in enumerate(n_values):
            status_text.text(f"Testing n={n} ({idx+1}/{len(n_values)})...")
            
            run_times = []
            for run_idx in range(num_runs):
                result = run_and_profile(algo_func, n, algo_name)
                if result:
                    run_times.append(result['time_ms'])
                    if run_idx == 0:
                        save_to_csv(result)
                        results.append(result)
            
            progress_bar.progress((idx + 1) / len(n_values))
        
        status_text.text("✅ Experiment complete!")
        
        with results_container:
            st.success(f"Completed {len(results)} tests!")
            
            df = pd.DataFrame(results)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['n'],
                y=df['time_ms'],
                mode='lines+markers',
                name='Execution Time',
                line=dict(color='blue', width=2),
                marker=dict(size=8)
            ))
            
            fig.update_layout(
                title=f"{selected_algo_name} - Time Complexity",
                xaxis_title="Input Size (n)",
                yaxis_title="Time (ms)",
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("Latest Results")
            cols = st.columns(4)
            if len(results) > 0:
                last = results[-1]
                cols[0].metric("Input Size", f"{last['n']}")
                cols[1].metric("Time", f"{last['time_ms']:.4f} ms")
                cols[2].metric("Calls", f"{last['calls']}")
                cols[3].metric("Memory", f"{last['peak_mem_bytes'] / 1024:.2f} KB")
    
    else:
        st.info("👈 Configure settings in the sidebar and click 'Run Experiment' to start!")
        
        csv_path = Path("data/runs.csv")
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            if algo_name in df['algorithm'].values:
                st.subheader(f"Existing Data for {selected_algo_name}")
                algo_df = df[df['algorithm'] == algo_name].sort_values('n')
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=algo_df['n'],
                    y=algo_df['time_ms'],
                    mode='lines+markers',
                    name='Execution Time'
                ))
                fig.update_layout(
                    xaxis_title="Input Size (n)",
                    yaxis_title="Time (ms)",
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)

# Tab 2: Analysis with Akra-Bazzi
with tab2:
    st.header("📊 Complexity Analysis")
    
    csv_path = Path("data/runs.csv")
    if not csv_path.exists():
        st.warning("No data available. Run experiments first!")
    else:
        df = pd.read_csv(csv_path)
        available_algos = df['algorithm'].unique()
        
        if len(available_algos) == 0:
            st.warning("No algorithms found in data.")
        else:
            analysis_algo = st.selectbox("Select Algorithm to Analyze", available_algos)
            
            if st.button("🔍 Analyze"):
                with st.spinner("Analyzing..."):
                    algo_df = df[df['algorithm'] == analysis_algo].sort_values('n')
                    n_vals = algo_df['n'].values
                    time_vals = algo_df['time_ms'].values
                    
                    # Empirical fits
                    st.subheader("📈 Empirical Curve Fitting")
                    fits = fit_all_models(n_vals, time_vals)
                    
                    fit_df = pd.DataFrame([{
                        'Model': f['type'],
                        'Equation': f['equation'],
                        'R²': f'{f["r_squared"]:.6f}',
                        'RMSE': f'{f["rmse"]:.4f}'
                    } for f in fits])
                    
                    st.dataframe(fit_df, use_container_width=True)
                    
                    best_fit = fits[0]
                    st.success(f"**Best Fit:** {best_fit['type']} (R² = {best_fit['r_squared']:.6f})")
                    
                    # Plots
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig1 = go.Figure()
                        fig1.add_trace(go.Scatter(
                            x=n_vals, y=time_vals,
                            mode='markers', name='Measured',
                            marker=dict(size=10, color='blue')
                        ))
                        
                        if best_fit['type'] == 'power_law':
                            n_fit = np.linspace(n_vals.min(), n_vals.max(), 100)
                            t_fit = best_fit['c'] * (n_fit ** best_fit['alpha'])
                            fig1.add_trace(go.Scatter(
                                x=n_fit, y=t_fit, mode='lines',
                                name=f"Fit: n^{best_fit['alpha']:.4f}",
                                line=dict(color='red', dash='dash')
                            ))
                        
                        fig1.update_layout(title="Linear Scale", xaxis_title="n", yaxis_title="Time (ms)")
                        st.plotly_chart(fig1, use_container_width=True)
                    
                    with col2:
                        fig2 = go.Figure()
                        fig2.add_trace(go.Scatter(
                            x=n_vals, y=time_vals,
                            mode='markers', name='Measured',
                            marker=dict(size=10, color='blue')
                        ))
                        
                        if best_fit['type'] == 'power_law':
                            n_fit = np.linspace(n_vals.min(), n_vals.max(), 100)
                            t_fit = best_fit['c'] * (n_fit ** best_fit['alpha'])
                            fig2.add_trace(go.Scatter(
                                x=n_fit, y=t_fit, mode='lines',
                                name=f"Slope = {best_fit['alpha']:.4f}",
                                line=dict(color='red', dash='dash')
                            ))
                        
                        fig2.update_layout(
                            title="Log-Log Scale",
                            xaxis_title="log(n)", yaxis_title="log(Time)",
                            xaxis_type="log", yaxis_type="log"
                        )
                        st.plotly_chart(fig2, use_container_width=True)
                    
                    # AKRA-BAZZI THEORETICAL ANALYSIS
                    st.subheader("🧮 Theoretical Analysis (Akra-Bazzi)")
                    
                    if not AKRA_BAZZI_AVAILABLE:
                        st.error("Akra-Bazzi module not available. Check imports.")
                    else:
                        # Manual recurrence input
                        st.write("**Enter Recurrence Parameters:**")
                        
                        preset = st.selectbox("Choose preset or custom:", [
                            "Custom",
                            "Merge Sort: 2T(n/2) + n",
                            "Karatsuba: 3T(n/2) + n",
                            "Unequal Split: T(n/2) + T(n/3) + n",
                            "Adaptive Merge: T(n/2) + T(n/4) + n",
                        ])
                        
                        if preset == "Merge Sort: 2T(n/2) + n":
                            a_manual, b_manual = [2], [0.5]
                        elif preset == "Karatsuba: 3T(n/2) + n":
                            a_manual, b_manual = [3], [0.5]
                        elif preset == "Unequal Split: T(n/2) + T(n/3) + n":
                            a_manual, b_manual = [1, 1], [0.5, 0.333]
                        elif preset == "Adaptive Merge: T(n/2) + T(n/4) + n":
                            a_manual, b_manual = [1, 1], [0.5, 0.25]
                        else:
                            col_a, col_b = st.columns(2)
                            with col_a:
                                a_input = st.text_input("Coefficients (a)", "1, 1")
                            with col_b:
                                b_input = st.text_input("Fractions (b)", "0.5, 0.333")
                            
                            try:
                                a_manual = [float(x.strip()) for x in a_input.split(',')]
                                b_manual = [float(x.strip()) for x in b_input.split(',')]
                            except:
                                a_manual = None
                                b_manual = None
                        
                        if a_manual and b_manual:
                            try:
                                st.write(f"**Solving:** {' + '.join([f'{a}T({b}n)' for a, b in zip(a_manual, b_manual)])} + g(n)")
                                
                                # Solve for p
                                p_theoretical = solve_for_p(a_manual, b_manual, verbose=False)
                                
                                st.success(f"### **Theoretical p = {p_theoretical:.6f}**")
                                
                                # Compare with empirical
                                if best_fit['type'] == 'power_law':
                                    emp_alpha = best_fit['alpha']
                                    error = abs(p_theoretical - emp_alpha) / p_theoretical * 100
                                    
                                    # Show comparison metrics
                                    met_cols = st.columns(3)
                                    met_cols[0].metric("Theoretical p", f"{p_theoretical:.6f}")
                                    met_cols[1].metric("Empirical α", f"{emp_alpha:.6f}")
                                    met_cols[2].metric("Error", f"{error:.2f}%")
                                    
                                    # Verdict
                                    if error < 5:
                                        st.success("✅ **Excellent match!** Theory predicts empirical perfectly.")
                                    elif error < 15:
                                        st.info("✓ **Good match.** Minor deviation likely due to constants.")
                                    else:
                                        st.warning("⚠ **Significant deviation.** Check recurrence or constants.")
                                
                                # Show predictions table
                                st.write("**Theoretical Predictions:**")
                                pred_data = []
                                for n in n_vals:
                                    result = akra_bazzi_predict(a_manual, b_manual, n, verbose=False)
                                    pred_data.append({
                                        'n': n,
                                        'T_theory(n)': f"{result['T_n']:.2f}",
                                        'T_empirical(n)': f"{time_vals[list(n_vals).index(n)]:.2f}"
                                    })
                                
                                pred_df = pd.DataFrame(pred_data)
                                st.dataframe(pred_df, use_container_width=True)
                                
                            except Exception as e:
                                st.error(f"Error in Akra-Bazzi calculation: {e}")
                                import traceback
                                with st.expander("Show error details"):
                                    st.code(traceback.format_exc())

# Tab 3: Data Table
with tab3:
    st.header("📋 All Experimental Data")
    
    csv_path = Path("data/runs.csv")
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        
        col1, col2 = st.columns(2)
        with col1:
            filter_algo = st.multiselect(
                "Filter by Algorithm",
                options=df['algorithm'].unique(),
                default=df['algorithm'].unique()
            )
        
        with col2:
            sort_by = st.selectbox("Sort by", ['n', 'time_ms', 'calls', 'peak_mem_bytes'])
        
        filtered_df = df[df['algorithm'].isin(filter_algo)].sort_values(sort_by)
        display_df = filtered_df[['algorithm', 'n', 'time_ms', 'calls', 'peak_mem_bytes']].copy()
        display_df['peak_mem_bytes'] = display_df['peak_mem_bytes'].apply(lambda x: f"{x/1024:.2f} KB")
        
        st.dataframe(display_df, use_container_width=True)
        
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name="recurrence_analysis.csv",
            mime="text/csv"
        )
        
        st.subheader("Statistics")
        stats_cols = st.columns(4)
        stats_cols[0].metric("Total Runs", len(filtered_df))
        stats_cols[1].metric("Algorithms", len(filter_algo))
        stats_cols[2].metric("Avg Time", f"{filtered_df['time_ms'].mean():.2f} ms")
        stats_cols[3].metric("Total Calls", f"{filtered_df['calls'].sum():,}")
    else:
        st.info("No data available yet. Run some experiments first!")

# Tab 4: Akra-Bazzi Calculator
with tab4:
    st.header("🧮 Akra-Bazzi Theorem Calculator")
    
    st.markdown("""
    Solve recurrences of the form: **T(x) = Σ aᵢT(bᵢx) + g(x)**
    
    Solution: **T(x) = Θ(x^p)** where p satisfies **Σ aᵢbᵢ^p = 1**
    """)
    
    if not AKRA_BAZZI_AVAILABLE:
        st.error("⚠ Akra-Bazzi module not available. Check imports in analyzer/akra_bazzi.py")
    else:
        input_method = st.radio("Input Method:", ["Common Patterns", "Custom Input"])
        
        if input_method == "Common Patterns":
            pattern = st.selectbox("Select Recurrence Pattern:", [
                "Merge Sort: T(n) = 2T(n/2) + n",
                "Binary Search: T(n) = T(n/2) + 1",
                "Karatsuba: T(n) = 3T(n/2) + n",
                "Strassen: T(n) = 7T(n/2) + n²",
                "Unequal Split: T(n) = T(n/2) + T(n/3) + n",
                "Adaptive Merge: T(n) = T(n/2) + T(n/4) + n",
            ])
            
            pattern_map = {
                "Merge Sort: T(n) = 2T(n/2) + n": ([2], [0.5]),
                "Binary Search: T(n) = T(n/2) + 1": ([1], [0.5]),
                "Karatsuba: T(n) = 3T(n/2) + n": ([3], [0.5]),
                "Strassen: T(n) = 7T(n/2) + n²": ([7], [0.5]),
                "Unequal Split: T(n) = T(n/2) + T(n/3) + n": ([1, 1], [0.5, 0.333]),
                "Adaptive Merge: T(n) = T(n/2) + T(n/4) + n": ([1, 1], [0.5, 0.25]),
            }
            
            a_list, b_list = pattern_map[pattern]
            
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Coefficients (aᵢ)**")
                a_input = st.text_area("Comma-separated:", "1, 1", height=80)
            with col2:
                st.write("**Fractions (bᵢ)**")
                b_input = st.text_area("Comma-separated:", "0.5, 0.333", height=80)
            
            try:
                a_list = [float(x.strip()) for x in a_input.split(',')]
                b_list = [float(x.strip()) for x in b_input.split(',')]
            except:
                a_list = None
                b_list = None
        
        if st.button("🔍 Solve Recurrence", type="primary"):
            if a_list and b_list:
                try:
                    with st.spinner("Solving..."):
                        terms = [f"{a}T({b}n)" for a, b in zip(a_list, b_list)]
                        st.info(f"**Solving:** T(n) = {' + '.join(terms)} + g(n)")
                        
                        p = solve_for_p(a_list, b_list, verbose=False)
                        
                        st.success(f"## **Solution: p = {p:.10f}**")
                        
                        verification = sum(a * (b ** p) for a, b in zip(a_list, b_list))
                        st.write(f"Verification: Σaᵢbᵢ^p = {verification:.10f}")
                        
                        if abs(p - 1.0) < 0.01:
                            st.write("**Complexity:** Θ(n log n)")
                        else:
                            st.write(f"**Complexity:** Θ(n^{p:.4f})")
                        
                        st.subheader("Predicted Values")
                        n_values_calc = [16, 32, 64, 128, 256, 512, 1024]
                        predictions = []
                        
                        for n in n_values_calc:
                            T_n = n ** p
                            predictions.append({
                                'n': n,
                                'T(n)': f"{T_n:.2f}",
                                'Ratio': f"{2**p:.4f}" if n > 16 else "-"
                            })
                        
                        st.dataframe(pd.DataFrame(predictions), use_container_width=True)
                        
                        n_plot = np.array(n_values_calc)
                        T_plot = n_plot ** p
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=n_plot, y=T_plot,
                            mode='lines+markers',
                            name=f'T(n) = n^{p:.4f}',
                            line=dict(color='blue', width=3),
                            marker=dict(size=10)
                        ))
                        
                        fig.update_layout(
                            title=f"Complexity: Θ(n^{p:.4f})",
                            xaxis_title="n", yaxis_title="T(n)",
                            xaxis_type="log", yaxis_type="log",
                            height=500
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                except Exception as e:
                    st.error(f"❌ Error: {e}")
                    import traceback
                    with st.expander("Show details"):
                        st.code(traceback.format_exc())
            else:
                st.warning("⚠ Invalid input")

# Tab 5: About
with tab5:
    st.header("ℹ️ About Recurrence Analyzer")
    
    st.markdown("""
    ### Overview
    Analyze recursive algorithm complexity through:
    1. **Empirical Testing** - Measure actual performance
    2. **Curve Fitting** - Fit to complexity functions
    3. **Theoretical Analysis** - Apply Akra-Bazzi theorem
    4. **Comparison** - Validate theory vs empirical
    
    ### Akra-Bazzi Theorem
    For **T(x) = Σ aᵢT(bᵢx) + g(x)**:
    
    Solution: **T(x) = Θ(x^p · (1 + ∫₁ˣ g(u)/u^(p+1) du))**
    
    where p satisfies: **Σ aᵢbᵢ^p = 1**
    
    ### Algorithms Implemented
    - Unequal Split: T(n) = T(n/2) + T(n/3) + n
    - Adaptive Merge: T(n) = T(n/2) + T(n/4) + n
    - Karatsuba: T(n) = 3T(n/2) + n → O(n^1.585)
    - Randomized Split with probabilistic partitioning
    """)

st.markdown("---")
st.markdown("*Recurrence Analyzer v2.0 - With Working Akra-Bazzi Integration*")