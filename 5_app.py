# --- 5_app.py ---

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json

# ==========================================
# PAGE CONFIGURATION & CACHING
# ==========================================
st.set_page_config(
    page_title="Enterprise Privacy Budget Auditor",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_exposure_data(framework_key="ibm_diffprivlib"):
    file_path = f"PBV_CrossSystem_Exposure_{framework_key}.csv"
    if not os.path.exists(file_path): 
        file_path = "PBV_CrossSystem_Exposure.csv"
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    return None

@st.cache_data
def load_all_ledgers():
    ledgers = {}
    if os.path.exists("ledgers"):
        for file in os.listdir("ledgers"):
            if file.startswith("ledger_") and file.endswith(".json"):
                fw_name = file.replace("ledger_", "").replace(".json", "").lower()
                with open(os.path.join("ledgers", file), "r") as f:
                    try:
                        ledgers[fw_name] = json.load(f)
                    except json.JSONDecodeError:
                        continue
    return ledgers

ledgers = load_all_ledgers()

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("Privacy Budget Visualizer")
st.sidebar.markdown("**Developed By: Aditya Satyanarayanan**")
st.sidebar.divider()

if not ledgers:
    st.error("Institutional ledgers missing. Execute backend pipelines.")
    st.stop()

fw_options = {
    "IBM Diffprivlib": "ibm_diffprivlib",
    "Harvard OpenDP": "harvard_opendp",
    "Google DP": "google_dp"
}

available_fws = [k for k, v in fw_options.items() if v in ledgers]
if not available_fws:
    st.error("No valid framework ledgers found.")
    st.stop()

selected_framework_display = st.sidebar.selectbox("Select Primary DP Framework", options=available_fws)
current_fw_key = fw_options[selected_framework_display]

# Explanation for the framework dropdown
st.sidebar.caption("*Note: Privacy budget expenditure (Tabs 1 & 2) is mathematically identical across all frameworks. This selection directly controls the utility distortion and noise metrics analyzed in Tab 3.*")

df_exposure = load_exposure_data(current_fw_key)
if df_exposure is None:
    st.error("Exposure tracking dataset missing. Run 4_exposure_and_sim.py.")
    st.stop()

max_observed_eps = float(df_exposure['composed_epsilon'].max())
policy_threshold = st.sidebar.slider(
    "Global Policy Threshold Limit (ε)", 
    min_value=0.10, 
    max_value=max(3.0, np.ceil(max_observed_eps)), 
    value=1.00, 
    step=0.10,
    help="Maximum cumulative privacy loss permitted per student record across institutional silos."
)

st.sidebar.markdown(
    "<br><br><br><br><div style='font-size: 0.75em; color: gray; text-align: left;'>"
    "Centre for Responsible AI, Wadhwani School of Data Science and AI, IIT Madras"
    "</div>", 
    unsafe_allow_html=True
)

# ==========================================
# MAIN HEADER
# ==========================================
st.title("Enterprise Privacy Budget Auditing System")
# Raw string (r"...") fixes the LaTeX \varepsilon rendering issue
st.markdown(r"An institutional instrument tracking sequential differential privacy composition, cross-domain epsilon accumulation ($\sum \varepsilon$), and statistical utility degradation across multi-phase machine learning pipelines.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Tab 1: The Gap (Cross-System Tracking)", 
    "Tab 2: Who Bears the Cost (Demographic Disparity)", 
    "Tab 3: The Utility Price (Small-N Catastrophe)", 
    "Tab 4: Framework Comparison"
])

# ==========================================
# TAB 1: THE GAP
# ==========================================
with tab1:
    st.markdown("### The Structural Gap in Isolated Privacy Budgeting")
    
    total_records = len(df_exposure)
    over_budget_df = df_exposure[df_exposure['composed_epsilon'] > policy_threshold]
    total_breaches = len(over_budget_df)
    breach_pct = (total_breaches / max(total_records, 1)) * 100
    
    is_stress = df_exposure['stress_cohort_id'] == 'STRESS' if 'stress_cohort_id' in df_exposure.columns else pd.Series([False] * total_records, index=df_exposure.index)
    is_normal = ~is_stress
    
    stress_breaches = len(df_exposure[is_stress & (df_exposure['composed_epsilon'] > policy_threshold)])
    normal_breaches = len(df_exposure[is_normal & (df_exposure['composed_epsilon'] > policy_threshold)])
    
    stress_breach_rate = (stress_breaches / max(len(df_exposure[is_stress]), 1)) * 100
    normal_breach_rate = (normal_breaches / max(len(df_exposure[is_normal]), 1)) * 100
    ratio = (stress_breach_rate / normal_breach_rate) if normal_breach_rate > 0 else float('inf')

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Audited Records", f"{total_records:,}")
    c2.metric(f"Policy Exceedances", f"{total_breaches:,} ({breach_pct:.1f}%)")
    c3.metric("Max Composed Epsilon", f"{max_observed_eps:.2f} ε")
    c4.metric("Micro-Cohort Breach Rate", f"{stress_breach_rate:.1f}%")
    c5.metric("Normal Cohort Breach Rate", f"{normal_breach_rate:.2f}%")
    c6.metric("Vulnerability Multiplier", f"{ratio:.0f}x" if ratio != float('inf') else "INF", delta="Systemic Disparity", delta_color="inverse")
        
    st.divider()
    r1_c1, r1_c2 = st.columns([1, 1])
    
    with r1_c1:
        df_exposure['_max_single'] = df_exposure[['sys1_epsilon', 'sys2_epsilon', 'sys3_epsilon']].max(axis=1)
        df_exp_grouped = df_exposure.groupby('category').agg(
            max_single_sys=('_max_single', 'mean'),
            mean_composed=('composed_epsilon', 'mean')
        ).reset_index()
        
        df_melted_sys = df_exp_grouped.melt(id_vars='category', value_vars=['max_single_sys', 'mean_composed'], var_name='Epsilon View', value_name='Epsilon Value')
        df_melted_sys['Epsilon View'] = df_melted_sys['Epsilon View'].map({'max_single_sys': 'Highest Single-System Report', 'mean_composed': 'Actual Composed (Invisible)'})
        
        fig_sys_gap = px.bar(df_melted_sys, x='category', y='Epsilon Value', color='Epsilon View', barmode='group', title="The Invisible Cost: Isolated Reporting vs True Composition", labels={'category': 'Statutory Category'})
        fig_sys_gap.add_hline(y=policy_threshold, line_dash="dash", line_color="red", annotation_text=f"Policy Limit ({policy_threshold} ε)")
        st.plotly_chart(fig_sys_gap)
        st.caption("Compares the highest epsilon observed by any single isolated department against the true, hidden composed epsilon across all systems.")

    with r1_c2:
        if 'total_system_hits' in df_exposure.columns:
            overlap_dist = df_exposure.groupby(['category', 'total_system_hits']).size().reset_index(name='Student Count')
            overlap_dist['total_system_hits'] = overlap_dist['total_system_hits'].astype(str) + " System(s)"
            fig_overlap = px.bar(overlap_dist, x='category', y='Student Count', color='total_system_hits', title="Structural Intersectionality: Systems Queried per Demographic", labels={'category': 'Statutory Category'})
            st.plotly_chart(fig_overlap)
            st.caption("Illustrates how marginalized demographics are structurally forced through more sequential inclusion pipelines than general populations.")

    st.markdown("### Sequential Privacy Budget Exhaustion by Demographic")
    traj_data_cat = []
    for cat in df_exposure['category'].unique():
        cat_df = df_exposure[df_exposure['category'] == cat]
        mean_sys1 = cat_df['sys1_epsilon'].mean()
        mean_sys2 = cat_df['sys2_epsilon'].mean()
        mean_sys3 = cat_df['sys3_epsilon'].mean()
        traj_data_cat.extend([
            {"Category": cat, "Stage": "1. Admissions", "Cumulative Epsilon": mean_sys1},
            {"Category": cat, "Stage": "2. Finance", "Cumulative Epsilon": mean_sys1 + mean_sys2},
            {"Category": cat, "Stage": "3. Placements", "Cumulative Epsilon": mean_sys1 + mean_sys2 + mean_sys3}
        ])
        
    fig_traj_cat = px.line(pd.DataFrame(traj_data_cat), x="Stage", y="Cumulative Epsilon", color="Category", markers=True, title="Average Cumulative Budget Depletion Across Institutional Lifecycle")
    fig_traj_cat.add_hline(y=policy_threshold, line_dash="dash", line_color="red", annotation_text="Policy Threshold")
    st.plotly_chart(fig_traj_cat)
    st.caption("Tracks the cumulative sum of privacy budget expended at each stage of the university lifecycle for different demographic groups.")

# ==========================================
# TAB 2: WHO BEARS THE COST
# ==========================================
with tab2:
    st.markdown("### Demographic Disparity in Budget Exhaustion")
    r2_c1, r2_c2 = st.columns([1, 1])
    
    with r2_c1:
        fig_violin = px.violin(df_exposure, x="category", y="composed_epsilon", color="category", box=True, points="outliers", title="Epsilon Distribution Shape by Category", labels={"category": "Statutory Category", "composed_epsilon": "Composed Epsilon (ε)"})
        if is_stress.any():
            stress_points = df_exposure[is_stress]
            fig_violin.add_trace(go.Scatter(x=stress_points['category'], y=stress_points['composed_epsilon'], mode='markers', marker=dict(color='black', symbol='x', size=10), name='Stress Cohort Injection'))
        fig_violin.add_hline(y=policy_threshold, line_dash="dash", line_color="red")
        st.plotly_chart(fig_violin)
        st.caption("Shows the full distribution shape of privacy budget exhaustion, explicitly highlighting the extreme upper tail experienced by SC/ST cohorts.")
        
    with r2_c2:
        flags = ['is_pwd', 'minority_religion_flag', 'first_generation_student', 'single_parent_flag', 'scholarship_applicant_flag']
        flag_means = []
        for flag in flags:
            if flag in df_exposure.columns:
                flag_means.append({"Vulnerability Flag": flag.replace('_', ' ').title(), "Mean Epsilon": df_exposure[df_exposure[flag] == True]['composed_epsilon'].mean()})
        
        if flags:
            baseline_mean = df_exposure[~df_exposure[flags].any(axis=1)]['composed_epsilon'].mean() if len(flags) > 1 else df_exposure[~df_exposure[flags[0]]]['composed_epsilon'].mean()
            df_flags = pd.DataFrame(flag_means).sort_values(by="Mean Epsilon", ascending=True)
            fig_flags = px.bar(df_flags, x="Mean Epsilon", y="Vulnerability Flag", orientation='h', title="Single-Factor Exposure: Which Flag Costs the Most Privacy?")
            fig_flags.add_vline(x=baseline_mean, line_dash="dot", line_color="green", annotation_text="Baseline (No Flags)")
            st.plotly_chart(fig_flags)
            st.caption("Isolates individual socio-economic flags to identify precisely which structural trait forces the highest algorithmic exposure.")

    r3_c1, r3_c2 = st.columns([1, 1])
    with r3_c1:
        income_col = 'family_income_lpa' if 'family_income_lpa' in df_exposure.columns else ('parental_income_lpa' if 'parental_income_lpa' in df_exposure.columns else None)
        if income_col:
            df_exposure['is_wealth_outlier'] = df_exposure[income_col] > 50.0 
            fig_income = px.scatter(df_exposure, x=income_col, y="composed_epsilon", color="is_wealth_outlier", title="Income Distribution vs Privacy Exhaustion", labels={income_col: "Income (LPA, Log Scale)", "composed_epsilon": "Composed Epsilon (ε)"}, log_x=True, color_discrete_map={True: 'red', False: 'blue'})
            fig_income.add_hline(y=policy_threshold, line_dash="dash", line_color="red")
            st.plotly_chart(fig_income)
            st.caption("Maps family income against privacy exhaustion, demonstrating the Pareto tail outlier effect on Unbounded Mean queries.")
            
    with r3_c2:
        index_col = 'systemic_exposure_index' if 'systemic_exposure_index' in df_exposure.columns else ('intersectional_vulnerability_index' if 'intersectional_vulnerability_index' in df_exposure.columns else None)
        if index_col:
            bins, labels = [-1, 2, 4, 6, 100], ['Low (0-2)', 'Moderate (3-4)', 'High (5-6)', 'Critical (7+)']
            df_exposure['Index Bin'] = pd.cut(df_exposure[index_col], bins=bins, labels=labels)
            fig_binned = px.box(df_exposure, x="Index Bin", y="composed_epsilon", color="category", title="Systemic Vulnerability Index vs Composition")
            fig_binned.add_hline(y=policy_threshold, line_dash="dash", line_color="red")
            st.plotly_chart(fig_binned)
            st.caption("Validates the direct mathematical correlation between purely demographic intersectionality and total privacy budget depletion.")

# ==========================================
# TAB 3: THE UTILITY PRICE
# ==========================================
with tab3:
    st.markdown(r"### <span style='color: red;'>CRITICAL DISCOVERY: Small-N Catastrophe (Placement Count Query)</span>", unsafe_allow_html=True)
    
    utility_data = []
    for fw, l_data in ledgers.items():
        for entry in l_data:
            m = entry.get('utility_metrics', {})
            s = entry.get('subgroup_exposure', {})
            c = entry.get('privacy_cost', {})
            
            utility_data.append({
                "Framework": fw,
                "Pipeline Domain": entry.get('system_id', 'Unknown'),
                "Targeted Sub-Cohort": s.get('primary_vulnerable_subgroup', 'General Data'),
                "Sample Size N": s.get('subgroup_query_count', 0),
                "True Value": m.get('true_value', 0),
                "DP Value": m.get('dp_value', 0),
                "Relative Error (%)": m.get('relative_error_pct', 0),
                "Expected Noise Scale": c.get('noise_scale', m.get('expected_noise_scale', 0)),
                "Theoretical Worst Case (%)": m.get('theoretical_worst_case_error_pct', 0),
                "Sensitivity": c.get('global_sensitivity', 1.0)
            })
            
    df_all_util = pd.DataFrame(utility_data)
    df_all_util['Relative Error (%)'] = pd.to_numeric(df_all_util['Relative Error (%)'], errors='coerce').fillna(100.0)
    
    df_util_current = df_all_util[df_all_util['Framework'] == current_fw_key]
    sys3_data = df_util_current[df_util_current['Pipeline Domain'] == 'SYS_03_PLC']
    
    if not sys3_data.empty:
        s3 = sys3_data.iloc[0]
        st.markdown(f"**Target:** {s3['Targeted Sub-Cohort']} (N={s3['Sample Size N']})")
        
        uc1, uc2, uc3, uc4 = st.columns(4)
        uc1.metric("True Signal", f"{s3['True Value']:.0f}")
        uc2.metric("DP Output", f"{s3['DP Value']:.2f}")
        uc3.metric("Observed Error", f"{s3['Relative Error (%)']:.2f}%")
        uc4.metric("Theoretical Worst-Case Error", f"{s3['Theoretical Worst Case (%)']:.2f}%", delta="Max Disturbance", delta_color="inverse")
    
    st.divider()
    r4_c1, r4_c2 = st.columns([1, 1])
    
    with r4_c1:
        fig_err_size = px.scatter(
            df_all_util, x="Sample Size N", y="Relative Error (%)", color="Targeted Sub-Cohort",
            title="The Mathematical Inevitability: Error vs Sample Size", log_x=True, log_y=False, hover_data=["Pipeline Domain", "Framework"]
        )
        fig_err_size.add_hline(y=20, line_dash="dot", line_color="green", annotation_text="Practical Utility Limit (20%)")
        fig_err_size.add_hline(y=100, line_dash="dash", line_color="red", annotation_text="Semantic Meaninglessness (100%)")
        st.plotly_chart(fig_err_size)
        st.caption("Plots the fundamental DP tradeoff: as the demographic sample size (N) shrinks, the relative error injected by noise grows exponentially.")

    with r4_c2:
        df_melt_util = df_util_current.melt(id_vars=['Pipeline Domain'], value_vars=['True Value', 'DP Value'], var_name='Measurement', value_name='Value')
        fig_true_dp = px.bar(
            df_melt_util, x='Pipeline Domain', y='Value', color='Measurement', barmode='group',
            title=f"Signal vs Noise Distortion ({selected_framework_display})", color_discrete_map={'True Value': '#2ca02c', 'DP Value': '#d62728'}
        )
        st.plotly_chart(fig_true_dp)
        st.caption("Directly compares the unperturbed mathematical truth against the noise-injected DP output for the currently selected framework.")
        
    st.markdown("### Global Pipeline Deviation Ledger")
    display_cols = ['Pipeline Domain', 'Framework', 'Targeted Sub-Cohort', 'Sample Size N', 'True Value', 'DP Value', 'Relative Error (%)']
    st.dataframe(
        df_all_util[display_cols].style.map(lambda v: 'color: green' if v < 10 else 'color: orange' if v < 50 else 'color: red', subset=['Relative Error (%)'])
        .format({"True Value": "{:.3f}", "DP Value": "{:.3f}", "Relative Error (%)": "{:.2f}%"})
    )
    st.caption("A comprehensive, sortable audit log recording exact analytical degradation across all deployed pipelines and frameworks.")

# ==========================================
# TAB 4: FRAMEWORK COMPARISON
# ==========================================
with tab4:
    st.markdown("### Algorithm Mechanics: How Framework Choice Alters Institutional Harm")
    r5_c1, r5_c2 = st.columns([1, 1])
    
    with r5_c1:
        fw_comparison = []
        for fw, ledger in ledgers.items():
            if ledger:
                comp_audit = ledger[-1].get('composition_audit', {})
                fw_comparison.append({
                    "Framework": fw,
                    "Basic Composition (Linear)": comp_audit.get('cumulative_basic_epsilon', 0.0),
                    "Advanced Composition (Probabilistic)": comp_audit.get('cumulative_advanced_epsilon', 0.0)
                })
        
        if fw_comparison:
            df_fw_melted = pd.DataFrame(fw_comparison).melt(id_vars="Framework", var_name="Composition Theorem", value_name="Calculated Epsilon (ε)")
            fig_fw = px.bar(df_fw_melted, x="Framework", y="Calculated Epsilon (ε)", color="Composition Theorem", barmode="group", title="Composition Math: Headroom Created by Probabilistic Bounds")
            fig_fw.add_hline(y=policy_threshold, line_dash="dash", line_color="red")
            st.plotly_chart(fig_fw)
            st.caption("Contrasts the worst-case linear addition bound against probabilistic Advanced Composition (Dwork-Roth) bounds for each framework.")
            
    with r5_c2:
        traj_data_fw = []
        for fw, ledger in ledgers.items():
            if not ledger: continue
            traj_data_fw.append({"Framework": fw, "Sequential Query": "Start", "Cumulative Epsilon": 0.0})
            for step, entry in enumerate(ledger):
                comp_audit = entry.get('composition_audit', {})
                traj_data_fw.append({
                    "Framework": fw,
                    "Sequential Query": f"Step {step+1}: {entry.get('system_id', 'SYS')}",
                    "Cumulative Epsilon": comp_audit.get('cumulative_advanced_epsilon', 0.0)
                })
                
        if traj_data_fw:
            fig_traj_fw = px.line(pd.DataFrame(traj_data_fw), x="Sequential Query", y="Cumulative Epsilon", color="Framework", markers=True, title="Total Budget Spend is Framework-Invariant")
            st.plotly_chart(fig_traj_fw)
            st.caption("Proves that all three frameworks consume the exact same epsilon budget at each pipeline step.")

    st.markdown("---")
    st.markdown("*(Note: Total budget spend across pipelines is framework-invariant. All three frameworks consume the identical linear sum or advanced composition bounds at each step, meaning their trajectory lines perfectly overlap.)*" )

    st.markdown("### But Utility Degradation is NOT Framework-Invariant")
    fig_fw_err = px.bar(df_all_util, x="Pipeline Domain", y="Relative Error (%)", color="Framework", barmode="group", title="Relative Error Variance by DP Engine (Same Epsilon, Different Noise Models)")
    st.plotly_chart(fig_fw_err)
    st.caption("Demonstrates that while budget consumption remains identical, differing algorithmic parameterizations destroy data utility at wildly varying rates.")
    
    st.markdown("### Noise Scale Calibration Engine Details")
    pivot_df = df_all_util.pivot_table(
        index=['Pipeline Domain', 'Sensitivity'], 
        columns='Framework', 
        values=['Expected Noise Scale', 'Relative Error (%)'],
        aggfunc='first'
    )
    pivot_df.columns = [f'{col[1]} {col[0]}' for col in pivot_df.columns]
    st.dataframe(pivot_df.style.format(precision=3))
    st.caption("Explicitly details the underlying mathematical sensitivity and noise scales parameterized by each unique library engine.")