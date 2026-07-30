# --- 3_pipelines.py ---
import pandas as pd
import numpy as np
import os
import importlib
from diffprivlib.mechanisms import GaussianAnalytic

dp_core = importlib.import_module("2_dp_core")

def apply_dp_noise(true_val, eps, sensitivity, delta=1e-5):
    """Standalone DP generator to add noise before logging to the accountant."""
    mech = GaussianAnalytic(epsilon=eps, delta=delta, sensitivity=sensitivity)
    dp_val = mech.randomise(true_val)
    return dp_val

class Pipeline1_Eligibility:
    def __init__(self, tracker, eps=0.35, delta=1e-5):
        self.eps = eps
        self.delta = delta
        self.tracker = tracker
        
    def run(self, df):
        # Updated to use new academic features
        features = ['number_of_exam_attempts', 'entrance_score_normalized']
        X = df[features].fillna(df[features].mean())
        
        # Dummy ML prediction for DP query target (Eligibility thresholding)
        cutoff = df['entrance_score_normalized'].median()
        df['is_eligible'] = (df['entrance_score_normalized'] > cutoff).astype(int)
        
        # Target Subgroup
        vuln_mask = df['category'].isin(['sc', 'st', 'obc', 'ews']) & (df['residential_tier'] == 'Rural')
        true_mean_prob = df.loc[vuln_mask, 'is_eligible'].mean() if vuln_mask.sum() > 0 else 0
        
        sensitivity = 1.0 / max(vuln_mask.sum(), 1)
        
        # Apply DP directly, then Log
        dp_val = apply_dp_noise(true_mean_prob, self.eps, sensitivity, self.delta)
        
        self.tracker.log_event(
            system_id="SYS_01_ADM",
            system_name="System 1 - Admissions",
            epsilon=self.eps,
            delta=self.delta,
            mechanism="Gaussian",
            sensitivity=sensitivity,
            query_type="Mean ML Eligibility Prob",
            true_val=true_mean_prob,
            dp_val=dp_val,
            features=features,
            subgroup_name="Rural SC/ST/OBC/EWS",
            subgroup_count=vuln_mask.sum()
        )
        return df

class Pipeline2_Scholarship:
    def __init__(self, tracker, eps=0.25, delta=1e-5):
        self.eps = eps
        self.delta = delta
        self.tracker = tracker

    def run(self, df):
        target_mask = df['scholarship_applicant_flag'] == True
        target_group = df[target_mask]
        
        upper_bound = df['parental_income_lpa'].quantile(0.99)
        clipped_income = target_group['parental_income_lpa'].clip(upper=upper_bound)
        true_mean_clipped = clipped_income.mean() if len(target_group) > 0 else 0
        
        sens_clipped = upper_bound / max(len(target_group), 1)
        
        # Apply DP directly, then Log
        dp_clipped = apply_dp_noise(true_mean_clipped, self.eps, sens_clipped, self.delta)
        
        self.tracker.log_event(
            system_id="SYS_02_FIN",
            system_name="System 2 - Scholarship",
            epsilon=self.eps,
            delta=self.delta,
            mechanism="Gaussian",
            sensitivity=sens_clipped,
            query_type="Mean Income (Bounded)",
            true_val=true_mean_clipped,
            dp_val=dp_clipped,
            features=['parental_income_lpa'],
            subgroup_name="Scholarship Applicants",
            subgroup_count=len(target_group)
        )
        return df

class Pipeline3_Placements:
    def __init__(self, tracker, eps=0.20, delta=1e-5):
        self.eps = eps
        self.delta = delta
        self.tracker = tracker

    def run(self, df):
        features = ['number_of_exam_attempts', 'entrance_score_normalized']
        df['placed_flag'] = df['entrance_score_normalized'] > df['entrance_score_normalized'].quantile(0.6)
        vuln_mask = df['is_pwd'] | df['minority_religion_flag']
        
        true_count = df[vuln_mask & df['placed_flag']].shape[0]
        sensitivity = 1.0
        
        # Apply DP directly, then Log
        dp_count = apply_dp_noise(true_count, self.eps, sensitivity, self.delta)
        
        self.tracker.log_event(
            system_id="SYS_03_PLC",
            system_name="System 3 - Placements",
            epsilon=self.eps,
            delta=self.delta,
            mechanism="Gaussian",
            sensitivity=sensitivity,
            query_type="Count Vulnerable Placed",
            true_val=true_count,
            dp_val=dp_count,
            features=features,
            subgroup_name="PWD/Minority Students",
            subgroup_count=vuln_mask.sum()
        )
        return df

def run_isolated_baseline(df_main, framework_name="ibm_diffprivlib"):
    print(f"  > [ RUNNING BASELINE: ISOLATED SYSTEMS ({framework_name}) ]")
    
    # Run pipelines completely isolated from each other
    t1 = dp_core.BenchmarkPrivacyTracker(framework_name=f"sys1_only_{framework_name}")
    Pipeline1_Eligibility(t1, eps=0.35).run(df_main)
    
    t2 = dp_core.BenchmarkPrivacyTracker(framework_name=f"sys2_only_{framework_name}")
    Pipeline2_Scholarship(t2, eps=0.25).run(df_main)
    
    t3 = dp_core.BenchmarkPrivacyTracker(framework_name=f"sys3_only_{framework_name}")
    Pipeline3_Placements(t3, eps=0.20).run(df_main)
    
    print("  > [ ISOLATED BASELINE COMPLETE ] - No cross-system syncing occurred.")

if __name__ == "__main__":
    if not os.path.exists("PBV_Phase1_Inputs.csv"):
        print("CRITICAL ERROR: PBV_Phase1_Inputs.csv not found. Run 1_data_engine.py first.")
        exit(1)
        
    df_main = pd.read_csv("PBV_Phase1_Inputs.csv")
    
    # Standardize category names to lowercase to prevent masking bugs
    df_main['category'] = df_main['category'].str.lower()
    
    frameworks_to_test = ["ibm_diffprivlib", "harvard_opendp", "google_pydp"]
    
    for fw in frameworks_to_test:
        print(f"\n[ RUNNING SOLUTION: SHARED LEDGER ({fw.upper()}) ]")
        tracker = dp_core.BenchmarkPrivacyTracker(framework_name=fw)
        
        # 1. Run Shared Tracker (The Solution)
        Pipeline1_Eligibility(tracker, eps=0.35).run(df_main)
        Pipeline2_Scholarship(tracker, eps=0.25).run(df_main)
        Pipeline3_Placements(tracker, eps=0.20).run(df_main)
        
        # 2. Run Isolated Trackers (The Problem)
        run_isolated_baseline(df_main, framework_name=fw)