# --- 2_dp_core.py ---

import os
import json
import numpy as np
from datetime import datetime

class BenchmarkPrivacyTracker:
    def __init__(self, framework_name="IBM_diffprivlib", ledger_dir="ledgers"):
        self.framework_name = framework_name
        self.ledger_dir = ledger_dir
        os.makedirs(self.ledger_dir, exist_ok=True)
        self.ledger_path = os.path.join(self.ledger_dir, f"ledger_{framework_name.lower()}.json")
        self.entries = []
        self._save_ledger()

    def _save_ledger(self):
        with open(self.ledger_path, "w") as f:
            json.dump(self.entries, f, indent=4)

    def _compute_advanced_composition(self, eps_list, delta_total):
        if not eps_list: return 0.0
        # Dwork-Roth Bound calculation
        sum_eps_sq = sum(e**2 for e in eps_list)
        adv_eps = np.sqrt(2 * sum_eps_sq * np.log(1.0 / max(delta_total, 1e-12))) + sum_eps_sq
        
        # CRITICAL FIX: The actual applied bound is the minimum of the linear sum and the probabilistic bound.
        # This prevents the advanced bound from algebraically exceeding the basic sum in small-k scenarios.
        return float(min(sum(eps_list), adv_eps))

    def log_event(self, system_id, system_name, epsilon, delta, mechanism, sensitivity, query_type, true_val, dp_val, features, subgroup_name, subgroup_count):
        noise_scale = float(sensitivity / max(epsilon, 1e-9))
        abs_err = float(abs(true_val - dp_val))
        rel_err = float((abs_err / max(abs(true_val), 1e-9)) * 100.0) if true_val != 0 else 0.0
        theoretical_worst_case = float((3.0 * noise_scale / max(abs(true_val), 1e-9)) * 100.0)
        
        existing_eps = [e.get("privacy_cost", {}).get("epsilon_spent", 0.0) for e in self.entries]
        existing_eps.append(epsilon)

        entry = {
            "system_id": system_id,
            "system": system_name,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "dp_metadata": {"framework": self.framework_name},
            "privacy_cost": {
                "epsilon_spent": float(epsilon),
                "mechanism": mechanism,
                "global_sensitivity": float(sensitivity),
                "noise_scale": noise_scale
            },
            "composition_audit": {
                "cumulative_basic_epsilon": float(sum(existing_eps)),
                "cumulative_advanced_epsilon": self._compute_advanced_composition(existing_eps, delta)
            },
            "utility_metrics": {
                "query_type": query_type,
                "true_value": float(true_val),
                "dp_value": float(dp_val),
                "relative_error_pct": rel_err,
                "expected_noise_scale": noise_scale,
                "theoretical_worst_case_error_pct": theoretical_worst_case
            },
            "subgroup_exposure": {
                "primary_vulnerable_subgroup": subgroup_name,
                "subgroup_query_count": int(subgroup_count)
            }
        }
        self.entries.append(entry)
        self._save_ledger()
        print(f"      [Ledger] {system_id} | True: {true_val:.2f} -> DP: {dp_val:.2f}")