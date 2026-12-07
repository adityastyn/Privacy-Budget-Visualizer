<p align="center">
  <a href="https://adityastyn-portfolio.vercel.app/#/projects"><img src=".github/assets/banner.svg" alt="Privacy Budget Visualizer" width="100%"></a>
</p>

<p align="center">
  <img src=".github/assets/stack.svg" alt="Python · diffprivlib · OpenDP · scikit-learn · Pandas · Plotly · Streamlit" height="36">
</p>

<p align="center">
  <b>Privacy Budget Visualizer</b> — Tracks cumulative privacy loss under sequential composition across independent educational ML systems. IIT Madras, Centre for Responsible AI.
  <br><br>
  <a href="https://adityastyn-portfolio.vercel.app"><b>Portfolio</b></a> &nbsp;·&nbsp; <a href="https://github.com/adityastyn"><b>GitHub</b></a> &nbsp;·&nbsp; <a href="https://linkedin.com/in/aditya-satyanarayanan"><b>LinkedIn</b></a>
</p>

---

<!-- body -->
**Institution:** IIT Madras, Centre for Responsible AI (CeRAI)  
**Developer:** Aditya Satyanarayanan (B.Tech, SRM Institute of Science and Technology)  

---

##  Project Overview
While Differential Privacy (DP) mathematics rigorously proves that privacy loss accumulates across sequential queries, large educational institutions frequently deploy differential privacy in uncoordinated departmental silos. This project introduces a unified, cross-system tracking framework to audit cumulative privacy loss under sequential composition across independent administrative domains.

### Core Research Claim
Three independent institutional Machine Learning systems—the **Admissions Eligibility Screener**, **Scholarship/Finance Assessor**, and **Training & Placement (T&P) Predictor**—each apply Differential Privacy independently and treat their budgets as locally accounted for. No system communicates its expenditure to the others. 

Under sequential composition, a student's true cumulative privacy loss across all three systems is compounded ($\sum \varepsilon$). Because marginalized and vulnerable student subgroups (such as SC/ST/EWS/OBC categories, PWD students, first-generation learners, and low-income demographics) are queried most heavily across all three institutional silos, they burn through their privacy budgets fastest and face severe systemic over-exposure. This repository provides the instrument to detect and audit these invisible cross-system breaches.

---

##  Dataset & Source Attribution
This project uses real-world administrative foundations combined with rigorous demographic augmentation:
* **Base Dataset Name:** College Admission Dataset India
* **Source Platform:** Kaggle
* **Author/Contributor:** `kundanbedmutha`
* **Source URL:** [Kaggle College Admission Dataset India](https://www.kaggle.com/datasets/kundanbedmutha/college-admission-dataset-india)

### Data Processing Pipeline (`1_data_engine.py`)
1. **Ingestion:** The pipeline reads the raw base features from `College_Admission.csv` located locally in the project directory.
2. **Scaling & Augmentation:** It samples and scales the data to exactly 25,000 records, normalizing entrance scores and appending synthetic vulnerability markers (redacted anonymized IDs, PwD flags, first-generation attributes, and Pareto-distributed household income brackets) to generate the primary simulation input file (`PBV_Phase1_Inputs.csv`).

---

##  Technical Architecture & Frameworks
The backend engine benchmarks three major Differential Privacy frameworks on identical institutional queries to study utility degradation vs. privacy guarantees:
1. **IBM diffprivlib:** Implements the `GaussianAnalytic` mechanism with tight Rényi Differential Privacy (RDP) composition.
2. **Harvard OpenDP:** Simulated via pure Laplace noise configurations.
3. **Google DP:** Simulated via scaled Gaussian noise mechanisms.

All institutional pipelines log query parameters to shared, framework-specific JSON ledgers tracked by a centralized `BenchmarkPrivacyTracker`.

---

##  Repository File Structure
```text
Privacy-Budget-Visualizer/
│
├── 1_data_engine.py          # Data ingestion from Kaggle CSV, scaling (25k records), & vulnerability augmentation
├── 2_dp_core.py              # Framework-agnostic privacy ledger & composition engine (Basic & Advanced)
├── 3_pipelines.py            # Simulates 3 uncoordinated institutional ML silos querying student records
├── 4_exposure_and_sim.py     # Cross-system vulnerability auditor catching composed budget exhaustion
├── 5_app.py                  # Interactive Streamlit Enterprise Auditing Dashboard
│
├── requirements.txt          # Pinned project dependencies
└── .gitignore                # Excludes local environments, raw datasets, and auto-generated data caches

## License & Intellectual Property
© 2026 Aditya Satyanarayanan (IIT Madras / CeRAI). All Rights Reserved.  
This is a proprietary research codebase. Unauthorized copying, modification, or distribution of these files is strictly prohibited.
<!-- /body -->

---

<p align="center">
  <a href="https://adityastyn-portfolio.vercel.app"><img src=".github/assets/footer.svg" alt="Aditya Satyanarayanan · portfolio" width="100%"></a>
</p>
