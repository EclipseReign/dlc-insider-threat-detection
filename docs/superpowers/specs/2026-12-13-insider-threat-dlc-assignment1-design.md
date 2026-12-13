# Design Document: Insider Threat Detection Using Behavioral Analytics and Deep Learning (DLC Assignment 1 — Adapted to Diploma Project)

- **Course:** DLC — Deep Learning in Cybersecurity (Astana IT University, Academic Year 2026–2027)
- **Assessment:** Assignment 1 (Harder Version, 25 points + English Oral Defence)
- **Team:** Denis Revenko (ML & Behavioral Analytics), Alibek Zharmuhambetuly (Cybersecurity & System Engineering), Group CS-2410
- **Project Title:** *Development of a System for Insider Threat Detection Using Behavioral Analytics and Machine Learning*
- **Workspace:** `C:\DL`
- **Date:** 2026-12-13
- **Status:** Reviewed (Builder Check completed; ready for user approval)

---

## 1. Intent & Why

This project delivers a complete, reproducible, 25/25-grade submission for **DLC Assignment 1** while directly advancing **Milestone 2** of Denis Revenko and Alibek Zharmuhambetuly's diploma project (*Full CMU CERT r4.2 ingestion, leakage-free behavioral profiling, and rigorous benchmarking*).

Rather than executing Assignment 1 on the generic network-flow dataset (CIC-IDS2017) as an isolated exercise, the entire four-part deep learning and classical ML benchmark is adapted to **CMU SEI CERT Insider Threat Test Dataset r4.2**—the benchmark committed to in the team's First Pre-Defense. Every methodological requirement of the Assignment 1 rubric maps 1-to-1 onto insider-threat behavioral analytics so that all experiments, models, error analyses, and code directly strengthen both the DLC oral defence and the diploma thesis.

### Explicit Mapping from `Assignment1_DLC.pdf` Rubric (25 Points)

| Rubric Part | Weight | Original PDF Requirement | Adapted CERT r4.2 Implementation |
|---|---|---|---|
| **Part A: Data Prep & Split Audit** | 7 pts | EDA (`NaN`/`±Inf`/duplicates/zero-variance), leakage audit with justified drops, leak-free 70/15/15 split with zero session/group overlap & shift check, strict train-only scaling/imputation | Full raw & user-day EDA across 4 log sources + `answers`, comprehensive leakage audit (dropping identifiers, raw text, LDAP termination proxy, unbounded `prior_active_days` calendar proxy, future rolling windows), incident-atomic user-disjoint 70/15/15 split with programmatic overlap proofs, KS/PSI shift audit, train-only `ColumnTransformer` |
| **Part B: Classical Baselines** | 5 pts | Tuned Logistic Regression + tuned tree ensemble (`HistGradientBoosting`/`LightGBM`/RF) timed (`train time` & `ms / 1,000` samples) on identical splits | Validation-tuned `LogisticRegression` + validation-tuned `LightGBM` (`LGBMClassifier`) on exact same splits & train-fitted preprocessing, timed wall-clock fit (s) & batched inference (`ms / 1,000 user-days`) |
| **Part C: PyTorch MLP & Thresholding** | 7 pts | Custom `nn.Module` MLP (≥2 hidden layers, norm, dropout, justified architectural choice), `AdamW`, class-imbalance loss (`BCEWithLogitsLoss(pos_weight=...)` and/or Focal Loss), early stopping on Val PR-AUC with checkpoint restore, learning curves, validation-calibrated threshold selection (no blind `0.5`) | Custom `ResidualBehavioralMLP` (Pre-Norm Bottleneck Residual Blocks, LayerNorm, SiLU, Dropout, CosineAnnealingLR + warmup), AdamW tuned on Val, weighted BCE vs. Focal Loss comparison, Early Stopping on Val PR-AUC, post-hoc Temperature Scaling probability calibration (ECE/Brier/Reliability Diagram), plus Validation-locked operating threshold maximizing F1 under SOC `FPR ≤ 1.0%` |
| **Part D: Multi-Seed, Shift & Error Analysis** | 6 pts | ≥3-seed (`mean ± std`) Test table (PR-AUC, Precision, Recall, Macro/Weighted F1, FPR, train/inference time, MLP params), regime-shift stress-test, confusion matrices + ≥3 concrete error analyses | 3-seed (`42, 1024, 2026`) Test benchmark table + per-scenario Recall + SOC Top-K operational recall, **2 regime-shift stress-tests** (Zero-Shot Unseen Scenario 3 + Temporal Drift & Sudden Overtime Surge), confusion matrices + **4 concrete Test forensic error cases** |

*Course Policy Compliance:* Offline open data only (`CMU SEI CERT r4.2`, DOI `10.1184/R1/12841247.v1`); English deliverables ready for Moodle & English oral defence; full dataset/literature citations and explicit Generative AI Disclosure with verified student contributions (Denis Revenko & Alibek Zharmuhambetuly) included in both the Notebook and `README.md`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Full Rubric Coverage (25/25 points):** Satisfy every requirement of Parts A–D with real executed metrics on CMU CERT r4.2, including an upfront rubric-alignment table in the notebook so the evaluator sees direct 1-to-1 compliance.
2. **Diploma Alignment:** Preserve metadata-only privacy (no raw email/file/URL payload NLP), `user-day` behavioral modeling, strictly-past rolling Median/MAD z-deviations (`shift(1)`), natural Test prevalence, and realistic SOC false-alarm budgets.
3. **Clean Reproducible Execution Contract:** Modular Python package (`src/insider_dlc/`), automated leakage/model tests (`tests/`), CLI runner (`scripts/run_all.py`), and a live-executing submission Jupyter Notebook (`notebooks/DLC_Assignment1_Insider_Threat_Detection.ipynb`) that imports `src/insider_dlc/`, loads the cached processed user-day Parquet (auto-building if absent), and executes all audits, model training, multi-seed runs, stress-tests, and plots cleanly on "Restart & Run All" in ~3–5 minutes on GTX 1650.

### Non-Goals
- Building the diploma's FastAPI/PostgreSQL/Streamlit/Docker production stack inside `C:\DL`.
- Ingesting `http.csv` (14.5 GB raw URL/HTML payloads) or running NLP/GNN payload models.
- Applying SMOTE/ADASYN/undersampling to Validation or Test sets.

### Anti-Goals (Failure Conditions Even If Code Runs)
- **Any data leakage:** random row shuffling across a user's timeline, splitting a Scenario 3 `(perpetrator, compromised_supervisor)` incident across Train and Test, computing rolling Median/MAD or `home_pc` using future days, leaking employee resignation via LDAP disappearance, leaking calendar date via unbounded `prior_active_days`, or fitting scalers/imputers/encoders outside Train.
- **Blind 0.5 thresholding** on ~0.16% positive insider user-days.
- **Degenerate empty-positive splits** (e.g., naive calendar tail cut on `2011-03..2011-05`).
- **Hardcoded or fabricated metrics:** every figure, table, latency, and forensic error case must come from live executed runs on CMU CERT r4.2.

---

## 3. Constraints & Environment

- **Hardware (verified locally):**
  - CPU: AMD Ryzen 7 3750H (4 cores / 8 logical threads)
  - RAM: 13.9 GB
  - GPU: NVIDIA GeForce GTX 1650 (4 GB VRAM, CUDA 13.4 driver)
  - Disk: ~41.5 GB free on `C:\`
- **Software Stack:** Python 3.12 in isolated project `.venv` via `uv`, PyTorch (CUDA-enabled), scikit-learn, LightGBM, pandas, NumPy, SciPy, PyArrow, matplotlib, seaborn, Jupyter / nbformat / nbconvert, pytest, Git.
- **Verified Data Source (public, ungated):**
  - Hugging Face mirror `jinmang2/cert_insider_threat` hosting official CMU SEI CERT r4.2 (`DOI: 10.1184/R1/12841247.v1`):
    - `r4.2/logon.csv` (58.5 MB), `r4.2/device.csv` (29.0 MB), `r4.2/file.csv` (193.1 MB)
    - `r4.2/email.csv` (1,362.1 MB — streamed in chunks dropping `content` immediately on read)
    - `r4.2/psychometric.csv` (0.04 MB), `r4.2/LDAP/*.csv` (18 monthly snapshots, ~2.5 MB)
    - `answers/insiders.csv` + all 70 files in `answers/r4.2-{1,2,3}/*.csv`
  - Raw files stored under gitignored `data/raw/cert_r4.2/` (~1.65 GB); aggregated dataset cached at `data/processed/user_days.parquet` (~50–80 MB).

---

## 4. Approaches Considered & Selected

Three concrete options were presented to the user, who delegated selection to the assistant:

1. **Approach 1 (Selected — Assistant's Call): CERT r4.2 Full Metadata-Only `User-Day` (`logon` + `device` + `file` + `email` metadata + `LDAP` + `psychometric`, ~1.65 GB raw)**
   - *Why chosen:* Retains the diploma's metadata-only `user-day` paradigm while incorporating `email` metadata (external recipients, attachments, BCC, size, after-hours sends) crucial for Scenario 2 and Scenario 3 signal richness, enabling meaningful architectural comparison between PyTorch MLP, LightGBM, and Logistic Regression within 14 GB RAM and GTX 1650.
2. **Approach 2 (Rejected): CERT r4.2 Core 3-Source `User-Day` (`logon` + `device` + `file`, ~285 MB)**
   - *Why rejected:* Drops high-value email metadata signals that distinguish Scenario 2 competitor outreach and Scenario 3 mass panic emails.
3. **Approach 3 (Rejected): Session-Level (`Logon → Logoff`) Event Sequences**
   - *Why rejected:* Fragile orphan-event pairing heuristics and divergence from the diploma's `user_daily_features` architecture.

---

## 5. Detailed Experimental & System Design

### 5.1 Empirically Verified Ground-Truth Label Policy & Observability Audit
A live pre-design audit of all 70 official CERT r4.2 answer files (`answers/r4.2-{1,2,3}/*.csv`) revealed two critical ground-truth properties that shape our exact labeling and splitting design:

| Scenario | Perpetrators | Compromised Victim Accounts | Total Official Malicious User-Days | Observable in 4 Ingested Sources (`logon/device/file/email`) | `http`-Only Malicious User-Days |
|---|---:|---:|---:|---:|---:|
| **Scenario 1** (After-hours USB + WikiLeaks) | 30 | 0 | 85 | **85** (100.0%) | 0 |
| **Scenario 2** (Job search + USB theft) | 30 | 0 | 861 | **416** (48.3%) | 445 (51.7%) |
| **Scenario 3** (IT Admin keylogger + Supervisor hijack) | 10 | 2 (`FAW0032`: 8 incidents; `FBA0348`: 2 incidents) | 40 (20 perp + 20 victim) | **40** (100.0%) | 0 |
| **Total** | **70** | **2** | **986** | **541** (54.9%) | **445** (45.1%) |

- **Unit of Analysis (Assistant's Call):** All active `(user_id, date)` pairs across `2010-01-02` to `2011-05-16` with ≥ 1 event in `{logon, device, file, email}` (~330,000 rows across 1,000 users).
- **Primary Target (`y` — Metadata-Observable Malicious User-Days, Assistant's Call):**
  - `y = 1` if `(user_id, date)` has ≥ 1 ground-truth malicious event inside the **4 ingested metadata sources (`logon`, `device`, `file`, `email`)** (`541` positive user-days across all **70 insiders + 2 compromised supervisors**, natural prevalence **~0.16%**).
  - Applied **identically** to Train, Validation, and Test so training labels match the observable signal space (avoiding 51.7% unobservable `http`-only label noise in Scenario 2 that would force models to memorize static Big Five/role traits instead of dynamic behavioral anomalies).
  - Binary target with auxiliary non-feature diagnostic columns: `scenario ∈ {0, 1, 2, 3}`, `is_compromised_victim ∈ {False, True}`, `y_all_sources` (flagging all `986` official user-days including `http`-only days).
- **Scenario 3 Cross-Account Impersonation Handling (Assistant's Call):**
  - Both perpetrator days (`20` IT-admin user-days) and compromised-supervisor takeover days (`20` user-days across `FAW0032` and `FBA0348` where the admin hijacks the supervisor account to send the mass panic email) are labeled `y = 1, scenario = 3`.
  - To guarantee **zero cross-account incident leakage**, each supervisor and all Scenario 3 admins who attacked them form an **atomic incident cluster** during splitting (Section 5.2 A.4).
- **Transparent All-Source Observability Ceiling Check:**
  - Verify exact count of any `http`-only malicious `(user_id, date)` pairs missing from the 4-source active-day table and report in Part A EDA.
  - In Part D, evaluate the frozen trained models both on the **Primary Metadata-Observable Test Target (`y`)** and in a dedicated **All-Source Ceiling Sensitivity Table (`y_all_sources`, including `http`-only Scenario 2 days)** to quantify the exact privacy-vs-observability boundary of excluding URL payloads.

### 5.2 Part A — Leakage-Free Data Engineering & Split Audit (7 Points)

#### A.1 Exhaustive EDA & Data Quality Audit
Report exact tables and figures for:
1. Raw log counts per source (`logon`, `device`, `file`, `email`), date range, unique users (`1,000`), unique PCs, and aggregated `user-day` table shape.
2. Exact class counts & prevalence across `BENIGN`, `Scenario 1`, `Scenario 2`, `Scenario 3` (user-level, observable user-day level, and all-source user-day level).
3. Exact counts of `NaN` (pre-imputation cold-start rolling/ratio NaNs), `±Inf`, constant (`std == 0`) and near-zero-variance (`>99.95%` single value) columns, and exact duplicates (raw event-ID duplicates and identical feature-vector duplicates on the user-day table).

#### A.2 Strictly Causal Metadata-Only Behavioral Features (~50 Features)
Every feature at `(user_id, t)` uses **only** day $t$ and strictly prior active days $< t$:
1. **Daily Activity Counters (User-Day):**
   - *Authentication (`logon.csv`):* `logon_count`, `logoff_count`, `after_hours_logon_count` (`hour < 8` or `hour >= 18`), `night_logon_count` (`hour < 6` or `hour >= 22`), `weekend_logon_count`, `unique_pcs_logon`, `non_home_pc_logon_count` (`home_pc` = strictly causal cumulative past mode PC from days $< t$), `first_logon_hour`, `last_activity_hour`, `active_span_hours`.
   - *Removable USB (`device.csv`):* `usb_connect_count`, `usb_disconnect_count`, `after_hours_usb_count`, `weekend_usb_count`, `usb_non_home_pc_count`.
   - *File Operations (`file.csv`):* `file_copy_count`, `after_hours_file_count`, `weekend_file_count`, `unique_file_ext_count`, `file_doc_pdf_count`, `file_exe_count`, `file_zip_count`, `file_non_home_pc_count`.
   - *Email Metadata (`email.csv`, `content` dropped on read):* `email_sent_count`, `after_hours_email_count`, `weekend_email_count`, `email_total_recipients`, `email_max_recipients`, `email_external_count` (any recipient outside `@dtaa.com`), `email_external_recipient_count`, `email_bcc_count`, `email_total_attachments`, `email_external_with_attach_count`, `email_total_size_bytes`, `email_mean_size_bytes`.
2. **Causal Cross-Source Interactions & Novelty Flags:**
   - `after_hours_event_ratio`, `external_email_ratio`, `file_per_usb_ratio`, `usb_x_after_hours_flag`, `usb_x_file_x_after_hours_flag`, `is_new_pc_for_user` (PC unseen in user's days $< t$), `is_first_usb_ever` (USB connect when cumulative prior USB connects $== 0$).
   - **Bounded Cold-Start History Indicators (Assistant's Call — preventing calendar shortcut):** `rolling_history_ratio = min(prior_active_days, 14) / 14.0` (saturates at `1.0` after 14 active days) and `rolling_history_available = (prior_active_days >= 3)`. Raw unbounded `prior_active_days` is **explicitly dropped** because ~90% of CERT r4.2 users start on `2010-01-02`, making unbounded active-day count a calendar-date proxy that leaks the synthetic `2010-06..2011-02` incident window.
3. **Strictly-Past Rolling Behavioral Deviations (Diploma Baseline):**
   - Over strictly prior active days `[t-14, t-1]` (`shift(1)`, `min_periods=3`) for 10 key counters (`logon_count`, `after_hours_logon_count`, `usb_connect_count`, `after_hours_usb_count`, `file_copy_count`, `email_sent_count`, `email_external_count`, `email_total_attachments`, `email_total_size_bytes`, `unique_pcs_logon`):
     $$z_u(t) = \max\left(0,\ \frac{x_u(t) - \text{Med}_{\text{hist}}}{\max(1.4826 \cdot \text{MAD}_{\text{hist}}, \varepsilon)}\right), \quad \varepsilon = 1.0$$
   - Plus 30-day strictly-past rolling ratio deltas (`shift(1)`) for `usb_connect_count`, `file_copy_count`, and `after_hours_logon_count`.
4. **Static / Causal Organizational & Psychometric Context:**
   - Static onboarding Big Five scores (`O, C, E, A, N`) from `psychometric.csv`.
   - Causal monthly LDAP snapshot joined strictly by `YYYY-MM` of day $t$: `role_is_it_admin` + Train-fitted one-hot encoding of `role` and `department` (top categories + `Other`, `handle_unknown="ignore"`).

#### A.3 Explicit Leakage Audit Table
Every raw and engineered column is documented in a formal audit table (`Dropped` vs. `Retained` with rationale):
- **Dropped Identifiers & Ordering Keys:** `user_id`, `employee_name`, `email_address`, `pc_id` strings, event `id`, `date`/timestamp, `supervisor`.
- **Dropped Privacy/Payload Fields:** `file.content`, `email.content`, raw `filename`, raw `to/cc/bcc/from` strings.
- **Dropped Subtle Temporal/Target Proxies (explicitly audited):**
  1. *LDAP Termination / Disappearance Leakage:* `total_user_days`, `days_until_last_seen`, `present_in_next_ldap` (insiders resign immediately post-attack).
  2. *Unbounded `prior_active_days` Calendar Proxy:* Reconstructs calendar date on the synchronized `2010-01-02` cohort and exploits the zero-incident warm-up/tail windows; replaced by 14-day capped `rolling_history_ratio`.
  3. *Future Rolling / Home-PC Leakage:* Prevented via causal `.shift(1)` / strictly prior cumulative counts, enforced by automated pytest causality test (mutating day $t+1$ leaves day $t$ features bitwise identical).
  4. *Cross-Account Incident Leakage:* Prevented via incident-atomic grouping for Scenario 3 `(perpetrator, compromised_supervisor)` clusters.
  5. *Train/Val/Test Preprocessing Leakage:* `SimpleImputer(strategy="median")`, `RobustScaler()`, clip bounds `[-15, 15]`, and `OneHotEncoder` fitted strictly on `X_train`.

#### A.4 Leak-Free 70% / 15% / 15% Split & Shift Check
- **Why User-Disjoint Group Split (Not Blind Calendar Tail Split):** Ground-truth audit proved zero incidents in `2010-01..2010-05` and only 1 new incident after `2011-02`, making a naive calendar-end 15% split degenerate for Scenarios 1 & 2.
- **Primary Split Protocol (Assistant's Call — Incident-Atomic User-Disjoint 70% / 15% / 15%):**
  - Keep every user's contiguous 17-month history intact inside one split (`seed=42`).
  - **Incident-Atomic Scenario 3 Assignment:** Bind the two compromised-supervisor incident clusters atomically so zero cross-account incident leakage occurs:
    - Cluster A (`FAW0032` + its 8 Scenario 3 IT admins = 9 accounts, 32 malicious user-days) → **Train**.
    - Cluster B (`FBA0348` + its 2 Scenario 3 IT admins = 3 accounts, 8 malicious user-days) → **Test**.
    - *(Validation intentionally contains 0 Scenario 3 accounts—an honest, explicitly documented rare-class distribution shift across splits that directly answers Part A.2's shift-reporting requirement and avoids splitting either supervisor cluster!)*
  - **Joint Temporal-Stratified Assignment for Scenarios 1 & 2 + Benign:** Stratify the 30 Scenario 1 users and 30 Scenario 2 users jointly by `(scenario, attack_period_half)` where `attack_period_half` splits at `2010-10-15` (early active vs. late active period), partitioning 70% / 15% / 15% (~21 / 4–5 / 4–5 users per scenario) alongside 70% / 15% / 15% of the remaining 928 benign-only users. This guarantees every split has unseen users across both early and late incident halves (preventing Stress-Test 2a degeneracy!).
  - **Programmatic Zero-Overlap Proofs:** Assert `train_users ∩ val_users == ∅`, `train_users ∩ test_users == ∅`, `val_users ∩ test_users == ∅`, and zero Scenario 3 perpetrator/victim pairs crossing splits; also audit and document shared-PC overlap separately.
  - **Split Shift Report:** Exact user counts, user-day counts, positive prevalence, Scenario 1/2/3 breakdown, role proportions, and feature shift (two-sample KS statistic & PSI) across Train, Val, and Test.
  - **Train-Only Preprocessing Pipeline:** Stateless `log1p` on non-negative heavy-tailed counts/bytes → Train-fitted `SimpleImputer(strategy="median")` → Train-fitted `RobustScaler()` → clipping to `[-15.0, 15.0]` + Train-fitted `OneHotEncoder` for causal `role`/`department`.

### 5.3 Part B — Classical Baselines & Hyperparameter Tuning (5 Points)
Trained and evaluated on identical Train/Val/Test splits and identical Train-fitted feature matrix:
1. **Linear Baseline — Logistic Regression:**
   - `LogisticRegression(solver="lbfgs", max_iter=1000)` tuned on Validation over `C ∈ {0.001, 0.01, 0.1, 1.0, 10.0}` × `class_weight ∈ {"balanced", None}` maximizing **Validation PR-AUC**.
   - Validation-calibrated threshold locked before Test (identical protocol to Part C).
2. **Tree Ensemble Baseline — LightGBM (`LGBMClassifier`):**
   - Tuned on Validation over structured grid: `max_depth ∈ {4, 6, 8}`, `min_child_samples ∈ {20, 50, 100}`, `learning_rate ∈ {0.03, 0.08}`, `scale_pos_weight ∈ {1.0, sqrt(neg/pos), neg/pos}` with early stopping strictly on Validation PR-AUC.
   - Validation-calibrated threshold locked before Test.
3. **Timing & Inference Latency Profiling:**
   - Wall-clock training time (seconds) for the winning tuned model.
   - Inference latency (`ms / 1,000 user-days`, median over 10 timed forward passes on Test with explicit CPU thread count / GPU spec reported).

### 5.4 Part C — PyTorch MLP Design, Imbalance Handling & Calibration (7 Points)
1. **Custom `nn.Module` Architecture — `ResidualBehavioralMLP`:**
   - Input projection: `Linear(d_in, 256) -> LayerNorm(256) -> SiLU -> Dropout(p)`
   - Two Pre-Norm Bottleneck Residual Blocks (`256 -> 128 -> 256`):
     `x = x + Dropout(Linear(128, 256)(SiLU(LayerNorm(128)(Linear(256, 128)(LayerNorm(256)(x))))))`
   - Output head: `LayerNorm(256) -> Linear(256, 64) -> SiLU -> Dropout(p/2) -> Linear(64, 1)` (raw logit).
   - **Justified Architectural Choices:**
     - *Pre-Norm Bottleneck Residual Connections:* Stabilize gradient propagation across 6 linear layers and let additive linear z-deviation signals compose smoothly with nonlinear multi-source interaction features.
     - *LayerNorm + SiLU (over BatchNorm + ReLU):* Prevents batch-statistics drift under ~0.16% positive prevalence and preserves smooth negative gradients for scaled counts.
     - *CosineAnnealingLR with 3-epoch linear warmup:* Stabilizes early updates under heavy positive class weighting and converges cleanly without late-epoch PR-AUC jitter.
2. **Imbalance & Loss Engineering:**
   - Optimizer: `AdamW` with Validation-tuned `lr ∈ {3e-4, 1e-3, 3e-3}`, `weight_decay ∈ {1e-4, 1e-3, 1e-2}`, `dropout ∈ {0.2, 0.3}`.
   - **Imbalance Loss Comparison on Validation:** Compare `BCEWithLogitsLoss(pos_weight=w_pos)` (`w_pos ∈ {sqrt(neg/pos), 0.3*(neg/pos), neg/pos}`) against **Binary Focal Loss** (`α ∈ {0.25, 0.75}`, `γ ∈ {1.5, 2.0}`) and select winner strictly by Validation PR-AUC.
   - **Early Stopping & Learning Curves:** Monitor Validation PR-AUC every epoch (patience = 8, max epochs = 40), restore best `state_dict` checkpoint, and plot Train Loss, Validation Loss, and Validation PR-AUC learning curves across epochs.
3. **Dual Calibration — Probability Calibration + Validation Operating Threshold (Assistant's Call):**
   - **Post-hoc Probability Calibration (Temperature Scaling):** Because `pos_weight` / Focal Loss distorts raw logit probabilities, fit a 1-parameter Temperature Scaler $T > 0$ minimizing NLL on Validation logits; report **Brier Score, ECE, and Reliability Diagrams** before vs. after scaling (note: monotonic scaling preserves PR-AUC identically while making risk probabilities meaningful to SOC analysts).
   - **Operating Threshold Selection (Locked on Validation):** Never use blind `0.5`. Sweep dense thresholds on Validation calibrated probabilities and select $\tau^*$ maximizing **Validation F1 subject to operational SOC false-alarm cap `FPR ≤ 1.0%`**. Plot the Validation PR curve, Recall-vs-FPR curve, and an explicit comparison table showing naive `0.5` vs. Validation-locked $\tau^*$ on Validation. Lock $\tau^*$ for each model family prior to touching Test.

### 5.5 Part D — Multi-Seed Benchmarking, Regime-Shift Stress-Test & Deep Error Analysis (6 Points)
1. **Multi-Seed Evaluation Table (3 Seeds):**
   - Train the winning `ResidualBehavioralMLP` config across **3 independent seeds (`42, 1024, 2026`)** (controlling Python, NumPy, PyTorch CPU/CUDA, and DataLoader shuffle RNGs; identical Train/Val/Test split).
   - Report **mean ± std** on held-out **Test** alongside Logistic Regression and LightGBM for:
     - **PR-AUC** (primary metric) & ROC-AUC (auxiliary)
     - **Precision, Recall, Macro F1, Weighted F1** at Validation-locked threshold $\tau^*$
     - **FPR** at $\tau^*$
     - **Per-Scenario Recall** (`Scenario 1`, `Scenario 2`, `Scenario 3`)
     - **SOC Operational Metrics (Proportional 0.5% Daily Analyst Budget, Assistant's Call):** Scaling the diploma's `5 users / 1,000 employees / day = 0.5%` budget proportionally to the ~150-user Test split (`K_scaled = max(1, round(0.005 * active_users_t)) ≈ 1 user/day`), report both **User-Day Recall @ 0.5% Daily Budget** (strict, inflation-free) and **Incident Recall @ 0.5% Daily Budget** (fraction of Test insider campaigns caught on ≥1 malicious day + median Detection Delay in days).
     - **Compute Cost:** Train time (s), inference latency (`ms / 1,000 user-days`, reporting **both GPU and CPU** for the MLP for apples-to-apples comparison with CPU baselines), and **MLP trainable parameter count**.
   - Plus a compact **All-Source Ceiling Sensitivity Table** evaluating the frozen Test models on `y_all_sources` (including `http`-only Scenario 2 days).
2. **Distribution / Regime-Shift Stress-Tests (2 Complementary Real-World Shifts):**
   - **Stress-Test 1 — Zero-Shot Unseen Attack Scenario (Leave-Scenario-3-Out):**
     - Retrain all 3 model families (LogReg, LightGBM, PyTorch MLP) excluding **all 12 Scenario 3 accounts** (all 10 IT admins + both compromised supervisors `FAW0032` and `FBA0348`) from Train & Val; calibrate thresholds on Scenario-3-free Validation.
     - Evaluate zero-shot detection on **both**:
       1. *Natural-Prevalence Test View:* `FBA0348` + its 2 Scenario 3 admins (`8` Sc3 user-days) vs. Test Benign (~45k user-days), and
       2. *Full 12-Account Scenario 3 Cohort View:* All **40 Scenario 3 user-days** across all 12 held-out accounts vs. Test Benign — reporting Recall at locked Val threshold, ROC-AUC, full-cohort PR-AUC, and **prevalence-matched bootstrap PR-AUC** (subsampling 8 Sc3 days repeatedly so PR-AUC is directly comparable across regimes without prevalence inflation).
   - **Stress-Test 2 — Temporal Drift & Sudden Overtime / Remote-Work Surge (on Locked Primary Models):**
     - **(2a) Temporal Drift Slice:** Compare Test PR-AUC, Recall, and FPR on **Early Active Period (`≤ 2010-10-15`)** vs. **Late Drift Period (`> 2010-10-15`)** on held-out Test users (guaranteed populated via joint `(scenario, attack_period_half)` stratification).
     - **(2b) Sudden Overtime / High-Rate Behavioral Surge (Raw-Count Causal Perturbation, Assistant's Call):** Simulate Day-1 of an unannounced organization-wide remote-work/overtime crunch before rolling baselines adapt: across shift severities $\delta \in \{0.0, 0.5, 1.0, 1.5, 2.0\}$, add `round(δ * train_benign_std)` to daily `after_hours_logon_count`, `after_hours_email_count`, `file_copy_count`, and `after_hours_file_count` for **all Test users** while holding each user's prior `[t-14, t-1]` historical baseline fixed, recompute all derived ratios and z-deviations identically, transform through the frozen Train preprocessor, and plot PR-AUC and FPR degradation curves across MLP vs. LightGBM vs. LogReg.
3. **Deep Error Analysis (Confusion Matrices + 4 Concrete Forensic Error Cases):**
   - Side-by-side Test confusion matrices (counts & row-normalized rates) for Logistic Regression, LightGBM, and PyTorch MLP (median-PR-AUC seed).
   - Forensic deep dive into **4 concrete Test `(user_id, date)` cases** with exact raw activity counts, rolling Median/MAD z-deviations, scenario ground truth, and predicted probabilities across all 3 models, explained via feature geometry, decision boundaries, and class imbalance:
     1. **False Negative (Rare / Stealthy Insider Missed as BENIGN):** Concrete Scenario 3 or low-volume Scenario 1/2 user-day missed by models.
     2. **False Positive (High-Volume Benign Overtime Admin / Power-User Burst):** Concrete benign IT admin or heavy-USB user-day falsely flagged (linking directly to Pre-Defense Slides 2 & 9).
     3. **Model Disagreement (PyTorch MLP vs. LightGBM Tree Ensemble):** Concrete Test example(s) where MLP and LightGBM disagree (explaining smooth oblique multi-feature combinations vs. axis-aligned rectangular tree partitions).
     4. **Multi-Day Insider Risk Trajectory:** Daily risk-score timeline of a held-out Test insider before, during, and after their attack window across all 3 models.

---

## 6. Repository Structure & Deliverables (`C:\DL`)

```text
C:\DL\
├── .gitignore
├── pyproject.toml
├── README.md                                  # Overview, hardware specs, reproduction steps, rubric mapping, citations & GenAI disclosure
├── ORAL_DEFENSE_NOTES.md                      # Concise English Q&A prep for Denis & Alibek's English oral defence
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-12-13-insider-threat-dlc-assignment1-design.md
├── data/                                      # gitignored
│   ├── raw/cert_r4.2/                         # Downloaded official CSVs & answers
│   └── processed/                             # Cached user_days.parquet & split manifests
├── src/
│   └── insider_dlc/
│       ├── __init__.py
│       ├── config.py                          # Paths, seeds, feature definitions, constants
│       ├── data_download.py                   # Reproducible CERT r4.2 downloader + checksum/integrity checks
│       ├── features.py                        # Chunked ingestion, causal user-day aggregation & rolling Median/MAD
│       ├── splits.py                          # Incident-atomic user-disjoint 70/15/15 splitter, overlap proofs, shift audit, train-only preprocessor
│       ├── baselines.py                       # Logistic Regression & LightGBM tuning + latency profiling
│       ├── mlp.py                             # ResidualBehavioralMLP, Weighted BCE/Focal Loss, AdamW+CosineLR, early stopping, Temp Scaling, multi-seed runner
│       └── evaluation.py                      # Threshold sweep, PR-AUC/F1/FPR/SOC metrics, regime-shift stress-tests, error-case extractor, plotting
├── scripts/
│   └── run_all.py                             # End-to-end deterministic CLI runner generating cached artifacts & JSON reports
├── notebooks/
│   └── DLC_Assignment1_Insider_Threat_Detection.ipynb   # Live-executing, executed presentation-ready submission notebook (Parts A–D)
├── reports/
│   ├── metrics_summary.json                   # Exact reproducible outputs for all tables
│   ├── error_cases.json                       # Exact forensic test cases for Part D.3
│   └── figures/                               # High-DPI PNG plots embedded in notebook & README
└── tests/
    ├── test_leakage_and_splits.py             # Proves causal shift(1) invariance, zero user/incident overlap, no unbounded prior_active_days, train-only scaler fit
    └── test_models.py                         # Verifies ResidualBehavioralMLP forward/backward/early stopping, temp scaling & locked threshold logic
```

---

## 7. Decisions Left to the Builder

- Exact batch size (`512`–`2048`) and DataLoader worker tuning for optimal GTX 1650 (4 GB VRAM) throughput.
- Exact figure aesthetics, colorblind-safe palette, and layout dimensions for publication-clean plots.
- Exact chunk size for streaming `email.csv` (`200_000`–`500_000` rows/chunk) keeping peak RAM well below 4 GB.
- Exact frequency cutoff for Train-fitted one-hot encoding of LDAP `role` / `department` (e.g., top 10–15 categories + `Other`).
