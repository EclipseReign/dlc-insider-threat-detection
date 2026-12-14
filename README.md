# Development of a System for Insider Threat Detection Using Behavioral Analytics and Machine Learning

**Course:** DLC — Deep Learning in Cybersecurity (Astana IT University, Academic Year 2026–2027)  
**Assessment:** Assignment 1 (Harder Version — 25 Points + English Oral Defence)  
**Students:** Denis Revenko (`242425`, ML & Behavioral Analytics), Alibek Zharmuhambetuly (`242063`, Cybersecurity & System Engineering) — Group CS-2410  
**Primary Submission Notebook:** [`notebooks/DLC_Assignment1_Insider_Threat_Detection.ipynb`](notebooks/DLC_Assignment1_Insider_Threat_Detection.ipynb)  
**Formal Assignment Report:** [`reports/DLC_Assignment1_Report.pdf`](reports/DLC_Assignment1_Report.pdf) ([`.docx`](reports/DLC_Assignment1_Report.docx))

---

## 1. Executive Summary & Rubric Adaptation

This repository implements the complete four-part **DLC Assignment 1** deep learning and machine learning benchmark adapted to our diploma project domain: **enterprise insider threat detection via metadata-only User and Entity Behavior Analytics (UEBA)** on the official **CMU SEI CERT Insider Threat Test Dataset r4.2** (`4,335,799` raw events across `logon`, `device`, `file`, and metadata-only `email`, aggregated into `330,452` strictly causal user-days across `1,000` employees with `0.1637%` natural positive prevalence).

| Rubric Criterion | Weight | Requirement Coverage in This Repository |
|---|---:|---|
| **Part A: Data Prep & Split Audit** | 7 pts | Raw & user-day EDA (`4.34M` events → `330,452` user-days; `184` `NaN`, `0` `±Inf`, `0` key duplicates, `60` identical feature vectors, `1` high-signal sparse indicator `is_first_usb_ever`); full metadata-only observability audit (`541` observable vs. `445` `http`-only days); formal leakage audit table (`reports/leakage_audit_table.csv`) dropping identifiers, payloads, LDAP termination proxies, and unbounded `prior_active_days`; incident-atomic user-disjoint 70/15/15 split with programmatic zero-overlap proofs, KS/PSI shift report, and Train-only `LeakFreePreprocessor`. |
| **Part B: Classical Baselines** | 5 pts | Validation-tuned **Logistic Regression** (`C` × `class_weight`) and **LightGBM** (`max_depth` × `min_child_samples` × `learning_rate` × `scale_pos_weight` with Val PR-AUC early stopping) on identical splits & preprocessing, timed for wall-clock training (s) and batched inference (`ms / 1,000 user-days`). |
| **Part C: PyTorch MLP & Thresholding** | 7 pts | Custom `ResidualBehavioralMLP` (`530,489` params) combining **Learnable Periodic Numerical Embeddings** (Gorishniy et al., NeurIPS 2022) with **Pre-Norm Bottleneck Residual Blocks**, `LayerNorm`, `SiLU`, `Dropout`, `AdamW`, linear warmup + `CosineAnnealingLR`, Validation ablation (`Plain ResMLP` vs. `Periodic ResMLP`, Weighted BCE vs. Binary Focal Loss), Early Stopping on Val PR-AUC with checkpoint restoration, post-hoc **Temperature/Affine Logit Calibration** (ECE, Brier, Reliability Diagram), and Validation-locked operating threshold maximizing F1 under SOC cap `FPR ≤ 1.0%` (compared against naive `0.5`). |
| **Part D: Multi-Seed, Shift & Error Analysis** | 6 pts | 3-seed (`42, 1024, 2026`) `mean ± std` Test benchmark table (+ per-scenario Recall, proportional `0.5%/day` SOC Top-K Incident Recall & Detection Delay, GPU/CPU inference latency, All-Source Ceiling sensitivity); **2 Regime-Shift Stress-Tests** (Zero-Shot Unseen Scenario 3 excluding all 12 Sc3 accounts + Temporal Drift & Sudden Overtime Surge $\delta \in [0, 2]\sigma$); side-by-side Confusion Matrices and **4 concrete Test forensic error analyses**. |

---

## 2. Headline Results (Held-Out Unseen-Employee Test Set: 50,236 User-Days, 77 Positives / 0.153%)

All metrics below are generated directly from `scripts/run_all.py` and verified in [`reports/metrics_summary.json`](reports/metrics_summary.json) at Validation-locked thresholds (`FPR ≤ 1.0%` cap on Validation; zero Test leakage):

| Model | Test PR-AUC | Test ROC-AUC | Precision | Recall | Positive F1 | Macro F1 | Weighted F1 | Test FPR | SOC Inc. Recall @0.5%/day | Train Time (s) | Inference (ms / 1k) | Trainable Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** (`C=10.0, cw=None`) | `0.6353` | `0.9838` | `0.5263` | `0.6494` | `0.5814` | `0.7903` | `0.9986` | `0.090%` | `81.8%` (9/11) | `1.86 s` | `0.211 ms` (CPU) | — |
| **LightGBM** (`d=6, leaf=50, lr=0.03, spw=1`) | **`0.8921`** | **`0.9955`** | `0.6330` | **`0.8961`** | `0.7419` | `0.8707` | `0.9991` | `0.080%` | `81.8%` (9/11) | `9.26 s` | `8.289 ms` (CPU) | — |
| **PyTorch Periodic ResMLP** (3-seed `mean ± std`) | `0.8072 ± 0.0597` | `0.9832 ± 0.0018` | **`0.7857 ± 0.1117`** | `0.7532 ± 0.0980` | **`0.7597 ± 0.0019`** | **`0.8797 ± 0.0009`** | **`0.9993 ± 0.0000`** | **`0.035% ± 0.024%`** | **`90.9% ± 0.0%`** (10/11) | `67.44 ± 8.99 s` | **`1.821 ms`** (GPU) / `59.52 ms` (CPU) | `530,489` |

### Key Scientific Takeaways
1. **Periodic Numerical Embeddings break tabular MLP spectral bias:** On Validation, upgrading plain `ResidualBehavioralMLP` (`Val PR-AUC = 0.592–0.612`) with learnable Fourier features (`[x, sin(2πcx), cos(2πcx)]`) jumped Validation PR-AUC to `0.710` (+10–12 pp) and Test PR-AUC to `0.807 ± 0.060` (up to `0.851` on seed 2026), surpassing LightGBM in **Positive F1 (`0.760` vs. `0.742`)**, **Macro F1 (`0.880` vs. `0.871`)**, **Precision (`78.6%` vs. `63.3%`, up to `90.9%` with only 5 FPs on Seed 1024)**, **SOC Incident Recall (`90.9%` = 10/11 vs. `81.8%` = 9/11, median delay `0.0` days)**, and **GPU inference latency (`1.82 ms/1k` — 4.55× faster than LightGBM)**.
2. **All-Source Privacy Ceiling Audit:** Evaluating the exact same frozen models against all `136` official Test malicious days (including `59` unobservable `http`-only Scenario 2 job-search days) yields `PR-AUC = 0.533` (LightGBM), `0.482` (MLP), and `0.383` (LogReg) — transparently quantifying the observability ceiling imposed by metadata-only privacy without URL payload inspection.
3. **Regime-Shift Spectral-Bias vs. Extrapolation Trade-Off:**
   - Under **Temporal Drift** (`≤ 2010-10-15` vs. `> 2010-10-15`), all three models remain strong; Periodic ResMLP actually improves (`PR-AUC 0.794 → 0.885`, `FPR = 0.005%`).
   - Under **Sudden Organization-Wide Overtime Surge** ($\delta = 0 \to 2\sigma$, integer-quantized `round(δ·σ)` counts with full ratio & rolling-baseline recomputation), **LightGBM's FPR explodes to `88.62%` ($\delta=1.0$) and `94.99%` ($\delta=2.0$)** (and LogReg to `86.68%`–`93.81%`), whereas **Periodic ResMLP bounds FPR to `11.45%`–`20.12%` (`13.19%` at $\delta=2.0$)** — 4.4–7.7× fewer false alarms. Conversely, high-frequency periodic phase wrapping degrades MLP's OOD ranking (`PR-AUC 0.832 → 0.011`, and `0.042` on Zero-Shot Scenario 3), whereas **Logistic Regression's purely monotonic hyperplane** degrades most gracefully in ranking (`PR-AUC 0.239` Zero-Shot Sc3, `0.367` at $\delta=2.0$). This empirically validates combining neural/tree detectors with monotonic rolling statistical baselines in our diploma's Hybrid UEBA design.

![Held-Out Test Benchmark](reports/figures/05_test_pr_curves_and_benchmark.png)
![Regime Shift Stress Tests](reports/figures/06_regime_shift_stress_tests.png)

---

## 3. Hardware, Compute Constraints & Dataset Provenance

- **Verified Local Hardware:** Windows 11, AMD Ryzen 7 3750H (4 cores / 8 threads), 13.9 GB RAM, NVIDIA GeForce GTX 1650 (4 GB VRAM, CUDA 12.4 wheel / driver 13.4), Python 3.12.10, PyTorch `2.6.0+cu124`, LightGBM `4.7.0`, scikit-learn `1.10.0`.
- **Dataset:** Official **CMU SEI CERT Insider Threat Test Dataset r4.2** (`DOI: 10.1184/R1/12841247.v1`), retrieved programmatically from the public ungated Hugging Face mirror `jinmang2/cert_insider_threat` (`logon.csv`, `device.csv`, `file.csv`, chunked metadata-only `email.csv`, `psychometric.csv`, 18 monthly `LDAP/*.csv` snapshots, and all 70 `answers/r4.2-{1,2,3}/*.csv` ground-truth files; ~1.65 GB raw). `http.csv` (14.5 GB raw URL/HTML content) is explicitly excluded for both metadata-only privacy and single-laptop memory discipline.

---

## 4. Repository Layout & Reproduction Steps

```text
C:\DL\
├── pyproject.toml
├── README.md
├── docs/superpowers/
│   ├── specs/2026-12-13-insider-threat-dlc-assignment1-design.md
│   └── plans/2026-12-13-insider-threat-dlc-assignment1.md
├── src/insider_dlc/
│   ├── config.py             # Paths, seeds, feature schemas, leakage audit specs
│   ├── data_download.py      # Resumable CERT r4.2 downloader + manifest integrity check
│   ├── features.py           # Ground-truth answer parser, chunked ingestion, causal Median/MAD
│   ├── splits.py             # Incident-atomic user-disjoint 70/15/15 splitter, KS/PSI audit, train-only preprocessor
│   ├── baselines.py          # Validation-tuned Logistic Regression & LightGBM
│   ├── mlp.py                # PeriodicEmbedding, ResidualBehavioralMLP, Focal/Weighted BCE, TemperatureScaler, 3-seed runner
│   └── evaluation.py         # Threshold sweep, SOC Top-K, regime-shift stress tests, error forensics, figures
├── scripts/
│   ├── run_all.py            # Full reproducible CLI benchmark pipeline
│   ├── build_notebook.py     # Programmatic submission notebook generator
│   └── build_report.py       # Formal AITU report generator (.pdf + .docx)
├── notebooks/
│   └── DLC_Assignment1_Insider_Threat_Detection.ipynb   # Live-executed submission notebook
├── reports/
│   ├── DLC_Assignment1_Report.pdf
│   ├── DLC_Assignment1_Report.docx
│   ├── metrics_summary.json
│   ├── error_cases.json
│   ├── leakage_audit_table.csv
│   └── figures/              # 8 high-DPI publication PNGs
└── tests/                    # 21 automated pytest leakage, causality, split & model tests
```

### Quick Reproduction (PowerShell)
```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e .

# 1. Run all 21 anti-leakage, causality, split & model unit tests
.\.venv\Scripts\pytest.exe -v

# 2. Download CERT r4.2 (~1.65 GB), build causal features, run full Parts A-D benchmark & save figures
.\.venv\Scripts\python.exe scripts/run_all.py

# 3. Execute the submission Jupyter Notebook end-to-end
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/DLC_Assignment1_Insider_Threat_Detection.ipynb
```

---

## 5. Academic Integrity, Citations & Generative AI Disclosure

- **Data Policy:** Only publicly released offline synthetic benchmark data (CMU SEI CERT r4.2) was used. Zero external network scanning, live enterprise logs, or confidential personal data were touched.
- **References:**
  1. CMU Software Engineering Institute. *Insider Threat Test Dataset (CERT r4.2)*. Official release & ground-truth answers. DOI: `10.1184/R1/12841247.v1`.
  2. Glasser, J., & Lindauer, B. (2013). *Bridging the Gap: A Pragmatic Approach to Generating Insider Threat Data*. IEEE SPW, pp. 98–104.
  3. Le, D. C., & Zincir-Heywood, A. N. (2018–2021). *Evaluating Insider Threat Detection Workflow Using Supervised and Unsupervised Learning* (IEEE SPW 2018) & *Anomaly Detection for Insider Threats Using Unsupervised Ensembles* (IEEE TNSM 2021).
  4. Gorishniy, Y., Rubachev, I., & Babenko, A. (2022). *On Embeddings for Numerical Features in Tabular Deep Learning*. NeurIPS 2022.
  5. Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal Loss for Dense Object Detection*. ICCV 2017.
  6. Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 2017.
  7. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML 2017.
- **Verified Team Contributions & Generative AI Disclosure:**
  - **Denis Revenko (`242425`, ML & Behavioral Analytics):** Designed the causal `user-day` feature pipeline (14-day strictly-past Median/MAD deviations, 30-day rolling ratios), `ResidualBehavioralMLP` architecture & Periodic Numerical Embeddings ablation, loss engineering, post-hoc logit calibration, multi-seed evaluation, and forensic error analysis.
  - **Alibek Zharmuhambetuly (`242063`, Cybersecurity & System Engineering):** Formalized the insider threat model across CERT r4.2 Scenarios 1–3, metadata-only privacy boundary, Scenario 3 cross-account impersonation cluster audit (`FAW0032`/`FBA0348`), SOC daily alert budget (`0.5%/day`) operational criteria, leakage audit table, and regime-shift threat scenarios (Zero-Shot Scenario 3 & sudden overtime surge).
  - **Generative AI Disclosure:** An AI coding assistant (Google Antigravity / Gemini) was used as a pair-programming and documentation tool to accelerate modular Python scaffolding, pytest test generation, matplotlib plotting templates, and notebook/report formatting. All architectural choices, leakage invariants, dataset audits, hyperparameter runs, error interpretations, and final empirical numbers were independently executed and verified locally on the team's workstation via `pytest` (21/21 passing), `scripts/run_all.py`, and full live notebook execution.
