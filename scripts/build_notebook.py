"""Generate the clean, live-executing English Jupyter Notebook for DLC Assignment 1."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def build_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (insider-dlc .venv)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "version": "3.12.10",
    }

    cells = []

    # --- Cell 0: Title & Executive Overview ---
    cells.append(
        nbf.v4.new_markdown_cell(
            """# Development of a System for Insider Threat Detection Using Behavioral Analytics and Machine Learning

**Course:** DLC — Deep Learning in Cybersecurity (Astana IT University, Academic Year 2026–2027)  
**Assessment:** Assignment 1 (Harder Version, 25 Points + Mandatory Individual Oral Defence in English)  
**Team:**
- **Denis Revenko** — ML & Behavioral Analytics (Group CS-2410)
- **Alibek Zharmuhambetuly** — Cybersecurity & System Engineering (Group CS-2410)

---

### Adaptation to Diploma Project Domain & 25-Point Rubric Alignment

To produce research-grade evidence that directly advances Milestone 2 of our diploma project (*metadata-only enterprise User and Entity Behavior Analytics*), we adapt all four parts of **DLC Assignment 1** to the official **CMU SEI CERT Insider Threat Test Dataset r4.2** (`DOI: 10.1184/R1/12841247.v1`). Every methodological requirement of the original rubric is preserved strictly 1-to-1:

| Rubric Part | Points | Original Requirement | CERT r4.2 Implementation in This Notebook |
|---|---:|---|---|
| **Part A: Data Prep & Split Audit** | 7 | Exhaustive EDA (`NaN`/`±Inf`/duplicates/zero-variance), leakage audit with justified drops, leak-free 70/15/15 split with zero group/session overlap & shift check, Train-only scaling/imputation | Full raw (`4.34M` events) & aggregated (`330,452` user-days) EDA; metadata-only observability audit (`541` observable vs. `445` `http`-only); formal leakage audit dropping identifiers, raw text payloads, LDAP termination proxies, and unbounded `prior_active_days`; incident-atomic user-disjoint 70/15/15 split with programmatic overlap proofs, KS/PSI shift check, and Train-only `LeakFreePreprocessor` |
| **Part B: Classical Baselines** | 5 | Tuned Logistic Regression + tuned tree ensemble timed (`train time` & `ms / 1,000` samples) on identical splits | Validation-tuned `LogisticRegression` & `LightGBM` (`LGBMClassifier`) on identical splits and preprocessed matrices, profiled for wall-clock training (s) and batched CPU inference latency (`ms / 1,000 user-days`) |
| **Part C: PyTorch MLP & Thresholding** | 7 | Custom `nn.Module` MLP (≥2 hidden layers, norm, dropout, justified architectural choice), `AdamW`, imbalance loss (`BCEWithLogitsLoss(pos_weight=...)` / Focal Loss), early stopping, learning curves, validation-calibrated threshold (no blind `0.5`) | Custom `ResidualBehavioralMLP` combining **Learnable Periodic Numerical Embeddings** (Gorishniy et al., NeurIPS 2022) with **Pre-Norm Bottleneck Residual Blocks** (`LayerNorm`, `SiLU`, `Dropout`, Warmup + `CosineAnnealingLR`), `AdamW`, Validation ablation (`Plain` vs. `Periodic`, Weighted BCE vs. Focal), Early Stopping on Val PR-AUC with checkpoint restore, post-hoc **Temperature/Affine Logit Calibration**, and Validation threshold sweep maximizing F1 under SOC `FPR ≤ 1.0%` |
| **Part D: Multi-Seed, Shift & Error Analysis** | 6 | ≥3-seed (`mean ± std`) Test table (PR-AUC, Precision, Recall, Macro/Weighted F1, FPR, compute cost/params), regime-shift stress-test, confusion matrices + ≥3 concrete error analyses | 3-seed (`42, 1024, 2026`) held-out Test table + per-scenario Recall + proportional `0.5%/day` SOC Top-K operational recall + All-Source Ceiling sensitivity; **2 Regime-Shift Stress-Tests** (Zero-Shot Unseen Scenario 3 + Temporal Drift & Sudden Overtime Surge); side-by-side Confusion Matrices and **4 concrete forensic Test error cases** |
"""
        )
    )

    # --- Cell 1: Setup & Hardware Verification ---
    cells.append(
        nbf.v4.new_code_cell(
            """import json
import platform
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import torch
from IPython.display import Image, display

# Ensure project src/ is importable regardless of notebook working directory
PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "src").is_dir():
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from insider_dlc.baselines import tune_lightgbm, tune_logistic_regression
from insider_dlc.config import (
    FIGURES_DIR,
    MAX_FPR_CAP,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    SEEDS,
    SPLIT_SEED,
)
from insider_dlc.data_download import download_cert_r42, verify_raw_files_present
from insider_dlc.evaluation import (
    compute_classification_metrics,
    extract_forensic_error_cases,
    generate_all_figures,
    profile_inference_latency,
    run_temporal_and_overtime_surge_stress_test,
    run_zero_shot_sc3_stress_test,
)
from insider_dlc.features import build_or_load_dataset
from insider_dlc.mlp import predict_calibrated_proba, tune_and_run_multiseed_mlp
from insider_dlc.splits import (
    LeakFreePreprocessor,
    audit_split_shift,
    build_leakage_audit_table,
    create_leak_free_splits,
)

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 140)
pd.set_option("display.max_colwidth", 90)

env_df = pd.DataFrame(
    [
        {"Component": "OS / Platform", "Value": platform.platform()},
        {"Component": "Python", "Value": platform.python_version()},
        {"Component": "PyTorch", "Value": torch.__version__},
        {"Component": "CUDA Device", "Value": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"},
        {"Component": "scikit-learn", "Value": sklearn.__version__},
        {"Component": "LightGBM", "Value": lgb.__version__},
        {"Component": "Multi-Seed Suite", "Value": str(SEEDS)},
    ]
)
display(env_df)
"""
        )
    )

    # --- Cell 2: Part A Markdown ---
    cells.append(
        nbf.v4.new_markdown_cell(
            """---
## Part A: Leakage-Free Data Engineering & Split Audit (7 Points)

### A.1 Dataset Provenance, Metadata-Only Privacy Scope & Exhaustive EDA

- **Source:** Official CMU SEI CERT Insider Threat Test Dataset r4.2 (`DOI: 10.1184/R1/12841247.v1`), ingested across four enterprise metadata streams: `logon.csv` (authentication), `device.csv` (removable USB), `file.csv` (file copy extension metadata, `content` dropped on read), and chunk-streamed `email.csv` (recipient counts, external `@dtaa.com` domain indicator, attachments, BCC, byte sizes; `content` dropped on read), enriched with onboarding `psychometric.csv` (Big Five `O, C, E, A, N`) and strictly backward-joined monthly `LDAP/*.csv` snapshots.
- **Excluded Stream (`http.csv`, 14.5 GB):** Excluded strictly to uphold metadata-only privacy (no raw URL/web-page payload inspection) and single-laptop memory constraints (`13.9 GB` RAM). We audit all `70` official answer files transparently to measure exact observability across all three threat scenarios.
- **Causal Behavioral Representation:** Active `(user_id, date)` rows with strictly past `shift(1)` 14-day rolling Median/MAD robust z-deviations, strictly past 30-day rolling ratios, and strictly past cumulative `home_pc` tracking (verified by unit tests in `tests/test_features_causality.py`).
"""
        )
    )

    # --- Cell 3: Part A.1 EDA Tables ---
    cells.append(
        nbf.v4.new_code_cell(
            """if not verify_raw_files_present(RAW_DIR):
    download_cert_r42(RAW_DIR)

df, eda_audit = build_or_load_dataset(RAW_DIR, PROCESSED_DIR / "user_days.parquet")

print("=== 1. Raw Multi-Source Enterprise Log Volume ===")
raw_rows = []
for src in ("logon", "device", "file", "email"):
    info = eda_audit["raw_eda"][src]
    raw_rows.append(
        {
            "Log Source": src,
            "Raw Events": info["rows"],
            "Duplicate Event IDs": info["duplicate_event_ids"],
            "Core NaN Cells": info.get("nan_cells", info.get("nan_cells_core_cols", 0)),
            "Unique Users": info["unique_users"],
            "Unique PCs": info["unique_pcs"],
        }
    )
display(pd.DataFrame(raw_rows))
print(
    f"Total raw events ingested: {eda_audit['raw_eda']['total_raw_events']:,} | "
    f"Aggregated user-day table shape: {tuple(eda_audit['user_day_shape'])} "
    f"({eda_audit['n_numeric_features']} numeric + {eda_audit['n_categorical_features']} categorical model features)"
)

print("\\n=== 2. Class Counts & Metadata-Only Observability Audit ===")
obs = eda_audit["observability"]
obs_table = pd.DataFrame(
    [
        {
            "Threat Scenario": f"Scenario {sc}",
            "Incident Files": obs[f"scenario_{sc}"]["incident_files"],
            "Compromised Victims": len(obs[f"scenario_{sc}"]["compromised_victim_accounts"]),
            "Official User-Days": obs[f"scenario_{sc}"]["total_official_user_days"],
            "Observable (4-Source)": obs[f"scenario_{sc}"]["observable_user_days"],
            "HTTP-Only (Unobservable)": obs[f"scenario_{sc}"]["http_only_user_days"],
            "Observability %": round(
                100.0 * obs[f"scenario_{sc}"]["observable_user_days"] / max(obs[f"scenario_{sc}"]["total_official_user_days"], 1),
                1,
            ),
        }
        for sc in (1, 2, 3)
    ]
)
display(obs_table)
print("Observable Class Distribution:", json.dumps(eda_audit["class_counts_observable"], indent=2))
print("All-Source Completeness Check:", json.dumps(eda_audit["class_counts_all_sources"], indent=2))

print("\\n=== 3. Aggregated User-Day Data Quality Audit ===")
dq = eda_audit["data_quality"]
dq_df = pd.DataFrame(
    [
        {"Audit Check": "Exact (user_id, date) key duplicates", "Result": dq["exact_key_duplicates_user_date"]},
        {"Audit Check": "Identical feature-vector duplicates (retained benign workdays)", "Result": dq["identical_feature_vector_duplicates"]},
        {"Audit Check": "Total NaN values in numeric features (pre-imputation)", "Result": f"{dq['nan_total_in_numeric_features']} ({dq['nan_by_column']})"},
        {"Audit Check": "Total +/-Inf values in numeric features", "Result": dq["inf_total"]},
        {"Audit Check": "Zero-variance columns (std == 0)", "Result": str(dq["zero_variance_columns"])},
        {"Audit Check": "Near-zero-variance columns (>99.95% single value)", "Result": f"{dq['near_zero_variance_columns_gt_9995']} — retained: high-signal Scenario 1/2 first-USB indicator"},
    ]
)
display(dq_df)
"""
        )
    )

    # --- Cell 4: Leakage Audit Table ---
    cells.append(
        nbf.v4.new_code_cell(
            """leakage_table = build_leakage_audit_table()
print(f"Total documented fields in Leakage Audit Table: {len(leakage_table)}")
print("\\n--- Dropped / Excluded Identifiers, Payloads, and Subtle Leakage Vectors ---")
display(leakage_table[leakage_table["decision"] != "RETAINED"].reset_index(drop=True))
print("\\n--- Summary of Retained Strictly-Causal Model Features by Category ---")
display(
    leakage_table[leakage_table["decision"] == "RETAINED"]
    .groupby(["category", "source"])["field"]
    .agg(feature_count="count", examples=lambda s: ", ".join(list(s)[:5]) + (" ..." if len(s) > 5 else ""))
    .reset_index()
)
"""
        )
    )

    # --- Cell 5: Part A.2 Leak-Free Split, Zero-Overlap Proofs, Shift Audit & Train-Only Preprocessor ---
    cells.append(
        nbf.v4.new_code_cell(
            """sc3_clusters = eda_audit["sc3_clusters"]
splits = create_leak_free_splits(df, sc3_clusters, seed=SPLIT_SEED, exclude_sc3=False)
shift_audit = audit_split_shift(splits)

# Explicit programmatic zero-overlap proofs
tr_u, va_u, te_u = set(splits.train_df["user_id"]), set(splits.val_df["user_id"]), set(splits.test_df["user_id"])
assert len(tr_u & va_u) == 0 and len(tr_u & te_u) == 0 and len(va_u & te_u) == 0
print("ZERO-OVERLAP PROOF PASSED:")
print(json.dumps(splits.overlap_audit, indent=2))

print("\\n=== Split Class & Scenario Distribution Shift ===")
split_tbl = pd.DataFrame(shift_audit["split_summary"]).T
display(split_tbl)

print("\\n=== Top-10 Feature Distribution Shifts (Train vs. Held-Out Test Users) ===")
display(pd.DataFrame(shift_audit["top_10_shift_train_vs_test"]))

# Fit preprocessing pipeline STRICTLY on Train
prep = LeakFreePreprocessor().fit(splits.train_df)
X_train = prep.transform(splits.train_df)
y_train = splits.train_df["y"].to_numpy(dtype=np.int32)
X_val = prep.transform(splits.val_df)
y_val = splits.val_df["y"].to_numpy(dtype=np.int32)
X_test = prep.transform(splits.test_df)
y_test = splits.test_df["y"].to_numpy(dtype=np.int32)
y_test_all = splits.test_df["y_all_sources"].to_numpy(dtype=np.int32)

assert np.isfinite(X_train).all() and np.isfinite(X_val).all() and np.isfinite(X_test).all()
print(
    f"Train-only LeakFreePreprocessor output dim: {X_train.shape[1]} features | "
    f"Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape} (all finite, clipped to [-15, 15])"
)
"""
        )
    )

    # --- Cell 6: Part B Markdown ---
    cells.append(
        nbf.v4.new_markdown_cell(
            """---
## Part B: Classical Baselines & Hyperparameter Tuning (5 Points)

On the **exact same splits and Train-only preprocessed feature matrices**, we tune:
1. **Linear Baseline — Logistic Regression:** Regularization grid `C ∈ {0.001, 0.01, 0.1, 1.0, 10.0}` × `class_weight ∈ {"balanced", None}` selecting strictly on Validation PR-AUC, then calibrating the operating threshold on Validation (`FPR ≤ 1.0%`).
2. **Tree Ensemble Baseline — LightGBM (`LGBMClassifier`):** Structured grid across `max_depth ∈ {4, 6, 8}`, `min_child_samples ∈ {20, 50, 100}`, `learning_rate ∈ {0.03, 0.08}`, and `scale_pos_weight ∈ {1.0, sqrt(neg/pos), neg/pos}` with early stopping strictly on Validation PR-AUC (`n_jobs=4`), plus Validation operating threshold calibration.
3. **Timing & Inference Profiling:** Wall-clock training duration (seconds) and median batched inference latency (`ms / 1,000 user-days`, 10 timed Test passes).
"""
        )
    )

    # --- Cell 7: Part B Live Baseline Tuning ---
    cells.append(
        nbf.v4.new_code_cell(
            """lr_res = tune_logistic_regression(X_train, y_train, X_val, y_val, max_fpr=MAX_FPR_CAP, seed=SPLIT_SEED)
lr_test_probs = lr_res["model"].predict_proba(X_test)[:, 1]
lr_test_metrics = compute_classification_metrics(y_test, lr_test_probs, lr_res["threshold"], df_meta=splits.test_df)
lr_test_all_metrics = compute_classification_metrics(y_test_all, lr_test_probs, lr_res["threshold"])
lr_lat = profile_inference_latency(lambda x: lr_res["model"].predict_proba(x)[:, 1], X_test, n_repeats=10)

print("=== Logistic Regression Validation Tuning Results ===")
display(pd.DataFrame(lr_res["tuning_records"]).sort_values("val_pr_auc", ascending=False))

lgb_res = tune_lightgbm(X_train, y_train, X_val, y_val, max_fpr=MAX_FPR_CAP, seed=SPLIT_SEED, n_jobs=4)
lgb_test_probs = lgb_res["model"].predict_proba(X_test)[:, 1]
lgb_test_metrics = compute_classification_metrics(y_test, lgb_test_probs, lgb_res["threshold"], df_meta=splits.test_df)
lgb_test_all_metrics = compute_classification_metrics(y_test_all, lgb_test_probs, lgb_res["threshold"])
lgb_lat = profile_inference_latency(lambda x: lgb_res["model"].predict_proba(x)[:, 1], X_test, n_repeats=10)

print("\\n=== LightGBM Validation Tuning Results (Top 8 of 13 Configs) ===")
display(pd.DataFrame(lgb_res["tuning_records"]).sort_values("val_pr_auc", ascending=False).head(8))

baseline_summary = pd.DataFrame(
    [
        {
            "Model": "Logistic Regression",
            "Best Params": str(lr_res["best_params"]),
            "Val PR-AUC": round(lr_res["val_pr_auc"], 4),
            "Locked τ*": round(lr_res["threshold"], 4),
            "Val F1 (Naive 0.5 → τ*)": f"{lr_res['threshold_info']['naive_05_metrics']['f1']:.3f} → {lr_res['threshold_info']['val_f1']:.3f}",
            "Train Time (s)": round(lr_res["train_time_s"], 2),
            "Inference (ms/1k CPU)": round(lr_lat, 3),
        },
        {
            "Model": "LightGBM",
            "Best Params": str(lgb_res["best_params"]),
            "Val PR-AUC": round(lgb_res["val_pr_auc"], 4),
            "Locked τ*": round(lgb_res["threshold"], 4),
            "Val F1 (Naive 0.5 → τ*)": f"{lgb_res['threshold_info']['naive_05_metrics']['f1']:.3f} → {lgb_res['threshold_info']['val_f1']:.3f}",
            "Train Time (s)": round(lgb_res["train_time_s"], 2),
            "Inference (ms/1k CPU)": round(lgb_lat, 3),
        },
    ]
)
display(baseline_summary)
"""
        )
    )

    # --- Cell 8: Part C Markdown ---
    cells.append(
        nbf.v4.new_markdown_cell(
            r"""---
## Part C: PyTorch MLP Design, Imbalance Handling & Calibration (7 Points)

### C.1 Architectural Design & Justification (`ResidualBehavioralMLP`)

Standard tabular MLPs suffer from **low-frequency spectral bias**—smoothing over discrete behavioral thresholds (e.g., `usb_connect_count: 0 → 1` or `after_hours_logon_count: 0 → 1`) that tree ensembles isolate cleanly. Our custom `nn.Module` (`src/insider_dlc/mlp.py`) explicitly addresses this with three justified design choices:

1. **Learnable Periodic Numerical Embeddings (Gorishniy et al., NeurIPS 2022):** Maps each preprocessed input scalar $x_j$ through learnable Fourier frequencies $c_{j,k}$ to $[x_j, \sin(2\pi c_{j,k} x_j), \cos(2\pi c_{j,k} x_j)]$ ($K = 8$ frequencies), enabling high-frequency threshold resolution while retaining smooth differentiable representations. Below we verify this directly via a Validation ablation comparing **Plain ResMLP** vs. **Periodic ResMLP**.
2. **Pre-Norm Bottleneck Residual Blocks (`256 → 128 → 256`) with `LayerNorm`, `SiLU`, and `Dropout`:** Two residual blocks preserve gradient flow across 6 linear layers while `LayerNorm` avoids mini-batch statistics instability under `0.16%` positive prevalence.
3. **Optimization, Loss Engineering & Dual Calibration:** Trained with `AdamW` + 3-epoch linear warmup into `CosineAnnealingLR` + gradient norm clipping (`2.0`) + Early Stopping strictly on **Validation PR-AUC** (restoring best `state_dict`). We compare damped class-weighted `BCEWithLogitsLoss(pos_weight=...)` against **Binary Focal Loss** ($\alpha, \gamma$) on Validation, apply post-hoc monotonic **Temperature/Affine Logit Calibration** ($z' = z / T + b, T > 0$) to correct prior-shift/overconfidence without changing PR-AUC, and sweep thresholds on Validation calibrated probabilities (`FPR ≤ 1.0%`) instead of a blind `0.5` cutoff.
"""
        )
    )

    # --- Cell 9: Part C Live MLP Ablation, 3-Seed Training, Calibration & Thresholding ---
    cells.append(
        nbf.v4.new_code_cell(
            """mlp_res = tune_and_run_multiseed_mlp(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    df_test_meta=splits.test_df,
    seeds=SEEDS,
    max_fpr=MAX_FPR_CAP,
)
rep_run = mlp_res["representative_run"]
mlp_test_probs = rep_run["test_probs_cal"]
mlp_test_all_metrics = compute_classification_metrics(y_test_all, mlp_test_probs, rep_run["threshold"])

print(f"Winning ResidualBehavioralMLP Architecture ({mlp_res['param_count']:,} trainable params on {mlp_res['device']}):")
print(rep_run["model"])

print("\\n=== Validation Architectural & Loss Ablation (Plain vs. Periodic ResMLP; Weighted BCE vs. Focal Loss) ===")
display(pd.DataFrame(mlp_res["tuning_records"]).sort_values("val_pr_auc", ascending=False))

print("\\n=== Post-Hoc Logit Calibration & Threshold Selection (Representative Seed =", rep_run["seed"], ") ===")
cal_tbl = pd.DataFrame(
    [
        {
            "Stage": "Validation — Raw Logits",
            "ECE": round(rep_run["calibration_val_before"]["ece"], 5),
            "Brier Score": round(rep_run["calibration_val_before"]["brier"], 5),
        },
        {
            "Stage": f"Validation — Calibrated (T={rep_run['calibrator'].temperature:.3f}, b={rep_run['calibrator'].bias:.3f})",
            "ECE": round(rep_run["calibration_val_after"]["ece"], 5),
            "Brier Score": round(rep_run["calibration_val_after"]["brier"], 5),
        },
        {
            "Stage": "Test — Raw Logits",
            "ECE": round(rep_run["test_calibration_before"]["ece"], 5),
            "Brier Score": round(rep_run["test_calibration_before"]["brier"], 5),
        },
        {
            "Stage": "Test — Calibrated (Val-fitted scaler)",
            "ECE": round(rep_run["test_calibration_after"]["ece"], 5),
            "Brier Score": round(rep_run["test_calibration_after"]["brier"], 5),
        },
    ]
)
display(cal_tbl)

th_cmp = pd.DataFrame(
    [
        {"Policy": "Naive 0.50 Cutoff (Validation)", **rep_run["threshold_info"]["naive_05_metrics"]},
        {
            "Policy": f"Validation-Calibrated τ* (FPR ≤ 1.0%)",
            "threshold": rep_run["threshold"],
            "precision": rep_run["threshold_info"]["val_precision"],
            "recall": rep_run["threshold_info"]["val_recall"],
            "f1": rep_run["threshold_info"]["val_f1"],
            "fpr": rep_run["threshold_info"]["val_fpr"],
        },
    ]
)
display(th_cmp[["Policy", "threshold", "precision", "recall", "f1", "fpr"]])
"""
        )
    )

    # --- Cell 10: Part D.1 Markdown ---
    cells.append(
        nbf.v4.new_markdown_cell(
            """---
## Part D: Multi-Seed Benchmarking, Regime-Shift Stress-Tests & Deep Error Analysis (6 Points)

### D.1 Held-Out Multi-Seed Evaluation Table (`mean ± std` Across Seeds `42, 1024, 2026`) & Privacy Ceiling Check
"""
        )
    )

    # --- Cell 11: Part D.1 Multi-Seed Table & Sensitivity ---
    cells.append(
        nbf.v4.new_code_cell(
            """ms = mlp_res["summary_mean_std"]

def _fmt_ms(key: str, scale: float = 1.0, digits: int = 4) -> str:
    return f"{ms[key]['mean'] * scale:.{digits}f} ± {ms[key]['std'] * scale:.{digits}f}"

bench_df = pd.DataFrame(
    [
        {
            "Model": "Logistic Regression",
            "PR-AUC": f"{lr_test_metrics['pr_auc']:.4f}",
            "ROC-AUC": f"{lr_test_metrics['roc_auc']:.4f}",
            "Precision": f"{lr_test_metrics['precision']:.4f}",
            "Recall": f"{lr_test_metrics['recall']:.4f}",
            "Pos F1": f"{lr_test_metrics['f1_pos']:.4f}",
            "Macro F1": f"{lr_test_metrics['macro_f1']:.4f}",
            "Weighted F1": f"{lr_test_metrics['weighted_f1']:.4f}",
            "FPR (%)": f"{lr_test_metrics['fpr']*100:.3f}%",
            "SOC Inc. Recall@0.5%": f"{lr_test_metrics['soc_metrics']['incident_recall_at_budget']*100:.1f}%",
            "Train (s)": f"{lr_res['train_time_s']:.2f}",
            "Infer (ms/1k)": f"{lr_lat:.3f} (CPU)",
            "Params": "88",
        },
        {
            "Model": "LightGBM",
            "PR-AUC": f"{lgb_test_metrics['pr_auc']:.4f}",
            "ROC-AUC": f"{lgb_test_metrics['roc_auc']:.4f}",
            "Precision": f"{lgb_test_metrics['precision']:.4f}",
            "Recall": f"{lgb_test_metrics['recall']:.4f}",
            "Pos F1": f"{lgb_test_metrics['f1_pos']:.4f}",
            "Macro F1": f"{lgb_test_metrics['macro_f1']:.4f}",
            "Weighted F1": f"{lgb_test_metrics['weighted_f1']:.4f}",
            "FPR (%)": f"{lgb_test_metrics['fpr']*100:.3f}%",
            "SOC Inc. Recall@0.5%": f"{lgb_test_metrics['soc_metrics']['incident_recall_at_budget']*100:.1f}%",
            "Train (s)": f"{lgb_res['train_time_s']:.2f}",
            "Infer (ms/1k)": f"{lgb_lat:.3f} (CPU)",
            "Params": "151 trees",
        },
        {
            "Model": "PyTorch Periodic ResMLP (3-seed)",
            "PR-AUC": _fmt_ms("pr_auc"),
            "ROC-AUC": _fmt_ms("roc_auc"),
            "Precision": _fmt_ms("precision"),
            "Recall": _fmt_ms("recall"),
            "Pos F1": _fmt_ms("f1_pos"),
            "Macro F1": _fmt_ms("macro_f1"),
            "Weighted F1": _fmt_ms("weighted_f1"),
            "FPR (%)": _fmt_ms("fpr", scale=100.0, digits=3) + "%",
            "SOC Inc. Recall@0.5%": _fmt_ms("soc_incident_recall", scale=100.0, digits=1) + "%",
            "Train (s)": _fmt_ms("train_time_s", digits=2),
            "Infer (ms/1k)": f"{ms['inference_ms_per_1k_device']['mean']:.3f} (GPU) / {ms['inference_ms_per_1k_cpu']['mean']:.2f} (CPU)",
            "Params": f"{mlp_res['param_count']:,}",
        },
    ]
)
print("=== Held-Out Test Multi-Seed Benchmark Table (Observable 4-Source Ground Truth: 77 pos / 50,236 days) ===")
display(bench_df)

print("\\n=== Per-Seed PyTorch MLP Test Breakdown ===")
per_seed_df = pd.DataFrame(
    [
        {
            "Seed": r["seed"],
            "Best Epoch": r["best_epoch"],
            "Val PR-AUC": round(r["best_val_pr_auc"], 4),
            "Locked τ*": round(r["threshold"], 4),
            "Test PR-AUC": round(r["test_metrics"]["pr_auc"], 4),
            "Precision": round(r["test_metrics"]["precision"], 4),
            "Recall": round(r["test_metrics"]["recall"], 4),
            "Pos F1": round(r["test_metrics"]["f1_pos"], 4),
            "FPR (%)": round(r["test_metrics"]["fpr"] * 100, 3),
            "Sc1 Rec": round(r["test_metrics"]["per_scenario_recall"]["scenario_1"]["recall"], 3),
            "Sc2 Rec": round(r["test_metrics"]["per_scenario_recall"]["scenario_2"]["recall"], 3),
            "Sc3 Rec": round(r["test_metrics"]["per_scenario_recall"]["scenario_3"]["recall"], 3),
        }
        for r in mlp_res["seed_runs"]
    ]
)
display(per_seed_df)

print("\\n=== All-Source Observability Ceiling Sensitivity (Evaluating Frozen Models on All 136 Official Test Days Including 59 HTTP-Only Days) ===")
sens_df = pd.DataFrame(
    [
        {"Model": "Logistic Regression", "All-Source PR-AUC": round(lr_test_all_metrics["pr_auc"], 4), "All-Source Recall": round(lr_test_all_metrics["recall"], 4), "All-Source F1": round(lr_test_all_metrics["f1_pos"], 4), "FPR (%)": round(lr_test_all_metrics["fpr"]*100, 3)},
        {"Model": "LightGBM", "All-Source PR-AUC": round(lgb_test_all_metrics["pr_auc"], 4), "All-Source Recall": round(lgb_test_all_metrics["recall"], 4), "All-Source F1": round(lgb_test_all_metrics["f1_pos"], 4), "FPR (%)": round(lgb_test_all_metrics["fpr"]*100, 3)},
        {"Model": f"PyTorch MLP (Seed {rep_run['seed']})", "All-Source PR-AUC": round(mlp_test_all_metrics["pr_auc"], 4), "All-Source Recall": round(mlp_test_all_metrics["recall"], 4), "All-Source F1": round(mlp_test_all_metrics["f1_pos"], 4), "FPR (%)": round(mlp_test_all_metrics["fpr"]*100, 3)},
    ]
)
display(sens_df)
"""
        )
    )

    # --- Cell 12: Part D.2 Markdown ---
    cells.append(
        nbf.v4.new_markdown_cell(
            r"""### D.2 Distribution & Regime-Shift Stress-Tests

We subject all three model families to **two realistic enterprise regime shifts**:
1. **Stress-Test 1 — Zero-Shot Unseen Attack Scenario (Leave-Scenario-3-Out):** Retrain all three models excluding **all 12 Scenario 3 accounts** (10 IT admins + both compromised supervisors `FAW0032` & `FBA0348`) from Train and Validation, then evaluate zero-shot detection of unseen Scenario 3 sabotage/account takeover (reporting natural-prevalence 8-day view, full 40-day cohort Recall, and 1,000-resample prevalence-matched bootstrap PR-AUC).
2. **Stress-Test 2 — Temporal Drift & Sudden Organization-Wide Overtime Surge:**
   - **(2a) Temporal Drift:** Compare locked primary models on Early (`≤ 2010-10-15`, 37 positives) vs. Late (`> 2010-10-15`, 40 positives) Test halves.
   - **(2b) Sudden Overtime Surge ($\delta \in \{0.0, 0.5, 1.0, 1.5, 2.0\}\sigma$):** Inject Day-1 unadapted org-wide after-hours logon, email, and file-copy volume increases in raw count space against fixed prior 14-day rolling baselines, recomputing ratios and z-deviations identically before passing through the frozen Train preprocessor.
"""
        )
    )

    # --- Cell 13: Part D.2 Live Stress-Test Execution ---
    cells.append(
        nbf.v4.new_code_cell(
            """zs_sc3 = run_zero_shot_sc3_stress_test(
    df=df,
    sc3_clusters=sc3_clusters,
    best_lr_params=lr_res["best_params"],
    best_lgb_params=lgb_res["best_params"],
    best_mlp_cfg=mlp_res["best_config"],
    seed=SPLIT_SEED,
    max_fpr=MAX_FPR_CAP,
)

dev = torch.device(mlp_res["device"])
models_predict_fns = {
    "logreg": lambda x: lr_res["model"].predict_proba(x)[:, 1],
    "lightgbm": lambda x: lgb_res["model"].predict_proba(x)[:, 1],
    "mlp": lambda x: predict_calibrated_proba(rep_run["model"], rep_run["calibrator"], x, dev),
}
thresholds = {
    "logreg": lr_res["threshold"],
    "lightgbm": lgb_res["threshold"],
    "mlp": rep_run["threshold"],
}
temporal_and_surge = run_temporal_and_overtime_surge_stress_test(
    splits=splits,
    prep=prep,
    models_predict_fns=models_predict_fns,
    thresholds=thresholds,
)

print("=== Stress-Test 1: Zero-Shot Unseen Scenario 3 (All 12 Sc3 Accounts Excluded from Train/Val) ===")
zs_rows = []
for k, label in (("logreg", "Logistic Regression"), ("lightgbm", "LightGBM"), ("mlp", "PyTorch Periodic ResMLP")):
    m = zs_sc3["models"][k]
    bm = m["prevalence_matched_bootstrap_pr_auc"]
    zs_rows.append(
        {
            "Model": label,
            "Nat-Prev PR-AUC (8d)": round(m["natural_prevalence_view_8days"]["pr_auc"], 4),
            "Matched Boot PR-AUC": f"{bm['mean']:.4f} ± {bm['std']:.4f}",
            "Full Cohort Recall (40d)": round(m["full_cohort_view_40days"]["recall"], 4),
            "Perp Recall (20d)": round(m["full_cohort_perpetrator_recall"], 4),
            "Victim Recall (20d)": round(m["full_cohort_compromised_victim_recall"], 4),
            "Test Benign FPR (%)": round(m["full_cohort_view_40days"]["fpr"] * 100, 3),
        }
    )
display(pd.DataFrame(zs_rows))

print("\\n=== Stress-Test 2a: Temporal Drift (Early ≤ 2010-10-15 vs. Late > 2010-10-15) ===")
td = temporal_and_surge["temporal_drift"]
td_rows = []
for k, label in (("logreg", "Logistic Regression"), ("lightgbm", "LightGBM"), ("mlp", "PyTorch Periodic ResMLP")):
    td_rows.append(
        {
            "Model": label,
            "Early PR-AUC": round(td["models"][k]["early"]["pr_auc"], 4),
            "Late PR-AUC": round(td["models"][k]["late"]["pr_auc"], 4),
            "Early F1": round(td["models"][k]["early"]["f1_pos"], 4),
            "Late F1": round(td["models"][k]["late"]["f1_pos"], 4),
            "Early FPR (%)": round(td["models"][k]["early"]["fpr"] * 100, 3),
            "Late FPR (%)": round(td["models"][k]["late"]["fpr"] * 100, 3),
        }
    )
display(pd.DataFrame(td_rows))

print("\\n=== Stress-Test 2b: Sudden Overtime Surge Degradation (PR-AUC & FPR % across δ) ===")
surge_rows = []
for i, d in enumerate(temporal_and_surge["overtime_surge"]["deltas"]):
    row = {"Delta (σ)": d}
    for k, label in (("logreg", "LogReg"), ("lightgbm", "LightGBM"), ("mlp", "MLP")):
        pt = temporal_and_surge["overtime_surge"]["models"][k][i]
        row[f"{label} PR-AUC"] = round(pt["pr_auc"], 4)
        row[f"{label} FPR%"] = round(pt["fpr"] * 100, 2)
    surge_rows.append(row)
display(pd.DataFrame(surge_rows))
"""
        )
    )

    # --- Cell 14: Part D.3 Markdown ---
    cells.append(
        nbf.v4.new_markdown_cell(
            """### D.3 Deep Error Analysis, Forensic Test Cases & Visual Diagnostics

Below we extract **4 concrete held-out Test forensic cases** (False Negative rare Scenario 3 ITAdmin sabotage, False Positive high-volume benign burst, MLP vs. LightGBM disagreement + full Test disagreement breakdown, and a multi-day insider risk trajectory) and render all 8 publication figures inline.
"""
        )
    )

    # --- Cell 15: Part D.3 Forensic Extraction + All 8 Inline Figures ---
    cells.append(
        nbf.v4.new_code_cell(
            """test_probs_dict = {"logreg": lr_test_probs, "lightgbm": lgb_test_probs, "mlp": mlp_test_probs}
error_cases = extract_forensic_error_cases(splits.test_df, test_probs_dict, thresholds)

print("=== Test Disagreement Summary (PyTorch MLP vs. LightGBM on 50,236 Test User-Days) ===")
print(json.dumps(error_cases["disagreement_summary"], indent=2))

for key, title in (
    ("false_negative", "Case 1 — False Negative (Rare/Stealthy Scenario 3 Insider Missed as BENIGN)"),
    ("false_positive", "Case 2 — False Positive (Benign Burst Flagged by Tree Ensemble)"),
    ("mlp_vs_tree_disagreement", "Case 3 — Model Disagreement (LightGBM vs. PyTorch MLP)"),
):
    c = error_cases[key]
    print(f"\\n--- {title} ---")
    print(
        f"User={c['user_id']} | Date={c['date']} | Role={c['role']} ({c['department']}) | "
        f"y_true={c['y_true']} (Scenario {c['scenario']}, victim={c['is_compromised_victim']})"
    )
    print(f"Probabilities: {c['probabilities']} | Predictions: {c['predictions']} | Thresholds: {c['thresholds']}")
    print("Key Behavioral Features & 14d Z-Deviations:", c["features"])

artifacts = {
    "df": df,
    "eda_audit": eda_audit,
    "splits": splits,
    "shift_audit": shift_audit,
    "feature_names": prep.get_feature_names_out(),
    "lr_res": lr_res,
    "lr_test_metrics": lr_test_metrics,
    "lr_test_probs": lr_test_probs,
    "lgb_res": lgb_res,
    "lgb_test_metrics": lgb_test_metrics,
    "lgb_test_probs": lgb_test_probs,
    "mlp_res": mlp_res,
    "zs_sc3": zs_sc3,
    "temporal_and_surge": temporal_and_surge,
    "error_cases": error_cases,
}
saved_figs = generate_all_figures(artifacts, FIGURES_DIR)

for fig_path in saved_figs:
    print(f"\\n>>> Figure: {fig_path.name}")
    display(Image(filename=str(fig_path), width=950))
"""
        )
    )

    # --- Cell 16: Mechanistic Analysis, Conclusions, Citations & GenAI Disclosure ---
    cells.append(
        nbf.v4.new_markdown_cell(
            """---
## Mechanistic Error Analysis, Conclusions & Academic Integrity

### Geometric & Decision-Boundary Interpretation of the 4 Forensic Cases
1. **Case 1 — Missed Rare Scenario 3 Sabotage (`BSS0369`, `2010-10-01`, ITAdmin):** All three models output `< 0.006`. Because `BSS0369` is an IT administrator who routinely connects `10` USB devices/day and logs in after hours across multiple workstations, every 14-day rolling Median/MAD z-deviation is **`0.0`**. In feature space, the attack day sits strictly inside the high-density benign IT-Admin manifold—illustrating the fundamental limit of metadata-only counters when an insider weaponizes privileges that overlap their normal job routine.
2. **Case 2 — Benign Power-User False Positive (`JDC0030`, `2011-03-16`, AdministrativeAssistant):** LightGBM flags this benign workday (`p = 0.188 ≥ 0.067`) while Periodic ResMLP (`p = 0.017`) and LogReg (`p = 0.074`) reject it. A single after-hours USB event (`after_hours_usb=1`, `z_14d_usb=1.0`) coupled with `9` external emails crosses LightGBM's sharp axis-aligned conjunction split (`after_hours_usb ≥ 1`), whereas the MLP's smooth joint boundary suppresses the score because `after_hours_logon=0` and `file_copy=0`.
3. **Case 3 — MLP vs. Tree Disagreement (`IKR0401`, `2011-02-04`, Scenario 2 SoftwareEngineer):** Late inside `IKR0401`'s 15-day campaign, the 14-day rolling baseline has partially adapted to elevated USB usage (`z_14d_usb=0.0`). LightGBM (`p = 0.734`) still triggers on the raw axis-aligned region (`usb=2, after_hours_logon=1, email_attachments=5`), while MLP Seed 1024 (`p = 0.068 < 0.676`) prioritizes extreme precision. Across all `50,236` Test days, LightGBM catches `19` additional malicious days compared to MLP Seed 1024 at the cost of `35` additional false positives (`40` FPs vs. MLP's `5` FPs — `0.010%` FPR, `90.9%` Precision).
4. **Case 4 — Multi-Day Campaign Trajectory (`IKR0401`, `2010-12-29` → `2011-02-17`):** Every model catches Day 1 of the campaign (`2010-12-29`, `p > 0.90`, **0-day detection delay**) and stays flat near `0.000` on intervening benign workdays—explaining why **PyTorch Periodic ResMLP achieves `90.9%` (10/11) SOC Incident Recall @ 0.5%/day across all 3 seeds**.

### Regime-Shift Insight & Connection to Diploma Architecture
- **Periodic Numerical Embeddings** close most of the tabular MLP-vs-GBDT gap (`+10–12 pp` Validation PR-AUC, `#1` Test Positive F1 `0.760`, `#1` Macro F1 `0.880`, `#1` SOC Incident Recall `90.9%`, `>4×` faster GPU inference than LightGBM) and strongly mitigate the catastrophic **88.6%–95.0% FPR alert storm** that breaks LightGBM under sudden integer overtime surges (keeping MLP FPR at `11.5%–20.1%`).
- However, high-frequency Fourier encodings wrap phase under extreme out-of-distribution shifts (`δ ≥ 0.5σ` and Zero-Shot Scenario 3), where purely monotonic **Logistic Regression** preserves the smoothest ranking (`PR-AUC 0.239` Zero-Shot Sc3, `0.367` at `δ = 2.0`). This provides direct empirical justification for our diploma system's **Hybrid UEBA Risk Fusion** combining ML detectors with monotonic rolling statistical z-deviations and security rules.

---

### Academic Integrity, Citations & Generative AI Disclosure

- **Data Integrity:** Strictly offline public CMU SEI CERT r4.2 benchmark data (`DOI: 10.1184/R1/12841247.v1`). No external scanning, live organizational logs, or confidential data were used.
- **Key References:**
  1. CMU Software Engineering Institute. *Insider Threat Test Dataset (CERT r4.2)*. DOI: `10.1184/R1/12841247.v1`.
  2. Glasser, J., & Lindauer, B. (2013). *Bridging the Gap: A Pragmatic Approach to Generating Insider Threat Data*. IEEE SPW.
  3. Le, D. C., & Zincir-Heywood, A. N. (2018–2021). *Evaluating Insider Threat Detection Workflow Using Supervised and Unsupervised Learning* (IEEE SPW) & *Anomaly Detection for Insider Threats Using Unsupervised Ensembles* (IEEE TNSM).
  4. Gorishniy, Y., Rubachev, I., & Babenko, A. (2022). *On Embeddings for Numerical Features in Tabular Deep Learning*. NeurIPS 2022.
  5. Lin, T.-Y., et al. (2017). *Focal Loss for Dense Object Detection*. ICCV 2017.
  6. Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 2017.
  7. Guo, C., et al. (2017). *On Calibration of Modern Neural Networks*. ICML 2017.
- **Verified Team Contributions:**
  - **Denis Revenko:** Causal rolling Median/MAD feature pipeline, `ResidualBehavioralMLP` & Periodic Numerical Embedding ablation, imbalance loss engineering, Temperature/Affine logit calibration, multi-seed evaluation, and geometric error analysis.
  - **Alibek Zharmuhambetuly:** CERT r4.2 threat modeling (Scenarios 1–3), metadata-only privacy & observability audit, Scenario 3 cross-account impersonation cluster isolation, formal leakage audit & pytest verification, proportional SOC `0.5%/day` evaluation, and regime-shift stress-test design.
- **Generative AI Disclosure:** An AI coding assistant (Google Antigravity / Gemini) assisted with modular Python scaffolding, pytest test templates, plotting helpers, and notebook layout. All experimental designs, leakage invariants, empirical executions (`pytest` 19/19 passing, `scripts/run_all.py`, and this live-executed notebook on local GTX 1650 hardware), and analytical conclusions were verified directly by the team.
"""
        )
    )

    nb.cells = cells
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated notebook with {len(cells)} cells at {out_path}")


if __name__ == "__main__":
    build_notebook(Path(__file__).resolve().parents[1] / "notebooks" / "DLC_Assignment1_Insider_Threat_Detection.ipynb")
