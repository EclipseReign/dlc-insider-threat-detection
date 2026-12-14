"""End-to-end deterministic CLI pipeline for DLC Assignment 1 on CMU SEI CERT r4.2."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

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


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def main() -> None:
    t_start = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [1/7] Checking / Downloading CMU SEI CERT r4.2 ===")
    if not verify_raw_files_present(RAW_DIR):
        download_cert_r42(RAW_DIR)
    else:
        print(f"All raw CERT r4.2 files verified in {RAW_DIR}")

    print("=== [2/7] Building / Loading Causal User-Day Dataset ===")
    df, eda_audit = build_or_load_dataset(RAW_DIR, PROCESSED_DIR / "user_days.parquet")
    print(f"Dataset shape: {df.shape} | Observable positives: {int(df['y'].sum())} ({100*df['y'].mean():.4f}%)")

    print("=== [3/7] Creating Incident-Atomic User-Disjoint 70/15/15 Splits & Preprocessing ===")
    sc3_clusters = eda_audit["sc3_clusters"]
    splits = create_leak_free_splits(df, sc3_clusters, seed=SPLIT_SEED, exclude_sc3=False)
    shift_audit = audit_split_shift(splits)
    leakage_table = build_leakage_audit_table()
    leakage_table.to_csv(REPORTS_DIR / "leakage_audit_table.csv", index=False)

    prep = LeakFreePreprocessor().fit(splits.train_df)
    X_train = prep.transform(splits.train_df)
    y_train = splits.train_df["y"].to_numpy(dtype=np.int32)
    X_val = prep.transform(splits.val_df)
    y_val = splits.val_df["y"].to_numpy(dtype=np.int32)
    X_test = prep.transform(splits.test_df)
    y_test = splits.test_df["y"].to_numpy(dtype=np.int32)
    y_test_all = splits.test_df["y_all_sources"].to_numpy(dtype=np.int32)
    print(
        f"Feature dim: {X_train.shape[1]} | Train: {X_train.shape[0]} ({y_train.sum()} pos) | "
        f"Val: {X_val.shape[0]} ({y_val.sum()} pos) | Test: {X_test.shape[0]} ({y_test.sum()} pos)"
    )

    print("=== [4/7] Part B: Tuning Classical Baselines (Logistic Regression & LightGBM) ===")
    lr_res = tune_logistic_regression(X_train, y_train, X_val, y_val, max_fpr=MAX_FPR_CAP, seed=SPLIT_SEED)
    lr_test_probs = lr_res["model"].predict_proba(X_test)[:, 1]
    lr_test_metrics = compute_classification_metrics(y_test, lr_test_probs, lr_res["threshold"], df_meta=splits.test_df)
    lr_test_all_metrics = compute_classification_metrics(y_test_all, lr_test_probs, lr_res["threshold"])
    lr_lat = profile_inference_latency(lambda x: lr_res["model"].predict_proba(x)[:, 1], X_test, n_repeats=10)
    print(
        f"LogReg  | best={lr_res['best_params']} | Val PR-AUC={lr_res['val_pr_auc']:.4f} | "
        f"Test PR-AUC={lr_test_metrics['pr_auc']:.4f} | Test F1={lr_test_metrics['f1_pos']:.4f} | "
        f"Recall={lr_test_metrics['recall']:.4f} | FPR={lr_test_metrics['fpr']*100:.3f}% | {lr_lat:.3f} ms/1k"
    )

    lgb_res = tune_lightgbm(X_train, y_train, X_val, y_val, max_fpr=MAX_FPR_CAP, seed=SPLIT_SEED, n_jobs=4)
    lgb_test_probs = lgb_res["model"].predict_proba(X_test)[:, 1]
    lgb_test_metrics = compute_classification_metrics(y_test, lgb_test_probs, lgb_res["threshold"], df_meta=splits.test_df)
    lgb_test_all_metrics = compute_classification_metrics(y_test_all, lgb_test_probs, lgb_res["threshold"])
    lgb_lat = profile_inference_latency(lambda x: lgb_res["model"].predict_proba(x)[:, 1], X_test, n_repeats=10)
    print(
        f"LightGBM| best={lgb_res['best_params']} | Val PR-AUC={lgb_res['val_pr_auc']:.4f} | "
        f"Test PR-AUC={lgb_test_metrics['pr_auc']:.4f} | Test F1={lgb_test_metrics['f1_pos']:.4f} | "
        f"Recall={lgb_test_metrics['recall']:.4f} | FPR={lgb_test_metrics['fpr']*100:.3f}% | {lgb_lat:.3f} ms/1k"
    )

    print("=== [5/7] Part C & D.1: Tuning PyTorch ResidualBehavioralMLP & 3-Seed Benchmark ===")
    mlp_res = tune_and_run_multiseed_mlp(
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
    s = mlp_res["summary_mean_std"]
    print(
        f"PyTorch MLP ({mlp_res['param_count']:,} params, {mlp_res['device']}) | best={mlp_res['best_config']} | "
        f"Test PR-AUC={s['pr_auc']['mean']:.4f} +/- {s['pr_auc']['std']:.4f} | "
        f"F1={s['f1_pos']['mean']:.4f} +/- {s['f1_pos']['std']:.4f} | "
        f"Recall={s['recall']['mean']:.4f} | FPR={s['fpr']['mean']*100:.3f}% | "
        f"GPU={s['inference_ms_per_1k_device']['mean']:.3f} ms/1k | CPU={s['inference_ms_per_1k_cpu']['mean']:.3f} ms/1k"
    )

    print("=== [6/7] Part D.2 & D.3: Regime-Shift Stress-Tests & Forensic Error Analysis ===")
    zs_sc3 = run_zero_shot_sc3_stress_test(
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

    test_probs_dict = {"logreg": lr_test_probs, "lightgbm": lgb_test_probs, "mlp": mlp_test_probs}
    error_cases = extract_forensic_error_cases(splits.test_df, test_probs_dict, thresholds)

    print("=== [7/7] Saving Reports & Publication Figures ===")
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

    metrics_summary = {
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
        "eda_audit": eda_audit,
        "shift_audit": shift_audit,
        "n_preprocessed_features": int(X_train.shape[1]),
        "baselines": {
            "logistic_regression": {
                "best_params": lr_res["best_params"],
                "val_pr_auc": lr_res["val_pr_auc"],
                "train_time_s": lr_res["train_time_s"],
                "inference_ms_per_1k_cpu": lr_lat,
                "val_threshold_selection": {
                    k: v for k, v in lr_res["threshold_info"].items() if k != "sweep_df"
                },
                "test_metrics": lr_test_metrics,
                "test_all_sources_sensitivity": lr_test_all_metrics,
                "tuning_records": lr_res["tuning_records"],
            },
            "lightgbm": {
                "best_params": lgb_res["best_params"],
                "val_pr_auc": lgb_res["val_pr_auc"],
                "train_time_s": lgb_res["train_time_s"],
                "inference_ms_per_1k_cpu": lgb_lat,
                "val_threshold_selection": {
                    k: v for k, v in lgb_res["threshold_info"].items() if k != "sweep_df"
                },
                "test_metrics": lgb_test_metrics,
                "test_all_sources_sensitivity": lgb_test_all_metrics,
                "tuning_records": lgb_res["tuning_records"],
            },
        },
        "pytorch_mlp": {
            "best_config": mlp_res["best_config"],
            "param_count": mlp_res["param_count"],
            "device": mlp_res["device"],
            "seeds": list(SEEDS),
            "tuning_records": mlp_res["tuning_records"],
            "summary_mean_std": mlp_res["summary_mean_std"],
            "representative_seed": rep_run["seed"],
            "representative_test_metrics": rep_run["test_metrics"],
            "representative_test_all_sources_sensitivity": mlp_test_all_metrics,
            "representative_val_threshold_selection": {
                k: v for k, v in rep_run["threshold_info"].items() if k != "sweep_df"
            },
            "representative_calibration_val": {
                "temperature": rep_run["calibrator"].temperature,
                "bias": rep_run["calibrator"].bias,
                "before": rep_run["calibration_val_before"],
                "after": rep_run["calibration_val_after"],
            },
            "representative_calibration_test": {
                "before": rep_run["test_calibration_before"],
                "after": rep_run["test_calibration_after"],
            },
            "per_seed_runs": [
                {
                    "seed": r["seed"],
                    "best_epoch": r["best_epoch"],
                    "best_val_pr_auc": r["best_val_pr_auc"],
                    "train_time_s": r["train_time_s"],
                    "inference_ms_per_1k_device": r["inference_ms_per_1k_device"],
                    "inference_ms_per_1k_cpu": r["inference_ms_per_1k_cpu"],
                    "threshold": r["threshold"],
                    "test_metrics": r["test_metrics"],
                }
                for r in mlp_res["seed_runs"]
            ],
        },
        "stress_tests": {
            "zero_shot_scenario_3": zs_sc3,
            "temporal_and_overtime_surge": temporal_and_surge,
        },
        "figures": [str(p.relative_to(REPORTS_DIR.parent)) for p in saved_figs],
        "total_pipeline_wall_s": round(time.perf_counter() - t_start, 2),
    }

    (REPORTS_DIR / "metrics_summary.json").write_text(
        json.dumps(_json_safe(metrics_summary), indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "error_cases.json").write_text(
        json.dumps(_json_safe(error_cases), indent=2), encoding="utf-8"
    )
    print(f"DONE in {time.perf_counter() - t_start:.1f}s! Saved {len(saved_figs)} figures and JSON reports.")


if __name__ == "__main__":
    main()
