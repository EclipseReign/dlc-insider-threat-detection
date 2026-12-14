"""Evaluation metrics, validation-calibrated operating thresholding, SOC Top-K, and latency profiling."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from insider_dlc.config import MAX_FPR_CAP, SOC_DAILY_BUDGET_FRAC


def _point_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    prec = float(tp / max(tp + fp, 1))
    rec = float(tp / max(tp + fn, 1))
    f1 = float(2.0 * prec * rec / max(prec + rec, 1e-12)) if (prec + rec) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fpr,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def select_operating_threshold(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    max_fpr: float = MAX_FPR_CAP,
) -> dict:
    """Sweep Validation thresholds and lock threshold maximizing F1 subject to FPR <= max_fpr."""
    y_val = np.asarray(y_val, dtype=np.int32)
    probs_val = np.asarray(probs_val, dtype=np.float64)

    naive_05 = _point_metrics(y_val, probs_val, 0.5)

    # Candidate thresholds from exact PR & ROC curves + dense high-quantile grid
    pr_prec, pr_rec, pr_th = precision_recall_curve(y_val, probs_val)
    roc_fpr, roc_tpr, roc_th = roc_curve(y_val, probs_val)
    quantiles = np.unique(np.quantile(probs_val, np.linspace(0.90, 0.9999, 120)))
    candidates = np.unique(
        np.concatenate(
            [
                pr_th[np.isfinite(pr_th)],
                roc_th[np.isfinite(roc_th)],
                quantiles[np.isfinite(quantiles)],
                np.array([0.5, float(probs_val.max()) + 1e-6]),
            ]
        )
    )

    # Vectorized exact threshold sweep via sorted order
    order = np.argsort(-probs_val, kind="mergesort")
    sorted_p = probs_val[order]
    sorted_y = y_val[order]
    n_pos = int(sorted_y.sum())
    n_neg = int(len(sorted_y) - n_pos)

    cum_tp = np.cumsum(sorted_y)
    cum_fp = np.cumsum(1 - sorted_y)

    # For each candidate threshold tau, count how many probs >= tau via searchsorted on descending array
    # Negate to use ascending searchsorted(..., side='right')
    neg_sorted_p = -sorted_p
    counts_ge = np.searchsorted(neg_sorted_p, -candidates, side="right")

    tp = np.where(counts_ge > 0, cum_tp[np.clip(counts_ge - 1, 0, len(cum_tp) - 1)], 0)
    fp = np.where(counts_ge > 0, cum_fp[np.clip(counts_ge - 1, 0, len(cum_fp) - 1)], 0)
    fpr_arr = fp / max(n_neg, 1)
    prec_arr = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec_arr = tp / max(n_pos, 1)
    f1_arr = np.where(prec_arr + rec_arr > 0, 2.0 * prec_arr * rec_arr / np.maximum(prec_arr + rec_arr, 1e-12), 0.0)

    feasible = np.flatnonzero(fpr_arr <= max_fpr + 1e-12)
    if len(feasible) > 0:
        # Maximize F1; tie-break by higher Recall, then lower FPR, then higher threshold
        best_local = max(
            feasible,
            key=lambda idx: (
                round(float(f1_arr[idx]), 8),
                round(float(rec_arr[idx]), 8),
                -round(float(fpr_arr[idx]), 8),
                float(candidates[idx]),
            ),
        )
        chosen_th = float(candidates[best_local])
    else:
        chosen_th = float(probs_val.max()) + 1e-6

    chosen = _point_metrics(y_val, probs_val, chosen_th)

    # Uniform grid over [0.005, 0.99] for clean full-range threshold sweep plotting
    grid_th = np.linspace(0.005, 0.99, 200)
    grid_counts = np.searchsorted(neg_sorted_p, -grid_th, side="right")
    g_tp = np.where(grid_counts > 0, cum_tp[np.clip(grid_counts - 1, 0, len(cum_tp) - 1)], 0)
    g_fp = np.where(grid_counts > 0, cum_fp[np.clip(grid_counts - 1, 0, len(cum_fp) - 1)], 0)
    g_fpr = g_fp / max(n_neg, 1)
    g_prec = np.where(g_tp + g_fp > 0, g_tp / np.maximum(g_tp + g_fp, 1), 0.0)
    g_rec = g_tp / max(n_pos, 1)
    g_f1 = np.where(g_prec + g_rec > 0, 2.0 * g_prec * g_rec / np.maximum(g_prec + g_rec, 1e-12), 0.0)
    sweep_df = pd.DataFrame(
        {
            "threshold": grid_th,
            "precision": g_prec,
            "recall": g_rec,
            "f1": g_f1,
            "fpr": g_fpr,
        }
    )

    return {
        "threshold": chosen["threshold"],
        "val_f1": chosen["f1"],
        "val_precision": chosen["precision"],
        "val_recall": chosen["recall"],
        "val_fpr": chosen["fpr"],
        "naive_05_metrics": naive_05,
        "sweep_df": sweep_df,
    }


def compute_soc_topk_metrics(
    df_meta: pd.DataFrame,
    probs: np.ndarray,
    daily_budget_frac: float = SOC_DAILY_BUDGET_FRAC,
) -> dict:
    """Compute proportional daily SOC Top-K alert metrics (default 0.5% active users/day ≈ 5/1,000)."""
    work = df_meta[["user_id", "date", "y", "scenario"]].copy()
    work["prob"] = np.asarray(probs, dtype=np.float64)
    work = work.sort_values(["date", "prob", "user_id"], ascending=[True, False, True], kind="mergesort")

    # Per calendar day: K_scaled = max(1, round(daily_budget_frac * active_users_on_day))
    day_sizes = work.groupby("date")["user_id"].transform("count")
    day_k = np.maximum(1, np.rint(daily_budget_frac * day_sizes.to_numpy(dtype=np.float64)).astype(np.int32))
    day_rank = work.groupby("date").cumcount().to_numpy(dtype=np.int32)
    work["in_topk"] = day_rank < day_k

    pos_rows = work[work["y"] == 1]
    n_pos_days = len(pos_rows)
    ud_recall = float(pos_rows["in_topk"].mean()) if n_pos_days > 0 else 0.0

    # Incident-level recall & detection delay (days from user's first malicious day to first Top-K hit)
    caught_users = 0
    total_mal_users = 0
    delays: list[float] = []
    for uid, grp in pos_rows.groupby("user_id"):
        total_mal_users += 1
        hits = grp[grp["in_topk"]]
        if not hits.empty:
            caught_users += 1
            first_mal = grp["date"].min()
            first_hit = hits["date"].min()
            delays.append(float((first_hit - first_mal).days))

    inc_recall = float(caught_users / max(total_mal_users, 1)) if total_mal_users > 0 else 0.0
    med_delay = float(np.median(delays)) if delays else float("nan")
    avg_k = float(pd.Series(day_k).groupby(work["date"].to_numpy()).first().mean()) if len(work) > 0 else 0.0

    return {
        "daily_budget_frac": float(daily_budget_frac),
        "avg_k_per_day": round(avg_k, 3),
        "user_day_recall_at_budget": ud_recall,
        "incident_recall_at_budget": inc_recall,
        "caught_malicious_users": int(caught_users),
        "total_malicious_users": int(total_mal_users),
        "median_detection_delay_days": med_delay,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    df_meta: pd.DataFrame | None = None,
) -> dict:
    """Compute threshold-free (PR-AUC, ROC-AUC) and threshold-dependent imbalance metrics."""
    y_true = np.asarray(y_true, dtype=np.int32)
    probs = np.asarray(probs, dtype=np.float64)
    preds = (probs >= threshold).astype(np.int32)

    has_both = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, probs)) if has_both else 0.0
    roc_auc = float(roc_auc_score(y_true, probs)) if has_both else 0.5

    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    f1_pos = float(f1_score(y_true, preds, zero_division=0))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, preds, average="weighted", zero_division=0))

    per_scenario: dict[str, dict] = {}
    soc_metrics: dict | None = None
    if df_meta is not None:
        if "scenario" in df_meta.columns:
            sc_arr = df_meta["scenario"].to_numpy()
            for sc in (1, 2, 3):
                mask = (sc_arr == sc) & (y_true == 1)
                cnt = int(mask.sum())
                caught = int((preds[mask] == 1).sum()) if cnt > 0 else 0
                per_scenario[f"scenario_{sc}"] = {
                    "support": cnt,
                    "caught": caught,
                    "recall": float(caught / cnt) if cnt > 0 else float("nan"),
                }
        if {"user_id", "date", "y", "scenario"}.issubset(df_meta.columns):
            soc_metrics = compute_soc_topk_metrics(df_meta, probs)

    return {
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": prec,
        "recall": rec,
        "f1_pos": f1_pos,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "fpr": fpr,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "per_scenario_recall": per_scenario,
        "soc_metrics": soc_metrics,
    }


def profile_inference_latency(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    n_repeats: int = 10,
) -> float:
    """Measure median inference latency in milliseconds per 1,000 samples."""
    n = len(X)
    if n == 0:
        return 0.0
    # Warm-up pass
    _ = predict_fn(X)
    timings_ms: list[float] = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        _ = predict_fn(X)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings_ms.append(elapsed_ms * (1000.0 / n))
    return float(np.median(timings_ms))


# ---------------------------------------------------------------------------
# Part D.2: Regime-Shift Stress-Tests, Part D.3: Forensic Error Analysis & Figures
# ---------------------------------------------------------------------------

OVERTIME_SURGE_COLS: tuple[str, ...] = (
    "after_hours_logon_count",
    "after_hours_email_count",
    "file_copy_count",
    "after_hours_file_count",
)


def apply_overtime_surge_raw(
    df: pd.DataFrame,
    train_benign_stds: dict[str, float],
    delta: float,
    rolling_eps: float = 1.0,
) -> pd.DataFrame:
    """Apply Day-1 unadapted overtime/remote-work surge in integer raw count space against fixed prior baselines."""
    out = df.copy()
    if delta <= 0.0:
        return out

    # Quantize to realistic non-negative integer event counts: round(delta * train_benign_std)
    d_after_logon = float(int(round(float(delta) * float(train_benign_stds.get("after_hours_logon_count", 1.0)))))
    d_after_email = float(int(round(float(delta) * float(train_benign_stds.get("after_hours_email_count", 1.0)))))
    d_file_copy = float(int(round(float(delta) * float(train_benign_stds.get("file_copy_count", 1.0)))))
    d_after_file = float(int(round(float(delta) * float(train_benign_stds.get("after_hours_file_count", 1.0)))))

    out["after_hours_logon_count"] = out["after_hours_logon_count"].astype(np.float64) + d_after_logon
    out["logon_count"] = out["logon_count"].astype(np.float64) + d_after_logon
    out["after_hours_email_count"] = out["after_hours_email_count"].astype(np.float64) + d_after_email
    out["email_sent_count"] = out["email_sent_count"].astype(np.float64) + d_after_email
    out["file_copy_count"] = out["file_copy_count"].astype(np.float64) + d_file_copy
    out["after_hours_file_count"] = out["after_hours_file_count"].astype(np.float64) + d_after_file

    # Recompute all derived cross-source ratios & interaction flags consistently
    if {"logon_count", "usb_connect_count", "file_copy_count", "email_sent_count", "after_hours_usb_count"}.issubset(
        out.columns
    ):
        total_events = (
            out["logon_count"] + out["usb_connect_count"] + out["file_copy_count"] + out["email_sent_count"]
        ).clip(lower=1.0)
        after_events = (
            out["after_hours_logon_count"]
            + out["after_hours_usb_count"]
            + out["after_hours_file_count"]
            + out["after_hours_email_count"]
        )
        out["after_hours_event_ratio"] = (after_events / total_events).clip(0.0, 1.0)
        out["usb_x_after_hours_flag"] = (
            (out["usb_connect_count"] > 0)
            & ((out["after_hours_logon_count"] > 0) | (out["after_hours_usb_count"] > 0))
        ).astype(np.float64)
        out["usb_x_file_x_after_hours_flag"] = (
            (out["usb_connect_count"] > 0)
            & (out["file_copy_count"] > 0)
            & (
                (out["after_hours_logon_count"] > 0)
                | (out["after_hours_usb_count"] > 0)
                | (out["after_hours_file_count"] > 0)
            )
        ).astype(np.float64)

    if {"external_email_ratio", "email_external_count", "email_sent_count"}.issubset(out.columns):
        out["external_email_ratio"] = np.where(
            out["email_sent_count"] > 0,
            (out["email_external_count"] / out["email_sent_count"].clip(lower=1.0)).clip(0.0, 1.0),
            0.0,
        )

    if "file_per_usb_ratio" in out.columns and "usb_connect_count" in out.columns:
        out["file_per_usb_ratio"] = np.where(
            out["usb_connect_count"] > 0,
            out["file_copy_count"] / out["usb_connect_count"].clip(lower=1.0),
            0.0,
        )

    # Recompute exact causal 14d z-deviations for shifted counters against frozen prior baselines
    for col in ("after_hours_logon_count", "logon_count", "file_copy_count", "email_sent_count"):
        z_col = f"z_14d_{col}"
        med_col = f"hist_med_14d_{col}"
        mad_col = f"hist_mad_14d_{col}"
        if {z_col, med_col, mad_col}.issubset(out.columns):
            med = out[med_col].to_numpy(dtype=np.float64)
            mad = out[mad_col].to_numpy(dtype=np.float64)
            vals = out[col].to_numpy(dtype=np.float64)
            valid = np.isfinite(med)
            denom = np.maximum(1.4826 * np.where(valid, mad, 0.0), rolling_eps)
            out[z_col] = np.where(valid, np.maximum(0.0, (vals - np.where(valid, med, 0.0)) / denom), 0.0)

    # Recompute exact causal 30d rolling ratios for shifted counters against frozen prior 30d means
    for col in ("file_copy_count", "after_hours_logon_count"):
        r_col = f"ratio_30d_{col}"
        mean_col = f"hist_mean_30d_{col}"
        if {r_col, mean_col}.issubset(out.columns):
            mean30 = out[mean_col].to_numpy(dtype=np.float64)
            vals = out[col].to_numpy(dtype=np.float64)
            valid = np.isfinite(mean30)
            out[r_col] = np.where(valid, vals / (np.where(valid, mean30, 0.0) + 1.0), 0.0)

    return out


def _prevalence_matched_bootstrap_pr_auc(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    n_pos_sample: int = 8,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Bootstrap PR-AUC matching natural Test split prevalence (sampling n_pos_sample positives per draw)."""
    rng = np.random.default_rng(seed)
    k = min(n_pos_sample, len(pos_scores))
    if k == 0 or len(neg_scores) == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    aps = np.empty(n_boot, dtype=np.float64)
    y_boot = np.concatenate([np.ones(k, dtype=np.int32), np.zeros(len(neg_scores), dtype=np.int32)])
    for i in range(n_boot):
        idx = rng.choice(len(pos_scores), size=k, replace=False)
        s_boot = np.concatenate([pos_scores[idx], neg_scores])
        aps[i] = average_precision_score(y_boot, s_boot)
    return {
        "mean": float(np.mean(aps)),
        "std": float(np.std(aps, ddof=1)),
        "ci95_low": float(np.quantile(aps, 0.025)),
        "ci95_high": float(np.quantile(aps, 0.975)),
    }


def run_zero_shot_sc3_stress_test(
    df: pd.DataFrame,
    sc3_clusters: dict[str, list[str]],
    best_lr_params: dict,
    best_lgb_params: dict,
    best_mlp_cfg: dict,
    seed: int = 42,
    max_fpr: float = MAX_FPR_CAP,
) -> dict:
    """Stress-Test 1: Exclude all 12 Scenario 3 accounts from Train/Val; evaluate Zero-Shot Scenario 3 detection."""
    import lightgbm as lgb
    import torch
    from sklearn.linear_model import LogisticRegression

    from insider_dlc.mlp import predict_calibrated_proba, train_single_mlp
    from insider_dlc.splits import LeakFreePreprocessor, create_leak_free_splits

    splits = create_leak_free_splits(df, sc3_clusters, seed=seed, exclude_sc3=True)
    prep = LeakFreePreprocessor().fit(splits.train_df)

    X_tr = prep.transform(splits.train_df)
    y_tr = splits.train_df["y"].to_numpy(dtype=np.int32)
    X_va = prep.transform(splits.val_df)
    y_va = splits.val_df["y"].to_numpy(dtype=np.int32)

    # Test benign rows vs. Scenario 3 positive rows (both natural-prevalence FBA0348 cluster & full 12-account cohort)
    benign_te_df = splits.test_df[splits.test_df["y"] == 0].reset_index(drop=True)
    sc3_pos_full_df = splits.sc3_holdout_df[splits.sc3_holdout_df["y"] == 1].reset_index(drop=True)
    # Smaller cluster (FBA0348 + 2 admins = 8 malicious days) matches primary Test split Scenario 3 count
    sorted_clusters = sorted(sc3_clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    nat_cluster_users = set(sorted_clusters[-1][1]) if sorted_clusters else set()
    sc3_pos_nat_df = sc3_pos_full_df[sc3_pos_full_df["user_id"].isin(nat_cluster_users)].reset_index(drop=True)

    X_benign_te = prep.transform(benign_te_df)
    X_sc3_full = prep.transform(sc3_pos_full_df)
    X_sc3_nat = prep.transform(sc3_pos_nat_df)

    # 1. Logistic Regression (retrained Scenario-3-free)
    lr = LogisticRegression(
        alpha=1.0 / float(best_lr_params["C"]),
        class_weight=best_lr_params["class_weight"],
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    lr.fit(X_tr, y_tr)
    lr_th = select_operating_threshold(y_va, lr.predict_proba(X_va)[:, 1], max_fpr=max_fpr)["threshold"]

    # 2. LightGBM (retrained Scenario-3-free)
    lgb_clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1000,
        learning_rate=float(best_lgb_params["learning_rate"]),
        max_depth=int(best_lgb_params["max_depth"]),
        num_leaves=int(best_lgb_params["num_leaves"]),
        min_child_samples=int(best_lgb_params["min_child_samples"]),
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=float(best_lgb_params["scale_pos_weight"]),
        random_state=seed,
        n_jobs=4,
        verbosity=-1,
        force_col_wise=True,
    )
    lgb_clf.fit(
        X_tr,
        y_tr,
        eval_X=X_va,
        eval_y=y_va,
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    lgb_th = select_operating_threshold(y_va, lgb_clf.predict_proba(X_va)[:, 1], max_fpr=max_fpr)["threshold"]

    # 3. PyTorch ResidualBehavioralMLP (retrained Scenario-3-free)
    mlp_run = train_single_mlp(
        X_tr,
        y_tr,
        X_va,
        y_va,
        use_periodic_embedding=bool(best_mlp_cfg.get("use_periodic_embedding", True)),
        n_frequencies=int(best_mlp_cfg.get("n_frequencies", 8)),
        loss_type=best_mlp_cfg["loss_type"],
        pos_weight=best_mlp_cfg["pos_weight"],
        focal_alpha=best_mlp_cfg["focal_alpha"],
        focal_gamma=best_mlp_cfg["focal_gamma"],
        lr=best_mlp_cfg["lr"],
        weight_decay=best_mlp_cfg["weight_decay"],
        dropout=best_mlp_cfg["dropout"],
        max_fpr=max_fpr,
        seed=seed,
    )
    dev = torch.device(mlp_run["device"])

    scorers = {
        "logreg": (lambda x: lr.predict_proba(x)[:, 1], lr_th),
        "lightgbm": (lambda x: lgb_clf.predict_proba(x)[:, 1], lgb_th),
        "mlp": (lambda x: predict_calibrated_proba(mlp_run["model"], mlp_run["calibrator"], x, dev), mlp_run["threshold"]),
    }

    results: dict[str, dict] = {}
    for name, (fn, th) in scorers.items():
        p_neg = fn(X_benign_te)
        p_full = fn(X_sc3_full)
        p_nat = fn(X_sc3_nat)

        y_full = np.concatenate([np.ones(len(p_full), dtype=np.int32), np.zeros(len(p_neg), dtype=np.int32)])
        s_full = np.concatenate([p_full, p_neg])
        y_nat = np.concatenate([np.ones(len(p_nat), dtype=np.int32), np.zeros(len(p_neg), dtype=np.int32)])
        s_nat = np.concatenate([p_nat, p_neg])

        # Breakdown: perpetrator days vs compromised-supervisor victim days inside full Sc3 cohort
        is_vic = sc3_pos_full_df["is_compromised_victim"].to_numpy(dtype=bool)
        perp_rec = float((p_full[~is_vic] >= th).mean()) if (~is_vic).any() else float("nan")
        vic_rec = float((p_full[is_vic] >= th).mean()) if is_vic.any() else float("nan")

        results[name] = {
            "val_locked_threshold": float(th),
            "natural_prevalence_view_8days": compute_classification_metrics(y_nat, s_nat, th),
            "full_cohort_view_40days": compute_classification_metrics(y_full, s_full, th),
            "full_cohort_perpetrator_recall": perp_rec,
            "full_cohort_compromised_victim_recall": vic_rec,
            "prevalence_matched_bootstrap_pr_auc": _prevalence_matched_bootstrap_pr_auc(
                p_full, p_neg, n_pos_sample=max(len(p_nat), 1), n_boot=1000, seed=seed
            ),
        }

    return {
        "n_benign_test_days": int(len(benign_te_df)),
        "n_sc3_natural_days": int(len(sc3_pos_nat_df)),
        "n_sc3_full_days": int(len(sc3_pos_full_df)),
        "excluded_sc3_accounts": int(splits.overlap_audit["sc3_holdout_users"]),
        "models": results,
    }


def run_temporal_and_overtime_surge_stress_test(
    splits,
    prep,
    models_predict_fns: dict[str, Callable[[np.ndarray], np.ndarray]],
    thresholds: dict[str, float],
    deltas: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0),
) -> dict:
    """Stress-Test 2: (2a) Temporal Early vs Late Test Drift & (2b) Sudden Overtime Surge Perturbation."""
    from insider_dlc.config import ACTIVE_MIDPOINT_DATE

    midpoint = pd.Timestamp(ACTIVE_MIDPOINT_DATE)
    te_df = splits.test_df
    early_mask = (te_df["date"] <= midpoint).to_numpy()
    late_mask = ~early_mask

    X_te = prep.transform(te_df)
    y_te = te_df["y"].to_numpy(dtype=np.int32)

    temporal_drift: dict[str, dict] = {
        "midpoint_date": ACTIVE_MIDPOINT_DATE,
        "early_rows": int(early_mask.sum()),
        "early_positives": int(y_te[early_mask].sum()),
        "late_rows": int(late_mask.sum()),
        "late_positives": int(y_te[late_mask].sum()),
        "models": {},
    }
    for name, fn in models_predict_fns.items():
        probs = fn(X_te)
        th = thresholds[name]
        temporal_drift["models"][name] = {
            "early": compute_classification_metrics(y_te[early_mask], probs[early_mask], th),
            "late": compute_classification_metrics(y_te[late_mask], probs[late_mask], th),
        }

    # Compute benign feature stds strictly on Train (benign rows only)
    tr_benign = splits.train_df[splits.train_df["y"] == 0]
    train_benign_stds = {col: float(tr_benign[col].std()) for col in OVERTIME_SURGE_COLS}

    surge_curves: dict[str, list[dict]] = {name: [] for name in models_predict_fns}
    for delta in deltas:
        shifted_te = apply_overtime_surge_raw(te_df, train_benign_stds, delta=float(delta))
        X_shifted = prep.transform(shifted_te)
        for name, fn in models_predict_fns.items():
            probs = fn(X_shifted)
            m = compute_classification_metrics(y_te, probs, thresholds[name])
            surge_curves[name].append(
                {
                    "delta": float(delta),
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1_pos": m["f1_pos"],
                    "fpr": m["fpr"],
                }
            )

    return {
        "temporal_drift": temporal_drift,
        "overtime_surge": {
            "deltas": [float(d) for d in deltas],
            "train_benign_stds": train_benign_stds,
            "models": surge_curves,
        },
    }


def _row_forensic_record(row: pd.Series, probs: dict[str, float], thresholds: dict[str, float]) -> dict:
    inspect_cols = [
        "logon_count",
        "after_hours_logon_count",
        "non_home_pc_logon_count",
        "unique_pcs_logon",
        "usb_connect_count",
        "after_hours_usb_count",
        "file_copy_count",
        "file_exe_count",
        "email_sent_count",
        "email_external_count",
        "email_total_attachments",
        "is_new_pc_for_user",
        "is_first_usb_ever",
        "z_14d_after_hours_logon_count",
        "z_14d_usb_connect_count",
        "z_14d_file_copy_count",
        "z_14d_email_external_count",
    ]
    feats = {c: round(float(row[c]), 3) for c in inspect_cols if c in row.index and pd.notna(row[c])}
    return {
        "user_id": str(row["user_id"]),
        "date": str(pd.Timestamp(row["date"]).date()),
        "y_true": int(row["y"]),
        "scenario": int(row["scenario"]),
        "is_compromised_victim": bool(row.get("is_compromised_victim", False)),
        "role": str(row.get("role", "Unknown")),
        "department": str(row.get("department", "Unknown")),
        "probabilities": {k: round(float(v), 6) for k, v in probs.items()},
        "predictions": {k: int(probs[k] >= thresholds[k]) for k in probs},
        "thresholds": {k: round(float(v), 6) for k, v in thresholds.items()},
        "features": feats,
    }


def extract_forensic_error_cases(
    test_df: pd.DataFrame,
    probs_dict: dict[str, np.ndarray],
    thresholds_dict: dict[str, float],
) -> dict:
    """Extract 4 concrete Test forensic cases: FN rare/stealthy, FP benign burst, MLP-vs-Tree disagreement, trajectory."""
    df = test_df.reset_index(drop=True)
    p_lr = np.asarray(probs_dict["logreg"], dtype=np.float64)
    p_lgb = np.asarray(probs_dict["lightgbm"], dtype=np.float64)
    p_mlp = np.asarray(probs_dict["mlp"], dtype=np.float64)

    pred_lr = (p_lr >= thresholds_dict["logreg"]).astype(int)
    pred_lgb = (p_lgb >= thresholds_dict["lightgbm"]).astype(int)
    pred_mlp = (p_mlp >= thresholds_dict["mlp"]).astype(int)

    y = df["y"].to_numpy(dtype=int)
    sc = df["scenario"].to_numpy(dtype=int)

    def _rec(idx: int) -> dict:
        return _row_forensic_record(
            df.iloc[idx],
            {"logreg": p_lr[idx], "lightgbm": p_lgb[idx], "mlp": p_mlp[idx]},
            thresholds_dict,
        )

    # Case 1: False Negative — prefer missed Scenario 3 (rare attack), else missed insider with lowest avg prob
    fn_all = np.flatnonzero((y == 1) & (pred_mlp == 0) & (pred_lgb == 0))
    fn_sc3 = np.flatnonzero((y == 1) & (sc == 3) & ((pred_mlp == 0) | (pred_lgb == 0)))
    if len(fn_sc3) > 0:
        fn_idx = int(fn_sc3[np.argmin(p_mlp[fn_sc3] + p_lgb[fn_sc3])])
    elif len(fn_all) > 0:
        fn_idx = int(fn_all[np.argmin(p_mlp[fn_all] + p_lgb[fn_all])])
    else:
        pos_idx = np.flatnonzero(y == 1)
        fn_idx = int(pos_idx[np.argmin(p_mlp[pos_idx])])

    # Case 2: False Positive — high-volume benign burst (prefer ITAdmin or high-activity FP across models)
    fp_both = np.flatnonzero((y == 0) & ((pred_mlp == 1) | (pred_lgb == 1)))
    is_admin = df["role"].astype(str).str.lower().str.contains("admin").to_numpy() if "role" in df.columns else np.zeros(len(df), dtype=bool)
    fp_admin = fp_both[is_admin[fp_both]] if len(fp_both) else np.array([], dtype=int)
    if len(fp_admin) > 0:
        fp_idx = int(fp_admin[np.argmax(p_mlp[fp_admin] + p_lgb[fp_admin])])
    elif len(fp_both) > 0:
        fp_idx = int(fp_both[np.argmax(p_mlp[fp_both] + p_lgb[fp_both])])
    else:
        neg_idx = np.flatnonzero(y == 0)
        fp_idx = int(neg_idx[np.argmax(p_mlp[neg_idx])])

    # Case 3: MLP vs LightGBM disagreement — prefer true positive caught by one and missed by the other
    dis_pos = np.flatnonzero((y == 1) & (pred_mlp != pred_lgb))
    dis_all = np.flatnonzero(pred_mlp != pred_lgb)
    if len(dis_pos) > 0:
        dis_idx = int(dis_pos[np.argmax(np.abs(p_mlp[dis_pos] - p_lgb[dis_pos]))])
    elif len(dis_all) > 0:
        dis_idx = int(dis_all[np.argmax(np.abs(p_mlp[dis_all] - p_lgb[dis_all]))])
    else:
        dis_idx = int(np.argmax(np.abs(p_mlp - p_lgb)))

    # Also capture the reverse disagreement direction if available (both MLP-wins and Tree-wins)
    mlp_wins_pos = np.flatnonzero((y == 1) & (pred_mlp == 1) & (pred_lgb == 0))
    lgb_wins_pos = np.flatnonzero((y == 1) & (pred_mlp == 0) & (pred_lgb == 1))
    disagreement_summary = {
        "total_test_disagreements": int(len(dis_all)),
        "positive_disagreements": int(len(dis_pos)),
        "mlp_catches_lgb_misses_on_insiders": int(len(mlp_wins_pos)),
        "lgb_catches_mlp_misses_on_insiders": int(len(lgb_wins_pos)),
        "mlp_fp_lgb_tn": int(np.sum((y == 0) & (pred_mlp == 1) & (pred_lgb == 0))),
        "lgb_fp_mlp_tn": int(np.sum((y == 0) & (pred_mlp == 0) & (pred_lgb == 1))),
    }

    # Case 4: Multi-day Test insider risk trajectory (pick insider with richest multi-day window)
    pos_df = df[df["y"] == 1]
    counts_by_u = pos_df.groupby("user_id").size().sort_values(ascending=False)
    traj_user = str(counts_by_u.index[0])
    u_df = df[df["user_id"] == traj_user].copy()
    u_df["p_logreg"] = p_lr[u_df.index]
    u_df["p_lightgbm"] = p_lgb[u_df.index]
    u_df["p_mlp"] = p_mlp[u_df.index]
    u_df = u_df.sort_values("date")

    first_mal = u_df.loc[u_df["y"] == 1, "date"].min()
    last_mal = u_df.loc[u_df["y"] == 1, "date"].max()
    win = u_df[(u_df["date"] >= first_mal - pd.Timedelta(days=10)) & (u_df["date"] <= last_mal + pd.Timedelta(days=5))]

    timeline = [
        {
            "date": str(pd.Timestamp(r["date"]).date()),
            "y": int(r["y"]),
            "scenario": int(r["scenario"]),
            "p_logreg": round(float(r["p_logreg"]), 5),
            "p_lightgbm": round(float(r["p_lightgbm"]), 5),
            "p_mlp": round(float(r["p_mlp"]), 5),
            "usb_connect_count": float(r["usb_connect_count"]) if "usb_connect_count" in r.index else 0.0,
            "after_hours_logon_count": float(r["after_hours_logon_count"]) if "after_hours_logon_count" in r.index else 0.0,
        }
        for _, r in win.iterrows()
    ]

    out = {
        "false_negative": _rec(fn_idx),
        "false_positive": _rec(fp_idx),
        "mlp_vs_tree_disagreement": _rec(dis_idx),
        "disagreement_summary": disagreement_summary,
        "insider_trajectory": {
            "user_id": traj_user,
            "role": str(u_df["role"].iloc[0]) if "role" in u_df.columns else "Unknown",
            "scenario": int(pos_df.loc[pos_df["user_id"] == traj_user, "scenario"].mode().iloc[0]),
            "n_malicious_days": int((u_df["y"] == 1).sum()),
            "first_malicious_date": str(pd.Timestamp(first_mal).date()),
            "last_malicious_date": str(pd.Timestamp(last_mal).date()),
            "thresholds": {k: round(float(v), 6) for k, v in thresholds_dict.items()},
            "timeline": timeline,
        },
    }
    if len(mlp_wins_pos) > 0:
        out["mlp_catches_tree_misses_example"] = _rec(int(mlp_wins_pos[np.argmax(p_mlp[mlp_wins_pos] - p_lgb[mlp_wins_pos])]))
    if len(lgb_wins_pos) > 0:
        out["tree_catches_mlp_misses_example"] = _rec(int(lgb_wins_pos[np.argmax(p_lgb[lgb_wins_pos] - p_mlp[lgb_wins_pos])]))
    return out


def generate_all_figures(artifacts: dict, figures_dir) -> list:
    """Render all 8 publication-quality figures for Parts A-D and return saved paths."""
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)

    PALETTE = {"LogReg": "#5B7C99", "LightGBM": "#E07A5F", "MLP": "#2A9D8F"}
    saved: list[Path] = []

    df: pd.DataFrame = artifacts["df"]
    eda_audit: dict = artifacts["eda_audit"]
    shift_audit: dict = artifacts["shift_audit"]
    lr_res: dict = artifacts["lr_res"]
    lgb_res: dict = artifacts["lgb_res"]
    mlp_res: dict = artifacts["mlp_res"]
    rep_run: dict = mlp_res["representative_run"]
    zs_sc3: dict = artifacts["zs_sc3"]
    temp_surge: dict = artifacts["temporal_and_surge"]
    error_cases: dict = artifacts["error_cases"]
    splits = artifacts["splits"]

    # --- Figure 1: EDA Timeline & Scenario Observability ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    tmp = df[df["y"] == 1].copy()
    tmp["ym"] = tmp["date"].dt.to_period("M").astype(str)
    all_months = sorted(df["date"].dt.to_period("M").astype(str).unique())
    piv = tmp.pivot_table(index="ym", columns="scenario", values="y", aggfunc="count", fill_value=0).reindex(
        all_months, fill_value=0
    )
    bottom = np.zeros(len(all_months))
    sc_colors = {1: "#264653", 2: "#2A9D8F", 3: "#E76F51"}
    sc_labels = {1: "Scenario 1 (After-Hours USB)", 2: "Scenario 2 (Job Search + USB)", 3: "Scenario 3 (Admin Sabotage)"}
    for sc in (1, 2, 3):
        vals = piv[sc].to_numpy() if sc in piv.columns else np.zeros(len(all_months))
        axes[0].bar(all_months, vals, bottom=bottom, label=sc_labels[sc], color=sc_colors[sc])
        bottom += vals
    axes[0].set_title("Monthly Observable Insider User-Days (CERT r4.2)")
    axes[0].set_ylabel("Malicious User-Days")
    axes[0].tick_params(axis="x", rotation=55, labelsize=8)
    axes[0].legend(fontsize=8)
    axes[0].axvspan(-0.5, 4.5, color="#CCCCCC", alpha=0.25)
    axes[0].text(2.0, max(bottom.max() * 0.85, 5), "Zero-incident\nwarm-up", ha="center", fontsize=8, color="#555555")

    obs = eda_audit["observability"]
    sc_names = ["Scenario 1\n(30 users)", "Scenario 2\n(30 users)", "Scenario 3\n(10+2 users)"]
    obs_vals = [obs[f"scenario_{i}"]["observable_user_days"] for i in (1, 2, 3)]
    http_vals = [obs[f"scenario_{i}"]["http_only_user_days"] for i in (1, 2, 3)]
    x_pos = np.arange(3)
    axes[1].bar(x_pos, obs_vals, label="Observable (Logon/USB/File/Email)", color="#2A9D8F")
    axes[1].bar(x_pos, http_vals, bottom=obs_vals, label="HTTP-Only (Excluded for Privacy)", color="#E9C46A")
    for idx in range(3):
        tot = obs_vals[idx] + http_vals[idx]
        axes[1].text(idx, tot + 18, f"{obs_vals[idx]}/{tot}\n({100*obs_vals[idx]/max(tot,1):.0f}%)", ha="center", fontsize=9)
    axes[1].set_ylim(0, max(o + h for o, h in zip(obs_vals, http_vals)) * 1.18)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(sc_names)
    axes[1].set_ylabel("Official Malicious User-Days")
    axes[1].set_title("Ground-Truth Observability Audit (Metadata-Only Scope)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p1 = out_dir / "01_eda_timeline_and_classes.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # --- Figure 2: Split Distribution & Top Feature KS/PSI Shift ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ss = shift_audit["split_summary"]
    sp_names = ["Train (70%)", "Val (15%)", "Test (15%)"]
    sp_keys = ["train", "val", "test"]
    bottom = np.zeros(3)
    for sc in (1, 2, 3):
        vals = np.array([ss[k][f"scenario_{sc}_days"] for k in sp_keys])
        axes[0].bar(sp_names, vals, bottom=bottom, label=f"Scenario {sc}", color=sc_colors[sc])
        bottom += vals
    for i, k in enumerate(sp_keys):
        axes[0].text(i, bottom[i] + 8, f"{ss[k]['positives_observable']} pos\n({ss[k]['positive_rate_pct']:.3f}%)", ha="center", fontsize=9)
    axes[0].set_ylim(0, bottom.max() * 1.18)
    axes[0].set_title("Incident-Atomic User-Disjoint Split: Class & Scenario Shift")
    axes[0].set_ylabel("Observable Malicious User-Days")
    axes[0].legend(fontsize=8)

    top_ks = shift_audit["top_10_shift_train_vs_test"][::-1]
    feat_lbls = [d["feature"] for d in top_ks]
    ks_vals = [d["ks"] for d in top_ks]
    psi_vals = [d["psi"] for d in top_ks]
    y_pos = np.arange(len(feat_lbls))
    axes[1].barh(y_pos - 0.18, ks_vals, height=0.35, label="KS Statistic (Train vs Test)", color="#457B9D")
    axes[1].barh(y_pos + 0.18, psi_vals, height=0.35, label="PSI (Train vs Test)", color="#E07A5F")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(feat_lbls, fontsize=8)
    axes[1].set_xlabel("Distribution Shift Magnitude")
    axes[1].set_title("Top-10 Feature Shift: Train vs Held-Out Test Users")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p2 = out_dir / "02_split_shift_and_ks.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # --- Figure 3: PyTorch MLP 3-Seed Learning Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    seed_colors = ["#264653", "#2A9D8F", "#E76F51"]
    for idx, run in enumerate(mlp_res["seed_runs"]):
        c = seed_colors[idx % len(seed_colors)]
        ep = run["history"]["epoch"]
        axes[0].plot(ep, run["history"]["train_loss"], linestyle="--", alpha=0.65, color=c, label=f"Seed {run['seed']} Train")
        axes[0].plot(ep, run["history"]["val_loss"], linewidth=2.0, color=c, label=f"Seed {run['seed']} Val")
        axes[1].plot(ep, run["history"]["val_pr_auc"], linewidth=2.0, color=c, label=f"Seed {run['seed']} (best={run['best_val_pr_auc']:.3f} @ ep {run['best_epoch']})")
        axes[1].scatter([run["best_epoch"]], [run["best_val_pr_auc"]], color=c, s=55, zorder=5)
    axes[0].set_title("ResidualBehavioralMLP Loss Curves (3 Seeds)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=7.5, ncol=2)
    axes[1].set_title("Validation PR-AUC & Early Stopping Checkpoints")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation PR-AUC")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p3 = out_dir / "03_mlp_learning_curves.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # --- Figure 4: Calibration Reliability Diagram + Val Threshold Sweep vs Naive 0.5 ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    cal_b = rep_run["calibration_val_before"]
    cal_a = rep_run["calibration_val_after"]
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    b_conf, b_acc = np.array(cal_b["bin_conf"]), np.array(cal_b["bin_acc"])
    a_conf, a_acc = np.array(cal_a["bin_conf"]), np.array(cal_a["bin_acc"])
    mb, ma = np.isfinite(b_conf), np.isfinite(a_conf)
    axes[0].plot(b_conf[mb], b_acc[mb], "o-", color="#E07A5F", label=f"Raw Logits (ECE={cal_b['ece']:.4f}, Brier={cal_b['brier']:.4f})")
    axes[0].plot(a_conf[ma], a_acc[ma], "s-", color="#2A9D8F", label=f"Calibrated (ECE={cal_a['ece']:.4f}, Brier={cal_a['brier']:.4f})")
    axes[0].set_title("Validation Reliability Diagram (Post-Hoc Logit Calibration)")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Empirical Positive Rate")
    axes[0].legend(fontsize=8)

    sw = rep_run["threshold_info"]["sweep_df"]
    th_star = rep_run["threshold"]
    axes[1].plot(sw["threshold"], sw["precision"], label="Precision", color="#457B9D", lw=1.8)
    axes[1].plot(sw["threshold"], sw["recall"], label="Recall", color="#2A9D8F", lw=1.8)
    axes[1].plot(sw["threshold"], sw["f1"], label="F1 (Positive)", color="#264653", lw=2.2)
    axes[1].plot(sw["threshold"], sw["fpr"] * 10.0, label="FPR × 10 (cap 1% → 0.10)", color="#E76F51", linestyle="--", lw=1.6)
    axes[1].axvline(th_star, color="#2A9D8F", linestyle=":", lw=2.0, label=f"Locked τ*={th_star:.3f} (FPR={rep_run['threshold_info']['val_fpr']*100:.2f}%)")
    axes[1].axvline(0.5, color="#888888", linestyle="-.", lw=1.5, label=f"Naive 0.50 (F1={rep_run['threshold_info']['naive_05_metrics']['f1']:.3f})")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_title("Validation Threshold Sweep (MLP Calibrated Probabilities)")
    axes[1].set_xlabel("Operating Threshold τ")
    axes[1].set_ylabel("Metric Value")
    axes[1].legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    p4 = out_dir / "04_calibration_and_threshold_sweep.png"
    fig.savefig(p4, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # --- Figure 5: Held-Out Test PR Curves & Multi-Metric Benchmark ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    y_test = splits.test_df["y"].to_numpy(dtype=np.int32)
    for lbl, probs, col in (
        (f"LogReg (PR-AUC={artifacts['lr_test_metrics']['pr_auc']:.3f})", artifacts["lr_test_probs"], PALETTE["LogReg"]),
        (f"LightGBM (PR-AUC={artifacts['lgb_test_metrics']['pr_auc']:.3f})", artifacts["lgb_test_probs"], PALETTE["LightGBM"]),
    ):
        pr, rc, _ = precision_recall_curve(y_test, probs)
        axes[0].plot(rc, pr, label=lbl, color=col, lw=2.0)
    for idx, run in enumerate(mlp_res["seed_runs"]):
        pr, rc, _ = precision_recall_curve(y_test, run["test_probs_cal"])
        lbl = f"PyTorch MLP (3-seed mean={mlp_res['summary_mean_std']['pr_auc']['mean']:.3f}±{mlp_res['summary_mean_std']['pr_auc']['std']:.3f})" if idx == mlp_res["representative_seed_idx"] else None
        axes[0].plot(rc, pr, color=PALETTE["MLP"], lw=2.3 if lbl else 1.1, alpha=0.95 if lbl else 0.45, label=lbl)
    axes[0].axhline(y_test.mean(), color="#888888", linestyle=":", label=f"No-Skill Baseline ({y_test.mean():.4f})")
    axes[0].set_title("Held-Out Test Precision–Recall Curves")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(fontsize=8)

    cats = ["PR-AUC", "F1 (Pos)", "Recall", "Macro F1", "SOC Inc.\nRecall@0.5%"]
    lr_m, lgb_m = artifacts["lr_test_metrics"], artifacts["lgb_test_metrics"]
    ms = mlp_res["summary_mean_std"]
    lr_v = [lr_m["pr_auc"], lr_m["f1_pos"], lr_m["recall"], lr_m["macro_f1"], lr_m["soc_metrics"]["incident_recall_at_budget"]]
    lgb_v = [lgb_m["pr_auc"], lgb_m["f1_pos"], lgb_m["recall"], lgb_m["macro_f1"], lgb_m["soc_metrics"]["incident_recall_at_budget"]]
    mlp_v = [ms["pr_auc"]["mean"], ms["f1_pos"]["mean"], ms["recall"]["mean"], ms["macro_f1"]["mean"], ms["soc_incident_recall"]["mean"]]
    mlp_err = [ms["pr_auc"]["std"], ms["f1_pos"]["std"], ms["recall"]["std"], ms["macro_f1"]["std"], ms["soc_incident_recall"]["std"]]
    x = np.arange(len(cats))
    w = 0.25
    axes[1].bar(x - w, lr_v, width=w, label="Logistic Regression", color=PALETTE["LogReg"])
    axes[1].bar(x, lgb_v, width=w, label="LightGBM", color=PALETTE["LightGBM"])
    axes[1].bar(x + w, mlp_v, width=w, yerr=mlp_err, capsize=3, label="PyTorch MLP (3-seed)", color=PALETTE["MLP"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cats, fontsize=9)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Held-Out Test Benchmark Comparison")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p5 = out_dir / "05_test_pr_curves_and_benchmark.png"
    fig.savefig(p5, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # --- Figure 6: Regime-Shift Stress-Tests (Zero-Shot Sc3 + Overtime Surge) ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    m_keys = [("logreg", "LogReg", PALETTE["LogReg"]), ("lightgbm", "LightGBM", PALETTE["LightGBM"]), ("mlp", "PyTorch MLP", PALETTE["MLP"])]
    # Panel A: Zero-Shot Scenario 3 (Prevalence-matched PR-AUC & Recall)
    x_zs = np.arange(3)
    zs_pr = [zs_sc3["models"][k]["prevalence_matched_bootstrap_pr_auc"]["mean"] for k, _, _ in m_keys]
    zs_pr_sd = [zs_sc3["models"][k]["prevalence_matched_bootstrap_pr_auc"]["std"] for k, _, _ in m_keys]
    zs_rec = [zs_sc3["models"][k]["full_cohort_view_40days"]["recall"] for k, _, _ in m_keys]
    axes[0].bar(x_zs - 0.18, zs_pr, width=0.34, yerr=zs_pr_sd, capsize=3, label="Matched PR-AUC", color="#457B9D")
    axes[0].bar(x_zs + 0.18, zs_rec, width=0.34, label="Recall (40 Sc3 days)", color="#E76F51")
    axes[0].set_xticks(x_zs)
    axes[0].set_xticklabels([lbl for _, lbl, _ in m_keys])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Stress-Test 1: Zero-Shot Unseen Scenario 3")
    axes[0].legend(fontsize=8)

    # Panel B & C: Overtime Surge PR-AUC & FPR degradation
    surge_models = temp_surge["overtime_surge"]["models"]
    for k, lbl, col in m_keys:
        ds = [pt["delta"] for pt in surge_models[k]]
        prs = [pt["pr_auc"] for pt in surge_models[k]]
        fprs = [pt["fpr"] * 100.0 for pt in surge_models[k]]
        axes[1].plot(ds, prs, "o-", label=lbl, color=col, lw=2.0)
        axes[2].plot(ds, fprs, "s-", label=lbl, color=col, lw=2.0)
    axes[1].set_title("Stress-Test 2b: Overtime Surge — PR-AUC")
    axes[1].set_xlabel("Surge Severity δ (Train Benign σ)")
    axes[1].set_ylabel("Test PR-AUC")
    axes[1].legend(fontsize=8)
    axes[2].set_title("Stress-Test 2b: Overtime Surge — FPR Inflation")
    axes[2].set_xlabel("Surge Severity δ (Train Benign σ)")
    axes[2].set_ylabel("Test False Positive Rate (%)")
    axes[2].axhline(1.0, color="#888888", linestyle="--", label="1.0% SOC Cap")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    p6 = out_dir / "06_regime_shift_stress_tests.png"
    fig.savefig(p6, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6)

    # --- Figure 7: Side-by-Side Test Confusion Matrices ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    cm_specs = [
        ("Logistic Regression", artifacts["lr_test_metrics"]["confusion_matrix"]),
        ("LightGBM", artifacts["lgb_test_metrics"]["confusion_matrix"]),
        (f"PyTorch MLP (Seed {rep_run['seed']})", rep_run["test_metrics"]["confusion_matrix"]),
    ]
    for ax, (title, cm) in zip(axes, cm_specs):
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=np.int64)
        row_pct = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1) * 100.0
        annots = np.array([[f"{mat[r, c]:,}\n({row_pct[r, c]:.2f}%)" for c in range(2)] for r in range(2)])
        sns.heatmap(row_pct, annot=annots, fmt="", cmap="Blues", cbar=False, ax=ax, vmin=0, vmax=100)
        ax.set_xticklabels(["Pred BENIGN", "Pred INSIDER"])
        ax.set_yticklabels(["True BENIGN", "True INSIDER"], rotation=0)
        ax.set_title(title)
    fig.tight_layout()
    p7 = out_dir / "07_confusion_matrices.png"
    fig.savefig(p7, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p7)

    # --- Figure 8: Multi-Day Insider Risk Trajectory ---
    traj = error_cases["insider_trajectory"]
    tdf = pd.DataFrame(traj["timeline"])
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    xs = np.arange(len(tdf))
    ax.plot(xs, tdf["p_logreg"], "o--", label=f"LogReg (τ={traj['thresholds']['logreg']:.3f})", color=PALETTE["LogReg"], alpha=0.8)
    ax.plot(xs, tdf["p_lightgbm"], "s-", label=f"LightGBM (τ={traj['thresholds']['lightgbm']:.3f})", color=PALETTE["LightGBM"], lw=1.9)
    ax.plot(xs, tdf["p_mlp"], "^-", label=f"PyTorch MLP (τ={traj['thresholds']['mlp']:.3f})", color=PALETTE["MLP"], lw=2.2)
    ax.axhline(traj["thresholds"]["mlp"], color=PALETTE["MLP"], linestyle=":", alpha=0.7)
    ax.axhline(traj["thresholds"]["lightgbm"], color=PALETTE["LightGBM"], linestyle=":", alpha=0.7)
    for i, yv in enumerate(tdf["y"]):
        if yv == 1:
            ax.axvspan(i - 0.4, i + 0.4, color="#E76F51", alpha=0.18)
    ax.set_xticks(xs[:: max(1, len(xs) // 12)])
    ax.set_xticklabels(tdf["date"].iloc[:: max(1, len(xs) // 12)], rotation=40, ha="right", fontsize=8)
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Predicted Risk Probability")
    ax.set_title(
        f"Held-Out Test Insider Trajectory: {traj['user_id']} ({traj['role']}, Scenario {traj['scenario']}) — Shaded = Ground-Truth Malicious Days"
    )
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    p8 = out_dir / "08_insider_risk_trajectory.png"
    fig.savefig(p8, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p8)

    return saved
