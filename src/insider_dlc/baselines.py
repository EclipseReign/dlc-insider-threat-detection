"""Classical baselines: Validation-tuned Logistic Regression and LightGBM with timing/latency."""

from __future__ import annotations

import math
import time

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from insider_dlc.config import MAX_FPR_CAP, SPLIT_SEED
from insider_dlc.evaluation import select_operating_threshold


def tune_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    c_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0),
    class_weight_grid: tuple[str | None, ...] = ("balanced", None),
    max_fpr: float = MAX_FPR_CAP,
    seed: int = SPLIT_SEED,
) -> dict:
    """Tune Logistic Regression on Validation PR-AUC and lock Validation operating threshold."""
    tuning_records: list[dict] = []
    best_ap = -1.0
    best_model = None
    best_params: dict = {}
    best_train_time = 0.0
    best_val_probs = None

    for c_val in c_grid:
        for cw in class_weight_grid:
            clf = LogisticRegression(
                alpha=1.0 / float(c_val),
                class_weight=cw,
                solver="lbfgs",
                max_iter=1000,
                random_state=seed,
            )
            t0 = time.perf_counter()
            clf.fit(X_train, y_train)
            fit_s = time.perf_counter() - t0
            val_probs = clf.predict_proba(X_val)[:, 1]
            val_ap = float(average_precision_score(y_val, val_probs))
            tuning_records.append(
                {
                    "C": float(c_val),
                    "class_weight": str(cw),
                    "val_pr_auc": val_ap,
                    "fit_time_s": round(fit_s, 4),
                }
            )
            if val_ap > best_ap:
                best_ap = val_ap
                best_model = clf
                best_params = {"C": float(c_val), "class_weight": cw}
                best_train_time = fit_s
                best_val_probs = val_probs

    th_info = select_operating_threshold(y_val, best_val_probs, max_fpr=max_fpr)
    return {
        "model": best_model,
        "best_params": best_params,
        "val_pr_auc": best_ap,
        "train_time_s": float(best_train_time),
        "threshold": th_info["threshold"],
        "threshold_info": th_info,
        "val_probs": best_val_probs,
        "tuning_records": tuning_records,
    }


def tune_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    max_fpr: float = MAX_FPR_CAP,
    seed: int = SPLIT_SEED,
    n_jobs: int = 4,
    grid_override: list[dict] | None = None,
) -> dict:
    """Tune LightGBM on Validation PR-AUC with early stopping on Validation and locked threshold."""
    n_pos = max(int(np.sum(y_train == 1)), 1)
    n_neg = max(int(np.sum(y_train == 0)), 1)
    neg_pos_ratio = n_neg / n_pos
    sqrt_ratio = math.sqrt(neg_pos_ratio)

    if grid_override is not None:
        grid = list(grid_override)
    else:
        # Structured 13-config grid covering all depths (4,6,8), leaf mins (20,50,100), lr (0.03,0.08), and weight regimes
        grid = [
            {"max_depth": 4, "min_child_samples": 20, "learning_rate": 0.03, "scale_pos_weight": 1.0},
            {"max_depth": 4, "min_child_samples": 50, "learning_rate": 0.03, "scale_pos_weight": 1.0},
            {"max_depth": 4, "min_child_samples": 100, "learning_rate": 0.03, "scale_pos_weight": 1.0},
            {"max_depth": 4, "min_child_samples": 50, "learning_rate": 0.03, "scale_pos_weight": round(sqrt_ratio, 2)},
            {"max_depth": 6, "min_child_samples": 20, "learning_rate": 0.03, "scale_pos_weight": 1.0},
            {"max_depth": 6, "min_child_samples": 50, "learning_rate": 0.03, "scale_pos_weight": 1.0},
            {"max_depth": 6, "min_child_samples": 100, "learning_rate": 0.03, "scale_pos_weight": 1.0},
            {"max_depth": 6, "min_child_samples": 50, "learning_rate": 0.08, "scale_pos_weight": 1.0},
            {"max_depth": 6, "min_child_samples": 50, "learning_rate": 0.03, "scale_pos_weight": round(sqrt_ratio, 2)},
            {"max_depth": 6, "min_child_samples": 50, "learning_rate": 0.05, "scale_pos_weight": round(neg_pos_ratio, 2)},
            {"max_depth": 8, "min_child_samples": 50, "learning_rate": 0.03, "scale_pos_weight": 1.0},
            {"max_depth": 8, "min_child_samples": 100, "learning_rate": 0.03, "scale_pos_weight": 1.0},
            {"max_depth": 8, "min_child_samples": 50, "learning_rate": 0.08, "scale_pos_weight": round(sqrt_ratio, 2)},
        ]

    tuning_records: list[dict] = []
    best_ap = -1.0
    best_model = None
    best_params: dict = {}
    best_train_time = 0.0
    best_val_probs = None

    for cfg in grid:
        num_leaves = min(63, max(15, 2 ** int(cfg["max_depth"]) - 1))
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=1000,
            learning_rate=float(cfg["learning_rate"]),
            max_depth=int(cfg["max_depth"]),
            num_leaves=num_leaves,
            min_child_samples=int(cfg["min_child_samples"]),
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=float(cfg["scale_pos_weight"]),
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=-1,
            force_col_wise=True,
        )
        t0 = time.perf_counter()
        clf.fit(
            X_train,
            y_train,
            eval_X=X_val,
            eval_y=y_val,
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        fit_s = time.perf_counter() - t0
        val_probs = clf.predict_proba(X_val)[:, 1]
        val_ap = float(average_precision_score(y_val, val_probs))
        tuning_records.append(
            {
                **cfg,
                "best_iteration": int(clf.best_iteration_ or clf.n_estimators),
                "val_pr_auc": val_ap,
                "fit_time_s": round(fit_s, 4),
            }
        )
        if val_ap > best_ap:
            best_ap = val_ap
            best_model = clf
            best_params = {**cfg, "num_leaves": num_leaves, "best_iteration": int(clf.best_iteration_ or clf.n_estimators)}
            best_train_time = fit_s
            best_val_probs = val_probs

    th_info = select_operating_threshold(y_val, best_val_probs, max_fpr=max_fpr)
    return {
        "model": best_model,
        "best_params": best_params,
        "val_pr_auc": best_ap,
        "train_time_s": float(best_train_time),
        "threshold": th_info["threshold"],
        "threshold_info": th_info,
        "val_probs": best_val_probs,
        "tuning_records": tuning_records,
    }
