import numpy as np
import pandas as pd
from insider_dlc.baselines import tune_lightgbm, tune_logistic_regression
from insider_dlc.evaluation import (
    compute_classification_metrics,
    compute_soc_topk_metrics,
    profile_inference_latency,
    select_operating_threshold,
)


def test_threshold_calibration_respects_fpr_cap_and_handles_flat_scores():
    rng = np.random.default_rng(0)
    y = np.zeros(5000, dtype=int)
    y[:10] = 1  # 0.2% prevalence
    probs = np.concatenate([rng.uniform(0.15, 0.45, 10), rng.uniform(0.0, 0.12, 4990)])
    res = select_operating_threshold(y, probs, max_fpr=0.01)
    assert res["val_fpr"] <= 0.01
    assert res["val_recall"] > res["naive_05_metrics"]["recall"]  # naive 0.5 catches 0
    flat = select_operating_threshold(y, np.full_like(probs, 0.1), max_fpr=0.01)
    assert np.isfinite(flat["threshold"]) and flat["val_fpr"] <= 0.01


def test_soc_topk_scales_proportionally_including_sparse_weekend():
    meta = pd.DataFrame(
        [
            *[
                {"user_id": f"U{i}", "date": pd.Timestamp("2010-08-02"), "y": int(i == 0), "scenario": int(i == 0)}
                for i in range(200)
            ],
            *[
                {"user_id": f"U{i}", "date": pd.Timestamp("2010-08-07"), "y": int(i == 0), "scenario": int(i == 0)}
                for i in range(20)
            ],
        ]
    )
    probs = np.where(meta["user_id"] == "U0", 0.99, 0.01)
    soc = compute_soc_topk_metrics(meta, probs, daily_budget_frac=0.005)
    assert soc["user_day_recall_at_budget"] == 1.0
    assert soc["incident_recall_at_budget"] == 1.0
    assert soc["median_detection_delay_days"] == 0.0
    assert soc["avg_k_per_day"] == 1.0


def test_classical_baselines_tune_and_profile_cleanly():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(600, 10)).astype(np.float32)
    y_tr = np.zeros(600, dtype=int)
    y_tr[:15] = 1
    X_tr[:15, 0] += 3.5

    X_va = rng.normal(size=(300, 10)).astype(np.float32)
    y_va = np.zeros(300, dtype=int)
    y_va[:8] = 1
    X_va[:8, 0] += 3.5

    lr_res = tune_logistic_regression(X_tr, y_tr, X_va, y_va, c_grid=(0.1, 1.0))
    lgb_res = tune_lightgbm(
        X_tr,
        y_tr,
        X_va,
        y_va,
        grid_override=[
            {"max_depth": 4, "min_child_samples": 20, "learning_rate": 0.08, "scale_pos_weight": 5.0}
        ],
    )
    for res in (lr_res, lgb_res):
        p_va = res["model"].predict_proba(X_va)[:, 1]
        metrics = compute_classification_metrics(y_va, p_va, res["threshold"])
        assert metrics["pr_auc"] > 0.7
        lat = profile_inference_latency(lambda x: res["model"].predict_proba(x)[:, 1], X_va, n_repeats=3)
        assert lat > 0.0 and np.isfinite(lat)
