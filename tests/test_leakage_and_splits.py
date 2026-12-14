import numpy as np
import pandas as pd
from insider_dlc import config
from insider_dlc.splits import (
    LeakFreePreprocessor,
    audit_split_shift,
    build_leakage_audit_table,
    create_leak_free_splits,
)


def _make_synthetic_dataset():
    rng = np.random.default_rng(7)
    rows = []
    sc3_clusters = {
        "FAW0032": ["FAW0032"] + [f"SC3A_{i}" for i in range(8)],
        "FBA0348": ["FBA0348"] + [f"SC3B_{i}" for i in range(2)],
    }
    users = [(f"B_{i}", 0, "2010-08-01") for i in range(100)]
    users += [(f"S1E_{i}", 1, "2010-08-15") for i in range(10)] + [(f"S1L_{i}", 1, "2010-12-15") for i in range(10)]
    users += [(f"S2E_{i}", 2, "2010-08-20") for i in range(10)] + [(f"S2L_{i}", 2, "2010-12-20") for i in range(10)]
    for sup, members in sc3_clusters.items():
        for m in members:
            users.append((m, 3, "2010-11-10" if sup == "FBA0348" else "2010-08-10"))

    for uid, sc, mdate in users:
        for d in ["2010-05-10", mdate]:
            is_mal = int(sc > 0 and d == mdate)
            row = {
                "user_id": uid,
                "date": pd.Timestamp(d),
                "primary_pc_today": f"PC_{uid}",
                "y": is_mal,
                "scenario": sc if is_mal else 0,
                "y_all_sources": is_mal,
                "is_compromised_victim": uid in ("FAW0032", "FBA0348") and bool(is_mal),
                "role": "ITAdmin" if sc == 3 else "Employee",
                "department": "IT" if sc == 3 else "Ops",
            }
            for c in config.NUMERIC_FEATURES:
                row[c] = float(rng.uniform(0, 5))
            rows.append(row)
    return pd.DataFrame(rows), sc3_clusters


def test_primary_split_zero_user_and_sc3_cluster_overlap():
    df, clusters = _make_synthetic_dataset()
    splits = create_leak_free_splits(df, clusters, seed=42, exclude_sc3=False)
    tr_u = set(splits.train_df["user_id"])
    va_u = set(splits.val_df["user_id"])
    te_u = set(splits.test_df["user_id"])
    assert tr_u.isdisjoint(va_u)
    assert tr_u.isdisjoint(te_u)
    assert va_u.isdisjoint(te_u)
    assert set(clusters["FAW0032"]).issubset(tr_u)
    assert set(clusters["FBA0348"]).issubset(te_u)
    assert splits.val_df[splits.val_df["scenario"] == 3].empty
    # Both early and late Test halves contain positives
    te_pos = splits.test_df[splits.test_df["y"] == 1]
    assert (te_pos["date"] <= pd.Timestamp(config.ACTIVE_MIDPOINT_DATE)).any()
    assert (te_pos["date"] > pd.Timestamp(config.ACTIVE_MIDPOINT_DATE)).any()
    assert splits.overlap_audit["zero_user_overlap"] is True
    assert splits.overlap_audit["zero_sc3_incident_split"] is True


def test_exclude_sc3_removes_all_12_sc3_accounts_from_train_and_val():
    df, clusters = _make_synthetic_dataset()
    splits = create_leak_free_splits(df, clusters, seed=42, exclude_sc3=True)
    all_sc3 = set(clusters["FAW0032"]) | set(clusters["FBA0348"])
    assert all_sc3.isdisjoint(set(splits.train_df["user_id"]))
    assert all_sc3.isdisjoint(set(splits.val_df["user_id"]))
    assert set(splits.sc3_holdout_df["user_id"]) == all_sc3


def test_preprocessor_fits_strictly_on_train_handles_unseen_roles_and_clips_bursts():
    df, clusters = _make_synthetic_dataset()
    splits = create_leak_free_splits(df, clusters, seed=42)
    prep = LeakFreePreprocessor().fit(splits.train_df)
    X_tr_1 = prep.transform(splits.train_df)
    corrupted_te = splits.test_df.copy()
    corrupted_te.iloc[0, corrupted_te.columns.get_loc("role")] = "UNSEEN_EXECUTIVE_ROLE"
    corrupted_te.iloc[0, corrupted_te.columns.get_loc("file_copy_count")] = 1e6
    corrupted_te.iloc[1, corrupted_te.columns.get_loc("first_logon_hour")] = np.nan
    X_te = prep.transform(corrupted_te)
    X_tr_2 = prep.transform(splits.train_df)
    np.testing.assert_array_equal(X_tr_1, X_tr_2)
    assert X_tr_1.dtype == np.float32 and X_te.dtype == np.float32
    assert np.isfinite(X_te).all()
    assert X_te.max() <= config.CLIP_BOUND and X_te.min() >= -config.CLIP_BOUND
    assert len(prep.get_feature_names_out()) == X_tr_1.shape[1]

    shift = audit_split_shift(splits)
    assert "train_vs_test_ks" in shift and "split_summary" in shift
    audit_table = build_leakage_audit_table()
    assert not audit_table.empty
    assert (audit_table["decision"].str.contains("DROPPED|EXCLUDED")).any()
    assert (audit_table["decision"] == "RETAINED").any()
