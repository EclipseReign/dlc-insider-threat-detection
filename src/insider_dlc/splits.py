"""Incident-atomic user-disjoint 70/15/15 splitting, shift auditing, and train-only preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from insider_dlc.config import (
    ACTIVE_MIDPOINT_DATE,
    CATEGORICAL_FEATURES,
    CLIP_BOUND,
    CONTEXT_NUMERIC_FEATURES,
    DAILY_COUNTER_FEATURES,
    DROPPED_AUDIT_SPECS,
    INTERACTION_AND_NOVELTY_FEATURES,
    LOG1P_FEATURES,
    NUMERIC_FEATURES,
    ROLLING_30D_FEATURES,
    ROLLING_Z_FEATURES,
    SPLIT_SEED,
)


@dataclass
class SplitBundle:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    sc3_holdout_df: pd.DataFrame
    overlap_audit: dict


def _partition_list_70_15_15(items: list[str], rng: np.random.Generator) -> tuple[list[str], list[str], list[str]]:
    arr = list(sorted(items))
    rng.shuffle(arr)
    n = len(arr)
    if n == 0:
        return [], [], []
    if n == 1:
        return arr, [], []
    if n == 2:
        return [arr[0]], [], [arr[1]]
    n_val = max(1, int(round(0.15 * n)))
    n_test = max(1, int(round(0.15 * n)))
    n_train = max(1, n - n_val - n_test)
    # Adjust if rounding overshot
    while n_train + n_val + n_test > n:
        if n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            n_train -= 1
    return arr[:n_train], arr[n_train : n_train + n_val], arr[n_train + n_val :]


def create_leak_free_splits(
    df: pd.DataFrame,
    sc3_clusters: dict[str, list[str]],
    seed: int = SPLIT_SEED,
    exclude_sc3: bool = False,
) -> SplitBundle:
    """Build strictly user-disjoint, incident-atomic 70/15/15 Train/Val/Test splits."""
    rng = np.random.default_rng(seed)
    midpoint = pd.Timestamp(ACTIVE_MIDPOINT_DATE)

    all_users = sorted(df["user_id"].unique().tolist())
    all_users_set = set(all_users)

    # Identify Scenario 3 incident clusters (victim supervisor + subordinate IT admins)
    sorted_clusters = sorted(
        [(sup, [u for u in members if u in all_users_set]) for sup, members in sc3_clusters.items()],
        key=lambda kv: (-len(kv[1]), kv[0]),
    )
    sc3_users_all = {u for _, members in sorted_clusters for u in members}

    train_users: set[str] = set()
    val_users: set[str] = set()
    test_users: set[str] = set()
    sc3_holdout_users: set[str] = set()

    if exclude_sc3:
        sc3_holdout_users.update(sc3_users_all)
    else:
        # Largest cluster (FAW0032 + 8 admins) -> Train; second cluster (FBA0348 + 2 admins) -> Test
        for idx, (_, members) in enumerate(sorted_clusters):
            if idx == 0:
                train_users.update(members)
            else:
                test_users.update(members)

    # Stratify remaining users jointly by (scenario, early/late active period) for Sc1/Sc2 + benign
    rem_df = df[~df["user_id"].isin(sc3_users_all)]
    pos_df = rem_df[rem_df["y"] == 1]

    strata: dict[str, list[str]] = {}
    pos_user_info: dict[str, str] = {}
    if not pos_df.empty:
        for uid, grp in pos_df.groupby("user_id"):
            sc = int(grp["scenario"].mode().iloc[0])
            med_dt = grp["date"].sort_values().iloc[len(grp) // 2]
            half = "early" if med_dt <= midpoint else "late"
            pos_user_info[str(uid)] = f"sc{sc}_{half}"

    for uid in sorted(all_users_set - sc3_users_all):
        st = pos_user_info.get(uid, "benign")
        strata.setdefault(st, []).append(uid)

    for st in sorted(strata.keys()):
        tr, va, te = _partition_list_70_15_15(strata[st], rng)
        train_users.update(tr)
        val_users.update(va)
        test_users.update(te)

    # Programmatic zero-overlap proofs
    assert train_users.isdisjoint(val_users), "Leakage detected: Train and Val share user_id!"
    assert train_users.isdisjoint(test_users), "Leakage detected: Train and Test share user_id!"
    assert val_users.isdisjoint(test_users), "Leakage detected: Val and Test share user_id!"

    if exclude_sc3:
        assert sc3_users_all.isdisjoint(train_users), "Zero-Shot Sc3 leakage: Sc3 user in Train!"
        assert sc3_users_all.isdisjoint(val_users), "Zero-Shot Sc3 leakage: Sc3 user in Val!"
        assert sc3_users_all.isdisjoint(test_users), "Zero-Shot Sc3 leakage: Sc3 user in Test!"
        zero_sc3_split = True
    else:
        for sup, members in sorted_clusters:
            mset = set(members)
            in_splits = sum([bool(mset & train_users), bool(mset & val_users), bool(mset & test_users)])
            assert in_splits <= 1, f"Cross-account Scenario 3 leakage for cluster {sup}!"
        zero_sc3_split = True

    train_df = df[df["user_id"].isin(train_users)].reset_index(drop=True)
    val_df = df[df["user_id"].isin(val_users)].reset_index(drop=True)
    test_df = df[df["user_id"].isin(test_users)].reset_index(drop=True)
    sc3_holdout_df = (
        df[df["user_id"].isin(sc3_holdout_users)].reset_index(drop=True)
        if sc3_holdout_users
        else df.iloc[0:0].copy()
    )

    # Shared-PC audit across splits (reporting legitimate shared workstations / admin logins transparently)
    tr_pcs = set(train_df["primary_pc_today"].unique()) - {"UNKNOWN"}
    va_pcs = set(val_df["primary_pc_today"].unique()) - {"UNKNOWN"}
    te_pcs = set(test_df["primary_pc_today"].unique()) - {"UNKNOWN"}
    all_pcs = tr_pcs | va_pcs | te_pcs
    shared_tr_te_pcs = tr_pcs & te_pcs
    shared_tr_va_pcs = tr_pcs & va_pcs

    overlap_audit = {
        "zero_user_overlap": True,
        "zero_sc3_incident_split": zero_sc3_split,
        "exclude_sc3_mode": exclude_sc3,
        "train_users": len(train_users),
        "val_users": len(val_users),
        "test_users": len(test_users),
        "sc3_holdout_users": len(sc3_holdout_users),
        "train_val_user_intersection": 0,
        "train_test_user_intersection": 0,
        "val_test_user_intersection": 0,
        "total_unique_primary_pcs": len(all_pcs),
        "shared_primary_pcs_train_val": len(shared_tr_va_pcs),
        "shared_primary_pcs_train_test": len(shared_tr_te_pcs),
        "shared_primary_pcs_train_test_pct": round(100.0 * len(shared_tr_te_pcs) / max(len(all_pcs), 1), 2),
    }

    return SplitBundle(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        sc3_holdout_df=sc3_holdout_df,
        overlap_audit=overlap_audit,
    )


def _compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index using expected (Train) quantile edges."""
    exp_clean = expected[np.isfinite(expected)]
    act_clean = actual[np.isfinite(actual)]
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0
    edges = np.unique(np.quantile(exp_clean, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_cnt, _ = np.histogram(exp_clean, bins=edges)
    a_cnt, _ = np.histogram(act_clean, bins=edges)
    e_pct = np.clip(e_cnt / max(len(exp_clean), 1), 1e-6, 1.0)
    a_pct = np.clip(a_cnt / max(len(act_clean), 1), 1e-6, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def audit_split_shift(splits: SplitBundle, numeric_cols: tuple[str, ...] | list[str] = NUMERIC_FEATURES) -> dict:
    """Compute exact class/scenario breakdown and feature distribution shift (KS & PSI) across splits."""
    split_summary: dict[str, dict] = {}
    for name, frame in (("train", splits.train_df), ("val", splits.val_df), ("test", splits.test_df)):
        n = len(frame)
        split_summary[name] = {
            "rows": int(n),
            "users": int(frame["user_id"].nunique()),
            "positives_observable": int((frame["y"] == 1).sum()),
            "positive_rate_pct": round(100.0 * float(frame["y"].mean()), 4) if n else 0.0,
            "positives_all_sources": int((frame["y_all_sources"] == 1).sum()) if "y_all_sources" in frame.columns else 0,
            "scenario_1_days": int((frame["scenario"] == 1).sum()),
            "scenario_2_days": int((frame["scenario"] == 2).sum()),
            "scenario_3_days": int((frame["scenario"] == 3).sum()),
            "it_admin_row_pct": round(100.0 * float(frame["role_is_it_admin"].mean()), 2) if n else 0.0,
            "date_min": str(frame["date"].min().date()) if n else "",
            "date_max": str(frame["date"].max().date()) if n else "",
        }

    tr_va_ks: dict[str, dict] = {}
    tr_te_ks: dict[str, dict] = {}
    for col in numeric_cols:
        tr_vals = splits.train_df[col].to_numpy(dtype=np.float64)
        va_vals = splits.val_df[col].to_numpy(dtype=np.float64)
        te_vals = splits.test_df[col].to_numpy(dtype=np.float64)

        tr_f = tr_vals[np.isfinite(tr_vals)]
        va_f = va_vals[np.isfinite(va_vals)]
        te_f = te_vals[np.isfinite(te_vals)]

        ks_va = float(ks_2samp(tr_f, va_f).statistic) if len(tr_f) and len(va_f) else 0.0
        ks_te = float(ks_2samp(tr_f, te_f).statistic) if len(tr_f) and len(te_f) else 0.0
        tr_va_ks[col] = {"ks": round(ks_va, 5), "psi": round(_compute_psi(tr_f, va_f), 5)}
        tr_te_ks[col] = {"ks": round(ks_te, 5), "psi": round(_compute_psi(tr_f, te_f), 5)}

    top_shift_test = sorted(tr_te_ks.items(), key=lambda kv: kv[1]["ks"], reverse=True)[:10]
    top_shift_val = sorted(tr_va_ks.items(), key=lambda kv: kv[1]["ks"], reverse=True)[:10]

    return {
        "overlap_audit": splits.overlap_audit,
        "split_summary": split_summary,
        "train_vs_val_ks": tr_va_ks,
        "train_vs_test_ks": tr_te_ks,
        "top_10_shift_train_vs_test": [{"feature": k, **v} for k, v in top_shift_test],
        "top_10_shift_train_vs_val": [{"feature": k, **v} for k, v in top_shift_val],
    }


class LeakFreePreprocessor:
    """Train-only imputer, log1p compressor, RobustScaler, burst clipper, and OneHotEncoder."""

    def __init__(
        self,
        numeric_cols: tuple[str, ...] = NUMERIC_FEATURES,
        categorical_cols: tuple[str, ...] = CATEGORICAL_FEATURES,
        log1p_cols: tuple[str, ...] = LOG1P_FEATURES,
        clip_bound: float = CLIP_BOUND,
        max_categories: int = 12,
    ) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.log1p_indices = [i for i, c in enumerate(self.numeric_cols) if c in set(log1p_cols)]
        self.clip_bound = float(clip_bound)
        self.max_categories = int(max_categories)

        self.imputer = SimpleImputer(strategy="median")
        self.scaler = RobustScaler()
        self.encoder = OneHotEncoder(
            max_categories=self.max_categories,
            handle_unknown="ignore",
            sparse_output=False,
        )
        self._fitted = False
        self._feature_names: list[str] = []

    def _extract_numeric(self, df: pd.DataFrame) -> np.ndarray:
        arr = df[self.numeric_cols].to_numpy(dtype=np.float64, copy=True)
        # Replace any accidental +/-Inf with NaN so Train-fitted median handles it cleanly
        arr[~np.isfinite(arr)] = np.nan
        if self.log1p_indices:
            sub = arr[:, self.log1p_indices]
            valid = ~np.isnan(sub)
            sub[valid] = np.log1p(np.maximum(sub[valid], 0.0))
            arr[:, self.log1p_indices] = sub
        return arr

    def _extract_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[self.categorical_cols].fillna("Unknown").astype(str)

    def fit(self, train_df: pd.DataFrame) -> "LeakFreePreprocessor":
        num = self._extract_numeric(train_df)
        num_imp = self.imputer.fit_transform(num)
        self.scaler.fit(num_imp)

        cat_df = self._extract_categorical(train_df)
        self.encoder.fit(cat_df)

        cat_names = self.encoder.get_feature_names_out(self.categorical_cols).tolist()
        self._feature_names = list(self.numeric_cols) + cat_names
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LeakFreePreprocessor must be fitted on Train before calling transform().")
        num = self._extract_numeric(df)
        num_imp = self.imputer.transform(num)
        num_scaled = self.scaler.transform(num_imp)
        num_clipped = np.clip(num_scaled, -self.clip_bound, self.clip_bound)

        cat_df = self._extract_categorical(df)
        cat_enc = self.encoder.transform(cat_df)
        return np.hstack([num_clipped, cat_enc]).astype(np.float32, copy=False)

    def get_feature_names_out(self) -> list[str]:
        if not self._fitted:
            raise RuntimeError("Call fit() before get_feature_names_out().")
        return list(self._feature_names)


def build_leakage_audit_table() -> pd.DataFrame:
    """Return structured audit table documenting every dropped and retained feature."""
    rows = list(DROPPED_AUDIT_SPECS)

    def _add_retained(cols: tuple[str, ...], source: str, category: str, rationale: str) -> None:
        for col in cols:
            rows.append(
                {
                    "field": col,
                    "source": source,
                    "decision": "RETAINED",
                    "category": category,
                    "rationale": rationale,
                }
            )

    _add_retained(
        DAILY_COUNTER_FEATURES,
        "logon/device/file/email metadata",
        "Daily Behavioral Counter",
        "Metadata-only daily count or timing metric; zero text content or raw entity IDs.",
    )
    _add_retained(
        INTERACTION_AND_NOVELTY_FEATURES,
        "Derived (strictly causal)",
        "Cross-Source Interaction / Cold-Start",
        "Causal cross-source ratio/novelty flag or 14-day bounded cold-start indicator (no calendar proxy).",
    )
    _add_retained(
        ROLLING_Z_FEATURES,
        "Derived (shift(1) 14-day Median/MAD)",
        "Causal Rolling Deviation",
        "Strictly past [t-14, t-1] robust z-deviation per user; immune to future leakage.",
    )
    _add_retained(
        ROLLING_30D_FEATURES,
        "Derived (shift(1) 30-day mean)",
        "Causal Long-Horizon Ratio",
        "Strictly past [t-30, t-1] activity ratio capturing sudden multi-week regime jumps.",
    )
    _add_retained(
        CONTEXT_NUMERIC_FEATURES,
        "psychometric.csv / causal LDAP",
        "Organizational & Psychometric Context",
        "Onboarding Big Five traits + backward-joined monthly IT-admin role indicator.",
    )
    _add_retained(
        CATEGORICAL_FEATURES,
        "Causal monthly LDAP",
        "Categorical Role / Department",
        "Backward-joined monthly LDAP role/department; OneHotEncoder fitted strictly on Train.",
    )
    return pd.DataFrame(rows)
