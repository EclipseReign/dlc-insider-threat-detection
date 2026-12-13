# Insider Threat Detection (DLC Assignment 1 on CMU CERT r4.2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a complete, reproducible, 25/25-rubric submission for DLC Assignment 1 adapted to CMU SEI CERT Insider Threat Test Dataset r4.2 (`logon`, `device`, `file`, metadata-only `email`, `LDAP`, `psychometric`, `answers`), including modular Python code, automated anti-leakage tests, real GTX 1650 benchmark runs, an executed English Jupyter Notebook, `README.md`, and English Oral Defence notes in `C:\DL`.

**Architecture:** A clean src-layout Python 3.12 package (`src/insider_dlc/`) isolates data acquisition (`data_download.py`), strictly causal user-day feature engineering (`features.py`), incident-atomic user-disjoint splitting and train-only preprocessing (`splits.py`), classical baselines (`baselines.py`), custom PyTorch `ResidualBehavioralMLP` with imbalance loss and Temperature Scaling (`mlp.py`), and evaluation/stress-tests/error forensics/plotting (`evaluation.py`). A deterministic CLI (`scripts/run_all.py`) produces cached Parquet and JSON artifacts, and a live-executing submission notebook (`notebooks/DLC_Assignment1_Insider_Threat_Detection.ipynb`) imports `src/insider_dlc/` to run all audits, training, multi-seed runs, stress-tests, and figures end-to-end.

**Tech Stack:** Python 3.12 (`uv` `.venv`), PyTorch (CUDA for GTX 1650 4 GB VRAM), scikit-learn, LightGBM, pandas, NumPy, SciPy, PyArrow, matplotlib, seaborn, Jupyter (`nbconvert`, `nbformat`, `ipykernel`), pytest, Git.

**Spec:** [2026-12-13-insider-threat-dlc-assignment1-design.md](file:///C:/DL/docs/superpowers/specs/2026-12-13-insider-threat-dlc-assignment1-design.md)

## Global Constraints

- **Hardware Ceiling:** AMD Ryzen 7 3750H (4C/8T), 13.9 GB RAM, NVIDIA GTX 1650 (4 GB VRAM, CUDA 13.4 driver), ~41.5 GB free on `C:\`. Stream `email.csv` (1.36 GB) in chunks dropping `content` immediately on read; never load `http.csv`.
- **Metadata-Only Privacy:** Never ingest or model raw `email.content`, `file.content`, `filename` raw text, raw `to/cc/bcc/from` strings, or `http.csv`.
- **Zero-Leakage Invariants:** Every rolling/cumulative feature at `(user_id, t)` uses strictly prior active days `< t` (`shift(1)`). Unbounded `prior_active_days`, `total_user_days`, `days_until_last_seen`, and identifiers (`user_id`, `pc_id`, `date`) are never model features. Scenario 3 compromised supervisors (`FAW0032`, `FBA0348`) stay atomically bound to their attacking IT admins in splitting (`FAW0032` + 8 admins → Train; `FBA0348` + 2 admins → Test) and all 12 Scenario 3 accounts are excluded from Train/Val in Stress-Test 1. All imputers, scalers, and encoders fit strictly on `X_train`.
- **Natural Prevalence & Dual Targets:** Never apply SMOTE/ADASYN/undersampling to Validation or Test. Primary target `y` = metadata-observable malicious user-days across the 4 ingested sources (`541` positive days across all 70 insiders + 2 compromised supervisors); auxiliary `y_all_sources` (`986` official days including `445` `http`-only Scenario 2 days) evaluated transparently in Part D ceiling sensitivity.
- **Submission Language & Integrity:** All code, notebook prose, figures, `README.md`, and `ORAL_DEFENSE_NOTES.md` in English for Moodle submission and English oral defence. Include full CMU CERT r4.2 DOI citation, literature citations, and Generative AI disclosure with verified student contributions (Denis Revenko, Alibek Zharmuhambetuly, Group CS-2410).

## Review Focus

1. **Cold-start and zero-MAD constant users:** Users with 1–2 active days or strictly zero variance (`MAD == 0`) must yield finite `0.0` z-deviations (never `NaN` or `±Inf`) via $\varepsilon = 1.0$, with missing LDAP months carried forward strictly from past snapshots (tested in Task 2).
2. **Future-mutation causality & calendar shortcut leakage:** Mutating day $t+1$ activity/PCs must leave day $t$ engineered features bitwise identical, and `rolling_history_ratio` must saturate strictly at `1.0` after 14 active days with no raw `prior_active_days` exposed to models (tested in Task 2 & Task 3).
3. **Scenario 3 cross-account impersonation leakage:** Both victim supervisors (`FAW0032`, `FBA0348`) must remain atomically bound to their attacking IT admins in the primary split, and `exclude_sc3=True` must remove all 12 Scenario 3 accounts (10 admins + 2 victims) from Train and Val (tested in Task 3).
4. **Unseen Test categories & extreme bursts under frozen Train preprocessing:** Unseen LDAP `role`/`department` strings and `1000×` single-day bursts in Test must transform cleanly without `NaN`, errors, or mutating Train-fitted scaler statistics, clipped to `[-15.0, 15.0]` (tested in Task 3).
5. **Extreme-imbalance threshold calibration & weekend SOC Top-K edge cases:** Validation threshold selection under ~0.16% positive prevalence must enforce `FPR <= 0.01`, handle degenerate flat scores gracefully, and compute proportional `K_scaled = max(1, round(0.005 * active_users_t))` safely even on sparse weekend days (tested in Task 4).

---

### Task 1: Project Scaffolding, CUDA Python 3.12 Environment & Reproducible CERT r4.2 Downloader

**Files:**
- Create: `.gitignore`
- Create: `pyproject.toml`
- Create: `src/insider_dlc/__init__.py`
- Create: `src/insider_dlc/config.py`
- Create: `src/insider_dlc/data_download.py`
- Test: `tests/test_download_and_config.py`

**Interfaces:**
- Produces:
  - `config.py`: `PROJECT_ROOT`, `RAW_DIR`, `PROCESSED_DIR`, `REPORTS_DIR`, `FIGURES_DIR`, `SEEDS = (42, 1024, 2026)`, `SPLIT_SEED = 42`, `ACTIVE_MIDPOINT_DATE = "2010-10-15"`, `HF_REPO_ID = "jinmang2/cert_insider_threat"`, `CORE_LOG_FILES`, `LOG1P_FEATURES`, `ROLLING_Z_TARGETS`, `ROLLING_30D_TARGETS`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `DROPPED_AUDIT_SPECS`.
  - `data_download.py`: `download_cert_r42(raw_dir: Path = RAW_DIR, max_workers: int = 8, force: bool = False) -> dict` (returns manifest dict mapping relative paths to `{bytes, sha256_prefix, status}`), `verify_raw_files_present(raw_dir: Path = RAW_DIR) -> bool`.

- [ ] **Step 1: Initialize Git repository, `.gitignore`, `pyproject.toml`, and isolated Python 3.12 CUDA `.venv`**

Initialize `git init` in `C:\DL`, commit the approved spec under `docs/superpowers/specs/` and this plan under `docs/superpowers/plans/`, create `.gitignore` (ignoring `.venv/`, `data/`, `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`, `*.pt`), and create `pyproject.toml` (Python `>=3.12,<3.13`, src-layout package `insider_dlc`, dependencies: `torch`, `scikit-learn`, `lightgbm`, `pandas`, `numpy`, `scipy`, `pyarrow`, `matplotlib`, `seaborn`, `jupyter`, `nbconvert`, `nbformat`, `ipykernel`, `pytest`, `tqdm`). Create `.venv` via `uv venv --python 3.12` and install CUDA PyTorch wheel (`--index-url https://download.pytorch.org/whl/cu124`) plus project deps editable (`uv pip install -e .`).

- [ ] **Step 2: Verify CUDA PyTorch & LightGBM availability in `.venv`**

Run: `.\.venv\Scripts\python.exe -c "import torch, lightgbm, sklearn, pyarrow; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', lightgbm.__version__)"`
Expected: Prints PyTorch version with `True NVIDIA GeForce GTX 1650` and installed LightGBM version.

- [ ] **Step 3: Write the failing test in `tests/test_download_and_config.py`**

```python
from pathlib import Path
from insider_dlc import config
from insider_dlc.data_download import verify_raw_files_present, download_cert_r42


def test_config_forbids_calendar_and_id_leakage_features():
    forbidden = {"user_id", "pc", "date", "prior_active_days", "total_user_days", "days_until_last_seen", "content"}
    assert forbidden.isdisjoint(set(config.NUMERIC_FEATURES))
    assert "rolling_history_ratio" in config.NUMERIC_FEATURES
    assert config.SEEDS == (42, 1024, 2026)


def test_verify_raw_files_present_false_on_empty_dir(tmp_path: Path):
    assert verify_raw_files_present(tmp_path) is False


def test_download_skips_existing_valid_files(tmp_path: Path, monkeypatch):
    # Pre-create required minimal sentinel files and mock remote listing so zero network calls occur
    required = ["logon.csv", "device.csv", "file.csv", "email.csv", "psychometric.csv", "LDAP/2009-12.csv", "answers/insiders.csv", "answers/r4.2-1/r4.2-1-AAM0658.csv"]
    for rel in required:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("header\nrow\n", encoding="utf-8")
    monkeypatch.setattr("insider_dlc.data_download._list_remote_files", lambda: [(rel, f"https://example.invalid/{rel}", 11) for rel in required])
    manifest = download_cert_r42(raw_dir=tmp_path, max_workers=2, force=False)
    assert all(entry["status"] == "cached" for entry in manifest.values())
```

- [ ] **Step 4: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_download_and_config.py -v`
Expected: FAIL (`ModuleNotFoundError` / `ImportError`).

- [ ] **Step 5: Implement `src/insider_dlc/__init__.py`, `src/insider_dlc/config.py`, and `src/insider_dlc/data_download.py`**

- `config.py`: Define exact paths, seeds `(42, 1024, 2026)`, feature column lists matching Spec Section 5.2 A.2, and `DROPPED_AUDIT_SPECS` matching Spec Section 5.2 A.3.
- `data_download.py`: Query Hugging Face tree API for `r4.2/` (`logon.csv`, `device.csv`, `file.csv`, `email.csv`, `psychometric.csv`, `LDAP/*.csv`) and `answers/` (`insiders.csv`, `r4.2-1/*.csv`, `r4.2-2/*.csv`, `r4.2-3/*.csv`). Stream downloads atomically via `.part` files with resume/size-check, parallel download for small files (`LDAP`, `answers`), sequential streaming with progress logging for `email.csv` (1.36 GB), and write `manifest.json`.

- [ ] **Step 6: Run test to verify it passes**

Run: `.\.venv\Scripts\pytest.exe tests/test_download_and_config.py -v`
Expected: 3 passed.

- [ ] **Step 7: Commit**

```powershell
git add .gitignore pyproject.toml docs/ src/insider_dlc/__init__.py src/insider_dlc/config.py src/insider_dlc/data_download.py tests/test_download_and_config.py
git commit -m "feat: scaffold project, CUDA env config, and resumable CERT r4.2 downloader"
```

---

### Task 2: Ground-Truth Answer Parser, Chunked Log Ingestion & Causal Behavioral Feature Pipeline

**Files:**
- Create: `src/insider_dlc/features.py`
- Test: `tests/test_features_causality.py`

**Interfaces:**
- Consumes: `config.py` constants (`RAW_DIR`, `PROCESSED_DIR`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `ROLLING_Z_TARGETS`, `ROLLING_30D_TARGETS`).
- Produces:
  - `AnswerAudit` dataclass: `observable_labels: pd.DataFrame` (`user_id`, `date`, `y`, `scenario`, `is_compromised_victim`), `all_source_labels: pd.DataFrame` (`user_id`, `date`, `y_all_sources`, `scenario_all`), `sc3_clusters: dict[str, list[str]]` (maps each victim supervisor `FAW0032`/`FBA0348` to `[victim, *attacking_admins]`), `user_scenarios: dict[str, int]`, `observability_summary: dict`.
  - `parse_answers(raw_dir: Path) -> AnswerAudit`
  - `aggregate_raw_logs(raw_dir: Path, email_chunksize: int = 250_000) -> tuple[pd.DataFrame, dict]` (returns raw daily counts per `(user_id, date)` + raw EDA audit dict: raw row counts, raw duplicate IDs, raw NaN counts, unique users/PCs, date bounds).
  - `compute_causal_features(daily_df: pd.DataFrame, ldap_df: pd.DataFrame, psych_df: pd.DataFrame) -> pd.DataFrame` (adds strictly causal `home_pc` & non-home-PC flags, `is_new_pc_for_user`, `is_first_usb_ever`, bounded `rolling_history_ratio = min(prior_active_days, 14)/14.0`, `rolling_history_available`, 14-day strictly-past rolling Median/MAD z-deviations with $\varepsilon = 1.0$, auxiliary non-feature `hist_med_14d_*` / `hist_mad_14d_*` columns for Task 6 raw-count overtime surge recomputation, 30-day rolling ratios, static `O,C,E,A,N`, and causal monthly LDAP `role`/`department`/`role_is_it_admin`).
  - `build_or_load_dataset(raw_dir: Path = RAW_DIR, out_path: Path = PROCESSED_DIR / "user_days.parquet", force: bool = False) -> tuple[pd.DataFrame, dict]`.

- [ ] **Step 1: Write the failing tests in `tests/test_features_causality.py`**

```python
import numpy as np
import pandas as pd
from insider_dlc import config
from insider_dlc.features import compute_causal_features, parse_answers


def _make_mini_daily_and_context():
    dates = pd.date_range("2010-01-02", periods=20, freq="D")
    rows = []
    for i, d in enumerate(dates):
        rows.append({
            "user_id": "USR001", "date": d, "primary_pc_today": "PC-01",
            "pcs_seen_today": ("PC-01",),
            "logon_count": 2, "logoff_count": 2, "after_hours_logon_count": 0, "night_logon_count": 0,
            "weekend_logon_count": int(d.dayofweek >= 5), "unique_pcs_logon": 1,
            "first_logon_hour": 8.5, "last_activity_hour": 17.0, "active_span_hours": 8.5,
            "usb_connect_count": 0, "usb_disconnect_count": 0, "after_hours_usb_count": 0, "weekend_usb_count": 0,
            "file_copy_count": 1, "after_hours_file_count": 0, "weekend_file_count": 0,
            "unique_file_ext_count": 1, "file_doc_pdf_count": 1, "file_exe_count": 0, "file_zip_count": 0,
            "email_sent_count": 3, "after_hours_email_count": 0, "weekend_email_count": 0,
            "email_total_recipients": 4, "email_max_recipients": 2, "email_external_count": 0,
            "email_external_recipient_count": 0, "email_bcc_count": 0, "email_total_attachments": 0,
            "email_external_with_attach_count": 0, "email_total_size_bytes": 15000.0, "email_mean_size_bytes": 5000.0,
            "logon_pcs_counts": {"PC-01": 2}, "usb_pcs_counts": {}, "file_pcs_counts": {"PC-01": 1},
        })
    # Add a 1-day cold-start user with constant zero counts
    rows.append({**rows[0], "user_id": "USR_COLD", "date": pd.Timestamp("2010-01-05")})
    ldap = pd.DataFrame([
        {"user_id": "USR001", "ym": "2010-01", "role": "ITAdmin", "department": "IT"},
        {"user_id": "USR_COLD", "ym": "2009-12", "role": "Salesman", "department": "Sales"},
    ])
    psych = pd.DataFrame([
        {"user_id": "USR001", "O": 35, "C": 40, "E": 25, "A": 30, "N": 20},
        {"user_id": "USR_COLD", "O": 20, "C": 20, "E": 20, "A": 20, "N": 20},
    ])
    return pd.DataFrame(rows), ldap, psych


def test_future_mutation_leaves_past_features_bitwise_identical():
    daily, ldap, psych = _make_mini_daily_and_context()
    base = compute_causal_features(daily.copy(), ldap, psych)
    mutated = daily.copy()
    idx = mutated[(mutated["user_id"] == "USR001") & (mutated["date"] == pd.Timestamp("2010-01-18"))].index[0]
    mutated.at[idx, "usb_connect_count"] = 50
    mutated.at[idx, "after_hours_logon_count"] = 20
    mutated.at[idx, "primary_pc_today"] = "PC-99"
    mutated.at[idx, "pcs_seen_today"] = ("PC-99",)
    mutated.at[idx, "logon_pcs_counts"] = {"PC-99": 20}
    changed = compute_causal_features(mutated, ldap, psych)
    past_base = base[(base["user_id"] == "USR001") & (base["date"] < pd.Timestamp("2010-01-18"))][config.NUMERIC_FEATURES].reset_index(drop=True)
    past_changed = changed[(changed["user_id"] == "USR001") & (changed["date"] < pd.Timestamp("2010-01-18"))][config.NUMERIC_FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(past_base, past_changed, check_exact=True)


def test_cold_start_zero_mad_and_bounded_history_ratio():
    daily, ldap, psych = _make_mini_daily_and_context()
    out = compute_causal_features(daily, ldap, psych)
    # No +/-Inf anywhere; zero-MAD days stay finite 0.0
    num = out[config.NUMERIC_FEATURES]
    assert not np.isinf(num.to_numpy(dtype=float)).any()
    u1 = out[out["user_id"] == "USR001"].sort_values("date")
    assert u1["rolling_history_ratio"].iloc[0] == 0.0
    assert u1["rolling_history_ratio"].iloc[-1] == 1.0  # capped strictly at 1.0 after 14 days
    assert "prior_active_days" not in out.columns
    # Cold-start user inherits strictly past 2009-12 LDAP month cleanly
    cold_row = out[out["user_id"] == "USR_COLD"].iloc[0]
    assert cold_row["role"] == "Salesman"


def test_parse_answers_distinguishes_http_only_and_sc3_victim(tmp_path):
    ans = tmp_path / "answers"
    (ans / "r4.2-2").mkdir(parents=True)
    (ans / "r4.2-3").mkdir(parents=True)
    (ans / "insiders.csv").write_text(
        "dataset,scenario,details,user,start,end\n"
        "4.2,2,r4.2-2-U2.csv,U2,07/01/2010 08:00:00,07/02/2010 18:00:00\n"
        "4.2,3,r4.2-3-ADM1.csv,ADM1,08/12/2010 09:00:00,08/13/2010 10:00:00\n",
        encoding="utf-8",
    )
    (ans / "r4.2-2" / "r4.2-2-U2.csv").write_text(
        "http,{1},07/01/2010 10:00:00,U2,PC-1,http://jobs.com\n"
        "device,{2},07/02/2010 14:00:00,U2,PC-1,Connect\n",
        encoding="utf-8",
    )
    (ans / "r4.2-3" / "r4.2-3-ADM1.csv").write_text(
        "file,{3},08/12/2010 10:00:00,ADM1,PC-2,key.exe,bin\n"
        "email,{4},08/13/2010 09:00:00,SUP1,PC-9,all@dtaa.com\n",
        encoding="utf-8",
    )
    audit = parse_answers(tmp_path)
    obs = set(zip(audit.observable_labels["user_id"], audit.observable_labels["date"].dt.strftime("%Y-%m-%d")))
    all_s = set(zip(audit.all_source_labels["user_id"], audit.all_source_labels["date"].dt.strftime("%Y-%m-%d")))
    assert ("U2", "2010-07-02") in obs and ("U2", "2010-07-01") not in obs
    assert ("U2", "2010-07-01") in all_s
    assert ("SUP1", "2010-08-13") in obs
    assert "SUP1" in audit.sc3_clusters and "ADM1" in audit.sc3_clusters["SUP1"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_features_causality.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'insider_dlc.features'`).

- [ ] **Step 3: Implement `src/insider_dlc/features.py`**

Implement `parse_answers`, `aggregate_raw_logs` (chunked streaming on `email.csv` with `usecols=["id","date","user","pc","to","cc","bcc","from","size","attachments"]` — dropping `content` at CSV parser level; `file.csv` with `usecols=["id","date","user","pc","filename"]` — extracting only extension counts `.doc/.docx/.pdf/.exe/.zip` and dropping `content` at CSV parser level!), `load_ldap_history` (strictly causal backward `merge_asof` on `ym` per user so missing LDAP months inherit only strictly past snapshots), `compute_causal_features` (causal expanding home PC, causal `is_new_pc_for_user`, causal `is_first_usb_ever`, bounded `rolling_history_ratio = min(prior_active_days, 14) / 14.0`, strictly-past 14-day rolling Median/MAD z-deviations with `shift(1)` & `min_periods=3` & `eps=1.0`, 30-day rolling ratios, static Big Five), and `build_or_load_dataset` saving `user_days.parquet` + `eda_audit.json`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\pytest.exe tests/test_features_causality.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/insider_dlc/features.py tests/test_features_causality.py
git commit -m "feat: add ground-truth answer parser, chunked metadata ingestion, and causal features"
```

---

### Task 3: Incident-Atomic User-Disjoint 70/15/15 Splitter, Shift Audit & Train-Only Preprocessor

**Files:**
- Create: `src/insider_dlc/splits.py`
- Test: `tests/test_leakage_and_splits.py`

**Interfaces:**
- Consumes: `config.py` (`NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `LOG1P_FEATURES`, `ACTIVE_MIDPOINT_DATE`, `SPLIT_SEED`), `AnswerAudit.sc3_clusters`.
- Produces:
  - `SplitBundle` dataclass: `train_df`, `val_df`, `test_df`, `sc3_holdout_df` (populated when `exclude_sc3=True`), `overlap_audit: dict`.
  - `create_leak_free_splits(df: pd.DataFrame, sc3_clusters: dict[str, list[str]], seed: int = 42, exclude_sc3: bool = False) -> SplitBundle`
  - `audit_split_shift(splits: SplitBundle, numeric_cols: list[str] = NUMERIC_FEATURES) -> dict` (class/scenario counts & rates per split, shared-PC audit, top KS & PSI shifts between Train↔Val and Train↔Test).
  - `LeakFreePreprocessor`: `.fit(train_df) -> self`, `.transform(df) -> np.ndarray` (float32), `.get_feature_names_out() -> list[str]`.
  - `build_leakage_audit_table() -> pd.DataFrame`.

- [ ] **Step 1: Write the failing tests in `tests/test_leakage_and_splits.py`**

```python
import numpy as np
import pandas as pd
from insider_dlc import config
from insider_dlc.splits import create_leak_free_splits, LeakFreePreprocessor, audit_split_shift, build_leakage_audit_table


def _make_synthetic_dataset():
    rng = np.random.default_rng(7)
    rows = []
    # 100 benign users, 20 Sc1 (10 early, 10 late), 20 Sc2 (10 early, 10 late), 10 Sc3 + 2 victim supervisors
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
            row = {"user_id": uid, "date": pd.Timestamp(d), "primary_pc_today": f"PC_{uid}", "y": is_mal, "scenario": sc if is_mal else 0, "y_all_sources": is_mal, "is_compromised_victim": uid in ("FAW0032", "FBA0348") and bool(is_mal), "role": "ITAdmin" if sc == 3 else "Employee", "department": "IT" if sc == 3 else "Ops"}
            for c in config.NUMERIC_FEATURES:
                row[c] = float(rng.uniform(0, 5))
            rows.append(row)
    return pd.DataFrame(rows), sc3_clusters


def test_primary_split_zero_user_and_sc3_cluster_overlap():
    df, clusters = _make_synthetic_dataset()
    splits = create_leak_free_splits(df, clusters, seed=42, exclude_sc3=False)
    tr_u, va_u, te_u = set(splits.train_df["user_id"]), set(splits.val_df["user_id"]), set(splits.test_df["user_id"])
    assert tr_u.isdisjoint(va_u) and tr_u.isdisjoint(te_u) and va_u.isdisjoint(te_u)
    assert set(clusters["FAW0032"]).issubset(tr_u)
    assert set(clusters["FBA0348"]).issubset(te_u)
    assert splits.val_df[splits.val_df["scenario"] == 3].empty
    # Both early and late Test halves contain positives
    te_pos = splits.test_df[splits.test_df["y"] == 1]
    assert (te_pos["date"] <= pd.Timestamp(config.ACTIVE_MIDPOINT_DATE)).any()
    assert (te_pos["date"] > pd.Timestamp(config.ACTIVE_MIDPOINT_DATE)).any()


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
    # Corrupt Test with unseen role and 1000x bursts; re-check Train output & bounded Test output
    corrupted_te = splits.test_df.copy()
    corrupted_te.iloc[0, corrupted_te.columns.get_loc("role")] = "UNSEEN_EXECUTIVE_ROLE"
    corrupted_te.iloc[0, corrupted_te.columns.get_loc("file_copy_count")] = 1e6
    X_te = prep.transform(corrupted_te)
    X_tr_2 = prep.transform(splits.train_df)
    np.testing.assert_array_equal(X_tr_1, X_tr_2)
    assert np.isfinite(X_te).all()
    assert X_te.max() <= 15.0 and X_te.min() >= -15.0
    shift = audit_split_shift(splits)
    assert "train_vs_test_ks" in shift and not build_leakage_audit_table().empty
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_leakage_and_splits.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'insider_dlc.splits'`).

- [ ] **Step 3: Implement `src/insider_dlc/splits.py`**

Implement `create_leak_free_splits` (binding largest Sc3 cluster `FAW0032` to Train and smaller `FBA0348` to Test; stratifying Sc1 & Sc2 users jointly by `(scenario, attack_period_half)` using user median malicious date vs `ACTIVE_MIDPOINT_DATE`; stratifying benign-only users 70/15/15; raising `AssertionError` if any user or Sc3 cluster overlaps), `audit_split_shift` (exact split counts, rates, per-scenario counts, shared-PC rate, KS + PSI), `LeakFreePreprocessor` (stateless `log1p` on `LOG1P_FEATURES`, Train-fitted `SimpleImputer(median)` + `RobustScaler` + clip `[-15.0, 15.0]`, Train-fitted `OneHotEncoder(max_categories=12, handle_unknown="ignore")`), and `build_leakage_audit_table`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\pytest.exe tests/test_leakage_and_splits.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/insider_dlc/splits.py tests/test_leakage_and_splits.py
git commit -m "feat: add incident-atomic leak-free splitter, shift audit, and train-only preprocessor"
```

---

### Task 4: Core Evaluation Metrics, Validation Thresholding, Proportional SOC Top-K & Classical Baselines

**Files:**
- Create: `src/insider_dlc/evaluation.py` (Part 1: metrics, threshold calibration, latency profiling)
- Create: `src/insider_dlc/baselines.py`
- Test: `tests/test_baselines_and_metrics.py`

**Interfaces:**
- Consumes: `LeakFreePreprocessor` output arrays `(X_train, y_train, X_val, y_val, X_test, y_test)`.
- Produces:
  - `evaluation.py`:
    - `select_operating_threshold(y_val: np.ndarray, probs_val: np.ndarray, max_fpr: float = 0.01) -> dict` (`threshold`, `val_f1`, `val_precision`, `val_recall`, `val_fpr`, `naive_05_metrics`, `sweep_df`).
    - `compute_soc_topk_metrics(df_meta: pd.DataFrame, probs: np.ndarray, daily_budget_frac: float = 0.005) -> dict` (`user_day_recall_at_budget`, `incident_recall_at_budget`, `median_detection_delay_days`, `avg_k_per_day`).
    - `compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float, df_meta: pd.DataFrame | None = None) -> dict` (`pr_auc`, `roc_auc`, `precision`, `recall`, `f1_pos`, `macro_f1`, `weighted_f1`, `fpr`, `confusion_matrix`, `per_scenario_recall`, `soc_metrics`).
    - `profile_inference_latency(predict_fn, X: np.ndarray, n_repeats: int = 10) -> float` (`ms / 1,000 user-days`).
  - `baselines.py`:
    - `tune_logistic_regression(X_train, y_train, X_val, y_val, max_fpr: float = 0.01, seed: int = 42) -> dict` (best model, best params, val tuning table, locked threshold, train time `s`, `val_pr_auc`).
    - `tune_lightgbm(X_train, y_train, X_val, y_val, max_fpr: float = 0.01, seed: int = 42) -> dict` (best model, best params, val tuning table, locked threshold, train time `s`, `val_pr_auc`).

- [ ] **Step 1: Write the failing tests in `tests/test_baselines_and_metrics.py`**

```python
import numpy as np
import pandas as pd
from insider_dlc.evaluation import select_operating_threshold, compute_soc_topk_metrics, compute_classification_metrics, profile_inference_latency
from insider_dlc.baselines import tune_logistic_regression, tune_lightgbm


def test_threshold_calibration_respects_fpr_cap_and_handles_flat_scores():
    rng = np.random.default_rng(0)
    y = np.zeros(5000, dtype=int)
    y[:10] = 1  # 0.2% prevalence
    probs = np.concatenate([rng.uniform(0.15, 0.45, 10), rng.uniform(0.0, 0.12, 4990)])
    res = select_operating_threshold(y, probs, max_fpr=0.01)
    assert res["val_fpr"] <= 0.01
    assert res["val_recall"] > res["naive_05_metrics"]["recall"]  # naive 0.5 catches 0!
    flat = select_operating_threshold(y, np.full_like(probs, 0.1), max_fpr=0.01)
    assert np.isfinite(flat["threshold"]) and flat["val_fpr"] <= 0.01


def test_soc_topk_scales_proportionally_including_sparse_weekend():
    meta = pd.DataFrame([
        # Weekday: 200 active users -> K = max(1, round(0.005*200)) = 1
        *[{"user_id": f"U{i}", "date": pd.Timestamp("2010-08-02"), "y": int(i == 0), "scenario": int(i == 0)} for i in range(200)],
        # Weekend: 20 active users -> K = max(1, round(0.005*20)) = 1
        *[{"user_id": f"U{i}", "date": pd.Timestamp("2010-08-07"), "y": int(i == 0), "scenario": int(i == 0)} for i in range(20)],
    ])
    probs = np.where(meta["user_id"] == "U0", 0.99, 0.01)
    soc = compute_soc_topk_metrics(meta, probs, daily_budget_frac=0.005)
    assert soc["user_day_recall_at_budget"] == 1.0
    assert soc["incident_recall_at_budget"] == 1.0
    assert soc["median_detection_delay_days"] == 0.0


def test_classical_baselines_tune_and_profile_cleanly():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(600, 10)).astype(np.float32)
    y_tr = np.zeros(600, dtype=int); y_tr[:15] = 1; X_tr[:15, 0] += 3.5
    X_va = rng.normal(size=(300, 10)).astype(np.float32)
    y_va = np.zeros(300, dtype=int); y_va[:8] = 1; X_va[:8, 0] += 3.5
    lr_res = tune_logistic_regression(X_tr, y_tr, X_va, y_va, c_grid=(0.1, 1.0))
    lgb_res = tune_lightgbm(X_tr, y_tr, X_va, y_va, grid_override=[{"max_depth": 4, "min_child_samples": 20, "learning_rate": 0.08, "scale_pos_weight": 5.0}])
    for res in (lr_res, lgb_res):
        p_va = res["model"].predict_proba(X_va)[:, 1]
        metrics = compute_classification_metrics(y_va, p_va, res["threshold"])
        assert metrics["pr_auc"] > 0.7
        lat = profile_inference_latency(lambda x: res["model"].predict_proba(x)[:, 1], X_va, n_repeats=3)
        assert lat > 0.0 and np.isfinite(lat)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_baselines_and_metrics.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/insider_dlc/evaluation.py` (metrics/threshold/latency) and `src/insider_dlc/baselines.py`**

- `evaluation.py`: Vectorized `select_operating_threshold` using `precision_recall_curve` + `roc_curve` threshold candidates maximizing F1 under `FPR <= max_fpr` (with clean fallback to `max(probs) + 1e-6` when scores are flat), `compute_soc_topk_metrics`, `compute_classification_metrics`, `profile_inference_latency`.
- `baselines.py`: `tune_logistic_regression` (grid `C ∈ {0.001, 0.01, 0.1, 1.0, 10.0}` × `class_weight ∈ {"balanced", None}`), `tune_lightgbm` (`max_depth ∈ {4, 6, 8}`, `min_child_samples ∈ {20, 50, 100}`, `learning_rate ∈ {0.03, 0.08}`, `scale_pos_weight ∈ {1.0, sqrt(neg/pos), neg/pos}`, early stopping on Val `average_precision`, fixed `n_jobs=4` for reproducible timing).

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\pytest.exe tests/test_baselines_and_metrics.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/insider_dlc/evaluation.py src/insider_dlc/baselines.py tests/test_baselines_and_metrics.py
git commit -m "feat: implement evaluation metrics, validation thresholding, SOC Top-K, and classical baselines"
```

---

### Task 5: Custom PyTorch `ResidualBehavioralMLP`, Imbalance Loss Engineering, Temperature Scaling & Multi-Seed Runner

**Files:**
- Create: `src/insider_dlc/mlp.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Consumes: `evaluation.py` (`select_operating_threshold`, `compute_classification_metrics`, `profile_inference_latency`), `config.py` (`SEEDS`).
- Produces:
  - `BinaryFocalLossWithLogits(alpha: float = 0.75, gamma: float = 2.0)`
  - `ResidualBehavioralMLP(in_dim: int, hidden_dim: int = 256, bottleneck_dim: int = 128, num_blocks: int = 2, head_dim: int = 64, dropout: float = 0.2)` with `.count_parameters() -> int`.
  - `TemperatureScaler` with `.fit(val_logits: np.ndarray, y_val: np.ndarray) -> self`, `.predict_proba(logits: np.ndarray) -> np.ndarray`, `temperature: float`.
  - `compute_ece_and_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> dict` (`ece`, `brier`, `bin_conf`, `bin_acc`, `bin_counts`).
  - `train_single_mlp(X_train, y_train, X_val, y_val, *, loss_type: str, pos_weight: float | None, focal_alpha: float, focal_gamma: float, lr: float, weight_decay: float, dropout: float, batch_size: int = 1024, max_epochs: int = 40, patience: int = 8, seed: int = 42, device: str | None = None) -> dict` (restores best Val PR-AUC checkpoint, fits `TemperatureScaler` on Val logits, locks Val threshold, returns model, history, timings).
  - `tune_and_run_multiseed_mlp(X_train, y_train, X_val, y_val, X_test, y_test, df_test_meta, seeds: tuple[int, ...] = SEEDS, max_fpr: float = 0.01) -> dict`.

- [ ] **Step 1: Write the failing tests in `tests/test_models.py`**

```python
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from insider_dlc.mlp import BinaryFocalLossWithLogits, ResidualBehavioralMLP, TemperatureScaler, compute_ece_and_brier, train_single_mlp


def test_residual_mlp_shapes_params_and_seed_determinism():
    torch.manual_seed(42)
    m1 = ResidualBehavioralMLP(in_dim=40)
    torch.manual_seed(42)
    m2 = ResidualBehavioralMLP(in_dim=40)
    x = torch.randn(32, 40)
    out1, out2 = m1(x), m2(x)
    assert out1.shape == (32,)
    assert torch.allclose(out1, out2)
    assert m1.count_parameters() > 50_000
    out1.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m1.parameters())


def test_focal_loss_matches_bce_when_gamma_zero():
    logits = torch.tensor([-2.0, 0.0, 2.5], dtype=torch.float32)
    targets = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32)
    focal = BinaryFocalLossWithLogits(alpha=0.5, gamma=0.0)(logits, targets)
    bce = 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    assert torch.isclose(focal, bce, atol=1e-6)


def test_temperature_scaler_preserves_pr_auc_and_improves_or_matches_brier():
    rng = np.random.default_rng(1)
    y = np.zeros(1000, dtype=int); y[:20] = 1
    logits = np.where(y == 1, rng.normal(4.0, 1.0, 1000), rng.normal(-1.5, 1.0, 1000))  # shifted like pos_weight
    raw_p = 1.0 / (1.0 + np.exp(-logits))
    scaler = TemperatureScaler().fit(logits, y)
    cal_p = scaler.predict_proba(logits)
    assert np.isclose(average_precision_score(y, raw_p), average_precision_score(y, cal_p), atol=1e-6)
    raw_cal = compute_ece_and_brier(y, raw_p)
    new_cal = compute_ece_and_brier(y, cal_p)
    assert new_cal["brier"] <= raw_cal["brier"] + 1e-6


def test_train_single_mlp_restores_best_val_pr_auc_checkpoint():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(800, 16)).astype(np.float32)
    y_tr = np.zeros(800, dtype=int); y_tr[:20] = 1; X_tr[:20, :3] += 2.5
    X_va = rng.normal(size=(400, 16)).astype(np.float32)
    y_va = np.zeros(400, dtype=int); y_va[:10] = 1; X_va[:10, :3] += 2.5
    run = train_single_mlp(X_tr, y_tr, X_va, y_va, loss_type="weighted_bce", pos_weight=10.0, focal_alpha=0.75, focal_gamma=2.0, lr=3e-3, weight_decay=1e-3, dropout=0.2, batch_size=128, max_epochs=10, patience=4, seed=42, device="cpu")
    assert run["best_val_pr_auc"] >= run["history"]["val_pr_auc"][-1] - 1e-6
    assert run["best_val_pr_auc"] > 0.7
    assert run["train_time_s"] > 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_models.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'insider_dlc.mlp'`).

- [ ] **Step 3: Implement `src/insider_dlc/mlp.py`**

Implement `BinaryFocalLossWithLogits`, `ResidualBottleneckBlock`, `ResidualBehavioralMLP`, `TemperatureScaler` (strictly monotonic affine logit calibration `z_cal = z / T + b` with `T > 0` fitted on Validation logits via L-BFGS minimizing NLL, correcting both `pos_weight` prior shift `b` and overconfidence `T` while strictly preserving PR-AUC), `compute_ece_and_brier`, `train_single_mlp` (CUDA + CPU timing, 3-epoch linear warmup + CosineAnnealingLR, gradient clipping `max_norm=2.0`, best-Val-PR-AUC checkpoint restore), and `tune_and_run_multiseed_mlp`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\pytest.exe tests/test_models.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/insider_dlc/mlp.py tests/test_models.py
git commit -m "feat: implement ResidualBehavioralMLP, focal/weighted BCE losses, calibration, and multi-seed runner"
```

---

### Task 6: Regime-Shift Stress-Tests, Forensic Error Analysis, Publication Figures & End-to-End Execution on Real CERT r4.2

**Files:**
- Modify: `src/insider_dlc/evaluation.py` (add stress-tests, error-case extractor, figure suite)
- Create: `scripts/run_all.py`
- Test: `tests/test_stress_and_errors.py`

**Interfaces:**
- Consumes: `data_download.py`, `features.py`, `splits.py`, `baselines.py`, `mlp.py`.
- Produces:
  - `evaluation.py` additions:
    - `run_zero_shot_sc3_stress_test(df, sc3_clusters, best_lr_params, best_lgb_params, best_mlp_cfg, seed=42, max_fpr=0.01) -> dict` (natural-prevalence 8-day view + full 40-day cohort + 1,000-resample prevalence-matched bootstrap PR-AUC).
    - `run_temporal_and_overtime_surge_stress_test(splits, prep, models_dict, thresholds_dict, deltas=(0.0, 0.5, 1.0, 1.5, 2.0)) -> dict` (Early vs Late Test slice + raw-count causal overtime surge recomputing ratios & z-deviations against fixed historical baselines!).
    - `extract_forensic_error_cases(test_df, probs_dict, thresholds_dict) -> dict` (4 real Test cases: FN stealthy/rare insider, FP high-volume benign overtime/power-user burst, MLP vs LightGBM disagreement, multi-day insider risk trajectory).
    - `generate_all_figures(artifacts: dict, figures_dir: Path = FIGURES_DIR) -> list[Path]`.
  - `scripts/run_all.py`: Full CLI pipeline executing download → causal feature build → EDA/leakage/split audits → baselines → PyTorch MLP tuning & 3-seed runs → both regime-shift stress-tests → forensic error cases → all figures → saving `reports/metrics_summary.json` and `reports/error_cases.json`.

- [ ] **Step 1: Write the failing tests in `tests/test_stress_and_errors.py`**

```python
import numpy as np
import pandas as pd
from insider_dlc import config
from insider_dlc.evaluation import extract_forensic_error_cases, apply_overtime_surge_raw


def test_overtime_surge_preserves_zero_delta_and_monotonically_raises_after_hours():
    df = pd.DataFrame({
        "after_hours_logon_count": [0.0, 1.0],
        "after_hours_email_count": [0.0, 2.0],
        "file_copy_count": [1.0, 3.0],
        "after_hours_file_count": [0.0, 1.0],
        "logon_count": [2.0, 3.0],
        "email_sent_count": [4.0, 5.0],
        "usb_connect_count": [0.0, 1.0],
        "after_hours_usb_count": [0.0, 0.0],
        "after_hours_event_ratio": [0.0, 0.4],
        "usb_x_after_hours_flag": [0.0, 1.0],
        "usb_x_file_x_after_hours_flag": [0.0, 1.0],
        "z_14d_after_hours_logon_count": [0.0, 1.0],
        "z_14d_file_copy_count": [0.0, 0.5],
        "z_14d_logon_count": [0.0, 0.0],
        "z_14d_email_sent_count": [0.0, 0.0],
        "hist_med_14d_after_hours_logon_count": [0.0, 0.0],
        "hist_mad_14d_after_hours_logon_count": [0.0, 0.0],
        "hist_med_14d_file_copy_count": [1.0, 1.0],
        "hist_mad_14d_file_copy_count": [0.0, 0.0],
        "hist_med_14d_logon_count": [2.0, 2.0],
        "hist_mad_14d_logon_count": [0.0, 0.0],
        "hist_med_14d_email_sent_count": [4.0, 4.0],
        "hist_mad_14d_email_sent_count": [0.0, 0.0],
    })
    stds = {"after_hours_logon_count": 1.0, "after_hours_email_count": 2.0, "file_copy_count": 2.0, "after_hours_file_count": 1.0}
    d0 = apply_overtime_surge_raw(df, stds, delta=0.0)
    d2 = apply_overtime_surge_raw(df, stds, delta=2.0)
    pd.testing.assert_frame_equal(df[d0.columns], d0)
    assert (d2["after_hours_logon_count"] > d0["after_hours_logon_count"]).all()
    assert (d2["z_14d_after_hours_logon_count"] > d0["z_14d_after_hours_logon_count"]).all()


def test_extract_forensic_error_cases_returns_all_four_archetypes():
    test_df = pd.DataFrame([
        {"user_id": "U_FN", "date": pd.Timestamp("2010-10-01"), "y": 1, "scenario": 3, "role": "ITAdmin", "after_hours_logon_count": 0, "usb_connect_count": 0, "file_copy_count": 1, "email_external_count": 0, "z_14d_usb_connect_count": 0.0, "z_14d_after_hours_logon_count": 0.0},
        {"user_id": "U_FP", "date": pd.Timestamp("2010-10-02"), "y": 0, "scenario": 0, "role": "ITAdmin", "after_hours_logon_count": 6, "usb_connect_count": 5, "file_copy_count": 20, "email_external_count": 3, "z_14d_usb_connect_count": 6.0, "z_14d_after_hours_logon_count": 5.0},
        {"user_id": "U_DIS", "date": pd.Timestamp("2010-10-03"), "y": 1, "scenario": 2, "role": "Salesman", "after_hours_logon_count": 2, "usb_connect_count": 2, "file_copy_count": 5, "email_external_count": 4, "z_14d_usb_connect_count": 2.5, "z_14d_after_hours_logon_count": 2.0},
        {"user_id": "U_DIS", "date": pd.Timestamp("2010-10-04"), "y": 1, "scenario": 2, "role": "Salesman", "after_hours_logon_count": 3, "usb_connect_count": 4, "file_copy_count": 8, "email_external_count": 5, "z_14d_usb_connect_count": 4.0, "z_14d_after_hours_logon_count": 3.0},
    ])
    probs = {"logreg": np.array([0.01, 0.90, 0.30, 0.70]), "lightgbm": np.array([0.02, 0.85, 0.10, 0.80]), "mlp": np.array([0.03, 0.88, 0.75, 0.92])}
    th = {"logreg": 0.5, "lightgbm": 0.5, "mlp": 0.5}
    cases = extract_forensic_error_cases(test_df, probs, th)
    assert set(cases.keys()) >= {"false_negative", "false_positive", "mlp_vs_tree_disagreement", "insider_trajectory"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_stress_and_errors.py -v`
Expected: FAIL (`ImportError`).

- [ ] **Step 3: Implement stress-tests, forensic error extraction, figure generator, and `scripts/run_all.py`**

Also ensure `features.py` saves the auxiliary non-feature `hist_med_14d_*` and `hist_mad_14d_*` baseline columns inside `user_days.parquet` (strictly excluded from `NUMERIC_FEATURES`) so `apply_overtime_surge_raw` recomputes exact causal z-deviations against fixed historical baselines in <1s!

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\pytest.exe tests/test_stress_and_errors.py -v`
Expected: 2 passed.

- [ ] **Step 5: Execute `scripts/run_all.py` end-to-end on real CMU SEI CERT r4.2 data**

Run: `.\.venv\Scripts\python.exe scripts/run_all.py`
Expected: Downloads ~1.65 GB CERT r4.2 cleanly, builds `data/processed/user_days.parquet`, executes Parts A–D on GTX 1650, prints exact 3-seed Test PR-AUC/F1/FPR/latency tables, saves `reports/metrics_summary.json`, `reports/error_cases.json`, and all high-DPI PNG figures under `reports/figures/`. Inspect real metrics carefully—if Validation PR-AUC or calibration reveals an opportunity for cleaner feature engineering or hyperparameter tuning (strictly on Validation!), refine and re-run cleanly.

- [ ] **Step 6: Commit**

```powershell
git add src/insider_dlc/evaluation.py src/insider_dlc/features.py scripts/run_all.py tests/test_stress_and_errors.py reports/
git commit -m "feat: add regime-shift stress tests, error forensics, figures, and real CERT r4.2 results"
```

---

### Task 7: Live-Executing Submission Notebook, `README.md`, `ORAL_DEFENSE_NOTES.md` & Full Verification Gate

**Files:**
- Create: `notebooks/DLC_Assignment1_Insider_Threat_Detection.ipynb`
- Create: `README.md`
- Create: `ORAL_DEFENSE_NOTES.md`

**Interfaces:**
- Consumes: All modules in `src/insider_dlc/`, cached `data/processed/user_days.parquet`, and verified real outputs in `reports/`.
- Produces: Fully executed English submission notebook (`notebooks/DLC_Assignment1_Insider_Threat_Detection.ipynb`), complete `README.md` (with Rubric Mapping, Hardware Constraints, Reproduction Commands, References & GenAI Disclosure), and `ORAL_DEFENSE_NOTES.md`.

- [ ] **Step 1: Author `notebooks/DLC_Assignment1_Insider_Threat_Detection.ipynb`**

Build the complete structured English notebook programmatically via `nbformat` so JSON/metadata is spotless, covering Title/Team/Rubric Table, Part A (EDA + Observability + Leakage Audit Table + Zero-Overlap Proofs + Split Shift), Part B (Logistic Regression & LightGBM Tuning + Latency), Part C (`ResidualBehavioralMLP` + Weighted BCE vs Focal Loss + 3-Seed Learning Curves + Temperature/Platt Calibration + Validation Threshold Sweep vs Naive 0.5), Part D (3-Seed Benchmark Table + All-Source Ceiling Sensitivity + Stress-Test 1 Zero-Shot Sc3 + Stress-Test 2 Temporal Drift & Overtime Surge + Confusion Matrices + 4 Deep Forensic Error Analyses), and Academic Integrity / References / GenAI Disclosure.

- [ ] **Step 2: Execute the notebook end-to-end live via `nbconvert`**

Run: `.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/DLC_Assignment1_Insider_Threat_Detection.ipynb`
Expected: Exit code `0`, zero cell exceptions, all tables and inline figures rendered cleanly from real live execution.

- [ ] **Step 3: Author `README.md` and `ORAL_DEFENSE_NOTES.md`**

Populate `README.md` and `ORAL_DEFENSE_NOTES.md` strictly with the verified empirical numbers from `reports/metrics_summary.json` and `reports/error_cases.json` (zero estimated numbers).

- [ ] **Step 4: Run full verification gate (`pytest` + notebook output & visual figure inspection + `git status`)**

Run: `.\.venv\Scripts\pytest.exe -v`
Expected: 100% tests pass, all figures visually inspected via `read_file`, zero untracked junk or raw CSVs staged in Git.

- [ ] **Step 5: Commit**

```powershell
git add notebooks/DLC_Assignment1_Insider_Threat_Detection.ipynb README.md ORAL_DEFENSE_NOTES.md
git commit -m "docs: add executed Assignment 1 submission notebook, README, and oral defense notes"
```
