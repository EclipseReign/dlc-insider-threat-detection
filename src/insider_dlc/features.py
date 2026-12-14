"""Ground-truth answer parsing, chunked metadata-only log ingestion, and causal feature engineering."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from insider_dlc.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    RAW_DIR,
    ROLLING_30D_TARGETS,
    ROLLING_EPS,
    ROLLING_Z_TARGETS,
)

INTERNAL_DOMAIN = "@dtaa.com"
OBSERVABLE_SOURCES = {"logon", "device", "file", "email"}


@dataclass
class AnswerAudit:
    observable_labels: pd.DataFrame
    all_source_labels: pd.DataFrame
    sc3_clusters: dict[str, list[str]]
    user_scenarios: dict[str, int]
    observability_summary: dict


def _parse_cert_date_str(s: str) -> pd.Timestamp:
    """Parse CERT date strings like '07/02/2010 14:00:00' or '07/02/2010' to normalized date."""
    token = s.strip().split(" ")[0]
    return pd.to_datetime(token, format="%m/%d/%Y")


def parse_answers(raw_dir: Path = RAW_DIR) -> AnswerAudit:
    """Parse official CERT r4.2 answers into observable (4-source) and all-source user-day labels."""
    ans_dir = raw_dir / "answers"
    insiders_path = ans_dir / "insiders.csv"
    with insiders_path.open("r", encoding="utf-8", errors="replace") as f:
        r42_rows = [r for r in csv.DictReader(f) if str(r.get("dataset", "")).strip() == "4.2"]

    perpetrator_scenario: dict[str, int] = {
        r["user"].strip(): int(r["scenario"].strip()) for r in r42_rows
    }

    obs_records: dict[tuple[str, pd.Timestamp], tuple[int, bool]] = {}
    all_records: dict[tuple[str, pd.Timestamp], int] = {}
    sc3_supervisor_to_admins: dict[str, set[str]] = {}
    summary: dict[str, dict] = {}

    for sc in (1, 2, 3):
        sc_dir = ans_dir / f"r4.2-{sc}"
        files = sorted(sc_dir.glob("*.csv")) if sc_dir.is_dir() else []
        ev_counts: Counter = Counter()
        sc_all_uds: set[tuple[str, pd.Timestamp]] = set()
        sc_obs_uds: set[tuple[str, pd.Timestamp]] = set()
        sc_perp_uds: set[tuple[str, pd.Timestamp]] = set()
        sc_victim_uds: set[tuple[str, pd.Timestamp]] = set()
        sc_victims: set[str] = set()

        for fp in files:
            # Track perpetrators & victims inside each incident file
            file_perps: set[str] = set()
            file_victims: set[str] = set()
            with fp.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.split(",")
                    if len(parts) < 4:
                        continue
                    etype = parts[0].strip().lower()
                    if etype not in {"logon", "device", "file", "email", "http"}:
                        continue
                    dt = _parse_cert_date_str(parts[2])
                    usr = parts[3].strip()
                    key = (usr, dt)
                    ev_counts[etype] += 1
                    sc_all_uds.add(key)
                    all_records[key] = sc

                    is_victim = usr not in perpetrator_scenario
                    if is_victim:
                        file_victims.add(usr)
                        sc_victims.add(usr)
                        sc_victim_uds.add(key)
                    else:
                        file_perps.add(usr)
                        sc_perp_uds.add(key)

                    if etype in OBSERVABLE_SOURCES:
                        sc_obs_uds.add(key)
                        prev = obs_records.get(key)
                        # Prefer perpetrator flag if somehow both
                        obs_records[key] = (sc, is_victim if prev is None else (prev[1] and is_victim))

            if sc == 3 and file_victims:
                for vic in file_victims:
                    sc3_supervisor_to_admins.setdefault(vic, set()).update(file_perps)

        summary[f"scenario_{sc}"] = {
            "incident_files": len(files),
            "event_counts": dict(ev_counts),
            "total_official_user_days": len(sc_all_uds),
            "observable_user_days": len(sc_obs_uds),
            "http_only_user_days": len(sc_all_uds - sc_obs_uds),
            "perpetrator_user_days": len(sc_perp_uds),
            "compromised_victim_user_days": len(sc_victim_uds),
            "compromised_victim_accounts": sorted(sc_victims),
        }

    obs_df = pd.DataFrame(
        [
            {"user_id": u, "date": d, "y": 1, "scenario": sc, "is_compromised_victim": vic}
            for (u, d), (sc, vic) in sorted(obs_records.items())
        ]
    )
    if obs_df.empty:
        obs_df = pd.DataFrame(columns=["user_id", "date", "y", "scenario", "is_compromised_victim"])

    all_df = pd.DataFrame(
        [
            {"user_id": u, "date": d, "y_all_sources": 1, "scenario_all": sc}
            for (u, d), sc in sorted(all_records.items())
        ]
    )
    if all_df.empty:
        all_df = pd.DataFrame(columns=["user_id", "date", "y_all_sources", "scenario_all"])

    sc3_clusters = {
        vic: [vic] + sorted(admins) for vic, admins in sorted(sc3_supervisor_to_admins.items())
    }
    # User -> scenario map (includes compromised supervisors as scenario 3)
    user_scenarios = dict(perpetrator_scenario)
    for vic in sc3_clusters:
        user_scenarios[vic] = 3

    summary["totals"] = {
        "total_perpetrators": len(perpetrator_scenario),
        "total_compromised_victims": len(sc3_clusters),
        "total_official_user_days": len(all_records),
        "total_observable_user_days": len(obs_records),
        "total_http_only_user_days": len(set(all_records) - set(obs_records)),
    }

    return AnswerAudit(
        observable_labels=obs_df,
        all_source_labels=all_df,
        sc3_clusters=sc3_clusters,
        user_scenarios=user_scenarios,
        observability_summary=summary,
    )


def _pc_count_dict_map(df: pd.DataFrame) -> dict[tuple[str, pd.Timestamp], dict[str, int]]:
    """Aggregate (user_id, date, pc) event counts into lookup dict[(user_id, date)] -> {pc: count}."""
    if df.empty:
        return {}
    counts = df.groupby(["user", "date", "pc"], sort=False).size()
    result: dict[tuple[str, pd.Timestamp], dict[str, int]] = {}
    for (u, d, pc), cnt in counts.items():
        result.setdefault((u, d), {})[pc] = int(cnt)
    return result


def _merge_pc_dicts(
    *dicts: dict[tuple[str, pd.Timestamp], dict[str, int]]
) -> dict[tuple[str, pd.Timestamp], dict[str, int]]:
    merged: dict[tuple[str, pd.Timestamp], dict[str, int]] = {}
    for src in dicts:
        for k, pc_map in src.items():
            dst = merged.setdefault(k, {})
            for pc, cnt in pc_map.items():
                dst[pc] = dst.get(pc, 0) + cnt
    return merged


def _ingest_logon(path: Path) -> tuple[pd.DataFrame, dict, dict]:
    df = pd.read_csv(path, usecols=["id", "date", "user", "pc", "activity"])
    raw_audit = {
        "rows": int(len(df)),
        "duplicate_event_ids": int(df["id"].duplicated().sum()),
        "nan_cells": int(df.isna().sum().sum()),
        "unique_users": int(df["user"].nunique()),
        "unique_pcs": int(df["pc"].nunique()),
    }
    ts = pd.to_datetime(df["date"], format="%m/%d/%Y %H:%M:%S")
    df["ts"] = ts
    df["date"] = ts.dt.normalize()
    hour_float = ts.dt.hour + ts.dt.minute / 60.0
    df["hour_float"] = hour_float
    is_logon = df["activity"].eq("Logon")
    is_after = (ts.dt.hour < 8) | (ts.dt.hour >= 18)
    is_night = (ts.dt.hour < 6) | (ts.dt.hour >= 22)
    is_weekend = ts.dt.day_of_week >= 5

    df["is_logon"] = is_logon.astype(np.int32)
    df["is_logoff"] = df["activity"].eq("Logoff").astype(np.int32)
    df["after_logon"] = (is_logon & is_after).astype(np.int32)
    df["night_logon"] = (is_logon & is_night).astype(np.int32)
    df["weekend_logon"] = (is_logon & is_weekend).astype(np.int32)
    df["logon_hour"] = np.where(is_logon, hour_float, np.nan)

    agg = (
        df.groupby(["user", "date"], sort=False)
        .agg(
            logon_count=("is_logon", "sum"),
            logoff_count=("is_logoff", "sum"),
            after_hours_logon_count=("after_logon", "sum"),
            night_logon_count=("night_logon", "sum"),
            weekend_logon_count=("weekend_logon", "sum"),
            unique_pcs_logon=("pc", "nunique"),
            first_logon_hour=("logon_hour", "min"),
            last_activity_hour=("hour_float", "max"),
            _min_hour=("hour_float", "min"),
        )
        .reset_index()
    )
    agg["active_span_hours"] = (agg["last_activity_hour"] - agg["_min_hour"]).clip(lower=0.0)
    agg = agg.drop(columns=["_min_hour"]).rename(columns={"user": "user_id"})

    logon_only = df.loc[is_logon, ["user", "date", "pc"]]
    pc_counts = _pc_count_dict_map(logon_only)
    raw_audit["date_min"] = str(df["date"].min().date())
    raw_audit["date_max"] = str(df["date"].max().date())
    return agg, pc_counts, raw_audit


def _ingest_device(path: Path) -> tuple[pd.DataFrame, dict, dict]:
    df = pd.read_csv(path, usecols=["id", "date", "user", "pc", "activity"])
    raw_audit = {
        "rows": int(len(df)),
        "duplicate_event_ids": int(df["id"].duplicated().sum()),
        "nan_cells": int(df.isna().sum().sum()),
        "unique_users": int(df["user"].nunique()),
        "unique_pcs": int(df["pc"].nunique()),
    }
    ts = pd.to_datetime(df["date"], format="%m/%d/%Y %H:%M:%S")
    df["date"] = ts.dt.normalize()
    is_conn = df["activity"].eq("Connect")
    is_after = (ts.dt.hour < 8) | (ts.dt.hour >= 18)
    is_weekend = ts.dt.day_of_week >= 5

    df["is_conn"] = is_conn.astype(np.int32)
    df["is_disc"] = df["activity"].eq("Disconnect").astype(np.int32)
    df["after_usb"] = (is_conn & is_after).astype(np.int32)
    df["weekend_usb"] = (is_conn & is_weekend).astype(np.int32)

    agg = (
        df.groupby(["user", "date"], sort=False)
        .agg(
            usb_connect_count=("is_conn", "sum"),
            usb_disconnect_count=("is_disc", "sum"),
            after_hours_usb_count=("after_usb", "sum"),
            weekend_usb_count=("weekend_usb", "sum"),
        )
        .reset_index()
        .rename(columns={"user": "user_id"})
    )
    pc_counts = _pc_count_dict_map(df.loc[is_conn, ["user", "date", "pc"]])
    return agg, pc_counts, raw_audit


def _ingest_file(path: Path) -> tuple[pd.DataFrame, dict, dict]:
    # Strictly omit 'content' column on read (metadata-only privacy)
    df = pd.read_csv(path, usecols=["id", "date", "user", "pc", "filename"])
    raw_audit = {
        "rows": int(len(df)),
        "duplicate_event_ids": int(df["id"].duplicated().sum()),
        "nan_cells": int(df.isna().sum().sum()),
        "unique_users": int(df["user"].nunique()),
        "unique_pcs": int(df["pc"].nunique()),
    }
    ts = pd.to_datetime(df["date"], format="%m/%d/%Y %H:%M:%S")
    df["date"] = ts.dt.normalize()
    is_after = (ts.dt.hour < 8) | (ts.dt.hour >= 18)
    is_weekend = ts.dt.day_of_week >= 5

    ext = df["filename"].fillna("").str.lower().str.rsplit(".", n=1).str[-1]
    df["ext"] = ext
    df["one"] = np.int32(1)
    df["after_file"] = is_after.astype(np.int32)
    df["weekend_file"] = is_weekend.astype(np.int32)
    df["is_doc_pdf"] = ext.isin({"doc", "docx", "pdf"}).astype(np.int32)
    df["is_exe"] = ext.eq("exe").astype(np.int32)
    df["is_zip"] = ext.isin({"zip", "rar", "7z", "tar", "gz"}).astype(np.int32)

    agg = (
        df.groupby(["user", "date"], sort=False)
        .agg(
            file_copy_count=("one", "sum"),
            after_hours_file_count=("after_file", "sum"),
            weekend_file_count=("weekend_file", "sum"),
            unique_file_ext_count=("ext", "nunique"),
            file_doc_pdf_count=("is_doc_pdf", "sum"),
            file_exe_count=("is_exe", "sum"),
            file_zip_count=("is_zip", "sum"),
        )
        .reset_index()
        .rename(columns={"user": "user_id"})
    )
    pc_counts = _pc_count_dict_map(df[["user", "date", "pc"]])
    return agg, pc_counts, raw_audit


def _count_email_recipients(to_s: pd.Series, cc_s: pd.Series, bcc_s: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract recipient counts, external recipient counts, external email flags, and BCC flags."""
    n = len(to_s)
    total_rec = np.zeros(n, dtype=np.int32)
    ext_rec = np.zeros(n, dtype=np.int32)
    has_ext = np.zeros(n, dtype=np.int32)
    has_bcc = np.zeros(n, dtype=np.int32)

    to_vals = to_s.fillna("").tolist()
    cc_vals = cc_s.fillna("").tolist()
    bcc_vals = bcc_s.fillna("").tolist()

    for i, (t, c, b) in enumerate(zip(to_vals, cc_vals, bcc_vals)):
        if b:
            has_bcc[i] = 1
        rec_count = 0
        ext_count = 0
        for field in (t, c, b):
            if not field:
                continue
            for addr in field.split(";"):
                addr_s = addr.strip().lower()
                if not addr_s:
                    continue
                rec_count += 1
                if not addr_s.endswith(INTERNAL_DOMAIN):
                    ext_count += 1
        total_rec[i] = rec_count
        ext_rec[i] = ext_count
        if ext_count > 0:
            has_ext[i] = 1
    return total_rec, ext_rec, has_ext, has_bcc


def _ingest_email_chunked(path: Path, chunksize: int = 250_000) -> tuple[pd.DataFrame, dict, dict]:
    """Stream email.csv in chunks, strictly dropping 'content' at CSV parser level."""
    usecols = ["id", "date", "user", "pc", "to", "cc", "bcc", "size", "attachments"]
    chunk_aggs: list[pd.DataFrame] = []
    email_pc_counts: dict[tuple[str, pd.Timestamp], dict[str, int]] = {}
    total_rows = 0
    nan_cells = 0
    seen_ids: set[str] = set()
    dup_ids = 0
    users_seen: set[str] = set()
    pcs_seen: set[str] = set()

    reader = pd.read_csv(
        path,
        usecols=usecols,
        chunksize=chunksize,
        dtype={"id": "string", "date": "string", "user": "string", "pc": "string", "to": "string", "cc": "string", "bcc": "string"},
        low_memory=False,
    )
    for chunk in reader:
        total_rows += len(chunk)
        # Exclude intentionally sparse cc/bcc empty fields from raw corruption NaN count? No, report exact NaNs honestly!
        nan_cells += int(chunk[["id", "date", "user", "pc", "size", "attachments"]].isna().sum().sum())
        ids = chunk["id"].dropna().tolist()
        before = len(seen_ids)
        seen_ids.update(ids)
        dup_ids += len(ids) - (len(seen_ids) - before)
        users_seen.update(chunk["user"].dropna().unique().tolist())
        pcs_seen.update(chunk["pc"].dropna().unique().tolist())

        ts = pd.to_datetime(chunk["date"], format="%m/%d/%Y %H:%M:%S")
        chunk["date_norm"] = ts.dt.normalize()
        is_after = ((ts.dt.hour < 8) | (ts.dt.hour >= 18)).astype(np.int32)
        is_weekend = (ts.dt.day_of_week >= 5).astype(np.int32)

        tot_rec, ext_rec, has_ext, has_bcc = _count_email_recipients(chunk["to"], chunk["cc"], chunk["bcc"])
        att = pd.to_numeric(chunk["attachments"], errors="coerce").fillna(0).astype(np.int32)
        size = pd.to_numeric(chunk["size"], errors="coerce").fillna(0.0).astype(np.float64)

        work = pd.DataFrame(
            {
                "user": chunk["user"].astype(str).to_numpy(),
                "date": chunk["date_norm"].to_numpy(),
                "pc": chunk["pc"].astype(str).to_numpy(),
                "email_sent_count": np.ones(len(chunk), dtype=np.int32),
                "after_hours_email_count": is_after.to_numpy(),
                "weekend_email_count": is_weekend.to_numpy(),
                "email_total_recipients": tot_rec,
                "email_max_recipients": tot_rec,
                "email_external_count": has_ext,
                "email_external_recipient_count": ext_rec,
                "email_bcc_count": has_bcc,
                "email_total_attachments": att.to_numpy(),
                "email_external_with_attach_count": ((has_ext > 0) & (att.to_numpy() > 0)).astype(np.int32),
                "email_total_size_bytes": size.to_numpy(),
            }
        )
        c_agg = (
            work.groupby(["user", "date"], sort=False)
            .agg(
                email_sent_count=("email_sent_count", "sum"),
                after_hours_email_count=("after_hours_email_count", "sum"),
                weekend_email_count=("weekend_email_count", "sum"),
                email_total_recipients=("email_total_recipients", "sum"),
                email_max_recipients=("email_max_recipients", "max"),
                email_external_count=("email_external_count", "sum"),
                email_external_recipient_count=("email_external_recipient_count", "sum"),
                email_bcc_count=("email_bcc_count", "sum"),
                email_total_attachments=("email_total_attachments", "sum"),
                email_external_with_attach_count=("email_external_with_attach_count", "sum"),
                email_total_size_bytes=("email_total_size_bytes", "sum"),
            )
            .reset_index()
        )
        chunk_aggs.append(c_agg)

        pc_c = work.groupby(["user", "date", "pc"], sort=False).size()
        for (u, d, pc), cnt in pc_c.items():
            dst = email_pc_counts.setdefault((u, pd.Timestamp(d)), {})
            dst[pc] = dst.get(pc, 0) + int(cnt)

    full = pd.concat(chunk_aggs, ignore_index=True)
    agg = (
        full.groupby(["user", "date"], sort=False)
        .agg(
            email_sent_count=("email_sent_count", "sum"),
            after_hours_email_count=("after_hours_email_count", "sum"),
            weekend_email_count=("weekend_email_count", "sum"),
            email_total_recipients=("email_total_recipients", "sum"),
            email_max_recipients=("email_max_recipients", "max"),
            email_external_count=("email_external_count", "sum"),
            email_external_recipient_count=("email_external_recipient_count", "sum"),
            email_bcc_count=("email_bcc_count", "sum"),
            email_total_attachments=("email_total_attachments", "sum"),
            email_external_with_attach_count=("email_external_with_attach_count", "sum"),
            email_total_size_bytes=("email_total_size_bytes", "sum"),
        )
        .reset_index()
        .rename(columns={"user": "user_id"})
    )
    agg["email_mean_size_bytes"] = agg["email_total_size_bytes"] / agg["email_sent_count"].clip(lower=1)

    raw_audit = {
        "rows": int(total_rows),
        "duplicate_event_ids": int(dup_ids),
        "nan_cells_core_cols": int(nan_cells),
        "unique_users": int(len(users_seen)),
        "unique_pcs": int(len(pcs_seen)),
    }
    return agg, email_pc_counts, raw_audit


def load_ldap_history(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load all monthly LDAP CSV snapshots into a causal (user_id, ym, role, department) table."""
    frames: list[pd.DataFrame] = []
    for fp in sorted((raw_dir / "LDAP").glob("*.csv")):
        ym = fp.stem  # e.g. '2009-12'
        df = pd.read_csv(fp, usecols=["user_id", "role", "department"])
        df["ym"] = ym
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["role"] = out["role"].fillna("Unknown").astype(str)
    out["department"] = out["department"].fillna("Unknown").astype(str)
    return out


def aggregate_raw_logs(raw_dir: Path = RAW_DIR, email_chunksize: int = 250_000) -> tuple[pd.DataFrame, dict]:
    """Ingest logon, device, file, and metadata-only email CSVs into daily user-day counts."""
    logon_df, logon_pcs, logon_audit = _ingest_logon(raw_dir / "logon.csv")
    device_df, device_pcs, device_audit = _ingest_device(raw_dir / "device.csv")
    file_df, file_pcs, file_audit = _ingest_file(raw_dir / "file.csv")
    email_df, email_pcs, email_audit = _ingest_email_chunked(raw_dir / "email.csv", chunksize=email_chunksize)

    daily = logon_df.merge(device_df, on=["user_id", "date"], how="outer")
    daily = daily.merge(file_df, on=["user_id", "date"], how="outer")
    daily = daily.merge(email_df, on=["user_id", "date"], how="outer")

    # Fill count columns with 0 where a user had no events from that source on that day;
    # keep logon hour columns naturally NaN on logon-free active days for Part A NaN audit + Train-only imputer.
    hour_cols = {"first_logon_hour", "last_activity_hour", "active_span_hours"}
    for col in daily.columns:
        if col not in {"user_id", "date"} and col not in hour_cols:
            daily[col] = daily[col].fillna(0.0)

    all_pcs = _merge_pc_dicts(logon_pcs, device_pcs, file_pcs, email_pcs)
    keys = list(zip(daily["user_id"], daily["date"]))

    daily["logon_pcs_counts"] = [logon_pcs.get(k, {}) for k in keys]
    daily["usb_pcs_counts"] = [device_pcs.get(k, {}) for k in keys]
    daily["file_pcs_counts"] = [file_pcs.get(k, {}) for k in keys]
    daily["pcs_seen_today"] = [tuple(sorted(all_pcs.get(k, {}).keys())) for k in keys]
    daily["primary_pc_today"] = [
        max(all_pcs[k].items(), key=lambda kv: (kv[1], kv[0]))[0] if k in all_pcs and all_pcs[k] else "UNKNOWN"
        for k in keys
    ]

    raw_eda = {
        "logon": logon_audit,
        "device": device_audit,
        "file": file_audit,
        "email": email_audit,
        "total_raw_events": int(logon_audit["rows"] + device_audit["rows"] + file_audit["rows"] + email_audit["rows"]),
        "aggregated_user_days": int(len(daily)),
        "unique_users": int(daily["user_id"].nunique()),
    }
    return daily, raw_eda


def _rolling_median_mad_shifted(arr: np.ndarray, window: int = 14, min_periods: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal shifted rolling median and MAD over prior [i-window, i-1] entries."""
    n = len(arr)
    med = np.full(n, np.nan, dtype=np.float64)
    mad = np.full(n, np.nan, dtype=np.float64)
    if n <= min_periods:
        return med, mad

    # Early partial windows [0..i-1] for i in [min_periods, min(window, n))
    partial_end = min(window, n)
    for i in range(min_periods, partial_end):
        seg = arr[:i]
        m = np.median(seg)
        med[i] = m
        mad[i] = np.median(np.abs(seg - m))

    # Full sliding windows [i-window .. i-1] for i in [window, n)
    if n > window:
        win = sliding_window_view(arr[:-1], window_shape=window)  # shape (n - window, window)
        m_full = np.median(win, axis=1)
        mad_full = np.median(np.abs(win - m_full[:, None]), axis=1)
        med[window:] = m_full
        mad[window:] = mad_full

    return med, mad


def _rolling_mean_shifted(arr: np.ndarray, window: int = 30, min_periods: int = 3) -> np.ndarray:
    """Strictly causal shifted rolling mean over prior [i-window, i-1] entries."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= min_periods:
        return out
    csum = np.concatenate(([0.0], np.cumsum(arr, dtype=np.float64)))
    idx = np.arange(min_periods, n)
    starts = np.maximum(0, idx - window)
    counts = (idx - starts).astype(np.float64)
    out[idx] = (csum[idx] - csum[starts]) / counts
    return out


def compute_causal_features(
    daily_df: pd.DataFrame,
    ldap_df: pd.DataFrame,
    psych_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly causal per-user behavioral, rolling Median/MAD, and context features."""
    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["user_id", "date"], kind="mergesort").reset_index(drop=True)

    n = len(df)
    non_home_logon = np.zeros(n, dtype=np.float64)
    non_home_usb = np.zeros(n, dtype=np.float64)
    non_home_file = np.zeros(n, dtype=np.float64)
    is_new_pc = np.zeros(n, dtype=np.float64)
    is_first_usb = np.zeros(n, dtype=np.float64)
    hist_ratio = np.zeros(n, dtype=np.float64)
    hist_avail = np.zeros(n, dtype=np.float64)

    z_arrays = {col: np.zeros(n, dtype=np.float64) for col in ROLLING_Z_TARGETS}
    med_arrays = {col: np.full(n, np.nan, dtype=np.float64) for col in ROLLING_Z_TARGETS}
    mad_arrays = {col: np.full(n, np.nan, dtype=np.float64) for col in ROLLING_Z_TARGETS}
    ratio30_arrays = {col: np.zeros(n, dtype=np.float64) for col in ROLLING_30D_TARGETS}
    mean30_arrays = {col: np.full(n, np.nan, dtype=np.float64) for col in ROLLING_30D_TARGETS}

    # Pre-extract arrays for speed
    col_vals = {c: df[c].to_numpy(dtype=np.float64) for c in set(ROLLING_Z_TARGETS) | set(ROLLING_30D_TARGETS)}
    logon_pcs_list = df["logon_pcs_counts"].tolist()
    usb_pcs_list = df["usb_pcs_counts"].tolist()
    file_pcs_list = df["file_pcs_counts"].tolist()
    pcs_seen_list = df["pcs_seen_today"].tolist()
    usb_conn_vals = df["usb_connect_count"].to_numpy(dtype=np.float64)

    # Group index ranges per user (already sorted by user_id, date)
    user_ids = df["user_id"].to_numpy()
    boundaries = np.flatnonzero(np.concatenate(([True], user_ids[1:] != user_ids[:-1], [True])))

    for b_idx in range(len(boundaries) - 1):
        start, end = int(boundaries[b_idx]), int(boundaries[b_idx + 1])
        m = end - start

        # Bounded cold-start history (strictly excludes unbounded calendar proxy!)
        prior_days = np.arange(m, dtype=np.float64)
        hist_ratio[start:end] = np.minimum(prior_days, 14.0) / 14.0
        hist_avail[start:end] = (prior_days >= 3.0).astype(np.float64)

        # Strictly causal expanding home_pc, seen_pcs, and cumulative prior USB count
        cum_pc_counts: Counter = Counter()
        seen_pcs: set[str] = set()
        cum_usb_prior = 0.0

        for offset in range(m):
            i = start + offset
            l_pcs = logon_pcs_list[i] or {}
            u_pcs = usb_pcs_list[i] or {}
            f_pcs = file_pcs_list[i] or {}
            today_pcs = pcs_seen_list[i] or ()

            if offset > 0 and cum_pc_counts:
                # Deterministic tie-break by (count, pc_name)
                home_pc = max(cum_pc_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
                non_home_logon[i] = float(sum(cnt for pc, cnt in l_pcs.items() if pc != home_pc))
                non_home_usb[i] = float(sum(cnt for pc, cnt in u_pcs.items() if pc != home_pc))
                non_home_file[i] = float(sum(cnt for pc, cnt in f_pcs.items() if pc != home_pc))
                is_new_pc[i] = 1.0 if any(pc not in seen_pcs for pc in today_pcs) else 0.0

            if offset >= 3 and usb_conn_vals[i] > 0.0 and cum_usb_prior == 0.0:
                is_first_usb[i] = 1.0

            # Update strictly AFTER scoring day i
            for pc, cnt in l_pcs.items():
                cum_pc_counts[pc] += int(cnt)
            for pc, cnt in u_pcs.items():
                cum_pc_counts[pc] += int(cnt)
            for pc, cnt in f_pcs.items():
                cum_pc_counts[pc] += int(cnt)
            seen_pcs.update(today_pcs)
            cum_usb_prior += usb_conn_vals[i]

        # Strictly causal 14-day rolling Median/MAD z-deviations
        for col in ROLLING_Z_TARGETS:
            seg = col_vals[col][start:end]
            med, mad = _rolling_median_mad_shifted(seg, window=14, min_periods=3)
            med_arrays[col][start:end] = med
            mad_arrays[col][start:end] = mad
            valid = ~np.isnan(med)
            denom = np.maximum(1.4826 * np.where(valid, mad, 0.0), ROLLING_EPS)
            z = np.where(valid, np.maximum(0.0, (seg - np.where(valid, med, 0.0)) / denom), 0.0)
            z_arrays[col][start:end] = z

        # Strictly causal 30-day rolling ratios + auxiliary prior mean for Stress-Test 2(b)
        for col in ROLLING_30D_TARGETS:
            seg = col_vals[col][start:end]
            mean30 = _rolling_mean_shifted(seg, window=30, min_periods=3)
            mean30_arrays[col][start:end] = mean30
            valid = ~np.isnan(mean30)
            ratio30_arrays[col][start:end] = np.where(valid, seg / (np.where(valid, mean30, 0.0) + 1.0), 0.0)

    df["non_home_pc_logon_count"] = non_home_logon
    df["usb_non_home_pc_count"] = non_home_usb
    df["file_non_home_pc_count"] = non_home_file
    df["is_new_pc_for_user"] = is_new_pc
    df["is_first_usb_ever"] = is_first_usb
    df["rolling_history_ratio"] = hist_ratio
    df["rolling_history_available"] = hist_avail

    for col in ROLLING_Z_TARGETS:
        df[f"z_14d_{col}"] = z_arrays[col]
        # Auxiliary baseline columns for Stress-Test 2(b); strictly excluded from NUMERIC_FEATURES
        df[f"hist_med_14d_{col}"] = med_arrays[col]
        df[f"hist_mad_14d_{col}"] = mad_arrays[col]

    for col in ROLLING_30D_TARGETS:
        df[f"ratio_30d_{col}"] = ratio30_arrays[col]
        df[f"hist_mean_30d_{col}"] = mean30_arrays[col]

    # Cross-source daily ratios & interaction flags
    total_events = (
        df["logon_count"] + df["usb_connect_count"] + df["file_copy_count"] + df["email_sent_count"]
    ).clip(lower=1.0)
    after_events = (
        df["after_hours_logon_count"]
        + df["after_hours_usb_count"]
        + df["after_hours_file_count"]
        + df["after_hours_email_count"]
    )
    df["after_hours_event_ratio"] = (after_events / total_events).clip(0.0, 1.0)
    df["external_email_ratio"] = np.where(
        df["email_sent_count"] > 0,
        (df["email_external_count"] / df["email_sent_count"].clip(lower=1.0)).clip(0.0, 1.0),
        0.0,
    )
    df["file_per_usb_ratio"] = np.where(
        df["usb_connect_count"] > 0,
        df["file_copy_count"] / df["usb_connect_count"].clip(lower=1.0),
        0.0,
    )
    df["usb_x_after_hours_flag"] = (
        (df["usb_connect_count"] > 0) & ((df["after_hours_logon_count"] > 0) | (df["after_hours_usb_count"] > 0))
    ).astype(np.float64)
    df["usb_x_file_x_after_hours_flag"] = (
        (df["usb_connect_count"] > 0)
        & (df["file_copy_count"] > 0)
        & ((df["after_hours_logon_count"] > 0) | (df["after_hours_usb_count"] > 0) | (df["after_hours_file_count"] > 0))
    ).astype(np.float64)

    # Static baseline Big Five psychometric features
    psych_clean = psych_df[["user_id", "O", "C", "E", "A", "N"]].drop_duplicates(subset=["user_id"])
    df = df.merge(psych_clean, on="user_id", how="left")

    # Strictly causal backward LDAP merge_asof (only snapshots <= activity date)
    ldap_clean = ldap_df[["user_id", "ym", "role", "department"]].copy()
    ldap_clean["_ldap_date"] = pd.to_datetime(ldap_clean["ym"] + "-01")
    ldap_clean = ldap_clean.sort_values(["_ldap_date", "user_id"], kind="mergesort").drop_duplicates(
        subset=["user_id", "_ldap_date"], keep="last"
    )

    df = df.sort_values(["date", "user_id"], kind="mergesort").reset_index(drop=True)
    df = pd.merge_asof(
        df,
        ldap_clean[["user_id", "_ldap_date", "role", "department"]],
        left_on="date",
        right_on="_ldap_date",
        by="user_id",
        direction="backward",
    )
    df["role"] = df["role"].fillna("Unknown").astype(str)
    df["department"] = df["department"].fillna("Unknown").astype(str)
    df["role_is_it_admin"] = df["role"].str.lower().str.contains("admin").astype(np.float64)

    # Drop temporary raw PC-dict helpers and restore clean (user_id, date) order
    drop_helpers = [c for c in ("logon_pcs_counts", "usb_pcs_counts", "file_pcs_counts", "pcs_seen_today", "_ldap_date") if c in df.columns]
    df = df.drop(columns=drop_helpers)
    df = df.sort_values(["user_id", "date"], kind="mergesort").reset_index(drop=True)

    # Cast model numeric features to float32/float64 cleanly
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    return df


def build_or_load_dataset(
    raw_dir: Path = RAW_DIR,
    out_path: Path = PROCESSED_DIR / "user_days.parquet",
    force: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Build or load the cached causal CERT r4.2 user-day dataset + full EDA/observability audit."""
    audit_path = out_path.with_suffix(".audit.json")
    if not force and out_path.is_file() and audit_path.is_file():
        df = pd.read_parquet(out_path)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        return df, audit

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ans_audit = parse_answers(raw_dir)
    daily_df, raw_eda = aggregate_raw_logs(raw_dir)
    ldap_df = load_ldap_history(raw_dir)
    psych_df = pd.read_csv(raw_dir / "psychometric.csv")

    feat_df = compute_causal_features(daily_df, ldap_df, psych_df)

    # Attach observable labels (primary target) and all-source labels (sensitivity target)
    feat_df = feat_df.merge(ans_audit.observable_labels, on=["user_id", "date"], how="left")
    feat_df["y"] = feat_df["y"].fillna(0).astype(np.int32)
    feat_df["scenario"] = feat_df["scenario"].fillna(0).astype(np.int32)
    feat_df["is_compromised_victim"] = feat_df["is_compromised_victim"].fillna(False).astype(bool)

    feat_df = feat_df.merge(
        ans_audit.all_source_labels[["user_id", "date", "y_all_sources"]],
        on=["user_id", "date"],
        how="left",
    )
    feat_df["y_all_sources"] = feat_df["y_all_sources"].fillna(0).astype(np.int32)

    # Audit any official all-source malicious user-days absent from the 4-source active-day table
    active_keys = set(zip(feat_df["user_id"], feat_df["date"]))
    all_mal_keys = set(zip(ans_audit.all_source_labels["user_id"], ans_audit.all_source_labels["date"]))
    obs_mal_keys = set(zip(ans_audit.observable_labels["user_id"], ans_audit.observable_labels["date"]))
    missing_from_active_all = len(all_mal_keys - active_keys)
    missing_from_active_obs = len(obs_mal_keys - active_keys)

    # Data quality audit on aggregated user-day feature table
    num_df = feat_df[list(NUMERIC_FEATURES)]
    nan_by_col = {c: int(num_df[c].isna().sum()) for c in NUMERIC_FEATURES if num_df[c].isna().any()}
    inf_total = int(np.isinf(num_df.to_numpy(dtype=np.float64)).sum())
    zero_var_cols = [c for c in NUMERIC_FEATURES if num_df[c].nunique(dropna=True) <= 1]
    near_zero_var_cols = [
        c
        for c in NUMERIC_FEATURES
        if c not in zero_var_cols and float(num_df[c].value_counts(normalize=True, dropna=False).iloc[0]) >= 0.9995
    ]
    exact_feature_duplicates = int(feat_df[list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)].duplicated().sum())
    exact_key_duplicates = int(feat_df.duplicated(subset=["user_id", "date"]).sum())

    audit = {
        "raw_eda": raw_eda,
        "observability": ans_audit.observability_summary,
        "sc3_clusters": ans_audit.sc3_clusters,
        "user_day_shape": [int(feat_df.shape[0]), int(feat_df.shape[1])],
        "n_numeric_features": len(NUMERIC_FEATURES),
        "n_categorical_features": len(CATEGORICAL_FEATURES),
        "class_counts_observable": {
            "BENIGN": int((feat_df["y"] == 0).sum()),
            "INSIDER_TOTAL": int((feat_df["y"] == 1).sum()),
            "Scenario_1": int((feat_df["scenario"] == 1).sum()),
            "Scenario_2": int((feat_df["scenario"] == 2).sum()),
            "Scenario_3": int((feat_df["scenario"] == 3).sum()),
            "Scenario_3_victim_days": int(feat_df["is_compromised_victim"].sum()),
            "positive_rate_pct": round(100.0 * float(feat_df["y"].mean()), 4),
        },
        "class_counts_all_sources": {
            "INSIDER_ALL_IN_ACTIVE": int((feat_df["y_all_sources"] == 1).sum()),
            "missing_from_4source_active_all": int(missing_from_active_all),
            "missing_from_4source_active_obs": int(missing_from_active_obs),
        },
        "data_quality": {
            "nan_total_in_numeric_features": int(sum(nan_by_col.values())),
            "nan_by_column": nan_by_col,
            "inf_total": inf_total,
            "zero_variance_columns": zero_var_cols,
            "near_zero_variance_columns_gt_9995": near_zero_var_cols,
            "exact_key_duplicates_user_date": exact_key_duplicates,
            "identical_feature_vector_duplicates": exact_feature_duplicates,
        },
    }

    feat_df.to_parquet(out_path, index=False)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return feat_df, audit
