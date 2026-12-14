import numpy as np
import pandas as pd
from insider_dlc import config
from insider_dlc.features import compute_causal_features, parse_answers


def _make_mini_daily_and_context():
    dates = pd.date_range("2010-01-02", periods=20, freq="D")
    rows = []
    for d in dates:
        rows.append(
            {
                "user_id": "USR001",
                "date": d,
                "primary_pc_today": "PC-01",
                "pcs_seen_today": ("PC-01",),
                "logon_count": 2,
                "logoff_count": 2,
                "after_hours_logon_count": 0,
                "night_logon_count": 0,
                "weekend_logon_count": int(d.day_of_week >= 5),
                "unique_pcs_logon": 1,
                "first_logon_hour": 8.5,
                "last_activity_hour": 17.0,
                "active_span_hours": 8.5,
                "usb_connect_count": 0,
                "usb_disconnect_count": 0,
                "after_hours_usb_count": 0,
                "weekend_usb_count": 0,
                "file_copy_count": 1,
                "after_hours_file_count": 0,
                "weekend_file_count": 0,
                "unique_file_ext_count": 1,
                "file_doc_pdf_count": 1,
                "file_exe_count": 0,
                "file_zip_count": 0,
                "email_sent_count": 3,
                "after_hours_email_count": 0,
                "weekend_email_count": 0,
                "email_total_recipients": 4,
                "email_max_recipients": 2,
                "email_external_count": 0,
                "email_external_recipient_count": 0,
                "email_bcc_count": 0,
                "email_total_attachments": 0,
                "email_external_with_attach_count": 0,
                "email_total_size_bytes": 15000.0,
                "email_mean_size_bytes": 5000.0,
                "logon_pcs_counts": {"PC-01": 2},
                "usb_pcs_counts": {},
                "file_pcs_counts": {"PC-01": 1},
            }
        )
    # 1-day cold-start user with constant zero activity and earlier LDAP month
    rows.append({**rows[0], "user_id": "USR_COLD", "date": pd.Timestamp("2010-01-05")})
    ldap = pd.DataFrame(
        [
            {"user_id": "USR001", "ym": "2010-01", "role": "ITAdmin", "department": "IT"},
            {"user_id": "USR_COLD", "ym": "2009-12", "role": "Salesman", "department": "Sales"},
        ]
    )
    psych = pd.DataFrame(
        [
            {"user_id": "USR001", "O": 35, "C": 40, "E": 25, "A": 30, "N": 20},
            {"user_id": "USR_COLD", "O": 20, "C": 20, "E": 20, "A": 20, "N": 20},
        ]
    )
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

    past_base = (
        base[(base["user_id"] == "USR001") & (base["date"] < pd.Timestamp("2010-01-18"))][list(config.NUMERIC_FEATURES)]
        .reset_index(drop=True)
    )
    past_changed = (
        changed[(changed["user_id"] == "USR001") & (changed["date"] < pd.Timestamp("2010-01-18"))][
            list(config.NUMERIC_FEATURES)
        ]
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(past_base, past_changed, check_exact=True)
    # Day of mutation must reflect non-home PC + first USB ever + large positive z-deviation
    day18 = changed[(changed["user_id"] == "USR001") & (changed["date"] == pd.Timestamp("2010-01-18"))].iloc[0]
    assert day18["is_new_pc_for_user"] == 1.0
    assert day18["non_home_pc_logon_count"] == 20.0
    assert day18["is_first_usb_ever"] == 1.0
    assert day18["z_14d_usb_connect_count"] > 10.0


def test_cold_start_zero_mad_and_bounded_history_ratio():
    daily, ldap, psych = _make_mini_daily_and_context()
    out = compute_causal_features(daily, ldap, psych)
    num = out[list(config.NUMERIC_FEATURES)]
    assert not np.isinf(num.to_numpy(dtype=float)).any()
    u1 = out[out["user_id"] == "USR001"].sort_values("date")
    assert u1["rolling_history_ratio"].iloc[0] == 0.0
    assert u1["rolling_history_ratio"].iloc[-1] == 1.0  # capped strictly at 1.0 after 14 days
    assert "prior_active_days" not in out.columns
    # Auxiliary historical baseline columns present for stress-test recomputation but outside NUMERIC_FEATURES
    assert "hist_med_14d_after_hours_logon_count" in out.columns
    assert "hist_med_14d_after_hours_logon_count" not in config.NUMERIC_FEATURES
    assert "hist_mean_30d_file_copy_count" in out.columns
    assert "hist_mean_30d_after_hours_logon_count" in out.columns
    assert "hist_mean_30d_file_copy_count" not in config.NUMERIC_FEATURES
    # Cold-start user inherits strictly past 2009-12 LDAP month cleanly
    cold_row = out[out["user_id"] == "USR_COLD"].iloc[0]
    assert cold_row["role"] == "Salesman"
    assert cold_row["role_is_it_admin"] == 0.0
    assert u1["role_is_it_admin"].iloc[0] == 1.0


def test_parse_answers_distinguishes_http_only_and_sc3_victim(tmp_path):
    ans = tmp_path / "answers"
    (ans / "r4.2-1").mkdir(parents=True)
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
