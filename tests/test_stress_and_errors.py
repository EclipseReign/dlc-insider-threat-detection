import numpy as np
import pandas as pd
from insider_dlc.evaluation import apply_overtime_surge_raw, extract_forensic_error_cases


def test_overtime_surge_preserves_zero_delta_and_monotonically_raises_after_hours():
    df = pd.DataFrame(
        {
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
        }
    )
    stds = {
        "after_hours_logon_count": 1.0,
        "after_hours_email_count": 2.0,
        "file_copy_count": 2.0,
        "after_hours_file_count": 1.0,
    }
    d0 = apply_overtime_surge_raw(df, stds, delta=0.0)
    d2 = apply_overtime_surge_raw(df, stds, delta=2.0)
    pd.testing.assert_frame_equal(df[d0.columns], d0)
    assert (d2["after_hours_logon_count"] > d0["after_hours_logon_count"]).all()
    assert (d2["z_14d_after_hours_logon_count"] > d0["z_14d_after_hours_logon_count"]).all()
    assert (d2["after_hours_event_ratio"] >= d0["after_hours_event_ratio"]).all()


def test_extract_forensic_error_cases_returns_all_four_archetypes():
    test_df = pd.DataFrame(
        [
            {
                "user_id": "U_FN",
                "date": pd.Timestamp("2010-10-01"),
                "y": 1,
                "scenario": 3,
                "role": "ITAdmin",
                "department": "IT",
                "after_hours_logon_count": 0.0,
                "usb_connect_count": 0.0,
                "file_copy_count": 1.0,
                "email_external_count": 0.0,
                "non_home_pc_logon_count": 0.0,
                "z_14d_usb_connect_count": 0.0,
                "z_14d_after_hours_logon_count": 0.0,
                "z_14d_file_copy_count": 0.0,
                "z_14d_email_external_count": 0.0,
            },
            {
                "user_id": "U_FP",
                "date": pd.Timestamp("2010-10-02"),
                "y": 0,
                "scenario": 0,
                "role": "ITAdmin",
                "department": "IT",
                "after_hours_logon_count": 6.0,
                "usb_connect_count": 5.0,
                "file_copy_count": 20.0,
                "email_external_count": 3.0,
                "non_home_pc_logon_count": 2.0,
                "z_14d_usb_connect_count": 6.0,
                "z_14d_after_hours_logon_count": 5.0,
                "z_14d_file_copy_count": 7.0,
                "z_14d_email_external_count": 3.0,
            },
            {
                "user_id": "U_DIS",
                "date": pd.Timestamp("2010-10-03"),
                "y": 1,
                "scenario": 2,
                "role": "Salesman",
                "department": "Sales",
                "after_hours_logon_count": 2.0,
                "usb_connect_count": 2.0,
                "file_copy_count": 5.0,
                "email_external_count": 4.0,
                "non_home_pc_logon_count": 0.0,
                "z_14d_usb_connect_count": 2.5,
                "z_14d_after_hours_logon_count": 2.0,
                "z_14d_file_copy_count": 2.0,
                "z_14d_email_external_count": 3.0,
            },
            {
                "user_id": "U_DIS",
                "date": pd.Timestamp("2010-10-04"),
                "y": 1,
                "scenario": 2,
                "role": "Salesman",
                "department": "Sales",
                "after_hours_logon_count": 3.0,
                "usb_connect_count": 4.0,
                "file_copy_count": 8.0,
                "email_external_count": 5.0,
                "non_home_pc_logon_count": 0.0,
                "z_14d_usb_connect_count": 4.0,
                "z_14d_after_hours_logon_count": 3.0,
                "z_14d_file_copy_count": 4.0,
                "z_14d_email_external_count": 4.0,
            },
        ]
    )
    probs = {
        "logreg": np.array([0.01, 0.90, 0.30, 0.70]),
        "lightgbm": np.array([0.02, 0.85, 0.10, 0.80]),
        "mlp": np.array([0.03, 0.88, 0.75, 0.92]),
    }
    th = {"logreg": 0.5, "lightgbm": 0.5, "mlp": 0.5}
    cases = extract_forensic_error_cases(test_df, probs, th)
    assert set(cases.keys()) >= {"false_negative", "false_positive", "mlp_vs_tree_disagreement", "insider_trajectory"}
    assert cases["false_negative"]["user_id"] == "U_FN"
    assert cases["false_positive"]["user_id"] == "U_FP"
    assert cases["mlp_vs_tree_disagreement"]["user_id"] == "U_DIS"
    assert len(cases["insider_trajectory"]["timeline"]) >= 2


def test_overtime_surge_quantizes_integers_and_recomputes_all_derived_ratios():
    df = pd.DataFrame(
        {
            "after_hours_logon_count": [0.0, 1.0],
            "after_hours_email_count": [0.0, 2.0],
            "file_copy_count": [1.0, 3.0],
            "after_hours_file_count": [0.0, 1.0],
            "logon_count": [2.0, 3.0],
            "email_sent_count": [4.0, 5.0],
            "email_external_count": [2.0, 5.0],
            "external_email_ratio": [0.5, 1.0],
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
            "ratio_30d_file_copy_count": [0.5, 1.5],
            "ratio_30d_after_hours_logon_count": [0.0, 1.0],
            "hist_mean_30d_file_copy_count": [1.0, 1.0],
            "hist_mean_30d_after_hours_logon_count": [0.0, 0.0],
        }
    )
    stds = {
        "after_hours_logon_count": 0.759,
        "after_hours_email_count": 1.616,
        "file_copy_count": 4.611,
        "after_hours_file_count": 1.129,
    }
    d05 = apply_overtime_surge_raw(df, stds, delta=0.5)
    # Exact integer increments via round(delta * std): (0, 1, 2, 1)
    assert np.all(d05["after_hours_logon_count"] == df["after_hours_logon_count"] + 0.0)
    assert np.all(d05["after_hours_email_count"] == df["after_hours_email_count"] + 1.0)
    assert np.all(d05["file_copy_count"] == df["file_copy_count"] + 2.0)
    assert np.all(d05["after_hours_file_count"] == df["after_hours_file_count"] + 1.0)
    # external_email_ratio recomputed after email_sent_count increased by +1 -> 2/5=0.4, 5/6=0.8333...
    assert np.allclose(d05["external_email_ratio"].to_numpy(), [2.0 / 5.0, 5.0 / 6.0])
    # ratio_30d_file_copy_count recomputed -> (1+2)/(1+1)=1.5, (3+2)/(1+1)=2.5
    assert np.allclose(d05["ratio_30d_file_copy_count"].to_numpy(), [1.5, 2.5])

    d10 = apply_overtime_surge_raw(df, stds, delta=1.0)
    # round(1.0 * 0.759) = 1 -> ratio_30d_after_hours_logon_count = (0+1)/(0+1)=1.0, (1+1)/(0+1)=2.0
    assert np.all(d10["after_hours_logon_count"] == df["after_hours_logon_count"] + 1.0)
    assert np.allclose(d10["ratio_30d_after_hours_logon_count"].to_numpy(), [1.0, 2.0])


def test_docs_have_no_unverified_plain_mlp_test_claims():
    from insider_dlc.config import PROJECT_ROOT

    for filename in ("README.md", "ORAL_DEFENSE_NOTES.md"):
        doc_path = PROJECT_ROOT / filename
        if not doc_path.exists():
            continue
        text = doc_path.read_text(encoding="utf-8")
        assert "0.723" not in text, f"Stale unverified Plain-MLP Test claim in {filename}"
        assert "0.654" not in text, f"Stale unverified Plain-MLP Test claim in {filename}"
        assert "0.592" in text and "0.710" in text and "0.807" in text
