"""Project-wide configuration, paths, feature schemas, and leakage audit specifications."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "cert_r4.2"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

HF_REPO_ID = "jinmang2/cert_insider_threat"
HF_API_BASE = f"https://huggingface.co/api/datasets/{HF_REPO_ID}/tree/main"
HF_RESOLVE_BASE = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main"

SEEDS: tuple[int, ...] = (42, 1024, 2026)
SPLIT_SEED: int = 42
ACTIVE_MIDPOINT_DATE: str = "2010-10-15"
MAX_FPR_CAP: float = 0.01
SOC_DAILY_BUDGET_FRAC: float = 0.005  # 5 users / 1,000 employees / day
ROLLING_EPS: float = 1.0
CLIP_BOUND: float = 15.0

CORE_LOG_FILES: tuple[str, ...] = (
    "logon.csv",
    "device.csv",
    "file.csv",
    "email.csv",
    "psychometric.csv",
)

DAILY_COUNTER_FEATURES: tuple[str, ...] = (
    # Authentication (logon.csv)
    "logon_count",
    "logoff_count",
    "after_hours_logon_count",
    "night_logon_count",
    "weekend_logon_count",
    "unique_pcs_logon",
    "non_home_pc_logon_count",
    "first_logon_hour",
    "last_activity_hour",
    "active_span_hours",
    # Removable USB (device.csv)
    "usb_connect_count",
    "usb_disconnect_count",
    "after_hours_usb_count",
    "weekend_usb_count",
    "usb_non_home_pc_count",
    # File operations (file.csv)
    "file_copy_count",
    "after_hours_file_count",
    "weekend_file_count",
    "unique_file_ext_count",
    "file_doc_pdf_count",
    "file_exe_count",
    "file_zip_count",
    "file_non_home_pc_count",
    # Email metadata (email.csv — content strictly dropped)
    "email_sent_count",
    "after_hours_email_count",
    "weekend_email_count",
    "email_total_recipients",
    "email_max_recipients",
    "email_external_count",
    "email_external_recipient_count",
    "email_bcc_count",
    "email_total_attachments",
    "email_external_with_attach_count",
    "email_total_size_bytes",
    "email_mean_size_bytes",
)

INTERACTION_AND_NOVELTY_FEATURES: tuple[str, ...] = (
    "after_hours_event_ratio",
    "external_email_ratio",
    "file_per_usb_ratio",
    "usb_x_after_hours_flag",
    "usb_x_file_x_after_hours_flag",
    "is_new_pc_for_user",
    "is_first_usb_ever",
    "rolling_history_ratio",
    "rolling_history_available",
)

ROLLING_Z_TARGETS: tuple[str, ...] = (
    "logon_count",
    "after_hours_logon_count",
    "usb_connect_count",
    "after_hours_usb_count",
    "file_copy_count",
    "email_sent_count",
    "email_external_count",
    "email_total_attachments",
    "email_total_size_bytes",
    "unique_pcs_logon",
)

ROLLING_Z_FEATURES: tuple[str, ...] = tuple(f"z_14d_{c}" for c in ROLLING_Z_TARGETS)

ROLLING_30D_TARGETS: tuple[str, ...] = (
    "usb_connect_count",
    "file_copy_count",
    "after_hours_logon_count",
)

ROLLING_30D_FEATURES: tuple[str, ...] = tuple(f"ratio_30d_{c}" for c in ROLLING_30D_TARGETS)

CONTEXT_NUMERIC_FEATURES: tuple[str, ...] = (
    "O",
    "C",
    "E",
    "A",
    "N",
    "role_is_it_admin",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    DAILY_COUNTER_FEATURES
    + INTERACTION_AND_NOVELTY_FEATURES
    + ROLLING_Z_FEATURES
    + ROLLING_30D_FEATURES
    + CONTEXT_NUMERIC_FEATURES
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("role", "department")

# Non-negative heavy-tailed features compressed via stateless log1p before Train-only RobustScaler
LOG1P_FEATURES: tuple[str, ...] = (
    "logon_count",
    "logoff_count",
    "after_hours_logon_count",
    "night_logon_count",
    "non_home_pc_logon_count",
    "usb_connect_count",
    "usb_disconnect_count",
    "after_hours_usb_count",
    "usb_non_home_pc_count",
    "file_copy_count",
    "after_hours_file_count",
    "file_doc_pdf_count",
    "file_exe_count",
    "file_zip_count",
    "file_non_home_pc_count",
    "email_sent_count",
    "after_hours_email_count",
    "email_total_recipients",
    "email_max_recipients",
    "email_external_count",
    "email_external_recipient_count",
    "email_bcc_count",
    "email_total_attachments",
    "email_external_with_attach_count",
    "email_total_size_bytes",
    "email_mean_size_bytes",
    "file_per_usb_ratio",
) + ROLLING_Z_FEATURES + ROLLING_30D_FEATURES

METADATA_COLUMNS: tuple[str, ...] = (
    "user_id",
    "date",
    "primary_pc_today",
    "y",
    "scenario",
    "y_all_sources",
    "is_compromised_victim",
)

DROPPED_AUDIT_SPECS: tuple[dict[str, str], ...] = (
    {
        "field": "id (event_id)",
        "source": "logon/device/file/email",
        "decision": "DROPPED",
        "category": "Identifier",
        "rationale": "Unique raw event UUID; used only for raw duplicate-ID audit, zero behavioral generalization.",
    },
    {
        "field": "user_id / employee_name / email_address",
        "source": "All sources / LDAP / psychometric",
        "decision": "DROPPED (metadata only)",
        "category": "Entity Identifier / Split Key",
        "rationale": "Direct identity key; kept strictly as group-split key and error-forensics handle, never passed to models.",
    },
    {
        "field": "pc / primary_pc_today",
        "source": "logon/device/file/email",
        "decision": "DROPPED (abstracted causally)",
        "category": "Host Identifier",
        "rationale": "Raw workstation IDs memorize users/incidents; replaced by strictly causal non_home_pc_* counts and is_new_pc_for_user.",
    },
    {
        "field": "date / timestamp",
        "source": "All sources",
        "decision": "DROPPED (metadata only)",
        "category": "Temporal Ordering / Calendar Leakage",
        "rationale": "CERT r4.2 has zero incidents in 2010-01..05 and sparse tail in 2011-03..05; calendar date leaks synthetic injection schedule.",
    },
    {
        "field": "prior_active_days (unbounded)",
        "source": "Derived (audited & excluded)",
        "decision": "DROPPED (replaced by 14d capped ratio)",
        "category": "Subtle Calendar Proxy",
        "rationale": "~90% of users start on 2010-01-02; unbounded active-day count reconstructs calendar month. Replaced by min(prior_active_days, 14)/14.",
    },
    {
        "field": "total_user_days / days_until_last_seen / next_month_LDAP",
        "source": "LDAP / Timeline (audited & excluded)",
        "decision": "DROPPED",
        "category": "Target / Termination Leakage",
        "rationale": "Insiders resign immediately post-attack in CERT r4.2; future presence or tenure catastrophically leaks the target.",
    },
    {
        "field": "supervisor",
        "source": "LDAP",
        "decision": "DROPPED",
        "category": "Subtle Target Proxy (Scenario 3)",
        "rationale": "All 10 Scenario 3 IT admins report to 2 supervisors (FAW0032, FBA0348); raw supervisor ID leaks Scenario 3 membership.",
    },
    {
        "field": "file.content / filename (raw string)",
        "source": "file.csv",
        "decision": "DROPPED on CSV read",
        "category": "Privacy / Payload Constraint",
        "rationale": "Metadata-only privacy requirement; only extension-class counts (.doc/.pdf/.exe/.zip) and distinct extension counts retained.",
    },
    {
        "field": "email.content / raw to,cc,bcc,from addresses",
        "source": "email.csv",
        "decision": "DROPPED on CSV read",
        "category": "Privacy / Payload Constraint",
        "rationale": "Metadata-only privacy requirement; only recipient counts, external-domain (@dtaa.com vs non-@dtaa.com) counts, attachments, BCC, and byte size retained.",
    },
    {
        "field": "http.csv (14.5 GB URL/HTML payloads)",
        "source": "CERT r4.2",
        "decision": "EXCLUDED (privacy + compute ceiling)",
        "category": "Scope / Privacy Constraint",
        "rationale": "Violates metadata-only privacy and exceeds practical single-laptop CSV pipeline budget; observability ceiling quantified transparently in Part D.",
    },
    {
        "field": "hist_med_14d_* / hist_mad_14d_* / hist_mean_30d_*",
        "source": "Auxiliary Parquet metadata",
        "decision": "EXCLUDED from model matrix",
        "category": "Stress-Test Auxiliary",
        "rationale": "Saved strictly outside NUMERIC_FEATURES so Part D Stress-Test 2(b) can recompute physically consistent overtime-surge z-deviations and 30d ratios against fixed prior baselines.",
    },
)
