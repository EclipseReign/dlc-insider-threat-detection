from pathlib import Path
from insider_dlc import config
from insider_dlc.data_download import download_cert_r42, verify_raw_files_present


def test_config_forbids_calendar_and_id_leakage_features():
    forbidden = {
        "user_id",
        "pc",
        "primary_pc_today",
        "date",
        "prior_active_days",
        "total_user_days",
        "days_until_last_seen",
        "content",
    }
    assert forbidden.isdisjoint(set(config.NUMERIC_FEATURES))
    assert "rolling_history_ratio" in config.NUMERIC_FEATURES
    assert "rolling_history_available" in config.NUMERIC_FEATURES
    assert config.SEEDS == (42, 1024, 2026)


def test_verify_raw_files_present_false_on_empty_dir(tmp_path: Path):
    assert verify_raw_files_present(tmp_path) is False


def test_download_skips_existing_valid_files(tmp_path: Path, monkeypatch):
    required = [
        "logon.csv",
        "device.csv",
        "file.csv",
        "email.csv",
        "psychometric.csv",
        "LDAP/2009-12.csv",
        "answers/insiders.csv",
        "answers/r4.2-1/r4.2-1-AAM0658.csv",
    ]
    payload = b"header\nrow\n"
    for rel in required:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(payload)

    expected_bytes = len(payload)
    monkeypatch.setattr(
        "insider_dlc.data_download._list_remote_files",
        lambda: [(rel, f"https://example.invalid/{rel}", expected_bytes) for rel in required],
    )
    manifest = download_cert_r42(raw_dir=tmp_path, max_workers=2, force=False)
    assert len(manifest) == len(required)
    assert all(entry["status"] == "cached" for entry in manifest.values())
    assert (tmp_path / "manifest.json").exists()
