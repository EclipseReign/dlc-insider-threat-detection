"""Reproducible resumable downloader for CMU SEI CERT Insider Threat Dataset r4.2."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

from tqdm import tqdm

from insider_dlc.config import CORE_LOG_FILES, HF_API_BASE, HF_RESOLVE_BASE, RAW_DIR

USER_AGENT = "insider-dlc-assignment1/0.1 (AITU academic research)"


def _fetch_json(url: str, timeout: int = 30) -> list[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _list_remote_files() -> list[tuple[str, str, int]]:
    """Return list of (local_relative_path, download_url, expected_bytes) for CERT r4.2 + answers."""
    files: list[tuple[str, str, int]] = []

    # Core r4.2 CSVs (strictly excluding 14.5 GB http.csv and 4.8 GB tarball)
    r42_tree = _fetch_json(f"{HF_API_BASE}/r4.2")
    wanted_root = set(CORE_LOG_FILES) | {"readme.txt", "license.txt"}
    for entry in r42_tree:
        if entry.get("type") == "file":
            name = Path(entry["path"]).name
            if name in wanted_root:
                files.append((name, f"{HF_RESOLVE_BASE}/{entry['path']}", int(entry.get("size", 0))))

    # Monthly LDAP snapshots
    for entry in _fetch_json(f"{HF_API_BASE}/r4.2/LDAP"):
        if entry.get("type") == "file" and entry["path"].endswith(".csv"):
            rel = f"LDAP/{Path(entry['path']).name}"
            files.append((rel, f"{HF_RESOLVE_BASE}/{entry['path']}", int(entry.get("size", 0))))

    # Ground-truth answers: insiders.csv + r4.2-{1,2,3}/*.csv
    for entry in _fetch_json(f"{HF_API_BASE}/answers"):
        if entry.get("type") == "file" and Path(entry["path"]).name == "insiders.csv":
            files.append(("answers/insiders.csv", f"{HF_RESOLVE_BASE}/{entry['path']}", int(entry.get("size", 0))))

    for sc in ("1", "2", "3"):
        for entry in _fetch_json(f"{HF_API_BASE}/answers/r4.2-{sc}"):
            if entry.get("type") == "file" and entry["path"].endswith(".csv"):
                rel = f"answers/r4.2-{sc}/{Path(entry['path']).name}"
                files.append((rel, f"{HF_RESOLVE_BASE}/{entry['path']}", int(entry.get("size", 0))))

    return files


def _sha256_prefix(path: Path, sample_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(sample_bytes))
    return h.hexdigest()[:16]


def _download_one(
    rel_path: str,
    url: str,
    expected_bytes: int,
    raw_dir: Path,
    force: bool = False,
    show_progress: bool = False,
) -> tuple[str, dict]:
    dest = raw_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)

    if not force and dest.exists():
        actual = dest.stat().st_size
        if expected_bytes <= 0 or actual == expected_bytes:
            return rel_path, {
                "bytes": actual,
                "sha256_prefix": _sha256_prefix(dest),
                "status": "cached",
            }

    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if (part.exists() and not force) else 0
    headers = {"User-Agent": USER_AGENT}
    mode = "wb"
    if existing > 0 and (expected_bytes <= 0 or existing < expected_bytes):
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
    else:
        existing = 0

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        # Fallback if server ignored Range header
        if mode == "ab" and getattr(resp, "status", 200) != 206:
            mode = "wb"
            existing = 0
        total = expected_bytes if expected_bytes > 0 else int(resp.headers.get("Content-Length", 0)) + existing
        pbar = tqdm(
            total=total or None,
            initial=existing,
            unit="B",
            unit_scale=True,
            desc=rel_path,
            disable=not show_progress,
        )
        try:
            with part.open(mode) as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    pbar.update(len(chunk))
        finally:
            pbar.close()

    actual = part.stat().st_size
    if expected_bytes > 0 and actual != expected_bytes:
        raise IOError(f"Size mismatch for {rel_path}: expected {expected_bytes} bytes, got {actual}")

    part.replace(dest)
    return rel_path, {
        "bytes": actual,
        "sha256_prefix": _sha256_prefix(dest),
        "status": "downloaded",
    }


def verify_raw_files_present(raw_dir: Path = RAW_DIR) -> bool:
    """Return True if all core CERT r4.2 CSVs, LDAP snapshots, and 70 answer files exist locally."""
    for name in CORE_LOG_FILES:
        if not (raw_dir / name).is_file():
            return False
    if not (raw_dir / "answers" / "insiders.csv").is_file():
        return False
    ldap_files = list((raw_dir / "LDAP").glob("*.csv")) if (raw_dir / "LDAP").is_dir() else []
    if len(ldap_files) < 12:
        return False
    ans_files: list[Path] = []
    for sc in ("1", "2", "3"):
        d = raw_dir / "answers" / f"r4.2-{sc}"
        if d.is_dir():
            ans_files.extend(d.glob("*.csv"))
    return len(ans_files) == 70


def download_cert_r42(
    raw_dir: Path = RAW_DIR,
    max_workers: int = 8,
    force: bool = False,
) -> dict[str, dict]:
    """Download required CERT r4.2 files and ground-truth answers with integrity verification."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    remote_files = _list_remote_files()

    small_files = [item for item in remote_files if item[2] < 50_000_000]
    large_files = [item for item in remote_files if item[2] >= 50_000_000]

    manifest: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(_download_one, rel, url, size, raw_dir, force, False)
            for rel, url, size in small_files
        ]
        for fut in as_completed(futs):
            rel, meta = fut.result()
            manifest[rel] = meta

    for rel, url, size in large_files:
        rel_out, meta = _download_one(rel, url, size, raw_dir, force=force, show_progress=True)
        manifest[rel_out] = meta

    manifest = dict(sorted(manifest.items()))
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
