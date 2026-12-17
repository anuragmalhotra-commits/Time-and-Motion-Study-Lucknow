"""Run provenance manifest (`run_manifest.json`) and SHA-256 verification (A3/A8)."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import __version__, config
from .intake import sha256_file


def _git_state(repo_dir: Path) -> Tuple[str, bool]:
    try:
        c = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        commit = c.stdout.strip() if c.returncode == 0 else "unknown"
        d = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
        dirty = bool(d.stdout.strip()) if d.returncode == 0 else True
        return commit, dirty
    except Exception:
        return "unknown", True


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "not-installed"


def create_run_manifest(
    run_dir: str | Path,
    code: str,
    raw_path: str | Path,
    settings: Dict[str, Any],
    start_time: str,
    end_time: str,
    intake_rec: Optional[Dict[str, Any]] = None,
    validation_status: Optional[str] = None,
) -> Path:
    """Writes `run_manifest.json` recording all hashes, versions, settings, and outputs."""
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    raw_p = Path(raw_path)

    raw_hash = (intake_rec or {}).get("raw_sha256") or (sha256_file(raw_p) if raw_p.exists() else "")
    work_path = (intake_rec or {}).get("working_copy_path", "")
    work_hash = (intake_rec or {}).get("working_copy_sha256", "")
    if work_path and not work_hash and Path(work_path).exists():
        work_hash = sha256_file(work_path)

    hand_model = config.first_existing(config.HAND_MODEL_CANDIDATES)
    hand_hash = sha256_file(hand_model) if hand_model else ""

    settings_json = json.dumps(settings, sort_keys=True, default=str)
    settings_hash = hashlib.sha256(settings_json.encode("utf-8")).hexdigest()

    output_hashes = {}
    for fname in ("stitch_events.csv", "minutes.csv", "pauses.csv", "tracking.csv", "review_log.csv"):
        fp = rdir / fname
        if fp.exists():
            output_hashes[fname] = sha256_file(fp)

    commit, dirty = _git_state(config.APP_DIR)
    manifest = {
        "schema_version": "1.0",
        "app_version": __version__,
        "validation_status": validation_status or config.VALIDATION_STATUS,
        "code": code,
        "visit": (intake_rec or {}).get("visit", ""),
        "condition": (intake_rec or {}).get("condition", ""),
        "motif": (intake_rec or {}).get("motif", ""),
        "enumerator_code": (intake_rec or {}).get("enumerator_code", ""),
        "raw_path": str(raw_p),
        "raw_sha256": raw_hash,
        "working_copy_path": str(work_path),
        "working_copy_sha256": work_hash,
        "hand_model_path": str(hand_model) if hand_model else "",
        "hand_model_sha256": hand_hash,
        "settings": settings,
        "settings_sha256": settings_hash,
        "git_commit": commit,
        "git_dirty": dirty,
        "python_version": sys.version.split()[0],
        "os": platform.platform(),
        "package_versions": {
            "opencv": _pkg_version("opencv-python-headless") if _pkg_version("opencv-python-headless") != "not-installed" else _pkg_version("opencv-python"),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "pandas": _pkg_version("pandas"),
            "mediapipe": _pkg_version("mediapipe"),
        },
        "start_time": start_time,
        "end_time": end_time,
        "output_hashes": output_hashes,
    }

    dest = rdir / "run_manifest.json"
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, dest)
    return dest


def update_manifest_post_review(manifest_path: str | Path) -> None:
    """Updates output_hashes in run_manifest.json after a logged review edit, keeping pre_review_output_hashes."""
    mp = Path(manifest_path)
    if not mp.exists():
        return
    man = json.loads(mp.read_text(encoding="utf-8"))
    rdir = mp.parent
    if "pre_review_output_hashes" not in man:
        man["pre_review_output_hashes"] = dict(man.get("output_hashes") or {})
    new_hashes = {}
    for fname in ("stitch_events.csv", "minutes.csv", "pauses.csv", "tracking.csv", "review_log.csv"):
        fp = rdir / fname
        if fp.exists():
            new_hashes[fname] = sha256_file(fp)
    man["output_hashes"] = new_hashes
    tmp = mp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(man, indent=2), encoding="utf-8")
    os.replace(tmp, mp)


def verify_manifest(manifest_path: str | Path) -> Tuple[bool, List[str]]:
    """Verifies recorded hashes against files on disk. Returns (ok, list_of_mismatches)."""
    mp = Path(manifest_path)
    if not mp.exists():
        return False, [f"Manifest not found: {mp}"]
    man = json.loads(mp.read_text(encoding="utf-8"))
    rdir = mp.parent
    errors: List[str] = []

    expected_settings = hashlib.sha256(
        json.dumps(man.get("settings", {}), sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    if man.get("settings_sha256") != expected_settings:
        errors.append(f"{rdir.name}: settings_sha256 mismatch")

    work_p = man.get("working_copy_path")
    if work_p and Path(work_p).exists() and man.get("working_copy_sha256"):
        if sha256_file(work_p) != man["working_copy_sha256"]:
            errors.append(f"{rdir.name}: working_copy_sha256 mismatch")

    for fname, expected in (man.get("output_hashes") or {}).items():
        fp = rdir / fname
        if not fp.exists():
            errors.append(f"{rdir.name}: missing output {fname}")
        elif sha256_file(fp) != expected:
            errors.append(f"{rdir.name}: output hash mismatch on {fname}")

    return len(errors) == 0, errors
