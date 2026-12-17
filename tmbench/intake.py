"""Video intake: log-sheet validation, code key management, SHA-256 verification,
and 480 px constant-frame-rate no-audio working-copy generation.

Raw field videos are never modified, moved, or re-encoded in place.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2

from . import config
from .video import probe


def sha256_file(path: str | Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Computes SHA-256 hex digest of a file without loading it all into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _key_file_path(key_path: Optional[Path] = None) -> Path:
    if key_path is not None:
        return Path(key_path)
    return config.PRIVATE_KEYS_DIR / "artisan_key.json"


def assign_or_lookup_code(artisan_label: str, key_path: Optional[Path] = None) -> str:
    """Maps an artisan name/identifier to a stable study code (A01, A02, ...).

    If `artisan_label` is already a code like `A01`, returns it normalized.
    The mapping is persisted outside `results/` in `private_keys/artisan_key.json`.
    """
    raw = str(artisan_label or "").strip()
    if not raw:
        raise ValueError("Artisan identifier or code is required.")
    if re.fullmatch(r"A\d{2,4}", raw, re.IGNORECASE):
        return raw.upper()

    kp = _key_file_path(key_path)
    kp.parent.mkdir(parents=True, exist_ok=True)
    mapping: Dict[str, str] = {}
    if kp.exists():
        try:
            mapping = json.loads(kp.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Could not read artisan key file {kp}: {exc}") from exc

    norm = re.sub(r"\s+", " ", raw.lower())
    for k_norm, code in mapping.items():
        if k_norm == norm:
            return code

    used = set(mapping.values())
    idx = 1
    while f"A{idx:02d}" in used:
        idx += 1
    new_code = f"A{idx:02d}"
    mapping[norm] = new_code

    tmp = kp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(mapping, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, kp)
    return new_code


def validate_intake_record(rec: Dict[str, Any]) -> None:
    """Fails loudly if any required log-sheet field or task window boundary is missing/invalid."""
    missing = [
        k for k in ("visit", "condition", "motif", "enumerator_code")
        if not str(rec.get(k, "")).strip()
    ]
    if missing:
        raise ValueError(f"Missing required log-sheet fields: {', '.join(missing)}")
    if rec.get("first_needle_s") is None or rec.get("final_knot_s") is None:
        raise ValueError("Both first_needle_s and final_knot_s are required.")
    s0 = float(rec["first_needle_s"])
    s1 = float(rec["final_knot_s"])
    if s0 < 0 or s1 <= s0:
        raise ValueError(f"Invalid task window: first_needle_s={s0} must be < final_knot_s={s1}.")


def build_working_copy(
    raw_path: str | Path,
    code: str,
    visit: str,
    motif: str,
    first_needle_s: float,
    final_knot_s: float,
    trim_sec: float = config.TASK_TRIM_SEC,
    target_width: int = config.STITCH_FRAME_WIDTH,
    target_fps: float = config.STITCH_FPS,
    out_dir: Optional[Path] = None,
    progress=None,
    cancel_event=None,
) -> Dict[str, Any]:
    """Creates a 480 px wide, CFR, no-audio MP4 working copy over the trimmed task window."""
    src = Path(raw_path)
    if not src.exists():
        raise FileNotFoundError(f"Raw video not found: {src}")

    info = probe(str(src))
    s0 = max(0.0, float(first_needle_s))
    s1 = min(float(info.duration_sec), float(final_knot_s))
    if (s1 - s0) > (3.0 * float(trim_sec)) and trim_sec > 0:
        task_start = s0 + float(trim_sec)
        task_end = s1 - float(trim_sec)
    else:
        task_start, task_end = s0, s1
    if task_end <= task_start + 1.0:
        raise ValueError(f"Task window too short after trim ({task_start:.1f}s to {task_end:.1f}s).")

    raw_hash = sha256_file(src)
    wdir = Path(out_dir) if out_dir is not None else config.WORKING_COPIES_DIR
    wdir.mkdir(parents=True, exist_ok=True)
    safe_v = re.sub(r"[^A-Za-z0-9_-]+", "", visit) or "V"
    safe_m = re.sub(r"[^A-Za-z0-9_-]+", "", motif) or "M"
    win_tag = f"s{int(round(task_start))}_e{int(round(task_end))}"
    dest = wdir / f"{code}_{safe_v}_{safe_m}_{raw_hash[:8]}_{win_tag}_{int(target_width)}px.mp4"

    # Reuse existing valid working copy for the same trimmed window instead of re-encoding/overwriting
    if dest.exists() and dest.stat().st_size > 1024:
        chk = cv2.VideoCapture(str(dest))
        chk_frames = int(chk.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if chk.isOpened() else 0
        chk_w = int(chk.get(cv2.CAP_PROP_FRAME_WIDTH) or target_width) if chk.isOpened() else int(target_width)
        chk_h = int(chk.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) if chk.isOpened() else 0
        chk.release()
        if chk_frames >= 5 and chk_h > 0:
            return {
                "working_copy_path": str(dest),
                "working_copy_sha256": sha256_file(dest),
                "raw_sha256": raw_hash,
                "task_start_s": round(task_start, 2),
                "task_end_s": round(task_end, 2),
                "frames_written": chk_frames,
                "fps": float(target_fps),
                "width": chk_w,
                "height": chk_h,
            }

    tmp_dest = wdir / f"{dest.stem}.{os.getpid()}.{int(time.time())}.tmp.mp4"

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise IOError(f"Could not open raw video {src.name}.")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or info.width or target_width)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or info.height or int(target_width * 9 / 16))
    out_w = int(target_width)
    out_h = max(2, int(round(src_h * out_w / max(src_w, 1))))
    if out_h % 2 == 1:
        out_h += 1

    vw = cv2.VideoWriter(str(tmp_dest), cv2.VideoWriter_fourcc(*"mp4v"), float(target_fps), (out_w, out_h))
    if not vw.isOpened():
        cap.release()
        raise IOError(f"Could not initialize VideoWriter for {dest.name}.")

    frames_written = 0
    try:
        if task_start > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, task_start * 1000.0)
        next_t = task_start
        step = 1.0 / max(float(target_fps), 1e-6)
        span = max(task_end - task_start, 1e-6)
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Working-copy build cancelled.")
            if not cap.grab():
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t > task_end:
                break
            if t + 1e-6 < next_t:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            resized = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            vw.write(resized)
            frames_written += 1
            if progress and frames_written % 25 == 0:
                progress(min(0.99, (t - task_start) / span), f"Writing working copy ({frames_written} frames)...")
            next_t += step
            while next_t <= t:
                next_t += step
    except Exception:
        vw.release()
        cap.release()
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise

    vw.release()
    cap.release()
    if frames_written == 0:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise ValueError("No frames could be written into working copy.")

    final_dest = dest
    for attempt in range(3):
        try:
            os.replace(tmp_dest, final_dest)
            break
        except PermissionError:
            if attempt < 2:
                time.sleep(0.25)
                continue
            for ver in range(2, 20):
                alt = wdir / f"{dest.stem}_v{ver}.mp4"
                if not alt.exists():
                    os.replace(tmp_dest, alt)
                    final_dest = alt
                    break
            else:
                raise

    work_hash = sha256_file(final_dest)
    return {
        "working_copy_path": str(final_dest),
        "working_copy_sha256": work_hash,
        "raw_sha256": raw_hash,
        "task_start_s": round(task_start, 2),
        "task_end_s": round(task_end, 2),
        "frames_written": frames_written,
        "fps": float(target_fps),
        "width": out_w,
        "height": out_h,
    }


def create_intake_record(
    raw_path: str | Path,
    artisan_label: str,
    visit: str,
    condition: str,
    motif: str,
    first_needle_s: float,
    final_knot_s: float,
    enumerator_code: str,
    trim_sec: float = config.TASK_TRIM_SEC,
    key_path: Optional[Path] = None,
    working_dir: Optional[Path] = None,
    build_copy: bool = True,
    progress=None,
    cancel_event=None,
) -> Dict[str, Any]:
    """Validates log-sheet fields, assigns/looks up code, and optionally builds 480 px working copy."""
    rec: Dict[str, Any] = {
        "artisan_code": "",
        "visit": str(visit or "").strip(),
        "condition": str(condition or "").strip(),
        "motif": str(motif or "").strip(),
        "first_needle_s": float(first_needle_s) if first_needle_s is not None else None,
        "final_knot_s": float(final_knot_s) if final_knot_s is not None else None,
        "enumerator_code": str(enumerator_code or "").strip(),
        "raw_path": str(Path(raw_path)),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    validate_intake_record(rec)
    code = assign_or_lookup_code(artisan_label, key_path=key_path)
    rec["code"] = code
    rec["artisan_code"] = code

    if build_copy:
        wc = build_working_copy(
            raw_path=raw_path,
            code=code,
            visit=rec["visit"],
            motif=rec["motif"],
            first_needle_s=float(first_needle_s),
            final_knot_s=float(final_knot_s),
            trim_sec=trim_sec,
            out_dir=working_dir,
            progress=progress,
            cancel_event=cancel_event,
        )
        rec.update(wc)
    else:
        rec["raw_sha256"] = sha256_file(raw_path)
        rec["task_start_s"] = round(float(first_needle_s), 2)
        rec["task_end_s"] = round(float(final_knot_s), 2)
    return rec
