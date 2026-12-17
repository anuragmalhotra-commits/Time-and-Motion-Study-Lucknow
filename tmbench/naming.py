"""Reading session details from file names and folder paths."""
from __future__ import annotations

import re
from pathlib import Path

_ID_NUM_RE = re.compile(r"(?<!\d)(\d{4}[\s-]?\d{4}[\s-]?\d{4}|\d{6,})(?!\d)")
_NOISE_WORDS = re.compile(
    r"\b(?:aadhar|adhar|aadhaar|no|num|number|part\s*\d+|prat\s*\d+|video|videos|vedio|"
    r"withglasses|withoutglasses|with\s+glasses|without\s+glasses|t\d+|to|v\d+|m3)\b",
    re.IGNORECASE,
)


def mask_id_number(raw: str) -> str:
    """Masks personal numeric IDs (e.g. Aadhaar), preserving only the last 4 digits for uniqueness."""
    digits = re.sub(r"[\s-]+", "", str(raw or ""))
    if len(digits) <= 4:
        return digits
    return f"****{digits[-4:]}"


def parse_filename(stem: str, full_path: str | Path | None = None) -> dict:
    """Parses study metadata from structured names (LKO03_V1_G_A) OR field names/folders
    (e.g. Without_glasses_main__7th_dec / 'T0- Ishrat Jahan - adhar no- 926158701424.mp4').
    Masks long personal IDs (keeping only the last 4 digits) so artisans with identical names stay distinct
    without exposing full ID numbers in shared CSVs or run-folder names."""
    combined = f"{full_path} {stem}" if full_path else stem
    q_all = combined.lower()

    out = {"artisan_id": "", "visit": "", "condition": "", "motif": ""}

    # 1. Try classic underscore-delimited format: [ArtisanID]_[Visit]_[Condition]_[Motif]
    parts = [p for p in stem.split("_") if p.strip()]
    if len(parts) >= 2 and not any(" " in p for p in parts[:2]):
        cand_id = parts[0].strip()
        if cand_id:
            if _ID_NUM_RE.fullmatch(cand_id):
                cand_id = mask_id_number(cand_id)
            out["artisan_id"] = cand_id
        for p in parts[1:]:
            q = p.lower()
            if q in ("v1", "visit1", "t0"):
                out["visit"] = "Visit 1"
            elif q in ("v2", "visit2", "t1"):
                out["visit"] = "Visit 2"
            elif q in ("m3", "3m", "checkin", "t2"):
                out["visit"] = "3-month check-in"
            elif q in ("g", "glasses", "wg", "withglasses"):
                out["condition"] = "With glasses"
            elif q in ("ng", "noglasses", "wog", "withoutglasses"):
                out["condition"] = "Without glasses"
            elif q in ("a", "motifa"):
                out["motif"] = "A"
            elif q in ("b", "motifb"):
                out["motif"] = "B"
            elif q in ("feem", "flower", "flowermotif"):
                out["motif"] = "Flower Motif"

    # 2. Field folder / hyphenated filename inference (check "without" BEFORE "with")
    if not out["condition"]:
        if re.search(r"without[\s_-]*glasses|no[\s_-]*glasses|\b(?:ng|wog)\b", q_all):
            out["condition"] = "Without glasses"
        elif re.search(r"with[\s_-]*glasses|\bwg\b", q_all):
            out["condition"] = "With glasses"

    if not out["visit"]:
        if re.search(r"(?:^|[\s_-])(?:t0|to|v1|visit[\s_-]*1|main)(?:$|[\s_-])", q_all):
            out["visit"] = "Visit 1"
        elif re.search(r"(?:^|[\s_-])(?:t1|v2|visit[\s_-]*2)(?:$|[\s_-])", q_all):
            out["visit"] = "Visit 2"
        elif re.search(r"(?:^|[\s_-])(?:m3|3m|t2|checkin)(?:$|[\s_-])", q_all):
            out["visit"] = "3-month check-in"

    # 3. Extract clean artisan name + masked distinguishing ID suffix (prevents same-name collisions)
    if not out["artisan_id"]:
        id_match = _ID_NUM_RE.search(stem)
        masked_num = mask_id_number(id_match.group(1)) if id_match else ""
        cleaned = _ID_NUM_RE.sub(" ", stem)
        cleaned = _NOISE_WORDS.sub(" ", cleaned)
        cleaned = re.sub(r"[-_.,]+", " ", cleaned)
        cleaned = re.sub(r"\b\d+\b", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned and masked_num:
            out["artisan_id"] = f"{cleaned} ({masked_num})"[:48]
        elif cleaned:
            out["artisan_id"] = cleaned[:40]
        elif masked_num:
            out["artisan_id"] = masked_num[:40]
        else:
            out["artisan_id"] = "UNLABELLED"

    if not out["motif"]:
        out["motif"] = "Flower Motif"

    return out
