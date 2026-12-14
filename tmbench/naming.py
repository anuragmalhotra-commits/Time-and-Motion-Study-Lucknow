"""Reading session details safely from file names and folder paths, with PII/Aadhaar masking."""
from __future__ import annotations

import re
from pathlib import Path

_AADHAAR_RE = re.compile(r"(?<!\d)(\d{4}[\s-]?\d{4}[\s-]?\d{4})(?!\d)")
_NOISE_WORDS = re.compile(
    r"\b(?:aadhar|adhar|aadhaar|no|num|number|part\s*\d+|prat\s*\d+|video|videos|vedio|"
    r"withglasses|withoutglasses|with\s+glasses|without\s+glasses|t\d+|v\d+|m3)\b",
    re.IGNORECASE,
)


def mask_aadhaar(text: str) -> str:
    """Replaces any 12-digit Aadhaar-like ID sequences with [ID_MASKED] for CSV privacy."""
    return _AADHAAR_RE.sub("[ID_MASKED]", str(text or ""))


def parse_filename(stem: str, full_path: str | Path | None = None) -> dict:
    """Parses study metadata from structured names (LKO03_V1_G_A) OR field names/folders
    (e.g. Without_glasses_main__7th_dec / 'T0- Ishrat Jahan - adhar no- 926158701424.mp4').
    Automatically strips 12-digit Aadhaar numbers from artisan_id."""
    clean_stem = mask_aadhaar(stem)
    combined = f"{full_path} {clean_stem}" if full_path else clean_stem
    q_all = combined.lower()

    out = {"artisan_id": "", "visit": "", "condition": "", "motif": ""}

    # 1. Try classic underscore-delimited format: [ArtisanID]_[Visit]_[Condition]_[Motif]
    parts = [p for p in clean_stem.split("_") if p.strip()]
    if len(parts) >= 2 and not any(" " in p for p in parts[:2]):
        cand_id = parts[0].strip()
        if cand_id and "[id_masked]" not in cand_id.lower():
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

    # 2. Field folder / hyphenated filename inference (check "without" BEFORE "with"!)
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

    # 3. Extract clean artisan name/ID if not already populated cleanly
    if not out["artisan_id"]:
        cleaned = clean_stem.replace("[ID_MASKED]", " ")
        cleaned = _NOISE_WORDS.sub(" ", cleaned)
        cleaned = re.sub(r"[-_.,]+", " ", cleaned)
        cleaned = re.sub(r"\b\d+\b", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        out["artisan_id"] = cleaned[:36] if cleaned else "UNLABELLED"

    return out
