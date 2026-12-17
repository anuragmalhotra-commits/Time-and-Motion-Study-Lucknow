"""Reproducible study report builder (A3/A8).

Rebuilds all summary tables and figures from `results/` and `run_manifest.json`,
stopping loudly if any manifest hash fails verification.

  python -m tmbench.report --results results --out results/report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config, storage
from .manifest import verify_manifest


def build_study_report(
    results_dir: str | Path = config.RESULTS_DIR,
    out_dir: str | Path | None = None,
    allow_unverified: bool = False,
) -> Dict[str, Any]:
    """Verifies manifests and generates study tables and plots from results."""
    rdir = Path(results_dir)
    odir = Path(out_dir) if out_dir is not None else (rdir / "report")
    odir.mkdir(parents=True, exist_ok=True)

    manifests = sorted((rdir / "runs").glob("*/run_manifest.json")) if (rdir / "runs").exists() else []
    hash_errors: List[str] = []
    manifest_rows = []
    for mp in manifests:
        ok, errs = verify_manifest(mp)
        if not ok:
            hash_errors.extend(errs)
        try:
            mdata = json.loads(mp.read_text(encoding="utf-8"))
            manifest_rows.append({
                "run_dir": mp.parent.name,
                "code": mdata.get("code", ""),
                "visit": mdata.get("visit", ""),
                "condition": mdata.get("condition", ""),
                "motif": mdata.get("motif", ""),
                "validation_status": mdata.get("validation_status", "not validated"),
                "git_commit": mdata.get("git_commit", ""),
                "hash_ok": ok,
            })
        except Exception as exc:
            hash_errors.append(f"{mp}: {exc}")

    if hash_errors and not allow_unverified:
        raise RuntimeError("Manifest hash verification failed:\n" + "\n".join(hash_errors))

    # Load master results from specified results_dir
    master_p = rdir / "master_results.csv"
    master = pd.read_csv(master_p, encoding="utf-8-sig") if master_p.exists() else storage.read_master()
    if len(master):
        master.to_csv(odir / "study_summary.csv", index=False, encoding="utf-8-sig")

    # Minute quality audit
    min_files = sorted((rdir / "runs").glob("*/minutes.csv")) if (rdir / "runs").exists() else []
    quality_audit = {}
    if min_files:
        mdf = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in min_files], ignore_index=True)
        mdf.to_csv(odir / "minutes_all.csv", index=False, encoding="utf-8-sig")
        quality_audit = {
            "total_minutes": int(len(mdf)),
            "flagged_minutes": int(mdf["flagged"].astype(bool).sum()) if "flagged" in mdf else 0,
            "reviewed_minutes": int(mdf["reviewed"].astype(bool).sum()) if "reviewed" in mdf else 0,
        }

    # Within-artisan With glasses minus Without glasses comparison
    comp_rows = []
    if len(master) and "condition" in master.columns:
        code_col = "code" if "code" in master.columns else "artisan_id"
        pace_col = "active_pace" if "active_pace" in master.columns else "active_pace_per_min"
        ok_df = master[master["status"] == "ok"] if "status" in master.columns else master
        for code, g in ok_df.groupby(code_col):
            wg = pd.to_numeric(g[g["condition"] == "With glasses"][pace_col], errors="coerce").mean()
            ng = pd.to_numeric(g[g["condition"] == "Without glasses"][pace_col], errors="coerce").mean()
            if pd.notna(wg) and pd.notna(ng):
                comp_rows.append({
                    "code": code,
                    "without_glasses_pace": round(float(ng), 2),
                    "with_glasses_pace": round(float(wg), 2),
                    "with_minus_without": round(float(wg - ng), 2),
                })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(odir / "artisan_condition_comparison.csv", index=False, encoding="utf-8-sig")

    chart_path = odir / "pace_comparison.png"
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    if len(comp_df):
        x = range(len(comp_df))
        ax.bar(x, comp_df["with_minus_without"], color=["#2e7d32" if v >= 0 else "#c62828" for v in comp_df["with_minus_without"]])
        ax.axhline(0.0, color="#333333", linewidth=1.0)
        ax.set_xticks(list(x))
        ax.set_xticklabels(comp_df["code"], rotation=30, ha="right")
        ax.set_ylabel("Active Pace Change (With - Without, stitches/min)")
        ax.set_title("Within-Artisan Active Pace Change")
    else:
        ax.text(0.5, 0.5, "No paired With/Without glasses sessions yet", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(chart_path, dpi=140)
    plt.close(fig)

    pd.DataFrame(manifest_rows).to_csv(odir / "manifest_audit.csv", index=False, encoding="utf-8-sig")

    return {
        "out_dir": str(odir),
        "n_manifests": len(manifest_rows),
        "hash_errors": hash_errors,
        "n_master_rows": int(len(master)),
        "n_paired_artisans": int(len(comp_df)),
        "quality_audit": quality_audit,
        "chart_path": str(chart_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild Chikankari study report from manifests and results.")
    ap.add_argument("--results", default=str(config.RESULTS_DIR), help="Results directory path.")
    ap.add_argument("--out", default=None, help="Output report directory.")
    ap.add_argument("--allow-unverified", action="store_true", help="Continue even if a manifest hash mismatches.")
    args = ap.parse_args()

    res = build_study_report(args.results, args.out, allow_unverified=args.allow_unverified)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
