"""Local Computer Vision Bridge Library for InSight Time & Motion Bench.

This standalone local Python library connects the desktop executable (`InSight_Engine.exe`)
to all computer vision models and processing modules stored locally on disk:
  - Ultralytics YOLOv11-Pose (`yolo11n-pose.pt`)
  - PyTorch Adaptive Self-Learning Calibrator (`adaptive_pytorch_calibrator.pt`)
  - Google MediaPipe Hand Landmarks (`hand_landmarker.task`)
  - Dense Farneback Optical Flow
  - RepNet (PyTorch) & TransRAC
  - Chikankari Signal Processing, Batch Pipeline, and Validation Suite (`tmbench/`)

Because this file stays external right alongside `InSight_Engine.exe`, you can update
CV algorithms, add new vision engines, or swap model weights without recompiling the EXE.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Suppress verbose C++ logs from MediaPipe / TensorFlow / YOLO
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")

_CONNECTED_INFO: Optional[Dict[str, Any]] = None
_DLL_HANDLES: List[Any] = []
_PREVIEW_YOLO_CACHE: Dict[str, Any] = {}

DEFAULT_STUDY_SETTINGS: Dict[str, Any] = {
    "version": "3.0-stitch",
    "study_engine": "stitch_pull",
    "movements_per_stitch": 1.0,
    "ratio_validated": False,
    "min_pause_sec": 4.0,
    "pause_median_mult": 3.0,
    "trim_sec": 5.0,
    "camera_crops": {},
}


def resolve_app_dir(app_dir: Optional[str | Path] = None) -> Path:
    """Resolves the project root folder containing cv_library.py, models/, and tmbench/."""
    if app_dir is not None:
        return Path(app_dir).resolve()
    env_dir = os.environ.get("INSIGHT_APP_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir).resolve()
    return Path(__file__).resolve().parent


def candidate_cv_package_dirs(root: Path) -> List[Path]:
    """Finds local directories containing installed CV packages (cv2, torch, ultralytics, mediapipe)."""
    candidates: List[Path] = []
    custom = os.environ.get("INSIGHT_CV_LIB_DIR")
    if custom:
        for part in custom.split(os.pathsep):
            if part.strip():
                candidates.append(Path(part.strip()))

    candidates.extend([
        root / "cv_libs",
        root / "libs",
        root / ".venv" / "Lib" / "site-packages",
    ])

    seen = set()
    existing: List[Path] = []
    for p in candidates:
        try:
            rp = p.resolve()
        except OSError:
            continue
        key = str(rp).lower()
        if rp.exists() and key not in seen:
            seen.add(key)
            existing.append(rp)
    return existing


def _register_dll_dirs(pkg_dirs: List[Path]) -> None:
    """Registers Windows DLL directories required by OpenCV, PyTorch, SciPy, and MediaPipe."""
    if os.name != "nt":
        return

    rel_subdirs = [
        "",
        "cv2",
        os.path.join("torch", "lib"),
        os.path.join("torchvision"),
        "scipy.libs",
        "numpy.libs",
        os.path.join("mediapipe", "python"),
        "mediapipe",
    ]
    current_path = os.environ.get("PATH", "")
    path_parts = current_path.split(os.pathsep) if current_path else []
    added_paths: List[str] = []

    for base in pkg_dirs:
        for sub in rel_subdirs:
            target = base / sub if sub else base
            if not target.exists():
                continue
            t_str = str(target)
            if hasattr(os, "add_dll_directory"):
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(t_str))
                except OSError:
                    pass
            if t_str not in path_parts and t_str not in added_paths:
                added_paths.append(t_str)

    if added_paths:
        os.environ["PATH"] = os.pathsep.join(added_paths + ([current_path] if current_path else []))


def configure_local_cv_paths(app_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Wires sys.path and DLL search paths so the EXE calls local CV libraries cleanly."""
    root = resolve_app_dir(app_dir)
    os.environ["INSIGHT_APP_DIR"] = str(root)

    root_str = str(root)
    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)

    pkg_dirs = candidate_cv_package_dirs(root)
    is_frozen = bool(getattr(sys, "frozen", False))

    for p in pkg_dirs:
        p_str = str(p)
        if p_str not in sys.path:
            if is_frozen:
                sys.path.append(p_str)
            else:
                sys.path.insert(1, p_str)

    _register_dll_dirs(pkg_dirs)

    return {
        "app_dir": root_str,
        "cv_library_file": str(Path(__file__).resolve()),
        "package_dirs": [str(p) for p in pkg_dirs],
        "frozen": is_frozen,
    }


def connect(app_dir: Optional[str | Path] = None, verify_imports: bool = True) -> Dict[str, Any]:
    """Connects caller/EXE to all local Computer Vision frameworks and tmbench engines."""
    global _CONNECTED_INFO
    info = configure_local_cv_paths(app_dir)

    if not verify_imports:
        _CONNECTED_INFO = info
        return info

    versions: Dict[str, str] = {}
    errors: Dict[str, str] = {}

    for mod_name in ("cv2", "numpy", "scipy", "pandas", "mediapipe"):
        try:
            mod = importlib.import_module(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "loaded")
        except Exception as exc:
            errors[mod_name] = f"{type(exc).__name__}: {exc}"

    # PyTorch / YOLO are optional second-opinion frameworks
    for opt_name in ("torch", "ultralytics"):
        try:
            mod = importlib.import_module(opt_name)
            versions[opt_name] = getattr(mod, "__version__", "loaded")
        except Exception:
            pass

    engines_ready: List[str] = []
    engine_errors: Dict[str, str] = {}
    try:
        from tmbench import config
        config.ensure_dirs()
        from tmbench.engines import ENGINES, engine_status

        status = engine_status()
        for eid, (ok, msg) in status.items():
            label = ENGINES[eid].label if eid in ENGINES else eid
            if ok:
                engines_ready.append(label)
            else:
                engine_errors[label] = msg
    except Exception as exc:
        errors["tmbench"] = f"{type(exc).__name__}: {exc}"

    info.update({
        "versions": versions,
        "import_errors": errors,
        "engines_ready": engines_ready,
        "engine_unavailable": engine_errors,
    })
    _CONNECTED_INFO = info
    return info


# ----------------------------------------------------------------------------
# Unified Computer Vision & Analysis API called by InSight_Engine.exe
# ----------------------------------------------------------------------------
def get_engines():
    configure_local_cv_paths()
    from tmbench.engines import ENGINES
    return ENGINES


def get_engine_status() -> Dict[str, tuple[bool, str]]:
    configure_local_cv_paths()
    from tmbench.engines import engine_status
    return engine_status()


def list_local_videos():
    configure_local_cv_paths()
    from tmbench import config
    from tmbench.video import list_videos
    return list_videos(config.VIDEO_DIR)


def probe_video(video_path: str | Path):
    configure_local_cv_paths()
    from tmbench.video import probe
    return probe(str(video_path))


def load_study_settings() -> Dict[str, Any]:
    """Loads persisted study configuration (pinned engine, stitch ratio, crops, version)."""
    configure_local_cv_paths()
    from tmbench import config

    out = dict(DEFAULT_STUDY_SETTINGS)
    out["camera_crops"] = {}
    out["engine_defaults"] = {}
    p = config.STUDY_SETTINGS_FILE
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k in ("version", "study_engine", "movements_per_stitch", "ratio_validated", "min_pause_sec", "trim_sec"):
                    if k in data:
                        out[k] = data[k]
                if isinstance(data.get("camera_crops"), dict):
                    out["camera_crops"] = dict(data["camera_crops"])
                if isinstance(data.get("engine_defaults"), dict):
                    out["engine_defaults"] = {
                        str(ek): dict(ev) for ek, ev in data["engine_defaults"].items() if isinstance(ev, dict)
                    }
        except Exception:
            pass
    return out


def save_study_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Saves study configuration atomically to results/study_settings.json."""
    configure_local_cv_paths()
    from tmbench import config

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    merged = load_study_settings()
    for k in ("version", "study_engine", "movements_per_stitch", "ratio_validated", "min_pause_sec", "trim_sec", "camera_crops", "engine_defaults"):
        if k in settings:
            merged[k] = settings[k]
    tmp = config.STUDY_SETTINGS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    os.replace(tmp, config.STUDY_SETTINGS_FILE)
    return merged


def get_camera_crop(camera_key: str) -> Optional[tuple[float, float, float, float]]:
    settings = load_study_settings()
    vals = settings.get("camera_crops", {}).get(camera_key)
    if isinstance(vals, (list, tuple)) and len(vals) == 4:
        return tuple(float(v) for v in vals)  # type: ignore[return-value]
    return None


def remember_camera_crop(camera_key: str, roi_bounds: tuple[float, float, float, float]) -> None:
    if not camera_key:
        return
    settings = load_study_settings()
    crops = dict(settings.get("camera_crops", {}))
    crops[camera_key] = [round(float(v), 4) for v in roi_bounds]
    settings["camera_crops"] = crops
    save_study_settings(settings)


def _effective_settings_by_engine(
    engine_ids: List[str],
    settings_by_engine: Optional[dict] = None,
    study_version: Optional[str] = None,
) -> dict:
    from tmbench.engines import ENGINES

    loaded = load_study_settings()
    ver = study_version or str(loaded.get("version", "1.0"))
    saved_defaults = loaded.get("engine_defaults") or {}
    out = {}
    for eid in engine_ids:
        eng = ENGINES[eid]
        merged = {
            **eng.default_settings(),
            **(saved_defaults.get(eid) or {}),
            **((settings_by_engine or {}).get(eid) or {}),
        }
        merged["study_settings_version"] = ver
        out[eid] = merged
    return out


def render_preview(video_path: str | Path, at_sec: float = 0.0, roi_bounds: tuple = (0.0, 0.0, 1.0, 1.0),
                   use_yolo_overlay: bool = False, max_width: int = 720):
    """Extracts a preview RGB frame, optionally annotated with cached YOLOv11-Pose skeleton."""
    configure_local_cv_paths()
    from tmbench import config
    from tmbench.video import Roi, preview_frame

    roi = Roi(*roi_bounds)
    rgb = preview_frame(str(video_path), float(at_sec), roi, max_width=max_width)
    if rgb is None or not use_yolo_overlay:
        return rgb

    try:
        from ultralytics import YOLO
        weights = config.first_existing(getattr(config, "YOLO11_POSE_WEIGHTS_CANDIDATES", []))
        if weights:
            wkey = str(weights)
            model = _PREVIEW_YOLO_CACHE.get(wkey)
            if model is None:
                model = YOLO(wkey)
                _PREVIEW_YOLO_CACHE[wkey] = model
            res = model.predict(rgb[:, :, ::-1], conf=0.25, verbose=False)
            if res and len(res) > 0:
                annotated_bgr = res[0].plot(boxes=True, kpt_radius=4)
                return annotated_bgr[:, :, ::-1]
    except Exception:
        pass
    return rgb


def parse_video_metadata(video_path: str | Path) -> dict:
    configure_local_cv_paths()
    from tmbench.naming import parse_filename
    p = Path(video_path)
    return parse_filename(p.stem, full_path=p)


def analyze_clip(
    video_path: str | Path,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    roi_bounds: tuple = (0.0, 0.0, 1.0, 1.0),
    engine_ids: Optional[List[str]] = None,
    settings_by_engine: Optional[dict] = None,
    min_pause_sec: float = 2.0,
    movements_per_stitch: float = 1.0,
    save_results: bool = True,
    meta: Optional[dict] = None,
    source: str = "desktop_exe",
    progress: Optional[Callable[[float, str], None]] = None,
    cancel_event=None,
) -> dict:
    """Runs selected Computer Vision engines on a video segment and optionally saves outputs."""
    configure_local_cv_paths()
    from tmbench.pipeline import run_engines, save_outcomes
    from tmbench.video import Clip, Roi, probe

    info = probe(str(video_path))
    stop = float(end_sec) if end_sec is not None else float(info.duration_sec)
    roi = Roi(*roi_bounds)
    clip = Clip(str(video_path), float(start_sec), stop, roi)
    selected = engine_ids or ["yolo11_pose", "optical_flow"]
    eff_settings = _effective_settings_by_engine(selected, settings_by_engine)

    outcomes = run_engines(
        clip,
        selected,
        settings_by_engine=eff_settings,
        min_pause_sec=min_pause_sec,
        progress=progress,
        cancel_event=cancel_event,
    )

    run_dir, warn = None, None
    manifest_path = None
    if save_results:
        import time as _time
        t_start = _time.strftime("%Y-%m-%d %H:%M:%S")
        from tmbench.manifest import create_run_manifest

        clean_meta = meta or parse_video_metadata(video_path)
        ratio = float(movements_per_stitch) if movements_per_stitch and movements_per_stitch > 0 else 1.0
        run_dir, warn = save_outcomes(
            outcomes, clean_meta, info, clip, ratio, source, delete_source_video=False
        )
        manifest_path = create_run_manifest(
            run_dir,
            code=clean_meta.get("code") or clean_meta.get("artisan_id") or "",
            raw_path=video_path,
            settings=eff_settings,
            start_time=t_start,
            end_time=_time.strftime("%Y-%m-%d %H:%M:%S"),
            intake_rec=clean_meta,
        )

    return {
        "video_info": info,
        "clip": clip,
        "outcomes": outcomes,
        "run_dir": str(run_dir) if run_dir else None,
        "manifest_path": str(manifest_path) if manifest_path else None,
        "warning": warn,
    }


def run_intake_and_stitch(
    raw_path: str | Path,
    artisan_label: str,
    visit: str,
    condition: str,
    motif: str,
    first_needle_s: float,
    final_knot_s: float,
    enumerator_code: str,
    trim_sec: float = 5.0,
    build_copy: bool = True,
    engine_ids: Optional[List[str]] = None,
    settings_by_engine: Optional[dict] = None,
    min_pause_sec: Optional[float] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    cancel_event=None,
) -> dict:
    """Runs log-sheet intake, creates a 480 px CFR working copy, runs stitch_pull, and writes manifest."""
    configure_local_cv_paths()
    import time as _time
    from tmbench import config, intake
    from tmbench.manifest import create_run_manifest
    from tmbench.pipeline import run_engines, save_outcomes
    from tmbench.video import Clip, probe

    t_start = _time.strftime("%Y-%m-%d %H:%M:%S")
    rec = intake.create_intake_record(
        raw_path=raw_path,
        artisan_label=artisan_label,
        visit=visit,
        condition=condition,
        motif=motif,
        first_needle_s=first_needle_s,
        final_knot_s=final_knot_s,
        enumerator_code=enumerator_code,
        trim_sec=trim_sec,
        build_copy=build_copy,
        progress=lambda f, t: progress(0.05 + 0.25 * f, t) if progress else None,
        cancel_event=cancel_event,
    )

    target_video = rec.get("working_copy_path") or str(raw_path)
    info = probe(target_video)
    seg_s = 0.0 if rec.get("working_copy_path") else float(rec["task_start_s"])
    seg_e = float(info.duration_sec) if rec.get("working_copy_path") else float(rec["task_end_s"])
    clip = Clip(target_video, seg_s, seg_e)
    selected = engine_ids or ["stitch_pull"]
    eff_settings = _effective_settings_by_engine(selected, settings_by_engine)
    eff_min_pause = float(min_pause_sec) if min_pause_sec is not None else config.DEFAULT_MIN_PAUSE_SEC

    outcomes = run_engines(
        clip,
        selected,
        settings_by_engine=eff_settings,
        min_pause_sec=eff_min_pause,
        progress=lambda f, t: progress(0.30 + 0.65 * f, t) if progress else None,
        cancel_event=cancel_event,
    )
    meta = {
        "code": rec["code"],
        "artisan_id": rec["code"],
        "visit": rec["visit"],
        "condition": rec["condition"],
        "motif": rec["motif"],
        "observer": rec["enumerator_code"],
        "validation_status": config.VALIDATION_STATUS,
    }
    run_dir, warn = save_outcomes(outcomes, meta, info, clip, 1.0, "stitch_intake", delete_source_video=False)
    man_path = create_run_manifest(
        run_dir,
        code=rec["code"],
        raw_path=raw_path,
        settings=eff_settings,
        start_time=t_start,
        end_time=_time.strftime("%Y-%m-%d %H:%M:%S"),
        intake_rec=rec,
    )
    if progress:
        progress(1.0, f"Saved {rec['code']} to {run_dir}")
    return {
        "intake": rec,
        "video_info": info,
        "outcomes": outcomes,
        "run_dir": str(run_dir),
        "manifest_path": str(man_path),
        "warning": warn,
    }


def assess_quality_light(outcomes: List[dict]) -> dict:
    """Computes a plain-language Green/Amber/Red reliability signal from engine outcomes and warnings."""
    ok_outs = [o for o in outcomes if o.get("ok")]
    if not ok_outs:
        return {"level": "red", "label": "No reliable count", "reasons": ["All selected engines failed."]}

    reasons: List[str] = []
    severity = 0  # 0=green, 1=amber, 2=red

    for o in ok_outs:
        r = o["result"]
        s = o["summary"]
        det = getattr(r, "details", {}) or {}
        for w in getattr(r, "warnings", []) or []:
            if w not in reasons:
                reasons.append(w)
            wl = w.lower()
            if "camera" in wl or "bumped" in wl or "unreliable" in wl or "baseline mode" in wl:
                severity = max(severity, 2 if "camera" in wl or "bumped" in wl else 1)
            else:
                severity = max(severity, 1)

        whole_pct = float(det.get("whole_frame_motion_pct", 0.0) or 0.0)
        if whole_pct > 15.0:
            severity = max(severity, 2)
        elif whole_pct > 5.0:
            severity = max(severity, 1)

        if "wrist_visibility_pct" in det:
            vis = float(det["wrist_visibility_pct"] or 0.0)
            if vis < 25.0:
                severity = max(severity, 2)
                msg = f"Wrist visible in only {vis:.0f}% of frames."
                if msg not in reasons:
                    reasons.append(msg)
            elif vis < 50.0:
                severity = max(severity, 1)
                msg = f"Wrist visible in {vis:.0f}% of frames."
                if msg not in reasons:
                    reasons.append(msg)

        if "ring_found_pct" in det:
            r_vis = float(det["ring_found_pct"] or 0.0)
            if r_vis < 50.0:
                severity = max(severity, 2)
            elif r_vis < 65.0:
                severity = max(severity, 1)
            f_min = int(det.get("flagged_minutes", 0) or 0)
            t_min = int(det.get("total_minutes", 0) or 0)
            if f_min > 0:
                severity = max(severity, 1)
                msg = f"{f_min} of {t_min} minute(s) flagged for review."
                if msg not in reasons:
                    reasons.append(msg)

        act_pct = float(s.get("active_pct", 100.0) or 0.0)
        if act_pct < 10.0:
            severity = max(severity, 1)
            msg = f"Very little hand movement detected (active {act_pct:.0f}%)."
            if msg not in reasons:
                reasons.append(msg)

    if severity == 0:
        return {"level": "green", "label": "Looks reliable", "reasons": ["No movement or visibility warnings."]}
    if severity == 1:
        return {"level": "amber", "label": "Check warnings", "reasons": reasons[:4]}
    return {"level": "red", "label": "Low reliability", "reasons": reasons[:4]}


def scan_batch_folder(
    folder_path: str | Path,
    engine_ids: Optional[List[str]] = None,
    settings_by_engine: Optional[dict] = None,
) -> List[dict]:
    """Scans a folder and returns parsed metadata + Done / Partly analysed / New status per video."""
    configure_local_cv_paths()
    from tmbench import storage
    from tmbench.naming import parse_filename
    from tmbench.video import list_videos, probe

    videos = list_videos(Path(folder_path))
    selected = engine_ids or ["optical_flow"]
    eff_settings = _effective_settings_by_engine(selected, settings_by_engine)
    master = storage.read_master()
    ok_master = master[master["status"] == "ok"] if (len(master) and "status" in master.columns) else master
    ok_fps = set(ok_master["video_fingerprint"].astype(str)) if (len(ok_master) and "video_fingerprint" in ok_master.columns) else set()

    items: List[dict] = []
    for vp in videos:
        p = Path(vp)
        meta = parse_filename(p.stem, full_path=p)
        status_txt = "New"
        dur = 0.0
        fp = ""
        try:
            info = probe(p)
            dur = float(info.duration_sec)
            fp = info.fingerprint
            done_all = all(
                storage.already_done(master, fp, 0.0, dur, eid, eff_settings[eid])
                for eid in selected
            )
            if done_all:
                status_txt = "Already done"
            elif fp in ok_fps:
                status_txt = "Partly analysed"
        except Exception as exc:
            status_txt = f"Error: {exc}"
        items.append({
            "path": str(p),
            "video": p.name,
            "duration_sec": dur,
            "fingerprint": fp,
            "status": status_txt,
            "artisan_id": meta.get("artisan_id", ""),
            "visit": meta.get("visit", ""),
            "condition": meta.get("condition", ""),
            "motif": meta.get("motif", ""),
        })
    return items


def batch_analyze_folder(
    folder_path: str | Path,
    engine_ids: Optional[List[str]] = None,
    skip_existing: bool = True,
    min_pause_sec: float = 2.0,
    movements_per_stitch: float = 1.0,
    settings_by_engine: Optional[dict] = None,
    meta_overrides: Optional[Dict[str, dict]] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    on_video_done: Optional[Callable[[dict], None]] = None,
    cancel_event=None,
) -> dict:
    """Batch-analyses all videos in a folder cleanly via local CV engines."""
    configure_local_cv_paths()
    from tmbench import storage
    from tmbench.naming import parse_filename
    from tmbench.video import list_videos, probe

    videos = list_videos(Path(folder_path))
    if not videos:
        return {"processed": 0, "skipped": 0, "errors": 0, "cancelled": False, "details": []}

    master = storage.read_master() if skip_existing else None
    ok_fps = set()
    if skip_existing and master is not None and len(master) and "video_fingerprint" in master.columns:
        ok_rows = master[master["status"] == "ok"]
        ok_fps = set(ok_rows["video_fingerprint"].astype(str))

    selected = engine_ids or ["yolo11_pose", "optical_flow"]
    eff_settings = _effective_settings_by_engine(selected, settings_by_engine)
    processed = skipped = errors = 0
    cancelled = False
    details = []
    total = len(videos)

    for i, vp in enumerate(videos):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        p = Path(vp)
        name = p.name
        if progress:
            progress(i / max(total, 1), f"[{i + 1}/{total}] Inspecting {name}...")
        try:
            info = probe(vp)
            if skip_existing:
                to_run = [
                    eid for eid in selected
                    if not storage.already_done(master, info.fingerprint, 0.0, info.duration_sec, eid, eff_settings[eid])
                ]
            else:
                to_run = list(selected)

            if not to_run:
                skipped += 1
                row_info = {"video": name, "status": "Skipped (already done)", "cycles": "-"}
                details.append(row_info)
                if on_video_done:
                    on_video_done(row_info)
                continue

            had_partial = info.fingerprint in ok_fps
            meta = parse_filename(p.stem, full_path=p)
            if meta_overrides:
                ov = meta_overrides.get(str(p)) or meta_overrides.get(name)
                if isinstance(ov, dict):
                    meta = {**meta, **ov}

            res = analyze_clip(
                vp,
                0.0,
                info.duration_sec,
                engine_ids=to_run,
                settings_by_engine=eff_settings,
                min_pause_sec=min_pause_sec,
                movements_per_stitch=movements_per_stitch,
                save_results=True,
                meta=meta,
                source="desktop_exe_batch",
                progress=lambda f, t, idx=i, vname=name: progress((idx + f) / max(total, 1), f"{vname}: {t}") if progress else None,
                cancel_event=cancel_event,
            )
            ok_cnt = sum(1 for o in res["outcomes"] if o.get("ok"))
            processed += 1
            summary_str = ", ".join(
                f"{o['label']}: {o['summary']['movement_cycles']}"
                for o in res["outcomes"] if o.get("ok")
            )
            st_label = f"Partly analysed -> OK ({ok_cnt}/{len(to_run)})" if had_partial else f"OK ({ok_cnt}/{len(to_run)})"
            row_info = {"video": name, "status": st_label, "cycles": summary_str or "All engines failed"}
            details.append(row_info)
            if on_video_done:
                on_video_done(row_info)
        except InterruptedError:
            cancelled = True
            row_info = {"video": name, "status": "Cancelled", "cycles": "-"}
            details.append(row_info)
            if on_video_done:
                on_video_done(row_info)
            break
        except Exception as exc:
            errors += 1
            row_info = {"video": name, "status": f"Error: {exc}", "cycles": "-"}
            details.append(row_info)
            if on_video_done:
                on_video_done(row_info)

    if progress:
        msg = (
            f"Batch cancelled: {processed} processed, {skipped} skipped, {errors} errors."
            if cancelled else
            f"Batch complete: {processed} processed, {skipped} skipped, {errors} errors."
        )
        progress(1.0, msg)
    return {"processed": processed, "skipped": skipped, "errors": errors, "cancelled": cancelled, "details": details}


def get_learner_status() -> dict:
    configure_local_cv_paths()
    from tmbench.learning import CHECKPOINT_PATH, learner

    reg_err = None
    try:
        reg = learner.read_registry()
    except Exception as exc:
        reg = []
        reg_err = str(exc)
    hist = learner.get_history()
    torch_ok = learner.model is not None
    is_calibrated = bool(CHECKPOINT_PATH.exists() and torch_ok)
    return {
        "n_clips": len(reg),
        "checkpoint_exists": CHECKPOINT_PATH.exists(),
        "torch_loaded": torch_ok,
        "is_calibrated": is_calibrated,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "latest_mae": hist[-1]["mae"] if (hist and is_calibrated) else None,
        "latest_nmae_pct": hist[-1]["nmae_pct"] if (hist and is_calibrated) else None,
        "registry": reg,
        "registry_error": reg_err,
        "history": hist,
    }


def train_adaptive_model(epochs: int = 150, progress_callback=None) -> dict:
    configure_local_cv_paths()
    from tmbench.learning import learner
    return learner.train(epochs=epochs, progress_callback=progress_callback)


def add_manual_clip_and_train(
    video_path: str | Path,
    start_sec: float,
    end_sec: float,
    manual_count: float,
    clip_label: Optional[str] = None,
    epochs: int = 150,
    progress=None,
) -> dict:
    """Extracts YOLOv11 + OpticalFlow + self-discovered features for a verified clip,
    logs its manual stitch count, and calibrates via RL + Backpropagation."""
    configure_local_cv_paths()
    from tmbench.learning import extract_clip_features, learner
    from tmbench.pipeline import run_engines
    from tmbench.video import Clip, probe

    vp = Path(video_path)
    info = probe(str(vp))
    st_s = max(0.0, min(float(start_sec), info.duration_sec))
    en_s = max(st_s + 5.0, min(float(end_sec), info.duration_sec))
    clip = Clip(str(vp), st_s, en_s)
    meta = parse_video_metadata(vp)

    outcomes = run_engines(
        clip,
        ["optical_flow", "yolo11_pose"],
        progress=lambda f, t: progress(0.05 + 0.65 * f, t) if progress else None,
    )
    feats = extract_clip_features(clip, meta=meta, base_outcomes=outcomes)
    lbl = clip_label or f"{meta.get('artisan_id') or vp.stem}_{int(st_s)}-{int(en_s)}s"
    n_buf = learner.add_ground_truth(lbl, vp.name, st_s, en_s, float(manual_count), feats, meta=meta)
    train_res = learner.train(
        epochs=epochs,
        progress_callback=lambda f, t: progress(0.70 + 0.30 * f, t) if progress else None,
    )
    train_res["n_buffer"] = n_buf
    train_res["features_added"] = {"of_raw": feats.of_raw_count, "yolo_raw": feats.yolo_raw_count, "auto": feats.auto_discovered_cycles}
    return train_res


def delete_ground_truth_and_train(
    indices: List[int],
    epochs: int = 150,
    progress=None,
) -> dict:
    """Deletes verified clips by 0-based index and re-calibrates on the remaining knowledge base."""
    configure_local_cv_paths()
    from tmbench.learning import learner

    removed = learner.remove_ground_truth_indices(indices)
    if not removed:
        return {"ok": False, "error": "No matching knowledge-base entries selected."}

    remaining = learner.read_registry()
    if not remaining:
        return {"ok": True, "removed": removed, "n_samples": 0}

    train_res = learner.train(epochs=epochs, progress_callback=progress)
    train_res["removed"] = removed
    return train_res


def validation_template_csv() -> str:
    """Returns CSV header + example row for manual-count validation."""
    from tmbench import validation
    cols = ",".join(validation.MANUAL_COLUMNS)
    sample = "Clip-01,LKO03_V1_G_A.mp4,0,60,35,34,LKO03,With glasses"
    return f"{cols}\n{sample}\n"


def validate_manual_csv(csv_path: str | Path, engine_ids: Optional[List[str]] = None,
                        progress=None, cancel_event=None) -> dict:
    """Runs engines on clips from a manual-count CSV, computes validation agreement,
    never scores the Adaptive Learner on clips it already trained on, and adds new clips
    to the registry only after the engine run succeeds."""
    configure_local_cv_paths()
    import math
    import pandas as pd
    from tmbench import config, validation
    from tmbench.learning import extract_clip_features, learner
    from tmbench.pipeline import run_engines
    from tmbench.video import Clip, probe

    df = pd.read_csv(csv_path)
    selected = engine_ids or ["adaptive_learner", "yolo11_pose", "optical_flow", "hand_landmarks"]

    existing_keys = {
        (str(r.get("video_file", "")), round(float(r.get("start_sec", 0.0)), 1), round(float(r.get("end_sec", 0.0)), 1))
        for r in learner.read_registry()
    }

    rows = []
    for idx, row in df.iterrows():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Validation cancelled by user.")
        vfile = str(row.get("video_file", "")).strip()
        if not vfile or vfile.lower() == "nan":
            continue
        vpath = Path(vfile)
        if not vpath.exists():
            vpath = config.VIDEO_DIR / vfile
        if not vpath.exists():
            continue

        info = probe(str(vpath))
        st_sec = float(row["start_sec"]) if pd.notna(row.get("start_sec")) else 0.0
        en_sec = float(row["end_sec"]) if pd.notna(row.get("end_sec")) else info.duration_sec
        st_sec = max(0.0, min(st_sec, info.duration_sec))
        en_sec = max(st_sec + 1.0, min(en_sec, info.duration_sec))

        c1 = float(row["coder1_count"]) if pd.notna(row.get("coder1_count")) else float("nan")
        c2 = float(row["coder2_count"]) if pd.notna(row.get("coder2_count")) else float("nan")
        refs = [x for x in (c1, c2) if not math.isnan(x)]
        if not refs:
            continue
        ref = sum(refs) / len(refs)

        clip_key = (vpath.name, round(st_sec, 1), round(en_sec, 1))
        in_training_set = clip_key in existing_keys

        clip = Clip(str(vpath), st_sec, en_sec)
        if progress:
            progress(idx / max(len(df), 1), f"Validating {vpath.name} ({st_sec:.0f}s-{en_sec:.0f}s)...")
        outcomes = run_engines(clip, selected, cancel_event=cancel_event)

        if any(o.get("ok") for o in outcomes):
            try:
                feats = extract_clip_features(clip, base_outcomes=outcomes)
                learner.add_ground_truth(
                    str(row.get("clip_label", f"Clip-{idx+1}")),
                    vpath.name,
                    st_sec,
                    en_sec,
                    ref,
                    feats,
                )
            except Exception:
                pass

        for o in outcomes:
            if o.get("ok"):
                rows.append({
                    "clip_label": row.get("clip_label", vpath.name),
                    "condition": "" if pd.isna(row.get("condition", "")) else str(row.get("condition", "")),
                    "coder1": c1,
                    "coder2": c2,
                    "ref": ref,
                    "in_training_set": in_training_set,
                    "engine_id": o["engine_id"],
                    "engine_label": o["label"],
                    "engine_count": o["summary"]["movement_cycles"],
                })

    if not rows:
        return {"rows": [], "summary": []}

    vdf = pd.DataFrame(rows)
    summary = []
    for eid, g in vdf.groupby("engine_id"):
        label = str(g["engine_label"].iloc[0])
        excluded_n = 0
        eval_g = g
        if eid == "adaptive_learner":
            unseen = g[~g["in_training_set"]]
            excluded_n = int(g["in_training_set"].sum())
            eval_g = unseen
        if not len(eval_g):
            summary.append({
                "EngineID": eid,
                "Engine": label,
                "Clips": 0,
                "ExcludedTrainingClips": excluded_n,
                "Verdict": "skipped (all in training set)",
                "Normalized Error %": "N/A",
                "MAE": "N/A",
                "ICC(2,1) Agreement": "N/A",
                "Bias": "N/A",
                "Reasons": "Adaptive Learner is never scored on clips it already trained on.",
            })
            continue

        cond_arg = eval_g["condition"] if "condition" in eval_g.columns else None
        ag = validation.agreement(eval_g["engine_count"], eval_g["ref"], cond_arg)
        icc_val = ag.get("icc")
        icc_txt = f"{icc_val:.2f}" if (icc_val is not None and not math.isnan(icc_val)) else "N/A"
        summary.append({
            "EngineID": eid,
            "Engine": label,
            "Clips": ag.get("n_clips", 0),
            "ExcludedTrainingClips": excluded_n,
            "Verdict": ag.get("verdict", "N/A"),
            "Normalized Error %": f"{ag['nmae_pct']}%" if "nmae_pct" in ag else "N/A",
            "MAE": ag.get("mae", "N/A"),
            "ICC(2,1) Agreement": icc_txt,
            "Bias": f"{ag['bias']:+.2f}" if "bias" in ag else "N/A",
            "Reasons": "; ".join(ag.get("verdict_reasons", [])),
        })

    if progress:
        progress(1.0, "Validation complete")
    return {"rows": rows, "summary": summary}


if __name__ == "__main__":
    rep = connect(verify_imports=True)
    print("InSight Local CV Library Connection Report")
    print("=" * 50)
    print(f"App Dir      : {rep['app_dir']}")
    print(f"Library File : {rep['cv_library_file']}")
    print(f"Pkg Sources  : {rep['package_dirs']}")
    print(f"CV Versions  : {rep['versions']}")
    print(f"Engines Ready: {len(rep['engines_ready'])} -> {rep['engines_ready']}")
    if rep.get("import_errors"):
        print(f"Import Errors: {rep['import_errors']}")
    if rep.get("engine_unavailable"):
        print(f"Unavailable  : {rep['engine_unavailable']}")
