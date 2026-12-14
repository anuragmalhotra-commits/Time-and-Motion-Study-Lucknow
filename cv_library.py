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
        Path(r"C:\repnetvenv\Lib\site-packages"),
        Path(r"C:\repnet_pkgs"),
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

    for mod_name in ("cv2", "torch", "ultralytics", "scipy", "mediapipe"):
        try:
            mod = importlib.import_module(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "loaded")
        except Exception as exc:
            errors[mod_name] = f"{type(exc).__name__}: {exc}"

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


def render_preview(video_path: str | Path, at_sec: float = 0.0, roi_bounds: tuple = (0.0, 0.0, 1.0, 1.0),
                   use_yolo_overlay: bool = False, max_width: int = 640):
    """Extracts a preview RGB frame, optionally annotated with YOLOv11-Pose skeleton."""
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
            model = YOLO(str(weights))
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

    outcomes = run_engines(
        clip,
        selected,
        settings_by_engine=settings_by_engine,
        min_pause_sec=min_pause_sec,
        progress=progress,
    )

    run_dir, warn = None, None
    if save_results:
        clean_meta = meta or parse_video_metadata(video_path)
        ratio = float(movements_per_stitch) if movements_per_stitch and movements_per_stitch > 0 else 1.0
        run_dir, warn = save_outcomes(
            outcomes, clean_meta, info, clip, ratio, source, delete_source_video=False
        )

    return {
        "video_info": info,
        "clip": clip,
        "outcomes": outcomes,
        "run_dir": str(run_dir) if run_dir else None,
        "warning": warn,
    }


def batch_analyze_folder(
    folder_path: str | Path,
    engine_ids: Optional[List[str]] = None,
    skip_existing: bool = True,
    min_pause_sec: float = 2.0,
    progress: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Batch-analyses all videos in a folder cleanly via local CV engines."""
    configure_local_cv_paths()
    from tmbench import storage
    from tmbench.naming import parse_filename
    from tmbench.video import list_videos, probe

    videos = list_videos(Path(folder_path))
    if not videos:
        return {"processed": 0, "skipped": 0, "errors": 0, "details": []}

    existing_fps = set()
    if skip_existing:
        master = storage.read_master()
        if len(master):
            for _, row in master[master["status"] == "ok"].iterrows():
                existing_fps.add((str(row.get("video_fingerprint", "")), str(row.get("engine_id", ""))))

    selected = engine_ids or ["yolo11_pose", "optical_flow"]
    processed = skipped = errors = 0
    details = []
    total = len(videos)

    for i, vp in enumerate(videos):
        name = Path(vp).name
        if progress:
            progress(i / max(total, 1), f"[{i + 1}/{total}] Inspecting {name}...")
        try:
            info = probe(vp)
            to_run = (
                [eid for eid in selected if (info.fingerprint, eid) not in existing_fps]
                if skip_existing
                else selected
            )
            if not to_run:
                skipped += 1
                details.append({"video": name, "status": "skipped", "cycles": "-"})
                continue

            meta = parse_filename(Path(vp).stem, full_path=vp)
            res = analyze_clip(
                vp,
                0.0,
                info.duration_sec,
                engine_ids=to_run,
                min_pause_sec=min_pause_sec,
                save_results=True,
                meta=meta,
                source="desktop_exe_batch",
                progress=lambda f, t, idx=i: progress((idx + f) / max(total, 1), f"{name}: {t}") if progress else None,
            )
            ok_cnt = sum(1 for o in res["outcomes"] if o.get("ok"))
            processed += 1
            summary_str = ", ".join(
                f"{o['engine_id']}: {o['summary']['movement_cycles']}"
                for o in res["outcomes"] if o.get("ok")
            )
            details.append({"video": name, "status": f"ok ({ok_cnt}/{len(to_run)})", "cycles": summary_str})
        except Exception as exc:
            errors += 1
            details.append({"video": name, "status": f"error: {exc}", "cycles": "-"})

    if progress:
        progress(1.0, f"Batch complete: {processed} processed, {skipped} skipped, {errors} errors.")
    return {"processed": processed, "skipped": skipped, "errors": errors, "details": details}


def get_learner_status() -> dict:
    configure_local_cv_paths()
    from tmbench.learning import CHECKPOINT_PATH, learner
    reg = learner.read_registry()
    hist = learner.get_history()
    return {
        "n_clips": len(reg),
        "checkpoint_exists": CHECKPOINT_PATH.exists(),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "latest_mae": hist[-1]["mae"] if hist else None,
        "latest_nmae_pct": hist[-1]["nmae_pct"] if hist else None,
        "registry": reg,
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


def validate_manual_csv(csv_path: str | Path, engine_ids: Optional[List[str]] = None,
                        progress=None) -> dict:
    """Runs engines on clips from a manual-count CSV and updates the AI learning registry."""
    configure_local_cv_paths()
    import pandas as pd
    from tmbench import config, validation
    from tmbench.learning import extract_clip_features, learner
    from tmbench.pipeline import run_engines
    from tmbench.video import Clip, probe

    df = pd.read_csv(csv_path)
    selected = engine_ids or ["adaptive_learner", "yolo11_pose", "optical_flow", "hand_landmarks"]
    rows = []

    for idx, row in df.iterrows():
        vfile = str(row.get("video_file", "")).strip()
        if not vfile:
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
        refs = [x for x in (c1, c2) if not np.isnan(x)] if "np" in globals() else [x for x in (c1, c2) if x == x]
        if not refs:
            continue
        ref = sum(refs) / len(refs)

        clip = Clip(str(vpath), st_sec, en_sec)
        if progress:
            progress(idx / max(len(df), 1), f"Validating {vpath.name} ({st_sec:.0f}s-{en_sec:.0f}s)...")
        outcomes = run_engines(clip, selected)

        try:
            feats = extract_clip_features(clip, base_outcomes=outcomes)
            learner.add_ground_truth(str(row.get("clip_label", f"Clip-{idx+1}")), vpath.name, st_sec, en_sec, ref, feats)
        except Exception:
            pass

        for o in outcomes:
            if o.get("ok"):
                rows.append({
                    "clip_label": row.get("clip_label", vpath.name),
                    "condition": row.get("condition", ""),
                    "coder1": c1,
                    "coder2": c2,
                    "ref": ref,
                    "engine_id": o["engine_id"],
                    "engine_label": o["label"],
                    "engine_count": o["summary"]["movement_cycles"],
                })

    if not rows:
        return {"rows": [], "summary": []}

    vdf = pd.DataFrame(rows)
    summary = [validation.assess(g) for _, g in vdf.groupby("engine_id")]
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
