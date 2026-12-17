"""Runs selected engines on one clip (with automatic 60s streaming chunks for long videos),
computes common metrics, and saves everything."""
import time
import traceback

import numpy as np

from . import storage
from .engines import ENGINES
from .engines.base import EngineResult
from .metrics import compute_metrics
from .video import Clip

CHUNK_DURATION_SEC = 60.0
CHUNK_THRESHOLD_SEC = 90.0
CHUNK_OVERLAP_SEC = 4.0


def _build_chunks(
    start_sec: float,
    end_sec: float,
    chunk_sec: float = CHUNK_DURATION_SEC,
    overlap_sec: float = CHUNK_OVERLAP_SEC,
):
    """Splits [start_sec, end_sec] into overlapping ~60s windows, merging any <8s remainder into the last chunk."""
    total = end_sec - start_sec
    if total <= CHUNK_THRESHOLD_SEC:
        return [(start_sec, end_sec)]
    ov = max(0.0, min(float(overlap_sec), chunk_sec * 0.25))
    chunks = []
    cur = start_sec
    while cur < end_sec - 1e-6:
        nxt = min(end_sec, cur + chunk_sec)
        if (end_sec - nxt) < 8.0:
            nxt = end_sec
        chunks.append((cur, nxt))
        if nxt >= end_sec - 1e-6:
            break
        cur = nxt - ov
    return chunks


def _stitch_results(
    eid: str,
    chunk_results: list[tuple[float, float, EngineResult]],
    base_start: float,
) -> EngineResult:
    """Combines overlapping chunked EngineResult objects into one unified EngineResult."""
    if len(chunk_results) == 1:
        return chunk_results[0][2]

    fps = float(chunk_results[0][2].fps)
    cum_parts = []
    act_parts = []
    score_parts = []
    has_scores = all(r.score is not None for _, _, r in chunk_results)
    events: list[float] = []
    warnings = []
    seen_warn = set()
    extra_keys = set(chunk_results[0][2].extra_series.keys())
    for _, _, r in chunk_results[1:]:
        extra_keys &= set(r.extra_series.keys())
    extra_accum = {k: [] for k in extra_keys}

    cum_offset = 0.0
    n_chunks = len(chunk_results)
    for idx, (c_start, c_end, r) in enumerate(chunk_results):
        c = np.nan_to_num(np.asarray(r.cum_counts, dtype=float))
        T_c = len(c)
        r_fps = float(r.fps) if r.fps else fps
        t_abs = c_start + np.arange(T_c) / max(r_fps, 1e-6)

        if idx == 0:
            left_cut = -np.inf
        else:
            prev_end = chunk_results[idx - 1][1]
            left_cut = 0.5 * (c_start + prev_end) if prev_end > c_start else c_start

        if idx == n_chunks - 1:
            right_cut = np.inf
        else:
            next_start = chunk_results[idx + 1][0]
            right_cut = 0.5 * (c_end + next_start) if c_end > next_start else c_end

        keep = (t_abs >= left_cut) & (t_abs < right_cut)
        if T_c and keep.any():
            first_idx = int(np.argmax(keep))
            c_base = float(c[first_idx - 1]) if first_idx > 0 else 0.0
            c_slice = np.maximum(0.0, c[keep] - c_base)
            cum_parts.append(c_slice + cum_offset)
            cum_offset += float(c_slice[-1])
        act_parts.append(np.asarray(r.active, dtype=bool)[keep] if T_c else np.zeros(0, dtype=bool))
        if has_scores:
            score_parts.append(np.asarray(r.score, dtype=float)[keep] if T_c else np.zeros(0, dtype=float))
        if r.event_times:
            rel_offset = c_start - base_start
            for t in r.event_times:
                abs_t = c_start + float(t)
                if left_cut <= abs_t < right_cut:
                    rel_t = round(float(t) + rel_offset, 3)
                    if not events or abs(rel_t - events[-1]) >= 0.25:
                        events.append(rel_t)
        for k in extra_keys:
            arr = np.asarray(r.extra_series[k])
            extra_accum[k].append(arr[keep] if len(arr) == T_c else arr)
        for w in r.warnings:
            if w not in seen_warn:
                seen_warn.add(w)
                warnings.append(w)

    cum_all = np.concatenate(cum_parts) if cum_parts else np.zeros(0, dtype=float)
    act_all = np.concatenate(act_parts) if act_parts else np.zeros(0, dtype=bool)
    score_all = np.concatenate(score_parts) if (has_scores and score_parts) else None
    extra_all = {k: np.concatenate(v) for k, v in extra_accum.items() if v}

    last_details = dict(chunk_results[-1][2].details)
    last_details["streaming_chunks"] = len(chunk_results)

    base_method = chunk_results[0][2].method_used
    return EngineResult(
        engine_id=eid,
        fps=fps,
        cum_counts=cum_all,
        active=act_all,
        score=score_all,
        event_times=events if events else None,
        method_used=f"{base_method} ({len(chunk_results)}×60s streamed chunks)" if base_method else "",
        details=last_details,
        warnings=warnings,
        extra_series=extra_all,
    )


def run_engines(
    clip,
    engine_ids,
    settings_by_engine=None,
    min_pause_sec=2.0,
    progress=None,
    cancel_event=None,
):
    """Returns a list of outcome dicts (one per engine). Never raises for engine errors.
    Automatically processes videos > 90s in overlapping 60s streaming chunks to avoid MemoryError."""
    settings_by_engine = settings_by_engine or {}
    chunks = _build_chunks(float(clip.start_sec), float(clip.end_sec))
    n_chunks = len(chunks)

    # Order base CV engines (optical_flow, yolo11_pose, hand_landmarks) BEFORE adaptive_learner
    # so AdaptiveLearner fuses all available signals in one zero-duplicate pass.
    ordered_ids = [eid for eid in engine_ids if eid != "adaptive_learner"]
    if "adaptive_learner" in engine_ids:
        ordered_ids.append("adaptive_learner")

    # Split engines into continuous-pass (e.g. stitch_pull) vs chunked engines
    chunk_ids = [eid for eid in ordered_ids if getattr(ENGINES[eid], "supports_chunking", True)]
    cont_ids = [eid for eid in ordered_ids if not getattr(ENGINES[eid], "supports_chunking", True)]

    per_engine_chunks = {eid: [] for eid in engine_ids}
    per_engine_errors = {}
    per_engine_secs = {eid: 0.0 for eid in engine_ids}

    total_steps = (n_chunks * len(chunk_ids)) + len(cont_ids)
    total_steps = max(1, total_steps)
    step_idx = 0

    for eid in cont_ids:
        if cancel_event is not None and cancel_event.is_set():
            clip.release()
            raise InterruptedError("Analysis cancelled by user.")
        eng = ENGINES[eid]
        s = {**eng.default_settings(), **settings_by_engine.get(eid, {})}
        cur_step = step_idx

        def cont_prog(frac, text, base_step=cur_step, label=eng.label):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Analysis cancelled by user.")
            if progress:
                progress((base_step + frac) / total_steps, f"[{label}] {text}")

        t0 = time.time()
        try:
            r = eng.run(clip, s, progress=cont_prog)
            per_engine_chunks[eid].append((float(clip.start_sec), float(clip.end_sec), r))
        except InterruptedError:
            clip.release()
            raise
        except MemoryError as e:
            per_engine_errors[eid] = (str(e), "")
        except Exception as e:
            per_engine_errors[eid] = (f"{type(e).__name__}: {e}", traceback.format_exc())
        per_engine_secs[eid] += time.time() - t0
        step_idx += 1

    for ci, (c0, c1) in enumerate(chunks):
        if not chunk_ids:
            break
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Analysis cancelled by user.")
        sub_clip = clip if n_chunks == 1 else Clip(clip.path, c0, c1, clip.roi)
        shared_outcomes = {}
        sub_clip._shared_outcomes = shared_outcomes

        for eid in chunk_ids:
            if cancel_event is not None and cancel_event.is_set():
                sub_clip.release()
                clip.release()
                raise InterruptedError("Analysis cancelled by user.")
            if eid in per_engine_errors:
                step_idx += 1
                continue
            eng = ENGINES[eid]
            s = {**eng.default_settings(), **settings_by_engine.get(eid, {})}
            cur_step = step_idx

            def sub_prog(frac, text, base_step=cur_step, label=eng.label, chunk_i=ci):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Analysis cancelled by user.")
                if progress:
                    prefix = f"[{label} {chunk_i + 1}/{n_chunks}]" if n_chunks > 1 else f"[{label}]"
                    progress((base_step + frac) / total_steps, f"{prefix} {text}")

            t0 = time.time()
            try:
                r = eng.run(sub_clip, s, progress=sub_prog)
                per_engine_chunks[eid].append((c0, c1, r))
                shared_outcomes[eid] = r
            except InterruptedError:
                sub_clip.release()
                clip.release()
                raise
            except MemoryError as e:
                per_engine_errors[eid] = (str(e), "")
            except Exception as e:
                per_engine_errors[eid] = (f"{type(e).__name__}: {e}", traceback.format_exc())
            per_engine_secs[eid] += time.time() - t0
            step_idx += 1

        sub_clip.release()

    clip.release()

    outcomes = []
    for eid in engine_ids:
        eng = ENGINES[eid]
        s = {**eng.default_settings(), **settings_by_engine.get(eid, {})}
        out = {"engine_id": eid, "label": eng.label, "settings": s, "seconds": per_engine_secs[eid]}
        if eid in per_engine_errors:
            err, tr = per_engine_errors[eid]
            out.update(ok=False, error=err)
            if tr:
                out["trace"] = tr
        elif per_engine_chunks[eid]:
            stitched = _stitch_results(eid, per_engine_chunks[eid], float(clip.start_sec))
            if getattr(stitched, "details", None) and stitched.details.get("custom_metrics"):
                cm = stitched.details["custom_metrics"]
                summary, pauses, fifths = cm["summary"], cm["pauses"], cm["fifths"]
            else:
                summary, pauses, fifths = compute_metrics(
                    stitched.cum_counts, stitched.active, stitched.fps, min_pause_sec, stitched.event_times
                )
            out.update(ok=True, result=stitched, summary=summary, pauses=pauses, fifths=fifths)
        else:
            out.update(ok=False, error="No output generated.")
        outcomes.append(out)
    return outcomes


def save_outcomes(outcomes, meta, info, clip, ratio, source, delete_source_video=False):
    run_dir = storage.make_run_dir(meta, info.path)
    # Save lightweight thumbnail of the first frame with ROI preview (persists visual context without storing video)
    try:
        from .video import preview_frame
        thumb = preview_frame(info.path, clip.start_sec, clip.roi, max_width=480)
        if thumb is not None:
            import cv2
            cv2.imwrite(str(run_dir / "preview_thumbnail.jpg"), cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR))
    except Exception:
        pass

    rows = []
    for o in outcomes:
        o["run_dir"] = str(run_dir)
        storage.save_engine_output(run_dir, o, meta=meta)
        rows.append(storage.master_row(meta, info, clip, o, o["settings"], ratio, source))
    warn = storage.append_master(rows)

    if delete_source_video:
        try:
            from pathlib import Path
            p = Path(info.path)
            if p.exists():
                p.unlink()
        except Exception:
            pass

    return run_dir, warn


def parse_settings(pairs):
    """'engine.key=value' strings -> {engine: {key: typed value}} (for the command-line tools)."""
    from .engines import ENGINES
    out = {}
    for p in pairs or []:
        if "=" not in p or "." not in p.split("=", 1)[0]:
            raise ValueError(f"Setting '{p}' must look like engine.key=value, e.g. transrac.window_sec=10")
        lhs, val = p.split("=", 1)
        eid, key = lhs.split(".", 1)
        if eid not in ENGINES:
            raise ValueError(f"Unknown engine '{eid}' in '{p}'")
        spec = {s.key: s for s in ENGINES[eid].settings}.get(key)
        if spec is None:
            raise ValueError(f"Unknown setting '{key}' for {eid}. Options: {', '.join(s.key for s in ENGINES[eid].settings)}")
        if spec.kind == "float":
            v = float(val)
        elif spec.kind == "int":
            v = int(val)
        elif spec.kind == "bool":
            v = val.lower() in ("1", "true", "yes")
        elif spec.kind == "choice":
            v = type(spec.default)(val)
        else:
            v = val
        out.setdefault(eid, {})[key] = v
    return out
