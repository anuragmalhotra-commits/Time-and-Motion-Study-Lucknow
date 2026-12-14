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


def _build_chunks(start_sec: float, end_sec: float, chunk_sec: float = CHUNK_DURATION_SEC):
    """Splits [start_sec, end_sec] into ~60s windows, merging any <8s remainder into the last chunk."""
    total = end_sec - start_sec
    if total <= CHUNK_THRESHOLD_SEC:
        return [(start_sec, end_sec)]
    chunks = []
    cur = start_sec
    while cur < end_sec - 1e-6:
        nxt = min(end_sec, cur + chunk_sec)
        if (end_sec - nxt) < 8.0:
            nxt = end_sec
        chunks.append((cur, nxt))
        cur = nxt
    return chunks


def _stitch_results(eid: str, chunk_results: list[tuple[float, EngineResult]], base_start: float) -> EngineResult:
    """Combines chunked EngineResult objects into a unified full-session EngineResult."""
    if len(chunk_results) == 1:
        return chunk_results[0][1]

    fps = float(chunk_results[0][1].fps)
    cum_parts = []
    act_parts = []
    score_parts = []
    has_scores = all(r.score is not None for _, r in chunk_results)
    events = []
    warnings = []
    seen_warn = set()
    extra_keys = set(chunk_results[0][1].extra_series.keys())
    for _, r in chunk_results[1:]:
        extra_keys &= set(r.extra_series.keys())
    extra_accum = {k: [] for k in extra_keys}

    cum_offset = 0.0
    for c_start, r in chunk_results:
        c = np.nan_to_num(np.asarray(r.cum_counts, dtype=float))
        if len(c):
            cum_parts.append(c + cum_offset)
            cum_offset += float(c[-1])
        act_parts.append(np.asarray(r.active, dtype=bool))
        if has_scores:
            score_parts.append(np.asarray(r.score, dtype=float))
        if r.event_times:
            rel_offset = c_start - base_start
            events.extend([round(float(t) + rel_offset, 3) for t in r.event_times])
        for k in extra_keys:
            extra_accum[k].append(np.asarray(r.extra_series[k]))
        for w in r.warnings:
            if w not in seen_warn:
                seen_warn.add(w)
                warnings.append(w)

    cum_all = np.concatenate(cum_parts) if cum_parts else np.zeros(0, dtype=float)
    act_all = np.concatenate(act_parts) if act_parts else np.zeros(0, dtype=bool)
    score_all = np.concatenate(score_parts) if (has_scores and score_parts) else None
    extra_all = {k: np.concatenate(v) for k, v in extra_accum.items() if v}

    last_details = dict(chunk_results[-1][1].details)
    last_details["streaming_chunks"] = len(chunk_results)

    base_method = chunk_results[0][1].method_used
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


def run_engines(clip, engine_ids, settings_by_engine=None, min_pause_sec=2.0, progress=None):
    """Returns a list of outcome dicts (one per engine). Never raises for engine errors.
    Automatically processes videos > 90s in 60s streaming chunks to avoid MemoryError."""
    settings_by_engine = settings_by_engine or {}
    chunks = _build_chunks(float(clip.start_sec), float(clip.end_sec))
    n_chunks = len(chunks)

    # Order optical_flow before adaptive_learner within each chunk so features share results cleanly
    ordered_ids = list(engine_ids)
    if "optical_flow" in ordered_ids and "adaptive_learner" in ordered_ids:
        if ordered_ids.index("optical_flow") > ordered_ids.index("adaptive_learner"):
            ordered_ids.remove("optical_flow")
            ordered_ids.insert(ordered_ids.index("adaptive_learner"), "optical_flow")

    per_engine_chunks = {eid: [] for eid in engine_ids}
    per_engine_errors = {}
    per_engine_secs = {eid: 0.0 for eid in engine_ids}

    total_steps = n_chunks * max(1, len(ordered_ids))
    step_idx = 0

    for ci, (c0, c1) in enumerate(chunks):
        sub_clip = clip if n_chunks == 1 else Clip(clip.path, c0, c1, clip.roi)
        shared_outcomes = {}
        sub_clip._shared_outcomes = shared_outcomes

        for eid in ordered_ids:
            if eid in per_engine_errors:
                step_idx += 1
                continue
            eng = ENGINES[eid]
            s = {**eng.default_settings(), **settings_by_engine.get(eid, {})}
            cur_step = step_idx

            def sub_prog(frac, text, base_step=cur_step, label=eng.label, chunk_i=ci):
                if progress:
                    prefix = f"[{label} {chunk_i + 1}/{n_chunks}]" if n_chunks > 1 else f"[{label}]"
                    progress((base_step + frac) / total_steps, f"{prefix} {text}")

            t0 = time.time()
            try:
                r = eng.run(sub_clip, s, progress=sub_prog)
                per_engine_chunks[eid].append((c0, r))
                shared_outcomes[eid] = r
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
        storage.save_engine_output(run_dir, o)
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
