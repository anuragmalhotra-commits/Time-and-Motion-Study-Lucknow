"""InSight Time & Motion Bench — Windows Desktop Application & CLI.

Zero-upload local desktop application backed by `cv_library.py` and `tmbench/`.
"""
from __future__ import annotations

import argparse
import ctypes
import logging
import os
import shutil
import sys
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple


def _app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


APP_ROOT = _app_root()
os.chdir(str(APP_ROOT))
os.environ["INSIGHT_APP_DIR"] = str(APP_ROOT)
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import cv_library  # noqa: E402
from tmbench import config  # noqa: E402


def _setup_app_logger() -> logging.Logger:
    log_dir = config.RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "app.log"
    lgr = logging.getLogger("insight_desktop")
    if not lgr.handlers:
        lgr.setLevel(logging.INFO)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        lgr.addHandler(fh)
    return lgr


APP_LOGGER = _setup_app_logger()


def _attach_console_if_needed() -> None:
    """Attach to parent console when a --windowed frozen EXE is invoked from a terminal."""
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return
    try:
        if ctypes.windll.kernel32.AttachConsole(-1):
            if sys.stdout is None:
                sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace")
            if sys.stderr is None:
                sys.stderr = open("CONOUT$", "w", encoding="utf-8", errors="replace")
    except Exception:
        pass


def parse_time_input(text: str) -> float:
    """Parses seconds ('90', '90.5') or MM:SS / HH:MM:SS into float seconds."""
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("Time value cannot be blank.")
    if ":" not in raw:
        val = float(raw)
        if val < 0:
            raise ValueError("Time cannot be negative.")
        return val
    parts = raw.split(":")
    if len(parts) == 2:
        mins, secs = float(parts[0]), float(parts[1])
        if mins < 0 or secs < 0 or secs >= 60:
            raise ValueError(f"Invalid MM:SS time '{raw}'.")
        return mins * 60.0 + secs
    if len(parts) == 3:
        hrs, mins, secs = float(parts[0]), float(parts[1]), float(parts[2])
        if hrs < 0 or mins < 0 or mins >= 60 or secs < 0 or secs >= 60:
            raise ValueError(f"Invalid HH:MM:SS time '{raw}'.")
        return hrs * 3600.0 + mins * 60.0 + secs
    raise ValueError(f"Unsupported time format '{raw}'. Use seconds or MM:SS.")


def format_time_mmss(seconds: float) -> str:
    """Formats seconds as M:SS (or H:MM:SS) for timeline labels."""
    sec = max(0.0, float(seconds))
    total_int = int(round(sec))
    h, rem = divmod(total_int, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _format_eta(elapsed: float, frac: float) -> str:
    if frac <= 0.02 or frac >= 0.999 or elapsed < 1.5:
        return ""
    rem = max(0.0, elapsed * (1.0 - frac) / frac)
    return f" | Elapsed {format_time_mmss(elapsed)} | ETA ~{format_time_mmss(rem)}"


# ----------------------------------------------------------------------------
# Headless CLI Runner (--test-cv, --clip, --batch)
# ----------------------------------------------------------------------------
def _run_cli(args: argparse.Namespace) -> int:
    _attach_console_if_needed()
    info = cv_library.connect(APP_ROOT, verify_imports=True)
    status = cv_library.get_engine_status()

    print("=" * 68)
    print(f"  InSight Time & Motion Bench [{config.VALIDATION_STATUS.upper()}]")
    print("=" * 68)
    print(f"CV Library : {info['cv_library_file']}")
    print(f"Core Stack : {info.get('versions', {})}")
    print(f"Ready      : {len(info.get('engines_ready', []))} engines -> {info.get('engines_ready', [])}")
    if info.get("import_errors"):
        print(f"Warnings   : {info['import_errors']}")

    if args.test_cv:
        import tempfile
        from tmbench.synth import make_stitch_pull_video

        with tempfile.TemporaryDirectory(prefix="insight_cv_") as td:
            vpath = Path(td) / "stitch_probe.mp4"
            true_times = make_stitch_pull_video(vpath, stitch_times=[3.0, 6.0, 9.0, 12.0, 15.0], dur=18.0)
            print(f"\n[CV Smoke Test] Synthetic true stitches = {len(true_times)}")
            passed = 0
            failed = 0
            for eid in ("stitch_pull", "optical_flow", "hand_landmarks", "repnet_torch"):
                ok, msg = status.get(eid, (False, "Not registered"))
                if not ok:
                    print(f"  SKIP {eid:<18} -> {msg}")
                    continue
                if eid == "hand_landmarks":
                    print(f"  OK   {eid:<18} -> {msg} (needs real hands)")
                    passed += 1
                    continue
                try:
                    res = cv_library.analyze_clip(
                        vpath, 0.0, None, engine_ids=[eid], save_results=False,
                    )
                    o = res["outcomes"][0]
                    if o.get("ok"):
                        cnt = o["summary"].get("stitches", o["summary"]["movement_cycles"])
                        print(f"  OK   {eid:<18} -> {cnt} events ({o['seconds']:.2f}s)")
                        passed += 1
                    else:
                        print(f"  FAIL {eid:<18} -> {o.get('error')}")
                        failed += 1
                except Exception as exc:
                    print(f"  FAIL {eid:<18} -> {exc}")
                    failed += 1

        if passed == 0 or failed > 0:
            print(f"[FAIL] {passed} engine(s) passed, {failed} engine(s) failed.")
            return 3
        print(f"[PASS] {passed} available engine(s) verified.")
        return 0

    if args.clip:
        vpath = Path(args.clip)
        if not vpath.exists():
            print(f"[ERROR] Video not found: {vpath}")
            return 1
        res = cv_library.analyze_clip(
            vpath,
            start_sec=args.start,
            end_sec=args.end,
            engine_ids=args.engines,
            save_results=True,
            progress=lambda f, t: print(f"  [{int(f * 100):3d}%] {t}"),
        )
        print(f"\nSaved run to: {res['run_dir']}")
        for o in res["outcomes"]:
            if o.get("ok"):
                s = o["summary"]
                cnt = s.get("stitches", s["movement_cycles"])
                print(f"  OK   {o['label']}: {cnt} | {s['active_pace_per_min']}/min | Active {s['active_pct']}%")
            else:
                print(f"  ERR  {o['label']}: {o.get('error')}")
        return 0

    if args.batch:
        folder = Path(args.batch)
        if not folder.exists():
            print(f"[ERROR] Folder not found: {folder}")
            return 1
        summary = cv_library.batch_analyze_folder(
            folder,
            engine_ids=args.engines,
            skip_existing=not args.overwrite,
            progress=lambda f, t: print(f"  [{int(f * 100):3d}%] {t}"),
        )
        print(f"\nBatch Done -> Processed: {summary['processed']}, Skipped: {summary['skipped']}, Errors: {summary['errors']}")
        return 0

    return 0


# ----------------------------------------------------------------------------
# Native Windows Desktop GUI (Tkinter + Matplotlib + Local CV Library)
# ----------------------------------------------------------------------------
BROWN = "#543329"
CREAM = "#faf7f5"
CARD_BG = "#ffffff"
ACCENT = "#8b4513"
GREEN = "#2e7d32"
AMBER = "#b26a00"
RED = "#c62828"

ROI_PRESETS: Dict[str, Optional[Tuple[float, float, float, float]]] = {
    "Full frame": (0.0, 0.0, 1.0, 1.0),
    "Center 60%": (0.20, 0.20, 0.80, 0.80),
    "Lower center": (0.20, 0.35, 0.80, 0.95),
    "Custom (drawn)": None,
}

CONDITION_OPTIONS = ["With glasses", "Without glasses", "Not applicable"]
MOTIF_OPTIONS = list(config.MOTIF_OPTIONS)
VISIT_OPTIONS = ["Visit 1", "Visit 2", "3-month check-in", "Bench test / practice"]


class InSightEngineApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        val_tag = "" if config.VALIDATION_STATUS == "validated" else " [NOT VALIDATED]"
        self.title(f"InSight Time & Motion Bench — The/Nudge Institute{val_tag}")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1240, max(900, sw - 40)), min(740, max(580, sh - 70))
        self.geometry(f"{w}x{h}+15+10")
        self.minsize(820, 540)
        self.configure(bg=CREAM)

        self._style_ui()
        self.cv_info = cv_library.configure_local_cv_paths(APP_ROOT)
        self.engines = cv_library.get_engines()
        self.engine_status: Dict[str, Tuple[bool, str]] = {eid: (False, "Connecting...") for eid in self.engines}
        self.study_settings = cv_library.load_study_settings()

        self.current_video: Optional[Path] = None
        self.current_duration: float = 60.0
        self.current_dims: Tuple[int, int] = (0, 0)
        self._custom_roi: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        self._preview_photo = None
        self._preview_rgb = None
        self._preview_img_rect: Tuple[int, int, int, int] = (0, 0, 480, 270)
        self._drag_start: Optional[Tuple[int, int]] = None
        self._drag_rect_id = None
        self._chart_canvas = None
        self._last_run_dir: Optional[str] = None
        self._busy = False
        self._closing = False
        self._run_started_at: float = 0.0
        self._cancel_event = threading.Event()
        self._batch_scan_rows: Dict[str, dict] = {}
        self._past_rows_cache: List[dict] = []
        self._param_vars: Dict[str, Dict[str, tk.Variable]] = {}
        self._settings_param_vars: Dict[str, Dict[str, tk.Variable]] = {}

        # Review tab state
        self._rev_session: Optional[dict] = None
        self._rev_minute: int = 1
        self._rev_time_s: float = 0.0
        self._rev_photo = None
        self._rev_rgb = None
        self._rev_cap = None

        self._build_header()
        self._build_tabs()
        self._load_initial_video()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        threading.Thread(target=self._async_connect_cv, daemon=True).start()

    def destroy(self) -> None:
        self._closing = True
        if self._rev_cap is not None:
            try:
                self._rev_cap.release()
            except Exception:
                pass
            self._rev_cap = None
        super().destroy()

    def _safe_after(self, fn) -> None:
        if self._closing:
            return
        try:
            self.after(0, lambda: None if self._closing else fn())
        except (tk.TclError, RuntimeError):
            pass

    def _style_ui(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background=CREAM)
        style.configure("TLabel", background=CREAM, foreground="#2c1d18", font=("Segoe UI", 9))
        style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"), padding=(9, 4))
        style.configure("TNotebook.Tab", font=("Segoe UI", 9, "bold"), padding=(8, 4))
        style.configure("Treeview", rowheight=23, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_header(self) -> None:
        hdr = tk.Frame(self, bg=BROWN, padx=16, pady=10)
        hdr.pack(fill="x")

        left = tk.Frame(hdr, bg=BROWN)
        left.pack(side="left", fill="y")
        tk.Label(
            left,
            text="InSight Time & Motion Bench — Stitch-Pull Study Tool",
            bg=BROWN, fg="white", font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left,
            text="The/Nudge Institute · SIDBI Chikankari Pilot · Thread-Pull Event Detection & Review",
            bg=BROWN, fg="#f2eae7", font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        right = tk.Frame(hdr, bg="#3e241c", padx=10, pady=6)
        right.pack(side="right")
        val_txt = "VALIDATED" if config.VALIDATION_STATUS == "validated" else "NOT VALIDATED"
        val_col = "#a5d6a7" if config.VALIDATION_STATUS == "validated" else "#ffab91"
        tk.Label(right, text=f"Status: {val_txt}", bg="#3e241c", fg=val_col, font=("Segoe UI", 9, "bold")).pack(anchor="e")
        self.badge_lbl = tk.Label(
            right,
            text="Checking analysis engines...",
            bg="#3e241c", fg="#ffe082", font=("Segoe UI", 8, "bold"),
        )
        self.badge_lbl.pack(anchor="e")

    def _build_tabs(self) -> None:
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=10, pady=8)

        self.tab_analyse = ttk.Frame(self.nb)
        self.tab_review = ttk.Frame(self.nb)
        self.tab_batch = ttk.Frame(self.nb)
        self.tab_past = ttk.Frame(self.nb)
        self.tab_validate = ttk.Frame(self.nb)
        self.tab_settings = ttk.Frame(self.nb)
        self.tab_diag = ttk.Frame(self.nb)

        self.nb.add(self.tab_analyse, text=" Intake & Run ")
        self.nb.add(self.tab_review, text=" Review Minutes ")
        self.nb.add(self.tab_batch, text=" Batch ")
        self.nb.add(self.tab_past, text=" Results ")
        self.nb.add(self.tab_validate, text=" Validation ")
        self.nb.add(self.tab_settings, text=" Settings ")
        self.nb.add(self.tab_diag, text=" Setup Check ")

        self._init_tab_analyse()
        self._init_tab_review()
        self._init_tab_batch()
        self._init_tab_past()
        self._init_tab_validate()
        self._init_tab_settings()
        self._init_tab_diag()

        bar_frame = tk.Frame(self, bg=CREAM, padx=14, pady=6)
        bar_frame.pack(fill="x")
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(bar_frame, textvariable=self.status_var).pack(side="left")
        self.cancel_btn = ttk.Button(bar_frame, text="■ Cancel", command=self._request_cancel, state="disabled")
        self.cancel_btn.pack(side="right", padx=(8, 0))
        self._set_busy_style = True
        self.progress = ttk.Progressbar(bar_frame, mode="determinate", length=240)
        self.progress.pack(side="right")

    # ---- RESPONSIVE LAYOUT & PARAMETER HELPERS ----
    def _make_scrollable_frame(self, parent: tk.Misc, bg: str = CREAM) -> Tuple[ttk.Frame, ttk.Frame]:
        """Creates a vertically scrollable container whose inner frame stretches smoothly to container width."""
        outer = ttk.Frame(parent)
        canvas = tk.Canvas(outer, bg=bg, highlightthickness=0, borderwidth=0)
        vbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = ttk.Frame(canvas)
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win_id, width=max(e.width, 200)))

        def _on_wheel(ev):
            if canvas.winfo_exists():
                delta = int(-1 * (ev.delta / 120)) if ev.delta else 0
                if delta:
                    canvas.yview_scroll(delta, "units")

        def _bind_wheel(_e):
            canvas.bind_all("<MouseWheel>", _on_wheel)

        def _unbind_wheel(_e):
            canvas.unbind_all("<MouseWheel>")

        canvas.bind("<Enter>", _bind_wheel)
        canvas.bind("<Leave>", _unbind_wheel)
        return outer, inner

    def _make_scrolled_tree(
        self,
        parent: tk.Misc,
        columns: Tuple[str, ...],
        col_widths: List[int],
        left_cols: Tuple[str, ...] = (),
        height: int = 6,
    ) -> ttk.Treeview:
        """Creates a Treeview with vertical + horizontal scrollbars so columns never clip."""
        box = ttk.Frame(parent)
        box.pack(fill="both", expand=True)
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)

        tree = ttk.Treeview(box, columns=columns, show="headings", height=height)
        for c, w in zip(columns, col_widths, strict=True):
            tree.heading(c, text=c)
            tree.column(c, width=w, minwidth=max(42, min(w, 90)), stretch=False, anchor="w" if c in left_cols else "center")

        vbar = ttk.Scrollbar(box, orient="vertical", command=tree.yview)
        hbar = ttk.Scrollbar(box, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)

        tree.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="ew")
        return tree

    def _bind_dynamic_wrap(self, lbl: tk.Widget, host: tk.Misc, pad: int = 24, min_w: int = 180) -> None:
        host.bind("<Configure>", lambda e: lbl.configure(wraplength=max(min_w, e.width - pad)), add="+")

    def _render_param_controls(
        self,
        parent: tk.Misc,
        engine_id: str,
        store: Dict[str, Dict[str, tk.Variable]],
        overrides: Optional[dict] = None,
        on_change=None,
    ) -> None:
        """Builds adjustable sliders/spinboxes/checkboxes from an engine's Setting metadata."""
        eng = self.engines.get(engine_id)
        if eng is None or not getattr(eng, "settings", None):
            ttk.Label(parent, text="No adjustable parameters.", foreground="#666666").pack(anchor="w")
            return

        defaults = eng.default_settings()
        saved = (self.study_settings.get("engine_defaults") or {}).get(engine_id, {})
        init_vals = {**defaults, **saved, **(overrides or {})}
        eng_vars: Dict[str, tk.Variable] = {}
        store[engine_id] = eng_vars

        grid = ttk.Frame(parent)
        grid.pack(fill="x", expand=True)
        grid.columnconfigure(1, weight=1)

        for r_idx, spec in enumerate(eng.settings):
            val = init_vals.get(spec.key, spec.default)
            if spec.kind == "bool":
                var = tk.BooleanVar(value=bool(val))
                eng_vars[spec.key] = var
                cb = ttk.Checkbutton(grid, text=spec.label, variable=var, command=on_change)
                cb.grid(row=r_idx, column=0, columnspan=3, sticky="w", pady=2)
            elif spec.kind in ("float", "int"):
                ttk.Label(grid, text=f"{spec.label}:", font=("Segoe UI", 9)).grid(row=r_idx, column=0, sticky="w", pady=2, padx=(0, 6))
                if spec.kind == "int":
                    var = tk.IntVar(value=int(round(float(val))))
                    txt_var = tk.StringVar(value=str(int(round(float(val)))))
                else:
                    var = tk.DoubleVar(value=round(float(val), 3))
                    txt_var = tk.StringVar(value=f"{float(val):.2f}")
                eng_vars[spec.key] = var

                lo = float(spec.min if spec.min is not None else 0.0)
                hi = float(spec.max if spec.max is not None else max(float(val) * 2.0, 10.0))
                step = float(spec.step if spec.step is not None else (1.0 if spec.kind == "int" else 0.05))

                def _from_scale(raw_v, k_var=var, t_var=txt_var, kind=spec.kind, st=step):
                    nv = float(raw_v)
                    if st > 0:
                        nv = round(nv / st) * st
                    if kind == "int":
                        k_var.set(int(round(nv)))
                        t_var.set(str(int(round(nv))))
                    else:
                        nv = round(nv, 3)
                        k_var.set(nv)
                        t_var.set(f"{nv:.2f}")
                    if on_change:
                        on_change()

                scale = ttk.Scale(grid, from_=lo, to=hi, value=float(val), command=_from_scale)
                scale.grid(row=r_idx, column=1, sticky="ew", padx=4, pady=2)

                def _from_entry(_e=None, k_var=var, t_var=txt_var, sc=scale, kind=spec.kind, lo_v=lo, hi_v=hi):
                    try:
                        nv = min(hi_v, max(lo_v, float(t_var.get())))
                        if kind == "int":
                            iv = int(round(nv))
                            k_var.set(iv)
                            t_var.set(str(iv))
                            sc.set(iv)
                        else:
                            nv = round(nv, 3)
                            k_var.set(nv)
                            t_var.set(f"{nv:.2f}")
                            sc.set(nv)
                        if on_change:
                            on_change()
                    except ValueError:
                        pass

                sb = ttk.Spinbox(
                    grid, from_=lo, to=hi, increment=step, textvariable=txt_var, width=7, command=_from_entry,
                )
                sb.bind("<Return>", _from_entry)
                sb.bind("<FocusOut>", _from_entry)
                sb.grid(row=r_idx, column=2, sticky="e", padx=(2, 0), pady=2)
                var._scale_widget = scale  # type: ignore[attr-defined]
                var._txt_widget_var = txt_var  # type: ignore[attr-defined]
            elif spec.kind == "choice" and spec.options:
                ttk.Label(grid, text=f"{spec.label}:", font=("Segoe UI", 9)).grid(row=r_idx, column=0, sticky="w", pady=2)
                var = tk.StringVar(value=str(val))
                eng_vars[spec.key] = var
                cb = ttk.Combobox(grid, textvariable=var, values=[str(c) for c in spec.options], state="readonly", width=16)
                cb.grid(row=r_idx, column=1, columnspan=2, sticky="w", padx=4, pady=2)
            else:
                ttk.Label(grid, text=f"{spec.label}:", font=("Segoe UI", 9)).grid(row=r_idx, column=0, sticky="w", pady=2)
                var = tk.StringVar(value=str(val))
                eng_vars[spec.key] = var
                ttk.Entry(grid, textvariable=var, width=18).grid(row=r_idx, column=1, columnspan=2, sticky="ew", padx=4, pady=2)

    def _reset_param_store(self, engine_id: str, store: Dict[str, Dict[str, tk.Variable]]) -> None:
        eng = self.engines.get(engine_id)
        evars = store.get(engine_id, {})
        if eng is None:
            return
        for spec in eng.settings:
            var = evars.get(spec.key)
            if var is None:
                continue
            if spec.kind == "bool":
                var.set(bool(spec.default))
            elif spec.kind == "int":
                iv = int(round(float(spec.default)))
                var.set(iv)
                if hasattr(var, "_scale_widget"):
                    var._scale_widget.set(iv)  # type: ignore[attr-defined]
                    var._txt_widget_var.set(str(iv))  # type: ignore[attr-defined]
            elif spec.kind == "float":
                fv = round(float(spec.default), 3)
                var.set(fv)
                if hasattr(var, "_scale_widget"):
                    var._scale_widget.set(fv)  # type: ignore[attr-defined]
                    var._txt_widget_var.set(f"{fv:.2f}")  # type: ignore[attr-defined]
            else:
                var.set(str(spec.default))

    def _collect_engine_settings(self, store: Optional[Dict[str, Dict[str, tk.Variable]]] = None) -> Dict[str, dict]:
        src = self._param_vars if store is None else store
        out: Dict[str, dict] = {}
        for eid, kv in src.items():
            eng = self.engines.get(eid)
            specs = {s.key: s for s in eng.settings} if eng else {}
            vals: Dict[str, Any] = {}
            for k, var in kv.items():
                try:
                    spec = specs.get(k)
                    if spec and spec.kind == "bool":
                        vals[k] = bool(var.get())
                    elif spec and spec.kind == "int":
                        vals[k] = int(round(float(var.get())))
                    elif spec and spec.kind == "float":
                        vals[k] = float(var.get())
                    else:
                        vals[k] = var.get()
                except Exception:
                    pass
            if vals:
                out[eid] = vals
        return out

    # ---- ERROR & PROGRESS HELPERS ----
    def _show_error(self, title: str, exc_or_msg: BaseException | str, tb_text: str = "") -> None:
        msg = str(exc_or_msg)
        full_tb = tb_text or (traceback.format_exc() if isinstance(exc_or_msg, BaseException) else "")
        APP_LOGGER.error("%s: %s\n%s", title, msg, full_tb)

        dlg = tk.Toplevel(self)
        dlg.title(title)
        dlg.geometry("560x320")
        dlg.transient(self)
        dlg.grab_set()
        dlg.configure(bg=CREAM)

        ttk.Label(dlg, text=title, font=("Segoe UI", 11, "bold"), foreground=RED).pack(anchor="w", padx=12, pady=(10, 4))
        ttk.Label(dlg, text=msg, wraplength=530).pack(anchor="w", padx=12, pady=(0, 8))

        txt = tk.Text(dlg, height=10, font=("Consolas", 9), bg="#ffffff", fg="#2b1e1a")
        txt.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        details = f"{title}: {msg}\n\n{full_tb}".strip()
        txt.insert("1.0", details)
        txt.configure(state="disabled")

        row = ttk.Frame(dlg)
        row.pack(fill="x", padx=12, pady=(0, 10))

        def copy_err():
            self.clipboard_clear()
            self.clipboard_append(details)
            self.status_var.set("Error details copied to clipboard (saved to results/logs/app.log).")

        ttk.Button(row, text="Copy error details", command=copy_err).pack(side="left")
        ttk.Button(row, text="Close", command=dlg.destroy).pack(side="right")

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self._run_started_at = time.time()
            self._cancel_event.clear()
            # Release any open review VideoCapture so working copies are never locked on Windows
            if getattr(self, "_rev_cap", None) is not None:
                try:
                    self._rev_cap.release()
                except Exception:
                    pass
                self._rev_cap = None

        def apply():
            self.cancel_btn.configure(state="normal" if busy else "disabled")
            self._refresh_run_button_state()
        self._safe_after(apply)

    def _request_cancel(self) -> None:
        if self._busy:
            self._cancel_event.set()
            self.status_var.set("Cancelling after current step...")

    def _on_close(self) -> None:
        if self._busy:
            if not messagebox.askyesno(
                "Analysis Running",
                "An analysis job is currently running.\nCancel it and close the window?",
            ):
                return
            self._cancel_event.set()
        self.destroy()

    def _set_status(self, frac: float, msg: str) -> None:
        elapsed = time.time() - self._run_started_at if self._busy and self._run_started_at else 0.0
        eta = _format_eta(elapsed, frac) if self._busy else ""
        full_msg = f"{msg}{eta}"
        self._safe_after(lambda v=frac * 100.0, m=full_msg: (self.progress.configure(value=v), self.status_var.set(m)))

    # ---- TAB 1: INTAKE & STITCH RUN ----
    def _init_tab_analyse(self) -> None:
        panes = ttk.PanedWindow(self.tab_analyse, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=4, pady=4)

        left_host = ttk.Frame(panes, width=420)
        right = ttk.Frame(panes)
        panes.add(left_host, weight=2)
        panes.add(right, weight=4)

        # Action bar pinned cleanly at bottom of left pane so Run is ALWAYS visible
        action_box = tk.Frame(left_host, bg=CREAM)
        action_box.pack(side="bottom", fill="x", padx=6, pady=(4, 4))

        prev_row = ttk.Frame(action_box)
        prev_row.pack(fill="x", pady=(0, 4))
        self.yolo_overlay_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(prev_row, text="YOLOv11 Overlay (if installed)", variable=self.yolo_overlay_var).pack(side="left")
        ttk.Button(prev_row, text="Preview Frame", command=self._update_preview).pack(side="right")

        self.run_btn = tk.Button(
            action_box,
            text="▶  COUNT STITCHES",
            bg=GREEN,
            fg="white",
            activebackground="#1b5e20",
            activeforeground="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            cursor="hand2",
            pady=7,
            command=self._start_clip_analysis,
        )
        self.run_btn.pack(fill="x")

        # Scrollable controls container above Run bar
        left_scroll_outer, left = self._make_scrollable_frame(left_host, bg=CREAM)
        left_scroll_outer.pack(side="top", fill="both", expand=True)

        # 1. Video & Task Window
        src_lf = ttk.LabelFrame(left, text=" 1. Raw Video & Task Window (First Needle -> Final Knot) ", padding=8)
        src_lf.pack(fill="x", padx=4, pady=3)

        vlist = [Path(p).name for p in cv_library.list_local_videos()]
        self.video_combo_var = tk.StringVar()
        row1 = ttk.Frame(src_lf)
        row1.pack(fill="x", pady=2)
        ttk.Label(row1, text="Videos/:").pack(side="left")
        self.video_combo = ttk.Combobox(row1, textvariable=self.video_combo_var, values=vlist, state="readonly", width=18)
        self.video_combo.pack(side="left", padx=4, fill="x", expand=True)
        self.video_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_select_local_video())
        ttk.Button(row1, text="Browse...", command=self._browse_video).pack(side="right")

        self.video_info_var = tk.StringVar(value="No video loaded.")
        vinfo_lbl = ttk.Label(src_lf, textvariable=self.video_info_var, foreground="#555555", wraplength=360)
        vinfo_lbl.pack(anchor="w", fill="x", pady=(3, 4))
        self._bind_dynamic_wrap(vinfo_lbl, src_lf, pad=20)

        row2 = ttk.Frame(src_lf)
        row2.pack(fill="x", pady=2)
        ttk.Label(row2, text="Start (M:SS):").pack(side="left")
        self.start_var = tk.StringVar(value="0:00")
        ttk.Entry(row2, textvariable=self.start_var, width=7).pack(side="left", padx=(3, 8))
        ttk.Label(row2, text="End:").pack(side="left")
        self.end_var = tk.StringVar(value="1:00")
        ttk.Entry(row2, textvariable=self.end_var, width=7).pack(side="left", padx=(3, 6))
        ttk.Button(row2, text="Whole video", command=self._reset_whole_segment).pack(side="right")

        sl_row = ttk.Frame(src_lf)
        sl_row.pack(fill="x", pady=(2, 2))
        self.start_scale_var = tk.DoubleVar(value=0.0)
        self.end_scale_var = tk.DoubleVar(value=60.0)
        self.start_scale = ttk.Scale(sl_row, from_=0.0, to=60.0, variable=self.start_scale_var, command=self._on_start_slider)
        self.start_scale.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.end_scale = ttk.Scale(sl_row, from_=0.0, to=60.0, variable=self.end_scale_var, command=self._on_end_slider)
        self.end_scale.pack(side="left", fill="x", expand=True, padx=(4, 0))

        row3 = ttk.Frame(src_lf)
        row3.pack(fill="x", pady=(3, 0))
        ttk.Label(row3, text="Crop:").pack(side="left")
        self.roi_var = tk.StringVar(value="Full frame")
        self.roi_combo = ttk.Combobox(row3, textvariable=self.roi_var, values=list(ROI_PRESETS.keys()), state="readonly", width=15)
        self.roi_combo.pack(side="left", padx=4)
        self.roi_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_roi_preset_changed())
        ttk.Label(row3, text="Drag on preview to crop", foreground="#666666", font=("Segoe UI", 8)).pack(side="right")

        # 2. Log-Sheet Intake & Session Details
        meta_lf = ttk.LabelFrame(left, text=" 2. Log-Sheet Details (Required) ", padding=8)
        meta_lf.pack(fill="x", padx=4, pady=3)
        self.aid_var = tk.StringVar()
        self.cond_var = tk.StringVar(value="")
        self.motif_var = tk.StringVar(value=MOTIF_OPTIONS[0])
        self.visit_var = tk.StringVar(value="")
        self.enum_var = tk.StringVar(value="ENUM1")
        self.use_intake_copy_var = tk.BooleanVar(value=True)
        self.meta_hint_var = tk.StringVar(value="Confirm Condition, Motif & Visit to enable Run.")

        mgrid = ttk.Frame(meta_lf)
        mgrid.pack(fill="x")
        mgrid.columnconfigure(1, weight=1)
        mgrid.columnconfigure(3, weight=1)
        ttk.Label(mgrid, text="Artisan / Code:").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(mgrid, textvariable=self.aid_var, width=12).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Label(mgrid, text="Condition*:").grid(row=0, column=2, sticky="w", padx=(6, 0))
        ttk.Combobox(mgrid, textvariable=self.cond_var, values=CONDITION_OPTIONS, state="readonly", width=13).grid(row=0, column=3, sticky="ew", padx=4)

        ttk.Label(mgrid, text="Motif*:").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Combobox(mgrid, textvariable=self.motif_var, values=MOTIF_OPTIONS, state="readonly", width=11).grid(row=1, column=1, sticky="ew", padx=4)
        ttk.Label(mgrid, text="Visit*:").grid(row=1, column=2, sticky="w", padx=(6, 0))
        ttk.Combobox(mgrid, textvariable=self.visit_var, values=VISIT_OPTIONS, state="readonly", width=13).grid(row=1, column=3, sticky="ew", padx=4)

        ttk.Label(mgrid, text="Enumerator:").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(mgrid, textvariable=self.enum_var, width=11).grid(row=2, column=1, sticky="ew", padx=4)
        ttk.Checkbutton(
            mgrid,
            text="Assign study code (A01…) & 480px working copy",
            variable=self.use_intake_copy_var,
        ).grid(row=3, column=0, columnspan=4, sticky="w", pady=(3, 0))

        for var in (self.cond_var, self.motif_var, self.visit_var):
            var.trace_add("write", lambda *_: self._refresh_run_button_state())

        self.meta_hint_lbl = ttk.Label(meta_lf, textvariable=self.meta_hint_var, font=("Segoe UI", 8, "bold"), foreground=AMBER, wraplength=360)
        self.meta_hint_lbl.pack(anchor="w", fill="x", pady=(4, 0))
        self._bind_dynamic_wrap(self.meta_hint_lbl, meta_lf, pad=20)

        # 3. Study Method, Adjustable Parameters & Second-Opinion Engines
        eng_lf = ttk.LabelFrame(left, text=" 3. Analysis Method & Parameters ", padding=8)
        eng_lf.pack(fill="x", padx=4, pady=3)
        self.study_eng_lbl_var = tk.StringVar()
        study_lbl = ttk.Label(eng_lf, textvariable=self.study_eng_lbl_var, font=("Segoe UI", 9, "bold"), wraplength=360)
        study_lbl.pack(anchor="w", fill="x")
        self._bind_dynamic_wrap(study_lbl, eng_lf, pad=20)

        self.show_params_var = tk.BooleanVar(value=True)
        param_hdr = ttk.Frame(eng_lf)
        param_hdr.pack(fill="x", pady=(4, 2))
        ttk.Checkbutton(
            param_hdr,
            text="⚙ Adjust Stitch-Pull Parameters",
            variable=self.show_params_var,
            command=self._toggle_stitch_params,
        ).pack(side="left")
        ttk.Button(param_hdr, text="Reset", command=lambda: self._reset_param_store("stitch_pull", self._param_vars)).pack(side="right")

        self.stitch_params_frame = ttk.Frame(eng_lf, padding=(2, 2, 2, 4))
        self._render_param_controls(self.stitch_params_frame, "stitch_pull", self._param_vars)
        self.stitch_params_frame.pack(fill="x")

        self.adv_engines_var = tk.BooleanVar(value=False)
        self._adv_toggle_cb = ttk.Checkbutton(
            eng_lf,
            text="Advanced: include second-opinion engines",
            variable=self.adv_engines_var,
            command=self._toggle_advanced_engines,
        )
        self._adv_toggle_cb.pack(anchor="w", pady=(4, 2))

        self.adv_eng_frame = ttk.Frame(eng_lf)
        self.adv_eng_frame.columnconfigure(0, weight=1)
        self.adv_eng_frame.columnconfigure(1, weight=1)
        self.engine_vars: Dict[str, tk.BooleanVar] = {}
        self.engine_checks: Dict[str, ttk.Checkbutton] = {}
        for idx, (eid, eng) in enumerate(self.engines.items()):
            var = tk.BooleanVar(value=False)
            self.engine_vars[eid] = var
            cb = ttk.Checkbutton(self.adv_eng_frame, text=f"{eng.label} [Connecting...]", variable=var, state="disabled")
            cb.grid(row=idx // 2, column=idx % 2, sticky="w", padx=3, pady=2)
            self.engine_checks[eid] = cb
        self._sync_study_engine_display()

        # Right panel: Resizable Vertical Panes (Top Preview/Result | Engine Table | Cumulative Chart)
        right_vpanes = ttk.PanedWindow(right, orient="vertical")
        right_vpanes.pack(fill="both", expand=True, padx=2, pady=2)

        right_top_panes = ttk.PanedWindow(right_vpanes, orient="horizontal")
        res_lf = ttk.LabelFrame(right_vpanes, text=" Engine Results (Saved to results/master_results.csv) ", padding=4)
        self.chart_lf = ttk.LabelFrame(right_vpanes, text=" Stitch Cumulative Timeline ", padding=4)

        right_vpanes.add(right_top_panes, weight=3)
        right_vpanes.add(res_lf, weight=2)
        right_vpanes.add(self.chart_lf, weight=3)

        prev_lf = ttk.LabelFrame(right_top_panes, text=" Preview (Drag mouse to draw crop) ", padding=4)
        self.uni_lf = ttk.LabelFrame(right_top_panes, text=" Stitch Count Result ", padding=8)
        right_top_panes.add(prev_lf, weight=3)
        right_top_panes.add(self.uni_lf, weight=2)

        self.preview_canvas = tk.Canvas(prev_lf, width=420, height=240, bg="#221916", highlightthickness=0, cursor="crosshair")
        self.preview_canvas.pack(fill="both", expand=True)
        self.preview_canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.preview_canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.preview_canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.preview_canvas.bind("<Configure>", lambda _e: self._redraw_preview_image())

        # Result card with pinned buttons + dynamic wrapping
        res_btns = ttk.Frame(self.uni_lf)
        res_btns.pack(side="bottom", fill="x", pady=(6, 0))
        self.open_run_btn = ttk.Button(res_btns, text="📂 Open Run Folder", command=self._open_last_run_dir, state="disabled")
        self.open_run_btn.pack(side="left", padx=(0, 4))
        self.jump_rev_btn = ttk.Button(res_btns, text="🔍 Review Flagged", command=self._jump_to_review, state="disabled")
        self.jump_rev_btn.pack(side="right")

        self.unified_count_var = tk.StringVar(value="-- stitches")
        self.unified_stitch_var = tk.StringVar(value="")
        self.unified_sub_var = tk.StringVar(value="Run analysis to detect thread-pull stitches, pauses, and flagged minutes.")
        self.quality_badge_var = tk.StringVar(value="● Waiting for run")
        self.quality_reasons_var = tk.StringVar(value="")

        ttk.Label(self.uni_lf, textvariable=self.unified_count_var, font=("Segoe UI", 16, "bold"), foreground=GREEN).pack(anchor="w", pady=(2, 2))
        st_lbl = ttk.Label(self.uni_lf, textvariable=self.unified_stitch_var, font=("Segoe UI", 9, "bold"), foreground=BROWN, wraplength=240)
        st_lbl.pack(anchor="w", fill="x")
        sub_lbl = ttk.Label(self.uni_lf, textvariable=self.unified_sub_var, font=("Segoe UI", 9), wraplength=240)
        sub_lbl.pack(anchor="w", fill="x", pady=(2, 6))
        self.quality_lbl = tk.Label(
            self.uni_lf, textvariable=self.quality_badge_var, bg=CREAM, fg="#555555",
            font=("Segoe UI", 9, "bold"), padx=8, pady=3, anchor="w",
        )
        self.quality_lbl.pack(fill="x", pady=(0, 3))
        q_lbl = ttk.Label(self.uni_lf, textvariable=self.quality_reasons_var, font=("Segoe UI", 8), foreground="#444444", wraplength=240)
        q_lbl.pack(anchor="w", fill="x")
        for _w_lbl in (st_lbl, sub_lbl, q_lbl):
            self._bind_dynamic_wrap(_w_lbl, self.uni_lf, pad=22)

        cols = ("Engine", "Status", "Stitches / Cycles", "Active Pace /min", "Active %", "Median Gap (s)", "Pauses", "Time (s)")
        self.res_tree = self._make_scrolled_tree(
            res_lf, cols, [210, 75, 100, 100, 70, 95, 60, 65], left_cols=("Engine",), height=4,
        )

    # ---- TAB 2: REVIEW FLAGGED MINUTES (PHASE 3) ----
    def _init_tab_review(self) -> None:
        top = ttk.LabelFrame(self.tab_review, text=" Blinded Minute Review (Code Name Only — Condition Hidden) ", padding=8)
        top.pack(fill="x", padx=8, pady=4)

        self.rev_run_var = tk.StringVar()
        self.reviewer_code_var = tk.StringVar(value="REV1")
        self.rev_show_all_var = tk.BooleanVar(value=False)

        r1 = ttk.Frame(top)
        r1.pack(fill="x", pady=(0, 3))
        ttk.Label(r1, text="Run Folder:").pack(side="left")
        self.rev_run_combo = ttk.Combobox(r1, textvariable=self.rev_run_var, values=[], state="readonly", width=36)
        self.rev_run_combo.pack(side="left", padx=6, fill="x", expand=True)
        self.rev_run_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_review_run())
        ttk.Button(r1, text="🔄 Refresh Runs", command=self._refresh_review_runs).pack(side="right", padx=2)

        r2 = ttk.Frame(top)
        r2.pack(fill="x", pady=(0, 2))
        ttk.Label(r2, text="Reviewer:").pack(side="left")
        ttk.Entry(r2, textvariable=self.reviewer_code_var, width=10).pack(side="left", padx=(4, 12))
        ttk.Checkbutton(r2, text="Show all minutes", variable=self.rev_show_all_var, command=self._populate_review_minutes).pack(side="left")
        self.rev_header_var = tk.StringVar(value="Select a stitch run above to review flagged minutes.")
        rev_hdr_lbl = ttk.Label(top, textvariable=self.rev_header_var, font=("Segoe UI", 9, "bold"), foreground=BROWN, wraplength=760)
        rev_hdr_lbl.pack(anchor="w", fill="x")
        self._bind_dynamic_wrap(rev_hdr_lbl, top, pad=20)

        panes = ttk.PanedWindow(self.tab_review, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=8, pady=4)

        left = ttk.Frame(panes, width=420)
        right = ttk.Frame(panes)
        panes.add(left, weight=2)
        panes.add(right, weight=3)

        mcols = ("Min", "Stitches", "Ring %", "Hand %", "Score", "Flagged", "Reason", "Done")
        self.rev_min_tree = self._make_scrolled_tree(
            left, mcols, [45, 62, 60, 60, 55, 62, 220, 55], left_cols=("Reason",), height=14,
        )
        self.rev_min_tree.bind("<<TreeviewSelect>>", lambda _e: self._on_select_review_minute())

        # Right: Resizable vertical split between Video Scrubber and Timeline + Review Controls
        right_vp = ttk.PanedWindow(right, orient="vertical")
        right_vp.pack(fill="both", expand=True)

        vid_box = ttk.Frame(right_vp)
        ctrl_box = ttk.Frame(right_vp, padding=(0, 4, 0, 0))
        right_vp.add(vid_box, weight=4)
        right_vp.add(ctrl_box, weight=1)

        self.rev_video_canvas = tk.Canvas(vid_box, width=420, height=240, bg="#1d1614", highlightthickness=0)
        self.rev_video_canvas.pack(fill="both", expand=True)
        self.rev_video_canvas.bind("<Configure>", lambda _e: self._redraw_review_image())

        self.rev_timeline_canvas = tk.Canvas(ctrl_box, height=58, bg="#ffffff", highlightthickness=1, highlightbackground="#cccccc")
        self.rev_timeline_canvas.pack(fill="x", pady=(0, 4))
        self.rev_timeline_canvas.bind("<Button-1>", self._on_review_timeline_click)
        self.rev_timeline_canvas.bind("<Configure>", lambda _e: self._draw_review_timeline())

        sc_row = ttk.Frame(ctrl_box)
        sc_row.pack(fill="x", pady=(0, 4))
        self.rev_time_lbl = tk.StringVar(value="Time: 0.0s")
        ttk.Label(sc_row, textvariable=self.rev_time_lbl, width=14).pack(side="left")
        self.rev_scrub_var = tk.DoubleVar(value=0.0)
        self.rev_scrub = ttk.Scale(sc_row, from_=0.0, to=60.0, variable=self.rev_scrub_var, command=self._on_review_scrub)
        self.rev_scrub.pack(side="left", fill="x", expand=True, padx=6)

        btn_row = ttk.Frame(ctrl_box)
        btn_row.pack(fill="x")
        ttk.Button(btn_row, text="➕ Add Stitch (A)", command=lambda: self._review_action("add_event")).pack(side="left", padx=2)
        ttk.Button(btn_row, text="🗑 Delete Nearest (D)", command=lambda: self._review_action("delete_event")).pack(side="left", padx=2)
        ttk.Button(btn_row, text="🚫 Mark Unusable (U)", command=lambda: self._review_action("mark_unusable")).pack(side="left", padx=2)
        ttk.Button(btn_row, text="⏭ Next Flagged (N)", style="Accent.TButton", command=self._review_next_flagged).pack(side="right", padx=2)

        for key_seq, fn in [
            ("<a>", lambda _e: self._review_action("add_event")),
            ("<d>", lambda _e: self._review_action("delete_event")),
            ("<u>", lambda _e: self._review_action("mark_unusable")),
            ("<n>", lambda _e: self._review_next_flagged()),
        ]:
            self.tab_review.bind(key_seq, fn)
            self.rev_min_tree.bind(key_seq, fn)

        self._refresh_review_runs()

    # ---- TAB 3: BATCH PROCESSING ----
    def _init_tab_batch(self) -> None:
        top = ttk.LabelFrame(self.tab_batch, text=" Batch Field Folder Analysis ", padding=8)
        top.pack(fill="x", padx=8, pady=4)

        self.batch_dir_var = tk.StringVar(value=str(config.VIDEO_DIR))
        r1 = ttk.Frame(top)
        r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="Folder:").pack(side="left")
        ttk.Entry(r1, textvariable=self.batch_dir_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(r1, text="Browse...", command=self._browse_batch_dir).pack(side="left", padx=2)
        ttk.Button(r1, text="🔍 Scan Folder", command=self._scan_batch_folder).pack(side="left", padx=2)

        self.batch_skip_var = tk.BooleanVar(value=True)
        r2 = ttk.Frame(top)
        r2.pack(fill="x", pady=2)
        ttk.Checkbutton(r2, text="Skip videos already analysed with identical segment & settings", variable=self.batch_skip_var).pack(side="left")
        ttk.Button(r2, text="▶ Start Batch Run", style="Accent.TButton", command=self._start_batch).pack(side="right")

        batch_vp = ttk.PanedWindow(self.tab_batch, orient="vertical")
        batch_vp.pack(fill="both", expand=True, padx=8, pady=4)

        pre_lf = ttk.LabelFrame(batch_vp, text=" Pre-Run Session Metadata (Double-click a row to edit) ", padding=6)
        log_lf = ttk.LabelFrame(batch_vp, text=" Batch Progress & Results ", padding=6)
        batch_vp.add(pre_lf, weight=1)
        batch_vp.add(log_lf, weight=1)

        pcols = ("Video", "Status", "Code / ID", "Visit", "Condition", "Motif")
        self.batch_pre_tree = self._make_scrolled_tree(
            pre_lf, pcols, [260, 125, 160, 125, 125, 70], left_cols=("Video", "Code / ID"), height=6,
        )
        self.batch_pre_tree.bind("<Double-1>", self._edit_batch_row_meta)

        cols = ("Video", "Status", "Counts")
        self.batch_tree = self._make_scrolled_tree(
            log_lf, cols, [280, 180, 520], left_cols=("Video", "Status", "Counts"), height=6,
        )

    # ---- TAB 4: PAST RESULTS ----
    def _init_tab_past(self) -> None:
        top = ttk.LabelFrame(self.tab_past, text=" Saved Runs (results/master_results.csv) ", padding=8)
        top.pack(fill="x", padx=8, pady=4)

        self.past_search_var = tk.StringVar(value="")
        self.past_cond_var = tk.StringVar(value="All")

        r1 = ttk.Frame(top)
        r1.pack(fill="x", pady=(0, 3))
        ttk.Label(r1, text="Filter (Code / Video):").pack(side="left")
        ttk.Entry(r1, textvariable=self.past_search_var, width=22).pack(side="left", padx=6, fill="x", expand=True)
        self.past_search_var.trace_add("write", lambda *_: self._filter_past_table())
        ttk.Label(r1, text="Condition:").pack(side="left", padx=(8, 4))
        cb = ttk.Combobox(r1, textvariable=self.past_cond_var, values=["All"] + CONDITION_OPTIONS, state="readonly", width=16)
        cb.pack(side="left", padx=2)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._filter_past_table())

        r2 = ttk.Frame(top)
        r2.pack(fill="x")
        ttk.Button(r2, text="🔄 Refresh", command=self._refresh_past_results).pack(side="left", padx=2)
        ttk.Button(r2, text="📂 Open Selected Run", command=self._open_selected_past_run).pack(side="left", padx=2)
        ttk.Button(r2, text="📂 Open Results Folder", command=self._open_results_folder).pack(side="left", padx=2)
        ttk.Button(r2, text="📊 Open Copy in Excel", command=self._export_past_copy).pack(side="right", padx=2)

        tbl_lf = ttk.Frame(self.tab_past, padding=(8, 0, 8, 6))
        tbl_lf.pack(fill="both", expand=True)
        cols = ("Timestamp", "Code", "Condition", "Visit", "Motif", "Video", "Stitches", "Active Pace", "Pauses", "Validation", "Warnings")
        self.past_tree = self._make_scrolled_tree(
            tbl_lf,
            cols,
            [130, 75, 100, 95, 55, 180, 70, 85, 60, 100, 260],
            left_cols=("Timestamp", "Video", "Warnings"),
            height=12,
        )
        self._refresh_past_results()

    # ---- TAB 5: VALIDATION & REPORTS (PHASE 5) ----
    def _init_tab_validate(self) -> None:
        top = ttk.LabelFrame(self.tab_validate, text=" Validation & Hash-Verified Reporting ", padding=8)
        top.pack(fill="x", padx=8, pady=4)

        b1 = ttk.Frame(top)
        b1.pack(fill="x", pady=2)
        ttk.Button(b1, text="📄 Save Manual Counts CSV Template", command=self._save_validation_template).pack(side="left", padx=2)
        ttk.Button(b1, text="🎲 Draw 64 Random 1-Min Segments", command=self._draw_validation_segments).pack(side="left", padx=2)

        b2 = ttk.Frame(top)
        b2.pack(fill="x", pady=2)
        ttk.Button(b2, text="📂 Validate Manual Counts CSV...", style="Accent.TButton", command=self._start_validation_csv).pack(side="left", padx=2)
        ttk.Button(b2, text="📑 Rebuild Study Report (Verify Hashes)", command=self._rebuild_study_report_ui).pack(side="right", padx=2)

        self.val_info_var = tk.StringVar(
            value="A7 Targets: Stitch Recall >= 97% | Precision >= 97% | Median Timing <= 0.3s | ICC(2,1) >= 0.90 | Flagged <= 15%"
        )
        val_lbl = ttk.Label(top, textvariable=self.val_info_var, foreground=BROWN, font=("Segoe UI", 9, "bold"), wraplength=760)
        val_lbl.pack(anchor="w", fill="x", pady=(4, 0))
        self._bind_dynamic_wrap(val_lbl, top, pad=20)

        val_vp = ttk.PanedWindow(self.tab_validate, orient="vertical")
        val_vp.pack(fill="both", expand=True, padx=8, pady=4)

        val_lf = ttk.LabelFrame(val_vp, text=" Validation Agreement Summary ", padding=6)
        rep_lf = ttk.LabelFrame(val_vp, text=" Report & Audit Output ", padding=6)
        val_vp.add(val_lf, weight=1)
        val_vp.add(rep_lf, weight=1)

        vcols = ("Engine", "Clips", "Verdict", "Norm. Error %", "ICC(2,1)", "Bias", "Details")
        self.val_tree = self._make_scrolled_tree(
            val_lf, vcols, [210, 60, 140, 95, 80, 75, 420], left_cols=("Engine", "Details"), height=6,
        )

        rep_lf.rowconfigure(0, weight=1)
        rep_lf.columnconfigure(0, weight=1)
        self.rep_text = tk.Text(rep_lf, height=8, font=("Consolas", 9), bg="#ffffff", fg="#2b1e1a", wrap="none")
        rep_v = ttk.Scrollbar(rep_lf, orient="vertical", command=self.rep_text.yview)
        rep_h = ttk.Scrollbar(rep_lf, orient="horizontal", command=self.rep_text.xview)
        self.rep_text.configure(yscrollcommand=rep_v.set, xscrollcommand=rep_h.set)
        self.rep_text.grid(row=0, column=0, sticky="nsew")
        rep_v.grid(row=0, column=1, sticky="ns")
        rep_h.grid(row=1, column=0, sticky="ew")

    # ---- TAB 6: STUDY SETTINGS ----
    def _init_tab_settings(self) -> None:
        outer, inner = self._make_scrollable_frame(self.tab_settings, bg=CREAM)
        outer.pack(fill="both", expand=True)

        box = ttk.LabelFrame(inner, text=" Pre-Registered Study Settings (Saved with every manifest & result) ", padding=12)
        box.pack(fill="x", padx=12, pady=8)

        self.set_engine_var = tk.StringVar(value=str(self.study_settings.get("study_engine", "stitch_pull")))
        self.set_ratio_var = tk.StringVar(value=str(self.study_settings.get("movements_per_stitch", 1.0)))
        self.set_ratio_val_var = tk.BooleanVar(value=bool(self.study_settings.get("ratio_validated", False)))
        self.set_pause_var = tk.StringVar(value=str(self.study_settings.get("min_pause_sec", 4.0)))
        self.set_trim_var = tk.StringVar(value=str(self.study_settings.get("trim_sec", 5.0)))
        self.set_ver_var = tk.StringVar(value=str(self.study_settings.get("version", "3.0-stitch")))

        g = ttk.Frame(box)
        g.pack(fill="x")
        g.columnconfigure(1, weight=1)
        ttk.Label(g, text="Pinned Study Engine ID:").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Combobox(g, textvariable=self.set_engine_var, values=list(self.engines.keys()), state="readonly", width=24).grid(row=0, column=1, sticky="w", padx=8)

        ttk.Label(g, text="Pause Floor (s, with >3x median rule):").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(g, textvariable=self.set_pause_var, width=12).grid(row=1, column=1, sticky="w", padx=8)

        ttk.Label(g, text="Task-End Trim (s each end):").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(g, textvariable=self.set_trim_var, width=12).grid(row=2, column=1, sticky="w", padx=8)

        ttk.Label(g, text="Study Settings Version:").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Entry(g, textvariable=self.set_ver_var, width=12).grid(row=3, column=1, sticky="w", padx=8)

        pbox = ttk.LabelFrame(inner, text=" Default Stitch-Pull Detection Parameters (Persisted Across Restarts) ", padding=12)
        pbox.pack(fill="x", padx=12, pady=(0, 8))
        self._render_param_controls(pbox, "stitch_pull", self._settings_param_vars)

        btn_row = ttk.Frame(inner)
        btn_row.pack(fill="x", padx=12, pady=(0, 10))
        ttk.Button(btn_row, text="💾 Save Study Settings & Defaults", style="Accent.TButton", command=self._save_study_settings_ui).pack(side="left")
        ttk.Button(btn_row, text="↺ Reset Stitch-Pull Defaults", command=lambda: self._reset_param_store("stitch_pull", self._settings_param_vars)).pack(side="left", padx=8)

    # ---- TAB 7: SETUP CHECK ----
    def _init_tab_diag(self) -> None:
        box = ttk.LabelFrame(self.tab_diag, text=" Engine & Environment Setup Check (PyTorch Optional) ", padding=10)
        box.pack(fill="both", expand=True, padx=8, pady=6)

        btn_row = ttk.Frame(box)
        btn_row.pack(side="bottom", fill="x", pady=(6, 0))
        ttk.Button(btn_row, text="🔄 Re-check Engines", command=self._refresh_diagnostics).pack(side="left")
        ttk.Button(btn_row, text="🧪 Run Smoke Self-Test", style="Accent.TButton", command=self._run_self_test).pack(side="right")

        self.diag_summary_var = tk.StringVar(value="")
        diag_lbl = ttk.Label(box, textvariable=self.diag_summary_var, font=("Consolas", 9), foreground="#444444", wraplength=760)
        diag_lbl.pack(side="bottom", anchor="w", fill="x", pady=(6, 0))
        self._bind_dynamic_wrap(diag_lbl, box, pad=20)

        cols = ("Engine", "Status", "Details", "What to do if unavailable")
        self.diag_tree = self._make_scrolled_tree(
            box, cols, [220, 95, 360, 380], left_cols=("Engine", "Details", "What to do if unavailable"), height=8,
        )

    # ---- EVENT HANDLERS ----
    def _async_connect_cv(self) -> None:
        info = cv_library.connect(APP_ROOT, verify_imports=True)
        status = cv_library.get_engine_status()

        def apply_connected():
            self.cv_info = info
            self.engine_status = status
            vers = info.get("versions", {})
            ready_cnt = sum(1 for ok, _ in status.values() if ok)
            self.badge_lbl.configure(
                text=f"Engines ready: {ready_cnt}/{len(status)}  |  OpenCV {vers.get('cv2', '?')}",
                fg="#a5d6a7" if ready_cnt > 0 else "#ffcc80",
            )
            pinned = str(self.study_settings.get("study_engine", "stitch_pull"))
            for eid, cb in self.engine_checks.items():
                ok, _ = status.get(eid, (False, "Unavailable"))
                lbl = self.engines[eid].label
                if ok:
                    cb.configure(text=lbl, state="normal")
                    self.engine_vars[eid].set(eid == pinned)
                else:
                    self.engine_vars[eid].set(False)
                    cb.configure(text=f"{lbl} [Optional / Unavailable]", state="disabled")
            self._sync_study_engine_display()
            self._refresh_diagnostics()

        self._safe_after(apply_connected)

    def _sync_study_engine_display(self) -> None:
        eid = str(self.study_settings.get("study_engine", "stitch_pull"))
        eng = self.engines.get(eid)
        lbl = eng.label if eng else eid
        self.study_eng_lbl_var.set(f"Pinned Study Engine: {lbl} (v{self.study_settings.get('version', '3.0-stitch')})")

    def _toggle_stitch_params(self) -> None:
        if self.show_params_var.get():
            self.stitch_params_frame.pack(fill="x", before=self._adv_toggle_cb)
        else:
            self.stitch_params_frame.pack_forget()

    def _toggle_advanced_engines(self) -> None:
        if self.adv_engines_var.get():
            self.adv_eng_frame.pack(fill="x", pady=(4, 0))
        else:
            self.adv_eng_frame.pack_forget()
            pinned = str(self.study_settings.get("study_engine", "stitch_pull"))
            for eid, var in self.engine_vars.items():
                ok, _ = self.engine_status.get(eid, (False, ""))
                var.set(ok and eid == pinned)

    def _save_study_settings_ui(self) -> None:
        try:
            pause_s = float(self.set_pause_var.get())
            trim_s = float(self.set_trim_var.get())
            if pause_s < 0.5 or trim_s < 0.0:
                raise ValueError("Pause floor must be >= 0.5s and trim >= 0s.")
            eng_defs = self._collect_engine_settings(self._settings_param_vars)
            updated = cv_library.save_study_settings({
                "study_engine": self.set_engine_var.get(),
                "min_pause_sec": pause_s,
                "trim_sec": trim_s,
                "version": self.set_ver_var.get().strip() or "3.0-stitch",
                "engine_defaults": eng_defs,
            })
            self.study_settings = updated
            # Sync updated study defaults into the Tab 1 parameter controls too
            sp_defs = eng_defs.get("stitch_pull", {})
            for k, val in sp_defs.items():
                v = self._param_vars.get("stitch_pull", {}).get(k)
                if v is not None:
                    v.set(val)
                    if hasattr(v, "_scale_widget"):
                        v._scale_widget.set(float(val))  # type: ignore[attr-defined]
                        v._txt_widget_var.set(f"{float(val):.2f}" if isinstance(v, tk.DoubleVar) else str(int(val)))  # type: ignore[attr-defined]
            self._sync_study_engine_display()
            messagebox.showinfo("Study Settings Saved", f"Study engine: {updated['study_engine']} (v{updated['version']})")
        except Exception as exc:
            self._show_error("Invalid Study Settings", exc)

    def _refresh_run_button_state(self) -> None:
        ready_meta = bool(self.cond_var.get().strip() and self.motif_var.get().strip() and self.visit_var.get().strip())
        if ready_meta:
            self.meta_hint_var.set("Log-sheet details confirmed.")
            self.meta_hint_lbl.configure(foreground=GREEN)
        else:
            self.meta_hint_var.set("Confirm Condition, Motif & Visit above to enable Run.")
            self.meta_hint_lbl.configure(foreground=AMBER)
        can_run = bool(self.current_video and ready_meta and not self._busy)
        self.run_btn.configure(state="normal" if can_run else "disabled", bg=GREEN if can_run else "#9e9e9e")

    def _load_initial_video(self) -> None:
        vlist = list(self.video_combo["values"])
        if vlist:
            self.video_combo.current(0)
            self._on_select_local_video()

    def _on_select_local_video(self) -> None:
        name = self.video_combo_var.get()
        if not name:
            return
        for p in cv_library.list_local_videos():
            if Path(p).name == name:
                self._load_video_file(Path(p))
                break

    def _browse_video(self) -> None:
        p = filedialog.askopenfilename(
            title="Select Raw Video",
            initialdir=str(config.VIDEO_DIR),
            filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.m4v"), ("All files", "*.*")],
        )
        if p:
            self._load_video_file(Path(p))

    def _camera_key(self) -> str:
        if not self.current_video:
            return ""
        return f"{self.current_video.parent.name}|{self.current_dims[0]}x{self.current_dims[1]}"

    def _load_video_file(self, path: Path) -> None:
        self.current_video = path
        self.aid_var.set("")
        self.cond_var.set("")
        self.motif_var.set(MOTIF_OPTIONS[0])
        self.visit_var.set("")
        try:
            info = cv_library.probe_video(path)
            self.current_duration = float(info.duration_sec)
            self.current_dims = (int(info.width), int(info.height))

            self.start_scale.configure(from_=0.0, to=max(1.0, self.current_duration))
            self.end_scale.configure(from_=0.0, to=max(1.0, self.current_duration))
            self._reset_whole_segment(update_prev=False)

            meta = cv_library.parse_video_metadata(path)
            if meta.get("artisan_id"):
                self.aid_var.set(meta["artisan_id"])
            if meta.get("condition"):
                self.cond_var.set(meta["condition"])
            self.motif_var.set(MOTIF_OPTIONS[0] if len(MOTIF_OPTIONS) == 1 else (meta.get("motif") or MOTIF_OPTIONS[0]))
            if meta.get("visit"):
                self.visit_var.set(meta["visit"])

            saved_crop = cv_library.get_camera_crop(self._camera_key())
            if saved_crop and saved_crop != (0.0, 0.0, 1.0, 1.0):
                self._custom_roi = saved_crop
                self.roi_var.set("Custom (drawn)")
            else:
                self._custom_roi = (0.0, 0.0, 1.0, 1.0)
                self.roi_var.set("Full frame")

            vfr = " [VFR]" if info.variable_frame_rate else ""
            self.video_info_var.set(
                f"{path.name}  |  {format_time_mmss(info.duration_sec)} ({info.duration_sec:.1f}s)  |  {info.width}x{info.height} @ {info.fps:.1f} fps{vfr}"
            )
            self._refresh_run_button_state()
            self._update_preview()
        except Exception as exc:
            self.video_info_var.set(f"Error probing video: {exc}")
            self._refresh_run_button_state()
            self._show_error("Could Not Open Video", exc, traceback.format_exc())

    def _reset_whole_segment(self, update_prev: bool = True) -> None:
        self.start_var.set("0:00")
        self.end_var.set(format_time_mmss(self.current_duration))
        self.start_scale_var.set(0.0)
        self.end_scale_var.set(self.current_duration)
        if update_prev:
            self._update_preview()

    def _on_start_slider(self, val: str) -> None:
        v = min(float(val), max(0.0, self.end_scale_var.get() - 1.0))
        self.start_var.set(format_time_mmss(v))

    def _on_end_slider(self, val: str) -> None:
        v = max(float(val), min(self.current_duration, self.start_scale_var.get() + 1.0))
        self.end_var.set(format_time_mmss(v))

    def _active_roi_bounds(self) -> Tuple[float, float, float, float]:
        preset = ROI_PRESETS.get(self.roi_var.get())
        return preset if preset is not None else self._custom_roi

    def _on_roi_preset_changed(self) -> None:
        preset = ROI_PRESETS.get(self.roi_var.get())
        if preset is not None:
            self._custom_roi = preset
            cv_library.remember_camera_crop(self._camera_key(), preset)
        self._update_preview()

    def _on_canvas_press(self, event) -> None:
        if not self.current_video:
            return
        self._drag_start = (event.x, event.y)
        if self._drag_rect_id is not None:
            self.preview_canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None

    def _on_canvas_drag(self, event) -> None:
        if not self._drag_start:
            return
        if self._drag_rect_id is not None:
            self.preview_canvas.delete(self._drag_rect_id)
        x0, y0 = self._drag_start
        self._drag_rect_id = self.preview_canvas.create_rectangle(x0, y0, event.x, event.y, outline="#ffd54f", width=2, dash=(4, 2))

    def _on_canvas_release(self, event) -> None:
        if not self._drag_start:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.x, event.y
        self._drag_start = None
        if abs(x1 - x0) < 12 or abs(y1 - y0) < 12:
            return
        ix, iy, iw, ih = self._preview_img_rect
        if iw <= 0 or ih <= 0:
            return
        left = max(0.0, min(1.0, (min(x0, x1) - ix) / iw))
        right = max(0.0, min(1.0, (max(x0, x1) - ix) / iw))
        top = max(0.0, min(1.0, (min(y0, y1) - iy) / ih))
        bottom = max(0.0, min(1.0, (max(y0, y1) - iy) / ih))
        if (right - left) < 0.05 or (bottom - top) < 0.05:
            return
        self._custom_roi = (round(left, 3), round(top, 3), round(right, 3), round(bottom, 3))
        self.roi_var.set("Custom (drawn)")
        cv_library.remember_camera_crop(self._camera_key(), self._custom_roi)
        self._update_preview()

    def _redraw_preview_image(self) -> None:
        if self._preview_rgb is None:
            return
        try:
            from PIL import Image, ImageTk
            cw = max(180, self.preview_canvas.winfo_width() or 420)
            ch = max(140, self.preview_canvas.winfo_height() or 240)
            img = Image.fromarray(self._preview_rgb)
            img.thumbnail((cw, ch))
            self._preview_photo = ImageTk.PhotoImage(img)
            self.preview_canvas.delete("all")
            iw, ih = img.size
            ox = max(0, (cw - iw) // 2)
            oy = max(0, (ch - ih) // 2)
            self._preview_img_rect = (ox, oy, iw, ih)
            self.preview_canvas.create_image(ox, oy, anchor="nw", image=self._preview_photo)
        except Exception:
            pass

    def _update_preview(self) -> None:
        if not self.current_video:
            return
        try:
            at_sec = parse_time_input(self.start_var.get())
        except ValueError:
            at_sec = 0.0
        roi = self._active_roi_bounds()
        use_yolo = bool(self.yolo_overlay_var.get())
        vpath = self.current_video

        def worker():
            try:
                rgb = cv_library.render_preview(
                    vpath, at_sec=at_sec, roi_bounds=roi, use_yolo_overlay=use_yolo, max_width=720
                )
                if rgb is None:
                    return

                def apply(arr=rgb):
                    self._preview_rgb = arr
                    self._redraw_preview_image()
                self._safe_after(apply)
            except Exception as exc:
                err_msg = str(exc)
                APP_LOGGER.warning("Preview failed: %s\n%s", err_msg, traceback.format_exc())
                self._safe_after(lambda m=err_msg: self.status_var.set(f"Preview error: {m}"))

        threading.Thread(target=worker, daemon=True).start()

    def _selected_engines(self) -> List[str]:
        if self.adv_engines_var.get():
            return [eid for eid, var in self.engine_vars.items() if var.get()]
        pinned = str(self.study_settings.get("study_engine", "stitch_pull"))
        ok, _ = self.engine_status.get(pinned, (False, ""))
        return [pinned] if ok else [eid for eid, (e_ok, _) in self.engine_status.items() if e_ok][:1]

    def _start_clip_analysis(self) -> None:
        if self._busy:
            return
        if not self.current_video:
            messagebox.showwarning("No Video", "Please select a video file first.")
            return
        selected = self._selected_engines()
        if not selected:
            messagebox.showwarning("No Engines", "No selected engine is ready. Check Study Settings or Setup Check.")
            return
        if not (self.cond_var.get().strip() and self.motif_var.get().strip() and self.visit_var.get().strip()):
            messagebox.showwarning("Session Details Needed", "Please confirm Condition, Motif, and Visit before running.")
            return

        try:
            st_s = parse_time_input(self.start_var.get())
            en_s = parse_time_input(self.end_var.get())
            if st_s >= en_s:
                raise ValueError("Start time must be earlier than End time.")
            if en_s > self.current_duration + 0.5:
                en_s = self.current_duration
        except ValueError as exc:
            messagebox.showwarning("Invalid Segment", str(exc))
            return

        self._set_busy(True)
        roi = self._active_roi_bounds()
        min_pause = float(self.study_settings.get("min_pause_sec", 4.0))
        trim_s = float(self.study_settings.get("trim_sec", 5.0))
        vpath = self.current_video
        aid_raw = self.aid_var.get().strip() or "UNLABELLED"
        enum_code = self.enum_var.get().strip() or "ENUM1"
        use_intake = bool(self.use_intake_copy_var.get())
        eng_settings = self._collect_engine_settings()

        def worker():
            try:
                if use_intake and roi == (0.0, 0.0, 1.0, 1.0):
                    res = cv_library.run_intake_and_stitch(
                        raw_path=vpath,
                        artisan_label=aid_raw,
                        visit=self.visit_var.get(),
                        condition=self.cond_var.get(),
                        motif=self.motif_var.get(),
                        first_needle_s=st_s,
                        final_knot_s=en_s,
                        enumerator_code=enum_code,
                        trim_sec=trim_s,
                        build_copy=True,
                        engine_ids=selected,
                        settings_by_engine=eng_settings,
                        min_pause_sec=min_pause,
                        progress=self._set_status,
                        cancel_event=self._cancel_event,
                    )
                else:
                    meta = {
                        "artisan_id": aid_raw,
                        "code": aid_raw,
                        "condition": self.cond_var.get(),
                        "motif": self.motif_var.get(),
                        "visit": self.visit_var.get(),
                        "observer": enum_code,
                        "observer_minutes": "",
                        "notes": "",
                    }
                    res = cv_library.analyze_clip(
                        vpath,
                        start_sec=st_s,
                        end_sec=en_s,
                        roi_bounds=roi,
                        engine_ids=selected,
                        settings_by_engine=eng_settings,
                        min_pause_sec=min_pause,
                        movements_per_stitch=1.0,
                        save_results=True,
                        meta=meta,
                        progress=self._set_status,
                        cancel_event=self._cancel_event,
                    )
                self._safe_after(lambda r=res: self._display_clip_outcomes(r))
            except InterruptedError:
                self._safe_after(lambda: self.status_var.set("Analysis cancelled."))
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self._safe_after(lambda m=err_msg, t=err_tb: self._show_error("Analysis Error", m, t))
            finally:
                self._set_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    def _display_clip_outcomes(self, res: dict) -> None:
        for row in self.res_tree.get_children():
            self.res_tree.delete(row)

        best_out = None
        for o in res["outcomes"]:
            if o.get("ok"):
                s = o["summary"]
                cnt = s.get("stitches", s["movement_cycles"])
                self.res_tree.insert("", "end", values=(
                    o["label"], "OK", cnt, s["active_pace_per_min"],
                    f"{s['active_pct']}%", s["median_cycle_sec"], s["n_pauses"], round(o["seconds"], 1),
                ))
                if best_out is None or o["engine_id"] == self.study_settings.get("study_engine"):
                    best_out = o
            else:
                self.res_tree.insert("", "end", values=(
                    o["label"], "ERROR", "-", "-", "-", "-", "-", round(o["seconds"], 1),
                ))

        if best_out and best_out.get("ok"):
            bs = best_out["summary"]
            det = best_out["result"].details
            unit = "stitches" if "stitches" in bs else "movement cycles"
            cnt = bs.get("stitches", bs["movement_cycles"])
            self.uni_lf.configure(text=f" {best_out['label']} ({config.VALIDATION_STATUS}) ")
            self.unified_count_var.set(f"{cnt} {unit}")
            if "flagged_minutes" in det:
                self.unified_stitch_var.set(
                    f"Flagged minutes: {det['flagged_minutes']} / {det.get('total_minutes', 0)}   |   Ring tracked: {det.get('ring_found_pct', 0)}%"
                )
            else:
                self.unified_stitch_var.set("")
            self.unified_sub_var.set(
                f"Active Pace: {bs['active_pace_per_min']} /min  |  Active: {bs['active_pct']}%  |  Pauses: {bs['n_pauses']}"
            )
        else:
            self.uni_lf.configure(text=" Stitch Count Result ")
            self.unified_count_var.set("No engine succeeded")
            self.unified_stitch_var.set("")
            self.unified_sub_var.set("See Engine Results or Setup Check for details.")

        q = cv_library.assess_quality_light(res["outcomes"])
        q_colors = {"green": ("#e8f5e9", GREEN), "amber": ("#fff8e1", AMBER), "red": ("#ffebee", RED)}
        bg, fg = q_colors.get(q["level"], (CREAM, "#444444"))
        self.quality_lbl.configure(bg=bg, fg=fg)
        self.quality_badge_var.set(f"● Quality: {q['label']}")
        self.quality_reasons_var.set("\n".join(f"• {r}" for r in q.get("reasons", [])))

        self._last_run_dir = res.get("run_dir")
        has_dir = bool(self._last_run_dir)
        self.open_run_btn.configure(state="normal" if has_dir else "disabled")
        has_stitch_files = bool(self._last_run_dir and (Path(self._last_run_dir) / "stitch_events.csv").exists())
        self.jump_rev_btn.configure(state="normal" if has_stitch_files else "disabled")

        self._render_chart(res["outcomes"])
        self._refresh_past_results()
        self._refresh_review_runs()
        self._set_status(1.0, f"Saved to {res.get('run_dir')}")

    def _open_last_run_dir(self) -> None:
        if self._last_run_dir and Path(self._last_run_dir).exists():
            os.startfile(self._last_run_dir)

    def _jump_to_review(self) -> None:
        self._refresh_review_runs(select_dir=self._last_run_dir)
        self.nb.select(self.tab_review)

    def _render_chart(self, outcomes: list) -> None:
        if self._chart_canvas is not None:
            self._chart_canvas.get_tk_widget().destroy()
            self._chart_canvas = None

        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        import numpy as np

        fig = Figure(figsize=(6.2, 2.0), dpi=90)
        ax = fig.add_subplot(111)
        plotted = False
        for o in outcomes:
            if not o.get("ok"):
                continue
            r = o["result"]
            t = np.arange(len(r.cum_counts)) / max(r.fps, 1e-6)
            ax.plot(t, r.cum_counts, linewidth=1.8, label=o["label"])
            plotted = True

        ax.set_xlabel("Time (seconds)", fontsize=9)
        ax.set_ylabel("Cumulative Stitches", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        if plotted:
            ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()

        self._chart_canvas = FigureCanvasTkAgg(fig, master=self.chart_lf)
        self._chart_canvas.draw()
        self._chart_canvas.get_tk_widget().pack(fill="both", expand=True)

    # ---- REVIEW FLAGGED MINUTES HANDLERS ----
    def _refresh_review_runs(self, select_dir: Optional[str] = None) -> None:
        runs_root = config.RESULTS_DIR / "runs"
        if not runs_root.exists():
            self.rev_run_combo.configure(values=[])
            return
        candidates = sorted(
            [p.parent for p in runs_root.glob("*/stitch_events.csv") if (p.parent / "minutes.csv").exists()],
            key=lambda p: p.name,
            reverse=True,
        )
        vals = [str(p) for p in candidates]
        self.rev_run_combo.configure(values=vals)
        if select_dir and select_dir in vals:
            self.rev_run_var.set(select_dir)
            self._load_selected_review_run()
        elif vals and not self.rev_run_var.get():
            self.rev_run_var.set(vals[0])
            self._load_selected_review_run()

    def _load_selected_review_run(self) -> None:
        rdir = self.rev_run_var.get().strip()
        if not rdir:
            return
        try:
            from tmbench.review import load_review_session
            sess = load_review_session(rdir)
            self._rev_session = sess
            if self._rev_cap is not None:
                self._rev_cap.release()
                self._rev_cap = None
            vp = sess.get("video_path", "")
            if vp and Path(vp).exists():
                import cv2
                self._rev_cap = cv2.VideoCapture(vp)
            n_flag = sum(1 for m in sess["minutes"] if m.get("flagged"))
            self.rev_header_var.set(
                f"Code: {sess.get('code') or 'UNKNOWN'} (Blinded)  |  "
                f"Minutes: {len(sess['minutes'])}  |  Flagged: {n_flag}  |  Logged Edits: {len(sess['review_log'])}"
            )
            self._populate_review_minutes()
        except Exception as exc:
            self._show_error("Could Not Load Review Session", exc)

    def _populate_review_minutes(self) -> None:
        for r in self.rev_min_tree.get_children():
            self.rev_min_tree.delete(r)
        if not self._rev_session:
            return
        show_all = bool(self.rev_show_all_var.get())
        first_iid = None
        for m in self._rev_session["minutes"]:
            if not show_all and not m.get("flagged") and not m.get("reviewed"):
                continue
            raw_reason = str(m.get("flag_reason", ""))
            clean_reason = "" if raw_reason.lower() in ("", "nan", "none") else raw_reason
            iid = self.rev_min_tree.insert("", "end", values=(
                m.get("minute"), m.get("stitches"),
                f"{m.get('ring_found_pct', 0):.0f}",
                "-" if str(m.get("hand_found_pct", "")).lower() in ("", "nan") else f"{float(m['hand_found_pct']):.0f}",
                m.get("quality_score", ""),
                "YES" if m.get("flagged") else "no",
                clean_reason,
                "YES" if m.get("reviewed") else "no",
            ))
            if first_iid is None:
                first_iid = iid
        if first_iid:
            self.rev_min_tree.selection_set(first_iid)
            self._on_select_review_minute()

    def _on_select_review_minute(self) -> None:
        sel = self.rev_min_tree.selection()
        if not sel:
            return
        vals = self.rev_min_tree.item(sel[0], "values")
        if not vals:
            return
        m_num = int(vals[0])
        self._rev_minute = m_num
        m0 = (m_num - 1) * 60.0
        m1 = m_num * 60.0
        self.rev_scrub.configure(from_=m0, to=m1)
        self.rev_scrub_var.set(m0 + 1.0)
        self._seek_review_frame(m0 + 1.0)
        self._draw_review_timeline()

    def _on_review_scrub(self, val: str) -> None:
        self._seek_review_frame(float(val))
        self._draw_review_timeline()

    def _on_review_timeline_click(self, event) -> None:
        w = max(1, self.rev_timeline_canvas.winfo_width() or 560)
        m0 = (self._rev_minute - 1) * 60.0
        t = m0 + (event.x / w) * 60.0
        self.rev_scrub_var.set(t)
        self._seek_review_frame(t)
        self._draw_review_timeline()

    def _redraw_review_image(self) -> None:
        if self._rev_rgb is None:
            return
        try:
            from PIL import Image, ImageTk
            cw = max(180, self.rev_video_canvas.winfo_width() or 420)
            ch = max(140, self.rev_video_canvas.winfo_height() or 240)
            img = Image.fromarray(self._rev_rgb)
            img.thumbnail((cw, ch))
            self._rev_photo = ImageTk.PhotoImage(img)
            self.rev_video_canvas.delete("all")
            self.rev_video_canvas.create_image(cw // 2, ch // 2, anchor="center", image=self._rev_photo)
        except Exception:
            pass

    def _seek_review_frame(self, t_sec: float) -> None:
        self._rev_time_s = float(t_sec)
        self.rev_time_lbl.set(f"Time: {t_sec:.1f}s")
        if self._rev_cap is None:
            return
        try:
            import cv2
            self._rev_cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ok, bgr = self._rev_cap.read()
            if not ok or bgr is None:
                return
            self._rev_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self._redraw_review_image()
        except Exception:
            pass

    def _draw_review_timeline(self) -> None:
        c = self.rev_timeline_canvas
        c.delete("all")
        w = max(200, c.winfo_width() or 560)
        h = max(40, c.winfo_height() or 58)
        m0 = (self._rev_minute - 1) * 60.0
        m1 = m0 + 60.0
        c.create_line(0, h // 2, w, h // 2, fill="#bbbbbb", width=2)
        if self._rev_session:
            for ev in self._rev_session["events"]:
                t = float(ev["time_s"])
                if m0 <= t <= m1:
                    x = (t - m0) / 60.0 * w
                    col = "#1565c0" if ev.get("source") == "reviewer" else GREEN
                    c.create_line(x, 8, x, h - 8, fill=col, width=2)
        px = max(1.0, min(w - 1.0, (self._rev_time_s - m0) / 60.0 * w))
        c.create_line(px, 2, px, h - 2, fill=AMBER, width=2)

    def _review_action(self, action: str) -> None:
        if not self._rev_session:
            return
        try:
            from tmbench.review import apply_review_edit
            apply_review_edit(
                self._rev_session["run_dir"],
                action=action,
                minute=self._rev_minute,
                time_s=self._rev_time_s,
                reviewer_code=self.reviewer_code_var.get().strip() or "REV1",
            )
            self._load_selected_review_run()
            self._refresh_past_results()
        except Exception as exc:
            self._show_error("Review Edit Error", exc)

    def _review_next_flagged(self) -> None:
        if not self._rev_session:
            return
        try:
            from tmbench.review import apply_review_edit
            apply_review_edit(
                self._rev_session["run_dir"],
                action="mark_reviewed",
                minute=self._rev_minute,
                reviewer_code=self.reviewer_code_var.get().strip() or "REV1",
            )
            self._load_selected_review_run()
        except Exception as exc:
            self._show_error("Review Navigation Error", exc)

    # ---- BATCH HANDLERS ----
    def _browse_batch_dir(self) -> None:
        d = filedialog.askdirectory(initialdir=self.batch_dir_var.get())
        if d:
            self.batch_dir_var.set(d)
            self._scan_batch_folder()

    def _scan_batch_folder(self) -> None:
        folder = self.batch_dir_var.get()
        selected = self._selected_engines() or [str(self.study_settings.get("study_engine", "stitch_pull"))]
        self._set_status(0.1, "Scanning batch folder...")

        def worker():
            try:
                rows = cv_library.scan_batch_folder(folder, engine_ids=selected)
                def apply():
                    self._batch_scan_rows.clear()
                    for r in self.batch_pre_tree.get_children():
                        self.batch_pre_tree.delete(r)
                    for item in rows:
                        iid = self.batch_pre_tree.insert("", "end", values=(
                            item["video"], item["status"], item["artisan_id"],
                            item["visit"], item["condition"], item["motif"],
                        ))
                        self._batch_scan_rows[iid] = item
                    self.status_var.set(f"Found {len(rows)} video(s) in folder.")
                    self.progress.configure(value=0)
                self._safe_after(apply)
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self._safe_after(lambda m=err_msg, t=err_tb: self._show_error("Scan Error", m, t))

        threading.Thread(target=worker, daemon=True).start()

    def _edit_batch_row_meta(self, _event) -> None:
        sel = self.batch_pre_tree.selection()
        if not sel:
            return
        iid = sel[0]
        item = self._batch_scan_rows.get(iid)
        if not item:
            return

        dlg = tk.Toplevel(self)
        dlg.title(f"Edit Metadata — {item['video']}")
        dlg.geometry("360x220")
        dlg.transient(self)
        dlg.grab_set()
        dlg.configure(bg=CREAM)

        v_aid = tk.StringVar(value=item.get("artisan_id", ""))
        v_visit = tk.StringVar(value=item.get("visit", ""))
        v_cond = tk.StringVar(value=item.get("condition", ""))
        v_motif = tk.StringVar(value=item.get("motif") or MOTIF_OPTIONS[0])

        f = ttk.Frame(dlg, padding=12)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Code / ID:").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(f, textvariable=v_aid, width=22).grid(row=0, column=1, pady=4)
        ttk.Label(f, text="Visit:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Combobox(f, textvariable=v_visit, values=VISIT_OPTIONS, state="readonly", width=20).grid(row=1, column=1, pady=4)
        ttk.Label(f, text="Condition:").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Combobox(f, textvariable=v_cond, values=CONDITION_OPTIONS, state="readonly", width=20).grid(row=2, column=1, pady=4)
        ttk.Label(f, text="Motif:").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Combobox(f, textvariable=v_motif, values=MOTIF_OPTIONS, state="readonly", width=20).grid(row=3, column=1, pady=4)

        def save():
            item.update({
                "artisan_id": v_aid.get().strip(),
                "visit": v_visit.get(),
                "condition": v_cond.get(),
                "motif": v_motif.get(),
            })
            self.batch_pre_tree.item(iid, values=(
                item["video"], item["status"], item["artisan_id"],
                item["visit"], item["condition"], item["motif"],
            ))
            dlg.destroy()

        ttk.Button(f, text="Save", style="Accent.TButton", command=save).grid(row=4, column=1, sticky="e", pady=(10, 0))

    def _start_batch(self) -> None:
        if self._busy:
            return
        selected = self._selected_engines()
        if not selected:
            messagebox.showwarning("No Engines", "No engine is ready for batch analysis.")
            return
        folder = self.batch_dir_var.get()
        skip = self.batch_skip_var.get()
        overrides = {
            item["path"]: {
                "artisan_id": item.get("artisan_id", ""),
                "code": item.get("artisan_id", ""),
                "visit": item.get("visit", ""),
                "condition": item.get("condition", ""),
                "motif": item.get("motif", ""),
            }
            for item in self._batch_scan_rows.values()
        }
        for r in self.batch_tree.get_children():
            self.batch_tree.delete(r)

        self._set_busy(True)
        min_pause = float(self.study_settings.get("min_pause_sec", 4.0))
        eng_settings = self._collect_engine_settings()

        def on_row(d: dict):
            self._safe_after(lambda row=d: self.batch_tree.insert("", "end", values=(row["video"], row["status"], row["cycles"])))

        def worker():
            try:
                out = cv_library.batch_analyze_folder(
                    folder,
                    engine_ids=selected,
                    skip_existing=skip,
                    min_pause_sec=min_pause,
                    movements_per_stitch=1.0,
                    settings_by_engine=eng_settings,
                    meta_overrides=overrides,
                    progress=self._set_status,
                    on_video_done=on_row,
                    cancel_event=self._cancel_event,
                )
                def update_ui():
                    self._refresh_past_results()
                    self._refresh_review_runs()
                    title = "Batch Cancelled" if out.get("cancelled") else "Batch Complete"
                    messagebox.showinfo(
                        title,
                        f"Processed: {out['processed']} | Skipped: {out['skipped']} | Errors: {out['errors']}",
                    )
                self._safe_after(update_ui)
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self._safe_after(lambda m=err_msg, t=err_tb: self._show_error("Batch Error", m, t))
            finally:
                self._set_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    # ---- PAST RESULTS HANDLERS ----
    def _refresh_past_results(self) -> None:
        from tmbench import storage
        df = storage.read_master()
        self._past_rows_cache = df.fillna("").to_dict("records") if len(df) else []
        self._filter_past_table()

    def _filter_past_table(self) -> None:
        for r in self.past_tree.get_children():
            self.past_tree.delete(r)
        q = self.past_search_var.get().strip().lower()
        cond = self.past_cond_var.get()
        for row in reversed(self._past_rows_cache):
            if cond != "All" and str(row.get("condition", "")) != cond:
                continue
            code = row.get("code") or row.get("artisan_id") or ""
            if q:
                hay = f"{code} {row.get('video_file', '')} {row.get('engine_label', '')}".lower()
                if q not in hay:
                    continue
            st_val = row.get("stitches") if row.get("stitches") != "" else row.get("movement_cycles", "")
            pace_val = row.get("active_pace") if row.get("active_pace") != "" else row.get("active_pace_per_min", "")
            self.past_tree.insert("", "end", values=(
                row.get("run_timestamp", ""),
                code,
                row.get("condition", ""),
                row.get("visit", ""),
                row.get("motif", ""),
                row.get("video_file", ""),
                st_val,
                pace_val,
                row.get("n_pauses", ""),
                row.get("validation_status", config.VALIDATION_STATUS),
                row.get("warnings", ""),
            ), tags=(str(row.get("results_folder", "")),))

    def _open_selected_past_run(self) -> None:
        sel = self.past_tree.selection()
        if not sel:
            return
        tags = self.past_tree.item(sel[0], "tags")
        if tags and tags[0] and Path(tags[0]).exists():
            os.startfile(tags[0])

    def _open_results_folder(self) -> None:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(str(config.RESULTS_DIR))

    def _export_past_copy(self) -> None:
        if not config.MASTER_CSV.exists():
            messagebox.showinfo("No Results Yet", "No master_results.csv file exists yet.")
            return
        exp_dir = config.RESULTS_DIR / "exports"
        exp_dir.mkdir(parents=True, exist_ok=True)
        dest = exp_dir / f"master_results_copy_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        shutil.copy2(config.MASTER_CSV, dest)
        os.startfile(str(dest))

    # ---- VALIDATION & REPORTS HANDLERS ----
    def _save_validation_template(self) -> None:
        p = filedialog.asksaveasfilename(
            title="Save Manual Counts CSV Template",
            defaultextension=".csv",
            initialfile="manual_counts_template.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not p:
            return
        Path(p).write_text(cv_library.validation_template_csv(), encoding="utf-8")
        messagebox.showinfo("Template Saved", f"Saved CSV template with required columns to:\n{p}")

    def _draw_validation_segments(self) -> None:
        from tmbench import storage, validation
        df = storage.read_master()
        if not len(df):
            messagebox.showinfo("No Sessions Yet", "Analyse sessions first before drawing validation segments.")
            return
        draw = validation.random_segment_draw(df, n_segments=64)
        p = filedialog.asksaveasfilename(
            title="Save 64-Segment Validation Draw",
            defaultextension=".csv",
            initialfile="validation_draw_64.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if p:
            draw.to_csv(p, index=False, encoding="utf-8-sig")
            messagebox.showinfo("Saved", f"Saved {len(draw)} stratified 1-minute segments to:\n{p}")

    def _start_validation_csv(self) -> None:
        if self._busy:
            return
        p = filedialog.askopenfilename(title="Select Manual Counts CSV", filetypes=[("CSV files", "*.csv")])
        if not p:
            return
        selected = [eid for eid, (ok, _) in self.engine_status.items() if ok] or ["stitch_pull"]
        self._set_busy(True)

        def worker():
            try:
                res = cv_library.validate_manual_csv(p, engine_ids=selected, progress=self._set_status, cancel_event=self._cancel_event)
                def done():
                    for row in self.val_tree.get_children():
                        self.val_tree.delete(row)
                    for s in res.get("summary", []):
                        self.val_tree.insert("", "end", values=(
                            s.get("Engine", ""), s.get("Clips", 0), s.get("Verdict", ""),
                            s.get("Normalized Error %", ""), s.get("ICC(2,1) Agreement", ""),
                            s.get("Bias", ""), s.get("Reasons", ""),
                        ))
                    messagebox.showinfo("Validation Done", f"Evaluated {len(res.get('rows', []))} engine-clip runs.")
                self._safe_after(done)
            except InterruptedError:
                self._safe_after(lambda: self.status_var.set("Validation cancelled."))
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self._safe_after(lambda m=err_msg, t=err_tb: self._show_error("Validation Error", m, t))
            finally:
                self._set_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    def _rebuild_study_report_ui(self) -> None:
        try:
            from tmbench.report import build_study_report
            res = build_study_report(config.RESULTS_DIR, config.RESULTS_DIR / "report")
            self.rep_text.delete("1.0", "end")
            self.rep_text.insert("1.0", (
                f"Report Output Folder : {res['out_dir']}\n"
                f"Manifests Verified   : {res['n_manifests']} (Hash errors: {len(res['hash_errors'])})\n"
                f"Master Result Rows   : {res['n_master_rows']}\n"
                f"Paired Artisans      : {res['n_paired_artisans']}\n"
                f"Minute Audit         : {res['quality_audit']}\n"
                f"Chart Saved          : {res['chart_path']}\n"
            ))
            messagebox.showinfo("Study Report Rebuilt", f"All manifests verified.\nReport saved to:\n{res['out_dir']}")
        except Exception as exc:
            self._show_error("Report Verification Error", exc, traceback.format_exc())

    # ---- SETUP CHECK HANDLERS ----
    def _refresh_diagnostics(self) -> None:
        info = cv_library.connect(APP_ROOT, verify_imports=True)
        status = cv_library.get_engine_status()
        self.engine_status = status

        for r in self.diag_tree.get_children():
            self.diag_tree.delete(r)

        hints = {
            "stitch_pull": "Built-in via OpenCV/SciPy. Run setup_models.py for optional MediaPipe hands.",
            "hand_landmarks": "Run setup_models.py to download hand_landmarker.task.",
            "optical_flow": "Built-in via OpenCV.",
            "yolo11_pose": "Optional: requires PyTorch + ultralytics.",
            "repnet_torch": "Optional second opinion: requires PyTorch + setup_models.py.",
            "transrac_official": "Optional: requires PyTorch + manual TransRAC checkpoint.",
        }
        for eid, (ok, msg) in status.items():
            label = self.engines[eid].label if eid in self.engines else eid
            fix = "Nothing needed" if ok else hints.get(eid, "Run Setup_Environment.bat and setup_models.py.")
            self.diag_tree.insert("", "end", values=(label, "Ready" if ok else "Unavailable", msg, fix))

        vers = info.get("versions", {})
        self.diag_summary_var.set(
            f"Folder: {info['app_dir']}  |  Core: OpenCV {vers.get('cv2', 'missing')}, "
            f"SciPy {vers.get('scipy', 'missing')}, MediaPipe {vers.get('mediapipe', 'missing')}, "
            f"Optional PyTorch: {vers.get('torch', 'not installed')}"
        )

    def _run_self_test(self) -> None:
        if self._busy:
            return
        self._set_busy(True)

        def worker():
            try:
                import tempfile
                from tmbench.synth import make_stitch_pull_video
                self._set_status(0.2, "Generating synthetic stitch-pull test clip...")
                with tempfile.TemporaryDirectory() as td:
                    vp = Path(td) / "selftest_stitch.mp4"
                    true_t = make_stitch_pull_video(vp, stitch_times=[3.0, 6.0, 9.0, 12.0, 15.0], dur=18.0)
                    res = cv_library.analyze_clip(
                        vp, 0.0, None,
                        engine_ids=["stitch_pull"],
                        save_results=False,
                        progress=self._set_status,
                        cancel_event=self._cancel_event,
                    )
                    lines = [f"Self-Test True Stitches: {len(true_t)}"]
                    for o in res["outcomes"]:
                        if o.get("ok"):
                            cnt = o["summary"].get("stitches", o["summary"]["movement_cycles"])
                            lines.append(f"  OK  {o['label']}: {cnt} stitches")
                        else:
                            lines.append(f"  ERR {o['label']}: {o.get('error')}")
                msg = "\n".join(lines)
                self._safe_after(lambda m=msg: messagebox.showinfo("Stitch-Pull Self-Test Complete", m))
            except InterruptedError:
                self._safe_after(lambda: self.status_var.set("Self-test cancelled."))
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self._safe_after(lambda m=err_msg, t=err_tb: self._show_error("Self-Test Error", m, t))
            finally:
                self._set_busy(False)
                self._set_status(1.0, "Ready.")

        threading.Thread(target=worker, daemon=True).start()


def main() -> int:
    parser = argparse.ArgumentParser(description="InSight Time & Motion Bench")
    parser.add_argument("--test-cv", action="store_true", help="Verify local CV library + run smoke test.")
    parser.add_argument("--clip", type=str, help="Run headless analysis on a single video clip.")
    parser.add_argument("--start", type=float, default=0.0, help="Clip start time (seconds).")
    parser.add_argument("--end", type=float, default=None, help="Clip end time (seconds).")
    parser.add_argument("--batch", type=str, help="Run headless batch analysis on a folder.")
    parser.add_argument("--overwrite", action="store_true", help="Re-analyse already processed videos in batch.")
    parser.add_argument("--engines", nargs="+", default=["stitch_pull"], help="Engine IDs.")
    args = parser.parse_args()

    if args.test_cv or args.clip or args.batch:
        return _run_cli(args)

    app = InSightEngineApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
