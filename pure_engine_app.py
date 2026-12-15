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
from typing import Dict, List, Optional, Tuple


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


def _setup_app_logger() -> logging.Logger:
    log_dir = APP_ROOT / "results" / "logs"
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
    """Formats seconds as M:SS (or H:MM:SS) for clear timeline labels."""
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
    print("  InSight Time & Motion Bench (Local Engine + cv_library.py)")
    print("=" * 68)
    print(f"CV Library : {info['cv_library_file']}")
    print(f"CV Stack   : {info.get('versions', {})}")
    print(f"Ready      : {len(info.get('engines_ready', []))} engines -> {info.get('engines_ready', [])}")
    if info.get("import_errors"):
        print(f"Warnings   : {info['import_errors']}")

    if args.test_cv:
        import tempfile
        from tmbench.synth import make_video

        with tempfile.TemporaryDirectory(prefix="insight_cv_") as td:
            vpath = Path(td) / "cv_probe.mp4"
            true_cnt = make_video(vpath, hz=1.0)
            print(f"\n[CV Smoke Test] Synthetic true cycles = {true_cnt:.1f}")
            passed = 0
            failed = 0
            for eid in ("optical_flow", "yolo11_pose", "hand_landmarks", "repnet_torch", "adaptive_learner"):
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
                        vpath,
                        0.0,
                        None,
                        engine_ids=[eid],
                        save_results=False,
                    )
                    o = res["outcomes"][0]
                    if o.get("ok"):
                        print(f"  OK   {eid:<18} -> {o['summary']['movement_cycles']} cycles ({o['seconds']:.2f}s)")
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
                print(f"  OK   {o['label']}: {s['movement_cycles']} cycles | {s['active_pace_per_min']}/min | Active {s['active_pct']}%")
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
BORDER = "#ddd2cc"

ROI_PRESETS: Dict[str, Optional[Tuple[float, float, float, float]]] = {
    "Full frame": (0.0, 0.0, 1.0, 1.0),
    "Center 60%": (0.20, 0.20, 0.80, 0.80),
    "Lower center": (0.20, 0.35, 0.80, 0.95),
    "Custom (drawn)": None,
}

CONDITION_OPTIONS = ["With glasses", "Without glasses", "Not applicable"]
MOTIF_OPTIONS = ["A", "B", "Other"]
VISIT_OPTIONS = ["Visit 1", "Visit 2", "3-month check-in", "Bench test / practice"]


class InSightEngineApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("InSight Time & Motion Bench — The/Nudge Institute")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1320, max(1020, sw - 40)), min(820, max(640, sh - 60))
        self.geometry(f"{w}x{h}+15+10")
        self.minsize(980, 620)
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
        self._preview_img_rect: Tuple[int, int, int, int] = (0, 0, 640, 360)
        self._drag_start: Optional[Tuple[int, int]] = None
        self._drag_rect_id = None
        self._chart_canvas = None
        self._last_run_dir: Optional[str] = None
        self._busy = False
        self._closing = False
        self._run_started_at: float = 0.0
        self._cancel_event = threading.Event()
        self._learn_row_indices: Dict[str, int] = {}
        self._batch_scan_rows: Dict[str, dict] = {}
        self._past_rows_cache: List[dict] = []

        self._build_header()
        self._build_tabs()
        self._load_initial_video()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        threading.Thread(target=self._async_connect_cv, daemon=True).start()

    def _style_ui(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background=CREAM)
        style.configure("Card.TFrame", background=CARD_BG, relief="solid", borderwidth=1)
        style.configure("TLabel", background=CREAM, foreground="#2c1d18", font=("Segoe UI", 10))
        style.configure("Card.TLabel", background=CARD_BG, foreground="#2c1d18", font=("Segoe UI", 10))
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), padding=(10, 5))
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=(12, 6))
        style.configure("Treeview", rowheight=25, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_header(self) -> None:
        hdr = tk.Frame(self, bg=BROWN, padx=16, pady=10)
        hdr.pack(fill="x")

        left = tk.Frame(hdr, bg=BROWN)
        left.pack(side="left", fill="y")
        tk.Label(
            left,
            text="InSight Time & Motion Bench",
            bg=BROWN, fg="white", font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left,
            text="The/Nudge Institute · SIDBI Chikankari Pilot · Local Desktop Analysis",
            bg=BROWN, fg="#f2eae7", font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        right = tk.Frame(hdr, bg="#3e241c", padx=10, pady=6)
        right.pack(side="right")
        self.badge_lbl = tk.Label(
            right,
            text="Checking analysis engines...",
            bg="#3e241c", fg="#ffe082", font=("Segoe UI", 9, "bold"),
        )
        self.badge_lbl.pack()

    def _build_tabs(self) -> None:
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=10, pady=8)

        self.tab_analyse = ttk.Frame(self.nb)
        self.tab_batch = ttk.Frame(self.nb)
        self.tab_past = ttk.Frame(self.nb)
        self.tab_learn = ttk.Frame(self.nb)
        self.tab_settings = ttk.Frame(self.nb)
        self.tab_diag = ttk.Frame(self.nb)

        self.nb.add(self.tab_analyse, text="  Analyse Video  ")
        self.nb.add(self.tab_batch, text="  Batch Processing  ")
        self.nb.add(self.tab_past, text="  Past Results  ")
        self.nb.add(self.tab_learn, text="  Supervisor Mode  ")
        self.nb.add(self.tab_settings, text="  Study Settings  ")
        self.nb.add(self.tab_diag, text="  Setup Check  ")

        self._init_tab_analyse()
        self._init_tab_batch()
        self._init_tab_past()
        self._init_tab_learn()
        self._init_tab_settings()
        self._init_tab_diag()

        bar_frame = tk.Frame(self, bg=CREAM, padx=14, pady=6)
        bar_frame.pack(fill="x")
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(bar_frame, textvariable=self.status_var).pack(side="left")
        self.cancel_btn = ttk.Button(bar_frame, text="■ Cancel", command=self._request_cancel, state="disabled")
        self.cancel_btn.pack(side="right", padx=(8, 0))
        self.progress = ttk.Progressbar(bar_frame, mode="determinate", length=280)
        self.progress.pack(side="right")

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

    def destroy(self) -> None:
        self._closing = True
        super().destroy()

    def _safe_after(self, fn) -> None:
        if self._closing:
            return
        try:
            self.after(0, lambda: None if self._closing else fn())
        except (tk.TclError, RuntimeError):
            pass

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self._run_started_at = time.time()
            self._cancel_event.clear()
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
                "An analysis or training job is currently running.\nCancel it and close the window?",
            ):
                return
            self._cancel_event.set()
        self.destroy()

    def _set_status(self, frac: float, msg: str) -> None:
        elapsed = time.time() - self._run_started_at if self._busy and self._run_started_at else 0.0
        eta = _format_eta(elapsed, frac) if self._busy else ""
        full_msg = f"{msg}{eta}"
        self.after(0, lambda v=frac * 100.0, m=full_msg: (self.progress.configure(value=v), self.status_var.set(m)))

    # ---- TAB 1: ANALYSE VIDEO ----
    def _init_tab_analyse(self) -> None:
        panes = ttk.PanedWindow(self.tab_analyse, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=4, pady=4)

        left = ttk.Frame(panes, width=420)
        right = ttk.Frame(panes)
        panes.add(left, weight=2)
        panes.add(right, weight=4)

        # 1. Video source & timeline
        src_lf = ttk.LabelFrame(left, text=" 1. Choose Video & Segment ", padding=8)
        src_lf.pack(fill="x", padx=4, pady=3)

        vlist = [Path(p).name for p in cv_library.list_local_videos()]
        self.video_combo_var = tk.StringVar()
        row1 = ttk.Frame(src_lf)
        row1.pack(fill="x", pady=2)
        ttk.Label(row1, text="videos/:").pack(side="left")
        self.video_combo = ttk.Combobox(row1, textvariable=self.video_combo_var, values=vlist, state="readonly", width=24)
        self.video_combo.pack(side="left", padx=4, fill="x", expand=True)
        self.video_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_select_local_video())
        ttk.Button(row1, text="Browse...", command=self._browse_video).pack(side="right")

        self.video_info_var = tk.StringVar(value="No video loaded.")
        ttk.Label(src_lf, textvariable=self.video_info_var, foreground="#555555", wraplength=390).pack(anchor="w", pady=(3, 4))

        row2 = ttk.Frame(src_lf)
        row2.pack(fill="x", pady=2)
        ttk.Label(row2, text="Start (s or M:SS):").pack(side="left")
        self.start_var = tk.StringVar(value="0:00")
        ttk.Entry(row2, textvariable=self.start_var, width=8).pack(side="left", padx=(3, 8))
        ttk.Label(row2, text="End:").pack(side="left")
        self.end_var = tk.StringVar(value="1:00")
        ttk.Entry(row2, textvariable=self.end_var, width=8).pack(side="left", padx=(3, 6))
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
        self.roi_combo = ttk.Combobox(row3, textvariable=self.roi_var, values=list(ROI_PRESETS.keys()), state="readonly", width=16)
        self.roi_combo.pack(side="left", padx=4)
        self.roi_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_roi_preset_changed())
        self.crop_hint_var = tk.StringVar(value="Drag on preview to draw crop")
        ttk.Label(row3, textvariable=self.crop_hint_var, foreground="#666666", font=("Segoe UI", 8)).pack(side="right")

        # 2. Required Session Details (no unconfirmed defaults)
        meta_lf = ttk.LabelFrame(left, text=" 2. Confirm Session Details (Required) ", padding=8)
        meta_lf.pack(fill="x", padx=4, pady=3)
        self.aid_var = tk.StringVar()
        self.cond_var = tk.StringVar(value="")
        self.motif_var = tk.StringVar(value="")
        self.visit_var = tk.StringVar(value="")
        self.meta_hint_var = tk.StringVar(value="Confirm Condition, Motif & Visit to enable Run.")

        mgrid = ttk.Frame(meta_lf)
        mgrid.pack(fill="x")
        ttk.Label(mgrid, text="Artisan ID:").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(mgrid, textvariable=self.aid_var, width=15).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Label(mgrid, text="Condition*:").grid(row=0, column=2, sticky="w", padx=(6, 0))
        self.cond_cb = ttk.Combobox(mgrid, textvariable=self.cond_var, values=CONDITION_OPTIONS, state="readonly", width=15)
        self.cond_cb.grid(row=0, column=3, padx=4)

        ttk.Label(mgrid, text="Motif*:").grid(row=1, column=0, sticky="w", pady=2)
        self.motif_cb = ttk.Combobox(mgrid, textvariable=self.motif_var, values=MOTIF_OPTIONS, state="readonly", width=13)
        self.motif_cb.grid(row=1, column=1, sticky="ew", padx=4)
        ttk.Label(mgrid, text="Visit*:").grid(row=1, column=2, sticky="w", padx=(6, 0))
        self.visit_cb = ttk.Combobox(mgrid, textvariable=self.visit_var, values=VISIT_OPTIONS, state="readonly", width=15)
        self.visit_cb.grid(row=1, column=3, padx=4)

        for var in (self.cond_var, self.motif_var, self.visit_var):
            var.trace_add("write", lambda *_: self._refresh_run_button_state())

        self.meta_hint_lbl = ttk.Label(meta_lf, textvariable=self.meta_hint_var, font=("Segoe UI", 8, "bold"), foreground=AMBER)
        self.meta_hint_lbl.pack(anchor="w", pady=(4, 0))

        # Action bar pinned at bottom FIRST
        action_box = tk.Frame(left, bg=CREAM)
        action_box.pack(side="bottom", fill="x", padx=4, pady=(4, 4))

        prev_row = ttk.Frame(action_box)
        prev_row.pack(fill="x", pady=(0, 4))
        self.yolo_overlay_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(prev_row, text="YOLOv11 Skeleton Overlay", variable=self.yolo_overlay_var).pack(side="left")
        ttk.Button(prev_row, text="Preview Frame", command=self._update_preview).pack(side="right")

        self.run_btn = tk.Button(
            action_box,
            text="▶  RUN ANALYSIS",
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

        # 3. Study Engine + Advanced override
        eng_lf = ttk.LabelFrame(left, text=" 3. Study Engine ", padding=8)
        eng_lf.pack(fill="both", expand=True, padx=4, pady=3)

        self.study_eng_lbl_var = tk.StringVar()
        ttk.Label(eng_lf, textvariable=self.study_eng_lbl_var, font=("Segoe UI", 9, "bold")).pack(anchor="w")

        self.adv_engines_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            eng_lf,
            text="Advanced: choose engines manually",
            variable=self.adv_engines_var,
            command=self._toggle_advanced_engines,
        ).pack(anchor="w", pady=(4, 2))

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

        # Right panel: Interactive Preview (>=640px wide) + Result Card with Quality Light + Table + Chart
        right_top = ttk.Frame(right)
        right_top.pack(fill="x", padx=4, pady=2)
        right_top.columnconfigure(0, weight=3)
        right_top.columnconfigure(1, weight=2)

        prev_lf = ttk.LabelFrame(right_top, text=" Preview (Drag mouse to draw crop box) ", padding=4)
        prev_lf.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.preview_canvas = tk.Canvas(prev_lf, width=640, height=300, bg="#221916", highlightthickness=0, cursor="crosshair")
        self.preview_canvas.pack(fill="both", expand=True)
        self.preview_canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.preview_canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.preview_canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

        self.uni_lf = ttk.LabelFrame(right_top, text=" Movement cycles ", padding=8)
        self.uni_lf.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.unified_count_var = tk.StringVar(value="-- movement cycles")
        self.unified_stitch_var = tk.StringVar(value="")
        self.unified_sub_var = tk.StringVar(value="Run analysis to measure movement cycles, pace, and pauses.")
        self.quality_badge_var = tk.StringVar(value="● Waiting for run")
        self.quality_reasons_var = tk.StringVar(value="")

        ttk.Label(self.uni_lf, textvariable=self.unified_count_var, font=("Segoe UI", 16, "bold"), foreground=GREEN).pack(anchor="w", pady=(2, 2))
        ttk.Label(self.uni_lf, textvariable=self.unified_stitch_var, font=("Segoe UI", 10, "bold"), foreground=BROWN).pack(anchor="w")
        ttk.Label(self.uni_lf, textvariable=self.unified_sub_var, font=("Segoe UI", 9), wraplength=260).pack(anchor="w", pady=(2, 6))
        self.quality_lbl = tk.Label(
            self.uni_lf, textvariable=self.quality_badge_var, bg=CREAM, fg="#555555",
            font=("Segoe UI", 9, "bold"), padx=8, pady=3, anchor="w",
        )
        self.quality_lbl.pack(fill="x", pady=(0, 3))
        ttk.Label(self.uni_lf, textvariable=self.quality_reasons_var, font=("Segoe UI", 8), foreground="#444444", wraplength=260).pack(anchor="w")
        self.open_run_btn = ttk.Button(self.uni_lf, text="📂 Open Run Folder", command=self._open_last_run_dir, state="disabled")
        self.open_run_btn.pack(anchor="w", pady=(6, 0))

        res_lf = ttk.LabelFrame(right, text=" Engine Results (Saved to results/master_results.csv) ", padding=4)
        res_lf.pack(fill="x", padx=4, pady=2)
        cols = ("Engine", "Status", "Cycles", "Pace /min", "Active %", "Median Cycle", "Pauses", "Time (s)")
        self.res_tree = ttk.Treeview(res_lf, columns=cols, show="headings", height=3)
        for c, w in zip(cols, [210, 85, 70, 75, 68, 85, 58, 60], strict=True):
            self.res_tree.heading(c, text=c)
            self.res_tree.column(c, width=w, anchor="w" if c == "Engine" else "center")
        self.res_tree.pack(fill="x")

        self.chart_lf = ttk.LabelFrame(right, text=" Cycle Trajectory Chart ", padding=4)
        self.chart_lf.pack(fill="both", expand=True, padx=4, pady=2)

    # ---- TAB 2: BATCH PROCESSING ----
    def _init_tab_batch(self) -> None:
        top = ttk.LabelFrame(self.tab_batch, text=" Batch Field Folder Analysis ", padding=10)
        top.pack(fill="x", padx=10, pady=6)

        self.batch_dir_var = tk.StringVar(value=str(APP_ROOT / "videos"))
        r1 = ttk.Frame(top)
        r1.pack(fill="x", pady=3)
        ttk.Label(r1, text="Folder:").pack(side="left")
        ttk.Entry(r1, textvariable=self.batch_dir_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(r1, text="Browse...", command=self._browse_batch_dir).pack(side="left", padx=4)
        ttk.Button(r1, text="🔍 Scan Folder", command=self._scan_batch_folder).pack(side="left", padx=4)

        self.batch_skip_var = tk.BooleanVar(value=True)
        r2 = ttk.Frame(top)
        r2.pack(fill="x", pady=3)
        ttk.Checkbutton(r2, text="Skip videos already analysed with identical segment & settings", variable=self.batch_skip_var).pack(side="left")
        ttk.Button(r2, text="▶ Start Batch Run", style="Accent.TButton", command=self._start_batch).pack(side="right")

        pre_lf = ttk.LabelFrame(self.tab_batch, text=" Pre-Run Session Metadata (Double-click a row to edit before running) ", padding=6)
        pre_lf.pack(fill="both", expand=True, padx=10, pady=4)
        pcols = ("Video", "Status", "Artisan ID", "Visit", "Condition", "Motif")
        self.batch_pre_tree = ttk.Treeview(pre_lf, columns=pcols, show="headings", height=6)
        for c, w in zip(pcols, [260, 130, 170, 130, 130, 70], strict=True):
            self.batch_pre_tree.heading(c, text=c)
            self.batch_pre_tree.column(c, width=w, anchor="w" if c in ("Video", "Artisan ID") else "center")
        self.batch_pre_tree.pack(fill="both", expand=True)
        self.batch_pre_tree.bind("<Double-1>", self._edit_batch_row_meta)

        log_lf = ttk.LabelFrame(self.tab_batch, text=" Batch Progress & Results ", padding=6)
        log_lf.pack(fill="both", expand=True, padx=10, pady=4)
        cols = ("Video", "Status", "Counts")
        self.batch_tree = ttk.Treeview(log_lf, columns=cols, show="headings", height=6)
        for c, w in zip(cols, [280, 210, 520], strict=True):
            self.batch_tree.heading(c, text=c)
            self.batch_tree.column(c, width=w, anchor="w")
        self.batch_tree.pack(fill="both", expand=True)

    # ---- TAB 3: PAST RESULTS ----
    def _init_tab_past(self) -> None:
        top = ttk.LabelFrame(self.tab_past, text=" Saved Runs (results/master_results.csv) ", padding=8)
        top.pack(fill="x", padx=10, pady=6)

        self.past_search_var = tk.StringVar(value="")
        self.past_cond_var = tk.StringVar(value="All")
        r = ttk.Frame(top)
        r.pack(fill="x")
        ttk.Label(r, text="Filter (Artisan / Video):").pack(side="left")
        ttk.Entry(r, textvariable=self.past_search_var, width=24).pack(side="left", padx=6)
        self.past_search_var.trace_add("write", lambda *_: self._filter_past_table())
        ttk.Label(r, text="Condition:").pack(side="left", padx=(8, 4))
        cb = ttk.Combobox(r, textvariable=self.past_cond_var, values=["All"] + CONDITION_OPTIONS, state="readonly", width=15)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._filter_past_table())

        ttk.Button(r, text="📊 Open Copy in Excel", command=self._export_past_copy).pack(side="right", padx=4)
        ttk.Button(r, text="📂 Open Results Folder", command=self._open_results_folder).pack(side="right", padx=4)
        ttk.Button(r, text="📂 Open Selected Run", command=self._open_selected_past_run).pack(side="right", padx=4)
        ttk.Button(r, text="🔄 Refresh", command=self._refresh_past_results).pack(side="right", padx=4)

        tbl_lf = ttk.Frame(self.tab_past, padding=(10, 0, 10, 8))
        tbl_lf.pack(fill="both", expand=True)
        cols = ("Timestamp", "Artisan ID", "Condition", "Visit", "Motif", "Video", "Segment", "Engine", "Cycles", "Pace /min", "Active %", "Warnings")
        self.past_tree = ttk.Treeview(tbl_lf, columns=cols, show="headings")
        widths = [125, 130, 95, 85, 50, 160, 80, 155, 65, 70, 65, 180]
        for c, w in zip(cols, widths, strict=True):
            self.past_tree.heading(c, text=c)
            self.past_tree.column(c, width=w, anchor="w" if c in ("Timestamp", "Artisan ID", "Video", "Engine", "Warnings") else "center")
        self.past_tree.pack(fill="both", expand=True)
        self._refresh_past_results()

    # ---- TAB 4: SUPERVISOR MODE ----
    def _init_tab_learn(self) -> None:
        gate = ttk.Frame(self.tab_learn, padding=(10, 8, 10, 2))
        gate.pack(fill="x")
        self.supervisor_unlocked = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            gate,
            text="🔓 Unlock Supervisor Controls (manual counts, validation CSV, and model retraining)",
            variable=self.supervisor_unlocked,
            command=self._toggle_supervisor_lock,
        ).pack(side="left")

        top = ttk.LabelFrame(self.tab_learn, text=" Model Calibration Status ", padding=10)
        top.pack(fill="x", padx=10, pady=4)
        self.learn_stats_var = tk.StringVar(value="Loading knowledge base...")
        ttk.Label(top, textvariable=self.learn_stats_var, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))

        ctrl = ttk.Frame(top)
        ctrl.pack(fill="x")
        ttk.Label(ctrl, text="Epochs:").pack(side="left")
        self.epochs_var = tk.IntVar(value=150)
        self.epochs_spin = ttk.Spinbox(ctrl, from_=40, to=400, increment=20, textvariable=self.epochs_var, width=8)
        self.epochs_spin.pack(side="left", padx=6)
        self.train_btn = ttk.Button(ctrl, text="🔥 RL Calibrate + Backprop Train", style="Accent.TButton", command=self._start_training)
        self.train_btn.pack(side="left", padx=8)
        self.tpl_btn = ttk.Button(ctrl, text="📄 Save CSV Template", command=self._save_validation_template)
        self.tpl_btn.pack(side="right", padx=4)
        self.val_csv_btn = ttk.Button(ctrl, text="📂 Validate Manual Counts CSV...", command=self._start_validation_csv)
        self.val_csv_btn.pack(side="right", padx=4)

        add_lf = ttk.LabelFrame(self.tab_learn, text=" Add Single Manual Count (Fields start blank to prevent accidental saves) ", padding=8)
        add_lf.pack(fill="x", padx=10, pady=4)
        self.man_video_var = tk.StringVar(value="")
        self.man_start_var = tk.StringVar(value="")
        self.man_end_var = tk.StringVar(value="")
        self.man_count_var = tk.StringVar(value="")

        ar = ttk.Frame(add_lf)
        ar.pack(fill="x")
        ttk.Label(ar, text="Video:").pack(side="left")
        self.man_video_combo = ttk.Combobox(ar, textvariable=self.man_video_var, values=list(self.video_combo["values"]), state="readonly", width=28)
        self.man_video_combo.pack(side="left", padx=4)
        ttk.Label(ar, text="Start (s):").pack(side="left", padx=(6, 0))
        self.man_start_entry = ttk.Entry(ar, textvariable=self.man_start_var, width=7)
        self.man_start_entry.pack(side="left", padx=3)
        ttk.Label(ar, text="End (s):").pack(side="left", padx=(6, 0))
        self.man_end_entry = ttk.Entry(ar, textvariable=self.man_end_var, width=7)
        self.man_end_entry.pack(side="left", padx=3)
        ttk.Label(ar, text="Manual Stitches:").pack(side="left", padx=(6, 0))
        self.man_count_entry = ttk.Entry(ar, textvariable=self.man_count_var, width=7)
        self.man_count_entry.pack(side="left", padx=3)
        self.add_man_btn = ttk.Button(ar, text="➕ Save Manual Count & Train", command=self._add_manual_clip)
        self.add_man_btn.pack(side="right", padx=4)

        # Separate Knowledge Base and Validation Summary tables
        kb_lf = ttk.LabelFrame(self.tab_learn, text=" Verified Knowledge Base ", padding=6)
        kb_lf.pack(fill="both", expand=True, padx=10, pady=4)
        cols = ("Clip", "Duration", "Manual Count", "Pace", "Raw Optical Flow")
        self.learn_tree = ttk.Treeview(kb_lf, columns=cols, show="headings", selectmode="extended", height=5)
        for c, w in zip(cols, [280, 100, 120, 110, 260], strict=True):
            self.learn_tree.heading(c, text=c)
            self.learn_tree.column(c, width=w, anchor="w" if c in ("Clip", "Raw Optical Flow") else "center")
        self.learn_tree.pack(fill="both", expand=True)
        self.learn_tree.bind("<Delete>", lambda _e: self._delete_selected_clips())

        val_btns = ttk.Frame(kb_lf)
        val_btns.pack(fill="x", pady=(4, 0))
        self.del_kb_btn = ttk.Button(val_btns, text="🗑️ Delete Selected Entry & Re-Calibrate", command=self._delete_selected_clips)
        self.del_kb_btn.pack(side="right")

        val_lf = ttk.LabelFrame(self.tab_learn, text=" CSV Validation Report (Adaptive Learner never scored on training clips) ", padding=6)
        val_lf.pack(fill="both", expand=True, padx=10, pady=4)
        vcols = ("Engine", "Clips", "Verdict", "Norm. Error %", "ICC(2,1)", "Bias", "Details")
        self.val_tree = ttk.Treeview(val_lf, columns=vcols, show="headings", height=4)
        for c, w in zip(vcols, [190, 60, 150, 95, 80, 75, 330], strict=True):
            self.val_tree.heading(c, text=c)
            self.val_tree.column(c, width=w, anchor="w" if c in ("Engine", "Details") else "center")
        self.val_tree.pack(fill="both", expand=True)

        self._toggle_supervisor_lock()

    # ---- TAB 5: STUDY SETTINGS ----
    def _init_tab_settings(self) -> None:
        box = ttk.LabelFrame(self.tab_settings, text=" Study Protocol Defaults (Recorded with every run) ", padding=12)
        box.pack(fill="x", padx=12, pady=10)

        self.set_engine_var = tk.StringVar(value=str(self.study_settings.get("study_engine", "optical_flow")))
        self.set_ratio_var = tk.StringVar(value=str(self.study_settings.get("movements_per_stitch", 1.0)))
        self.set_ratio_val_var = tk.BooleanVar(value=bool(self.study_settings.get("ratio_validated", False)))
        self.set_pause_var = tk.StringVar(value=str(self.study_settings.get("min_pause_sec", 2.0)))
        self.set_ver_var = tk.StringVar(value=str(self.study_settings.get("version", "1.0")))

        g = ttk.Frame(box)
        g.pack(fill="x")
        ttk.Label(g, text="Pinned Study Engine ID:").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Combobox(g, textvariable=self.set_engine_var, values=list(self.engines.keys()), state="readonly", width=24).grid(row=0, column=1, sticky="w", padx=8)

        ttk.Label(g, text="Minimum Pause Duration (s):").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(g, textvariable=self.set_pause_var, width=12).grid(row=1, column=1, sticky="w", padx=8)

        ttk.Label(g, text="Movements per Stitch Ratio:").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(g, textvariable=self.set_ratio_var, width=12).grid(row=2, column=1, sticky="w", padx=8)

        ttk.Checkbutton(
            g,
            text="Ratio is validated against manual counts (display estimated stitches on Result card)",
            variable=self.set_ratio_val_var,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=6)

        ttk.Label(g, text="Study Settings Version:").grid(row=4, column=0, sticky="w", pady=4)
        ttk.Entry(g, textvariable=self.set_ver_var, width=12).grid(row=4, column=1, sticky="w", padx=8)

        ttk.Button(box, text="💾 Save Study Settings", style="Accent.TButton", command=self._save_study_settings_ui).pack(anchor="w", pady=(10, 0))

    # ---- TAB 6: SETUP CHECK ----
    def _init_tab_diag(self) -> None:
        box = ttk.LabelFrame(self.tab_diag, text=" Engine & Environment Setup Check ", padding=10)
        box.pack(fill="both", expand=True, padx=10, pady=8)

        cols = ("Engine", "Status", "Details", "What to do if unavailable")
        self.diag_tree = ttk.Treeview(box, columns=cols, show="headings", height=8)
        for c, w in zip(cols, [210, 100, 320, 360], strict=True):
            self.diag_tree.heading(c, text=c)
            self.diag_tree.column(c, width=w, anchor="w" if c != "Status" else "center")
        self.diag_tree.pack(fill="both", expand=True, pady=(0, 8))

        self.diag_summary_var = tk.StringVar(value="")
        ttk.Label(box, textvariable=self.diag_summary_var, font=("Consolas", 9), foreground="#444444").pack(anchor="w", pady=(0, 8))

        btn_row = ttk.Frame(box)
        btn_row.pack(fill="x")
        ttk.Button(btn_row, text="🔄 Re-check Engines", command=self._refresh_diagnostics).pack(side="left")
        ttk.Button(btn_row, text="🧪 Run Smoke Self-Test", style="Accent.TButton", command=self._run_self_test).pack(side="right")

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
            pinned = str(self.study_settings.get("study_engine", "optical_flow"))
            for eid, cb in self.engine_checks.items():
                ok, _ = status.get(eid, (False, "Unavailable"))
                lbl = self.engines[eid].label
                if ok:
                    cb.configure(text=lbl, state="normal")
                    self.engine_vars[eid].set(eid == pinned)
                else:
                    self.engine_vars[eid].set(False)
                    cb.configure(text=f"{lbl} [Unavailable]", state="disabled")
            self._sync_study_engine_display()
            self._refresh_diagnostics()
            self._refresh_learning_panel()

        self._safe_after(apply_connected)

    def _sync_study_engine_display(self) -> None:
        eid = str(self.study_settings.get("study_engine", "optical_flow"))
        eng = self.engines.get(eid)
        lbl = eng.label if eng else eid
        ok, _ = self.engine_status.get(eid, (True, ""))
        suffix = "" if ok else " [Unavailable — choose another in Study Settings]"
        self.study_eng_lbl_var.set(f"Pinned Study Engine: {lbl} (v{self.study_settings.get('version', '1.0')}){suffix}")

    def _toggle_advanced_engines(self) -> None:
        if self.adv_engines_var.get():
            self.adv_eng_frame.pack(fill="x", pady=(4, 0))
        else:
            self.adv_eng_frame.pack_forget()
            pinned = str(self.study_settings.get("study_engine", "optical_flow"))
            for eid, var in self.engine_vars.items():
                ok, _ = self.engine_status.get(eid, (False, ""))
                var.set(ok and eid == pinned)

    def _save_study_settings_ui(self) -> None:
        try:
            ratio = float(self.set_ratio_var.get())
            pause_s = float(self.set_pause_var.get())
            if ratio <= 0 or pause_s < 0.2:
                raise ValueError("Ratio must be > 0 and minimum pause >= 0.2s.")
            updated = cv_library.save_study_settings({
                "study_engine": self.set_engine_var.get(),
                "movements_per_stitch": ratio,
                "ratio_validated": bool(self.set_ratio_val_var.get()),
                "min_pause_sec": pause_s,
                "version": self.set_ver_var.get().strip() or "1.0",
            })
            self.study_settings = updated
            self._sync_study_engine_display()
            if not self.adv_engines_var.get():
                pinned = updated["study_engine"]
                for eid, var in self.engine_vars.items():
                    ok, _ = self.engine_status.get(eid, (False, ""))
                    var.set(ok and eid == pinned)
            messagebox.showinfo("Study Settings Saved", f"Study engine: {updated['study_engine']} (v{updated['version']})")
        except Exception as exc:
            self._show_error("Invalid Study Settings", exc)

    def _refresh_run_button_state(self) -> None:
        ready_meta = bool(self.cond_var.get().strip() and self.motif_var.get().strip() and self.visit_var.get().strip())
        if ready_meta:
            self.meta_hint_var.set("Session details confirmed.")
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
            title="Select Video Clip",
            initialdir=str(APP_ROOT / "videos"),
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
        # Clear session details first so stale values from previous video never leak
        self.aid_var.set("")
        self.cond_var.set("")
        self.motif_var.set("")
        self.visit_var.set("")
        try:
            info = cv_library.probe_video(path)
            self.current_duration = float(info.duration_sec)
            self.current_dims = (int(info.width), int(info.height))

            # Default to whole video
            self.start_scale.configure(from_=0.0, to=max(1.0, self.current_duration))
            self.end_scale.configure(from_=0.0, to=max(1.0, self.current_duration))
            self._reset_whole_segment(update_prev=False)

            meta = cv_library.parse_video_metadata(path)
            if meta.get("artisan_id"):
                self.aid_var.set(meta["artisan_id"])
            if meta.get("condition"):
                self.cond_var.set(meta["condition"])
            if meta.get("motif"):
                self.motif_var.set(meta["motif"])
            if meta.get("visit"):
                self.visit_var.set(meta["visit"])

            # Restore saved camera crop if available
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
        cw = max(640, self.preview_canvas.winfo_width() or 640)
        ch = max(280, self.preview_canvas.winfo_height() or 300)

        def worker():
            try:
                from PIL import Image, ImageTk
                rgb = cv_library.render_preview(
                    vpath, at_sec=at_sec, roi_bounds=roi, use_yolo_overlay=use_yolo, max_width=720
                )
                if rgb is None:
                    return
                img = Image.fromarray(rgb)
                img.thumbnail((cw, ch))

                def apply():
                    self._preview_photo = ImageTk.PhotoImage(img)
                    self.preview_canvas.delete("all")
                    iw, ih = img.size
                    ox = max(0, (self.preview_canvas.winfo_width() - iw) // 2)
                    oy = max(0, (self.preview_canvas.winfo_height() - ih) // 2)
                    self._preview_img_rect = (ox, oy, iw, ih)
                    self.preview_canvas.create_image(ox, oy, anchor="nw", image=self._preview_photo)
                self._safe_after(apply)
            except Exception as exc:
                err_msg = str(exc)
                err_tb = traceback.format_exc()
                APP_LOGGER.warning("Preview failed: %s\n%s", err_msg, err_tb)
                self._safe_after(lambda m=err_msg: self.status_var.set(f"Preview error: {m}"))

        threading.Thread(target=worker, daemon=True).start()

    def _selected_engines(self) -> List[str]:
        if self.adv_engines_var.get():
            return [eid for eid, var in self.engine_vars.items() if var.get()]
        pinned = str(self.study_settings.get("study_engine", "optical_flow"))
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
        ratio = float(self.study_settings.get("movements_per_stitch", 1.0))
        min_pause = float(self.study_settings.get("min_pause_sec", 2.0))
        meta = {
            "artisan_id": self.aid_var.get().strip() or "UNLABELLED",
            "condition": self.cond_var.get(),
            "motif": self.motif_var.get(),
            "visit": self.visit_var.get(),
            "observer": "",
            "observer_minutes": "",
            "notes": "",
        }
        vpath = self.current_video

        def worker():
            try:
                res = cv_library.analyze_clip(
                    vpath,
                    start_sec=st_s,
                    end_sec=en_s,
                    roi_bounds=roi,
                    engine_ids=selected,
                    min_pause_sec=min_pause,
                    movements_per_stitch=ratio,
                    save_results=True,
                    meta=meta,
                    progress=self._set_status,
                    cancel_event=self._cancel_event,
                )
                self.after(0, lambda r=res: self._display_clip_outcomes(r))
            except InterruptedError:
                self.after(0, lambda: self.status_var.set("Analysis cancelled."))
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self.after(0, lambda m=err_msg, t=err_tb: self._show_error("Analysis Error", m, t))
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
                self.res_tree.insert("", "end", values=(
                    o["label"], "OK", s["movement_cycles"], s["active_pace_per_min"],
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
            eng_name = best_out["label"]
            if best_out["engine_id"] == "adaptive_learner" and not det.get("is_calibrated", False):
                eng_name = f"{eng_name} — Uncalibrated (Baseline)"
            self.uni_lf.configure(text=f" Movement cycles ({eng_name}) ")
            self.unified_count_var.set(f"{bs['movement_cycles']} movement cycles")

            ratio = float(self.study_settings.get("movements_per_stitch", 1.0))
            if self.study_settings.get("ratio_validated") and ratio > 0:
                est_st = round(bs["movement_cycles"] / ratio, 1)
                self.unified_stitch_var.set(f"Estimated stitches: {est_st} (validated ratio {ratio:.2f}x)")
            else:
                self.unified_stitch_var.set("")

            self.unified_sub_var.set(
                f"Active Pace: {bs['active_pace_per_min']} /min  |  Active: {bs['active_pct']}%  |  Pauses: {bs['n_pauses']}"
            )
        else:
            self.uni_lf.configure(text=" Movement cycles ")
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
        self.open_run_btn.configure(state="normal" if self._last_run_dir else "disabled")
        self._render_chart(res["outcomes"])
        self._refresh_past_results()
        self._set_status(1.0, f"Saved to {res.get('run_dir')}")

    def _open_last_run_dir(self) -> None:
        if self._last_run_dir and Path(self._last_run_dir).exists():
            os.startfile(self._last_run_dir)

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
        ax.set_ylabel("Cumulative Cycles", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        if plotted:
            ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()

        self._chart_canvas = FigureCanvasTkAgg(fig, master=self.chart_lf)
        self._chart_canvas.draw()
        self._chart_canvas.get_tk_widget().pack(fill="both", expand=True)

    # ---- BATCH HANDLERS ----
    def _browse_batch_dir(self) -> None:
        d = filedialog.askdirectory(initialdir=self.batch_dir_var.get())
        if d:
            self.batch_dir_var.set(d)
            self._scan_batch_folder()

    def _scan_batch_folder(self) -> None:
        folder = self.batch_dir_var.get()
        selected = self._selected_engines() or [str(self.study_settings.get("study_engine", "optical_flow"))]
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
                self.after(0, apply)
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self.after(0, lambda m=err_msg, t=err_tb: self._show_error("Scan Error", m, t))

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
        v_motif = tk.StringVar(value=item.get("motif", ""))

        f = ttk.Frame(dlg, padding=12)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Artisan ID:").grid(row=0, column=0, sticky="w", pady=4)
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
                "visit": item.get("visit", ""),
                "condition": item.get("condition", ""),
                "motif": item.get("motif", ""),
            }
            for item in self._batch_scan_rows.values()
        }
        for r in self.batch_tree.get_children():
            self.batch_tree.delete(r)

        self._set_busy(True)
        ratio = float(self.study_settings.get("movements_per_stitch", 1.0))
        min_pause = float(self.study_settings.get("min_pause_sec", 2.0))

        def on_row(d: dict):
            self.after(0, lambda row=d: self.batch_tree.insert("", "end", values=(row["video"], row["status"], row["cycles"])))

        def worker():
            try:
                out = cv_library.batch_analyze_folder(
                    folder,
                    engine_ids=selected,
                    skip_existing=skip,
                    min_pause_sec=min_pause,
                    movements_per_stitch=ratio,
                    meta_overrides=overrides,
                    progress=self._set_status,
                    on_video_done=on_row,
                    cancel_event=self._cancel_event,
                )
                def update_ui():
                    self._refresh_past_results()
                    title = "Batch Cancelled" if out.get("cancelled") else "Batch Complete"
                    messagebox.showinfo(
                        title,
                        f"Processed: {out['processed']} | Skipped: {out['skipped']} | Errors: {out['errors']}",
                    )
                self.after(0, update_ui)
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self.after(0, lambda m=err_msg, t=err_tb: self._show_error("Batch Error", m, t))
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
            if q:
                hay = f"{row.get('artisan_id', '')} {row.get('video_file', '')} {row.get('engine_label', '')}".lower()
                if q not in hay:
                    continue
            seg = f"{row.get('segment_start_sec', 0)}-{row.get('segment_end_sec', '')}s"
            self.past_tree.insert("", "end", values=(
                row.get("run_timestamp", ""),
                row.get("artisan_id", ""),
                row.get("condition", ""),
                row.get("visit", ""),
                row.get("motif", ""),
                row.get("video_file", ""),
                seg,
                row.get("engine_label", ""),
                row.get("movement_cycles", ""),
                row.get("active_pace_per_min", ""),
                row.get("active_pct", ""),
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
        rdir = APP_ROOT / "results"
        rdir.mkdir(parents=True, exist_ok=True)
        os.startfile(str(rdir))

    def _export_past_copy(self) -> None:
        from tmbench import config
        if not config.MASTER_CSV.exists():
            messagebox.showinfo("No Results Yet", "No master_results.csv file exists yet.")
            return
        exp_dir = config.RESULTS_DIR / "exports"
        exp_dir.mkdir(parents=True, exist_ok=True)
        dest = exp_dir / f"master_results_copy_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        shutil.copy2(config.MASTER_CSV, dest)
        os.startfile(str(dest))

    # ---- SUPERVISOR MODE HANDLERS ----
    def _toggle_supervisor_lock(self) -> None:
        st = "normal" if self.supervisor_unlocked.get() else "disabled"
        for w in (
            self.epochs_spin, self.train_btn, self.tpl_btn, self.val_csv_btn,
            self.man_video_combo, self.man_start_entry, self.man_end_entry,
            self.man_count_entry, self.add_man_btn, self.del_kb_btn,
        ):
            w.configure(state=st if w is not self.man_video_combo else ("readonly" if st == "normal" else "disabled"))

    def _refresh_learning_panel(self) -> None:
        st = cv_library.get_learner_status()
        if st.get("registry_error"):
            self.learn_stats_var.set(f"Knowledge Base Warning: {st['registry_error']}")
        else:
            status_lbl = (
                "Fine-Tuned" if st.get("is_calibrated") else
                ("PyTorch unavailable (Baseline)" if not st.get("torch_loaded") else "Uncalibrated (Baseline)")
            )
            mae = st["latest_mae"] if st["latest_mae"] is not None else "N/A"
            nmae = f"{st['latest_nmae_pct']}%" if st["latest_nmae_pct"] is not None else "N/A"
            self.learn_stats_var.set(
                f"Verified Clips: {st['n_clips']}   |   Status: {status_lbl}   |   Training MAE: {mae}   |   Norm. Error: {nmae}"
            )
        self._learn_row_indices.clear()
        for r in self.learn_tree.get_children():
            self.learn_tree.delete(r)
        for idx, rec in enumerate(st["registry"]):
            f = rec.get("features", {})
            dur = float(f.get("duration_sec", 0.0))
            ref = float(rec.get("reference_count", 0.0))
            pace = ref / (dur / 60.0) if dur > 0 else 0.0
            iid = self.learn_tree.insert("", "end", values=(
                f"{rec.get('video_file')} [{rec.get('clip_label')}]",
                f"{dur:.1f}s",
                f"{ref}",
                f"{pace:.1f}/min",
                f"{f.get('of_raw_count', 0):.0f}",
            ))
            self._learn_row_indices[iid] = idx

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

    def _delete_selected_clips(self) -> None:
        if self._busy or not self.supervisor_unlocked.get():
            return
        sel = self.learn_tree.selection()
        indices = [self._learn_row_indices[iid] for iid in sel if iid in self._learn_row_indices]
        if not indices:
            messagebox.showinfo("Select Entry", "Select one or more rows in Verified Knowledge Base to delete.")
            return
        names = [str(self.learn_tree.item(iid, "values")[0]) for iid in sel if iid in self._learn_row_indices]
        preview = "\n".join(f"• {n}" for n in names[:5])
        if not messagebox.askyesno("Delete Knowledge Base Entries", f"Delete {len(indices)} entry(s) and re-calibrate?\n\n{preview}"):
            return

        epochs = int(self.epochs_var.get() or 150)
        self._set_busy(True)

        def worker():
            try:
                res = cv_library.delete_ground_truth_and_train(indices, epochs=epochs, progress=self._set_status)
                def done():
                    self._refresh_learning_panel()
                    if not res.get("ok"):
                        messagebox.showwarning("Delete Notice", str(res.get("error")))
                    elif res.get("n_samples", 0) == 0:
                        messagebox.showinfo("Knowledge Base Updated", f"Deleted {len(indices)} entry(s). Knowledge base is now empty.")
                    else:
                        messagebox.showinfo("Deleted & Re-Calibrated", f"Remaining clips: {res['n_samples']} | MAE: {res.get('mae')} | Norm. Error: {res.get('nmae_pct')}%")
                self.after(0, done)
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self.after(0, lambda m=err_msg, t=err_tb: self._show_error("Delete Error", m, t))
            finally:
                self._set_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    def _start_training(self) -> None:
        if self._busy or not self.supervisor_unlocked.get():
            return
        if not messagebox.askyesno("Confirm Retraining", "Re-calibrate the PyTorch model on all Verified Knowledge Base clips?"):
            return
        epochs = int(self.epochs_var.get() or 150)
        self._set_busy(True)

        def worker():
            try:
                res = cv_library.train_adaptive_model(epochs=epochs, progress_callback=self._set_status)
                def done():
                    self._refresh_learning_panel()
                    if res.get("ok"):
                        messagebox.showinfo(
                            "Calibration Complete",
                            f"Training MAE: {res['mae']} | Norm. Error: {res['nmae_pct']}% across {res['n_samples']} clips.",
                        )
                    else:
                        messagebox.showwarning("Training Notice", str(res.get("error")))
                self.after(0, done)
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self.after(0, lambda m=err_msg, t=err_tb: self._show_error("Training Error", m, t))
            finally:
                self._set_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    def _add_manual_clip(self) -> None:
        if self._busy or not self.supervisor_unlocked.get():
            return
        vname = self.man_video_var.get().strip()
        vpath = next((Path(p) for p in cv_library.list_local_videos() if Path(p).name == vname), None)
        if not vpath or not vpath.exists():
            messagebox.showwarning("No Video", "Please select a video file.")
            return
        try:
            st_s = parse_time_input(self.man_start_var.get())
            en_s = parse_time_input(self.man_end_var.get())
            cnt = float(self.man_count_var.get().strip())
            if st_s >= en_s or cnt <= 0:
                raise ValueError("Start must be < End and manual stitch count must be > 0.")
        except ValueError as exc:
            messagebox.showwarning("Invalid Manual Entry", str(exc))
            return

        if not messagebox.askyesno("Confirm Save & Train", f"Save {vpath.name} ({st_s:.0f}s-{en_s:.0f}s) = {cnt} stitches and re-calibrate?"):
            return

        epochs = int(self.epochs_var.get() or 150)
        self._set_busy(True)

        def worker():
            try:
                res = cv_library.add_manual_clip_and_train(
                    vpath, st_s, en_s, cnt, epochs=epochs, progress=self._set_status
                )
                def done():
                    self._refresh_learning_panel()
                    self.man_start_var.set("")
                    self.man_end_var.set("")
                    self.man_count_var.set("")
                    messagebox.showinfo(
                        "Saved & Re-Calibrated",
                        f"Saved {vpath.name} ({st_s:.0f}s-{en_s:.0f}s) = {cnt} stitches.\n"
                        f"Training MAE: {res.get('mae')} | Error: {res.get('nmae_pct')}%",
                    )
                self.after(0, done)
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self.after(0, lambda m=err_msg, t=err_tb: self._show_error("Calibration Error", m, t))
            finally:
                self._set_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    def _start_validation_csv(self) -> None:
        if self._busy or not self.supervisor_unlocked.get():
            return
        p = filedialog.askopenfilename(title="Select Manual Counts CSV", filetypes=[("CSV files", "*.csv")])
        if not p:
            return
        selected = [eid for eid, (ok, _) in self.engine_status.items() if ok] or ["optical_flow"]
        self._set_busy(True)

        def worker():
            try:
                res = cv_library.validate_manual_csv(p, engine_ids=selected, progress=self._set_status, cancel_event=self._cancel_event)
                def done():
                    self._refresh_learning_panel()
                    for row in self.val_tree.get_children():
                        self.val_tree.delete(row)
                    for s in res.get("summary", []):
                        self.val_tree.insert("", "end", values=(
                            s.get("Engine", ""),
                            s.get("Clips", 0),
                            s.get("Verdict", ""),
                            s.get("Normalized Error %", ""),
                            s.get("ICC(2,1) Agreement", ""),
                            s.get("Bias", ""),
                            s.get("Reasons", ""),
                        ))
                    messagebox.showinfo("Validation Done", f"Evaluated {len(res.get('rows', []))} engine-clip runs.")
                self.after(0, done)
            except InterruptedError:
                self.after(0, lambda: self.status_var.set("Validation cancelled."))
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self.after(0, lambda m=err_msg, t=err_tb: self._show_error("Validation Error", m, t))
            finally:
                self._set_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    # ---- SETUP CHECK HANDLERS ----
    def _refresh_diagnostics(self) -> None:
        info = cv_library.connect(APP_ROOT, verify_imports=True)
        status = cv_library.get_engine_status()
        self.engine_status = status

        for r in self.diag_tree.get_children():
            self.diag_tree.delete(r)

        hints = {
            "optical_flow": "Built-in via OpenCV. Re-run Setup_Environment.bat if missing.",
            "yolo11_pose": "Run Setup_Environment.bat and setup_models.py, or allow PyTorch in Windows App Control.",
            "hand_landmarks": "Run setup_models.py to download hand_landmarker.task.",
            "repnet_torch": "Run setup_models.py and allow PyTorch in Windows App Control.",
            "adaptive_learner": "Allow PyTorch in Windows App Control; train in Supervisor Mode.",
            "transrac_official": "Optional: download TransRAC checkpoint to models/transrac.",
        }
        for eid, (ok, msg) in status.items():
            label = self.engines[eid].label if eid in self.engines else eid
            fix = "Nothing needed" if ok else hints.get(eid, "Run Setup_Environment.bat and setup_models.py.")
            self.diag_tree.insert("", "end", values=(label, "Ready" if ok else "Unavailable", msg, fix))

        vers = info.get("versions", {})
        self.diag_summary_var.set(
            f"Folder: {info['app_dir']}  |  Packages: OpenCV {vers.get('cv2', 'missing')}, "
            f"PyTorch {vers.get('torch', 'missing')}, YOLO {vers.get('ultralytics', 'missing')}, MediaPipe {vers.get('mediapipe', 'missing')}"
        )

    def _run_self_test(self) -> None:
        if self._busy:
            return
        self._set_busy(True)

        def worker():
            try:
                import tempfile
                from tmbench.synth import make_video
                self._set_status(0.2, "Generating synthetic 1 Hz test clip...")
                with tempfile.TemporaryDirectory() as td:
                    vp = Path(td) / "selftest.mp4"
                    true_cnt = make_video(vp, hz=1.0)
                    avail = [eid for eid in ("optical_flow", "yolo11_pose", "repnet_torch", "adaptive_learner")
                             if self.engine_status.get(eid, (False, ""))[0]]
                    res = cv_library.analyze_clip(
                        vp, 0.0, None,
                        engine_ids=avail or ["optical_flow"],
                        save_results=False,
                        progress=self._set_status,
                        cancel_event=self._cancel_event,
                    )
                    lines = [f"Self-Test True Cycles: {true_cnt:.1f}"]
                    for o in res["outcomes"]:
                        if o.get("ok"):
                            lines.append(f"  OK  {o['label']}: {o['summary']['movement_cycles']} cycles")
                        else:
                            lines.append(f"  ERR {o['label']}: {o.get('error')}")
                msg = "\n".join(lines)
                self.after(0, lambda m=msg: messagebox.showinfo("CV Self-Test Complete", m))
            except InterruptedError:
                self.after(0, lambda: self.status_var.set("Self-test cancelled."))
            except Exception as exc:
                err_msg, err_tb = str(exc), traceback.format_exc()
                self.after(0, lambda m=err_msg, t=err_tb: self._show_error("Self-Test Error", m, t))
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
    parser.add_argument("--engines", nargs="+", default=["yolo11_pose", "optical_flow", "adaptive_learner"], help="Engine IDs.")
    args = parser.parse_args()

    if args.test_cv or args.clip or args.batch:
        return _run_cli(args)

    app = InSightEngineApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
