"""The Qt lab: windows and screens, keys, timers, and the one shutdown path.

Two host windows. 'split' (default with two screens): the audience view fullscreen on the projector, the presenter
console fullscreen on the laptop. 'single' (one screen): console as a sidebar next to the audience view. Neither needs
a title bar (Pop Shell may hide them): windows open fullscreen on their screen; F11 / F2 / F3 change that at runtime.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import sys
import time

KEYMAP = [("1", ("mode", "prediction")), ("2", ("mode", "flight")), ("3", ("pause",)), ("Space", ("pause",)),
          ("4", ("reset",)), ("5", ("preset", "Heavy payload")), ("6", ("preset", "Heavy drone")),
          ("7", ("preset", "Fast (2x)")), ("8", ("preset", "Everything OOD")), ("0", ("normal",)), ("C", ("clip",)),
          ("Right", ("story", 1)), ("PgDown", ("story", 1)), ("Left", ("story", -1)), ("PgUp", ("story", -1))]
LAPTOP_PREFIXES = ("eDP", "LVDS", "DSI")


def xcb_missing():
    """Qt >= 6.5 aborts (uncatchably) if libxcb-cursor is missing; check before creating the QApplication."""
    if os.environ.get("QT_QPA_PLATFORM", "xcb").split(":")[0] != "xcb" or not os.environ.get("DISPLAY"):
        return False
    import ctypes.util
    return ctypes.util.find_library("xcb-cursor") is None


def run(a):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")          # before anything imports PyOpenGL (mujoco.egl needs it)
    if xcb_missing():
        print("ood_lab_qt: Qt needs the system library libxcb-cursor0 to open windows on X11:\n"
              "    sudo apt install libxcb-cursor0\n(the fallback app still works: python demo/ood_lab.py)", flush=True)
        sys.exit(2)
    from shutdown import Shutdown
    shutdown = Shutdown().install()
    from PySide6 import QtGui, QtWidgets
    from qtlab.theme import FONT
    qapp = QtWidgets.QApplication(sys.argv[:1]); qapp.setApplicationName("Meta-L OOD lab")
    if FONT in QtGui.QFontDatabase.families():
        qapp.setFont(QtGui.QFont(FONT, 10))
    if a.profile_ui:                                            # test aid: cProfile of the UI process, dumped at exit
        import cProfile
        a._prof = cProfile.Profile(); a._prof.enable()
    LabApp(a, qapp, shutdown)
    qapp.exec()


def _qt():
    from PySide6 import QtCore, QtGui, QtWidgets
    return QtCore, QtGui, QtWidgets


class LabApp:
    def __init__(self, a, qapp, shutdown):
        QtCore, QtGui, QtWidgets = _qt()
        import pyqtgraph as pg
        from qtlab.theme import THEMES
        from qtlab.recorder import WindowRecorder
        self.a, self.qapp, self.shutdown = a, qapp, shutdown
        self.theme = THEMES[a.theme]
        self.t_start = time.time()
        self.screens = self._pick_screens()
        aud = self.screens["audience"]
        self.S = a.ui_scale or float(min(max(aud.geometry().height() / 1080.0, 0.8), 1.6))
        qapp.setStyleSheet(self.theme.qss(self.S))
        pg.setConfigOptions(antialias=True)
        import lab as lab_mod
        from MetaL.config import RobotConfig
        self.cfg = RobotConfig.from_json(a.config) if a.config else RobotConfig()
        self.ranges = lab_mod.load_ranges()
        self.recorder = WindowRecorder(a.rec_dir, fps=a.rec_fps)
        self.store = self.renderer = self.init = None
        self.audience = self.console = None
        self.layout = a.layout if a.layout != "auto" else ("split" if self.screens["console"] is not aud else "single")
        self.fullscreen = not a.windowed
        self.stats = dict(frames=0, render_s=0.0, plots=0, plots_s=0.0, gaps=[], last_poll=None, bye=None)
        self.quitting = False; self.exit_code = 0
        # ---------------------------------------------------------------- sim process
        ctx = mp.get_context("spawn")
        self.cmd_q, self.out_q = ctx.Queue(), ctx.Queue(maxsize=240)
        live = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        opts = dict(live_dir=live, metal_root=os.path.abspath(a.metal_root), results=a.results, seed=a.seed,
                    config=a.config, tour=a.tour, script=a.script, clip=a.clip == "on")
        from qtlab.sim_worker import worker_main
        self.proc = ctx.Process(target=worker_main, args=(opts, self.cmd_q, self.out_q), daemon=True, name="ood_lab_sim")
        self.proc.start()
        print(f"ood_lab_qt: sim process pid {self.proc.pid}; layout {self.layout}; audience screen "
              f"{aud.name() or '0'}; console screen {self.screens['console'].name() or '0'}", flush=True)
        # ---------------------------------------------------------------- host windows (loading pages first)
        self.hosts = [self._host("Meta-L OOD lab — audience"), self._host("Meta-L OOD lab — presenter console")]
        for h in self.hosts:
            lab_ = QtWidgets.QLabel("Meta-L OOD lab\n\nloading the trained models…"); lab_.setObjectName("h1")
            lab_.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter); h.layout().addWidget(lab_); h.loading = lab_
        self._place_all()
        # ---------------------------------------------------------------- timers
        self.timers = {}
        self._timer("poll", 10, self.poll)
        self._timer("signals", 100, self.check_shutdown)

    # ================================================================== windows
    def _host(self, title):
        QtCore, QtGui, QtWidgets = _qt()
        app = self

        class Host(QtWidgets.QWidget):
            def closeEvent(self, e):                             # closing any window quits the app (gracefully)
                e.ignore(); app.shutdown.request("window closed")

        h = Host(); h.setWindowTitle(title)
        lay = QtWidgets.QHBoxLayout(h); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        for keys, action in KEYMAP:
            sc = QtGui.QShortcut(QtGui.QKeySequence(keys), h); sc.activated.connect(lambda action=action: self.send(*action))
        for keys, fn in (("9", self.toggle_record), ("T", self.toggle_theme), ("F11", self.toggle_fullscreen),
                         ("F2", self.swap_screens), ("F3", self.toggle_layout), ("Ctrl+Q", lambda: self.shutdown.request("Ctrl+Q"))):
            sc = QtGui.QShortcut(QtGui.QKeySequence(keys), h); sc.activated.connect(fn)
        return h

    def _pick_screens(self):
        scr = self.qapp.screens()
        by_name = {s.name(): s for s in scr}

        def pick(spec, default):
            if spec is None:
                return default
            if spec.isdigit() and int(spec) < len(scr):
                return scr[int(spec)]
            return by_name.get(spec, default)

        laptop = next((s for s in scr if s.name().startswith(LAPTOP_PREFIXES)), self.qapp.primaryScreen())
        other = next((s for s in scr if s is not laptop), laptop)
        return dict(audience=pick(self.a.audience_screen, other), console=pick(self.a.console_screen, laptop))

    def _place(self, w, screen):
        w.winId()
        if w.windowHandle() is not None:
            w.windowHandle().setScreen(screen)
        w.setGeometry(screen.availableGeometry())
        if self.fullscreen:
            w.showFullScreen()
        else:
            w.showMaximized()

    def _place_all(self):
        aud, con = self.hosts
        if self.layout == "split":
            self._place(aud, self.screens["audience"]); self._place(con, self.screens["console"])
        else:
            con.hide(); self._place(aud, self.screens["audience"])

    def compose(self):
        """(Re)build the console for the current layout and put both views into their host windows."""
        from qtlab.console import Console
        aud, con = self.hosts
        if self.console is not None:
            self.console.setParent(None); self.console.deleteLater()
        if getattr(self, "_console_scroll", None) is not None:
            self._console_scroll.setParent(None); self._console_scroll.deleteLater(); self._console_scroll = None
        self.console = Console(self, wide=self.layout == "split")
        if self.layout == "split":
            con.layout().addWidget(self.console)
            aud.layout().addWidget(self.audience)
        else:
            QtCore, _, QtWidgets = _qt()
            sc = QtWidgets.QScrollArea(); sc.setWidget(self.console); sc.setWidgetResizable(True)
            sc.setFrameShape(QtWidgets.QFrame.Shape.NoFrame); sc.setFixedWidth(int(440 * self.S))
            sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self._console_scroll = sc
            aud.layout().addWidget(sc); aud.layout().addWidget(self.audience, 1)
        self._place_all()
        self.console.sync()

    # ================================================================== sim process I/O
    def send(self, cmd, *args, **kw):
        if self.store is not None and not self.quitting:
            self.cmd_q.put(("act", cmd, args, kw))

    def poll(self):
        now = time.time()
        if self.stats["last_poll"] is not None and now - self.t_start > 3.0:
            self.stats["gaps"].append(now - self.stats["last_poll"])
        self.stats["last_poll"] = now
        end = time.perf_counter() + 0.006; flags = set()
        while time.perf_counter() < end:
            try:
                kind, msg = self.out_q.get_nowait()
            except queue.Empty:
                break
            if kind == "snap" and self.store is not None:
                flags |= self.store.apply(msg)
            elif kind == "init":
                self._on_init(msg)
            elif kind == "error":
                print("ood_lab_qt: the sim process failed to start:\n" + msg, flush=True)
                self.exit_code = 1; self.shutdown.request("sim process error")
            elif kind == "bye":
                self.stats["bye"] = msg
        if self.store is None or self.store.snap is None:
            return
        st = self.store
        if "reset" in flags:
            self.reset_camera(); self.audience.err.rebuild(st); self.audience.mass.rebuild(st); self._titles()
        if "version" in flags or "reset" in flags:
            self.console.sync(); self._banner()
        for text, level in st.toasts:
            self.console.show_toast(text, level)
        st.toasts.clear()
        for c in st.ui_cmds:
            if c == "record":
                self.toggle_record()
        st.ui_cmds.clear()

    def _on_init(self, init):
        from qtlab.state import Store
        from qtlab.render3d import SceneRenderer
        self.init = init; self.store = Store(init)
        mw = max(s.geometry().width() for s in self.qapp.screens()); mh = max(s.geometry().height() for s in self.qapp.screens())
        self.renderer = SceneRenderer(init, mw, mh)
        print(f"ood_lab_qt: models loaded after {time.time() - self.t_start:.1f} s; 3D renderer {self.renderer.backend} "
              f"(offscreen {mw}x{mh})", flush=True)
        for h in self.hosts:
            h.loading.setParent(None); h.loading.deleteLater()
        self.audience = AudienceView(self)
        self.compose()
        self._timer("render", int(1000 / self.a.fps), self.render_frame)
        self._timer("plots", 80, self.refresh_plots)               # 12.5 Hz: plenty for a 30 s window
        self._timer("record", int(1000 / self.a.rec_fps), self.record_frame)
        if self.a.snap_dir:
            os.makedirs(self.a.snap_dir, exist_ok=True); self._timer("snapshots", int(1000 * self.a.snap_every), self.save_screens)

    def _timer(self, name, ms, fn):
        QtCore, _, _ = _qt()
        t = QtCore.QTimer(); t.setTimerType(QtCore.Qt.TimerType.PreciseTimer); t.timeout.connect(fn); t.start(ms)
        self.timers[name] = t

    # ================================================================== periodic work
    def render_frame(self):
        if self.audience is None or self.store.snap is None:
            return
        t = time.perf_counter(); self.audience.view3d.frame()
        self.stats["frames"] += 1; self.stats["render_s"] += time.perf_counter() - t
        self.stats.setdefault("t_first_frame", time.time())

    def refresh_plots(self):
        if self.audience is None or self.store is None or self.store.snap is None:
            return
        t = time.perf_counter(); st = self.store
        self.audience.err.refresh(st); self.audience.mass.refresh(st); self.audience.rank.refresh(st)
        self.audience.gauges.refresh(); self.console.tick()
        if self.console.gauges is not None:
            self.console.gauges.refresh()
        self.stats["plots"] += 1; self.stats["plots_s"] += time.perf_counter() - t

    def record_frame(self):
        if self.recorder.on and not self.recorder.frame(self.audience):
            path, secs, n = self.recorder.stop()
            print(f"ood_lab_qt: recording stopped ({self.recorder.error}); kept {n} frames -> {path}", flush=True)
            self.console.show_toast(f"recording stopped: {self.recorder.error}", "bad"); self.console.sync()

    def save_screens(self):
        """Test aid (--snap-dir): save both windows as PNG."""
        el = time.time() - self.t_start
        for i, h in enumerate(self.hosts):
            if h.isVisible():
                h.grab().save(os.path.join(self.a.snap_dir, f"{'audience' if i == 0 else 'console'}_{el:05.1f}s.png"))

    # ================================================================== actions owned by the UI
    def toggle_record(self):
        if self.store is None:
            return
        if self.recorder.on:
            path, secs, n = self.recorder.stop()
            msg = f"saved {secs:.0f} s, {n} frames -> {path}"; print("ood_lab_qt: recording " + msg, flush=True)
            self.console.show_toast(msg, "good", 10)
        else:
            try:
                path = self.recorder.start(); print(f"ood_lab_qt: recording -> {path}", flush=True)
                self.console.show_toast("● REC  " + path, "bad", 4)
            except Exception as e:                               # noqa: BLE001
                print(f"ood_lab_qt: recording unavailable: {e}", flush=True); self.console.show_toast(str(e), "bad")
        self.console.sync()

    def toggle_theme(self):
        from qtlab.theme import THEMES
        self.theme = THEMES["light" if self.theme.name == "dark" else "dark"]
        self.qapp.setStyleSheet(self.theme.qss(self.S))
        if self.audience is not None:
            for p in (self.audience.err, self.audience.mass):
                p.apply_theme(); p.rebuild(self.store)
            self.refresh_plots(); self.console.sync()
            for w in (self.audience, self.console):
                w.update()

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen; self._place_all()

    def swap_screens(self):
        s = self.screens; s["audience"], s["console"] = s["console"], s["audience"]; self._place_all()
        if self.renderer is not None:
            self.reset_camera()

    def toggle_layout(self):
        if self.audience is None:
            return
        self.layout = "single" if self.layout == "split" else "split"
        self.compose(); self.reset_camera()

    def reset_camera(self):
        if self.renderer is not None and self.store is not None:
            v = self.audience.view3d
            self.renderer.reset_camera(self.store.mode, self.init["flight_rows"], v.width(), v.height())

    def _titles(self):
        a, flight = self.audience, self.store.mode == "flight"
        a.err_card.title.setText("POSITION TRACKING ERROR (cm)  ·  scaled to the models still tracking  ·  "
                                 "▲ off scale  ·  ✗ crash, ribbon = down" if flight else
                                 "PREDICTION ERROR OVER TIME  ·  rolling 2 s, normalised, log scale")
        a.rank_card.title.setText(("RANKING  ·  RMSE while flying" if flight else "RANKING  ·  error now (2 s)")
                                  + "  ·  click a row to hide / show")

    def _banner(self):
        sto = self.store.snap["story"]; b = self.audience.banner
        if sto and sto["active"]:
            b.setText(f"<span style='color:{self.theme.accent}'><b>{sto['i'] + 1} / {sto['n']}  {sto['title']}</b></span>"
                      f"&nbsp;&nbsp;{sto['caption']}"); b.show()
        else:
            b.hide()

    # ================================================================== shutdown
    def check_shutdown(self):
        if self.a.max_seconds and time.time() - self.t_start > self.a.max_seconds and not self.shutdown.requested:
            self.shutdown.request(f"--max-seconds {self.a.max_seconds:g}")
        if not self.proc.is_alive() and not self.shutdown.requested:
            print(f"ood_lab_qt: the sim process exited unexpectedly (code {self.proc.exitcode})", flush=True)
            self.exit_code = 1; self.shutdown.request("sim process died")
        if self.shutdown.requested and not self.quitting:
            self.teardown()

    def teardown(self):
        self.quitting = True
        for t in self.timers.values():
            t.stop()
        print(f"ood_lab_qt: stopping ({self.shutdown.reason})", flush=True)
        if self.recorder.on:
            path, secs, n = self.recorder.stop(); print(f"ood_lab_qt: recording saved ({secs:.0f} s, {n} frames) -> {path}", flush=True)
        try:
            self.cmd_q.put(("quit",))
        except Exception:                                        # noqa: BLE001
            pass
        end = time.time() + 2.0
        while self.stats["bye"] is None and time.time() < end and self.proc.is_alive():
            try:
                kind, msg = self.out_q.get(timeout=0.1)
                if kind == "bye":
                    self.stats["bye"] = msg
            except queue.Empty:
                pass
        self.proc.join(1.0)
        if self.proc.is_alive():
            self.proc.terminate(); self.proc.join(1.0)
        if self.proc.is_alive():
            self.proc.kill()
        self._print_stats()
        if getattr(self.a, "_prof", None) is not None:
            self.a._prof.disable(); self.a._prof.dump_stats(self.a.profile_ui)
        for q in (self.cmd_q, self.out_q):
            q.close(); q.cancel_join_thread()
        try:                                                     # what a normal interpreter exit would run: unlinks the
            from multiprocessing import util                     # queues' semaphores, so the resource tracker does not
            util._run_finalizers(0)                              # report them as leaked after os._exit
        except Exception:                                        # noqa: BLE001
            pass
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(self.exit_code)

    def _print_stats(self):
        import numpy as np
        s, b = self.stats, self.stats["bye"]
        W = max(time.time() - self.t_start, 1e-6)
        if b:
            print(f"ood_lab_qt sim process: sim/real {b['sim_real']:.2f}x | physics {b['ms_per_tick']:.1f} ms/tick "
                  f"({100 * b['physics_share']:.0f}% of its core) | {b['ticks']} ticks | slow-motion resyncs {b['slowmo_resyncs']}",
                  flush=True)
        g = np.asarray(s["gaps"]) * 1e3 if s["gaps"] else np.zeros(1)
        Wf = max(time.time() - s.get("t_first_frame", time.time()), 1e-6)
        if self.recorder.grab_ms:
            print(f"ood_lab_qt recorder: {self.recorder.grab_ms:.1f} ms per captured frame", flush=True)
        print(f"ood_lab_qt UI process: 3D {s['frames'] / Wf:.1f} fps ({1e3 * s['render_s'] / max(s['frames'], 1):.1f} ms/frame, "
              f"shadows {'on' if self.renderer and self.renderer.shadows else 'off'}) | plots "
              f"{1e3 * s['plots_s'] / max(s['plots'], 1):.1f} ms/refresh | event-loop gap p50/p95/max "
              f"{np.percentile(g, 50):.0f}/{np.percentile(g, 95):.0f}/{g.max():.0f} ms", flush=True)


def AudienceView(app):
    """The projector view: caption banner; 3D + OOD column; error over time + ranking + mass."""
    QtCore, QtGui, QtWidgets = _qt()
    from qtlab.gauges import Gauges
    from qtlab.plots import Card, ErrorPlot, MassPlot, RankingTable
    from qtlab.render3d import View3D
    S = app.S
    w = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(w); m = int(10 * S); v.setContentsMargins(m, m, m, m); v.setSpacing(int(10 * S))
    w.banner = QtWidgets.QLabel(); w.banner.setObjectName("caption"); w.banner.setWordWrap(True)
    w.banner.setStyleSheet(f"font-size: {int(21 * S)}px; padding: {int(6 * S)}px {int(10 * S)}px;"); w.banner.hide()
    top = QtWidgets.QHBoxLayout(); top.setSpacing(int(10 * S))
    w.view3d = View3D(app); top.addWidget(w.view3d, 74)
    w.gauges = Gauges(app); top.addWidget(Card("OUT OF DISTRIBUTION?", w.gauges, S), 26)
    bottom = QtWidgets.QHBoxLayout(); bottom.setSpacing(int(10 * S))
    w.err = ErrorPlot(app); w.err_card = Card("", w.err, S); bottom.addWidget(w.err_card, 64)
    col = QtWidgets.QVBoxLayout(); col.setSpacing(int(10 * S))
    w.rank = RankingTable(app); w.rank_card = Card("", w.rank, S); col.addWidget(w.rank_card, 56)
    w.mass = MassPlot(app); col.addWidget(Card("IDENTIFIED MASS (kg)", w.mass, S), 44)
    bottom.addLayout(col, 36)
    v.addWidget(w.banner); v.addLayout(top, 52); v.addLayout(bottom, 48)
    return w
