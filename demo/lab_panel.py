"""Control panel of the OOD lab (matplotlib): dark presentation theme, auto-scaled to the screen.

Left: mode, trajectory, the four knobs (green band = the range seen in training; red = beyond what any controller can
fly, locked unless Extreme is on), the URDF toggle, Back to normal, presets, Reset / Pause / Record.
Right: one headline (in distribution / at the edge / out of distribution, naming the worst factors), one gauge per
factor, and three live plots (error over time, error now per model, Meta-L's identified mass vs the truth).

Only the three live plots are redrawn every refresh (blitting); everything else is cached until something changes.
The panel never touches the lab directly: every click becomes on_action(name, *args, **kwargs).
"""
from __future__ import annotations

import time

import numpy as np

from lab import FAMILIES, LABELS, COLORS, SHORT, actuator_needs, feasible, ood_gauges

BG, PANEL, FG, MUTED, GRID = "#101318", "#191D25", "#E8EAED", "#9AA0A6", "#2A303B"
BTN, BTN_H, ACT, ACT_H = "#232936", "#2E3646", "#2F6FEB", "#3D7DF5"
GOOD, WARN, BAD, NORMAL = "#2EB67D", "#E8A33D", "#E5484D", "#1F8A70"
STATUS = {"in": GOOD, "edge": WARN, "out": BAD}
KNOBS = [("speed", "Speed", 0.25, 3.0, "×", "{:.2f}"), ("base_mass", "Drone mass", 1.6, 3.2, "kg", "{:.2f}"),
         ("payload", "Payload", 0.0, 1.6, "kg", "{:.2f}"), ("link_scale", "Arm-link mass", 0.5, 2.5, "×", "{:.2f}")]
RANGE_KEY = {"base_mass": "base_mass_kg", "payload": "payload_kg", "link_scale": "link_mass_scale"}
PRESET_BUTTONS = ["Heavy payload", "Heavy drone", "Fast (2x)", "Everything OOD"]


def screen_scale(plt):
    """Font / size scale from the screen height (1.0 at 1080 px), None if unknown."""
    try:
        from matplotlib.backends.qt_compat import QtWidgets
        app = QtWidgets.QApplication.instance()
        if app is not None and app.primaryScreen() is not None:
            g = app.primaryScreen().availableGeometry()
            return g.width(), g.height()
    except Exception:
        pass
    try:
        import tkinter
        r = tkinter.Tk(); r.withdraw(); w, h = r.winfo_screenwidth(), r.winfo_screenheight(); r.destroy()
        return w, h
    except Exception:
        return None


class LabPanel:
    def __init__(self, plt, lab, on_action, ui_scale=None, interactive=True):
        from matplotlib.widgets import Button, Slider
        self.plt, self.lab, self.act, self.Button, self.Slider = plt, lab, on_action, Button, Slider
        scr = screen_scale(plt) if interactive else None
        if ui_scale is None:
            ui_scale = 1.0 if scr is None else float(np.clip(scr[1] / 1080.0, 0.75, 1.6))
        self.S = S = ui_scale
        W, H = 14.0, 8.6                                                     # inches at S = 1 (1400 x 860 px)
        if scr is not None:
            W = min(W * S, 0.60 * scr[0] / 100.0); H = min(H * S, 0.92 * scr[1] / 100.0)
        import matplotlib
        for k in list(matplotlib.rcParams):                                # no stray matplotlib shortcuts ('q' closes!)
            if k.startswith("keymap."):
                matplotlib.rcParams[k] = []
        matplotlib.rcParams["toolbar"] = "None"
        self.fig = fig = plt.figure(figsize=(W, H), dpi=100, facecolor=BG)
        try:
            fig.canvas.manager.set_window_title("Meta-L OOD lab — control panel")
        except Exception:
            pass
        self.fs = lambda x: x * S
        self.toast_text, self.toast_t = "", 0.0
        self.rec_on = False
        self._build_left()
        self._build_right()
        self._build_plots()
        self.sync_widgets(); self.refresh_ood()
        self._bg, self._dirty, self._caching = None, True, False
        self.can_blit = bool(getattr(fig.canvas, "supports_blit", False))
        fig.canvas.mpl_connect("draw_event", self._on_draw)
        fig.canvas.mpl_connect("resize_event", lambda _e: self.invalidate())
        fig.canvas.mpl_connect("key_press_event", self._on_key)

    def _on_key(self, e):
        k = (e.key or "").lower()
        m = {"right": ("story", 1), "pagedown": ("story", 1), "left": ("story", -1), "pageup": ("story", -1),
             "0": ("normal",), "1": ("mode", "prediction"), "2": ("mode", "flight"), "3": ("pause",), " ": ("pause",),
             "4": ("reset",), "5": ("preset", "Heavy payload"), "6": ("preset", "Heavy drone"), "7": ("preset", "Fast (2x)"),
             "8": ("preset", "Everything OOD"), "9": ("record",)}
        if k in m:
            self.act(*m[k])

    # ================================================================== widgets
    def _button(self, rect, label, cb, color=BTN, hover=BTN_H, fs=10.0, bold=False, fg=FG):
        ax = self.fig.add_axes(rect); b = self.Button(ax, label, color=color, hovercolor=hover)
        b.label.set_color(fg); b.label.set_fontsize(self.fs(fs)); b.label.set_fontweight("bold" if bold else "normal")
        for sp in ax.spines.values():
            sp.set_visible(False)
        b.on_clicked(lambda _e: cb())
        return b

    def _set_btn(self, b, active, on=ACT, on_h=ACT_H, off=BTN, off_h=BTN_H):
        b.color, b.hovercolor = (on, on_h) if active else (off, off_h)
        b.ax.set_facecolor(b.color)

    def _text(self, x, y, s, fs=10.0, color=FG, **kw):
        return self.fig.text(x, y, s, fontsize=self.fs(fs), color=color, **kw)

    def _build_left(self):
        X0, Wc = 0.022, 0.335
        self._text(X0, 0.955, "OOD LAB", 17, weight="bold")
        self._text(X0, 0.932, "change anything — watch every model", 9, MUTED)
        self.b_back = self._button([X0 + 0.19, 0.948, 0.036, 0.036], "◀", lambda: self.act("story", -1), fs=11)
        self.story_lbl = self._text(X0 + 0.262, 0.966, "STORY", 8.5, MUTED, ha="center", va="center", weight="bold")
        self.b_next = self._button([X0 + 0.299, 0.948, 0.036, 0.036], "▶", lambda: self.act("story", 1), fs=11)
        self._text(X0, 0.902, "MODE", 8.5, MUTED, weight="bold")
        hw = (Wc - 0.008) / 2
        self.b_mode = {m: self._button([X0 + i * (hw + 0.008), 0.85, hw, 0.046], lab_, lambda m=m: self.act("mode", m),
                                       fs=11, bold=True)
                       for i, (m, lab_) in enumerate((("prediction", "PREDICTION"), ("flight", "FLIGHT")))}
        self._text(X0, 0.815, "TRAJECTORY", 8.5, MUTED, weight="bold")
        fams = list(FAMILIES.items()); self.b_fam = {}
        short = {"fig8_vertical": "Figure-8 vertical", "fig8_horizontal": "Figure-8 horizontal", "circle_vertical": "Circle",
                 "multisine": "Multisine (training)", "steps": "Point-to-point jumps", "hover": "Hover"}
        for i, (k, _) in enumerate(fams):
            r, cidx = divmod(i, 2)
            self.b_fam[k] = self._button([X0 + cidx * (hw + 0.008), 0.765 - r * 0.044, hw, 0.038], short.get(k, k),
                                         lambda k=k: self.act("set", family=k), fs=9.5)
        # ---- knobs
        self.sliders, self.s_val, self.s_band, self.s_lim = {}, {}, {}, {}
        y = 0.585
        for key, name, lo, hi, unit, fmt in KNOBS:
            self._text(X0, y + 0.03, name.upper(), 8.5, MUTED, weight="bold")
            self.s_val[key] = self._text(X0 + Wc, y + 0.03, "", 11, FG, ha="right", weight="bold")
            ax = self.fig.add_axes([X0, y, Wc, 0.022], facecolor=GRID)
            for sp in ax.spines.values():
                sp.set_visible(False)
            try:
                sl = self.Slider(ax, "", lo, hi, valinit=lo, color=ACT, track_color=GRID, initcolor="none",
                                 handle_style=dict(facecolor=FG, edgecolor=BG, size=self.fs(13)))
            except TypeError:                                           # matplotlib < 3.5
                sl = self.Slider(ax, "", lo, hi, valinit=lo, color=ACT)
            sl.valtext.set_visible(False)
            sl.on_changed(lambda v, key=key: self.act("slide", key, float(v)))
            self.sliders[key] = sl; self.s_band[key] = None; self.s_lim[key] = None
            y -= 0.072
        # ---- toggles
        self.b_know = self._button([X0, 0.29, hw, 0.042], "", lambda: self.act("set", models_know=not self.lab.c.models_know), fs=9.5)
        self.b_ext = self._button([X0 + hw + 0.008, 0.29, hw, 0.042], "", lambda: self.act("extreme"), fs=9.5)
        self.b_normal = self._button([X0, 0.215, Wc, 0.058], "BACK TO NORMAL   (key 0)", lambda: self.act("normal"),
                                     color=NORMAL, hover="#26A383", fs=12.5, bold=True)
        self._text(X0, 0.18, "PRESETS", 8.5, MUTED, weight="bold")
        self.b_pre = {}
        for i, nm in enumerate(PRESET_BUTTONS):
            r, cidx = divmod(i, 2)
            self.b_pre[nm] = self._button([X0 + cidx * (hw + 0.008), 0.13 - r * 0.044, hw, 0.038], nm,
                                          lambda nm=nm: self.act("preset", nm), fs=9.5)
        tw = (Wc - 0.016) / 3
        self.b_reset = self._button([X0, 0.03, tw, 0.04], "Reset flight", lambda: self.act("reset"), fs=9.5)
        self.b_pause = self._button([X0 + tw + 0.008, 0.03, tw, 0.04], "Pause", lambda: self.act("pause"), fs=9.5)
        self.b_rec = self._button([X0 + 2 * (tw + 0.008), 0.03, tw, 0.04], "● Record", lambda: self.act("record"), fs=9.5,
                                  fg="#FF6B6B")
        self.toast = self._text(X0, 0.008, "", 8.5, WARN)

    def _build_right(self):
        X1 = 0.405
        self.caption = self._text(X1, 0.976, "Story mode: ▶ / PageDown steps through the talk — or just change "
                                  "anything.", 9, "#AEB8C4", va="top", style="italic", wrap=True)
        self.head = self._text(X1, 0.897, "", 18, GOOD, weight="bold")
        self.head_d = self._text(X1, 0.873, "", 9.5, FG)
        self.ax_g = self.fig.add_axes([X1, 0.645, 0.575, 0.222], facecolor=BG)
        self.ax_g.set_axis_off()

    def _build_plots(self):
        for a in getattr(self, "_plot_axes", []):
            a.remove()
        if hasattr(self, "_plot_text"):
            for t in self._plot_text:
                t.remove()
        fig, eng = self.fig, self.lab.eng
        self.methods = list(eng.methods)
        self.colors = [COLORS[k] for k in self.methods]; self.labels = [LABELS[k] for k in self.methods]
        X1 = 0.405
        ax1 = fig.add_axes([X1 + 0.045, 0.40, 0.53, 0.205], facecolor=PANEL)
        ax2 = fig.add_axes([X1 + 0.135, 0.065, 0.20, 0.265], facecolor=PANEL)
        ax3 = fig.add_axes([X1 + 0.405, 0.065, 0.17, 0.265], facecolor=PANEL)
        for a in (ax1, ax2, ax3):
            a.tick_params(colors=MUTED, labelsize=self.fs(8.5))
            for sp in a.spines.values():
                sp.set_color(GRID)
            a.grid(True, color=GRID, lw=0.6, alpha=0.9)
        pred = self.lab.mode == "prediction"
        t1 = ("PREDICTION ERROR OVER TIME  (rolling 2 s, normalised, log)" if pred else
              "POSITION TRACKING ERROR (cm)")
        t2 = "ERROR NOW (log)" if pred else "RMSE WHILE FLYING (cm, log) • crashes"
        self._plot_text = [fig.text(X1 + 0.045, 0.615, t1, fontsize=self.fs(9), color=MUTED, weight="bold"),
                           fig.text(X1, 0.345, t2, fontsize=self.fs(9), color=MUTED, weight="bold"),
                           fig.text(X1 + 0.405, 0.345, "IDENTIFIED MASS (kg)", fontsize=self.fs(9), color=MUTED, weight="bold")]
        self.lines = [ax1.plot([], [], color=c, lw=1.6 if k.startswith("metal") else 1.2)[0] for k, c in zip(self.methods, self.colors)]
        if pred:
            ax1.set_yscale("log"); ax1.set_ylim(3e-3, 50)
        else:
            ax1.set_ylim(0, 60)
        ax1.set_xlim(0, 30)
        y = np.arange(len(self.methods))[::-1]
        self.bars = ax2.barh(y, np.ones(len(self.methods)), color=self.colors, height=0.62)
        ax2.set_yticks(y); ax2.set_yticklabels([SHORT[k] if k != "metal_pi" else "Meta-L + π̂ att." for k in self.methods],
                                               fontsize=self.fs(9), color=FG)
        ax2.set_xscale("log"); ax2.set_xlim(*((3e-3, 100) if pred else (1, 400)))
        self.btxt = [ax2.text(1, yy, "", va="center", fontsize=self.fs(8.5), color=FG) for yy in y]
        self.mass_true = ax3.plot([], [], color=FG, lw=1.6, label="true")[0]
        self.mass_l = [ax3.plot([], [], color=COLORS["metal_v2"], lw=1.6, label="Meta-L")[0]]
        if not pred:
            self.mass_l.append(ax3.plot([], [], color=COLORS["metal_pi"], lw=1.2, ls="--", label="Meta-L + π̂")[0])
        ax3.legend(fontsize=self.fs(8), frameon=False, labelcolor=FG, loc="lower right")
        ax3.set_xlim(0, 30); ax3.set_ylim(2.4, 4.4)
        self.ev_artists = []
        self.ax1, self.ax2, self.ax3 = ax1, ax2, ax3
        self._plot_axes = [ax1, ax2, ax3]
        self.live_axes = (ax1, ax2, ax3)
        self._dirty = True

    # ================================================================== state -> widgets
    def sync_widgets(self):
        self._dirty = True
        lab, c = self.lab, self.lab.c
        for m, b in self.b_mode.items():
            self._set_btn(b, lab.mode == m)
        for k, b in self.b_fam.items():
            self._set_btn(b, c.family == k)
        for key, *_ in KNOBS:
            sl = self.sliders[key]; v = getattr(c, key)
            sl.eventson, sl.drawon = False, False; sl.set_val(v); sl.eventson, sl.drawon = True, True   # render() redraws
            self.s_val[key].set_text(next(f for k_, _, _, _, _, f in KNOBS if k_ == key).format(v) + " " +
                                     next(u for k_, _, _, _, u, _ in KNOBS if k_ == key))
        self.b_know.label.set_text("URDF updated  ✓" if c.models_know else "URDF update: off")
        self._set_btn(self.b_know, c.models_know)
        self.b_ext.label.set_text("EXTREME: on" if lab.extreme else "Extreme: off")
        self._set_btn(self.b_ext, lab.extreme, on=BAD, on_h="#F05C61")
        self.b_rec.label.set_text("■ Stop rec" if self.rec_on else "● Record")
        self._set_btn(self.b_rec, self.rec_on, on="#5A1E22", on_h="#6B2429")

    def _knob_bands(self):
        """Green: the training range of each knob (speed: the speed multiplier at which this trajectory's peaks reach
        the training p99). Red: values no controller can fly from here (shown when Extreme is off)."""
        from dataclasses import replace
        from lab import TrajGen
        lab, c, R = self.lab, self.lab.c, self.lab.ranges
        for key, _, lo, hi, *_ in KNOBS:
            ax = self.sliders[key].ax
            for art in (self.s_band[key], self.s_lim[key]):
                if art is not None:
                    art.remove()
            if key == "speed":
                g = TrajGen(c.family); V1, A1, Q1 = g.peak(1.0)
                cand = [R["speed_m_s"]["p99"] / V1 if V1 > 1e-6 else hi, np.sqrt(R["accel_m_s2"]["p99"] / A1) if A1 > 1e-6 else hi,
                        R["arm_rate_rad_s"]["p99"] / Q1 if Q1 > 1e-6 else hi]
                b0, b1 = lo, min(hi, min(cand))
            else:
                b0, b1 = R[RANGE_KEY[key]]
            self.s_band[key] = ax.axvspan(b0, b1, color=GOOD, alpha=0.35, lw=0, zorder=0)
            self.s_lim[key] = None
            if not lab.extreme:
                top = hi
                if not feasible(replace(c, **{key: hi}), lab.cfg):
                    a_, b_ = getattr(c, key), hi
                    if feasible(replace(c, **{key: a_}), lab.cfg):
                        for _ in range(14):
                            m = 0.5 * (a_ + b_)
                            a_, b_ = (m, b_) if feasible(replace(c, **{key: m}), lab.cfg) else (a_, m)
                        top = a_
                    else:
                        top = getattr(c, key)
                if top < hi - 1e-6:
                    self.s_lim[key] = ax.axvspan(top, hi, color=BAD, alpha=0.35, lw=0, zorder=0)

    def refresh_ood(self):
        self._dirty = True
        G, (head, lvl, detail) = ood_gauges(self.lab.c, self.lab.ranges, self.lab.cfg)
        self.head.set_text(head); self.head.set_color(STATUS[lvl])
        self.head_d.set_text(detail)
        ax = self.ax_g; ax.clear(); ax.set_axis_off()
        n = len(G); ax.set_xlim(0, 1); ax.set_ylim(-0.6, n - 0.4)
        x0, x1 = 0.255, 0.765
        for i, g in enumerate(G):
            yy = n - 1 - i; col = STATUS[g["status"]]
            ax.text(0.0, yy, g["name"], color=FG, fontsize=self.fs(9.5), va="center")
            if g.get("kind") == "category":
                ax.text(x0, yy, ("✓ " if g["status"] == "in" else "⚠ ") + g["text"] +
                        ("" if g["status"] == "in" else "  — not in training"), color=col, fontsize=self.fs(9.5), va="center",
                        weight="bold")
                continue
            sx = lambda v: x0 + (x1 - x0) * (np.clip(v, g["vmin"], g["vmax"]) - g["vmin"]) / (g["vmax"] - g["vmin"])
            ax.add_patch(self._rect(x0, yy - 0.2, x1 - x0, 0.4, GRID))
            ax.add_patch(self._rect(sx(g["lo"]), yy - 0.2, sx(g["hi"]) - sx(g["lo"]), 0.4, GOOD, 0.35))
            if g.get("limit") is not None:
                ax.plot([sx(g["limit"])] * 2, [yy - 0.32, yy + 0.32], color=BAD, lw=2.2)
            ax.add_patch(self._rect(x0, yy - 0.07, max(sx(g["val"]) - x0, 0.004), 0.14, col, 0.9))
            ax.plot([sx(g["val"])] * 2, [yy - 0.3, yy + 0.3], color=FG if g["status"] == "in" else col, lw=2.6,
                    solid_capstyle="butt")
            if g["val"] > g["vmax"]:
                ax.text(x1 + 0.004, yy, "▶", color=col, fontsize=self.fs(9), va="center")
            val = g["fmt"].format(g["val"]); unit = g["unit"]
            ax.text(x1 + 0.03, yy, f"{val} {unit}", color=col if g["status"] != "in" else FG, fontsize=self.fs(9.5), va="center",
                    weight="bold" if g["status"] != "in" else "normal")
        self._knob_bands()

    @staticmethod
    def _rect(x, y, w, h, color, alpha=1.0):
        from matplotlib.patches import Rectangle
        return Rectangle((x, y), w, h, color=color, alpha=alpha, lw=0)

    def mode_changed(self):
        self._build_plots(); self.sync_widgets(); self.refresh_ood()

    def set_story(self, i, n, title, caption):
        self.story_lbl.set_text(f"{i + 1}/{n}")
        self.caption.set_text(f"{i + 1}. {title} — {caption}"); self.caption.set_color(FG)
        self._dirty = True

    def set_toast(self, text, color=WARN):
        self.toast_text, self.toast_t = text or "", time.time()
        self.toast.set_text(self.toast_text); self.toast.set_color(color); self._dirty = True

    def set_recording(self, on, text=None):
        self.rec_on = on; self.sync_widgets()
        if text:
            self.set_toast(text, "#FF6B6B" if on else GOOD)

    # ================================================================== live plots
    def update(self, window_s=30.0):
        lab, eng = self.lab, self.lab.eng
        if self.toast_text and time.time() - self.toast_t > 6.0 and not self.rec_on:
            self.set_toast("")
        L = eng.log
        if not L["t"]:
            return
        t = np.asarray(L["t"]); t1 = t[-1]
        sel = np.nonzero(t >= t1 - window_s)[0]
        sel = np.unique(np.append(sel[::max(1, len(sel) // 600)], sel[-1]))
        lo = max(0.0, t1 - window_s)
        for a in (self.ax1, self.ax3):
            a.set_xlim(lo, lo + window_s)
        for a in self.ev_artists:
            a.remove()
        self.ev_artists = []
        for (te, txt) in lab.events:
            if lo <= te <= lo + window_s:
                self.ev_artists.append(self.ax1.axvline(te, color=WARN, lw=1.0, alpha=0.8))
                self.ev_artists.append(self.ax1.text(te, 1.0, " " + txt, transform=self.ax1.get_xaxis_transform(), color=WARN,
                                                     fontsize=self.fs(8), va="top", rotation=90, clip_on=True))
        if lab.mode == "prediction":
            n = max(1, int(2.0 / (lab.cfg.dt * eng.LOG_EVERY)))
            for i, k in enumerate(self.methods):
                e = np.asarray(L["err"][k], float)
                rr = np.convolve(e, np.ones(n) / n, mode="full")[:len(e)]
                self.lines[i].set_data(t[sel], rr[sel])
            r = eng.rolling(2.0)
            for j, k in enumerate(self.methods):
                v = max(r[k], 3.1e-3); self.bars[j].set_width(v)
                self.btxt[j].set_position((v * 1.12, self.btxt[j].get_position()[1])); self.btxt[j].set_text(f"{r[k]:.3f}")
            self.mass_l[0].set_data(t[sel], np.asarray(L["mass_est"], float)[sel])
            self.mass_true.set_data(t[sel], np.full(len(sel), eng.true_mass()))
            mt = eng.true_mass()
        else:
            E = np.asarray(L["err"], float)
            for i in range(len(self.methods)):
                self.lines[i].set_data(t[sel], 100 * E[sel, i])
            rm, cr, cn = eng.rmse_cm(), eng.crashed, eng.crashes
            for j in range(len(self.methods)):
                v = float(np.clip(rm[j], 1.05, 399)) if eng.n_err[j] > 0 else 1.05
                self.bars[j].set_width(v); self.bars[j].set_alpha(0.35 if cr[j] else 1.0)
                tag = f"{rm[j]:.1f}" if eng.n_err[j] > 0 else "–"
                if cn[j]:
                    tag += f"  ✗{cn[j]}"
                if cr[j]:
                    tag += " ↻" if getattr(eng, "respawn", False) else " CRASHED"
                self.btxt[j].set_position((v * 1.12, self.btxt[j].get_position()[1])); self.btxt[j].set_text(tag)
                self.btxt[j].set_color(BAD if cr[j] else FG)
            alive = [100 * E[sel, i] for i in range(len(self.methods)) if not cr[i]]
            top = max([np.nanmax(a[-max(1, len(a) // 2):]) for a in alive if len(a) and np.isfinite(a).any()] + [10.0])
            self.ax1.set_ylim(0, float(np.clip(1.25 * top, 20, 150)))
            self.mass_l[0].set_data(t[sel], np.asarray(L["mass_est"], float)[sel])
            if len(self.mass_l) > 1:
                self.mass_l[1].set_data(t[sel], np.asarray(L["mass_est_pi"], float)[sel])
            mt_ = np.asarray(L["mass_true"], float); self.mass_true.set_data(t[sel], mt_[sel]); mt = mt_[-1]
        self.ax3.set_ylim(min(2.4, mt - 0.6), max(4.4, mt + 0.6))

    def _on_draw(self, _e):
        if not self._caching:
            self._dirty = True

    def invalidate(self):
        self._dirty = True

    def render(self):
        """Show the latest update(): full redraw only when something static changed, otherwise blit the live plots."""
        c = self.fig.canvas
        if not self.can_blit:
            c.draw_idle(); c.flush_events(); return
        if self._dirty or self._bg is None:
            self._caching = True
            for a in self.live_axes:
                a.set_visible(False)
            c.draw(); self._bg = c.copy_from_bbox(self.fig.bbox)
            for a in self.live_axes:
                a.set_visible(True)
            self._caching, self._dirty = False, False
        c.restore_region(self._bg)
        for a in self.live_axes:
            self.fig.draw_artist(a)
        c.blit(self.fig.bbox)
        c.flush_events()

    def image(self):
        """The panel as an RGB array (for the recorder): the canvas buffer after the last render()."""
        buf = np.asarray(self.fig.canvas.buffer_rgba())
        return buf[..., :3].copy()
