"""Scene overlays (reference path, trails, tracking-error lines, wind arrow) and the matplotlib dashboard shared by the
live window, the replay and the offscreen video."""
from __future__ import annotations

import math

import mujoco
import numpy as np

KEYS_HELP = ("1  pick / drop payload\n2  wind on / off\n3  pause / resume\n4  reset flight\n"
             "7 / 8  slower / faster\n9  back to the scripted events")


def _rgba(hexc, a=1.0):
    h = hexc.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [a], dtype=np.float32)


class SceneDraw:
    """Appends overlay geoms to an mjvScene (viewer.user_scn or Renderer.scene)."""

    def __init__(self, ref_path: np.ndarray, origins: np.ndarray, colors, labels=None, trail_s=2.5, dt=0.01):
        self.ref_path, self.origins = ref_path, origins          # (P, 3) one period of the reference; (B, 3)
        self.labels = list(labels) if labels is not None else [""] * len(origins)
        self.cols = [_rgba(c) for c in colors]
        self.trail_n = int(trail_s / dt)
        self.eye = np.eye(3).flatten()

    def _add(self, scn, gtype, size, pos, rgba):
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float), self.eye, rgba)
        scn.ngeom += 1
        return g

    def _line(self, scn, a, b, width, rgba, kind=mujoco.mjtGeom.mjGEOM_CAPSULE):
        g = self._add(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, [0.01, 0.01, 0.01], [0, 0, 0], rgba)
        if g is not None:
            mujoco.mjv_connector(g, kind, width, np.asarray(a, float), np.asarray(b, float))

    def draw_static(self, scn):
        """The reference figure-8 of every drone (drawn once; dynamic overlays are appended after these)."""
        for i in range(len(self.origins)):
            faint = self.cols[i].copy(); faint[3] = 0.25
            path = self.ref_path + self.origins[i]
            for j in range(0, len(path) - 2, 2):
                self._line(scn, path[j], path[j + 2], 0.006, faint)
        return scn.ngeom

    def draw(self, scn, P_hist: np.ndarray, p_ref: np.ndarray, crashed, wind, reset_ngeom=True, payload=0.0, n_static=None,
             tags=None, status=()):
        """P_hist (T, B, 3) world positions up to now; p_ref (3,) the current reference (drone frame).
        n_static: keep the first n_static geoms (from draw_static) and redraw only the moving overlays."""
        if n_static is not None:
            scn.ngeom = n_static
        else:
            if reset_ngeom:
                scn.ngeom = 0
            self.draw_static(scn)
        B = len(self.origins)
        for i in range(B):
            o = self.origins[i]; c = self.cols[i]
            r = p_ref + o
            self._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0, 0], r, np.array([0.1, 0.1, 0.1, 0.55], np.float32))
            if len(P_hist):
                tr = P_hist[-self.trail_n:, i]
                for j in range(0, len(tr) - 5, 5):
                    self._line(scn, tr[j], tr[j + 5], 0.012, c)
                p = P_hist[-1, i]
                e = float(np.linalg.norm(p - r))
                if not crashed[i] and e > 0.03:
                    self._line(scn, p, r, 0.008, np.array([0.85, 0.15, 0.15, 0.9], np.float32))
                tag = self._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.05 if not crashed[i] else 0.12, 0, 0],
                                p + [0, 0, 0.42], np.array([0.9, 0.1, 0.1, 0.9], np.float32) if crashed[i] else c)
                if tag is not None:
                    tag.label = (tags[i] if tags is not None else self.labels[i] + ("  CRASHED" if crashed[i] else ""))[:99]
        x0 = self.origins[:, 0].min() - 0.6
        for j, line in enumerate(status):                         # status lines float above the left end of the line-up
            g = self._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.001, 0, 0], [x0, 0.0, 2.75 - 0.22 * j],
                          np.array([1, 1, 1, 0.0], np.float32))
            if g is not None:
                g.label = line[:99]
        w = np.asarray(wind, float)
        if np.linalg.norm(w[:2]) > 0.2:                          # wind arrow above the line of drones
            a = np.array([self.origins[:, 0].min() - 0.5, 0.0, 3.0])
            b = a + np.array([w[0], w[1], 0.0]) * 0.6
            self._line(scn, a, b, 0.05, np.array([0.22, 0.54, 0.87, 0.9], np.float32), mujoco.mjtGeom.mjGEOM_ARROW)


def status_text(t, payload, wind, speed, rate, paused, manual):
    w = float(np.linalg.norm(np.asarray(wind)[:2]))
    s = f"t = {t:5.1f} s    payload {payload:.2f} kg    wind {w:.1f} N    speed {speed:g}x"
    if rate is not None:
        s += f" (achieved {rate:.2f}x)"
    if paused:
        s += "    PAUSED"
    if manual:
        s += "    [manual events]"
    return s


def drone_table(labels, rmse_cm, crashed, mass_est=None, true_mass=None):
    left = "\n".join(labels)
    right = "\n".join("CRASHED" if c else f"{r:5.1f} cm" for r, c in zip(rmse_cm, crashed))
    if mass_est is not None and np.isfinite(mass_est):
        left += "\nMeta-L mass estimate"; right += f"\n{mass_est:.2f} kg (true {true_mass:.2f})"
    return left, right


class Dashboard:
    """Live matplotlib panel: tracking error per drone, running RMSE, payload mass (true vs Meta-L estimate)."""

    def __init__(self, labels, colors, plt, window_s=20.0, buttons=None, title="Meta-L live closed-loop demo"):
        self.plt, self.labels, self.colors, self.win = plt, labels, colors, window_s
        self.fig = plt.figure(figsize=(7.2, 8.4))
        try:
            self.fig.canvas.manager.set_window_title(title)
        except Exception:
            pass
        gs = self.fig.add_gridspec(4, 1, height_ratios=[1.25, 1.0, 0.8, 0.28], hspace=0.55, left=0.30, right=0.97, top=0.95, bottom=0.03)
        self.ax_e = self.fig.add_subplot(gs[0]); self.ax_b = self.fig.add_subplot(gs[1]); self.ax_m = self.fig.add_subplot(gs[2])
        self.ax_e.set_title("Position tracking error (cm)", loc="left", fontsize=11)
        self.lines = [self.ax_e.plot([], [], color=c, lw=2.2 if "Meta-L" in l else 1.3, label=l)[0] for l, c in zip(labels, colors)]
        self.ax_e.set_ylim(0, 60); self.ax_e.legend(fontsize=7.5, loc="upper left", frameon=False, ncol=2)
        self.ax_b.set_title("Running RMSE since t = 2 s (cm, log)", loc="left", fontsize=11)
        y = np.arange(len(labels))[::-1]
        self.bars = self.ax_b.barh(y, np.ones(len(labels)), color=colors)
        self.ax_b.set_yticks(y, labels, fontsize=8.5); self.ax_b.set_xscale("log"); self.ax_b.set_xlim(1, 500)
        self.btxt = [self.ax_b.text(1, yy, "", va="center", fontsize=8) for yy in y]
        self.ax_m.set_title("Total mass: true vs Meta-L estimate (kg)", loc="left", fontsize=11)
        self.lm_t, = self.ax_m.plot([], [], color="black", lw=1.8, label="true")
        self.lm_e, = self.ax_m.plot([], [], color="#1D9E75", lw=2.2, label="Meta-L v2")
        self.ax_m.legend(fontsize=8, frameon=False, loc="upper left")
        self.buttons = []
        if buttons:
            from matplotlib.widgets import Button
            n = len(buttons); w = 0.94 / n
            for j, (txt, cb) in enumerate(buttons):
                ax = self.fig.add_axes([0.03 + j * w, 0.015, w - 0.01, 0.045])
                b = Button(ax, txt); b.label.set_fontsize(8); b.on_clicked(lambda _e, cb=cb: cb()); self.buttons.append(b)

    def update(self, t, err, rmse_cm, crashed, mass_t, mass_e):
        """t (T,), err (T, B) in m, rmse_cm (B,), mass_t / mass_e (T,)."""
        if len(t) < 2:
            return
        sel = t >= t[-1] - self.win
        for i, ln in enumerate(self.lines):
            ln.set_data(t[sel], 100 * err[sel, i])
        self.ax_e.set_xlim(max(0.0, t[-1] - self.win), max(self.win, t[-1]))
        for j, (b, r, c) in enumerate(zip(self.bars, rmse_cm, crashed)):
            v = max(float(r), 1.0) if np.isfinite(r) else 1.0
            b.set_width(500 if c else v); b.set_alpha(0.35 if c else 1.0)
            self.btxt[j].set_position((min(500 if c else v, 300) * 1.08, b.get_y() + b.get_height() / 2))
            self.btxt[j].set_text("crashed" if c else f"{r:.1f}")
        self.lm_t.set_data(t[sel], mass_t[sel]); self.lm_e.set_data(t[sel], mass_e[sel])
        self.ax_m.set_xlim(max(0.0, t[-1] - self.win), max(self.win, t[-1]))
        lo = np.nanmin(mass_t) - 0.3; hi = np.nanmax(mass_t) + 0.3
        self.ax_m.set_ylim(lo, hi)


def tags_and_status(labels, rmse_cm, crashed, t, payload, wind, speed=None, rate=None, paused=False, manual=False,
                    mass_est=None, true_mass=None, replay=False):
    # MuJoCo's 3D font is ASCII-only; crashed drones get a short tag (their name is in the legend, they sit low and close)
    asc = [lb.replace("\u03c0\u0302", "pi").replace("\u00d7", "x") for lb in labels]
    tags = [f"{lb.split(' ')[0]} CRASHED" if c else (f"{lb}  {r:.1f} cm" if np.isfinite(r) else lb) for lb, r, c in zip(asc, rmse_cm, crashed)]
    w = float(np.linalg.norm(np.asarray(wind)[:2]))
    l1 = f"{'REPLAY  ' if replay else ''}t = {t:5.1f} s    payload {payload:.2f} kg    wind {w:.1f} N"
    if speed is not None:
        l1 += f"    {speed:g}x" + (f" (achieved {rate:.2f}x)" if rate is not None else "")
    if paused:
        l1 += "    PAUSED"
    if manual:
        l1 += "    manual events"
    st = [l1, "tags: tracking RMSE since t = 2 s"]
    if mass_est is not None and np.isfinite(mass_est):
        st.append(f"Meta-L identified total mass {mass_est:.2f} kg (true {true_mass:.2f} kg)")
    return tags, st
