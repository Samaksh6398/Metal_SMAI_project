"""The audience plots: error over time (the hero), the ranking table, identified mass.

Error over time
    prediction  rolling 2 s normalised error, log axis (a ratio story: the ML models' error grows 30-1000x)
    flight      position tracking error in cm, linear, scaled to the models that are still tracking: a model counts as
                tracking if its p95 error over the window is <= TRACKING_CM. Lines above the range are clipped and
                tagged at the right edge with their current value; each model's down time (crashed / respawning) is a
                thin ribbon along the top with a cross where it crashed.
    paused      a crosshair reads every visible model's value at the cursor.
"""
from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from qtlab.render3d import SHORT

WINDOW_S = 30.0
TRACKING_CM = 50.0
YMIN_CM = 8.0
NICE_CM = (10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 200, 260)


def _pen(color, width, dash=False):
    p = pg.mkPen(color=color, width=width)
    if dash:
        p.setStyle(QtCore.Qt.PenStyle.DashLine)
    p.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
    return p


class Card(QtWidgets.QFrame):
    """Rounded panel with a small caps title."""
    def __init__(self, title, body, S=1.0):
        super().__init__(); self.setObjectName("card")
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(int(12 * S), int(8 * S), int(12 * S), int(8 * S))
        lay.setSpacing(int(4 * S))
        self.title = QtWidgets.QLabel(title); self.title.setObjectName("muted")
        lay.addWidget(self.title); lay.addWidget(body, 1)


class _Plot(pg.PlotWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setMenuEnabled(False); self.hideButtons()
        pi = self.getPlotItem(); pi.setMouseEnabled(False, False); pi.setClipToView(True)
        pi.setDownsampling(auto=True, mode="peak")
        self.apply_theme()

    def apply_theme(self):
        th, S = self.app.theme, self.app.S
        self.setBackground(th.panel)
        f = QtGui.QFont(); f.setPointSizeF(10 * S)
        for ax in ("left", "bottom"):
            a = self.getAxis(ax); a.setPen(th.grid); a.setTextPen(th.muted); a.setTickFont(f)
        self.showGrid(x=True, y=True, alpha=0.25)

    def window(self, st):
        t1 = st.t[-1] if len(st.t) else 0.0
        lo = max(0.0, t1 - WINDOW_S)
        return lo, lo + WINDOW_S


class ErrorPlot(_Plot):
    def __init__(self, app):
        super().__init__(app)
        self.curves, self.tags, self.events, self.ribbons, self.crosses = {}, [], [], {}, {}
        self.ymax, self.mode, self._shrink_since = 20.0, None, None
        self._xr = self._yr = self._ev_key = None
        self.vline = pg.InfiniteLine(angle=90, movable=False, pen=_pen("#888888", 1))
        self.tip = pg.TextItem("", anchor=(0, 0)); self.vline.setZValue(50); self.tip.setZValue(60)
        self.addItem(self.vline, ignoreBounds=True); self.addItem(self.tip, ignoreBounds=True)
        self.vline.hide(); self.tip.hide()
        self.scene().sigMouseMoved.connect(self._mouse)
        self.getAxis("bottom").setLabel("t (s)")

    def rebuild(self, st):
        for c in self.curves.values():
            self.removeItem(c)
        for d in (self.ribbons, self.crosses):
            for c in d.values():
                self.removeItem(c)
        self.curves, self.ribbons, self.crosses = {}, {}, {}
        th = self.app.theme; self.mode = st.mode
        for k in st.methods:
            w = 3.0 if k.startswith("metal") else 2.0
            self.curves[k] = self.plot([], [], pen=_pen(th.models[k], w * self.app.S), connect="finite")
            if st.mode == "flight":
                self.ribbons[k] = self.plot([], [], pen=_pen(th.models[k], 5 * self.app.S), connect="pairs")
                self.crosses[k] = pg.ScatterPlotItem(symbol="x", size=11 * self.app.S, pen=_pen(th.models[k], 2.2),
                                                     brush=th.models[k])
                self.addItem(self.crosses[k])
        self.setLogMode(y=st.mode == "prediction")
        self.getAxis("left").setLabel("normalised error" if st.mode == "prediction" else "cm")
        self.ymax, self._xr, self._yr, self._ev_key = 10.0, None, None, None
        for ti in self.tags:
            ti.hide()

    # ------------------------------------------------------------------ refresh
    def refresh(self, st):
        if st.mode != self.mode:
            self.rebuild(st)
        lo, hi = self.window(st)
        if (lo, hi) != self._xr:
            self.setXRange(lo, hi, padding=0); self._xr = (lo, hi)
        if not len(st.t):
            return
        sel = st.t >= lo - 0.5
        t = st.t[sel]
        th = self.app.theme
        if st.mode == "prediction":
            Y = np.maximum(st.rolling_err()[sel], 1e-4)
        else:
            Y = 100.0 * st.err[sel]
        vis = [i for i, k in enumerate(st.methods) if k not in st.hidden]
        for i, k in enumerate(st.methods):
            c = self.curves[k]
            c.setVisible(i in vis)
            if i in vis:
                c.setData(t, Y[:, i])
        n_tags = 0
        if st.mode == "prediction":
            self._range_log(Y[:, vis] if vis else Y)
        else:
            n_tags = self._range_fliers(st, Y, vis, hi)
            self._downtime(st, vis, lo, hi)
        for ti in self.tags[n_tags:]:
            ti.hide()
        self._events(st, th)
        if st.snap["paused"]:
            self.vline.show()
        else:
            self.vline.hide(); self.tip.hide()

    def _set_yrange(self, a, b):
        if (a, b) != self._yr:                                  # an axis repaint costs ~3 ms: only when it changes
            self.setYRange(a, b, padding=0); self._yr = (a, b)
            y0, y1 = (a, b)
            for te, ln, lab in self.events:
                lab.setPos(te, y0 + 0.02 * (y1 - y0))

    def _range_log(self, Y):
        fin = Y[np.isfinite(Y)]
        if not len(fin):
            return
        a = np.floor(np.log10(max(np.percentile(fin, 1), 1e-4))); b = np.ceil(np.log10(fin.max() * 1.3))
        self._set_yrange(float(a), float(max(b, a + 1)))

    def _range_fliers(self, st, Y, vis, hi):
        """y-range from the models still tracking, snapped to round values; grows at once, shrinks after 1.5 s."""
        th, S = self.app.theme, self.app.S
        p95 = {}
        for i in vis:
            f = Y[:, i][np.isfinite(Y[:, i])]
            if len(f):
                p95[i] = float(np.percentile(f, 95))
        track = [v for v in p95.values() if v <= TRACKING_CM]
        if track:
            target = max(YMIN_CM, 1.25 * max(track))
        elif p95:
            target = min(NICE_CM[-1], 1.25 * min(p95.values()))
        else:
            target = 20.0
        nice = float(next((n for n in NICE_CM if n >= target), NICE_CM[-1]))
        if nice > self.ymax:
            self.ymax, self._shrink_since = nice, None
        elif nice < self.ymax:
            self._shrink_since = self._shrink_since or time.time()
            if time.time() - self._shrink_since > 1.5:
                self.ymax, self._shrink_since = nice, None
        else:
            self._shrink_since = None
        self._set_yrange(0.0, self.ymax)
        ins = st.snap["inst"]; k_tag = 0
        for i in vis:
            k = st.methods[i]
            down = bool(ins["crashed"][i])
            last = Y[-50:, i]; last = last[np.isfinite(last)]
            now = float(last[-1]) if len(last) else None
            if down:
                txt = f"\u2717 {SHORT[k]} " + ("\u21bb" if ins["respawn"] else "crashed")
            elif now is not None and now > self.ymax:
                txt = f"\u25b2 {SHORT[k]} " + (f"{now / 100:.2f} m" if now >= 100 else f"{now:.0f} cm")
            else:
                continue
            ti = self._tag(k_tag)
            ti.setText(txt, color=th.models[k]); ti.fill = pg.mkBrush(QtGui.QColor(th.panel))
            ti.setPos(hi - 0.15, self.ymax * (0.93 - 0.085 * k_tag)); ti.show(); k_tag += 1
        return k_tag

    def _tag(self, n):
        """Pooled off-scale tags (constructing a pyqtgraph TextItem per refresh cost ~10 ms)."""
        while len(self.tags) <= n:
            ti = pg.TextItem("", anchor=(1, 0)); f = QtGui.QFont(); f.setPointSizeF(10.5 * self.app.S); f.setBold(True)
            ti.setFont(f); ti.setZValue(40); self.addItem(ti, ignoreBounds=True); self.tags.append(ti)
        return self.tags[n]

    def _downtime(self, st, vis, lo, hi):
        for idx, (i, k) in enumerate((i, st.methods[i]) for i in range(len(st.methods))):
            r, x = self.ribbons[k], self.crosses[k]
            spans = st.down_spans(i) if i in vis else []
            y = self.ymax * (0.995 - 0.022 * idx)
            if spans:
                xs = np.array([[max(a, lo), max(b, lo)] for a, b in spans]).ravel()
                r.setData(xs, np.full(len(xs), y)); r.show()
                ct = [a for a in st.crash_times(i) if a >= lo]
                x.setData(ct, [y] * len(ct)); x.show()
            else:
                r.hide(); x.hide()

    def _events(self, st, th):
        """Event markers (vertical line + label at the bottom); rebuilt only when the event list changes."""
        key = (tuple(st.snap["events"]), th.name, st.mode)
        if key == self._ev_key:
            return
        self._ev_key = key
        for _te, ln, lab in self.events:
            self.removeItem(ln); self.removeItem(lab)
        self.events = []
        y0, y1 = self.getPlotItem().vb.viewRange()[1]
        for te, txt in st.snap["events"]:
            if te > 0.05:
                ln = pg.InfiniteLine(pos=te, angle=90, movable=False, pen=_pen(th.warn, 1.4 * self.app.S))
                lab = pg.TextItem(txt, color=th.warn, anchor=(0, 1), fill=pg.mkBrush(QtGui.QColor(th.panel)))
                f = QtGui.QFont(); f.setPointSizeF(9.5 * self.app.S); lab.setFont(f)
                lab.setPos(te, y0 + 0.02 * (y1 - y0))
                self.addItem(ln, ignoreBounds=True); self.addItem(lab, ignoreBounds=True); self.events.append((te, ln, lab))

    # ------------------------------------------------------------------ pause & inspect
    def _mouse(self, pos):
        st = self.app.store
        if st is None or st.snap is None or not st.snap["paused"] or not len(st.t):
            return
        vb = self.getPlotItem().vb
        if not self.sceneBoundingRect().contains(pos):
            self.tip.hide(); return
        x = vb.mapSceneToView(pos).x()
        i = int(np.clip(np.searchsorted(st.t, x), 0, len(st.t) - 1))
        self.vline.setPos(st.t[i])
        th = self.app.theme
        Y = st.rolling_err()[i] if st.mode == "prediction" else 100 * st.err[i]
        rows = [f"<b>t = {st.t[i]:.2f} s</b>"]
        for j, k in enumerate(st.methods):
            if k in st.hidden:
                continue
            v = Y[j]
            s = ("down" if not np.isfinite(v) else (f"{v:.3g}" if st.mode == "prediction" else f"{v:.1f} cm"))
            rows.append(f"<span style='color:{th.models[k]}'>●</span> {SHORT[k]}: <b>{s}</b>")
        self.tip.setHtml(f"<div style='background:{th.panel}; color:{th.fg}; padding:4px; font-size:{int(12 * self.app.S)}px'>"
                         + "<br>".join(rows) + "</div>")
        yv = vb.viewRange()[1][1]
        self.tip.setPos(st.t[i], yv); self.tip.show()


class MassPlot(_Plot):
    def __init__(self, app):
        super().__init__(app)
        self.mode = None; self.items = {}
        self.legend = None
        self.getAxis("left").setLabel("kg")

    def rebuild(self, st):
        self.clear(); th, S = self.app.theme, self.app.S               # clear() also empties the legend
        if self.legend is None:
            self.legend = self.getPlotItem().addLegend(offset=(-8, -8), labelTextSize=f"{int(10 * S)}pt")
        self.legend.setLabelTextColor(th.fg); self.legend.setBrush(pg.mkBrush(QtGui.QColor(th.panel)))
        self.items = dict(true=self.plot([], [], pen=_pen(th.truth, 2 * S, dash=True), name="true"),
                          metal=self.plot([], [], pen=_pen(th.models["metal_v2"], 2.6 * S), name="Meta-L"))
        if st.mode == "flight":
            self.items["pi"] = self.plot([], [], pen=_pen(th.models["metal_pi"], 2.0 * S, dash=True), name="Meta-L + π̂")
        self.mode = st.mode

    def refresh(self, st):
        if st.mode != self.mode:
            self.rebuild(st)
        lo, hi = self.window(st); self.setXRange(lo, hi, padding=0)
        if not len(st.t):
            return
        sel = st.t >= lo - 0.5; t = st.t[sel]
        self.items["true"].setData(t, st.mass_true[sel]); self.items["metal"].setData(t, st.mass_est[sel])
        if "pi" in self.items and len(st.mass_est_pi) == len(st.t):
            self.items["pi"].setData(t, st.mass_est_pi[sel])
        mt = float(st.mass_true[-1])
        self.setYRange(min(2.4, mt - 0.6), max(4.4, mt + 0.6), padding=0)


class RankingTable(QtWidgets.QWidget):
    """One row per model, best first: swatch, name, value, a linear bar capped at 3x the best flier (overflow shows the
    multiple), crashes, state. Drones that are down sort last. Click a row to hide / show that model in the plots."""
    CAP = 3.0

    def __init__(self, app):
        super().__init__(); self.app = app; self.order = []
        self.setMinimumHeight(140)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

    def refresh(self, _st=None):
        self.update()

    def _rows(self):
        st = self.app.store
        v, unit, down, crashes = st.ranking_values()
        idx = list(range(len(st.methods)))
        key = lambda i: (bool(down[i]), np.isnan(v[i]), v[i] if np.isfinite(v[i]) else 0.0)
        return sorted(idx, key=key), v, unit, down, crashes

    def paintEvent(self, _e):
        st, th, S = self.app.store, self.app.theme, self.app.S
        p = QtGui.QPainter(self); p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor(th.panel))
        if st is None or st.snap is None:
            p.end(); return
        order, v, unit, down, crashes = self._rows(); self.order = order
        flight = st.mode == "flight"
        W, H = self.width(), self.height(); n = len(order)
        hh = 20 * S; rh = min(38 * S, (H - hh) / max(n, 1))
        f = p.font(); f.setPointSizeF(9 * S); f.setBold(True); p.setFont(f); p.setPen(QtGui.QColor(th.muted))
        fb = QtGui.QFont(f); fb.setPointSizeF(11 * S); fb.setBold(True); fmb = QtGui.QFontMetricsF(fb)
        fn = QtGui.QFont(fb); fn.setBold(False); fmn = QtGui.QFontMetricsF(fn)
        name_w = max(fmn.horizontalAdvance(SHORT[k]) for k in st.methods) + 26 * S
        val_w = fmb.horizontalAdvance("888.8 cm" if flight else "88.888") + 14 * S
        fs_ = QtGui.QFont(f); fs_.setPointSizeF(9.5 * S); fs_.setBold(True)
        state_w = (max(QtGui.QFontMetricsF(fs_).horizontalAdvance(t) for t in ("↻ RESPAWN", "CLIP 100%")) + 8 * S) if flight else 0
        x_w = 30 * S if flight else 0
        cols = dict(rank=6 * S, name=26 * S)
        cols["val"] = cols["name"] + name_w; cols["bar"] = cols["val"] + val_w
        cols["state"] = W - state_w; cols["x"] = cols["state"] - x_w
        bar_w = (cols["x"] - cols["bar"] - 10 * S) if flight else (W - cols["bar"] - 12 * S)
        p.drawText(QtCore.QPointF(cols["name"], 14 * S), "MODEL")
        p.drawText(QtCore.QPointF(cols["val"], 14 * S), "RMSE (t≥2 s)" if flight else "ERROR (2 s)")
        if flight:
            p.drawText(QtCore.QPointF(cols["x"], 14 * S), "✗"); p.drawText(QtCore.QPointF(cols["state"], 14 * S), "STATE")
        fin = [v[i] for i in order if np.isfinite(v[i]) and not down[i]]
        best = min(fin) if fin else None
        cap = self.CAP * best if best else None
        for r, i in enumerate(order):
            k = st.methods[i]; y = hh + r * rh; hidden = k in st.hidden
            col = QtGui.QColor(th.models[k]); fg = QtGui.QColor(th.muted if hidden else th.fg)
            if r == 0 and best is not None and not down[i]:
                hl = QtGui.QColor(th.accent); hl.setAlphaF(0.16); p.setPen(QtCore.Qt.PenStyle.NoPen); p.setBrush(hl)
                p.drawRoundedRect(QtCore.QRectF(2, y + 2, W - 4, rh - 4), 6 * S, 6 * S)
            f.setPointSizeF(11 * S); f.setBold(False); f.setStrikeOut(hidden); p.setFont(f)
            yc = y + rh / 2
            p.setPen(fg); p.drawText(QtCore.QRectF(cols["rank"], y, 18 * S, rh), QtCore.Qt.AlignmentFlag.AlignVCenter, f"{r + 1}")
            p.setPen(QtCore.Qt.PenStyle.NoPen); c2 = QtGui.QColor(col); c2.setAlphaF(0.35 if hidden else 1.0); p.setBrush(c2)
            p.drawEllipse(QtCore.QPointF(cols["name"] + 6 * S, yc), 6 * S, 6 * S)
            p.setPen(fg); p.drawText(QtCore.QRectF(cols["name"] + 18 * S, y, cols["val"] - cols["name"] - 20 * S, rh),
                                     QtCore.Qt.AlignmentFlag.AlignVCenter, SHORT[k])
            f.setStrikeOut(False); f.setBold(True); p.setFont(f)
            if np.isfinite(v[i]):
                txt = f"{v[i]:.1f} cm" if flight else f"{v[i]:.3g}"
            else:
                txt = "–"
            p.drawText(QtCore.QRectF(cols["val"], y, cols["bar"] - cols["val"] - 6 * S, rh), QtCore.Qt.AlignmentFlag.AlignVCenter, txt)
            if cap and np.isfinite(v[i]):                                    # capped linear bar
                frac = min(v[i] / cap, 1.0); over = v[i] > cap
                bh = 9 * S; br = QtCore.QRectF(cols["bar"], yc - bh / 2, bar_w * frac, bh)
                bg = QtGui.QColor(th.grid); p.setPen(QtCore.Qt.PenStyle.NoPen); p.setBrush(bg)
                p.drawRoundedRect(QtCore.QRectF(cols["bar"], yc - bh / 2, bar_w, bh), 3 * S, 3 * S)
                c3 = QtGui.QColor(col); c3.setAlphaF(0.35 if (hidden or down[i]) else 0.95); p.setBrush(c3)
                p.drawRoundedRect(br, 3 * S, 3 * S)
                if over:
                    f.setPointSizeF(9.5 * S); p.setFont(f); p.setPen(QtGui.QColor(th.fg))
                    p.drawText(QtCore.QRectF(cols["bar"] + bar_w - 70 * S, y, 66 * S, rh),
                               QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignRight,
                               f"▶ ×{v[i] / best:.0f}" if v[i] / best >= 10 else f"▶ ×{v[i] / best:.1f}")
                    f.setPointSizeF(11 * S); p.setFont(f)
            if flight:
                p.setPen(QtGui.QColor(th.bad if crashes[i] else th.muted))
                p.drawText(QtCore.QRectF(cols["x"], y, cols["state"] - cols["x"], rh), QtCore.Qt.AlignmentFlag.AlignVCenter,
                           str(crashes[i]))
                if down[i]:
                    s, c = ("↻ RESPAWN", th.warn) if st.snap["inst"]["respawn"] else ("CRASHED", th.bad)
                elif np.isfinite(cf := st.snap["inst"].get("clip_frac", np.full(i + 1, np.nan))[i]):
                    s, c = (f"CLIP {100 * cf:.0f}%", th.warn)          # share of the last ~1 s the clip overrode it
                else:
                    s, c = ("FLYING", th.good)
                f.setPointSizeF(9.5 * S); p.setFont(f); p.setPen(QtGui.QColor(c))
                p.drawText(QtCore.QRectF(cols["state"], y, W - cols["state"], rh), QtCore.Qt.AlignmentFlag.AlignVCenter, s)
        p.end()

    def mousePressEvent(self, e):
        st = self.app.store
        if st is None or not self.order:
            return
        hh = 20 * self.app.S; n = len(self.order); rh = min(38 * self.app.S, (self.height() - hh) / max(n, 1))
        r = int((e.position().y() - hh) // rh)
        if 0 <= r < n:
            k = st.methods[self.order[r]]
            st.hidden.symmetric_difference_update({k})
            self.app.refresh_plots()
