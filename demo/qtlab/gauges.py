"""OOD readout: a headline (IN DISTRIBUTION / AT THE EDGE OF TRAINING / OUT OF DISTRIBUTION, naming the worst factors)
and one gauge per factor against its training band (lab.ood_gauges). Recomputed only when the conditions change."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets


class Gauges(QtWidgets.QWidget):
    def __init__(self, app, compact=False):
        super().__init__(); self.app = app; self.compact = compact
        self.G, self.head, self._key = None, None, None
        self.setMinimumHeight(160)

    def refresh(self):
        st = self.app.store
        if st is None or st.snap is None:
            return
        key = tuple(sorted(st.cond.items()))
        if key != self._key:
            from lab import Conditions, ood_gauges
            self.G, self.head = ood_gauges(Conditions(**st.cond), self.app.ranges, self.app.cfg); self._key = key
            self.update()

    @staticmethod
    def _value_text(g):
        return ("▶ " if g["val"] > g["vmax"] else "") + f"{g['fmt'].format(g['val'])} {g['unit']}"

    def status_color(self, s):
        th = self.app.theme
        return {"in": th.good, "edge": th.warn, "out": th.bad}[s]

    def paintEvent(self, _e):
        p = QtGui.QPainter(self); p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        th, S = self.app.theme, self.app.S
        p.fillRect(self.rect(), QtGui.QColor(th.panel))
        if self.G is None:
            p.end(); return
        W, H = self.width(), self.height()
        head, lvl, detail = self.head
        f = p.font(); f.setPointSizeF((15 if self.compact else 19) * S); f.setBold(True); p.setFont(f)
        p.setPen(QtGui.QColor(self.status_color(lvl)))
        hh = (26 if self.compact else 32) * S
        p.drawText(QtCore.QRectF(0, 0, W, hh), QtCore.Qt.AlignmentFlag.AlignVCenter, head)
        f.setPointSizeF(10.5 * S); f.setBold(False); p.setFont(f); p.setPen(QtGui.QColor(th.fg))
        dh = 20 * S
        p.drawText(QtCore.QRectF(0, hh, W, dh), QtCore.Qt.AlignmentFlag.AlignVCenter, detail)
        y0 = hh + dh + 6 * S; n = len(self.G); rh = (H - y0) / max(n, 1)
        fz = 10.5 * S
        for _ in range(6):                                   # shrink the font until names + bar + values fit
            f.setPointSizeF(fz); fb = QtGui.QFont(f); fb.setBold(True)
            fm, fmb = QtGui.QFontMetricsF(f), QtGui.QFontMetricsF(fb)
            name_w = max(fm.horizontalAdvance(g["name"]) for g in self.G) + 10 * S
            val_w = max(fmb.horizontalAdvance(self._value_text(g)) for g in self.G if g.get("kind") != "category") + 10 * S
            if W - name_w - val_w >= 70 * S or fz < 7.5 * S:
                break
            fz *= 0.92
        x0 = name_w; x1 = max(x0 + 50 * S, W - val_w)
        for i, g in enumerate(self.G):
            y = y0 + i * rh; yc = y + rh / 2; col = QtGui.QColor(self.status_color(g["status"]))
            f.setPointSizeF(fz); f.setBold(False); p.setFont(f); p.setPen(QtGui.QColor(th.fg))
            p.drawText(QtCore.QRectF(0, y, x0 - 6 * S, rh), QtCore.Qt.AlignmentFlag.AlignVCenter, g["name"])
            if g.get("kind") == "category":
                f.setBold(True); p.setFont(f); p.setPen(col)
                txt = ("✓ " if g["status"] == "in" else "⚠ ") + g["text"] + ("" if g["status"] == "in" else "  — not in training")
                txt = QtGui.QFontMetricsF(f).elidedText(txt, QtCore.Qt.TextElideMode.ElideRight, W - x0)
                p.drawText(QtCore.QRectF(x0, y, W - x0, rh), QtCore.Qt.AlignmentFlag.AlignVCenter, txt)
                continue
            sx = lambda v: x0 + (x1 - x0) * (np.clip(v, g["vmin"], g["vmax"]) - g["vmin"]) / (g["vmax"] - g["vmin"])
            bh = min(12 * S, 0.5 * rh)
            p.setPen(QtCore.Qt.PenStyle.NoPen); p.setBrush(QtGui.QColor(th.grid))
            p.drawRoundedRect(QtCore.QRectF(x0, yc - bh / 2, x1 - x0, bh), 3 * S, 3 * S)
            band = QtGui.QColor(th.good); band.setAlphaF(0.38); p.setBrush(band)
            p.drawRect(QtCore.QRectF(sx(g["lo"]), yc - bh / 2, sx(g["hi"]) - sx(g["lo"]), bh))
            if g.get("limit") is not None:
                p.setPen(QtGui.QPen(QtGui.QColor(th.bad), 2.4 * S)); xl = sx(g["limit"])
                p.drawLine(QtCore.QPointF(xl, yc - bh), QtCore.QPointF(xl, yc + bh))
            p.setPen(QtCore.Qt.PenStyle.NoPen); c2 = QtGui.QColor(col); c2.setAlphaF(0.9); p.setBrush(c2)
            p.drawRect(QtCore.QRectF(x0, yc - bh * 0.18, max(sx(g["val"]) - x0, 1.0), bh * 0.36))
            p.setPen(QtGui.QPen(QtGui.QColor(th.fg if g["status"] == "in" else col), 3 * S))
            xv = sx(g["val"]); p.drawLine(QtCore.QPointF(xv, yc - bh * 0.8), QtCore.QPointF(xv, yc + bh * 0.8))
            f.setBold(g["status"] != "in"); p.setFont(f); p.setPen(col if g["status"] != "in" else QtGui.QColor(th.fg))
            p.drawText(QtCore.QRectF(x1 + 8 * S, y, W - x1 - 8 * S, rh), QtCore.Qt.AlignmentFlag.AlignVCenter,
                       self._value_text(g))
        p.end()
