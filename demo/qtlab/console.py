"""The presenter console: story navigator with the speaker caption, mode, trajectory, the four knobs (green band = the
training range, red = beyond what any controller can fly, locked unless Extreme is on), URDF and Extreme toggles, Back to
normal, presets, reset / pause / record, toasts and the OOD gauges. Every control sends one LabControl action."""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from qtlab.gauges import Gauges

KNOBS = [("speed", "Speed", 0.25, 3.0, "×"), ("base_mass", "Drone mass", 1.6, 3.2, "kg"),
         ("payload", "Payload", 0.0, 1.6, "kg"), ("link_scale", "Arm-link mass", 0.5, 2.5, "×")]
RANGE_KEY = {"base_mass": "base_mass_kg", "payload": "payload_kg", "link_scale": "link_mass_scale"}
FAMILY_SHORT = {"fig8_vertical": "Figure-8 vertical", "fig8_horizontal": "Figure-8 horizontal", "circle_vertical": "Circle",
                "multisine": "Multisine (training)", "steps": "Point-to-point jumps", "hover": "Hover"}
PRESET_BUTTONS = [("Heavy payload", "5"), ("Heavy drone", "6"), ("Fast (2x)", "7"), ("Everything OOD", "8")]
DEBOUNCE_MS = 250


def knob_bands(c, lab_mod, ranges, cfg, extreme):
    """{key: (band_lo, band_hi, red_from or None)}: as lab_panel._knob_bands (speed: the multiplier at which this
    trajectory's peaks reach the training p99; red: values the true model could no longer fly from here)."""
    out = {}
    for key, _n, lo, hi, _u in KNOBS:
        if key == "speed":
            g = lab_mod.TrajGen(c.family); V1, A1, Q1 = g.peak(1.0); R = ranges
            cand = [R["speed_m_s"]["p99"] / V1 if V1 > 1e-6 else hi, np.sqrt(R["accel_m_s2"]["p99"] / A1) if A1 > 1e-6 else hi,
                    R["arm_rate_rad_s"]["p99"] / Q1 if Q1 > 1e-6 else hi]
            b0, b1 = lo, min(hi, min(cand))
        else:
            b0, b1 = ranges[RANGE_KEY[key]]
        red = None
        if not extreme and not lab_mod.feasible(replace(c, **{key: hi}), cfg):
            a_, b_ = getattr(c, key), hi
            if lab_mod.feasible(replace(c, **{key: a_}), cfg):
                for _ in range(14):
                    m = 0.5 * (a_ + b_)
                    a_, b_ = (m, b_) if lab_mod.feasible(replace(c, **{key: m}), cfg) else (a_, m)
                red = a_
            else:
                red = getattr(c, key)
        out[key] = (b0, b1, red)
    return out


class BandSlider(QtWidgets.QWidget):
    committed = QtCore.Signal(str, float)

    def __init__(self, app, key, name, lo, hi, unit):
        super().__init__(); self.app = app
        self.key, self.name, self.lo, self.hi, self.unit = key, name, lo, hi, unit
        self.value, self.band, self.red, self.dragging = lo, (lo, lo), None, False
        self.timer = QtCore.QTimer(self); self.timer.setSingleShot(True); self.timer.timeout.connect(self._commit)
        self.setMinimumHeight(int(54 * app.S)); self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

    def set_state(self, value, band, red):
        if not self.dragging:
            self.value = float(value)
        self.band, self.red = band, red; self.update()

    def _track(self):
        S = self.app.S; m = 12 * S
        return QtCore.QRectF(m, self.height() - 22 * S, self.width() - 2 * m, 10 * S)

    def _x(self, v):
        r = self._track(); return r.left() + r.width() * (np.clip(v, self.lo, self.hi) - self.lo) / (self.hi - self.lo)

    def _v(self, x):
        r = self._track(); v = self.lo + (x - r.left()) / max(r.width(), 1) * (self.hi - self.lo)
        return float(np.clip(round(v / 0.01) * 0.01, self.lo, self.hi))

    def paintEvent(self, _e):
        th, S = self.app.theme, self.app.S
        p = QtGui.QPainter(self); p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        f = p.font(); f.setPointSizeF(9.5 * S); f.setBold(True); p.setFont(f); p.setPen(QtGui.QColor(th.muted))
        p.drawText(QtCore.QRectF(12 * S, 0, self.width(), 22 * S), QtCore.Qt.AlignmentFlag.AlignVCenter, self.name.upper())
        f.setPointSizeF(13 * S); p.setFont(f); p.setPen(QtGui.QColor(th.fg))
        p.drawText(QtCore.QRectF(0, 0, self.width() - 12 * S, 24 * S),
                   QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignRight, f"{self.value:.2f} {self.unit}")
        r = self._track()
        p.setPen(QtCore.Qt.PenStyle.NoPen); p.setBrush(QtGui.QColor(th.grid)); p.drawRoundedRect(r, 5 * S, 5 * S)
        g = QtGui.QColor(th.good); g.setAlphaF(0.45); p.setBrush(g)
        p.drawRect(QtCore.QRectF(self._x(self.band[0]), r.top(), self._x(self.band[1]) - self._x(self.band[0]), r.height()))
        if self.red is not None:
            b = QtGui.QColor(th.bad); b.setAlphaF(0.45); p.setBrush(b)
            p.drawRect(QtCore.QRectF(self._x(self.red), r.top(), r.right() - self._x(self.red), r.height()))
        p.setBrush(QtGui.QColor(th.accent)); p.drawRoundedRect(QtCore.QRectF(r.left(), r.top() + 3 * S, self._x(self.value) - r.left(),
                                                                             r.height() - 6 * S), 2 * S, 2 * S)
        p.setBrush(QtGui.QColor(th.fg)); p.setPen(QtGui.QPen(QtGui.QColor(th.bg), 2 * S))
        p.drawEllipse(QtCore.QPointF(self._x(self.value), r.center().y()), 10 * S, 10 * S)
        p.end()

    def mousePressEvent(self, e):
        self.dragging = True; self._set(e.position().x())

    def mouseMoveEvent(self, e):
        if self.dragging:
            self._set(e.position().x())

    def mouseReleaseEvent(self, e):
        self._set(e.position().x()); self.dragging = False; self.timer.stop(); self._commit()

    def _set(self, x):
        self.value = self._v(x); self.update(); self.timer.start(DEBOUNCE_MS)

    def _commit(self):
        self.committed.emit(self.key, self.value)


def _btn(text, checkable=False, name=None, tip=None):
    b = QtWidgets.QPushButton(text); b.setCheckable(checkable); b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
    if name:
        b.setObjectName(name)
    if tip:
        b.setToolTip(tip)
    return b


def _section(text):
    l = QtWidgets.QLabel(text); l.setObjectName("muted"); return l


class Console(QtWidgets.QWidget):
    def __init__(self, app, wide=True):
        super().__init__(); self.app = app; self.wide = wide; S = app.S
        self.toast_until = 0.0; self._bands_key = None
        outer = QtWidgets.QHBoxLayout(self) if wide else QtWidgets.QVBoxLayout(self)
        m = int(16 * S); outer.setContentsMargins(m, m, m, m); outer.setSpacing(int(16 * S))
        # ---------------------------------------------------------------- story + caption (+ gauges when wide)
        left = QtWidgets.QVBoxLayout(); left.setSpacing(int(8 * S)); left.setContentsMargins(0, 0, 0, 0)
        title = QtWidgets.QLabel("OOD LAB"); title.setObjectName("h1")
        self.status = QtWidgets.QLabel("loading models…"); self.status.setObjectName("muted")
        left.addWidget(title); left.addWidget(self.status)
        left.addWidget(_section("STORY  (← / →, PageUp / PageDown, clicker)"))
        nav = QtWidgets.QHBoxLayout()
        self.b_back, self.b_next = _btn("◀  Back"), _btn("Next  ▶")
        self.story_lbl = QtWidgets.QLabel("free play"); self.story_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.b_back.clicked.connect(lambda: app.send("story", -1)); self.b_next.clicked.connect(lambda: app.send("story", 1))
        nav.addWidget(self.b_back); nav.addWidget(self.story_lbl, 1); nav.addWidget(self.b_next); left.addLayout(nav)
        self.caption = QtWidgets.QLabel("Story mode: ▶ steps through the talk — or just change anything.")
        self.caption.setObjectName("caption"); self.caption.setWordWrap(True)
        self.caption.setMinimumHeight(int(70 * S)); self.caption.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        left.addWidget(self.caption)
        self.scenes = QtWidgets.QListWidget(); self.scenes.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        for i, (t, _c) in enumerate(app.init["story"]):
            self.scenes.addItem(f"{i + 1:2d}.  {t}")
        self.scenes.itemClicked.connect(lambda it: app.send("story_goto", self.scenes.row(it)))
        if wide:
            self.scenes.setFixedHeight(int(len(app.init["story"]) * 31 * S + 14)); left.addWidget(self.scenes)
            self.scenes.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            left.addWidget(_section("OUT-OF-DISTRIBUTION READOUT"))
            self.gauges = Gauges(app, compact=True); self.gauges.setMinimumHeight(int(330 * S)); left.addWidget(self.gauges, 1)
        else:
            self.gauges = None                               # narrow: the audience view shows the gauges already
        # ---------------------------------------------------------------- controls
        right = QtWidgets.QVBoxLayout(); right.setSpacing(int(8 * S))
        right.addWidget(_section("MODE  (1 / 2)"))
        row = QtWidgets.QHBoxLayout(); self.b_mode = {}
        for mode, txt in (("prediction", "PREDICTION"), ("flight", "FLIGHT")):
            b = _btn(txt, True); b.clicked.connect(lambda _=False, mode=mode: app.send("mode", mode)); row.addWidget(b)
            self.b_mode[mode] = b
        right.addLayout(row)
        right.addWidget(_section("TRAJECTORY"))
        grid = QtWidgets.QGridLayout(); grid.setSpacing(int(6 * S)); self.b_fam = {}
        for i, fam in enumerate(app.init["families"]):
            b = _btn(FAMILY_SHORT.get(fam, fam), True); b.clicked.connect(lambda _=False, fam=fam: app.send("set", family=fam))
            grid.addWidget(b, i // 2, i % 2); self.b_fam[fam] = b
        right.addLayout(grid)
        right.addWidget(_section("KNOBS  (green = training range, red = no controller can fly it)"))
        self.sliders = {}
        for key, name, lo, hi, unit in KNOBS:
            s = BandSlider(app, key, name, lo, hi, unit); s.committed.connect(lambda k, v: app.send("set", **{k: v}))
            right.addWidget(s); self.sliders[key] = s
        row = QtWidgets.QHBoxLayout()
        self.b_know = _btn("URDF update", True, tip="Give the physics models the new drone / arm masses (payload stays unknown)")
        self.b_ext = _btn("Extreme", True, name="danger", tip="Unlock the knobs past what any controller can fly")
        self.b_know.clicked.connect(lambda: app.send("set", models_know=not app.store.cond["models_know"]))
        self.b_ext.clicked.connect(lambda: app.send("extreme"))
        self.b_clip = _btn("Safety clip", True, tip="Flight: hold Ridge, MLP and MLP+refit within \u00b12\u03c3 (training) of URDF "
                           "physics so they cannot crash. Meta-L is never clipped. Prediction mode never clips.")
        self.b_clip.clicked.connect(lambda: app.send("clip"))
        row.addWidget(self.b_know); row.addWidget(self.b_clip); row.addWidget(self.b_ext); right.addLayout(row)
        self.b_normal = _btn("BACK TO NORMAL   (0)", name="normal"); self.b_normal.clicked.connect(lambda: app.send("normal"))
        right.addWidget(self.b_normal)
        right.addWidget(_section("PRESETS"))
        grid = QtWidgets.QGridLayout(); grid.setSpacing(int(6 * S))
        for i, (nm, key) in enumerate(PRESET_BUTTONS):
            b = _btn(f"{nm}   ({key})"); b.clicked.connect(lambda _=False, nm=nm: app.send("preset", nm)); grid.addWidget(b, i // 2, i % 2)
        right.addLayout(grid)
        row = QtWidgets.QHBoxLayout()
        self.b_reset, self.b_pause, self.b_rec = _btn("Reset  (4)"), _btn("Pause  (space)", True), _btn("● Record  (9)", True, "rec")
        self.b_reset.clicked.connect(lambda: app.send("reset")); self.b_pause.clicked.connect(lambda: app.send("pause"))
        self.b_rec.clicked.connect(app.toggle_record)
        for b in (self.b_reset, self.b_pause, self.b_rec):
            row.addWidget(b)
        right.addLayout(row)
        self.toast = QtWidgets.QLabel(""); self.toast.setWordWrap(True); self.toast.setMinimumHeight(int(40 * S))
        right.addWidget(self.toast)
        self.keys = QtWidgets.QLabel("C safety clip · T theme · F11 fullscreen · F2 swap screens · F3 one / two windows · "
                                     "Ctrl+Q quit · 3D: drag rotate, right-drag pan, scroll zoom, double-click reset")
        self.keys.setObjectName("muted"); self.keys.setWordWrap(True)
        if wide:
            right.addWidget(self.keys)
        self.preview = None
        if wide:                                             # what the audience sees (you face them, not the projector)
            right.addWidget(_section("PROJECTOR VIEW  (live)"))
            self.preview = QtWidgets.QLabel(); self.preview.setMinimumHeight(int(160 * S))
            self.preview.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.preview.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored)
            right.addWidget(self.preview, 1); self._prev_t = 0.0
        else:
            right.addStretch(1)
        if wide:
            lw, rw = QtWidgets.QWidget(), QtWidgets.QWidget(); lw.setLayout(left); rw.setLayout(right)
            outer.addWidget(lw, 5); outer.addWidget(rw, 6)
        else:
            outer.addLayout(left); outer.addLayout(right)
        for b in self.findChildren(QtWidgets.QPushButton):   # never squash a button below its text
            b.setMinimumHeight(int((50 if b.objectName() == "normal" else 34) * S))
        self.setEnabled(False)

    # ------------------------------------------------------------------ store -> widgets
    def sync(self):
        st, app = self.app.store, self.app
        if st is None or st.snap is None:
            return
        self.setEnabled(True)
        s, c = st.snap, st.cond
        for m, b in self.b_mode.items():
            b.setChecked(s["mode"] == m)
        for f, b in self.b_fam.items():
            b.setChecked(c["family"] == f)
        self.b_know.setChecked(bool(c["models_know"])); self.b_ext.setChecked(bool(s["extreme"]))
        w = self.wide                                    # narrow: three toggles share 440 px, so short labels
        self.b_know.setText(("URDF updated  ✓" if w else "URDF ✓") if c["models_know"] else ("URDF update: off" if w else "URDF: off"))
        self.b_ext.setText("EXTREME: ON" if s["extreme"] else "Extreme: off")
        self.b_clip.setChecked(bool(s["clip"]))
        self.b_clip.setText(("Clip \u00b12\u03c3: ON  (C)" if w else "Clip: ON") if s["clip"] else ("Clip: off  (C)" if w else "Clip: off"))
        self.b_pause.setChecked(bool(s["paused"])); self.b_pause.setText("Resume  (space)" if s["paused"] else "Pause  (space)")
        self.b_rec.setChecked(app.recorder.on); self.b_rec.setText("■ Stop rec  (9)" if app.recorder.on else "● Record  (9)")
        key = (tuple(sorted(c.items())), bool(s["extreme"]))
        if key != self._bands_key:
            import lab as lab_mod
            from lab import Conditions
            self._bands = knob_bands(Conditions(**c), lab_mod, app.ranges, app.cfg, s["extreme"]); self._bands_key = key
        for k, sl in self.sliders.items():
            b0, b1, red = self._bands[k]; sl.set_state(c[k], (b0, b1), red)
        sto = s["story"]
        if sto:
            self.story_lbl.setText(f"scene {sto['i'] + 1} / {sto['n']}")
            # narrow = single window: the audience banner right beside the console already shows the caption
            self.caption.setText(f"<b>{sto['i'] + 1}. {sto['title']}</b>" + (f"<br>{sto['caption']}" if self.wide else
                                 "<br>(caption: banner above the 3D view)"))
            self.scenes.setCurrentRow(sto["i"])
        else:
            self.story_lbl.setText("free play"); self.scenes.clearSelection()
        if self.gauges is not None:
            self.gauges.refresh()

    def show_toast(self, text, level="warn", secs=6.0):
        th = self.app.theme
        col = {"warn": th.warn, "bad": th.bad, "good": th.good, "info": th.fg}.get(level, th.warn)
        self.toast.setStyleSheet(f"color: {col}; font-weight: 600;"); self.toast.setText(text)
        self.toast_until = time.time() + secs

    def tick(self):
        st = self.app.store
        if st is not None and st.snap is not None:
            s = st.snap
            self.status.setText(f"{s['mode'].upper()}  ·  t = {s['t']:.1f} s  ·  sim {s['rt']:.2f}× real time  "
                                f"·  {s['tick_ms']:.1f} ms / tick" + ("  ·  PAUSED" if s["paused"] else ""))
        if self.toast.text() and time.time() > self.toast_until:
            self.toast.setText("")
        if self.preview is not None and self.app.audience is not None and time.time() - self._prev_t > 0.25:
            self._prev_t = time.time()
            pm = self.app.audience.view3d.grab()
            self.preview.setPixmap(pm.scaled(self.preview.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                             QtCore.Qt.TransformationMode.SmoothTransformation))
