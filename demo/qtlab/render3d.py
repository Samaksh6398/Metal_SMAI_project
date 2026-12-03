"""MuJoCo offscreen renderer (its own EGL context, OSMesa fallback) + the lab's 3D overlays, and the Qt widget that
shows it with MuJoCo-style mouse camera control. Text labels are drawn by Qt (Unicode, crisp, themed) at the projected
position of their 3D anchor, instead of MuJoCo's ASCII-only 3D font."""
from __future__ import annotations

import math
import pickle
import time

import mujoco
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

SHORT = {"nominal": "Nominal", "ridge": "Ridge", "mlp": "MLP", "mlp_refit": "MLP + refit", "metal_v2": "Meta-L",
         "metal_pi": "Meta-L + π̂"}
FORCE_SCALE = 0.035          # m per N (as ood_lab.LabScene)
FORCE_CAP = 40.0             # N: absurd predictions are capped for the view


def rgba(hexc, a=1.0):
    h = hexc.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [a], np.float32)


class SceneRenderer:
    def __init__(self, init, max_w, max_h):
        self.init = init
        self.m = pickle.loads(init["model"]); self.d = mujoco.MjData(self.m)
        self.g_pay = np.asarray(init["g_pay"])
        self.ctx, errs = None, []
        for mod in ("egl", "osmesa"):
            try:
                GL = __import__(f"mujoco.{mod}", fromlist=["GLContext"]).GLContext
                self.ctx = GL(max_w, max_h); self.ctx.make_current(); self.backend = mod
                break
            except Exception as e:                                       # noqa: BLE001
                errs.append(f"{mod}: {e}")
        if self.ctx is None:
            raise RuntimeError("no offscreen OpenGL (" + "; ".join(errs) + ")")
        self.max_w, self.max_h = max_w, max_h
        self.m.vis.global_.offwidth = max(self.m.vis.global_.offwidth, max_w)
        self.m.vis.global_.offheight = max(self.m.vis.global_.offheight, max_h)
        self.con = mujoco.MjrContext(self.m, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.scn = mujoco.MjvScene(self.m, maxgeom=6000)
        self.opt, self.pert, self.cam = mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.MjvCamera()
        self.eye = np.eye(3).flatten()
        self.shadows = True; self.slow = 0.0; self.fast_since = None
        self._path_key, self._path = None, None
        self._static_key, self._n_model, self._n_static = None, -1, 0
        self._z3, self._sz = np.zeros(3), np.array([0.01, 0.01, 0.01])
        self.labels = []
        self.frame_ms = 0.0
        self.fovy = float(self.m.vis.global_.fovy)

    # ------------------------------------------------------------------ camera
    def reset_camera(self, mode, flight_rows, w, h):
        """Frame the active group so it fills a view of this aspect ratio."""
        o = self.init["origins"]; c = self.cam
        c.type = mujoco.mjtCamera.mjCAMERA_FREE; c.azimuth, c.elevation = 90.0, -8.0
        tv = math.tan(math.radians(self.fovy) / 2); aspect = max(w, 1) / max(h, 1)
        if mode == "prediction":
            c.lookat[:] = [o[0][0], o[0][1], 1.4]; c.distance = 1.04 * max(1.05 / (tv * aspect), 0.85 / tv)
        else:
            xs = o[flight_rows][:, 0]; half_w = 0.5 * (xs.max() - xs.min()) + 1.45; half_h = 1.45
            c.lookat[:] = [0.5 * (xs.max() + xs.min()), 0.0, 1.25]
            c.distance = 1.04 * max(half_w / (tv * aspect), half_h / tv)

    def move(self, action, dx, dy):
        mujoco.mjv_moveCamera(self.m, action, dx, dy, self.scn, self.cam)

    # ------------------------------------------------------------------ geoms
    def _add(self, gtype, size, pos, col):
        s = self.scn
        if s.ngeom >= s.maxgeom:
            return None
        g = s.geoms[s.ngeom]
        mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float), self.eye, col)
        s.ngeom += 1
        return g

    def _line(self, a, b, width, col, kind=mujoco.mjtGeom.mjGEOM_CAPSULE):
        s = self.scn
        if s.ngeom >= s.maxgeom:
            return
        g = s.geoms[s.ngeom]; s.ngeom += 1
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, self._sz, self._z3, self.eye, col)
        mujoco.mjv_connector(g, kind, width, a, b)

    def _static(self, st, theme):
        """Faint reference path per lane. mjv_updateScene rewrites only the model's geoms [0, n_model) and resets ngeom, so
        geoms written after them survive in the scene's memory: build them once per (mode, family, theme) and re-expose
        them each frame by restoring ngeom (the trick ood_lab.LabScene used with the viewer's user scene)."""
        fam = st.snap["cond"]["family"]
        key = (st.mode, fam, theme.name, tuple(st.methods))
        n_model = self.scn.ngeom
        if key == self._static_key and n_model == self._n_model:
            self.scn.ngeom = n_model + self._n_static; return
        path = self._ref_path(st.mode, fam); o_all = self.init["origins"]
        for i, k in enumerate(st.methods if st.mode == "flight" else ["truth"]):
            col = rgba(theme.models.get(k, "#BBBBBB"), 0.28)
            P = path + o_all[st.rows[i]]
            for j in range(0, len(P) - 1):
                self._line(P[j], P[j + 1], 0.006, col)
        self._static_key, self._n_model, self._n_static = key, n_model, self.scn.ngeom - n_model

    def _ref_path(self, mode, family):
        if (mode, family) != self._path_key:
            from lab import TrajGen
            g = TrajGen(family)
            self._path = np.array([g._shape(phi)[0] for phi in np.linspace(0, 16, 97)]) + [0, 0, g.Z0]
            self._path_key = (mode, family)
        return self._path

    def _overlays(self, st, theme):
        snap = st.snap; mode = st.mode; o_all = self.init["origins"]
        rows = st.rows
        self.labels = []
        self._static(st, theme)
        if not len(st.t):
            return
        P = st.p[-250:]; pref = st.p_ref[-1]
        if mode == "prediction":
            o = o_all[rows[0]]; p = P[-1, 0]
            self._add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.022, 0, 0], pref + o, np.array([0.9, 0.9, 0.9, 0.45], np.float32))
            tr = P[:, 0]
            for j in range(0, len(tr) - 5, 5):
                self._line(tr[j], tr[j + 5], 0.01, np.array([0.78, 0.78, 0.76, 0.8], np.float32))
            ins = snap["inst"]
            if ins.get("F_true") is not None:
                F0 = np.asarray(ins["F_true"])
                self._line(p, p + FORCE_SCALE * F0, 0.03, rgba(theme.truth if theme.name == "dark" else "#F0F0F0"),
                           mujoco.mjtGeom.mjGEOM_ARROW)
                for i, k in enumerate(st.methods):
                    if k in st.hidden:
                        continue
                    a = p + np.array([(i + 1) * 0.085, -0.04, 0.0])
                    F = np.asarray(ins["F"][i]); n = np.linalg.norm(F)
                    if n > 0.05:
                        F = F * min(1.0, FORCE_CAP / n)
                        self._line(a, a + FORCE_SCALE * F, 0.022, rgba(theme.models[k], 0.95), mujoco.mjtGeom.mjGEOM_ARROW)
                top = p[2] + max(0.55, FORCE_SCALE * max(F0[2], 0) + 0.2)
                mv = st.mass_est[-1] if len(st.mass_est) else float("nan")
                self.labels.append((np.array([p[0], p[1], top]), f"true-model flight  ·  Meta-L mass {mv:.2f} kg "
                                    f"(true {snap['true_mass']:.2f})", theme.fg, None))
        else:
            ins = snap["inst"]; rm, cr, cn, ne = ins["rmse"], ins["crashed"], ins["crashes"], ins["n_err"]
            for i, k in enumerate(st.methods):
                c = rgba(theme.models[k], 0.95); o = o_all[rows[i]]
                r = pref + o; p = P[-1, i]
                self._add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.03, 0, 0], r, np.array([0.9, 0.9, 0.9, 0.45], np.float32))
                tr = P[:, i]; ok = np.isfinite(tr).all(1)
                for j in range(0, len(tr) - 8, 8):                  # every 8th entry (80 ms): smooth enough, 40% the geoms
                    if ok[j] and ok[j + 8] and np.linalg.norm(tr[j + 8] - tr[j]) < 1.0:
                        self._line(tr[j], tr[j + 8], 0.014, c)
                if cr[i]:
                    self._add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.12, 0, 0], r + [0, 0, 0.3], np.array([0.9, 0.1, 0.1, 0.9], np.float32))
                elif np.linalg.norm(p - r) > 0.03:
                    self._line(p, r, 0.01, np.array([0.95, 0.25, 0.25, 0.9], np.float32))
                if cr[i]:
                    txt = "CRASHED" + ("  ↻" if ins["respawn"] else "")
                else:
                    txt = f"{rm[i]:.1f} cm" if ne[i] > 0 else "–"
                if cn[i]:
                    txt += f"  ✗{cn[i]}"
                z = (max(p[2], 0.2) if not cr[i] else r[2]) + 0.62
                self.labels.append((np.array([o[0], o[1], z]), SHORT[k] + "   " + txt, theme.models[k], k))

    # ------------------------------------------------------------------ frame
    def render(self, st, theme, w, h):
        """Render the current store state into an (h, w, 3) uint8 image (bottom-up rows, as OpenGL reads them)."""
        t0 = time.perf_counter()
        w, h = min(w, self.max_w), min(h, self.max_h)
        snap = st.snap
        self.d.qpos[:] = snap["qpos"]
        self.m.geom_rgba[self.g_pay, 3] = snap["pay_alpha"]; self.m.geom_size[self.g_pay, 0] = snap["pay_size"]
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_camlight(self.m, self.d)
        self.ctx.make_current()
        f = self.scn.flags
        f[mujoco.mjtRndFlag.mjRND_SHADOW] = int(self.shadows); f[mujoco.mjtRndFlag.mjRND_REFLECTION] = int(self.shadows)
        mujoco.mjv_updateScene(self.m, self.d, self.opt, self.pert, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        self._overlays(st, theme)
        rect = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjr_render(rect, self.scn, self.con)
        buf = np.empty((h, w, 3), np.uint8)
        mujoco.mjr_readPixels(buf, None, rect, self.con)
        self.glcam = self.scn.camera[0]; self.aspect = w / max(h, 1)
        dt = time.perf_counter() - t0
        self.frame_ms = 0.9 * self.frame_ms + 0.1 * 1e3 * dt if self.frame_ms else 1e3 * dt
        self._adapt()
        return buf

    def _adapt(self):
        """Shadows off when frames get slow (> 22 ms), back on after 5 s of fast frames (< 11 ms)."""
        if self.shadows and self.frame_ms > 22:
            self.shadows = False; self.fast_since = None
        elif not self.shadows and self.frame_ms < 11:
            self.fast_since = self.fast_since or time.time()
            if time.time() - self.fast_since > 5.0:
                self.shadows = True
        else:
            self.fast_since = None

    def project(self, P, w, h):
        """World point -> widget pixel (x, y) through the camera of the last render; None if behind the camera."""
        c = self.glcam
        pos, fw, up = np.asarray(c.pos), np.asarray(c.forward), np.asarray(c.up)
        right = np.cross(fw, up); v = np.asarray(P) - pos
        z = v @ fw
        if z <= 1e-6:
            return None
        tv = math.tan(math.radians(self.fovy) / 2)
        nx = (v @ right) / (z * tv * self.aspect); ny = (v @ up) / (z * tv)
        return (0.5 * (nx + 1) * w, 0.5 * (1 - ny) * h)


class View3D(QtWidgets.QWidget):
    """The 3D view: shows the renderer's image, draws labels + HUD, and turns mouse drags into camera moves."""
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setMinimumSize(320, 200)
        self.setMouseTracking(False)
        self.img = None; self._buf = None; self._last = None; self._btn = None
        self.message = "loading models…"
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)

    def frame(self):
        r, st = self.app.renderer, self.app.store
        if r is None or st is None or st.snap is None:
            self.update(); return
        w, h = self.width(), self.height()
        self._buf = r.render(st, self.app.theme, w, h)
        hh, ww = self._buf.shape[:2]
        self.img = QtGui.QImage(self._buf.data, ww, hh, 3 * ww, QtGui.QImage.Format.Format_RGB888)
        self.update()

    def paintEvent(self, _e):
        p = QtGui.QPainter(self); th = self.app.theme
        p.fillRect(self.rect(), QtGui.QColor(th.panel))
        if self.img is None:
            p.setPen(QtGui.QColor(th.muted)); f = p.font(); f.setPointSizeF(16 * self.app.S); p.setFont(f)
            p.drawText(self.rect(), QtCore.Qt.AlignmentFlag.AlignCenter, self.message); p.end(); return
        W, H = self.width(), self.height(); iw, ih = self.img.width(), self.img.height()
        p.save(); p.translate(0, H); p.scale(W / iw, -H / ih); p.drawImage(0, 0, self.img); p.restore()   # GL rows are bottom-up
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing); p.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing)
        self._labels(p, th, W, H)
        self._hud(p, th, W, H)
        p.end()

    def _chip(self, p, x, y, text, fg, bg, bold=True, pt=11.0, align_center=False):
        f = p.font(); f.setPointSizeF(pt * self.app.S); f.setBold(bold); p.setFont(f)
        fm = QtGui.QFontMetricsF(f); tw, th_ = fm.horizontalAdvance(text), fm.height()
        pad = 6 * self.app.S
        if align_center:
            x -= 0.5 * (tw + 2 * pad)
        r = QtCore.QRectF(x, y, tw + 2 * pad, th_ + pad)
        p.setPen(QtCore.Qt.PenStyle.NoPen); p.setBrush(bg); p.drawRoundedRect(r, 5 * self.app.S, 5 * self.app.S)
        p.setPen(QtGui.QColor(fg)); p.drawText(r, QtCore.Qt.AlignmentFlag.AlignCenter, text)
        return r

    def _labels(self, p, th, W, H):
        r = self.app.renderer
        bg = QtGui.QColor(th.panel); bg.setAlphaF(0.78)
        for k, (P, text, col, key) in enumerate(r.labels):
            q = r.project(P, W, H)
            if q is None or key in self.app.store.hidden:
                continue
            y = q[1] - (14 * self.app.S if k % 2 else 0)          # stagger neighbours a little
            self._chip(p, q[0], y, text, col, bg, pt=10.5, align_center=True)

    def _hud(self, p, th, W, H):
        st, S = self.app.store, self.app.S
        snap = st.snap; x, y = 12 * S, 10 * S
        bg = QtGui.QColor(th.panel); bg.setAlphaF(0.85)
        r = self._chip(p, x, y, snap["mode"].upper(), "white", QtGui.QColor(th.accent), pt=11.5); x = r.right() + 8 * S
        r = self._chip(p, x, y, f"t = {snap['t']:5.1f} s", th.fg, bg, bold=False); x = r.right() + 8 * S
        if snap["paused"]:
            r = self._chip(p, x, y, "PAUSED", "white", QtGui.QColor(th.warn)); x = r.right() + 8 * S
        else:
            rt = snap["rt"]; col = th.good if rt >= 0.9 else th.warn
            r = self._chip(p, x, y, f"sim {rt:.2f}× real time", col, bg); x = r.right() + 8 * S
        if self.app.recorder.on:
            r = self._chip(p, x, y, "● REC", "white", QtGui.QColor(th.bad)); x = r.right() + 8 * S
        if snap["mode"] == "flight" and snap.get("clip"):
            r = self._chip(p, x, y, "SAFETY CLIP \u00b12\u03c3 on Ridge \u00b7 MLP \u00b7 MLP+refit", th.warn, bg); x = r.right() + 8 * S
        if snap["mode"] == "prediction":
            self._chip(p, 12 * S, H - 34 * S, "arrows: force beyond the URDF model  ·  white = truth, colours = each "
                       "model's prediction", th.fg, bg, bold=False, pt=10)

    # ------------------------------------------------------------------ camera control
    def mousePressEvent(self, e):
        self._last = e.position(); self._btn = e.button()

    def mouseReleaseEvent(self, _e):
        self._last = None

    def mouseMoveEvent(self, e):
        r = self.app.renderer
        if r is None or self._last is None:
            return
        d = e.position() - self._last; self._last = e.position()
        h = max(self.height(), 1); shift = bool(e.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        A = mujoco.mjtMouse
        if self._btn == QtCore.Qt.MouseButton.LeftButton:
            act = A.mjMOUSE_ROTATE_H if shift else A.mjMOUSE_ROTATE_V
        elif self._btn == QtCore.Qt.MouseButton.RightButton:
            act = A.mjMOUSE_MOVE_H if shift else A.mjMOUSE_MOVE_V
        else:
            act = A.mjMOUSE_ZOOM
        r.move(act, d.x() / h, d.y() / h)

    def wheelEvent(self, e):
        if self.app.renderer is not None:
            self.app.renderer.move(mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * e.angleDelta().y() / 120.0)

    def mouseDoubleClickEvent(self, _e):
        self.app.reset_camera()
