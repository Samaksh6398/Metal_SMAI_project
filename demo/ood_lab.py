"""OOD lab: push the trained models out of their training distribution, live, and watch what happens.

    python demo/ood_lab.py                  MuJoCo window + control panel; anyone can drive it
    python demo/ood_lab.py --tour           same, with the scripted 90 s story driving the knobs (you narrate)
    python demo/ood_lab.py --tour --video videos/ood_lab_tour.mp4      offscreen recording of the tour (backup)

PREDICTION (key 1)  one drone flown by the true model (true attitude model too); nominal, ridge, MLP, MLP + refit and
                    Meta-L all predict its residual force live. Arrows at the drone: black = true force beyond the
                    URDF model, colours = each model's prediction.
FLIGHT (key 2)      six drones; each model is the feed-forward of its own drone. The sixth, Meta-L + pi-hat attitude,
                    is Meta-L whose identified parameters also drive the attitude loop's inverse dynamics.
                    Crashed drones respawn after 3 s; the panel counts the crashes.
Knobs: trajectory, speed, drone mass, payload, arm-link mass. Green band = seen in training. With Extreme off, a knob
stops where even the true model could no longer fly (thrust / torque limits). "URDF update" gives the physics models
the new drone / arm masses (the payload stays unknown).
Keys in the MuJoCo window: 1 prediction, 2 flight, 3 or space pause, 4 reset, 5 heavy payload, 6 heavy drone,
7 fast, 8 everything OOD, 9 record on/off, 0 back to normal, C safety clip of the flight baselines (lab.ClipFF;
starts on, --clip off); story mode: right arrow / PageDown next scene, left
arrow / PageUp back (a presentation clicker works), or the arrows in the panel.
"""
from __future__ import annotations

import argparse
import datetime
import os
import shutil
import subprocess
import sys
import threading
import time

from shutdown import Shutdown  # noqa: E402  (shared with ood_lab_qt)

HERE = os.path.dirname(os.path.abspath(__file__))
VIZ = os.path.dirname(HERE)
from metal_root import default_metal_root  # noqa: E402  (MetaL/ in the repo root)

TOUR = ("0:normal;8:preset=Heavy payload;16:speed=2.0;24:set=speed 1.0, payload 0.3, base_mass 3.0;30:know=1;"
        "36:set=base_mass 2.2, family steps;36:know=0;44:link_scale=1.8;52:mode=flight;52:normal;64:payload=1.2")


def _clip_caption(path=os.path.join(VIZ, "results", "safety_clip", "safety_clip_eval.json")):
    """Story caption of the safety-clip scene, with its numbers read from the evaluation (never typed in)."""
    head = ("Safety clip on: Ridge, MLP and refit may correct URDF physics by at most ±2σ of their training "
            "data. Meta-L needs no clip.")
    try:
        import json
        E = json.load(open(path)); T = E["total"]; S = E["stats"]["In distribution"]["clip_on"]
        r = [S[m]["ratio_to_nominal_median"] for m in E["clipped"] if S[m]["ratio_to_nominal_median"]]
        p = [100 * S[m]["clip_active_frac_median"] for m in E["clipped"]]
    except (OSError, KeyError, ValueError, TypeError):
        return head + " They stop crashing, but only because the clip overrides them most of the time."
    return (f"Safety clip on: Ridge, MLP and refit may correct URDF physics by at most ±{E['clip_sigma']:g}σ of their "
            f"training data. Crashes: {T['baseline_crashes_clip_off']} → {T['baseline_crashes_clip_on']} of "
            f"{T['baseline_flights']} flights ({len(E['seeds'])} seeds). But the clip overrides them {min(p):.0f}–"
            f"{max(p):.0f} % of the time, and they track {min(r):.1f}–{max(r):.1f}× worse than plain URDF "
            f"physics. Meta-L needs no clip.")


# Story mode: each scene sets the complete lab state (any order works) and shows a caption to speak to.
# (title, caption, mode, conditions, options): options reset = start a clean flight, clip = safety clip on / off
# (absent: unchanged). Both apps apply a scene with apply_scene().
_ID = dict(family="multisine", speed=1.0, base_mass=2.2, payload=0.3, link_scale=1.0, models_know=False)
STORY = [
    ("In distribution", "Training-like flight. Every model predicts the residual force of the true-model drone; "
     "Meta-L's error is the smallest.", "prediction", _ID, dict(reset=True)),
    ("Payload 1.2 kg", "1.5\u00d7 the heaviest payload in training. Ridge and MLP are functions of the state: they cannot "
     "see mass. Meta-L re-identifies it (mass plot).", "prediction", dict(_ID, payload=1.2), {}),
    ("+ 2\u00d7 speed", "Shape and speed out of distribution too. The refit's last layer cannot extrapolate; "
     "Meta-L's physics can.", "prediction", dict(_ID, payload=1.2, speed=2.0), {}),
    ("Heavier drone", "3.0 kg drone, URDF not updated: nominal physics is wrong by 0.8 kg; Meta-L absorbs it.",
     "prediction", dict(_ID, base_mass=3.0), {}),
    ("URDF updated", "Tell the physics models the new mass: nominal improves, Meta-L's prior moves. Ridge and MLP "
     "have no input for it.", "prediction", dict(_ID, base_mass=3.0, models_know=True), {}),
    ("New trajectory shape", "Point-to-point jumps: a motion never seen in training.", "prediction", dict(_ID, family="steps"), {}),
    ("Heavier arm links", "Arm links 1.8\u00d7 heavier on top of the new shape.", "prediction",
     dict(_ID, family="steps", link_scale=1.8), {}),
    ("Closed loop", "Now each model flies its own drone, raw outputs (safety clip off). Ridge crashes even in "
     "distribution: it learned the controller's own thrust (an algebraic loop).", "flight", _ID,
     dict(reset=True, clip=False)),
    ("Safety clip", _clip_caption(), "flight", _ID, dict(reset=True, clip=True)),
    ("Closed loop, 1.2 kg", "Meta-L tracks but leans: base moments are outside the five learned rows. Meta-L + "
     "\u03c0\u0302 feeds its identified parameters into the attitude loop: 2.8\u00d7 smaller error at 1.2 kg (10 seeds).",
     "flight", dict(_ID, payload=1.2), dict(clip=True)),
    ("Your turn", "Back to normal. Change anything \u2014 the green bands show what the models were trained on.",
     "flight", _ID, dict(reset=True, clip=True)),
]


CLIP_ON_TOAST = "Safety clip ON: Ridge, MLP, refit held within \u00b12\u03c3 of URDF physics (Meta-L unclipped)"
CLIP_OFF_TOAST = "Safety clip off: raw model outputs (Ridge, MLP, refit can crash in closed loop)"


def apply_scene(lab, i):
    """Put the lab into story scene i (both apps). Returns True if the mode changed."""
    title, _cap, mode, cond, opts = STORY[i]
    lab.extreme = False
    changed = lab.mode != mode
    if changed:
        lab.set_mode(mode)
    lab.set(label=title, unlimited=True, **cond)
    if "clip" in opts:
        lab.set_clip(opts["clip"], marker=not opts.get("reset"))
    if opts.get("reset"):
        lab.reset(); lab.events = [(0.0, title)]
    return changed


def parse_script(s):
    out = []
    for item in filter(None, (x.strip() for x in s.split(";"))):
        t, cmd = item.split(":", 1)
        out.append((float(t), cmd.strip()))
    return sorted(out, key=lambda x: x[0])


# ============================================================================ 3D overlays
class LabScene:
    def __init__(self, lab):
        from overlay import SceneDraw
        self.lab, self.SceneDraw = lab, SceneDraw
        self.rebuild()

    def rebuild(self):
        import numpy as np
        from lab import COLORS, LABELS, TrajGen
        lab = self.lab
        g = TrajGen(lab.c.family)
        path = np.array([g._shape(phi)[0] for phi in np.linspace(0, 16, 321)]) + [0, 0, g.Z0]
        if lab.mode == "prediction":
            self.draw = self.SceneDraw(path, lab.sim.origin[[0]], ["#2C2C2A"], ["true-model flight"])
        else:
            m = lab.flight.methods
            self.draw = self.SceneDraw(path, lab.sim.origin[lab.flight.rows], [COLORS[k] for k in m], [LABELS[k] for k in m])
        self.n_static = None

    def _label(self, scn, pos, text, center=False, char_m=0.0):
        import mujoco
        import numpy as np
        pos = np.asarray(pos, float) - ([0.5 * char_m * len(text), 0, 0] if center else 0)
        g = self.draw._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.001, 0, 0], pos, np.array([1, 1, 1, 0.0], np.float32))
        if g is not None:
            g.label = text[:99]

    @staticmethod
    def _rgba(h, a=0.95):
        import numpy as np
        return np.array([int(h[j:j + 2], 16) / 255 for j in (1, 3, 5)] + [a], np.float32)

    def render(self, scn, reset_static=True):
        import mujoco
        import numpy as np
        from lab import COLORS, SHORT
        lab = self.lab; eng = lab.eng; L = eng.log; d = self.draw
        if reset_static or self.n_static is None:
            scn.ngeom = 0; self.n_static = d.draw_static(scn)
        scn.ngeom = self.n_static
        if not L["p"]:
            return
        P = np.asarray(L["p"][-250:])
        if P.ndim == 2:
            P = P[:, None, :]
        pref = np.asarray(L["p_ref"][-1])
        if lab.mode == "prediction":
            o = lab.sim.origin[0]; p = P[-1, 0]
            d._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.022, 0, 0], pref + o, np.array([0.1, 0.1, 0.1, 0.45], np.float32))
            tr = P[:, 0]
            for j in range(0, len(tr) - 5, 5):
                d._line(scn, tr[j], tr[j + 5], 0.01, np.array([0.17, 0.17, 0.16, 0.8], np.float32))
            sc = 0.035                                             # m per N
            F0 = np.asarray(L["F_true"][-1])
            d._line(scn, p, p + sc * F0, 0.03, np.array([0.05, 0.05, 0.05, 1.0], np.float32), mujoco.mjtGeom.mjGEOM_ARROW)
            for i, k in enumerate(eng.methods):
                a = p + np.array([(i + 1) * 0.085, -0.04, 0.0])
                F = np.asarray(L["F"][k][-1]); n = np.linalg.norm(F)
                if n > 0.05:
                    F = F * min(1.0, 40.0 / n)                     # cap absurd predictions at 40 N for the view
                    d._line(scn, a, a + sc * F, 0.022, self._rgba(COLORS[k]), mujoco.mjtGeom.mjGEOM_ARROW)
            mv = L["mass_est"][-1] if L["mass_est"] else float("nan")
            top = p[2] + max(0.55, sc * max(F0[2], 0) + 0.2)
            self._label(scn, [p[0] - 0.35, p[1], top], f"true-model flight    Meta-L mass {mv:.2f} kg (true {eng.true_mass():.2f})")
            self._label(scn, o + [-1.75, 0.0, 2.55], "arrows: force beyond the URDF model")
            self._label(scn, o + [-1.75, 0.0, 2.42], "black = truth, colours = each model's prediction")
        else:
            rm, cr, cn = eng.rmse_cm(), eng.crashed, eng.crashes
            for i, k in enumerate(eng.methods):
                c = self._rgba(COLORS[k])
                o = lab.sim.origin[lab.flight.rows[i]]
                r = pref + o; p = P[-1, i]
                d._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.03, 0, 0], r, np.array([0.1, 0.1, 0.1, 0.45], np.float32))
                tr = P[:, i]
                for j in range(0, len(tr) - 5, 5):
                    if np.isfinite(tr[j]).all() and np.isfinite(tr[j + 5]).all() and np.linalg.norm(tr[j + 5] - tr[j]) < 1.0:
                        d._line(scn, tr[j], tr[j + 5], 0.014, c)
                if cr[i]:
                    d._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.12, 0, 0], r + [0, 0, 0.3], np.array([0.9, 0.1, 0.1, 0.9], np.float32))
                elif np.linalg.norm(p - r) > 0.03:
                    d._line(scn, p, r, 0.01, np.array([0.85, 0.15, 0.15, 0.9], np.float32))
                txt = SHORT[k] + "  " + ("CRASHED" if cr[i] else (f"{rm[i]:.0f} cm" if eng.n_err[i] > 0 else ""))
                if cn[i]:
                    txt += f"  x{cn[i]}"
                z = (max(p[2], 0.2) if not cr[i] else r[2]) + (0.55 if i % 2 == 0 else 0.85)
                self._label(scn, [o[0], o[1], z], txt, center=True, char_m=0.095)


def set_camera(cam, mode, lab):
    if mode == "prediction":
        o = lab.sim.origin[0]
        cam.lookat[:] = [o[0], o[1], 1.35]; cam.distance = 3.6; cam.azimuth = 90.0; cam.elevation = -8.0
    else:
        n = len(lab.flight.rows)
        cam.lookat[:] = [0.0, 0.0, 1.25]; cam.distance = 2.1 * n; cam.azimuth = 90.0; cam.elevation = -8.0


# ============================================================================ offscreen rendering + recording
class Offscreen:
    """Own offscreen GL context (EGL, else OSMesa) in the main thread: independent of the viewer's GLFW thread and of
    MUJOCO_GL (which MuJoCo reads once, at import)."""

    def __init__(self, model, W, H):
        import mujoco
        import numpy as np
        self.ctx, errs = None, []
        for mod in ("egl", "osmesa"):
            try:
                GL = __import__(f"mujoco.{mod}", fromlist=["GLContext"]).GLContext
                self.ctx = GL(W, H); self.ctx.make_current(); self.backend = mod
                break
            except Exception as e:                              # noqa: BLE001
                errs.append(f"{mod}: {e}")
        if self.ctx is None:
            raise RuntimeError("no offscreen OpenGL (" + "; ".join(errs) + ")")
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, W)
        model.vis.global_.offheight = max(model.vis.global_.offheight, H)
        self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.scn = mujoco.MjvScene(model, maxgeom=20000)
        self.opt, self.pert = mujoco.MjvOption(), mujoco.MjvPerturb()
        self.rect = mujoco.MjrRect(0, 0, W, H); self.buf = np.empty((H, W, 3), np.uint8)

    def render(self, model, data, cam, overlay):
        import mujoco
        import numpy as np
        self.ctx.make_current()
        mujoco.mjv_updateScene(model, data, self.opt, self.pert, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        overlay(self.scn)
        mujoco.mjr_render(self.rect, self.scn, self.con)
        mujoco.mjr_readPixels(self.buf, None, self.rect, self.con)
        return np.flipud(self.buf).copy()

    def close(self):
        try:
            self.con.free(); self.ctx.free()
        except Exception:                                       # noqa: BLE001
            pass


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:                                           # noqa: BLE001
        return None


class Recorder:
    """Live recording: the 3D view (following the viewer's camera, with the overlays) and the panel, side by side,
    at a fixed frame rate, piped to ffmpeg (encoding runs in its own process)."""

    def __init__(self, out_dir, fps=15, H=720, W3=1280):
        self.out_dir, self.fps, self.fps0, self.H, self.W3 = out_dir, fps, fps, H, W3
        self.off = None; self.ff = None; self.path = None; self.t_last = 0.0; self.t0 = 0.0; self.n = 0

    @property
    def on(self):
        return self.ff is not None

    def start(self, model):
        exe = ffmpeg_exe()
        if exe is None:
            raise RuntimeError("ffmpeg not found (sudo apt install ffmpeg, or pip install imageio-ffmpeg)")
        if self.off is None:
            self.off = Offscreen(model, self.W3, self.H)
        os.makedirs(self.out_dir, exist_ok=True)
        self.path = os.path.join(self.out_dir, "ood_lab_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".mp4")
        self.size = None; self.exe = exe; self.t0 = time.time(); self.n = 0; self.fps = self.fps0
        import mujoco
        self.off.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1; self.off.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
        self.slow = 0.0
        self.ff = "pending"                                      # opened at the first frame (size known then)
        return self.path

    def adapt(self, secs):
        """Keep the live demo smooth on any machine: frames slower than they should be first lose shadows and
        reflections, then frame rate; if even that is too slow (software OpenGL), recording stops with a message."""
        import mujoco
        self.slow = 0.8 * getattr(self, "slow", secs) + 0.2 * secs
        f = self.off.scn.flags
        if self.slow > 0.06 and f[mujoco.mjtRndFlag.mjRND_SHADOW]:
            f[mujoco.mjtRndFlag.mjRND_SHADOW] = 0; f[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            return "recording: shadows off (slow GPU)"
        if self.slow > 0.12 and self.fps > 8:
            self.fps = 8
            return "recording: 8 frames/s (slow GPU)"
        if self.slow > 0.45:
            raise RuntimeError("this machine renders too slowly to record live (software OpenGL?); use OBS / screen "
                               "recording, or --tour --video for an offline render")
        return None

    def frame(self, model, data, cam, overlay, panel_img):
        import numpy as np
        t0 = time.time()
        img = self.off.render(model, data, cam, overlay)
        self.last_render_s = time.time() - t0
        if panel_img is not None:
            h, w = panel_img.shape[:2]; nw = int(round(w * self.H / h))
            from PIL import Image
            pan = np.asarray(Image.fromarray(panel_img).resize((nw, self.H), Image.BILINEAR))
            img = np.concatenate([img, pan], 1)
        if img.shape[1] % 2:
            img = img[:, :-1]
        if self.ff == "pending":
            self.size = (img.shape[1], img.shape[0])
            self.ff = subprocess.Popen([self.exe, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                        f"{self.size[0]}x{self.size[1]}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
                                        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", self.path],
                                       stdin=subprocess.PIPE, start_new_session=True)   # terminal Ctrl+C must not kill it
        if (img.shape[1], img.shape[0]) != self.size:
            from PIL import Image
            img = np.asarray(Image.fromarray(img).resize(self.size, Image.BILINEAR))
        b = np.ascontiguousarray(img).tobytes()
        for _ in range(max(1, int(round(self.fps0 / self.fps)))):   # keep the file's timeline real-time if fps dropped
            self.ff.stdin.write(b)
        self.n += 1

    def stop(self):
        ff, path, self.ff = self.ff, self.path, None
        if ff not in (None, "pending"):
            try:
                ff.stdin.close()                                 # EOF: ffmpeg flushes and writes the mp4 index
            except OSError:                                      # pipe already broken (ffmpeg died)
                pass
            try:
                ff.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                ff.kill()
        return path, time.time() - self.t0, self.n


# ============================================================================ actions
class App:
    def __init__(self, lab, rec_dir):
        from lab import PRESETS
        self.lab, self.PRESETS = lab, PRESETS
        self.panel = self.scene = None
        self.paused = False; self.pending = {}; self.pend_t = 0.0; self.mode_changed = False; self.lock = threading.Lock()
        self.queue = []
        self.rec = Recorder(rec_dir); self.rec_toggle = False
        self.story_i = -1
        self.clip_default = lab.clip                            # "back to normal" restores the start state

    def push(self, *a, **kw):                                   # from the viewer thread (keys)
        with self.lock:
            self.queue.append((a, kw))

    def drain(self):
        with self.lock:
            q, self.queue = self.queue, []
        for a, kw in q:
            self.act(*a, **kw)

    def act(self, cmd, *a, **kw):
        lab = self.lab
        fam0 = lab.c.family
        if cmd == "mode":
            lab.set_mode(a[0]); self.mode_changed = True
        elif cmd == "set":
            lab.set(**kw)
        elif cmd == "slide":
            self.pending[a[0]] = a[1]; self.pend_t = time.time(); return
        elif cmd == "preset":
            lab.set(label=a[0], unlimited=True, **self.PRESETS[a[0]])
        elif cmd == "normal":
            lab.extreme = False
            lab.set(label="back to normal", unlimited=True, models_know=False, **self.PRESETS["In distribution"])
            lab.set_clip(self.clip_default, marker=False)
            lab.reset(); lab.events = [(0.0, "back to normal")]
        elif cmd == "clip":
            lab.set_clip(not lab.clip if not a else bool(a[0]))
            if self.panel is not None:
                self.panel.set_toast(CLIP_ON_TOAST if lab.clip else CLIP_OFF_TOAST, "#E8A33D" if lab.clip else "#2EB67D")
            else:
                print(CLIP_ON_TOAST if lab.clip else CLIP_OFF_TOAST, flush=True)
        elif cmd == "extreme":
            lab.extreme = not lab.extreme
            if self.panel is not None:
                self.panel.set_toast("Extreme ON: knobs unlocked past what any controller can fly" if lab.extreme
                                     else "Extreme off: knobs stop at the flyable limit", "#E5484D" if lab.extreme else "#2EB67D")
        elif cmd == "reset":
            lab.reset()
        elif cmd == "pause":
            self.paused = not self.paused
        elif cmd == "record":
            self.rec_toggle = True; return                      # handled in the main loop (needs the viewer camera)
        elif cmd == "story":
            n = len(STORY)
            self.story_i = min(max(self.story_i + a[0], 0), n - 1) if self.story_i >= 0 else (0 if a[0] > 0 else n - 1)
            title, cap = STORY[self.story_i][:2]
            self.mode_changed |= apply_scene(lab, self.story_i)
            if self.panel is not None:
                self.panel.set_story(self.story_i, n, title, cap)
        self.after_change(fam0)

    def apply_pending(self, force=False):
        if self.pending and (force or time.time() - self.pend_t > 0.3):
            fam0 = self.lab.c.family
            self.lab.set(**self.pending); self.pending = {}
            self.after_change(fam0)

    def after_change(self, fam0):
        if self.panel is not None:
            if self.mode_changed:
                self.panel.mode_changed()
            else:
                self.panel.sync_widgets()
            self.panel.refresh_ood()
            if self.lab.limit_msg:
                self.panel.set_toast(self.lab.limit_msg)
            self.panel.b_pause.label.set_text("Resume" if self.paused else "Pause")
        if self.scene is not None and (self.mode_changed or fam0 != self.lab.c.family):
            self.scene.rebuild()

    def script_cmd(self, cmd):
        key, _, val = cmd.partition("=")
        if key == "preset":
            self.act("preset", val)
        elif key == "mode":
            self.act("mode", val)
        elif key == "know":
            self.act("set", models_know=bool(int(val)))
        elif key == "clip":
            self.act("clip", *([bool(int(val))] if val else []))
        elif key == "set":
            kw = {}
            for part in val.split(","):
                k, v = part.strip().split(" ")
                kw[k] = v if k == "family" else float(v)
            self.act("set", **kw)
        elif key in ("reset", "pause", "normal", "extreme", "record"):
            self.act(key)
        elif key == "next":
            self.act("story", 1)
        elif key == "back":
            self.act("story", -1)
        else:
            self.act("set", **{key: val if key == "family" else float(val)})


KEYS = {ord("1"): ("mode", "prediction"), ord("2"): ("mode", "flight"), ord("3"): ("pause",), 32: ("pause",), ord("4"): ("reset",),
        ord("5"): ("preset", "Heavy payload"), ord("6"): ("preset", "Heavy drone"), ord("7"): ("preset", "Fast (2x)"),
        ord("8"): ("preset", "Everything OOD"), ord("9"): ("record",), ord("0"): ("normal",), ord("C"): ("clip",),
        262: ("story", 1), 267: ("story", 1), 263: ("story", -1), 266: ("story", -1)}   # GLFW: right, pgdn, left, pgup


def build_lab(a, respawn):
    import torch
    torch.set_num_threads(1)
    from MetaL.config import RobotConfig
    from lab import Lab
    cfg = RobotConfig.from_json(a.config) if a.config else RobotConfig()
    lab = Lab(cfg, a.results, seed=a.seed)
    lab.flight.respawn = respawn
    lab.set_clip(getattr(a, "clip", "on") == "on", marker=False)
    import mujoco
    sid = mujoco.mj_name2id(lab.sim.m, mujoco.mjtObj.mjOBJ_SITE, "top0")
    if sid >= 0:
        lab.sim.m.site_rgba[sid, 3] = 0.0                     # the prediction drone's beacon would hide the arrow tips
    return lab


# ============================================================================ GUI
YIELD_S = 0.0005        # after each physics tick: let the viewer thread take v.lock() (it polls its window events under it)
PUMP_S = 1.0 / 60       # process the panel's window events at least this often


def run_gui(a):
    shutdown = Shutdown().install()             # before the slow model load: Ctrl+C is graceful from here on
    import matplotlib
    import matplotlib.pyplot as plt
    import mujoco
    import mujoco.viewer
    lab = build_lab(a, respawn=True)
    app = App(lab, a.rec_dir)
    from lab_panel import LabPanel
    gui = matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo")
    if not gui:
        print("control panel: matplotlib has no GUI backend here (conda install tk, or pip install pyqt5); keys still work")
    else:
        app.panel = LabPanel(plt, lab, app.act, ui_scale=a.ui_scale)  # no plt.ion(): it would redraw on every change

        def panel_closed(_e):
            app.panel = None                    # its Tk canvas is gone: never touch it again
            if not shutdown.requested:
                shutdown.request("panel window closed")

        app.panel.fig.canvas.mpl_connect("close_event", panel_closed)
        plt.show(block=False)
    app.scene = LabScene(lab)
    cb = lambda key: app.push(*KEYS[key]) if key in KEYS else None
    st = dict(phys=0.0, scene=0.0, panel=0.0, rec=0.0, ticks=0, sim=0.0, holds=[], gaps=[])
    viewer, code, t_loop0 = None, 0, time.time()
    try:
        try:
            viewer = mujoco.viewer.launch_passive(lab.sim.m, lab.sim.d, key_callback=cb, show_left_ui=False,
                                                  show_right_ui=False)
        except TypeError:
            viewer = mujoco.viewer.launch_passive(lab.sim.m, lab.sim.d, key_callback=cb)
        t_loop0 = time.time()
        _gui_loop(a, lab, app, viewer, shutdown, st)
    except Exception:                                           # noqa: BLE001 - still leave through the clean exit
        import traceback
        traceback.print_exc(); code = 1
    if not shutdown.requested:                                  # the viewer window was closed, or an error
        shutdown.request("viewer window closed" if code == 0 else "error")
    print(f"ood_lab: stopping ({shutdown.reason}); mode {lab.mode}, t = {lab.eng.t:.1f} s", flush=True)
    if app.rec.on:
        path, secs, n = app.rec.stop(); print(f"ood_lab: recording saved ({secs:.0f} s, {n} frames) -> {path}", flush=True)
    if viewer is not None and viewer.is_running():
        viewer.close()
        t_c = time.time()
        while viewer.is_running() and time.time() - t_c < 3.0:
            time.sleep(0.02)
    import numpy as np
    W = max(time.time() - t_loop0, 1e-6)
    print(f"ood_lab timing: sim/real {st['sim'] / W:.2f}x | physics {100 * st['phys'] / W:.0f}% "
          f"({1e3 * st['phys'] / max(st['ticks'], 1):.1f} ms/tick) | 3D overlay+sync {100 * st['scene'] / W:.0f}% | "
          f"panel {100 * st['panel'] / W:.0f}% | recording {100 * st['rec'] / W:.0f}%  "
          f"(if sim/real < 0.8: close other apps, or use --panel-hz 1)", flush=True)
    pct = lambda x: "/".join(f"{1e3 * float(np.percentile(x, q)):.0f}" for q in (50, 95, 100)) if x else "-"
    print(f"ood_lab responsiveness (ms, p50/p95/max): viewer-lock hold per tick {pct(st['holds'])} | gap between panel "
          f"event pumps {pct(st['gaps'])} (after the first 2 s)", flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)                  # skip interpreter teardown: GLFW's atexit terminate can race the viewer thread (MuJoCo 3.x)


def _gui_loop(a, lab, app, v, shutdown, st):
    import mujoco
    script = parse_script(TOUR if a.tour else a.script)
    t_start = time.time(); speed = 1.0
    set_camera(v.cam, lab.mode, lab)
    wall0, sim0 = time.time(), lab.eng.t
    last_panel, last_frame, render_s, need_static, last_ev = 0.0, 0.0, 0.01, True, time.time()

    def pump_mark(now, el):
        if el > 2.0:                                            # the first full panel draw is slow by design
            st["gaps"].append(now - last_ev)

    while v.is_running() and not shutdown.requested:
        el = time.time() - t_start
        if a.max_seconds and el > a.max_seconds:
            shutdown.request(f"--max-seconds {a.max_seconds:g}")
            break
        while script and script[0][0] <= el:
            app.script_cmd(script.pop(0)[1]); print(f"  [{el:5.1f} s] {lab.events[-1][1] if lab.events else ''}", flush=True)
        app.drain(); app.apply_pending()
        if app.rec_toggle:                                   # start / stop recording
            app.rec_toggle = False
            try:
                if app.rec.on:
                    path, secs, n = app.rec.stop()
                    msg = f"saved {secs:.0f} s, {n} frames -> {path}"
                    print("ood_lab: recording " + msg, flush=True)
                    if app.panel is not None:
                        app.panel.set_recording(False, msg)
                else:
                    path = app.rec.start(lab.sim.m)
                    print(f"ood_lab: recording -> {path} (EGL/OSMesa offscreen)", flush=True)
                    if app.panel is not None:
                        app.panel.set_recording(True, "● REC  " + path)
            except Exception as e:                           # noqa: BLE001
                print(f"ood_lab: recording unavailable: {e}", flush=True)
                if app.panel is not None:
                    app.panel.set_toast(f"recording unavailable: {e}")
        if app.mode_changed:
            set_camera(v.cam, lab.mode, lab); app.mode_changed = False; need_static = True
            wall0, sim0 = time.time(), lab.eng.t
        if app.scene.n_static is None:
            need_static = True
        if app.paused:
            wall0, sim0 = time.time(), lab.eng.t
        else:
            if lab.eng.t < sim0:                                 # the flight was reset
                wall0, sim0 = time.time(), lab.eng.t
            target = sim0 + (time.time() - wall0) * speed
            budget = time.time() + max(0.015, 1 / 30 - render_s)
            t_sim0 = lab.eng.t
            while lab.eng.t < target and time.time() < budget and not shutdown.requested:
                th = time.time()
                with v.lock():                                   # one tick per hold, not the whole budget
                    lab.step()
                hold = time.time() - th
                st["phys"] += hold; st["ticks"] += 1; st["holds"].append(hold)
                time.sleep(YIELD_S)                              # a released mutex is usually re-taken at once
                if app.panel is not None and time.time() - last_ev > PUMP_S:
                    now = time.time(); pump_mark(now, el)        # between ticks: no lock held, no step running
                    app.panel.fig.canvas.flush_events(); last_ev = time.time()
            st["sim"] += max(0.0, lab.eng.t - t_sim0)
            if target - lab.eng.t > 0.25:
                wall0, sim0 = time.time(), lab.eng.t
        if time.time() - last_frame >= 1 / 40:
            last_frame = time.time(); t0 = time.time()
            with v.lock():
                app.scene.render(v.user_scn, reset_static=need_static); need_static = False
            v.sync()
            render_s = 0.8 * render_s + 0.2 * (time.time() - t0); st["scene"] += time.time() - t0
        if app.panel is not None and time.time() - last_panel > 1.0 / a.panel_hz:
            tq = time.time()
            app.panel.update()
            if app.panel is not None:                            # closing the window inside update() clears it
                app.panel.render()                               # ends with flush_events()
            now = time.time(); pump_mark(now, el)                # gap includes the redraw: no events during it
            last_panel = last_ev = now; st["panel"] += now - tq
        elif app.panel is not None and time.time() - last_ev > PUMP_S:
            now = time.time(); pump_mark(now, el)
            app.panel.fig.canvas.flush_events(); last_ev = time.time()   # keep the window draggable and the widgets live
        if app.rec.on and time.time() - app.rec.t_last >= 1.0 / app.rec.fps:
            tr = time.time(); app.rec.t_last = tr
            with v.lock():                                   # copy the camera; render outside the lock
                cam = mujoco.MjvCamera(); cam.type = v.cam.type; cam.lookat[:] = v.cam.lookat
                cam.distance, cam.azimuth, cam.elevation = v.cam.distance, v.cam.azimuth, v.cam.elevation
                cam.trackbodyid = v.cam.trackbodyid
            ov = lambda scn: (setattr(app.scene, "n_static", None), app.scene.draw.draw_static(scn),
                              setattr(app.scene, "n_static", scn.ngeom), app.scene.render(scn, reset_static=False))
            try:
                app.rec.frame(lab.sim.m, lab.sim.d, cam, ov, app.panel.image() if app.panel is not None else None)
                note = app.rec.adapt(app.rec.last_render_s)
                if note:
                    print("ood_lab: " + note, flush=True)
                    if app.panel is not None:
                        app.panel.set_toast("● REC  " + note, "#FF6B6B")
            except Exception as e:                           # noqa: BLE001
                path, secs, n = app.rec.stop()
                print(f"ood_lab: recording stopped: {e} (kept {n} frames: {path})", flush=True)
                if app.panel is not None:
                    app.panel.set_recording(False, f"recording stopped: {e}")
            need_static = True                               # the overlay cache belonged to the offscreen scene
            st["rec"] += time.time() - tr
        else:
            time.sleep(0.001)


# ============================================================================ offscreen video of a script
def run_video(a):
    shutdown = Shutdown().install()             # Ctrl+C ends the render early but still leaves a playable mp4
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    import numpy as np
    lab = build_lab(a, respawn=True)
    app = App(lab, a.rec_dir)
    from lab_panel import LabPanel
    app.panel = LabPanel(plt, lab, app.act, ui_scale=1.0, interactive=False)
    app.scene = LabScene(lab)
    H, W3 = 840, 1260
    off = Offscreen(lab.sim.m, W3, H)
    cam = mujoco.MjvCamera(); set_camera(cam, lab.mode, lab)
    out = a.video
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ff = None
    script = parse_script(TOUR if a.tour else a.script)
    dt = lab.cfg.dt; per_frame = max(1, int(round(1.0 / (a.fps * dt)))); clock = 0.0
    n_frames = int(a.duration * a.fps)
    t_wall = time.time()
    for f in range(n_frames):
        if shutdown.requested:
            print(f"  video: stopped at {clock:.1f} s ({shutdown.reason})", flush=True)
            break
        while script and script[0][0] <= clock + 1e-9:
            app.script_cmd(script.pop(0)[1])
        if app.mode_changed:
            set_camera(cam, lab.mode, lab); app.mode_changed = False
        for _ in range(per_frame):
            lab.step()
        clock += per_frame * dt
        ov = lambda scn: (setattr(app.scene, "n_static", None), app.scene.draw.draw_static(scn),
                          setattr(app.scene, "n_static", scn.ngeom), app.scene.render(scn, reset_static=False))
        img = off.render(lab.sim.m, lab.sim.d, cam, ov)
        app.panel.update(); app.panel.fig.canvas.draw()
        pan = np.asarray(app.panel.fig.canvas.buffer_rgba())[..., :3]
        from PIL import Image
        nw = int(round(pan.shape[1] * H / pan.shape[0])); pan = np.asarray(Image.fromarray(pan).resize((nw, H), Image.BILINEAR))
        frame = np.concatenate([img, pan], 1)
        if frame.shape[1] % 2:
            frame = frame[:, :-1]
        if ff is None:
            ff = subprocess.Popen([ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                   f"{frame.shape[1]}x{frame.shape[0]}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
                                   "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE,
                                  start_new_session=True)               # terminal Ctrl+C must not kill it mid-file
        ff.stdin.write(np.ascontiguousarray(frame).tobytes())
        if (f + 1) % (a.fps * 10) == 0:
            print(f"  video {clock:5.1f} s / {a.duration:.0f} s  ({time.time() - t_wall:.0f} s wall)", flush=True)
    if ff is not None:
        ff.stdin.close(); ff.wait()
    off.close()
    print("->", out if ff is not None else "(no frames written)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal-root", default=default_metal_root())
    ap.add_argument("--results", default=os.path.join(VIZ, "results", "oracle_demo"))
    ap.add_argument("--config", default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tour", action="store_true", help="run the scripted 90 s OOD story")
    ap.add_argument("--clip", choices=("on", "off"), default="on",
                    help="safety clip of the flight baselines at start (key C toggles; evaluations never clip)")
    ap.add_argument("--script", default="", help="custom script: 't:cmd;...' (cmd: preset=NAME, mode=flight, know=1, normal, "
                                                 "extreme, record, speed=2, payload=1.2, base_mass=3, link_scale=1.8, family=steps, reset)")
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--panel-hz", type=float, default=2.5, help="control-panel plot refresh rate (lower = more CPU for physics)")
    ap.add_argument("--ui-scale", type=float, default=None, help="panel size / font scale (default: from the screen height)")
    ap.add_argument("--rec-dir", default=os.path.join(VIZ, "videos", "recordings"), help="where the Record button saves")
    ap.add_argument("--video", default=None, help="render the script offscreen to this mp4 instead of opening windows")
    ap.add_argument("--duration", type=float, default=90.0); ap.add_argument("--fps", type=int, default=15)
    a = ap.parse_args()
    for p in (HERE, os.path.abspath(a.metal_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    (run_video if a.video else run_gui)(a)


if __name__ == "__main__":
    main()
