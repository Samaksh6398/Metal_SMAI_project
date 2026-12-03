"""Live closed-loop demo in MuJoCo: one flight, six feed-forward methods, six drones side by side (the sixth: Meta-L whose
identified parameters also drive its attitude loop; --methods without metal_pi gives the original five).

    python demo/live_demo.py                       live: MuJoCo window + dashboard, computed as you watch
    python demo/live_demo.py record --duration 80  run headless and save runs/<name>.npz (about 1x real time)
    python demo/live_demo.py play runs/demo.npz    smooth real-time replay of a recording, same window and dashboard
    python demo/live_demo.py video runs/demo.npz   offscreen mp4 of a recording (backup for the talk)

Live keys (in the MuJoCo window): 1 pick / drop payload, 2 wind on / off, 3 pause, 4 reset, 7 / 8 slower / faster,
9 back to the scripted events. The dashboard has the same buttons. Letter keys belong to MuJoCo's own render toggles.
Scripted events (repeat every 40 s): pick 0.6 kg at 6 s, wind 2 N at 14 s, drop at 22 s, wind off at 30 s.
Needs: mujoco, torch (CPU is enough), matplotlib, numpy, and the MetaL package (bundled in the repo; --metal-root).
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VIZ = os.path.dirname(HERE)
from metal_root import default_metal_root  # noqa: E402  (MetaL/ in the repo root)


def _setup_paths(metal_root):
    for p in (HERE, os.path.abspath(metal_root)):
        if p not in sys.path:
            sys.path.insert(0, p)


def build(a):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from MetaL.config import RobotConfig
    from flight import COLORS, LABELS, Events, Flight, load_models
    cfg = RobotConfig.from_json(a.config) if a.config else RobotConfig()
    models = load_models(a.results, cfg)
    methods = a.methods.split(",")
    ev = Events(payload_kg=a.payload, wind_N=(a.wind, 0.0, 0.0))
    fl = Flight(cfg, models, methods=methods, events=ev, seed=a.seed)
    return fl, [LABELS[m] for m in methods], [COLORS[m] for m in methods]


def ref_path(fl, period_s=8.0):
    import numpy as np
    n = int(period_s / fl.cfg.dt)
    return fl.refs[0][0, :, :n:4].T.numpy()


def set_camera(cam, n_drones, spacing=2.2):
    cam.lookat[:] = [0.45 + 0.3 * max(0, n_drones - 5), 0.0, 1.35]   # nudged right: the 3D name tags extend to the right
    cam.distance = (0.72 if n_drones <= 5 else 0.78) * (spacing * (n_drones - 1) + 2.4) + 0.6
    cam.azimuth = 90.0
    cam.elevation = -8.0


# ============================================================================ live
class Controls:
    def __init__(self):
        self.lock = threading.Lock(); self.cmds = []

    def push(self, c):
        with self.lock:
            self.cmds.append(c)

    def pop_all(self):
        with self.lock:
            c, self.cmds = self.cmds, []
        return c


def key_callback(ctrl):
    KEYMAP = {ord("1"): "payload", ord("2"): "wind", ord("3"): "pause", ord("4"): "reset", ord("7"): "slower",
              ord("8"): "faster", ord("9"): "auto", 32: "pause"}

    def cb(key):
        if key in KEYMAP:
            ctrl.push(KEYMAP[key])
    return cb


def make_dashboard(labels, colors, ctrl, interactive=True):
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        if matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo"):
            print("dashboard: no GUI backend for matplotlib (try: pip install pyqt5, or conda install tk); running without it")
            return None, None
        plt.ion()
        from overlay import Dashboard
        btn = [("payload", lambda: ctrl.push("payload")), ("wind", lambda: ctrl.push("wind")),
               ("pause", lambda: ctrl.push("pause")), ("reset", lambda: ctrl.push("reset")),
               ("auto", lambda: ctrl.push("auto"))] if interactive else None
        db = Dashboard(labels, colors, plt, buttons=btn)
        plt.show(block=False)
        return db, plt
    except Exception as e:                                       # never let the side panel stop the demo
        print("dashboard disabled:", e)
        return None, None


def run_live(a):
    import mujoco
    import mujoco.viewer
    import numpy as np
    from overlay import SceneDraw, drone_table, status_text, tags_and_status
    fl, labels, colors = build(a)
    ctrl = Controls()
    db, plt = (None, None) if a.no_dashboard else make_dashboard(labels, colors, ctrl)
    draw = SceneDraw(ref_path(fl), fl.sim.origin, colors, labels)
    kw = dict(key_callback=key_callback(ctrl))
    try:
        viewer = mujoco.viewer.launch_passive(fl.sim.m, fl.sim.d, show_left_ui=False, show_right_ui=False, **kw)
    except TypeError:
        viewer = mujoco.viewer.launch_passive(fl.sim.m, fl.sim.d, **kw)
    speed, paused = a.speed, False
    script = sorted((float(t_), c) for t_, c in (x.split(":") for x in a.script.split(","))) if a.script else []
    t_start = time.time()
    no_text = bool(os.environ.get("METAL_NO_TEXT")); no_ovl = bool(os.environ.get("METAL_NO_OVERLAY"))
    with viewer as v:
        set_camera(v.cam, fl.B, fl.spacing)
        with v.lock():
            n_static = 0 if no_ovl else draw.draw_static(v.user_scn)
        wall0, sim0 = time.time(), fl.t
        last_db, last_frame, rate_t, rate_s, rate, render_s = 0.0, 0.0, time.time(), fl.t, None, 0.01
        while v.is_running():
            el = time.time() - t_start
            while script and script[0][0] <= el:
                ctrl.push(script.pop(0)[1])
            if a.max_seconds and el > a.max_seconds:
                print(f"live: stopped after {el:.0f} s wall, simulated {fl.t:.1f} s ({fl.t / el:.2f}x real time); RMSE cm "
                      + ", ".join(f"{lb}: {'crashed' if c else f'{r:.1f}'}" for lb, r, c in zip(labels, fl.rmse_cm(), fl.crashed)), flush=True)
                break
            for c in ctrl.pop_all():
                ev = fl.ev
                if c == "payload":
                    ev.manual_payload = not (ev.payload(fl.t) > 0)
                elif c == "wind":
                    ev.manual_wind = not ev.wind_on(fl.t)
                elif c == "auto":
                    ev.manual_payload = ev.manual_wind = None
                elif c == "pause":
                    paused = not paused
                elif c == "reset":
                    with v.lock():
                        fl.reset()
                elif c == "faster":
                    speed = min(speed * 1.5, 4.0)
                elif c == "slower":
                    speed = max(speed / 1.5, 0.1)
                print(f"  [{fl.t:6.2f} s] {c}  -> payload {fl.ev.payload(fl.t):.2f} kg, wind {'on' if fl.ev.wind_on(fl.t) else 'off'}, "
                      f"{'paused' if paused else 'running'}, speed {speed:g}x", flush=True)
                wall0, sim0 = time.time(), fl.t
            if paused:
                wall0, sim0 = time.time(), fl.t
            else:
                target = sim0 + (time.time() - wall0) * speed
                t_budget = time.time() + max(0.015, 1 / 30 - render_s)   # physics gets what rendering leaves
                with v.lock():
                    while fl.t < target and time.time() < t_budget:
                        fl.step()
                if target - fl.t > 0.25:                            # cannot keep up: do not try to catch up
                    wall0, sim0 = time.time(), fl.t
            if time.time() - last_frame < 1 / 40:                   # render at most 40 Hz
                time.sleep(0.001)
                continue
            last_frame = time.time()
            t_r0 = time.time()
            L = fl.log
            P = np.asarray(L["p"][-300:]) if L["p"] else np.zeros((0, fl.B, 3))
            pref = L["p_ref"][-1] if L["p_ref"] else np.zeros(3)
            wind = L["wind"][-1] if L["wind"] else np.zeros(3)
            crashed = fl.crashed
            if time.time() - rate_t > 1.0:
                rate = (fl.t - rate_s) / (time.time() - rate_t); rate_t, rate_s = time.time(), fl.t
            if not no_ovl:
                mv = L["mass_est"][-1] if L["mass_est"] else float("nan")
                tags, stat = tags_and_status(labels, fl.rmse_cm(), crashed, fl.t, L["payload"][-1] if L["payload"] else 0.0,
                                             wind, speed, rate, paused,
                                             fl.ev.manual_payload is not None or fl.ev.manual_wind is not None, mv, fl.true_mass())
                with v.lock():
                    draw.draw(v.user_scn, P, pref, crashed, wind, n_static=n_static, tags=tags, status=stat)
            if a.texts and hasattr(v, "set_texts") and not no_text:     # viewer text overlay: off by default (see --texts)
                mv = L["mass_est"][-1] if L["mass_est"] else float("nan")
                l, r = drone_table([f"drone {i + 1}: {lb}" for i, lb in enumerate(labels)], fl.rmse_cm(), crashed,
                                   mv, fl.true_mass())
                v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              status_text(fl.t, L["payload"][-1] if L["payload"] else 0.0, wind, speed, rate, paused,
                                          fl.ev.manual_payload is not None or fl.ev.manual_wind is not None), ""),
                             (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, l, r)])
            v.sync()
            render_s = 0.8 * render_s + 0.2 * (time.time() - t_r0)
            if db is not None and time.time() - last_db > 0.25 and len(L["t"]) > 2:
                A = {k: np.asarray(L[k][-int(25 / fl.cfg.dt):]) for k in ("t", "err", "payload", "mass_est")}
                db.update(A["t"], A["err"], fl.rmse_cm(), fl.crashed, fl.cfg.m_urdf + A["payload"], A["mass_est"])
                plt.pause(0.001); last_db = time.time()
    if db is not None:
        try:
            plt.close("all")
        except Exception:
            pass


# ============================================================================ record / play / video
def run_record(a):
    import numpy as np
    fl, labels, colors = build(a)
    n = int(a.duration / fl.cfg.dt); t0 = time.time()
    for k in range(n):
        fl.step()
        if (k + 1) % 1000 == 0:
            print(f"  t = {fl.t:5.1f} s  ({(time.time() - t0) / (k + 1) * 1000:.1f} ms per tick)  RMSE cm "
                  + "  ".join(f"{lb.split(' ', 1)[1]} {'CRASHED' if c else f'{r:.1f}'}" for lb, r, c in zip(labels, fl.rmse_cm(), fl.crashed)),
                  flush=True)
    out = a.out or os.path.join(VIZ, "demo", "runs", "demo.npz")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    A = fl.arrays()
    np.savez_compressed(out, **A, methods=np.array(a.methods.split(",")), labels=np.array(labels), colors=np.array(colors),
                        origin=fl.sim.origin, ref_path=ref_path(fl), rmse_cm=fl.rmse_cm(), m_urdf=fl.cfg.m_urdf,
                        config=a.config or "", payload_kg=a.payload, wind_N=a.wind, dt=fl.cfg.dt, spacing=fl.spacing)
    print("RMSE (cm, t >= 2 s): " + ", ".join(f"{lb}: {'crashed' if c else f'{r:.1f}'}" for lb, r, c in zip(labels, fl.rmse_cm(), fl.crashed)))
    print("->", out, f"({time.time() - t0:.0f} s)")


def _load_rec(path):
    import numpy as np
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _rec_model(a, R):
    from MetaL.config import RobotConfig
    from mj_drone import MuJoCoDrones
    cfg = RobotConfig.from_json(a.config) if a.config else RobotConfig()
    return MuJoCoDrones(cfg, len(R["methods"]), spacing=float(R.get("spacing", 2.2)), colors=list(R["colors"]), axis="x")


def _rmse_upto(R, j):
    import numpy as np
    t = R["t"][:j + 1]; e = R["err"][:j + 1]; ok = t >= 2.0
    with np.errstate(invalid="ignore"):
        return 100 * np.sqrt(np.nanmean(e[ok] ** 2, 0)) if ok.any() else np.full(e.shape[1], np.nan)


def _set_frame(sim, R, j):
    import numpy as np
    sim.d.qpos[:] = R["qpos"][j]
    sim.set_payload(np.full(sim.B, R["payload"][j]))
    import mujoco
    mujoco.mj_forward(sim.m, sim.d)


def run_play(a):
    import mujoco
    import mujoco.viewer
    import numpy as np
    from overlay import SceneDraw, drone_table, status_text, tags_and_status
    R = _load_rec(a.recording)
    sim = _rec_model(a, R); labels, colors = list(R["labels"]), list(R["colors"])
    ctrl = Controls()
    db, plt = (None, None) if a.no_dashboard else make_dashboard(labels, colors, ctrl, interactive=False)
    draw = SceneDraw(R["ref_path"], R["origin"], colors, labels)
    dt = float(R["dt"]); N = len(R["t"])
    try:
        viewer = mujoco.viewer.launch_passive(sim.m, sim.d, key_callback=key_callback(ctrl), show_left_ui=False, show_right_ui=False)
    except TypeError:
        viewer = mujoco.viewer.launch_passive(sim.m, sim.d, key_callback=key_callback(ctrl))
    speed, paused = a.speed, False
    with viewer as v:
        set_camera(v.cam, sim.B, float(R.get('spacing', 2.2)))
        with v.lock():
            n_static = draw.draw_static(v.user_scn)
        wall0, j0, j, last_db = time.time(), 0, 0, 0.0
        while v.is_running():
            for c in ctrl.pop_all():
                if c == "pause":
                    paused = not paused
                elif c == "reset":
                    j = 0
                elif c == "faster":
                    speed = min(speed * 1.5, 4.0)
                elif c == "slower":
                    speed = max(speed / 1.5, 0.1)
                wall0, j0 = time.time(), j
            if paused:
                wall0, j0 = time.time(), j
            else:
                j = j0 + int((time.time() - wall0) * speed / dt)
                if j >= N:
                    j = N - 1
                    if a.loop:
                        wall0, j0, j = time.time(), 0, 0
            tags, stat = tags_and_status(labels, _rmse_upto(R, j), R["crashed"][j], R["t"][j], R["payload"][j], R["wind"][j],
                                         speed, None, paused, False, R["mass_est"][j], float(R["m_urdf"]) + R["payload"][j], replay=True)
            with v.lock():
                _set_frame(sim, R, j)
                draw.draw(v.user_scn, R["p"][max(0, j - 300):j + 1], R["p_ref"][j], R["crashed"][j], R["wind"][j],
                          n_static=n_static, tags=tags, status=stat)
            if a.texts and hasattr(v, "set_texts"):
                l, r = drone_table([f"drone {i + 1} (left to right): {lb}" for i, lb in enumerate(labels)], _rmse_upto(R, j),
                                   R["crashed"][j], R["mass_est"][j], float(R["m_urdf"]) + R["payload"][j])
                v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              "REPLAY  " + status_text(R["t"][j], R["payload"][j], R["wind"][j], speed, None, paused, False), ""),
                             (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, l, r)])
            v.sync()
            time.sleep(1 / 60)
            if db is not None and time.time() - last_db > 0.25 and j > 2:
                s = slice(max(0, j - 2500), j + 1)
                db.update(R["t"][s], R["err"][s], _rmse_upto(R, j), R["crashed"][j], float(R["m_urdf"]) + R["payload"][s], R["mass_est"][s])
                plt.pause(0.001); last_db = time.time()
    if db is not None:
        try:
            plt.close("all")
        except Exception:
            pass


def run_video(a):
    """Offscreen render of a recording: MuJoCo view (left) + dashboard (right) -> mp4 (needs ffmpeg)."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    import numpy as np
    from matplotlib.animation import FFMpegWriter
    from overlay import SceneDraw, tags_and_status
    R = _load_rec(a.recording)
    sim = _rec_model(a, R); labels, colors = list(R["labels"]), list(R["colors"])
    W, H = 1280, 720
    rend = mujoco.Renderer(sim.m, H, W)
    cam = mujoco.MjvCamera(); set_camera(cam, sim.B, float(R.get('spacing', 2.2)))
    draw = SceneDraw(R["ref_path"], R["origin"], colors, labels)
    dt = float(R["dt"]); N = len(R["t"]); fps = a.fps
    step = max(1, int(round(1.0 / (fps * dt) * a.speed)))
    fig = plt.figure(figsize=(19.2, 8.4), dpi=100)
    gs = fig.add_gridspec(3, 2, width_ratios=[2.15, 1], left=0.005, right=0.985, top=0.92, bottom=0.06, wspace=0.16, hspace=0.5)
    axv = fig.add_subplot(gs[:, 0]); axv.axis("off")
    axe = fig.add_subplot(gs[0, 1]); axb = fig.add_subplot(gs[1, 1]); axm = fig.add_subplot(gs[2, 1])
    img = axv.imshow(np.zeros((H, W, 3), np.uint8))
    ttl = fig.suptitle("", x=0.01, ha="left", fontsize=15, weight="bold")
    sub = fig.text(0.01, 0.035, "", fontsize=12, color="#444441")
    lines = [axe.plot([], [], color=c, lw=2.4 if "Meta-L" in l else 1.4, label=l)[0] for l, c in zip(labels, colors)]
    axe.set_title("Position tracking error (cm)", loc="left"); axe.set_ylim(0, 60); axe.legend(fontsize=9, frameon=False, ncol=2, loc="upper left")
    y = np.arange(len(labels))[::-1]
    bars = axb.barh(y, np.ones(len(labels)), color=colors); axb.set_yticks(y, labels, fontsize=10); axb.set_xscale("log")
    axb.set_xlim(1, 500); axb.set_title("Running RMSE since t = 2 s (cm, log)", loc="left")
    btx = [axb.text(1, yy, "", va="center", fontsize=10) for yy in y]
    lmt, = axm.plot([], [], color="black", lw=2, label="true"); lme, = axm.plot([], [], color="#1D9E75", lw=2.4, label="Meta-L v2 estimate")
    axm.set_title("Total mass (kg)", loc="left"); axm.legend(fontsize=9, frameon=False, loc="upper left")
    mt_all = float(R["m_urdf"]) + R["payload"]; axm.set_ylim(mt_all.min() - 0.3, mt_all.max() + 0.3)
    for ax in (axe, axb, axm):
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    out = a.out or os.path.join(VIZ, "videos", "live_closed_loop.mp4")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    wr = FFMpegWriter(fps=fps, bitrate=6000, extra_args=["-pix_fmt", "yuv420p"])
    win = 20.0
    with wr.saving(fig, out, 100):
        for j in range(0, N, step):
            _set_frame(sim, R, j)
            rend.update_scene(sim.d, camera=cam)
            tags, _ = tags_and_status(labels, _rmse_upto(R, j), R["crashed"][j], R["t"][j], R["payload"][j], R["wind"][j])
            draw.draw(rend.scene, R["p"][max(0, j - 300):j + 1], R["p_ref"][j], R["crashed"][j], R["wind"][j], reset_ngeom=False,
                      tags=tags)
            img.set_data(rend.render())
            t = R["t"][:j + 1]; sel = t >= t[-1] - win
            for i, ln in enumerate(lines):
                ln.set_data(t[sel], 100 * R["err"][:j + 1][sel, i])
            for ax in (axe, axm):
                ax.set_xlim(max(0, t[-1] - win), max(win, t[-1]))
            r = _rmse_upto(R, j); cr = R["crashed"][j]
            for k_, (b, rv, c) in enumerate(zip(bars, r, cr)):
                v = 1.0 if not np.isfinite(rv) else max(float(rv), 1.0)
                b.set_width(500 if c else v); b.set_alpha(0.35 if c else 1.0)
                btx[k_].set_position((min(500 if c else v, 300) * 1.08, b.get_y() + b.get_height() / 2))
                btx[k_].set_text("crashed" if c else ("" if not np.isfinite(rv) else f"{rv:.1f}"))
            lmt.set_data(t[sel], mt_all[:j + 1][sel]); lme.set_data(t[sel], R["mass_est"][:j + 1][sel])
            w = float(np.linalg.norm(R["wind"][j][:2]))
            ttl.set_text(f"Live closed loop in MuJoCo: same flight, {len(labels)} feed-forward models    t = {t[-1]:5.1f} s")
            sub.set_text(f"drones left to right: " + "  |  ".join(labels) + f"        payload {R['payload'][j]:.2f} kg    wind {w:.1f} N")
            wr.grab_frame()
    print("->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default="live", choices=("live", "record", "play", "video"))
    ap.add_argument("recording", nargs="?", help="play / video: the .npz from record")
    ap.add_argument("--metal-root", default=default_metal_root(), help="folder that contains MetaL/ (default: the repo root)")
    ap.add_argument("--results", default=os.path.join(VIZ, "results", "oracle_demo"), help="trained models (benchmark run)")
    ap.add_argument("--config", default=None, help="robot config json (default: the oracle robot = RobotConfig())")
    ap.add_argument("--methods", default="nominal,ridge,mlp,mlp_refit,metal_v2,metal_pi",
                    help="comma list from nominal, ridge, mlp, mlp_refit, metal_v2, metal_pi, truth")
    ap.add_argument("--payload", type=float, default=0.6); ap.add_argument("--wind", type=float, default=2.0)
    ap.add_argument("--speed", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=80.0); ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=25); ap.add_argument("--loop", action="store_true")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="live: quit after this many wall seconds (smoke test)")
    ap.add_argument("--texts", action="store_true", help="also use the viewer's 2D text overlay (crashed on exit with mujoco 4.0.1)")
    ap.add_argument("--script", default="", help="live: timed commands, e.g. '5:payload,9:wind,12:pause' (testing)")
    a = ap.parse_args()
    _setup_paths(a.metal_root)
    if a.mode in ("play", "video") and not a.recording:
        ap.error(f"{a.mode} needs the recording .npz")
    {"live": run_live, "record": run_record, "play": run_play, "video": run_video}[a.mode](a)


if __name__ == "__main__":
    main()
