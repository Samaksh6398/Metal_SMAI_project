"""The sim process: owns the Lab and a LabControl, steps the physics paced to the wall clock, applies the UI's commands
and publishes snapshots (~60 Hz). It never draws anything, so the UI can never steal its CPU time.

Protocol (multiprocessing queues, pickled tuples)
    UI -> sim   ("act", cmd, args, kwargs)   one LabControl action      ("quit",)  stop and say goodbye
    sim -> UI   ("init", dict)  once, after the models are loaded: the MuJoCo model and the scene layout
                ("snap", dict)  state now + every log entry since the previous snapshot (never dropped: if the queue is
                                full, the entries stay pending and go with the next one)
                ("bye", dict)   timing stats, right before the process exits
                ("error", str)  a traceback, if building the lab failed

Ctrl+C reaches every process in the terminal's foreground group; this one ignores it and leaves the shutdown to the
UI process. If the UI process dies (even by os._exit or a kill), the kernel kills this one too (PR_SET_PDEATHSIG).
"""
from __future__ import annotations

import os
import queue
import signal
import sys
import time
import traceback

SNAP_HZ = 60.0
STEP_BUDGET_S = 0.020        # longest uninterrupted run of physics before commands / snapshots are serviced again
RESYNC_S = 0.25              # further behind than this: run in slow motion instead of fast-forwarding to catch up


def _die_with_parent():
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)   # 1 = PR_SET_PDEATHSIG
    except Exception:                                                           # noqa: BLE001 (not Linux: the poll below)
        pass


class Publisher:
    """Builds snapshots: the instantaneous state plus every log entry newer than the last one sent."""

    def __init__(self, lab, ctl):
        import numpy as np
        self.np, self.lab, self.ctl = np, lab, ctl
        self.epoch, self.t_sent, self._log = 0, -1.0, None
        self.g_pay = np.asarray(lab.sim.g_pay)

    def _new_rows(self, L):
        t = L["t"]; i = len(t)
        while i > 0 and t[i - 1] > self.t_sent + 1e-9:
            i -= 1
        return i

    def build(self, rt, tick_ms, extra):
        np, lab, ctl = self.np, self.lab, self.ctl
        eng = lab.eng; L = eng.log
        if L is not self._log:                                   # reset / mode change: a new log dict
            self._log, self.epoch, self.t_sent = L, self.epoch + 1, -1.0
        i0 = self._new_rows(L); n = len(L["t"]) - i0
        S = dict(t=np.asarray(L["t"][i0:], float))
        if lab.mode == "prediction":
            from lab import METHODS
            if n:
                S["err"] = np.stack([np.asarray(L["err"][k][i0:], float) for k in METHODS], 1)
                S["p"] = np.asarray(L["p"][i0:], float).reshape(n, 1, 3)
                S["p_ref"] = np.asarray(L["p_ref"][i0:], float)
                S["mass_est"] = np.asarray(L["mass_est"][i0:], float); S["mass_true"] = np.asarray(L["mass_true"][i0:], float)
            inst = dict(F_true=np.asarray(L["F_true"][-1]) if L["F_true"] else None,
                        F=np.stack([np.asarray(L["F"][k][-1]) for k in METHODS]) if L["F_true"] else None)
        else:
            if n:
                S["err"] = np.stack(L["err"][i0:]).astype(float)
                S["p"] = np.stack(L["p"][i0:]).astype(float)
                S["p_ref"] = np.asarray(L["p_ref"][i0:], float)
                S["mass_est"] = np.asarray(L["mass_est"][i0:], float); S["mass_true"] = np.asarray(L["mass_true"][i0:], float)
                S["mass_est_pi"] = np.asarray(L["mass_est_pi"][i0:], float)
            inst = dict(rmse=eng.rmse_cm().copy(), crashed=eng.crashed.copy(), crashes=eng.crashes.copy(),
                        n_err=eng.n_err.copy(), respawn=bool(eng.respawn), clip_frac=eng.clip_frac(),
                        pi_trusted=bool(L["pi_trusted"][-1]) if L["pi_trusted"] else False)
        m = lab.sim.m
        snap = dict(epoch=self.epoch, mode=lab.mode, t=float(eng.t), paused=ctl.paused, version=ctl.version,
                    qpos=lab.sim.d.qpos.copy(), pay_alpha=m.geom_rgba[self.g_pay, 3].copy(),
                    pay_size=m.geom_size[self.g_pay, 0].copy(), cond=dict(vars(lab.c)), extreme=lab.extreme, clip=lab.clip,
                    events=list(lab.events), story=ctl.story(), toasts=list(ctl.toasts), true_mass=float(eng.true_mass()),
                    rt=rt, tick_ms=tick_ms, series=S, inst=inst, **extra)
        return snap, (S["t"][-1] if n else None)

    def sent(self, t_last):
        self.ctl.toasts.clear()
        if t_last is not None:
            self.t_sent = float(t_last)


def init_message(lab):
    import pickle
    import numpy as np
    from lab import FAMILIES, FLIGHT_METHODS, METHODS, PRESETS, PredictEngine
    from qtlab.control import STORY
    return dict(model=pickle.dumps(lab.sim.m), origins=np.asarray(lab.sim.origin, float), pred_rows=list(lab.pred.rows),
                flight_rows=list(lab.flight.rows), methods=dict(prediction=list(METHODS), flight=list(FLIGHT_METHODS)),
                dt=float(lab.cfg.dt), log_every=int(PredictEngine.LOG_EVERY), story=[(s[0], s[1]) for s in STORY],
                presets=list(PRESETS), families=dict(FAMILIES), g_pay=list(map(int, lab.sim.g_pay)), pid=os.getpid())


def worker_main(opts, cmd_q, out_q):
    signal.signal(signal.SIGINT, signal.SIG_IGN)                # the UI process coordinates the shutdown
    _die_with_parent()
    parent = os.getppid()
    for p in (opts["live_dir"], opts["metal_root"]):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import mujoco
        import torch
        torch.set_num_threads(1)
        from MetaL.config import RobotConfig
        from lab import Lab
        from qtlab.control import TOUR, LabControl, parse_script
        cfg = RobotConfig.from_json(opts["config"]) if opts.get("config") else RobotConfig()
        lab = Lab(cfg, opts["results"], seed=opts["seed"])
        lab.flight.respawn = True                                 # GUI only; evaluations never respawn
        lab.set_clip(opts.get("clip", True), marker=False)        # GUI only; evaluations never clip
        sid = mujoco.mj_name2id(lab.sim.m, mujoco.mjtObj.mjOBJ_SITE, "top0")
        if sid >= 0:
            lab.sim.m.site_rgba[sid, 3] = 0.0                     # the prediction drone's beacon would hide the arrow tips
        ctl = LabControl(lab)
        out_q.put(("init", init_message(lab)))
    except Exception:                                             # noqa: BLE001
        out_q.put(("error", traceback.format_exc())); return
    pub = Publisher(lab, ctl)
    script = parse_script(TOUR if opts.get("tour") else opts.get("script", ""))
    dt = lab.cfg.dt
    t_start = time.time(); wall0, sim0, eng = time.time(), lab.eng.t, lab.eng
    next_snap, last_parent_check = 0.0, time.time()
    ui_cmds = []
    st = dict(ticks=0, step_s=0.0, sim_adv=0.0, slowmo_resyncs=0, t0=time.time())
    hist = []                                                     # (wall, sim_adv) for the achieved sim/real ratio
    tick_ema, rt = 0.0, 0.0
    running = True
    while running:
        now = time.time()
        while True:                                              # ---- commands
            try:
                msg = cmd_q.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "quit":
                running = False; break
            if msg[0] == "act":
                try:
                    ctl.act(msg[1], *msg[2], **msg[3])
                except Exception as e:                           # noqa: BLE001 (a bad command must not kill the lab)
                    traceback.print_exc(); ctl.toast(f"command failed: {e}", "bad")
        if not running:
            break
        el = now - t_start
        while script and script[0][0] <= el:                     # ---- --tour / --script
            cmd = script.pop(0)[1]
            try:
                if ctl.script_cmd(cmd) == "record":
                    ui_cmds.append("record")
            except Exception as e:                               # noqa: BLE001
                ctl.toast(f"script command {cmd!r} failed: {e}", "bad")
            print(f"  [{el:5.1f} s] {cmd}", flush=True)
        caught_up = True                                         # ---- physics, paced to the wall clock
        if ctl.paused or lab.eng is not eng or lab.eng.t < sim0 - 1e-9:
            wall0, sim0, eng = now, lab.eng.t, lab.eng
        else:
            target = sim0 + (now - wall0)
            budget = now + STEP_BUDGET_S
            while lab.eng.t < target - 1e-9 and time.time() < budget:
                t0 = time.perf_counter(); lab.step(); d = time.perf_counter() - t0
                st["ticks"] += 1; st["step_s"] += d; st["sim_adv"] += dt
                tick_ema = d if tick_ema == 0 else 0.97 * tick_ema + 0.03 * d
            caught_up = lab.eng.t >= target - 1e-9
            if target - lab.eng.t > RESYNC_S:
                wall0, sim0 = time.time(), lab.eng.t; st["slowmo_resyncs"] += 1
        now = time.time()                                        # ---- achieved speed over the last ~2 s
        hist.append((now, st["sim_adv"]))
        while len(hist) > 2 and now - hist[0][0] > 2.0:
            hist.pop(0)
        if now - hist[0][0] > 0.3:
            rt = (hist[-1][1] - hist[0][1]) / (now - hist[0][0])
        if now >= next_snap:                                     # ---- snapshot
            snap, t_last = pub.build(rt, 1e3 * tick_ema, dict(ui_cmds=list(ui_cmds)))
            try:
                out_q.put_nowait(("snap", snap))
                pub.sent(t_last); ui_cmds.clear()
            except queue.Full:
                pass                                             # UI busy: the entries go with the next snapshot
            next_snap = now + 1.0 / SNAP_HZ
        if now - last_parent_check > 0.5:
            last_parent_check = now
            if os.getppid() != parent:                           # the UI process is gone (non-Linux fallback)
                return
        if ctl.paused or caught_up:                              # ---- idle until the next tick or snapshot is due
            due = next_snap if ctl.paused else min(next_snap, wall0 + (lab.eng.t + dt - sim0))
            time.sleep(min(max(due - time.time(), 0.0005), 0.01))
    W = max(time.time() - st["t0"], 1e-6)
    try:
        out_q.put(("bye", dict(wall_s=W, ticks=st["ticks"], ms_per_tick=1e3 * st["step_s"] / max(st["ticks"], 1),
                               physics_share=st["step_s"] / W, sim_real=st["sim_adv"] / W,
                               slowmo_resyncs=st["slowmo_resyncs"])), timeout=1.0)
    except Exception:                                            # noqa: BLE001
        pass
