"""Closed-loop evidence for feeding Meta-L's pi-hat into the attitude loop (flight mode of the OOD lab).

    python demo/eval_pi_attitude.py --out results/pi_attitude          (about 20 min on one core)

1) Payload sweep, multi-seed: payload {0, 0.4, 0.8, 1.2} kg x seeds 0..9 (seed s > 0 draws new multisine phases; seed
   0 is the lab's default reference), 15 s each, RMSE of position from t = 2 s. All six drones fly in every run, so
   Meta-L (nominal attitude) and Meta-L + pi-hat attitude are paired by construction: same reference, same noise seed.
   Statistics: paired difference per seed, bootstrap 95% CI of the mean, Wilcoxon signed-rank test.
2) OOD presets, single runs (illustrative): heavy drone, heavy arm links, 2x speed, everything OOD.
3) Transient: payload 0 -> 1.2 kg at 6 s, dropped at 12 s; the pi-hat drone as deployed (raw pi-hat after the first
   support window) and with the fallback gate (ablation; the gate was dropped after dev seeds 100-102).
pi-hat is mirror-symmetrised (pi_attitude.symmetrize_pi, decided on the validation windows of zero_shot_moments.py),
and only its link-2 (+ payload) part is used (pi_attitude.payload_part, decided on a dev live flight with wind).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from metal_root import default_metal_root  # noqa: E402  (MetaL/ in the repo root)


def run(lab, seconds, events=(), seed=0, gate=None):
    """One flight; events = [(t, dict(...))] applied when the flight clock passes t. Returns RMSE (cm), crash flags,
    and the pi-hat drone's trace."""
    eng = lab.flight
    if gate is not None:
        eng.gate.tau_s, eng.gate.rate, eng.gate.settle_s = gate
    rng = np.random.default_rng(1000 + seed)
    MS = dict(type(eng.gen).MS)
    if seed > 0:
        for k in ("px", "pz", "py"):
            MS[k] = tuple(rng.uniform(0, 2 * math.pi, len(MS[k])))
    eng.gen.MS = MS
    eng.rng = np.random.default_rng(seed)
    lab.reset()
    ev = sorted(events, key=lambda e: e[0]); trace = []
    n = int(round(seconds / lab.cfg.dt))
    for _ in range(n):
        while ev and eng.t >= ev[0][0] - 1e-9:
            lab.set(**ev.pop(0)[1])
        lab.step()
        if eng.k % 10 == 0:
            e = eng.log["err"][-1]
            trace.append((eng.t, float(e[eng.i_pi]), float(e[eng.methods.index("metal_v2")]), bool(eng.gate.trusted),
                          float(eng.metal_pi.mass_est), float(eng.true_mass())))
    return eng.rmse_cm().copy(), eng.crashed.copy(), trace


def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    mu = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(mu, 2.5)), float(np.percentile(mu, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal-root", default=default_metal_root())
    ap.add_argument("--results", default=os.path.join(os.path.dirname(HERE), "results", "oracle_demo"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "results", "pi_attitude"))
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--payloads", default="0,0.4,0.8,1.2")
    ap.add_argument("--skip", default="", help="comma list of parts to skip: sweep,ood,transient")
    a = ap.parse_args()
    for p in (HERE, os.path.abspath(a.metal_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    torch.set_num_threads(1)
    from MetaL.config import RobotConfig
    import lab as L
    cfg = RobotConfig()
    lab = L.Lab(cfg, a.results); lab.set_mode("flight")
    M = L.FLIGHT_METHODS; iv, ip = M.index("metal_v2"), M.index("metal_pi")
    os.makedirs(a.out, exist_ok=True)
    out = dict(methods=M, seconds=a.seconds, note="RMSE in cm from t = 2 s; NaN-free crash flags separate")
    skip = set(filter(None, a.skip.split(",")))
    base = dict(family="multisine", speed=1.0, base_mass=2.2, link_scale=1.0, models_know=False)
    t0 = time.time()

    if "sweep" not in skip:
        rows = []
        for pay in [float(v) for v in a.payloads.split(",")]:
            for s in range(a.seeds):
                lab.set(**base, payload=pay)
                r, cr, _ = run(lab, a.seconds, seed=s)
                rows.append(dict(payload=pay, seed=s, **{f"rmse_{k}": (None if cr[i] else float(r[i])) for i, k in enumerate(M)}))
                print(f"[{time.time() - t0:5.0f} s] payload {pay} seed {s}: Meta-L {r[iv]:.1f}  +pi {r[ip]:.1f} cm"
                      f"{'  (crash)' if cr[iv] or cr[ip] else ''}", flush=True)
        stats = {}
        from scipy.stats import wilcoxon
        for pay in sorted({r["payload"] for r in rows}):
            R = [r for r in rows if r["payload"] == pay and r["rmse_metal_v2"] is not None and r["rmse_metal_pi"] is not None]
            v = np.array([r["rmse_metal_v2"] for r in R]); p = np.array([r["rmse_metal_pi"] for r in R]); d = v - p
            w = wilcoxon(v, p) if len(d) >= 5 and np.any(d != 0) else None
            stats[str(pay)] = dict(n=len(d), metal_v2_mean=float(v.mean()), metal_pi_mean=float(p.mean()),
                                   diff_mean=float(d.mean()), diff_ci95=boot_ci(d), ratio_mean=float((p / v).mean()),
                                   pi_better_in=int((d > 0).sum()), wilcoxon_p=(float(w.pvalue) if w else None),
                                   crashes={k: int(sum(r[f"rmse_{k}"] is None for r in rows if r["payload"] == pay)) for k in M})
            print(f"payload {pay}: Meta-L {v.mean():.1f} vs +pi {p.mean():.1f} cm, diff {d.mean():.1f} "
                  f"CI {stats[str(pay)]['diff_ci95'][0]:.1f}..{stats[str(pay)]['diff_ci95'][1]:.1f}, "
                  f"better in {(d > 0).sum()}/{len(d)}, p = {stats[str(pay)]['wilcoxon_p']}", flush=True)
        out["sweep_rows"] = rows; out["sweep_stats"] = stats

    if "ood" not in skip:
        conds = {"Heavy drone 3.0 kg (URDF not updated)": dict(base, payload=0.3, base_mass=3.0),
                 "Heavy drone 3.0 kg (URDF updated)": dict(base, payload=0.3, base_mass=3.0, models_know=True),
                 "Arm links x1.8": dict(base, payload=0.3, link_scale=1.8),
                 "Fast 2x, payload 0.3": dict(base, payload=0.3, speed=2.0),
                 "Everything OOD": dict(family="steps", speed=1.3, base_mass=2.6, payload=1.0, link_scale=1.8, models_know=False)}
        res = {}
        for name, c in conds.items():
            lab.set(**c)
            r, cr, _ = run(lab, a.seconds, seed=0)
            res[name] = {k: (None if cr[i] else float(r[i])) for i, k in enumerate(M)}
            print(f"[{time.time() - t0:5.0f} s] {name}: " + ", ".join(f"{k} {'X' if cr[i] else f'{r[i]:.1f}'}" for i, k in enumerate(M)), flush=True)
        out["ood_single_runs"] = res

    if "transient" not in skip:
        ev = [(6.0, dict(payload=1.2)), (12.0, dict(payload=0.0))]
        tr = {}
        for name, g in (("raw pi-hat (default)", (0.0, np.inf, 0.0)), ("fallback gate (ablation)", (0.3, 0.6, 0.4))):
            lab.set(**base, payload=0.0)
            r, cr, trace = run(lab, 18.0, events=ev, seed=0, gate=g)
            T = np.array([t[0] for t in trace]); Ep = np.array([t[1] for t in trace]); Ev = np.array([t[2] for t in trace])
            win = lambda a_, b_: (float(np.nanmean(100 * Ep[(T >= a_) & (T < b_)])), float(np.nanmean(100 * Ev[(T >= a_) & (T < b_)])))
            tr[name] = dict(rmse_pi=None if cr[ip] else float(r[ip]), rmse_metal_v2=None if cr[iv] else float(r[iv]),
                            crashed_pi=bool(cr[ip]),
                            mean_err_cm_after_pick_0_2s=win(6, 8), mean_err_cm_after_drop_0_2s=win(12, 14),
                            trusted_fraction=float(np.mean([t[3] for t in trace])), trace=trace)
            print(f"[{time.time() - t0:5.0f} s] transient, {name}: +pi RMSE {r[ip]:.1f} (Meta-L {r[iv]:.1f}) cm; "
                  f"mean err 0-2 s after pick (+pi, Meta-L) {win(6, 8)}, after drop {win(12, 14)}", flush=True)
            lab.flight.gate.tau_s, lab.flight.gate.rate, lab.flight.gate.settle_s = 0.0, np.inf, 0.0
        out["transient"] = tr

    with open(os.path.join(a.out, "pi_attitude_eval.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("->", os.path.join(a.out, "pi_attitude_eval.json"), f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
