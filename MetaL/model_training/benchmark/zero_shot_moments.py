"""Zero-shot check: do Meta-L's identified parameters predict the three BASE-MOMENT rows, which it never trains on?

Meta-L adapts its 27 rigid-body parameters pi on the five model rows (Fx, Fy, Fz, arm1, arm2). The attitude loop needs
the base moments (rows 3:6 of the floating-base dynamics). On the benchmark's own test windows (seed 4321, 1 s support
-> 0.5 s query, the same windows as the leaderboard) this script:
  1. adapts Meta-L on the support (adapt_rbc + the package's physical projection, as deployed) -> pi-hat;
  2. computes the base moments at every query step with MuJoCo inverse dynamics (true states, true accelerations) for
       truth     the task's true parameters: base mass and inertia, link masses, the window's payload
       nominal   the deployed attitude model: URDF masses + the fixed payload guess (cfg.att_payload_guess)
       pi-hat    Meta-L's pi-hat; base rotational inertia = URDF (pi has none: the five rows cannot observe it)
       pi-true   the true pi with the URDF base inertia: the best any pi-based model can do here
     and the same three models with the TRUE base inertia, to separate what pi-hat contributes from the inertia that
     no five-row method can identify.
The shards store only the five rows, so the moment labels are rebuilt from the true task parameters (rigid-body
moments; rotor-drag and damping moments are not part of this check).

    python zero_shot_moments.py --data <datasets/oracle_pickdrop> --model <model_v2.pt> --out <dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", ".."))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from MetaL.config import RobotConfig  # noqa: E402
from MetaL.model import project_theta, stretch_terms  # noqa: E402
from MetaL.model_rbc import adapt_rbc, load_any  # noqa: E402
from MetaL.model_training.benchmark.run_benchmark import TEST_SEED, TQ, VAL_SEED, cluster_boot, episode_means, fixed_windows_ids, subset  # noqa: E402
from MetaL.model_training.shard_windows import PRE  # noqa: E402
from MetaL.rb import RigidBody  # noqa: E402

AXES = ["Mx", "My", "Mz"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--viz-live", required=True, help="demo/ (for pi_attitude.py, mj_drone.py)")
    ap.add_argument("--keep", default="keep_episodes_tilt60_err2m.json"); ap.add_argument("--test-windows", type=int, default=200)
    ap.add_argument("--split", default="test_id", choices=["test_id", "val"],
                    help="val = the validation windows (seed 1234): where design choices (e.g. symmetrize_pi) are decided")
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.viz_live))
    from pi_attitude import AttitudeModel, payload_part, symmetrize_pi
    import mujoco
    t_start = time.time()
    cfg = RobotConfig(); rbm = RigidBody(cfg)
    keep = json.load(open(os.path.join(a.data, a.keep)))
    te = sorted(glob.glob(f"{a.data}/{a.split}/{a.split}_??.npz"))
    z0 = np.load(te[0]); Mbar = torch.as_tensor(z0["Mbar"], dtype=torch.float32)
    gtot = torch.as_tensor(z0["gtot"], dtype=torch.float32); dt = float(z0["dt"]); del z0
    m = load_any(a.model, cfg); m.eval()

    seed = TEST_SEED if a.split == "test_id" else VAL_SEED
    W, ids = fixed_windows_ids(te, keep[a.split], a.test_windows, seed, 1.0, Mbar, gtot, dt)
    ns, nq = int(round(1.0 / dt)), int(round(TQ / dt)); L = PRE + ns + nq
    sup, q0 = slice(PRE, PRE + ns), PRE + ns
    # ---- pi-hat per window (as deployed: adapt on the support, then the physical projection)
    pis = []
    with torch.no_grad():
        for i in range(0, W.E, 100):
            sl = slice(i, min(i + 100, W.E)); sub = subset(W, sl, rbc=True)
            B = sub.E; T = stretch_terms(m, sub, torch.arange(B), torch.arange(L)[None].expand(B, -1), W.gtot)
            th = project_theta(m, adapt_rbc(m, T, sup))
            pis.append(m.pi_tot(th.float()).double())
    pi_hat = torch.cat(pis).numpy()

    # ---- true states and parameters
    need = ("R_true", "w_true", "wdot_true", "a_true", "ad_true", "acc_true", "v_true", "task_base_mass", "task_link1_mass",
            "task_link2_mass", "task_Ixx", "task_Iyy", "task_Izz")
    shards = [(lambda z: {k: z[k] for k in need})(np.load(p)) for p in te]          # read each array once
    pays = [np.load(p.replace(".npz", "_payload.npz"))["payload_t"] for p in te]
    names = ["truth", "nominal", "pi_hat", "pi_hat_sym", "pi_hat_payload", "pi_true", "nominal_trueI", "pi_hat_trueI"]
    mods = {k: AttitudeModel(cfg) for k in names}
    err = {k: np.zeros((W.E, 3)) for k in names[1:]}; rms_true = np.zeros((W.E, 3)); pay_w = np.zeros(W.E)
    mass_err = np.zeros(W.E)
    for w, (si, e, t0) in enumerate(ids):
        z = shards[si]; tq = np.arange(t0 + q0, t0 + L)
        pay = float(pays[si][e, tq[0]]); pay_w[w] = pay
        bm, m1, m2 = (float(z[f"task_{k}"][e]) for k in ("base_mass", "link1_mass", "link2_mass"))
        I_true = np.array([z["task_Ixx"][e], z["task_Iyy"][e], z["task_Izz"][e]], float)
        I_urdf = np.asarray(cfg.base_inertia, float)
        pi_t = rbm.pi_task(bm, m1, m2, pay, [0, 0, 0], cfg.base_com_body)
        mods["truth"].set(bm, m1, m2, pay); mods["truth"].one.m.body_inertia[mods["truth"].ids[0]] = I_true
        mods["truth"].key = None
        mods["nominal"].set(cfg.base_mass, cfg.link1_mass, cfg.link2_mass, cfg.att_payload_guess)
        mods["nominal_trueI"].set(cfg.base_mass, cfg.link1_mass, cfg.link2_mass, cfg.att_payload_guess)
        mods["nominal_trueI"].one.m.body_inertia[mods["nominal_trueI"].ids[0]] = I_true; mods["nominal_trueI"].key = None
        mods["pi_hat"].set_pi(pi_hat[w], I_urdf); mods["pi_hat_trueI"].set_pi(pi_hat[w], I_true)
        mods["pi_hat_sym"].set_pi(symmetrize_pi(pi_hat[w]), I_urdf)
        pi_nom = rbm.pi_task(cfg.base_mass, cfg.link1_mass, cfg.link2_mass, 0.0, [0, 0, 0], cfg.base_com_body)
        mods["pi_hat_payload"].set_pi(payload_part(symmetrize_pi(pi_hat[w]), pi_nom), I_urdf)      # as deployed
        mods["pi_true"].set_pi(pi_t, I_urdf)
        mass_err[w] = (pi_hat[w][0] + pi_hat[w][4] + pi_hat[w][14]) - (pi_t[0] + pi_t[4] + pi_t[14])
        Rq = z["R_true"][e, tq].reshape(-1, 3, 3).astype(float)
        w_b, wd = z["w_true"][e, tq].astype(float), z["wdot_true"][e, tq].astype(float)
        a_, ad = z["a_true"][e, tq].astype(float), z["ad_true"][e, tq].astype(float)
        acc, v = z["acc_true"][e, tq].astype(float), z["v_true"][e, tq].astype(float)
        tau = {k: np.zeros((len(tq), 3)) for k in names}
        quat = np.zeros(4)
        for j in range(len(tq)):
            mujoco.mju_mat2Quat(quat, Rq[j].flatten())
            qpos = np.r_[0, 0, 0, quat, a_[j]]; qvel = np.r_[v[j], w_b[j], ad[j]]; qacc = np.r_[acc[j, 0:3], wd[j], acc[j, 3:5]]
            for k in names:
                tau[k][j] = mods[k].inverse(qpos, qvel, qacc)[3:6]
        rms_true[w] = np.sqrt((tau["truth"] ** 2).mean(0))
        for k in names[1:]:
            err[k][w] = np.sqrt(((tau[k] - tau["truth"]) ** 2).mean(0))
    groups = ids[:, 0] * 100000 + ids[:, 1]

    def summary(sel):
        out = {"n_windows": int(sel.sum()), "true_moment_rms_Nm": rms_true[sel].mean(0).round(4).tolist()}
        for k in names[1:]:
            tot = np.sqrt((err[k][sel] ** 2).sum(1))
            mu, lo, hi = cluster_boot(tot, groups[sel])
            out[k] = dict(rmse_total_Nm=[round(mu, 4), round(lo, 4), round(hi, 4)], per_axis_Nm=err[k][sel].mean(0).round(4).tolist())
        for a_k, b_k in (("pi_hat", "nominal"), ("pi_hat_sym", "nominal"), ("pi_hat_sym", "pi_hat"),
                         ("pi_hat_payload", "nominal"), ("pi_hat_payload", "pi_hat_sym"), ("pi_hat_trueI", "nominal_trueI")):
            ea = episode_means(np.sqrt((err[a_k][sel] ** 2).sum(1)), groups[sel])
            eb = episode_means(np.sqrt((err[b_k][sel] ** 2).sum(1)), groups[sel])
            d = eb - ea                                                # > 0: pi-hat better on that episode
            out[f"{a_k}_vs_{b_k}"] = dict(n_episodes=len(d), better_in=int((d > 0).sum()), ratio=float(ea.mean() / eb.mean()),
                                          wilcoxon_p=float(wilcoxon(d).pvalue) if np.any(d != 0) else None)
        return out

    res = {"all": summary(np.ones(W.E, bool))}
    for lo, hi, name in ((-1, 1e-6, "payload 0"), (1e-6, 0.4, "payload (0, 0.4]"), (0.4, 10, "payload > 0.4")):
        sel = (pay_w > lo) & (pay_w <= hi)
        if sel.sum() >= 5:
            res[name] = summary(sel)
    res["meta"] = dict(windows=int(W.E), split=a.split, window_seed=seed, support_s=1.0, query_s=TQ, model=os.path.abspath(a.model),
                       pi_hat_total_mass_error_kg=dict(mean=float(mass_err.mean()), mean_abs=float(np.abs(mass_err).mean())),
                       note="rigid-body base moments rebuilt in MuJoCo from the true task parameters; payload constant per window",
                       seconds=round(time.time() - t_start, 1))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"zero_shot_moments_{a.split}.json"), "w") as f:
        json.dump(res, f, indent=1)
    A = res["all"]
    print(f"windows {W.E}; true base-moment RMS {A['true_moment_rms_Nm']} N m")
    for k in names[1:]:
        print(f"  {k:15s} RMSE {A[k]['rmse_total_Nm'][0]:.4f} N m [{A[k]['rmse_total_Nm'][1]:.4f}, {A[k]['rmse_total_Nm'][2]:.4f}]  per axis {A[k]['per_axis_Nm']}")
    for kk in ("pi_hat_vs_nominal", "pi_hat_sym_vs_nominal", "pi_hat_sym_vs_pi_hat", "pi_hat_payload_vs_nominal",
               "pi_hat_payload_vs_pi_hat_sym", "pi_hat_trueI_vs_nominal_trueI"):
        print(f"  {kk}: {A[kk]}")
    print("->", os.path.join(a.out, f"zero_shot_moments_{a.split}.json"), f"({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
