"""Meta-train the "rbc" variant (MetaL/model_rbc.py: the transformer also gives the rigid-body prior, 6x6 spatial inertia
per body; the estimator refines it) on the SHARDED variation-2 dataset. An ADDITION: train_model_v1_sharded.py, MetaL/model.py and the
v2 model are not changed. Same data path, windows, pool, val windows and loss as train_model_v1_sharded.py; the differences:
  * encoder input 27 (zB + thrust + arm torques + measured acceleration), its own normalisation;
  * adaptation prior mean theta_bar(c) (adapt_rbc) instead of the constant;
  * no payload adversary (the context must carry the payload now).
  * --lam-smooth (2026-11-13, default 0.01 = v3; 0 = the unsmoothed first v3, deleted 2026-11-14): a SMOOTHNESS penalty on the rigid-body prior. Support + query
    of every window carry one payload (train_v2.draw), so the true rigid body is constant there; the prior's variance
    over that span is noise. Penalty = Var_t(total mass of pi_rb(c)) / (0.02 kg)^2 + mean_entries Var_t(theta_bar_rb(c)).
    In flight v3's mass prior wandered +-0.05 kg -> height error twice v2's without wind.
v2 is scored on the SAME val windows (--compare) so the two val losses are directly comparable.

    python MetaL/model_training/train/train_model_v2.py --config robots/tarot/tarot_arm_hardware_2815g.json --data datasets/drone_30k_pickdrop \
        --steps 15000 --eval-every 1000 --out model_versions/model_v2/models/model_v2_s0.pt \
        --compare model_versions/model_v1/trained_30k/models/model_main_s0_v2.pt
    python MetaL/model_training/train/train_model_v2.py --smoke ...     a few steps, nothing saved: checks shapes, gradients, the init identity
"""
import argparse, glob, json, os, shutil, time

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", ".."))   # model_training/: _common
import _common  # noqa: E402,F401  (Isaac Gym before torch, when present)
import numpy as np
import torch
from torch import nn

from _common import load_cfg
from MetaL.model import BURN_C, GROUPS7, P, Cfg, Norm, adapt, load_checkpoint, predict, save_checkpoint, stretch_terms
from MetaL.model_rbc import MetaLRBC, adapt_rbc, z_rbc
from MetaL.model_training.shard_windows import KEYS, PRE, Shard, WinR, cut, draw, fit_norm_rbc
from MetaL.model_training.validation.validate import val_loss, val_set


M_REF = 0.02                                                       # kg: the mass-wander scale of the penalty


def smooth_pen(m, c):
    """c (B, t, dc) over a constant-payload span -> the smoothness penalty, and the mean within-window mass sd (kg)."""
    pr = m.pi_rb(c); mt = pr[..., 0] + pr[..., 4] + pr[..., 14]
    tb = (pr - m.pi0[:24]) / m.pis[:24]
    return mt.var(1).mean() / M_REF ** 2 + tb.var(1).mean(), mt.std(1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=15000); ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--pool", type=int, default=3); ap.add_argument("--swap-every", type=int, default=250)
    ap.add_argument("--val-windows", type=int, default=200, help="per val shard")
    ap.add_argument("--keep", default="keep_episodes_tilt60_err2m.json")
    ap.add_argument("--compare", nargs="*", default=[], help="main-model checkpoints scored on the same val windows")
    ap.add_argument("--smoke", action="store_true", help="20 steps on 1 shard, small val, nothing saved")
    ap.add_argument("--lam-smooth", type=float, default=0.01, help="weight of the rigid-body prior smoothness penalty")
    # capacity (2026-11-30): defaults = the deployed v2 sizes (MetaL.model.Cfg)
    ap.add_argument("--dc", type=int, default=6, help="latent (context) size")
    ap.add_argument("--enc-d", type=int, default=32, help="encoder width")
    ap.add_argument("--enc-heads", type=int, default=2, help="encoder attention heads")
    ap.add_argument("--rb-h", type=int, default=64, help="rigid-body head hidden width")
    a = ap.parse_args()
    cfg_r = load_cfg(a.config)
    keep = json.load(open(os.path.join(a.data, a.keep)))
    tr = sorted(glob.glob(f"{a.data}/train/train_??.npz")); va = sorted(glob.glob(f"{a.data}/val/val_??.npz"))
    if a.smoke:
        tr, va, a.pool, a.steps, a.val_windows, a.eval_every = tr[:1], va[:1], 1, 20, 24, 10 ** 9
    z0 = np.load(tr[0]); Mbar = torch.as_tensor(z0["Mbar"], dtype=torch.float32)
    gtot = torch.as_tensor(z0["gtot"], dtype=torch.float32); dt = float(z0["dt"]); del z0
    rng = np.random.default_rng(a.seed); order = list(rng.permutation(len(tr)))
    t_load = time.time()
    pool = [Shard(tr[i], keep["train"][os.path.basename(tr[i])]) for i in order[:a.pool]]; nxt = a.pool
    print(f"pool {[s.name for s in pool]} loaded in {time.time() - t_load:.0f}s; {len(tr)} train shards", flush=True)
    norm = fit_norm_rbc(pool)
    W_val = val_set(a.data, keep, a.val_windows, Mbar, gtot, dt, shards=va)      # validation/validate.py; rbc rebuilt per chunk
    print(f"val: {W_val.E} fixed windows from {len(va)} shards (Ts 1.0 s, Tq 0.5 s)", flush=True)
    for c in a.compare:
        mc = load_checkpoint(c, cfg_r); mc.eval(); l, r = val_loss(mc, W_val, rbc=False)
        print(f"compare {os.path.basename(c)}: val loss {l:.4f}  RMSE {np.round(r, 3)}", flush=True)

    cfg = Cfg(variant="rbc", steps=a.steps, seed=a.seed, n_tasks=sum(len(v) for v in keep["train"].values()),
              dc=a.dc, enc_d=a.enc_d, enc_heads=a.enc_heads, rb_h=a.rb_h)
    torch.manual_seed(a.seed); gen = torch.Generator().manual_seed(a.seed)
    m = MetaLRBC(cfg, norm, Mbar, cfg_r)
    npar = lambda mod: sum(p.numel() for p in mod.parameters())
    print(f"model: dc {cfg.dc}, encoder width {cfg.enc_d} x {cfg.enc_heads} heads ({npar(m.enc)} params), rigid-body head "
          f"{cfg.rb_h} ({npar(m.rbh)}), trained total {npar(m) - npar(m.adv)}", flush=True)
    if a.smoke:                                   # the init identity: head output 0 -> rigid-body prior = pi0
        with torch.no_grad():
            d = (m.pi_rb(torch.zeros(3, cfg.dc)) - m.pi0[:24]).abs().max()
        print(f"smoke: init prior vs nominal max |diff| {float(d):.2e} -> {'PASS' if d < 1e-4 else 'FAIL'}", flush=True)
    params = [p for n_, p in m.named_parameters() if not n_.startswith("adv")]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    if not a.smoke:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
    hist, evals, best, t0w = [], [], (np.inf, None), time.time()
    hist_s = []
    for it in range(cfg.steps):
        if it > 0 and it % a.swap_every == 0 and len(tr) > a.pool:
            pool.pop(0); i = order[nxt % len(tr)]; nxt += 1
            pool.append(Shard(tr[i], keep["train"][os.path.basename(tr[i])]))
        Ts = cfg.ts_choices[int(torch.randint(0, len(cfg.ts_choices), (1,), generator=gen))]
        ns, nq = int(Ts / dt), int(cfg.tq / dt); L = PRE + ns + nq
        arrs, pay = cut(pool, draw(pool, rng, cfg.batch, L, PRE), L)
        W = WinR(arrs, pay, Mbar, gtot, dt)
        e = torch.arange(cfg.batch); idx = torch.arange(L)[None].expand(cfg.batch, -1)
        sup, qry = slice(PRE, PRE + ns), slice(PRE + ns, L)
        T = stretch_terms(m, W, e, idx, gtot)
        th = adapt_rbc(m, T, sup)
        loss = (((predict(m, T, th, qry) - T["H"][:, qry]) / m.Hs) ** 2).mean()
        c = T["c"][:, BURN_C:]
        total = loss + cfg.lam_tv * (c[:, 1:] - c[:, :-1]).abs().mean()
        if a.lam_smooth > 0:
            pen, msd = smooth_pen(m, T["c"][:, PRE:])                 # support + query: one payload
            total = total + a.lam_smooth * pen
            hist_s.append(float(msd.detach()))
        opt.zero_grad(); total.backward()
        gn = float(nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); sched.step()
        hist.append(float(loss.detach()))
        if a.smoke:
            gr = float(m.rbh[-1].weight.grad.abs().sum()) if m.rbh[-1].weight.grad is not None else 0.0
            print(f"  smoke it {it + 1}: loss {hist[-1]:.4f} grad-norm {gn:.3f} rb-head grad {gr:.2e}", flush=True)
            continue
        if (it + 1) % 100 == 0:
            mu = dict(zip(GROUPS7, torch.exp(m.log_mu.detach()).numpy().round(3).tolist()))
            sm = f" mass-prior sd {np.mean(hist_s[-100:]):.3f} kg" if hist_s else ""
            print(f"  [rbc] it {it + 1} loss {np.mean(hist[-100:]):.4f}{sm} mu {mu} ({time.time() - t0w:.0f}s)", flush=True)
        if (it + 1) % a.eval_every == 0 or it + 1 == cfg.steps:
            m.eval(); l, r = val_loss(m, W_val, rbc=True); m.train()       # validation/validate.py
            ck = a.out.replace(".pt", f"_step{it + 1}.pt"); save_checkpoint(m, ck, hist)
            evals.append(dict(step=it + 1, val_loss=l, rmse=r.tolist(), train_loss=float(np.mean(hist[-a.eval_every:]))))
            if l < best[0]:
                best = (l, ck)
            print(f"EVAL step {it + 1}: val loss {l:.4f}  RMSE [Fx Fy Fz N | Mx My N m] {np.round(r, 3)}  "
                  f"(best {best[0]:.4f} @ {os.path.basename(best[1])})", flush=True)
            json.dump(dict(evals=evals, best=best[1], data=a.data, keep=a.keep, steps=cfg.steps),
                      open(a.out.replace(".pt", "_evals.json"), "w"), indent=1)
    if a.smoke:
        m.eval(); l, r = val_loss(m, W_val, rbc=True)
        print(f"smoke: val loss after {a.steps} steps {l:.4f} RMSE {np.round(r, 3)} (nothing saved)", flush=True)
        return
    shutil.copy(best[1], a.out)
    print(f"done in {time.time() - t0w:.0f}s; best on val: {os.path.basename(best[1])} (loss {best[0]:.4f}) -> {a.out}",
          flush=True)


if __name__ == "__main__":
    main()
