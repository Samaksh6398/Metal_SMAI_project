"""Meta-train Meta-L on the SHARDED variation-2 dataset (datasets/drone_30k_pickdrop). A new script: MetaL/model.py
and MetaL/model_training/train/train_model_v1.py are not changed; the model, the loss and the update are MetaL.model's own (stretch_terms, adapt,
predict, the adversary), only the data path differs.

    python MetaL/model_training/train/train_model_v1_sharded.py --config robots/tarot/tarot_arm_hardware_2815g.json --data datasets/drone_30k_pickdrop \
        --steps 15000 --eval-every 1000 --out model_versions/model_v1/trained_30k/models/model_main_s0_v2.pt
    python MetaL/model_training/train/train_model_v1_sharded.py --selftest --config ... --v1-val datasets/drone_10k/val.npz \
        --v1-model model_versions/model_v1/trained_10k/models/model_main_s0_steps1500_hardware_2815g.pt

Why a new data path. train.py loads a whole split and precomputes the rigid-body regressors for every sample (Split.prep_rb):
~12 GB per 1,000-drone x 60 s shard, ~680 GB for the 24 train shards. A training step only ever uses 12 windows of
pre + Ts + Tq <= 3.22 s, so here:
  * POOL: 3 shards in memory at a time (only the 16 arrays training reads, ~1.5 GB each), one swapped every --swap-every
    steps, round-robin over all 24 in a shuffled order;
  * each step's 12 windows are cut out and the regressors computed on the windows alone. Exact: everything filtered
    (fir_t, 48-tap causal) is used only from index pre = 72 >= 47 on, where a window's filter output equals the full
    trajectory's (--selftest checks this against Split on the variation-1 val set);
  * the KEEP list (keep_episodes_tilt60_err2m.json: drones that tilted > 60 deg or drifted > 2 m are left out);
  * windows whose support + query span a pick or a drop are re-drawn (adaptation assumes one payload per window);
  * the payload adversary gets the payload at each sample (payload_t), not one value per episode.
Validation (validation/validate.py): fixed windows (seed 1234) from the val shards, Ts = 1.0 s, Tq = 0.5 s; normalised
loss and RMSE in N / N m. The window code is in shard_windows.py.
A checkpoint is written at every evaluation (<out>_stepN.pt) and the best on val is copied to <out>.
"""
import argparse, glob, json, os, shutil, time

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", ".."))   # model_training/: _common
import _common  # noqa: F401  (Isaac Gym before torch, when present)
import numpy as np
import torch
from torch import nn

from _common import load_cfg
from MetaL.model import (BURN_C, GROUPS7, P, Cfg, GradRev, MetaL, Norm, Split, adapt, load_checkpoint, predict,
                         save_checkpoint, stretch_terms)
from MetaL.model_training.shard_windows import KEYS, LMAX, PRE, Shard, Win, cut, draw, fit_norm, window_loss  # noqa: F401
from MetaL.model_training.validation.validate import val_loss, val_set

F32 = torch.float32


def selftest(a):
    """Window path == Split path, on the variation-1 val set and the flown model (same windows, same numbers)."""
    m = load_checkpoint(a.v1_model, load_cfg(a.config)); m.eval()
    S = Split(a.v1_val); g = torch.Generator().manual_seed(5)
    e = torch.randint(0, S.E, (24,), generator=g); t0 = torch.randint(100, S.T - LMAX - 2, (24,), generator=g)
    Ts, tq = 1.0, 0.5; ns, nq = int(Ts / S.dt), int(tq / S.dt); L = PRE + ns + nq
    idx = t0[:, None] + torch.arange(L)[None]; sup, qry = slice(PRE, PRE + ns), slice(PRE + ns, L)
    with torch.no_grad():
        T = stretch_terms(m, S, e, idx, S.gtot); ref = predict(m, T, adapt(m, T, sup), qry)
        arrs = {k: getattr(S, k)[e[:, None], idx] for k in KEYS}
        W = Win(arrs, torch.zeros(24, L), S.Mbar, S.gtot, S.dt)
        T2, _ = window_loss(m, W, Ts, tq); out = predict(m, T2, adapt(m, T2, sup), qry)
    d = float((out - ref).abs().max()); r = float(ref.abs().max())
    print(f"selftest: window path vs Split path, max |diff| {d:.2e} (prediction scale {r:.2f}) -> "
          f"{'PASS' if d <= 1e-4 * max(r, 1.0) else 'FAIL'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--data"); ap.add_argument("--out")
    ap.add_argument("--variant", default="main"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=15000); ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--pool", type=int, default=3); ap.add_argument("--swap-every", type=int, default=250)
    ap.add_argument("--val-windows", type=int, default=200, help="per val shard")
    ap.add_argument("--keep", default="keep_episodes_tilt60_err2m.json")
    ap.add_argument("--compare", nargs="*", default=[], help="other checkpoints to score on the same val windows")
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--v1-val"); ap.add_argument("--v1-model")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a)
    cfg_r = load_cfg(a.config)
    keep = json.load(open(os.path.join(a.data, a.keep)))
    tr = sorted(glob.glob(f"{a.data}/train/train_??.npz")); va = sorted(glob.glob(f"{a.data}/val/val_??.npz"))
    z0 = np.load(tr[0]); Mbar = torch.as_tensor(z0["Mbar"], dtype=F32); gtot = torch.as_tensor(z0["gtot"], dtype=F32)
    dt = float(z0["dt"]); del z0
    rng = np.random.default_rng(a.seed); order = list(rng.permutation(len(tr)))
    t_load = time.time()
    pool = [Shard(tr[i], keep["train"][os.path.basename(tr[i])]) for i in order[:a.pool]]; nxt = a.pool
    print(f"pool {[s.name for s in pool]} loaded in {time.time() - t_load:.0f}s; {len(tr)} train shards, "
          f"{sum(len(v) for v in keep['train'].values())} kept episodes", flush=True)
    norm = fit_norm(pool)
    W_val = val_set(a.data, keep, a.val_windows, Mbar, gtot, dt, shards=va)          # validation/validate.py
    print(f"val: {W_val.E} fixed windows from {len(va)} shards (Ts 1.0 s, Tq 0.5 s)", flush=True)
    for c in a.compare:
        mc = load_checkpoint(c, cfg_r); mc.eval(); l, r = val_loss(mc, W_val)
        print(f"compare {os.path.basename(c)}: val loss {l:.4f} (its own label scale)  RMSE {np.round(r, 3)}", flush=True)

    cfg = Cfg(variant=a.variant, steps=a.steps, seed=a.seed, n_tasks=sum(len(v) for v in keep["train"].values()))
    torch.manual_seed(a.seed); gen = torch.Generator().manual_seed(a.seed)
    m = MetaL(cfg, norm, Mbar, cfg_r)
    params = [p for n_, p in m.named_parameters() if not n_.startswith("adv")]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    opt_adv = torch.optim.Adam(m.adv.parameters(), lr=cfg.lr) if m.use_c else None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    hist, evals, best, t0w = [], [], (np.inf, None), time.time()
    for it in range(cfg.steps):
        if it > 0 and it % a.swap_every == 0:                       # rotate the pool: drop the oldest, load the next
            pool.pop(0); i = order[nxt % len(tr)]; nxt += 1
            pool.append(Shard(tr[i], keep["train"][os.path.basename(tr[i])]))
        Ts = cfg.ts_choices[int(torch.randint(0, len(cfg.ts_choices), (1,), generator=gen))]
        ns, nq = int(Ts / dt), int(cfg.tq / dt); L = PRE + ns + nq
        arrs, pay = cut(pool, draw(pool, rng, cfg.batch, L, PRE), L)
        W = Win(arrs, pay, Mbar, gtot, dt)
        e = torch.arange(cfg.batch); idx = torch.arange(L)[None].expand(cfg.batch, -1)
        sup, qry = slice(PRE, PRE + ns), slice(PRE + ns, L)
        T = stretch_terms(m, W, e, idx, gtot)
        th = adapt(m, T, sup)
        loss = (((predict(m, T, th, qry) - T["H"][:, qry]) / m.Hs) ** 2).mean()
        total = loss
        if m.use_c:
            c = T["c"][:, BURN_C:]
            p_t = ((pay[:, BURN_C:L] - m.n.pm) / m.n.ps)[..., None]           # payload at each sample
            total = total + cfg.lam_tv * (c[:, 1:] - c[:, :-1]).abs().mean()
            total = total + ((m.adv(GradRev.apply(c, cfg.lam_adv)) - p_t) ** 2).mean()
        opt.zero_grad()
        if opt_adv:
            opt_adv.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if opt_adv:
            opt_adv.step()
        hist.append(float(loss.detach()))
        if (it + 1) % 100 == 0:
            mu = dict(zip(GROUPS7, torch.exp(m.log_mu.detach()).numpy().round(3).tolist()))
            print(f"  [{cfg.variant}] it {it + 1} loss {np.mean(hist[-100:]):.4f} p_bar {float(m.theta_bar[P]) * m.p_scale:.3f} kg "
                  f"mu {mu} ({time.time() - t0w:.0f}s)", flush=True)
        if (it + 1) % a.eval_every == 0 or it + 1 == cfg.steps:
            m.eval(); l, r = val_loss(m, W_val); m.train()                 # validation/validate.py
            ck = a.out.replace(".pt", f"_step{it + 1}.pt"); save_checkpoint(m, ck, hist)
            evals.append(dict(step=it + 1, val_loss=l, rmse=r.tolist(), train_loss=float(np.mean(hist[-a.eval_every:]))))
            if l < best[0]:
                best = (l, ck)
            print(f"EVAL step {it + 1}: val loss {l:.4f}  RMSE [Fx Fy Fz N | Mx My N m] {np.round(r, 3)}  "
                  f"(best {best[0]:.4f} @ {os.path.basename(best[1])})", flush=True)
            json.dump(dict(evals=evals, best=best[1], data=a.data, keep=a.keep, steps=cfg.steps), open(a.out.replace(".pt", "_evals.json"), "w"), indent=1)
    shutil.copy(best[1], a.out)
    print(f"done in {time.time() - t0w:.0f}s; best on val: {os.path.basename(best[1])} (loss {best[0]:.4f}) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
