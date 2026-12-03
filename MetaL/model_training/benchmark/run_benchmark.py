"""BENCHMARK: Meta-L v2 against standard machine-learning baselines, on a sharded dataset (an ADDITION).

    python MetaL/model_training/benchmark/run_benchmark.py --config robots/oracle.json --data datasets/oracle_pickdrop \
        --model models/capacity_sweep/base_st16000_s0/model.pt --out results/benchmark_final_16k/s0 \
        --train-shards 2 --n-per-shard 500000 --mlp-epochs 40 --stream-episodes 0        (scripts/04_benchmark.sh)

Methods (baselines.py): 0 nominal physics, 1 ridge regression, 2 MLP 2x160, 5 MLP + last-layer refit, 9 Meta-L v2.
Protocol (identical to test/run_test.py, so v2's number here must equal run_test.py's; the script checks it):
  * test windows: test_id shards, seed 4321, --test-windows per shard, support 1.0 s, query 0.5 s, kept episodes only,
    one payload over support + query (shard_windows.draw)
  * loss: MSE / label std per row on the query, against H_true; RMSE per row in N / N m
  * every baseline setting (ridge lambda, MLP epoch, refit lambda and filtering) is chosen on the validation windows
    (seed 1234); the test windows are scored once
Also: support-length curve (0.5 / 1 / 2 s), payload bins, a STREAMING pass over whole test episodes (adapt on the last
1 s, predict the next 0.5 s, every 0.5 s, picks and drops included) with the error against time since the last payload
change, and statistics with the EPISODE as the unit (cluster bootstrap 95 % CI, Wilcoxon on per-episode means).
Writes <out>/summary.json, per_window.csv, streams.npz, baselines.pt (read by analysis/app.py and demo/).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", ".."))             # model_training/: _common, MetaL
try:
    import _common  # noqa: E402,F401  (Isaac Gym before torch, when present)
    from _common import load_cfg  # noqa: E402
except ImportError:                                                    # a folder without model_training/_common.py
    from MetaL.config import RobotConfig

    def load_cfg(path):
        return RobotConfig.from_json(path) if path else RobotConfig()
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from MetaL.model import predict, stretch_terms  # noqa: E402
from MetaL.model_rbc import MetaLRBC, adapt_rbc, load_any  # noqa: E402
from MetaL.model_training.benchmark.baselines import (MLPRefit, Ridge, feats, nominal_predict,  # noqa: E402
                                                      sample_training_set, train_mlp)
from MetaL.model_training.shard_windows import KEYS, PRE, Shard, WinR, cut, draw  # noqa: E402

ROWS = ["Fx", "Fy", "Fz", "tau_a1", "tau_a2"]
UNITS = ["N", "N", "N", "N m", "N m"]
METHODS = [
    dict(key="nominal", num=0, label="Nominal physics", color="#888780", adapts="no", learned="no",
         desc="URDF rigid body + datasheet drag/friction; no learning, no adaptation"),
    dict(key="ridge", num=1, label="Ridge regression", color="#378ADD", adapts="no", learned="global",
         desc="linear map of the 27 inputs, closed form, lambda chosen on validation"),
    dict(key="mlp", num=2, label="MLP 2x160", color="#EF9F27", adapts="no", learned="global",
         desc="27-160-160-5 ReLU network, Adam, best epoch on validation"),
    dict(key="mlp_refit", num=5, label="MLP + last-layer refit", color="#D4537E", adapts="805 weights / window",
         learned="global + support refit", desc="MLP whose output layer is re-fitted by ridge on the 1 s support window"),
    dict(key="metal_v2", num=9, label="Meta-L v2 (ours)", color="#1D9E75", adapts="38 physical parameters / window",
         learned="meta-learned prior", desc="physics regressor + meta-learned context prior, IV-ridge on the support"),
]
KEYS_M = [m["key"] for m in METHODS]
VAL_SEED, TEST_SEED = 1234, 4321
TQ = 0.5


def log(*a):
    print(*a, flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


# ============================================================================ windows (with their episode ids)
def fixed_windows_ids(paths, keep, n_per, seed, Ts, Mbar, gtot, dt):
    """shard_windows.fixed_windows with the support length as a parameter and the (shard, episode, t0) of each window
    returned. For Ts = 1.0 the windows (same rng, same draw order) are exactly fixed_windows' -> run_test.py's."""
    rng = np.random.default_rng(seed); arrs, pays, ids = [], [], []
    L = PRE + int(round(Ts / dt)) + int(round(TQ / dt))
    for si, p in enumerate(paths):
        sh = Shard(p, keep[os.path.basename(p)])
        picks = draw([sh], rng, n_per, L, PRE)
        a, pay = cut([sh], picks, L); arrs.append(a); pays.append(pay)
        ids += [(si, e, t0) for _, e, t0 in picks]
        del sh
    W = WinR({k: torch.cat([a[k] for a in arrs]) for k in KEYS}, torch.cat(pays), Mbar, gtot, dt, rbc=False)
    return W, np.array(ids)


def subset(W, sl, rbc):
    return WinR({k: getattr(W, k)[sl] for k in KEYS}, W.payload[sl], W.Mbar, W.gtot, W.dt, rbc=rbc)


# ============================================================================ evaluation
def window_truth(paths, ids, pay_q, robot):
    """True rigid-body parameters (payload of the window included) and true dissipation of each window: the
    'true-parameter floor' (the model structure with the right numbers; what is left is unmodelled: gusts, rotor lag)."""
    from MetaL.dataset_collection.sim.scenario import task_k
    from MetaL.rb import RigidBody
    rb = RigidBody(robot)
    keys = ("base_mass", "link1_mass", "link2_mass", "wind", "linear_drag", "quadratic_drag",
            "joint_viscous_friction", "joint_coulomb_friction")
    tk = []
    for p in paths:
        z = np.load(p)
        if not all(f"task_{k}" in z.files for k in keys):
            return None
        tk.append({k: z[f"task_{k}"] for k in keys})
    pis, ks = [], []
    for (si, e, _), pp in zip(ids, pay_q):
        t = tk[si]
        pis.append(rb.pi_task(t["base_mass"][e], t["link1_mass"][e], t["link2_mass"][e], float(pp), t["wind"][e]))
        ks.append(task_k({k: t[k][e:e + 1] for k in keys[4:]})[0].numpy())
    return torch.as_tensor(np.stack(pis), dtype=torch.float32), torch.as_tensor(np.stack(ks), dtype=torch.float32)


@torch.no_grad()
def eval_windows(models, m, W, Ts, chunk=100, want=None, truth=None):
    """Adapt on the support, predict the query, for every method. Returns preds {key: (E, nq, 5)}, H (E, nq, 5),
    v2 total-mass estimate (E,), seconds per window per method. truth = (pi (E, 27), k (E, 10)) adds preds['floor']."""
    want = want or KEYS_M
    ns, nq = int(round(Ts / W.dt)), int(round(TQ / W.dt)); L = PRE + ns + nq
    sup, qry = slice(PRE, PRE + ns), slice(PRE + ns, L)
    out = {k: [] for k in want}; H, mass = [], []; secs = {k: 0.0 for k in want}
    if truth is not None:
        out["floor"] = []
    for i in range(0, W.E, chunk):
        sl = slice(i, min(i + chunk, W.E))
        sub = subset(W, sl, rbc=True)
        B = sub.E; e = torch.arange(B); idx = torch.arange(L)[None].expand(B, -1)
        t0 = time.time(); T = stretch_terms(m, sub, e, idx, W.gtot); t_T = time.time() - t0
        H.append(T["H"][:, qry])
        if truth is not None:
            pi_w, k_w = truth[0][sl], truth[1][sl]
            out["floor"].append(torch.einsum("btik,bk->bti", T["Yq"][:, qry], pi_w) - T["acc_t"][:, qry] @ m.Mbar.T
                                + torch.einsum("btik,bk->bti", T["Yd"][:, qry], k_w))
        for k in want:
            t0 = time.time()
            if k == "metal_v2":
                th = adapt_rbc(m, T, sup); out[k].append(predict(m, T, th, qry)); mass.append(m.total_mass(th))
            elif k == "nominal":
                out[k].append(nominal_predict(m, T, qry))
            elif k in ("ridge", "mlp"):
                out[k].append(models[k](feats(sub, qry)))
            elif k == "mlp_refit":
                out[k].append(models[k].predict(sub, sup, qry))
            secs[k] += time.time() - t0 + (t_T if k in ("metal_v2", "nominal") else 0.0)
    preds = {k: torch.cat(v) for k, v in out.items()}
    return preds, torch.cat(H), (torch.cat(mass) if mass else None), {k: v / W.E for k, v in secs.items()}


def norm_loss(err, Hs):
    return ((err / Hs) ** 2).mean((1, 2))                               # per window (E,)


# ============================================================================ statistics (episode = unit)
def cluster_boot(vals, groups, n_boot=2000, seed=0, stat="mean"):
    """vals (E,) or (E, c); groups (E,) episode ids. Bootstrap over episodes. Returns (point, lo, hi)."""
    u, inv = np.unique(groups, return_inverse=True)
    V = vals.reshape(len(vals), -1)
    S = np.zeros((len(u), V.shape[1])); np.add.at(S, inv, V)
    C = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(u), np.full(len(u), 1.0 / len(u)), size=n_boot).astype(float)
    bs = (W @ S) / (W @ C)[:, None]
    pt = S.sum(0) / C.sum()
    if stat == "sqrt":
        bs, pt = np.sqrt(bs), np.sqrt(pt)
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    sq = lambda x: x.squeeze().tolist() if np.ndim(x) else float(x)
    return sq(pt), sq(lo), sq(hi)


def episode_means(vals, groups):
    u, inv = np.unique(groups, return_inverse=True)
    S = np.zeros(len(u)); np.add.at(S, inv, vals)
    return S / np.bincount(inv)


def leaderboard(preds, H, Hs, groups):
    res = {}
    Hs_np = Hs.numpy()
    for k, P in preds.items():
        err = (P - H).numpy()
        nl = ((err / Hs_np) ** 2).mean((1, 2))
        pt, lo, hi = cluster_boot(nl, groups)
        mse_rows = (err ** 2).mean(1)                                     # (E, 5)
        r_pt, r_lo, r_hi = cluster_boot(mse_rows, groups, stat="sqrt")
        f_pt, f_lo, f_hi = cluster_boot((err[..., :3] ** 2).sum(-1).mean(1), groups, stat="sqrt")
        res[k] = dict(norm_loss=pt, norm_loss_ci=[lo, hi], rmse=dict(zip(ROWS, r_pt)),
                      rmse_ci={r: [a, b] for r, a, b in zip(ROWS, r_lo, r_hi)}, rmse_force_norm=f_pt,
                      rmse_force_norm_ci=[f_lo, f_hi],
                      norm_loss_force=float(((err[..., :3] / Hs_np[:3]) ** 2).mean()),
                      norm_loss_arm=float(((err[..., 3:] / Hs_np[3:]) ** 2).mean()))
    return res


def paired_vs(preds, H, Hs, groups, ref="metal_v2"):
    Hs_np = Hs.numpy()
    L = {k: ((((P - H).numpy()) / Hs_np) ** 2).mean((1, 2)) for k, P in preds.items()}
    out = {}
    for k in preds:
        if k == ref:
            continue
        d = L[k] - L[ref]
        pt, lo, hi = cluster_boot(d, groups)
        dm = episode_means(d, groups)
        p = float(wilcoxon(dm).pvalue) if np.any(dm != 0) else 1.0
        out[k] = dict(diff=pt, diff_ci=[lo, hi], ratio=float(L[k].mean() / L[ref].mean()),
                      wilcoxon_p=p, n_episodes=int(len(dm)), frac_episodes_ref_better=float((dm > 0).mean()))
    return out


# ============================================================================ streaming over whole episodes
@torch.no_grad()
def streaming(models, m, path, keep_eps, Mbar, gtot, dt, n_eps=None, step=50, chunk=120):
    """Every `step` ticks: adapt on the last 1 s, predict the next 0.5 s (support may span a pick / drop)."""
    sh = Shard(path, keep_eps)
    z = np.load(path)
    p = np.load(path.replace(".npz", "_payload.npz"))
    eps = np.asarray(keep_eps)[: n_eps] if n_eps else np.asarray(keep_eps)
    L = PRE + 100 + 50; N = sh.T
    t0s = np.arange(0, N - L + 1, step)
    picks = [(0, int(e), int(t0)) for e in eps for t0 in t0s]
    m_struct = (z["task_base_mass"] + z["task_link1_mass"] + z["task_link2_mass"])
    preds = {k: np.full((len(eps), N, 5), np.nan, np.float32) for k in KEYS_M}
    Ht = np.full((len(eps), N, 5), np.nan, np.float32); mass = np.full((len(eps), N), np.nan, np.float32)
    for i in range(0, len(picks), chunk):
        pk = picks[i:i + chunk]
        a, pay = cut([sh], pk, L)
        W = WinR(a, pay, Mbar, gtot, dt, rbc=False)
        P, H, ms, _ = eval_windows(models, m, W, 1.0, chunk=chunk)
        for j, (_, e, t0) in enumerate(pk):
            ei = int(np.where(eps == e)[0][0]); s = slice(t0 + PRE + 100, t0 + L)
            Ht[ei, s] = H[j].numpy()
            for k in KEYS_M:
                preds[k][ei, s] = P[k][j].numpy()
            mass[ei, s] = float(ms[j])
    t = np.arange(N) * dt
    return dict(t=t, eps=eps, H=Ht, preds=preds, mass_est=mass, mass_true=m_struct[eps][:, None] + p["payload_t"][eps],
                payload=p["payload_t"][eps], pick_t=p["pick_t"][eps], drop_t=p["drop_t"][eps])


def recovery(st, Hs, bins=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, np.inf)):
    """Normalised error against the time since the last pick / drop (whole-episode streaming)."""
    t = st["t"]; Hs = Hs.numpy()
    ch = np.concatenate([st["pick_t"], st["drop_t"]], 1)                 # (n_eps, 4), inf = unused
    since = np.full(st["H"].shape[:2], np.inf)
    for i in range(len(ch)):
        for c in ch[i][np.isfinite(ch[i])]:
            d = t - c; since[i] = np.where((d >= 0) & (d < since[i]), d, since[i])
    ok = np.isfinite(st["H"][..., 0])
    out = dict(bins=[f"{a:g}-{b:g} s" if np.isfinite(b) else (f">{a:g} s") for a, b in zip(bins[:-1], bins[1:])], methods={})
    for k in KEYS_M:
        e2 = ((st["preds"][k] - st["H"]) / Hs) ** 2
        rows = []
        for a, b in zip(bins[:-1], bins[1:]):
            mk = ok & (since >= a) & (since < b)
            rows.append(dict(norm_loss=float(e2[mk].mean()) if mk.any() else None,
                             rmse_Fz=float(np.sqrt(((st["preds"][k] - st["H"])[..., 2][mk] ** 2).mean())) if mk.any() else None,
                             n=int(mk.sum())))
        nochange = ok & ~np.isfinite(since)
        out["methods"][k] = dict(bins=rows, whole=float(e2[ok].mean()),
                                 before_first_pick=float(e2[nochange].mean()) if nochange.any() else None)
    return out


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description="Meta-L v2 vs standard ML baselines")
    ap.add_argument("--config"); ap.add_argument("--data", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--name", default=None)
    ap.add_argument("--keep", default="keep_episodes_tilt60_err2m.json")
    ap.add_argument("--train-shards", type=int, default=6, help="train shards the baselines sample from")
    ap.add_argument("--n-per-shard", type=int, default=400_000, help="training samples per train shard")
    ap.add_argument("--mlp-epochs", type=int, default=40); ap.add_argument("--mlp-width", type=int, default=160)
    ap.add_argument("--val-windows", type=int, default=200); ap.add_argument("--test-windows", type=int, default=200)
    ap.add_argument("--stream-episodes", type=int, default=0, help="episodes per test shard to stream (0 = all kept)")
    ap.add_argument("--stream-shards", type=int, default=1)
    ap.add_argument("--save-traces", type=int, default=10, help="streamed episodes saved for the visualizer / video")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)
    cfg_r = load_cfg(a.config)
    keep = json.load(open(os.path.join(a.data, a.keep)))
    tr = sorted(glob.glob(f"{a.data}/train/train_??.npz")); va = sorted(glob.glob(f"{a.data}/val/val_??.npz"))
    te = sorted(glob.glob(f"{a.data}/test_id/test_id_??.npz"))
    z0 = np.load(te[0]); Mbar = torch.as_tensor(z0["Mbar"], dtype=torch.float32)
    gtot = torch.as_tensor(z0["gtot"], dtype=torch.float32); dt = float(z0["dt"]); del z0

    m = load_any(a.model, cfg_r); m.eval()
    assert isinstance(m, MetaLRBC), "the benchmark evaluates model v2 (an rbc checkpoint)"
    Hs = m.Hs.clone()
    log(f"model v2: {a.model} (sha {sha(a.model)}), {sum(p.numel() for n_, p in m.named_parameters() if not n_.startswith('adv'))} trainable")

    # ---------------------------------------------------------------- data for the baselines
    W_val, ids_val = fixed_windows_ids(va, keep["val"], a.val_windows, VAL_SEED, 1.0, Mbar, gtot, dt)
    log(f"val: {W_val.E} fixed windows (seed {VAL_SEED})")
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(tr))[: a.train_shards]
    Xs, Ys = [], []
    for i in order:
        sh = Shard(tr[i], keep["train"][os.path.basename(tr[i])])
        X, Y = sample_training_set([sh], a.n_per_shard, a.seed + int(i)); Xs.append(X); Ys.append(Y); del sh
    X, Y = torch.cat(Xs), torch.cat(Ys); del Xs, Ys
    log(f"baseline training set: {len(X):,} samples from {len(order)} train shards ({[os.path.basename(tr[i]) for i in order]})")
    nq = int(round(TQ / dt)); qv = slice(PRE + 100, PRE + 150); sv = slice(PRE, PRE + 100)
    Xq_val, Hq_val = feats(W_val, qv), W_val.H_true[:, qv]
    vloss = lambda P: float((((P - Hq_val) / Hs) ** 2).mean())

    # 1 ridge: lambda on val
    sel = {}
    best = None
    for lam in [0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1]:              # 0 = ordinary least squares
        r = Ridge(X, Y, Hs, lam)
        v = vloss(r(Xq_val)); sel.setdefault("ridge", []).append(dict(lam=lam, val=v))
        if best is None or v < best[0]:
            best = (v, r)
    ridge = best[1]; log(f"ridge: lambda {ridge.lam:g} val loss {best[0]:.4f}")

    # 2 MLP: best epoch on val
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mlp, hist_mlp = train_mlp(X, Y, Hs, lambda net: vloss(net(Xq_val)), epochs=a.mlp_epochs, width=a.mlp_width,
                              seed=a.seed, log=log, device=dev)
    log(f"mlp: {mlp.n_params()} parameters, best val {min(h['val'] for h in hist_mlp):.4f}")

    # 5 MLP + last-layer refit: lambda and feature filtering on val
    best = None
    for filt in (False, True):
        for lam in [1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]:
            rf = MLPRefit(mlp, lam, filt, gtot)
            try:
                with torch.no_grad():
                    v = vloss(rf.predict(W_val, sv, qv))
            except torch.linalg.LinAlgError:                     # too little ridge for 100 samples x 161 features
                v = float("inf")
            if not np.isfinite(v):
                v = float("inf")
            sel.setdefault("mlp_refit", []).append(dict(lam=lam, filtered=filt, val=v))
            if best is None or v < best[0]:
                best = (v, rf)
    refit = best[1]; log(f"mlp_refit: lambda {refit.lam:g}, filtered features {refit.filt}, val loss {best[0]:.4f}")
    del X, Y
    models = dict(ridge=ridge, mlp=mlp, mlp_refit=refit)
    torch.save(dict(ridge=ridge.state_dict(), ridge_lam=ridge.lam, mlp=mlp.state_dict(), mlp_width=a.mlp_width,
                    refit_lam=refit.lam, refit_filt=refit.filt, mlp_hist=hist_mlp, selection=sel),
               os.path.join(a.out, "baselines.pt"))

    # validation scores of every method (for the record; selection already done)
    Pv, Hv, _, _ = eval_windows(models, m, W_val, 1.0)
    val_scores = {k: float(norm_loss(P - Hv, Hs).mean()) for k, P in Pv.items()}
    log("val loss: " + "  ".join(f"{k} {v:.4f}" for k, v in val_scores.items()))
    del W_val

    # ---------------------------------------------------------------- TEST (scored once)
    W, ids = fixed_windows_ids(te, keep["test_id"], a.test_windows, TEST_SEED, 1.0, Mbar, gtot, dt)
    groups = ids[:, 0] * 100000 + ids[:, 1]
    pay_q = W.payload[:, PRE + 100].numpy()
    truth = window_truth(te, ids, pay_q, m.robot)
    P, H, mass, secs = eval_windows(models, m, W, 1.0, truth=truth)
    reference = {}
    if "floor" in P:
        reference["true_parameter_floor"] = leaderboard({"floor": P.pop("floor")}, H, Hs, groups)["floor"]
        log(f"true-parameter floor: norm loss {reference['true_parameter_floor']['norm_loss']:.4f}")
    from MetaL.model_training.shard_windows import fixed_windows, score
    W_ref = fixed_windows(te, keep["test_id"], a.test_windows, TEST_SEED, Mbar, gtot, dt)
    l_ref, _ = score(m, W_ref, rbc=True); del W_ref
    l_here = float(norm_loss(P["metal_v2"] - H, Hs).mean())
    parity = dict(run_test_loss=l_ref, benchmark_loss=l_here, abs_diff=abs(l_ref - l_here))
    log(f"parity with test/run_test.py: run_test {l_ref:.6f} vs benchmark {l_here:.6f}")
    if abs(l_ref - l_here) > 1e-4 * max(1.0, l_ref):
        raise SystemExit("PARITY FAILED: the benchmark windows / loss differ from run_test.py; nothing written")

    board = leaderboard(P, H, Hs, groups)
    paired = paired_vs(P, H, Hs, groups)
    for k in KEYS_M:
        b = board[k]
        log(f"TEST {k:10s} norm loss {b['norm_loss']:.4f} [{b['norm_loss_ci'][0]:.4f}, {b['norm_loss_ci'][1]:.4f}]  "
            f"RMSE " + " ".join(f"{r} {b['rmse'][r]:.3f}" for r in ROWS))

    # payload bins
    pbins = [("empty (0 kg)", pay_q == 0), ("0-0.4 kg", (pay_q > 0) & (pay_q <= 0.4)), ("0.4-0.8 kg", pay_q > 0.4)]
    by_payload = {}
    for name, mk in pbins:
        if mk.sum() < 5:
            continue
        by_payload[name] = dict(n=int(mk.sum()), methods={k: leaderboard({k: P[k][mk]}, H[mk], Hs, groups[mk])[k] for k in KEYS_M})
    # wind bins (steady wind magnitude of the episode)
    wind_mag = []
    for si, pth in enumerate(te):
        z = np.load(pth); wind_mag.append(np.linalg.norm(z["task_wind"][:, :2], axis=1))
    wm = np.array([wind_mag[s][e] for s, e, _ in ids])
    by_wind = {}
    for name, mk in [("|wind| < 1.5 N", wm < 1.5), ("1.5-3 N", (wm >= 1.5) & (wm < 3.0)), ("> 3 N", wm >= 3.0)]:
        if mk.sum() >= 5:
            by_wind[name] = dict(n=int(mk.sum()), methods={k: leaderboard({k: P[k][mk]}, H[mk], Hs, groups[mk])[k] for k in KEYS_M})

    # per-window table
    import pandas as pd
    rows = []
    for k in KEYS_M:
        err = (P[k] - H).numpy(); nl = ((err / Hs.numpy()) ** 2).mean((1, 2)); rm = np.sqrt((err ** 2).mean(1))
        for w in range(W.E):
            rows.append(dict(window=w, shard=int(ids[w, 0]), episode=int(ids[w, 1]), t0=int(ids[w, 2]), payload=float(pay_q[w]),
                             wind=float(wm[w]), method=k, norm_loss=float(nl[w]), **{f"rmse_{r}": float(rm[w, j]) for j, r in enumerate(ROWS)}))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "per_window.csv"), index=False)
    # a few example windows (support + query) for the trace viewer
    ex = np.random.default_rng(7).choice(W.E, size=min(24, W.E), replace=False)
    ex_traces = dict(H=H[ex].numpy(), payload=pay_q[ex], ids=ids[ex], **{f"pred_{k}": P[k][ex].numpy() for k in KEYS_M})
    del W

    # ---------------------------------------------------------------- support-length curve
    curve = {}
    for Ts, sd in ((0.5, TEST_SEED + 1), (1.0, None), (2.0, TEST_SEED + 2)):
        if Ts == 1.0:
            curve["1.0"] = {k: board[k]["norm_loss"] for k in KEYS_M}; continue
        Wc, idc = fixed_windows_ids(te, keep["test_id"], a.test_windows, sd, Ts, Mbar, gtot, dt)
        Pc, Hc, _, _ = eval_windows(models, m, Wc, Ts)
        curve[f"{Ts:.1f}"] = {k: float(norm_loss(Pc[k] - Hc, Hs).mean()) for k in KEYS_M}
        log(f"support {Ts} s: " + "  ".join(f"{k} {v:.4f}" for k, v in curve[f'{Ts:.1f}'].items()))
        del Wc

    # ---------------------------------------------------------------- streaming (whole episodes, picks and drops)
    streams = []
    for pth in te[: a.stream_shards]:
        kp = keep["test_id"][os.path.basename(pth)]
        streams.append(streaming(models, m, pth, kp, Mbar, gtot, dt, n_eps=a.stream_episodes or None))
    st = {k: (np.concatenate([s[k] for s in streams]) if k not in ("t", "preds") else streams[0][k]) for k in streams[0]}
    st["preds"] = {k: np.concatenate([s["preds"][k] for s in streams]) for k in KEYS_M}
    rec = recovery(st, Hs)
    log("streaming whole-episode norm loss: " + "  ".join(f"{k} {rec['methods'][k]['whole']:.4f}" for k in KEYS_M))
    ok = np.isfinite(st["H"][..., 0])
    mass_err = np.abs(st["mass_est"] - st["mass_true"])[ok]
    # episodes saved for the video / trace viewer: with a pick, varied picked mass
    pmax = st["payload"].max(1)
    srt = np.where(pmax > 0.05)[0]; srt = srt[np.argsort(-pmax[srt])]           # episodes with a real pick, heaviest first
    k1 = a.save_traces // 2
    spread = srt[k1:][:: max(1, (len(srt) - k1) // max(1, a.save_traces - k1))][: a.save_traces - k1]
    sel_ep = np.array(sorted(set(srt[:k1].tolist()) | set(spread.tolist())), dtype=int)
    np.savez_compressed(os.path.join(a.out, "streams.npz"), t=st["t"], episodes=st["eps"][sel_ep], H=st["H"][sel_ep],
                        mass_est=st["mass_est"][sel_ep], mass_true=st["mass_true"][sel_ep], payload=st["payload"][sel_ep],
                        pick_t=st["pick_t"][sel_ep], drop_t=st["drop_t"][sel_ep],
                        **{f"pred_{k}": st["preds"][k][sel_ep] for k in KEYS_M},
                        **{f"ex_{k}": v for k, v in ex_traces.items()})

    # ---------------------------------------------------------------- summary
    n_params = dict(nominal=0, ridge=ridge.n_params(), mlp=mlp.n_params(), mlp_refit=mlp.n_params(),
                    metal_v2=sum(p.numel() for n_, p in m.named_parameters() if not n_.startswith("adv")))
    info = {}
    ci = os.path.join(a.data, "collection_info.json")
    if os.path.exists(ci):
        info = json.load(open(ci))
    summary = dict(
        name=a.name or os.path.basename(os.path.normpath(a.out)), created=time.strftime("%Y-%m-%d %H:%M"),
        data=os.path.abspath(a.data), data_info=info, model=os.path.abspath(a.model), model_sha=sha(a.model),
        rows=ROWS, units=UNITS, label_std=dict(zip(ROWS, Hs.tolist())),
        methods=[dict(mm, n_params=n_params[mm["key"]], sec_per_window=secs[mm["key"]]) for mm in METHODS],
        protocol=dict(test_seed=TEST_SEED, val_seed=VAL_SEED, support_s=1.0, query_s=TQ, test_windows=int(len(ids)),
                      test_episodes=int(len(np.unique(groups))), test_shards=[os.path.basename(p) for p in te],
                      baseline_train_samples=int(a.n_per_shard * len(order)), mlp_epochs_max=a.mlp_epochs),
        parity=parity, selection=dict(ridge_lambda=ridge.lam, refit_lambda=refit.lam, refit_filtered=refit.filt,
                                      mlp_best_epoch=int(np.argmin([h["val"] for h in hist_mlp]) + 1), grid=sel),
        mlp_history=hist_mlp, val_loss=val_scores, test=board, reference=reference, paired_vs_metal_v2=paired, by_payload=by_payload, by_wind=by_wind,
        support_curve=curve, streaming=dict(recovery=rec, n_episodes=int(len(st["eps"])),
                                            v2_total_mass_abs_err_kg=dict(mean=float(mass_err.mean()),
                                                                          median=float(np.median(mass_err)))),
        runtime_s=time.time() - t_start)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log(f"done in {time.time() - t_start:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
