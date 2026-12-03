"""Standard machine-learning baselines for the Meta-L benchmark (an ADDITION: nothing in MetaL/ is changed).

Every method predicts the same thing on the same windows: H (5 rows: Fx, Fy, Fz in N, tau_a1, tau_a2 in N m) on the
0.5 s query, scored against the clean label H_true, with the loss normalised per row by the same label std (m.Hs of
the Meta-L checkpoint), exactly as shard_windows.score does.

Inputs (identical information for all methods; it is what Meta-L's own regressors are built from):
  query   x = [R (9), v (3), w (3), a (2), adot (2), chi_ddot (5) = [p_ddot (3), a_ddot (2)], w_dot (3)]   -> 27 numbers,
          the measured state with the TRUE accelerations, as Meta-L's query regressor Yq uses them
  support (adaptive methods only) the same 27 numbers with the MEASURED accelerations (acc_meas, wdot_meas) and the
          noisy label H_meas, as Meta-L's support regressor Phi and label use them. No method sees the query label.

Methods
  0 Nominal physics        H = Y_rb(x) pi_URDF - Mbar chi_ddot + Y_d(x) K_nom              no learning, no adaptation
  1 Ridge regression       H = W x + b, closed form, lambda on validation                    global, no adaptation
  2 MLP 2 x 160 (ReLU)     27 -> 160 -> 160 -> 5, Adam, early stopping on validation        global, no adaptation
  5 MLP + last-layer refit method 2, then the output layer (161 x 5) is re-fitted on the support window by ridge
                           toward the trained one: W = W0 + (Phi'Phi/n + lam I)^-1 Phi'(Y - Phi W0)/n
                           (lam and feature filtering chosen on validation)                adapts 805 numbers per window
  9 Meta-L v2              MetaLRBC + adapt_rbc (the model being evaluated)                 adapts 38 physical numbers
"""
from __future__ import annotations

import math
import time
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from MetaL.filters import fir_t

F32 = torch.float32
NX = 27


def feats(W, sl=slice(None), measured=False):
    """(E, t, 27) inputs of a window set W (Win / WinR) over the time slice sl."""
    acc = W.acc_meas if measured else W.acc_true
    wd = W.wdot_meas if measured else W.wdot_true
    return torch.cat([W.R[:, sl], W.v[:, sl], W.w[:, sl], W.a[:, sl], W.ad[:, sl], acc[:, sl], wd[:, sl]], -1)


def sample_training_set(shards, n_per_shard: int, seed: int):
    """Random (episode, time) samples from the kept episodes of the loaded shards: x (true accelerations), H_true."""
    g = np.random.default_rng(seed)
    X, Y = [], []
    for sh in shards:
        e = torch.as_tensor(sh.keep[g.integers(0, len(sh.keep), n_per_shard)])
        t = torch.as_tensor(g.integers(0, sh.T, n_per_shard))
        A = sh.a
        X.append(torch.cat([A["R"][e, t], A["v"][e, t], A["w"][e, t], A["a"][e, t], A["ad"][e, t],
                            A["acc_true"][e, t], A["wdot_true"][e, t]], -1))
        Y.append(A["H_true"][e, t])
    return torch.cat(X), torch.cat(Y)


class XNorm(nn.Module):
    def __init__(self, X):
        super().__init__()
        self.register_buffer("m", X.mean(0)); self.register_buffer("s", X.std(0) + 1e-4)

    def forward(self, x):
        return (x - self.m) / self.s


# ============================================================================ 0: nominal physics
def nominal_predict(m, T, q):
    """theta = 0 and k = K_nom: the URDF rigid body + datasheet drag / friction, no learning, no adaptation."""
    pi0, kn = m.pi0, m.kn
    return (torch.einsum("btik,k->bti", T["Yq"][:, q], pi0) - T["acc_t"][:, q] @ m.Mbar.T
            + torch.einsum("btik,k->bti", T["Yd"][:, q], kn))


# ============================================================================ 1: ridge regression
class Ridge(nn.Module):
    name = "ridge"

    def __init__(self, X, Y, Hs, lam):
        super().__init__()
        self.xn = XNorm(X); self.register_buffer("Hs", Hs)
        Z = torch.cat([self.xn(X), torch.ones(len(X), 1)], -1).double()
        R = torch.eye(NX + 1, dtype=torch.float64) * lam * len(X); R[-1, -1] = 0.0
        self.register_buffer("W", torch.linalg.solve(Z.T @ Z + R, Z.T @ (Y / Hs).double()).float())
        self.lam = lam

    def forward(self, x):
        z = torch.cat([self.xn(x), torch.ones(*x.shape[:-1], 1)], -1)
        return (z @ self.W) * self.Hs

    def n_params(self):
        return int(self.W.numel())


# ============================================================================ 2: MLP
class MLP(nn.Module):
    name = "mlp"

    def __init__(self, X, Hs, width=160):
        super().__init__()
        self.xn = XNorm(X); self.register_buffer("Hs", Hs)
        self.body = nn.Sequential(nn.Linear(NX, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.head = nn.Linear(width, 5)

    def features(self, x):
        return self.body(self.xn(x))

    def forward(self, x):
        return self.head(self.features(x)) * self.Hs

    def n_params(self):
        return sum(p.numel() for p in list(self.body.parameters()) + list(self.head.parameters()))


def train_mlp(X, Y, Hs, val_fn, epochs=30, batch=4096, lr=1e-3, seed=0, width=160, log=print, time_budget=None,
              device="cpu"):
    """Adam + cosine, MSE on H / Hs (the benchmark's loss); keeps the epoch with the best validation loss.
    val_fn(net) gets a CPU copy of the network."""
    import copy
    torch.manual_seed(seed)
    net = MLP(X, Hs, width).to(device)
    opt = torch.optim.Adam(list(net.body.parameters()) + list(net.head.parameters()), lr=lr)
    steps = epochs * math.ceil(len(X) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Xd, Yn = X.to(device), (Y / Hs).to(device)
    best, best_state, hist = float("inf"), None, []
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X), generator=g).to(device)
        tot = 0.0
        for i in range(0, len(X), batch):
            j = perm[i:i + batch]
            loss = ((net.head(net.features(Xd[j])) - Yn[j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss) * len(j)
        net.eval()
        with torch.no_grad():
            v = val_fn(copy.deepcopy(net).to("cpu"))
        hist.append(dict(epoch=ep + 1, train=tot / len(X), val=v))
        if v < best:
            best, best_state = v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        log(f"  mlp epoch {ep + 1}: train {tot / len(X):.4f} val {v:.4f} (best {best:.4f}) {time.time() - t0:.0f}s")
        if time_budget and time.time() - t0 > time_budget:
            log("  mlp: time budget reached"); break
    net = net.to("cpu"); net.load_state_dict(best_state); net.eval()
    return net, hist


# ============================================================================ 5: MLP + last-layer refit on the support
class MLPRefit:
    name = "mlp_refit"

    def __init__(self, net: MLP, lam: float, filt: bool, gtot):
        self.net, self.lam, self.filt, self.g = net, lam, filt, gtot
        self.W0 = torch.cat([net.head.weight.T, net.head.bias[None]], 0).detach()          # (161, 5)

    @torch.no_grad()
    def predict(self, W, sup, qry):
        """Refit the output layer on the support (measured inputs, H_meas), predict the query (true accelerations)."""
        net = self.net
        Hs = net.Hs
        f_all = net.features(feats(W, measured=True))                                       # whole window (history)
        if self.filt:                                                                        # label is F_tot-filtered:
            f_all = fir_t(f_all, self.g)                                                     # filter the features too
        Ph = torch.cat([f_all[:, sup], torch.ones(*f_all[:, sup].shape[:-1], 1)], -1).double()   # (E, n, 161)
        Yt = (W.H_meas[:, sup] / Hs).double()
        n = Ph.shape[1]
        A = Ph.transpose(1, 2) @ Ph / n + self.lam * torch.eye(Ph.shape[-1], dtype=torch.float64)
        r = Yt - Ph @ self.W0.double()
        # A is symmetric positive definite (lam > 0): Cholesky. (torch 2.15's batched LU solve hangs in MKL at this size.)
        dW = torch.cholesky_solve(Ph.transpose(1, 2) @ r / n, torch.linalg.cholesky(A))
        Wt = (self.W0.double() + dW).float()
        fq = net.features(feats(W, qry))
        Pq = torch.cat([fq, torch.ones(*fq.shape[:-1], 1)], -1)
        return (Pq @ Wt) * Hs

    def n_params(self):
        return self.net.n_params()
