"""UI-side store: accumulates the sim process's snapshots into ring buffers (plots, trails, ranking) and keeps the
latest instantaneous state (conditions, crashes, forces, story, toasts)."""
from __future__ import annotations

import numpy as np

KEEP_S = 40.0                # history kept for the plots (the window shows 30 s)
TRAIL_N = 250                # trail length in log entries (as ood_lab.LabScene)


class Store:
    def __init__(self, init):
        self.init = init
        self.dt, self.log_every = init["dt"], init["log_every"]
        self.origins = init["origins"]
        self.hidden = set()                     # models hidden in the plots (click in the ranking)
        self.snap = None
        self.epoch = None
        self.version = None
        self.events_key = None
        self.toasts = []
        self.ui_cmds = []
        self.n_snaps = 0
        self._clear("prediction")

    # ------------------------------------------------------------------ ingest
    def _clear(self, mode):
        self.mode = mode
        self.methods = list(self.init["methods"][mode])
        self.rows = self.init["pred_rows"] if mode == "prediction" else self.init["flight_rows"]
        M, B = len(self.methods), len(self.rows)
        self.t = np.zeros(0); self.err = np.zeros((0, M)); self.p = np.zeros((0, B, 3)); self.p_ref = np.zeros((0, 3))
        self.mass_est = np.zeros(0); self.mass_true = np.zeros(0); self.mass_est_pi = np.zeros(0)
        self.cap = int(KEEP_S / (self.dt * (self.log_every if mode == "prediction" else 1)))

    def apply(self, snap):
        """Returns a set of change flags: 'reset' (new epoch: mode change / reset / new family), 'version' (conditions,
        mode or story changed: re-sync widgets), 'events'."""
        flags = set()
        if snap["epoch"] != self.epoch:
            self._clear(snap["mode"]); self.epoch = snap["epoch"]; flags.add("reset")
        S = snap["series"]
        if len(S["t"]):
            def cat(a, b):
                out = np.concatenate([a, b]); return out[-self.cap:]
            self.t = cat(self.t, S["t"]); self.err = cat(self.err, S["err"]); self.p = cat(self.p, S["p"])
            self.p_ref = cat(self.p_ref, S["p_ref"]); self.mass_est = cat(self.mass_est, S["mass_est"])
            self.mass_true = cat(self.mass_true, S["mass_true"])
            if "mass_est_pi" in S:
                self.mass_est_pi = cat(self.mass_est_pi, S["mass_est_pi"])
        if snap["version"] != self.version:
            self.version = snap["version"]; flags.add("version")
        ek = tuple(snap["events"])
        if ek != self.events_key:
            self.events_key = ek; flags.add("events")
        self.toasts += snap["toasts"]; self.ui_cmds += snap.get("ui_cmds", [])
        self.snap = snap; self.n_snaps += 1
        return flags

    # ------------------------------------------------------------------ derived quantities
    @property
    def cond(self):
        return self.snap["cond"] if self.snap else None

    def rolling_err(self):
        """Prediction: causal mean of the normalised error over the last 2 s at every log entry (N, M)."""
        n = max(1, int(2.0 / (self.dt * self.log_every)))
        e = self.err
        if not len(e):
            return e
        c = np.cumsum(np.vstack([np.zeros((1, e.shape[1])), e]), 0)
        i = np.arange(1, len(e) + 1); lo = np.maximum(i - n, 0)
        return (c[i] - c[lo]) / (i - lo)[:, None]

    def ranking_values(self):
        """Per model: (value, unit, down, crashes). Prediction: 2 s rolling normalised error (= PredictEngine.rolling);
        flight: RMSE while flying since t = 2 s (= FlightEngine.rmse_cm), down = crashed / respawning now."""
        M = len(self.methods)
        if self.mode == "prediction":
            n = max(1, int(2.0 / (self.dt * self.log_every)))
            v = self.err[-n:].mean(0) if len(self.err) else np.full(M, np.nan)
            return v, "", np.zeros(M, bool), np.zeros(M, int)
        ins = self.snap["inst"] if self.snap else None
        if not ins:
            return np.full(M, np.nan), "cm", np.zeros(M, bool), np.zeros(M, int)
        v = np.where(ins["n_err"] > 0, ins["rmse"], np.nan)
        return v, "cm", ins["crashed"].astype(bool), ins["crashes"].astype(int)

    def down_spans(self, j):
        """Flight: [(t0, t1)] intervals where drone j was crashed / respawning (its error is NaN), in the kept history."""
        if self.mode != "flight" or not len(self.t):
            return []
        nan = ~np.isfinite(self.err[:, j])
        if not nan.any():
            return []
        d = np.diff(np.concatenate([[0], nan.astype(int), [0]]))
        s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        return [(self.t[a], self.t[min(b, len(self.t) - 1)]) for a, b in zip(s, e)]

    def crash_times(self, j):
        return [a for a, _ in self.down_spans(j) if a > self.t[0] + 1e-9]
