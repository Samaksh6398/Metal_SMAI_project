"""Shared helpers for the Meta-L benchmark visualizer: load a results folder written by
MetaL/model_training/benchmark/run_benchmark.py (summary.json, per_window.csv, streams.npz)."""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results")       # <repo>/results
ROW_LABELS = {"Fx": "F_x (N)", "Fy": "F_y (N)", "Fz": "F_z (N)", "tau_a1": "τ_a1 (N·m)", "tau_a2": "τ_a2 (N·m)"}


@dataclass
class Run:
    path: str
    summary: Dict
    per_window: Optional[pd.DataFrame]
    streams: Optional[Dict[str, np.ndarray]]

    @property
    def name(self) -> str:
        return self.summary.get("name", os.path.basename(self.path))

    @property
    def methods(self) -> List[Dict]:
        return self.summary["methods"]

    @property
    def keys(self) -> List[str]:
        return [m["key"] for m in self.methods]

    def label(self, k: str) -> str:
        m = self.meth(k)
        return f"{m['num']} · {m['label']}"

    def color(self, k: str) -> str:
        return self.meth(k)["color"]

    def meth(self, k: str) -> Dict:
        return next(m for m in self.methods if m["key"] == k)


def fmt_p(p) -> str:
    """p-values below 1e-10 are reported as a bound (the normal approximation underflows to 0)."""
    if p is None or p != p:
        return "—"
    return "< 1e-10" if p < 1e-10 else f"{p:.1e}"


def list_runs(root: str = RESULTS) -> List[str]:
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(root, "*", "summary.json")))


def load_run(path: str) -> Run:
    summary = json.load(open(os.path.join(path, "summary.json")))
    pw = os.path.join(path, "per_window.csv")
    st = os.path.join(path, "streams.npz")
    streams = None
    if os.path.exists(st):
        z = np.load(st, allow_pickle=False)
        streams = {k: z[k] for k in z.files}
    return Run(path, summary, pd.read_csv(pw) if os.path.exists(pw) else None, streams)


def leaderboard_frame(run: Run) -> pd.DataFrame:
    rows = []
    T = run.summary["test"]
    P = run.summary.get("paired_vs_metal_v2", {})
    for m in run.methods:
        k = m["key"]; t = T[k]
        r = dict(Method=run.label(k), **{"Norm. loss": t["norm_loss"],
                 "95% CI": f"[{t['norm_loss_ci'][0]:.4f}, {t['norm_loss_ci'][1]:.4f}]"})
        for row in run.summary["rows"]:
            r[f"RMSE {row}"] = t["rmse"][row]
        r["|F| RMSE (N)"] = t["rmse_force_norm"]
        r["× Meta-L"] = P[k]["ratio"] if k in P else 1.0
        r["Wilcoxon p"] = P[k]["wilcoxon_p"] if k in P else None
        r["Params"] = m["n_params"]
        r["Adapts"] = m["adapts"]
        rows.append(r)
    return pd.DataFrame(rows)


def stream_pred(run: Run, k: str) -> np.ndarray:
    return run.streams[f"pred_{k}"]


def events(run: Run, i: int):
    """[(time, 'pick'|'drop', mass)] of saved streamed episode i."""
    s = run.streams; out = []
    for c in range(s["pick_t"].shape[1]):
        tp, td = s["pick_t"][i, c], s["drop_t"][i, c]
        if np.isfinite(tp):
            m = float(s["payload"][i][int(round(tp / 0.01)) + 1]) if int(round(tp / 0.01)) + 1 < s["payload"].shape[1] else 0.0
            out.append((float(tp), "pick", m))
        if np.isfinite(td):
            out.append((float(td), "drop", 0.0))
    return sorted(out)
