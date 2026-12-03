"""Slide 15 from the benchmark of the final model: the three 16,000-step training seeds (scripts/04_benchmark.sh final).

    python analysis/final_benchmark.py --runs results/benchmark_final_16k/s0 results/benchmark_final_16k/s1 results/benchmark_final_16k/s2

Reads only <run>/summary.json (run_benchmark.py). Meta-L numbers are the mean over the training seeds. The baselines
are retrained in every run with the same seed and data, so they are identical across runs; the script checks that.
Test loss = MSE / label variance per row, on the 200 fixed test windows (128 unseen drones, seed 4321).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

BASELINES = ("nominal", "ridge", "mlp", "mlp_refit")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    S = [json.load(open(os.path.join(r, "summary.json"))) for r in a.runs]

    for m in BASELINES:                                  # same seed + data in every run -> identical baselines
        v = [s["test"][m]["norm_loss"] for s in S]
        assert max(v) - min(v) < 1e-12, f"{m}: baselines differ across runs {v}"
    base = {m: S[0]["test"][m]["norm_loss"] for m in BASELINES}
    metal = np.array([s["test"]["metal_v2"]["norm_loss"] for s in S])
    floor = S[0]["reference"]["true_parameter_floor"]["norm_loss"]
    best = min(base, key=base.get)

    print(f"Test loss, {len(S)} training seeds of the final model (Meta-L: mean, per seed in brackets)")
    print(f"  true-parameter floor   {floor:.4f}")
    print(f"  Meta-L v2 (ours)       {metal.mean():.4f}  [{', '.join(f'{x:.4f}' for x in metal)}]")
    for m in sorted(BASELINES, key=base.get):
        print(f"  {m:22s} {base[m]:.4f}")
    r = base[best] / metal.mean()
    print(f"\nBest baseline: {best}. Meta-L is {r:.2f}x lower ({100 * (1 - 1 / r):.0f} % less); "
          f"per seed {', '.join(f'{base[best] / x:.2f}x' for x in metal)}")
    print(f"Meta-L / floor = {metal.mean() / floor:.3f} (within {100 * (metal.mean() / floor - 1):.1f} % of the floor)")

    print("\nBy payload carried (test loss; Meta-L mean over seeds):")
    bins = list(S[0]["by_payload"])
    print("  " + " " * 12 + "".join(f"{b:>14s}" for b in bins) + "   max/min")
    for m in (*BASELINES, "metal_v2"):
        v = np.array([[s["by_payload"][b]["methods"][m]["norm_loss"] for b in bins] for s in S]).mean(0)
        print(f"  {m:12s}" + "".join(f"{x:14.4f}" for x in v) + f"   {v.max() / v.min():.1f}x")

    rows = list(S[0]["reference"]["true_parameter_floor"]["rmse"])
    fl, mlp = S[0]["reference"]["true_parameter_floor"]["rmse"], S[0]["test"]["mlp"]["rmse"]
    print("\nRMSE per row: MLP vs the true-parameter floor (rows where the MLP is below the floor are flagged)")
    for k in rows:
        print(f"  {k:7s} MLP {mlp[k]:.3f}  floor {fl[k]:.3f}" + ("   <- below the floor" if mlp[k] < fl[k] else ""))

    print("\nPaired test vs Meta-L (episode = unit; Wilcoxon on per-episode means), per training seed:")
    for m in BASELINES:
        p = [s["paired_vs_metal_v2"][m] for s in S]
        ps = ", ".join(f"{x['wilcoxon_p']:.1e}" for x in p)
        wins = ", ".join(f"{x['frac_episodes_ref_better'] * x['n_episodes']:.0f}" for x in p)
        print(f"  {m:12s} p = {ps}   Meta-L better on {wins} of {p[0]['n_episodes']} drones")


if __name__ == "__main__":
    main()
