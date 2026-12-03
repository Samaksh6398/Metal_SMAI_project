"""Static figures (PNG, 200 dpi) for slides from a benchmark results folder.

    python analysis/make_figures.py --run results/oracle_demo --out figures/oracle_demo
Writes leaderboard.png, rmse_per_output.png, paired_vs_metal.png, recovery_after_change.png, by_payload.png,
support_curve.png, flight_<i>.png.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vizlib import ROW_LABELS, events, fmt_p, load_run  # noqa: E402

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    fig.tight_layout(); fig.savefig(os.path.join(out, name), dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--flights", type=int, default=3)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    run = load_run(a.run); S = run.summary; T = S["test"]; K = run.keys; rows = S["rows"]
    lab = [run.label(k) for k in K]; col = [run.color(k) for k in K]

    v = np.array([T[k]["norm_loss"] for k in K]); ci = np.array([T[k]["norm_loss_ci"] for k in K])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(range(len(K)), v, yerr=[v - ci[:, 0], ci[:, 1] - v], color=col, capsize=4)
    for i, x in enumerate(v):
        ax.text(i, ci[i, 1] * 1.12, f"{x:.4f}", ha="center", va="bottom", fontsize=10)
    fl = S.get("reference", {}).get("true_parameter_floor")
    lo_y = min(ci[:, 0].min(), fl["norm_loss"] if fl else np.inf) * 0.5
    ax.set_ylim(lo_y, ci[:, 1].max() * 3)
    if fl:
        ax.axhline(fl["norm_loss"], color="black", ls="--", lw=1)
        ax.text(-0.45, fl["norm_loss"] * 1.08, f"true-parameter floor {fl['norm_loss']:.4f}", ha="left", va="bottom", fontsize=9)
    ax.set_xticks(range(len(K)), lab, rotation=15, ha="right"); ax.set_yscale("log")
    ax.set_ylabel("normalised test loss (log)"); ax.set_title(f"Held-out test loss — {S['protocol']['test_windows']} windows, "
                                                              f"{S['protocol']['test_episodes']} drones (95% CI over drones)")
    save(fig, a.out, "leaderboard.png")

    fig, axs = plt.subplots(1, len(rows), figsize=(15, 4))
    for j, (rw, ax) in enumerate(zip(rows, axs)):
        r = np.array([T[k]["rmse"][rw] for k in K]); c = np.array([T[k]["rmse_ci"][rw] for k in K])
        ax.bar(range(len(K)), r, yerr=[r - c[:, 0], c[:, 1] - r], color=col, capsize=3)
        ax.set_xticks(range(len(K)), [run.meth(k)["num"] for k in K]); ax.set_title(ROW_LABELS.get(rw, rw)); ax.set_yscale("log")
        ax.set_xlabel("method #")
    axs[0].set_ylabel("test RMSE (log)")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c_) for c_ in col], lab, loc="lower center", ncol=len(K), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(a.out, "rmse_per_output.png"), dpi=200); plt.close(fig)

    PV = S["paired_vs_metal_v2"]; ks = [k for k in K if k in PV]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, k in enumerate(ks):
        d = PV[k]
        ax.errorbar(d["diff"], i, xerr=[[d["diff"] - d["diff_ci"][0]], [d["diff_ci"][1] - d["diff"]]], fmt="o",
                    color=run.color(k), capsize=4, ms=8)
        ax.text(d["diff_ci"][1] * 1.3, i, f"{d['ratio']:.1f}× Meta-L, p {'' if fmt_p(d['wilcoxon_p']).startswith('<') else '= '}{fmt_p(d['wilcoxon_p'])}", va="center", fontsize=10)
    ax.set_yticks(range(len(ks)), [run.label(k) for k in ks]); ax.set_xscale("log")
    ax.set_xlabel("baseline loss − Meta-L v2 loss (paired, log; > 0 means Meta-L better)")
    ax.set_title("Paired comparison with Meta-L v2 (bootstrap 95% CI over drones; Wilcoxon on per-drone means)")
    save(fig, a.out, "paired_vs_metal.png")

    R = S["streaming"]["recovery"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k in K:
        ax.plot(R["bins"], [b["norm_loss"] for b in R["methods"][k]["bins"]], "o-", color=run.color(k), label=run.label(k),
                lw=3 if k == "metal_v2" else 1.8)
    ax.set_yscale("log"); ax.set_xlabel("time since the last pick or drop"); ax.set_ylabel("normalised loss (log)")
    ax.set_title(f"Streamed flights ({S['streaming']['n_episodes']} test drones): error after a payload change"); ax.legend(frameon=False)
    save(fig, a.out, "recovery_after_change.png")

    D = S.get("by_payload", {})
    if D:
        fig, ax = plt.subplots(figsize=(9, 4.5)); b = list(D); w = 0.8 / len(K)
        for i, k in enumerate(K):
            ax.bar(np.arange(len(b)) + (i - len(K) / 2 + 0.5) * w, [D[x]["methods"][k]["norm_loss"] for x in b], w,
                   color=run.color(k), label=run.label(k))
        ax.set_xticks(range(len(b)), [f"{x}\n(n={D[x]['n']})" for x in b]); ax.set_yscale("log")
        ax.set_ylabel("normalised test loss (log)"); ax.set_title("Test loss by payload carried"); ax.legend(frameon=False, fontsize=9)
        save(fig, a.out, "by_payload.png")

    C = S.get("support_curve", {})
    if C:
        xs = sorted(C, key=float); fig, ax = plt.subplots(figsize=(7, 4.5))
        for k in K:
            ax.plot([float(x) for x in xs], [C[x][k] for x in xs], "o-", color=run.color(k), label=run.label(k),
                    lw=3 if k == "metal_v2" else 1.8)
        ax.set_yscale("log"); ax.set_xlabel("support (adaptation) window (s)"); ax.set_ylabel("normalised test loss (log)")
        ax.set_title("Loss against adaptation-window length"); ax.legend(frameon=False, fontsize=9)
        save(fig, a.out, "support_curve.png")

    s = run.streams
    for i in range(min(a.flights, len(s["episodes"]))):
        t = s["t"]; H = s["H"][i]; ok = np.isfinite(H[:, 0])
        fig, axs = plt.subplots(6, 1, figsize=(12, 13), sharex=True)
        carry = s["payload"][i] > 0
        for j, rw in enumerate(rows):
            ax = axs[j]
            ax.plot(t[ok], H[ok, j], color="black", lw=1.8, label="true H")
            for k in K:
                ax.plot(t[ok], s[f"pred_{k}"][i][ok, j], color=run.color(k), lw=2.2 if k == "metal_v2" else 1.1,
                        ls="--" if k == "nominal" else "-", label=run.label(k))
            lo, hi = np.percentile(H[ok, j], [0.5, 99.5]); pad = 0.5 * (hi - lo + 1e-6)
            ax.set_ylim(lo - pad, hi + pad)                       # short transients at a pick / drop run off the axis
            ax.set_ylabel(ROW_LABELS.get(rw, rw))
        axs[5].plot(t[ok], s["mass_true"][i][ok], color="black", lw=1.8, label="true total mass")
        axs[5].plot(t[ok], s["mass_est"][i][ok], color=run.color("metal_v2"), lw=2.2, label="Meta-L v2 estimate")
        axs[5].set_ylabel("mass (kg)"); axs[5].set_xlabel("time (s)"); axs[5].legend(frameon=False)
        for ax in axs:
            yl = ax.get_ylim(); ax.fill_between(t, *yl, where=carry, color="#FAEEDA", lw=0, zorder=0); ax.set_ylim(yl)
            for te_, kind, m in events(run, i):
                ax.axvline(te_, color="#BA7517", ls=":", lw=1)
        axs[0].legend(ncol=6, frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.02))
        save(fig, a.out, f"flight_{i}.png")
    print("->", a.out)


if __name__ == "__main__":
    main()
