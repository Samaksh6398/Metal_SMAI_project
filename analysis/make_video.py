"""Render the method-comparison video from a benchmark results folder.

    python analysis/make_video.py --run results/oracle_demo --out videos/oracle_comparison.mp4 [--episodes 0 3] [--speed 1.0]

What it shows (streamed test flights: every 0.5 s each method adapts on the last 1 s, if it adapts at all, and
predicts the next 0.5 s; the payload is picked up and dropped mid-flight):
  left   the five model rows over the flight: the true H (black) and each method's prediction, drawn as time runs
  right  the total mass Meta-L v2 identifies (kg) against the truth, and each method's running error on this flight
Intro and closing cards carry the protocol and the held-out test leaderboard from summary.json.
Needs matplotlib and ffmpeg on PATH (conda install ffmpeg / apt install ffmpeg).
"""
from __future__ import annotations

import argparse
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

from vizlib import ROW_LABELS, events, fmt_p, load_run  # noqa: E402

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})
STYLE = {"nominal": dict(ls="--", lw=1.2), "ridge": dict(lw=1.2), "mlp": dict(lw=1.2), "mlp_refit": dict(lw=1.3),
         "metal_v2": dict(lw=2.2)}


def card(fig, writer, lines, seconds, fps):
    fig.clf()
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    y = 0.90
    for txt, kw in lines:
        ax.text(0.06, y, txt, transform=ax.transAxes, va="top", **kw)
        y -= kw.pop("_dy", 0.06) if "_dy" in kw else (0.075 if kw.get("fontsize", 14) >= 20 else 0.052)
    for _ in range(int(seconds * fps)):
        writer.grab_frame()


def intro_lines(run):
    s = run.summary; p = s["protocol"]; di = s.get("data_info", {})
    L = [("Meta-L v2 vs standard machine-learning baselines", dict(fontsize=26, weight="bold")),
         (f"Data: {di.get('simulator', os.path.basename(s['data']))} — pick-and-drop flights, payload 0–0.8 kg, "
          f"wind up to ±3 N", dict(fontsize=15, color="#444441")),
         (f"Held-out test: {p['test_windows']} windows from {p['test_episodes']} unseen drones; "
          f"adapt on {p['support_s']:g} s, predict the next {p['query_s']:g} s", dict(fontsize=15, color="#444441")),
         ("Every method gets the same inputs (state + accelerations); adaptive ones see only past measured data.",
          dict(fontsize=15, color="#444441")),
         ("", dict(fontsize=10))]
    for m in run.methods:
        L.append((f"●  {m['num']} · {m['label']}  —  {m['desc']}", dict(fontsize=15, color=m["color"])))
    L += [("", dict(fontsize=10)), ("Next: streamed test flights. Black = true residual force; coloured = predictions.",
                                     dict(fontsize=14, color="#5F5E5A", style="italic"))]
    return L


def outro_lines(run):
    s = run.summary; T = s["test"]; P = s.get("paired_vs_metal_v2", {}); rec = s["streaming"]["recovery"]
    L = [("Held-out test leaderboard (normalised loss, lower is better)", dict(fontsize=22, weight="bold")),
         (f"{'method':34s}{'norm. loss':>12s}{'95% CI':>22s}{'Fz RMSE':>11s}{'× Meta-L':>10s}{'first 0.5 s':>13s}",
          dict(fontsize=13, family="monospace", color="#444441"))]
    for m in sorted(run.methods, key=lambda m: -T[m["key"]]["norm_loss"]):
        k = m["key"]; t = T[k]; r = P[k]["ratio"] if k in P else 1.0
        first = rec["methods"][k]["bins"][0]["norm_loss"]
        L.append((f"{m['num']} · {m['label']:30s}{t['norm_loss']:12.4f}   [{t['norm_loss_ci'][0]:.4f}, {t['norm_loss_ci'][1]:.4f}]"
                  f"{t['rmse']['Fz']:9.3f} N{r:9.1f}×{first if first is None else round(first, 4):>13}",
                  dict(fontsize=13, family="monospace", color=m["color"], weight="bold" if k == "metal_v2" else "normal")))
    worst = max((P[k]["wilcoxon_p"] for k in P), default=1.0)
    fl = s.get("reference", {}).get("true_parameter_floor")
    if fl:
        L.append((f"{'  true-parameter floor (reference)':34s}{fl['norm_loss']:12.4f}   physics with every drone's true numbers",
                  dict(fontsize=13, family="monospace", color="#2C2C2A")))
    L += [("", dict(fontsize=10)),
          (f"95% CIs: bootstrap over test drones. Paired Wilcoxon on per-drone means vs Meta-L v2: largest p {'' if fmt_p(worst).startswith('<') else '= '}{fmt_p(worst)}.",
           dict(fontsize=13, color="#5F5E5A")),
          ("'first 0.5 s' = streamed error in the first 0.5 s after a pick or drop.", dict(fontsize=13, color="#5F5E5A")),
          (f"Meta-L v2 total-mass error while streaming: {s['streaming']['v2_total_mass_abs_err_kg']['mean'] * 1000:.0f} g mean "
           f"(it reports the payload in kg; the ML baselines have no such output).", dict(fontsize=13, color="#5F5E5A"))]
    return L


def episode(fig, writer, run, i, fps, speed, t_from):
    s = run.streams; t = s["t"]; H = s["H"][i]; keys = run.keys; rows = run.summary["rows"]
    Hs = np.array([run.summary["label_std"][r] for r in rows])
    P = {k: s[f"pred_{k}"][i] for k in keys}
    ok = np.isfinite(H[:, 0]); i0 = int(np.argmax(ok)); i1 = len(t) - int(np.argmax(ok[::-1]))
    ev = events(run, i)
    fig.clf()
    gs = fig.add_gridspec(5, 1, left=0.055, right=0.60, top=0.86, bottom=0.07, hspace=0.35)
    gr = fig.add_gridspec(2, 1, left=0.775, right=0.975, top=0.86, bottom=0.07, height_ratios=[1, 1.35], hspace=0.42)
    axs = [fig.add_subplot(gs[r, 0]) for r in range(5)]
    axm = fig.add_subplot(gr[0, 0]); axe = fig.add_subplot(gr[1, 0])
    carry = s["payload"][i] > 0
    lines = {}
    for r, ax in enumerate(axs):
        y = np.concatenate([H[ok, r]] + [P[k][ok, r] for k in keys if k != "nominal"])
        lo, hi = np.nanpercentile(y, [0.5, 99.5]); pad = 0.15 * (hi - lo + 1e-6)
        ax.set_xlim(t[i0], t[i1 - 1]); ax.set_ylim(lo - pad, hi + pad)
        ax.fill_between(t, lo - pad, hi + pad, where=carry, color="#FAEEDA", step="mid", lw=0)
        for (te_, kind, mass) in ev:
            ax.axvline(te_, color="#BA7517", lw=0.8, ls=":")
        ax.set_ylabel(ROW_LABELS.get(rows[r], rows[r]))
        if r < 4:
            ax.tick_params(labelbottom=False)
        lines[(r, "true")], = ax.plot([], [], color="black", lw=1.8, label="true H")
        for k in keys:
            lines[(r, k)], = ax.plot([], [], color=run.color(k), label=run.label(k), **STYLE.get(k, {}))
    axs[-1].set_xlabel("time (s)")
    for (te_, kind, mass) in ev:
        axs[0].annotate(f"pick {mass:.2f} kg" if kind == "pick" else "drop", (te_, 1.02), xycoords=("data", "axes fraction"),
                        fontsize=10, color="#854F0B", ha="center")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper left", bbox_to_anchor=(0.05, 0.945), ncol=6, frameon=False, fontsize=10.5)
    # mass panel
    mt, me = s["mass_true"][i], s["mass_est"][i]
    axm.set_xlim(t[i0], t[i1 - 1]); lo, hi = np.nanmin(mt) - 0.25, np.nanmax(mt) + 0.25
    axm.set_ylim(lo, hi); axm.set_title("Total mass identified by Meta-L v2", loc="left")
    axm.set_ylabel("kg"); axm.fill_between(t, lo, hi, where=carry, color="#FAEEDA", step="mid", lw=0)
    lm_t, = axm.plot([], [], color="black", lw=1.8, label="true"); lm_e, = axm.plot([], [], color=run.color("metal_v2"), lw=2.0, label="Meta-L v2")
    axm.legend(loc="upper right", frameon=False, fontsize=9)
    # running error bars (log scale)
    axe.set_title("Running error on this flight (normalised, log)", loc="left")
    ypos = np.arange(len(keys))[::-1]
    bars = axe.barh(ypos, np.full(len(keys), 1e-3), color=[run.color(k) for k in keys], height=0.6)
    axe.set_yticks(ypos, [run.label(k) for k in keys], fontsize=10); axe.set_xscale("log")
    e2_all = {k: np.where(ok, (((P[k] - H) / Hs) ** 2).mean(-1), np.nan) for k in keys}
    fin = np.concatenate([e2_all[k][ok] for k in keys])
    axe.set_xlim(max(1e-4, np.nanpercentile(fin, 2) * 0.5), np.nanmax([np.nanmean(e2_all[k]) for k in keys]) * 6)
    txts = [axe.text(0, y_, "", va="center", fontsize=10) for y_ in ypos]
    title = fig.suptitle("", x=0.055, y=0.985, ha="left", fontsize=15, weight="bold")
    ttl = f"Streamed test flight (drone #{int(s['episodes'][i])}) — adapt on the last 1 s, predict the next 0.5 s"
    n_frames = int((t[i1 - 1] - t[i0]) / speed * fps)
    for f in range(n_frames + int(1.5 * fps)):
        tc = t[i0] + min(f, n_frames) * speed / fps
        c = int(np.searchsorted(t, tc))
        sl = slice(i0, c)
        for r in range(5):
            lines[(r, "true")].set_data(t[sl], H[sl, r])
            for k in keys:
                lines[(r, k)].set_data(t[sl], P[k][sl, r])
        lm_t.set_data(t[sl], mt[sl]); lm_e.set_data(t[sl], me[sl])
        for j, k in enumerate(keys):
            v = np.nanmean(e2_all[k][sl]) if c > i0 + 1 else 1e-4
            bars[j].set_width(max(v, 1e-6)); txts[j].set_position((max(v, 1e-6) * 1.08, ypos[j])); txts[j].set_text(f"{v:.4f}")
        title.set_text(f"{ttl}     t = {tc:5.1f} s")
        writer.grab_frame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, nargs="*", default=None, help="indices into the saved streamed flights")
    ap.add_argument("--fps", type=int, default=20); ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--dpi", type=int, default=100)
    a = ap.parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH (conda install -c conda-forge ffmpeg, or apt install ffmpeg)")
    run = load_run(a.run)
    eps = a.episodes if a.episodes is not None else [0, 1]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig = plt.figure(figsize=(16, 9), dpi=a.dpi)
    writer = FFMpegWriter(fps=a.fps, bitrate=4000, extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, a.out, a.dpi):
        card(fig, writer, intro_lines(run), 7, a.fps)
        for i in eps:
            episode(fig, writer, run, i, a.fps, a.speed, None)
        card(fig, writer, outro_lines(run), 9, a.fps)
    print("->", a.out)


if __name__ == "__main__":
    main()
