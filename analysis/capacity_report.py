"""Capacity sweep of Meta-L v2: tables, paired statistics and figures, from the result files only.

    python capacity_report.py        reads results/capacity_sweep/, writes capacity_sweep.json + figures/capacity_sweep/

Inputs: results/capacity_sweep/offline/<run>.json (MetaL/model_training/benchmark/capacity_eval.py) and
        results/capacity_sweep/flight_{dev,reported}.json (demo/eval_capacity_flight.py). Runs: <config>_st<steps>_s<seed>[_d2x].

Selection rule (written before any result was read): the recommended config has the lowest validation loss (mean over
the 3 training seeds, main budget) among the configs whose dev-seed flights (seeds 100-102) are not worse than base:
geometric mean over the six conditions of the paired RMSE ratio vs base (Meta-L + pi-hat drone) <= 1.05, and no more
crashes than base. Test windows and seeds 0-9 are read only for the report.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                                       # analysis/ sits in the repo root
RES = os.path.join(REPO, "results", "capacity_sweep")
FIG = os.path.join(REPO, "figures", "capacity_sweep")
ORDER = ["enc16", "base", "enc64", "enc128", "head32", "head128", "head256", "both4x", "dc12", "dc24"]
SWEEPS = {"Encoder width": (["enc16", "base", "enc64", "enc128"], "enc_d"),
          "Rigid-body head width": (["head32", "base", "head128", "head256"], "rb_h"),
          "Latent size": (["base", "dc12", "dc24"], "dc")}
DRONES = {"metal_pi": "Meta-L + pi-hat", "metal_v2": "Meta-L"}
SPLITS = (("train", "#257de0", "o"), ("val", "#f47230", "s"), ("test", "#00b894", "^"))     # validated: dataviz palette
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def parse(name):
    m = re.match(r"(.+)_st(\d+)_s(\d+)(_d2x)?$", name)
    return m.group(1), int(m.group(2)), int(m.group(3)), bool(m.group(4))


def main_steps(R, cfg):
    st = sorted({k[1] for k in R if k[0] == cfg and not k[2]})
    return 4000 if cfg == "base" else (st[-1] if st else None)


# ============================================================================ offline
def load_offline():
    R = {}
    for p in glob.glob(os.path.join(RES, "offline", "*.json")):
        d = json.load(open(p)); c, st, sd, d2 = parse(d["run"])
        R.setdefault((c, st, d2), {})[sd] = d
    return R


def agg(seeds):
    D = list(seeds.values())
    f = lambda g: np.array([g(d) for d in D], float)
    ms = lambda a: [float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0]
    zs = lambda d, s, k: d["final"]["zero_shot"].get(s, {}).get(k)
    out = dict(seeds=sorted(seeds), params=D[0]["params"], steps=D[0]["cfg"]["steps"],
               cfg={k: D[0]["cfg"][k] for k in ("dc", "enc_d", "enc_heads", "rb_h")})
    for k in ("train", "val", "test", "test_Ts0.5", "test_Ts2.0"):
        out[f"{k}_loss"] = ms(f(lambda d: d["final"][f"{k}_loss"]))
    out["gap_test_minus_train"] = ms(f(lambda d: d["final"]["test_loss"] - d["final"]["train_loss"]))
    out["test_rmse_rows"] = np.mean([d["final"]["test_rmse"] for d in D], 0).round(4).tolist()
    out["best_step_frac"] = ms(f(lambda d: d["final"]["best_step"] / d["cfg"]["steps"]))
    out["val_parity_max_abs"] = float(f(lambda d: d["final"]["val_parity_abs_diff"]).max())
    for s in ("val", "test_id"):
        try:
            out[f"zero_shot_{s}"] = dict(
                moments_rmse_Nm=ms(f(lambda d: zs(d, s, "pi_hat_payload_rmse_Nm")[0])),
                nominal_rmse_Nm=float(f(lambda d: zs(d, s, "nominal_rmse_Nm")[0]).mean()),
                mass_abs_err_kg=ms(f(lambda d: zs(d, s, "mass_error_kg")["mean_abs"])))
        except (TypeError, KeyError):
            out[f"zero_shot_{s}"] = None
    return out


def paired_test(R, key, ref, n_boot=5000, seed=0):
    """Per-window test loss averaged over training seeds, episode means, ratio key / ref with a cluster bootstrap CI."""
    from scipy.stats import wilcoxon
    A = np.mean([d["final"]["test_window_loss"] for d in R[key].values()], 0)
    B = np.mean([d["final"]["test_window_loss"] for d in R[ref].values()], 0)
    g = np.array(next(iter(R[ref].values()))["final"]["test_window_episode"])
    ep = np.unique(g); a = np.array([A[g == e].mean() for e in ep]); b = np.array([B[g == e].mean() for e in ep])
    rng = np.random.default_rng(seed); i = rng.integers(0, len(ep), (n_boot, len(ep)))
    r = a[i].mean(1) / b[i].mean(1)
    d = b - a
    return dict(ratio=float(a.mean() / b.mean()), ci95=[float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
                episodes=len(ep), better_in=int((d > 0).sum()),
                wilcoxon_p=float(wilcoxon(d).pvalue) if np.any(d != 0) else None)


# ============================================================================ flight
def load_flight(tag):
    p = os.path.join(RES, f"flight_{tag}.json")
    return json.load(open(p))["rows"] if os.path.exists(p) else []


def flight_stats(rows):
    """Per (config, steps, d2x) and condition: medians, crashes, paired ratio vs base@4000 (same training seed and flight
    seed), the identified-mass error, ms per tick."""
    by = {}
    for r in rows:
        if r["model"] == "deployed":
            key = ("deployed", 0, False); ts = 0
        else:
            c, st, ts, d2 = parse(r["model"]); key = (c, st, d2)
        by.setdefault(key, {})[(ts, r["seed"], r["condition"])] = r
    base = by.get(("base", 4000, False), {})
    conds = sorted({k[2] for v in by.values() for k in v}, key=lambda c: [r["condition"] for r in rows].index(c))
    out = {}
    for key, D in by.items():
        s = {}
        for c in conds:
            rr = {k: v for k, v in D.items() if k[2] == c}
            e = {}
            for dr in DRONES:
                v = [x[f"rmse_{dr}"] for x in rr.values()]
                ok = [x for x in v if x is not None]
                rat = [x[f"rmse_{dr}"] / base[k][f"rmse_{dr}"] for k, x in rr.items()
                       if k in base and x[f"rmse_{dr}"] is not None and base[k][f"rmse_{dr}"] is not None]
                e[dr] = dict(n=len(v), crashes=len(v) - len(ok), rmse_median=float(np.median(ok)) if ok else None,
                             ratio_vs_base_geomean=float(np.exp(np.mean(np.log(rat)))) if rat else None,
                             better_than_base_in=int(sum(x < 1 for x in rat)), pairs=len(rat))
            me = [x["mass_err_pi_kg"] for x in rr.values() if x["mass_err_pi_kg"] is not None]
            e["mass_err_pi_kg_median"] = float(np.median(me)) if me else None
            e["nominal_rmse_median"] = float(np.median([x["rmse_nominal"] for x in rr.values() if x["rmse_nominal"] is not None] or [np.nan]))
            e["ms_per_tick_median"] = float(np.median([x["ms_per_tick"] for x in rr.values()]))
            s[c] = e
        g = [s[c]["metal_pi"]["ratio_vs_base_geomean"] for c in conds if s[c]["metal_pi"]["ratio_vs_base_geomean"]]
        out[key] = dict(conditions=s, metal_pi_ratio_geomean_all=float(np.exp(np.mean(np.log(g)))) if g else None,
                        metal_pi_crashes=int(sum(s[c]["metal_pi"]["crashes"] for c in conds)),
                        metal_v2_crashes=int(sum(s[c]["metal_v2"]["crashes"] for c in conds)))
    return out, conds


def flight_ci(rows, n_boot=4000, seed=0):
    """Ratio vs base@4000 per drone, with its uncertainty split in two: a bootstrap CI over flight seeds (a config's
    log RMSE per flight seed and condition = the mean over its training seeds, paired with base on the flight seed and
    condition), and the ratio of each training seed on its own (their spread is the training-seed noise, usually the
    larger of the two). Also the ratio per condition and the median identified-mass error of the pi-hat drone."""
    D = {(r["model"], r["seed"], r["condition"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows}); conds = list(dict.fromkeys(r["condition"] for r in rows))
    grp = {}
    for m in sorted({r["model"] for r in rows}):
        if m == "deployed":
            grp.setdefault("deployed", []).append(m)
        else:
            c, st, _, d2 = parse(m); grp.setdefault(f"{c}_st{st}" + ("_d2x" if d2 else ""), []).append(m)
    if "base_st4000" not in grp:
        return {}
    L = lambda m, dr: np.array([[np.log(D[(m, s, c)][f"rmse_{dr}"]) for c in conds] for s in seeds])
    if any(D[k][f"rmse_{dr}"] is None for k in D for dr in DRONES):
        return {}                                                   # a crash: geometric means are undefined (none so far)
    rng = np.random.default_rng(seed); out = {}
    for g, ms in grp.items():
        e = {}
        for dr in DRONES:
            b = np.mean([L(m, dr) for m in grp["base_st4000"]], 0); d = np.mean([L(m, dr) for m in ms], 0) - b
            i = rng.integers(0, len(seeds), (n_boot, len(seeds)))
            bs = np.exp(d[i].mean((1, 2)))
            e[dr] = dict(ratio=float(np.exp(d.mean())), ci95_flight_seeds=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                         per_training_seed={m: float(np.exp((L(m, dr) - b).mean())) for m in ms},
                         per_condition={c: float(np.exp(d[:, j].mean())) for j, c in enumerate(conds)})
        e["mass_err_pi_kg_median"] = {c: float(np.median([D[(m, s, c)]["mass_err_pi_kg"] for m in ms for s in seeds])) for c in conds}
        e["rmse_cm_median"] = {dr: {c: float(np.median([D[(m, s, c)][f"rmse_{dr}"] for m in ms for s in seeds])) for c in conds}
                               for dr in ("metal_pi", "metal_v2", "nominal")}
        out[g] = e
    return out


# ============================================================================ figures
def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def fig_loss_vs_params(R, path):
    """x = the swept width on a log2 axis (tick labels add parameters and training steps). Horizontal lines: the deployed
    size trained longer (val loss), the control that separates model size from training length."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    longer = [(st, agg(R[("base", st, False)])["val_loss"][0]) for st in (8000, 16000) if ("base", st, False) in R]
    for ax, (title, (cfgs, field)) in zip(axs, SWEEPS.items()):
        _style(ax)
        cf = [c for c in cfgs if (c, main_steps(R, c), False) in R]
        if not cf:
            continue
        A = [agg(R[(c, main_steps(R, c), False)]) for c in cf]
        x = np.array([a["cfg"][field] for a in A], float)
        for k, col, mk in SPLITS:
            y = np.array([a[f"{k}_loss"][0] for a in A]); e = np.array([a[f"{k}_loss"][1] for a in A])
            ax.errorbar(x, y, yerr=e, color=col, marker=mk, ms=8, lw=2, capsize=3, mec="white", mew=1.5, label=k)
            same = [(a2["cfg"][field], a2[f"{k}_loss"][0]) for c in cf if c != "base" and (c, 4000, False) in R
                    and main_steps(R, c) != 4000 for a2 in [agg(R[(c, 4000, False)])]]
            if same:
                xs, ys = zip(*same)
                ax.plot(xs, ys, ls="none", marker=mk, ms=8, mfc="white", mec=col, mew=1.5)
        base_x = {"enc_d": 32, "rb_h": 64, "dc": 6}[field]
        ax.axvline(base_x, color=TEXT2, ls=":", lw=1)
        for (st, v), ls in zip(longer, ("--", (0, (1, 2)))):
            ax.axhline(v, color=SPLITS[1][1], ls=ls, lw=1.2)
            ax.annotate(f"deployed size, {st // 1000}k steps (val)", (0.0, v), xycoords=("axes fraction", "data"),
                        xytext=(4, -3 if st == 16000 else 3), textcoords="offset points", ha="left",
                        va="top" if st == 16000 else "bottom", color=TEXT2, fontsize=8)
        ax.set_xscale("log", base=2); ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xticks(x); ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{a['cfg'][field]}\n{a['params'] / 1000:.0f}k params\n{a['steps'] / 1000:.0f}k steps" for a in A], fontsize=8)
        ax.set_xlim(x.min() / 1.4, x.max() * 1.4)
        ax.set_xlabel({"enc_d": "encoder width", "rb_h": "rigid-body head width", "dc": "latent size"}[field], color=TEXT2, fontsize=9)
    axs[0].set_ylabel("normalised loss (1 s support -> 0.5 s query)", color=TEXT2, fontsize=9)
    axs[2].legend(frameon=False, fontsize=9, loc="center right")
    fig.suptitle("Error vs model size (mean +- sd over 3 training seeds). Filled: each size at its scaled budget; hollow: "
                 "the same size at 4000 steps; dotted: deployed size; lines: deployed size trained longer",
                 color=TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_curves(R, path):
    import matplotlib.pyplot as plt
    cf = [c for c in ORDER if (c, main_steps(R, c), False) in R]
    if not cf:
        return
    n = len(cf); cols = 5; rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.7 * rows), sharey=True, squeeze=False)
    for ax, c in zip(axs.flat, cf):
        _style(ax)
        D = list(R[(c, main_steps(R, c), False)].values())
        steps = [r["step"] for r in D[0]["curve"]]
        for k, col, mk in SPLITS:
            y = np.mean([[r[f"{k}_loss"] for r in d["curve"]] for d in D if len(d["curve"]) == len(steps)], 0)
            ax.plot(steps, y, color=col, lw=2, label=k)
        if c == "base":
            for st, ls in ((8000, "--"), (16000, (0, (1, 2)))):
                if ("base", st, False) in R:
                    E = list(R[("base", st, False)].values())
                    ax.plot([r["step"] for r in E[0]["curve"]], np.mean([[r["val_loss"] for r in d["curve"]] for d in E], 0),
                            color=SPLITS[1][1], lw=1.2, ls=ls, label=f"val, {st // 1000}k steps")
            ax.legend(frameon=False, fontsize=7, loc="upper right")
        ax.set_title(f"{c} ({D[0]['params'] / 1000:.0f}k params)", color=TEXT, fontsize=9, loc="left")
        ax.set_yscale("log")
    for ax in axs.flat[n:]:
        ax.axis("off")
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Learning curves (mean of 3 seeds; every 500 steps; same fixed windows)", color=TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_flight(F, conds, path, title):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    rowsk = [k for k in [("deployed", 0, False), ("base", 4000, False), ("base", 8000, False), ("base", 16000, False),
                         ("base", 4000, True), ("base", 8000, True)] if k in F]
    for c in ORDER:
        if c != "base":
            k = sorted([kk for kk in F if kk[0] == c and not kk[2]], key=lambda kk: -kk[1])
            if k:
                rowsk.append(k[0])
    if not rowsk:
        return
    fig, axs = plt.subplots(1, 2, figsize=(14, 0.45 * len(rowsk) + 1.8), sharey=True)
    cmap = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#dc3c3d"])
    for ax, dr in zip(axs, DRONES):
        M = np.array([[F[k]["conditions"][c][dr]["ratio_vs_base_geomean"] or np.nan for c in conds] for k in rowsk])
        ax.imshow(M, cmap=cmap, norm=LogNorm(0.5, 2.0), aspect="auto")
        for i, k in enumerate(rowsk):
            for j, c in enumerate(conds):
                e = F[k]["conditions"][c][dr]
                t = "-" if e["ratio_vs_base_geomean"] is None else f"{e['ratio_vs_base_geomean']:.2f}"
                if e["crashes"]:
                    t += f"\n{e['crashes']} crash"
                ax.text(j, i, t, ha="center", va="center", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds, rotation=25, ha="right", fontsize=8, color=TEXT2)
        ax.set_yticks(range(len(rowsk))); ax.set_yticklabels(["deployed" if k[0] == "deployed" else f"{k[0]} ({k[1] // 1000}k steps)" + (", 2x data" if k[2] else "")
                            for k in rowsk], fontsize=8, color=TEXT2)
        ax.axhline(5.5, color="white", lw=4)                       # the deployed size above, the other sizes below
        ax.set_title(f"{DRONES[dr]}: RMSE / base RMSE (paired geo-mean; blue = better)", color=TEXT, fontsize=10, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle(title, color=TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ============================================================================ main
def main():
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(FIG, exist_ok=True)
    R = load_offline()
    groups = {f"{c}_st{st}" + ("_d2x" if d2 else ""): (c, st, d2) for (c, st, d2) in R}
    off = {n: agg(R[k]) for n, k in sorted(groups.items(), key=lambda kv: (ORDER.index(kv[1][0]) if kv[1][0] in ORDER else 99, kv[1][1]))}
    ref = ("base", 4000, False)
    paired = {n: paired_test(R, k, ref) for n, k in groups.items() if ref in R and k != ref}
    out = dict(offline=off, paired_test_vs_base=paired)
    for tag in ("dev", "reported"):
        rows = load_flight(tag)
        if rows:
            F, conds = flight_stats(rows)
            out[f"flight_{tag}"] = {f"{k[0]}_st{k[1]}" + ("_d2x" if k[2] else ""): v for k, v in F.items()}
            out[f"flight_{tag}_ci"] = flight_ci(rows)
            fig_flight(F, conds, os.path.join(FIG, f"flight_{tag}.png"),
                       f"Closed loop ({tag} seeds): paired with base on the same training seed and flight seed")
    # the selection rule (docstring): val loss among configs not worse in dev flights
    if "flight_dev" in out:
        fd = out["flight_dev"]; bc = fd.get("base_st4000", {}).get("metal_pi_crashes", 0)
        ok = []
        for c in ORDER:
            n = f"{c}_st{main_steps(R, c)}"
            if n in off and n in fd and (fd[n]["metal_pi_ratio_geomean_all"] or 9) <= 1.05 and fd[n]["metal_pi_crashes"] <= bc:
                ok.append((off[n]["val_loss"][0], n))
        out["selection"] = dict(rule=__doc__.split("Selection rule")[1].split("\n\n")[0].strip(),
                                eligible=sorted(ok), recommended=min(ok)[1] if ok else None)
    tp = os.path.join(RES, "ms_per_tick_quiet.json")                   # demo/time_capacity_models.py
    if os.path.exists(tp):
        out["ms_per_tick_quiet"] = json.load(open(tp))["median"]
    json.dump(out, open(os.path.join(RES, "capacity_sweep.json"), "w"), indent=1)
    fig_loss_vs_params(R, os.path.join(FIG, "loss_vs_params.png"))
    fig_curves(R, os.path.join(FIG, "learning_curves.png"))
    # ---- printed table
    print(f"{'run group':18s} {'params':>7s} {'steps':>6s} {'train':>15s} {'val':>15s} {'test':>15s} {'gap':>8s} "
          f"{'test/base [95% CI]':>24s} {'Ts0.5':>7s} {'Ts2':>7s} {'moments':>7s} {'mass':>6s}")
    for n, a in off.items():
        p = paired.get(n)
        pr = f"{p['ratio']:.3f} [{p['ci95'][0]:.3f},{p['ci95'][1]:.3f}]" if p else "-"
        z = a.get("zero_shot_test_id") or {}
        print(f"{n:18s} {a['params']:7d} {a['steps']:6d} " + " ".join(f"{a[f'{k}_loss'][0]:.4f}+-{a[f'{k}_loss'][1]:.4f}" for k in ("train", "val", "test"))
              + f" {a['gap_test_minus_train'][0]:8.4f} {pr:>24s} {a['test_Ts0.5_loss'][0]:7.4f} {a['test_Ts2.0_loss'][0]:7.4f}"
              + (f" {z['moments_rmse_Nm'][0]:7.4f} {z['mass_abs_err_kg'][0]:6.3f}" if z else ""))
    for tag in ("dev", "reported"):
        if f"flight_{tag}" in out:
            print(f"\nflight ({tag}): Meta-L + pi-hat RMSE ratio vs base (geo-mean over conditions), crashes pi / v2")
            for n, v in out[f"flight_{tag}"].items():
                print(f"  {n:18s} {v['metal_pi_ratio_geomean_all'] or float('nan'):.3f}   crashes {v['metal_pi_crashes']} / {v['metal_v2_crashes']}")
            ci = out.get(f"flight_{tag}_ci") or {}
            if ci:
                print(f"  ({tag}) ratio vs base_st4000 [95% CI over flight seeds] | each training seed;  Meta-L + pi-hat, then Meta-L")
                for n, v in ci.items():
                    print(f"  {n:18s} " + "   ".join(
                        f"{v[dr]['ratio']:.3f} [{v[dr]['ci95_flight_seeds'][0]:.3f},{v[dr]['ci95_flight_seeds'][1]:.3f}] | "
                        + " ".join(f"{x:.3f}" for x in v[dr]["per_training_seed"].values()) for dr in ("metal_pi", "metal_v2")))
    if "selection" in out:
        print("\nselection:", out["selection"]["recommended"], "eligible:", out["selection"]["eligible"])
    print("wrote", os.path.join(RES, "capacity_sweep.json"), "and", FIG)


if __name__ == "__main__":
    main()
