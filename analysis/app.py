"""Meta-L benchmark visualizer.   streamlit run analysis/app.py   (from the repo root)

Reads every results folder under results/ (written by MetaL/model_training/benchmark/run_benchmark.py) and shows the
methods side by side: leaderboard, per-output errors, paired statistics against Meta-L v2, conditions (payload, wind,
support length), error after a pick / drop, streamed flights and single windows, and the protocol behind the numbers.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from vizlib import ROW_LABELS, events, fmt_p, leaderboard_frame, list_runs, load_run

st.set_page_config(page_title="Meta-L benchmark", layout="wide")


@st.cache_data(show_spinner=False)
def _load(path, mtime):
    return load_run(path)


runs = list_runs()
if not runs:
    st.error("No results found. Put a folder with summary.json (from run_benchmark.py) under results/.")
    st.stop()

with st.sidebar:
    st.header("Meta-L benchmark")
    rp = st.selectbox("Results", runs, format_func=os.path.basename)
    run = _load(rp, os.path.getmtime(os.path.join(rp, "summary.json")))
    S = run.summary
    sel = st.multiselect("Methods", run.keys, default=run.keys, format_func=run.label)
    log_y = st.toggle("Log scale for losses", value=True)
    st.caption(f"Created {S['created']}  ·  model sha {S['model_sha']}")
if not sel:
    st.warning("Pick at least one method."); st.stop()

P = S["protocol"]; T = S["test"]; PV = S.get("paired_vs_metal_v2", {}); rows = S["rows"]; units = S["units"]
st.title("Meta-L v2 vs standard machine-learning baselines")
di = S.get("data_info", {})
st.caption(f"Data: **{di.get('simulator', os.path.basename(S['data']))}** ({os.path.basename(S['data'])})  ·  "
           f"test: {P['test_windows']} windows from {P['test_episodes']} held-out drones  ·  adapt on {P['support_s']:g} s, "
           f"predict {P['query_s']:g} s  ·  95 % CIs: bootstrap over episodes")
par = S.get("parity", {})
if par:
    st.caption(f"Parity check with test/run_test.py: Meta-L v2 test loss {par['run_test_loss']:.5f} (run_test) vs "
               f"{par['benchmark_loss']:.5f} (benchmark) — {'identical' if par['abs_diff'] < 1e-4 else 'DIFFERENT'}.")

base = [k for k in run.keys if k != "metal_v2"]
best_b = min(base, key=lambda k: T[k]["norm_loss"]) if base else None
c = st.columns(4)
c[0].metric("Meta-L v2 test loss", f"{T['metal_v2']['norm_loss']:.4f}")
if best_b:
    c[1].metric(f"Best baseline ({run.meth(best_b)['label']})", f"{T[best_b]['norm_loss']:.4f}",
                delta=f"{PV[best_b]['ratio']:.1f}× Meta-L", delta_color="off")
c[2].metric("Meta-L v2 F_z RMSE", f"{T['metal_v2']['rmse']['Fz']:.3f} N",
            delta=f"{T[best_b]['rmse']['Fz']:.3f} N best baseline" if best_b else None, delta_color="off")
c[3].metric("Meta-L v2 mass error (streaming)", f"{S['streaming']['v2_total_mass_abs_err_kg']['mean'] * 1000:.0f} g")

tabs = st.tabs(["Leaderboard", "Per output", "Paired test", "Conditions", "After pick / drop", "Flight viewer",
                "Window viewer", "Protocol"])


def bar_ci(keys, val, lo, hi, title, ylab, log=False):
    fig = go.Figure()
    for k in keys:
        fig.add_bar(x=[run.label(k)], y=[val[k]], marker_color=run.color(k), name=run.label(k),
                    error_y=dict(type="data", symmetric=False, array=[hi[k] - val[k]], arrayminus=[val[k] - lo[k]]))
    fig.update_layout(title=title, yaxis_title=ylab, showlegend=False, height=420, margin=dict(t=50, b=10))
    if log:
        fig.update_yaxes(type="log")
    return fig


# ---------------------------------------------------------------- leaderboard
with tabs[0]:
    df = leaderboard_frame(run)
    df = df[df["Method"].isin([run.label(k) for k in sel])]
    st.dataframe(df.style.format({"Norm. loss": "{:.4f}", **{f"RMSE {r}": "{:.4f}" for r in rows}, "|F| RMSE (N)": "{:.3f}",
                                  "× Meta-L": "{:.2f}", "Wilcoxon p": lambda v: "—" if v is None or pd.isna(v) else fmt_p(v),
                                  "Params": "{:,}"}), width="stretch", hide_index=True)
    l, r = st.columns(2)
    v = {k: T[k]["norm_loss"] for k in sel}
    lo = {k: T[k]["norm_loss_ci"][0] for k in sel}; hi = {k: T[k]["norm_loss_ci"][1] for k in sel}
    fig_l = bar_ci(sel, v, lo, hi, "Test loss (MSE / label variance, 5 rows)", "normalised loss", log_y)
    fl = S.get("reference", {}).get("true_parameter_floor")
    if fl:
        fig_l.add_hline(y=fl["norm_loss"], line_dash="dash", line_color="black",
                        annotation_text=f"true-parameter floor {fl['norm_loss']:.4f}", annotation_position="top right")
    l.plotly_chart(fig_l, width="stretch")
    if run.per_window is not None:
        pw = run.per_window[run.per_window.method.isin(sel)]
        fig = go.Figure()
        for k in sel:
            fig.add_box(y=pw[pw.method == k].norm_loss, name=run.label(k), marker_color=run.color(k), boxpoints=False)
        fig.update_layout(title="Per-window loss distribution", showlegend=False, height=420, margin=dict(t=50, b=10))
        if log_y:
            fig.update_yaxes(type="log")
        r.plotly_chart(fig, width="stretch")
    st.caption("Lower is better. 1.0 = as bad as predicting each row's mean; nominal physics can exceed 1. "
               "True-parameter floor = the physics model with every drone's TRUE masses, payload, wind and drag: what "
               "remains is unmodelled (gusts, rotor lag), so no method using these inputs should be expected below it.")

# ---------------------------------------------------------------- per output row
with tabs[1]:
    fig = make_subplots(rows=1, cols=len(rows), subplot_titles=[ROW_LABELS.get(r, r) for r in rows])
    for j, rw in enumerate(rows):
        for k in sel:
            t = T[k]; v_ = t["rmse"][rw]; lo_, hi_ = t["rmse_ci"][rw]
            fig.add_bar(x=[run.meth(k)["num"]], y=[v_], marker_color=run.color(k), name=run.label(k), showlegend=j == 0,
                        error_y=dict(type="data", symmetric=False, array=[hi_ - v_], arrayminus=[v_ - lo_]), row=1, col=j + 1)
        fig.update_xaxes(title_text="method #", row=1, col=j + 1, type="category")
        if log_y:
            fig.update_yaxes(type="log", row=1, col=j + 1)
    fig.update_layout(height=460, title="Test RMSE per output (physical units)", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    std = pd.DataFrame({"output": [ROW_LABELS.get(r, r) for r in rows], "label std": [S["label_std"][r] for r in rows]})
    st.caption("Label standard deviation (the scale each row's loss is normalised by):")
    st.dataframe(std.style.format({"label std": "{:.4f}"}), hide_index=True)

# ---------------------------------------------------------------- paired statistics
with tabs[2]:
    ks = [k for k in sel if k in PV]
    if not ks:
        st.info("Select at least one baseline.")
    else:
        fig = go.Figure()
        for k in ks:
            d = PV[k]
            fig.add_scatter(x=[d["diff"]], y=[run.label(k)], mode="markers", marker=dict(size=12, color=run.color(k)),
                            error_x=dict(type="data", symmetric=False, array=[d["diff_ci"][1] - d["diff"]],
                                         arrayminus=[d["diff"] - d["diff_ci"][0]]), showlegend=False)
        fig.add_vline(x=0, line_dash="dot")
        fig.update_layout(title="Loss of baseline − loss of Meta-L v2 (paired, same windows; > 0: Meta-L better)",
                          xaxis_title="difference in normalised loss", height=380, margin=dict(t=60))
        if log_y and all(PV[k]["diff_ci"][0] > 0 for k in ks):
            fig.update_xaxes(type="log")
        st.plotly_chart(fig, width="stretch")
        tab = pd.DataFrame([dict(Baseline=run.label(k), **{"loss ratio (× Meta-L)": PV[k]["ratio"],
                                 "difference": PV[k]["diff"], "95% CI": f"[{PV[k]['diff_ci'][0]:.4f}, {PV[k]['diff_ci'][1]:.4f}]",
                                 "Wilcoxon p (episodes)": PV[k]["wilcoxon_p"],
                                 "episodes where Meta-L better": PV[k]["frac_episodes_ref_better"],
                                 "episodes": PV[k]["n_episodes"]}) for k in ks])
        st.dataframe(tab.style.format({"loss ratio (× Meta-L)": "{:.2f}", "difference": "{:.4f}",
                                       "Wilcoxon p (episodes)": fmt_p, "episodes where Meta-L better": "{:.0%}"}),
                     hide_index=True, width="stretch")
        st.caption("Unit of analysis = test episode (one drone): windows from the same drone are correlated, so the CI "
                   "resamples whole episodes and the Wilcoxon signed-rank test uses per-episode mean differences.")

# ---------------------------------------------------------------- conditions
with tabs[3]:
    l, r = st.columns(2)
    for col, key, ttl in ((l, "by_payload", "Test loss by payload carried"), (r, "by_wind", "Test loss by steady wind")):
        D = S.get(key, {})
        if not D:
            col.info("not available"); continue
        fig = go.Figure()
        for k in sel:
            fig.add_bar(x=[f"{b} (n={D[b]['n']})" for b in D], y=[D[b]["methods"][k]["norm_loss"] for b in D],
                        name=run.label(k), marker_color=run.color(k))
        fig.update_layout(barmode="group", title=ttl, yaxis_title="normalised loss", height=420,
                          legend=dict(orientation="h", y=-0.25))
        if log_y:
            fig.update_yaxes(type="log")
        col.plotly_chart(fig, width="stretch")
    C = S.get("support_curve", {})
    if C:
        xs = sorted(C, key=float)
        fig = go.Figure()
        for k in sel:
            fig.add_scatter(x=[float(x) for x in xs], y=[C[x][k] for x in xs], mode="lines+markers", name=run.label(k),
                            line=dict(color=run.color(k), width=3 if k == "metal_v2" else 2))
        fig.update_layout(title="Test loss against the length of the adaptation (support) window", xaxis_title="support (s)",
                          yaxis_title="normalised loss", height=420)
        if log_y:
            fig.update_yaxes(type="log")
        st.plotly_chart(fig, width="stretch")
        st.caption("Non-adaptive methods do not use the support; their curve moves only because the windows differ.")

# ---------------------------------------------------------------- recovery after a payload change
with tabs[4]:
    R = S["streaming"]["recovery"]
    st.markdown(f"Streaming over **{S['streaming']['n_episodes']}** whole test flights: every 0.5 s each method adapts on "
                "the last 1 s (if it adapts) and predicts the next 0.5 s. Unlike the leaderboard windows, the support "
                "may contain a pick or a drop.")
    fig = go.Figure()
    for k in sel:
        y = [b["norm_loss"] for b in R["methods"][k]["bins"]]
        fig.add_scatter(x=R["bins"], y=y, mode="lines+markers", name=run.label(k),
                        line=dict(color=run.color(k), width=3 if k == "metal_v2" else 2))
    fig.update_layout(title="Error against time since the last pick or drop", xaxis_title="time since change",
                      yaxis_title="normalised loss", height=440)
    if log_y:
        fig.update_yaxes(type="log")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame({run.label(k): {"whole flight": R["methods"][k]["whole"],
                                              "before the first pick": R["methods"][k]["before_first_pick"],
                                              **{b: R["methods"][k]["bins"][i]["norm_loss"] for i, b in enumerate(R["bins"])}}
                               for k in sel}).T.style.format("{:.4f}", na_rep="—"), width="stretch")

# ---------------------------------------------------------------- flight viewer
with tabs[5]:
    s = run.streams
    if s is None:
        st.info("streams.npz not found.")
    else:
        n = len(s["episodes"])
        i = st.selectbox("Streamed test flight", range(n), format_func=lambda j: f"flight {j} — drone #{int(s['episodes'][j])}, "
                         f"max payload {s['payload'][j].max():.2f} kg")
        t = s["t"]; H = s["H"][i]; ok = np.isfinite(H[:, 0])
        fig = make_subplots(rows=6, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                            subplot_titles=[ROW_LABELS.get(r, r) for r in rows] + ["total mass (kg)"])
        for j, rw in enumerate(rows):
            fig.add_scatter(x=t[ok], y=H[ok, j], line=dict(color="black", width=2), name="true H", showlegend=j == 0,
                            row=j + 1, col=1)
            for k in sel:
                fig.add_scatter(x=t[ok], y=s[f"pred_{k}"][i][ok, j], line=dict(color=run.color(k), width=2.5 if k == "metal_v2" else 1.3,
                                dash="dash" if k == "nominal" else None), name=run.label(k), showlegend=j == 0, row=j + 1, col=1)
        fig.add_scatter(x=t[ok], y=s["mass_true"][i][ok], line=dict(color="black", width=2), name="true mass", row=6, col=1)
        fig.add_scatter(x=t[ok], y=s["mass_est"][i][ok], line=dict(color=run.color("metal_v2"), width=2.5),
                        name="Meta-L v2 mass", row=6, col=1)
        for (te_, kind, mass) in events(run, i):
            fig.add_vline(x=te_, line_dash="dot", line_color="#BA7517")
            fig.add_annotation(x=te_, y=1.02, yref="paper", text=f"pick {mass:.2f} kg" if kind == "pick" else "drop",
                               showarrow=False, font=dict(color="#854F0B"))
        fig.update_layout(height=1250, legend=dict(orientation="h", y=1.04), margin=dict(t=80))
        fig.update_xaxes(title_text="time (s)", row=6, col=1)
        st.plotly_chart(fig, width="stretch")
        Hs = np.array([S["label_std"][r] for r in rows])
        st.dataframe(pd.DataFrame({run.label(k): {"flight norm. loss": float(np.nanmean((((s[f'pred_{k}'][i] - H) / Hs) ** 2)[ok])),
                                                  "F_z RMSE (N)": float(np.sqrt(np.nanmean((s[f'pred_{k}'][i][ok, 2] - H[ok, 2]) ** 2)))}
                                   for k in sel}).T.style.format("{:.4f}"), width="stretch")

# ---------------------------------------------------------------- window viewer
with tabs[6]:
    s = run.streams
    if s is None or "ex_H" not in s:
        st.info("No example windows saved.")
    else:
        n = len(s["ex_H"])
        i = st.slider("Example test window (query 0.5 s)", 0, n - 1, 0)
        st.caption(f"payload {s['ex_payload'][i]:.2f} kg  ·  shard {int(s['ex_ids'][i][0])}, drone #{int(s['ex_ids'][i][1])}, "
                   f"t0 = {int(s['ex_ids'][i][2]) * 0.01:.2f} s")
        tq = np.arange(s["ex_H"].shape[1]) * 0.01
        fig = make_subplots(rows=1, cols=len(rows), subplot_titles=[ROW_LABELS.get(r, r) for r in rows])
        for j in range(len(rows)):
            fig.add_scatter(x=tq, y=s["ex_H"][i][:, j], line=dict(color="black", width=2), name="true H", showlegend=j == 0, row=1, col=j + 1)
            for k in sel:
                fig.add_scatter(x=tq, y=s[f"ex_pred_{k}"][i][:, j], line=dict(color=run.color(k), width=2.5 if k == "metal_v2" else 1.3),
                                name=run.label(k), showlegend=j == 0, row=1, col=j + 1)
        fig.update_layout(height=420, legend=dict(orientation="h", y=-0.2))
        fig.update_xaxes(title_text="time into query (s)")
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- protocol
with tabs[7]:
    st.subheader("Methods")
    st.dataframe(pd.DataFrame([{"#": m["num"], "method": m["label"], "learned": m["learned"], "adapts": m["adapts"],
                                "parameters": m["n_params"], "ms / window (eval)": 1000 * m["sec_per_window"],
                                "description": m["desc"]} for m in run.methods]).style.format({"ms / window (eval)": "{:.2f}",
                                                                                                "parameters": "{:,}"}),
                 hide_index=True, width="stretch")
    st.subheader("Settings chosen on validation (never on test)")
    sel_ = S["selection"]
    st.write(f"Ridge λ = {sel_['ridge_lambda']:g}; MLP best epoch = {sel_['mlp_best_epoch']}; "
             f"refit λ = {sel_['refit_lambda']:g}, filtered features = {sel_['refit_filtered']}")
    l, r = st.columns(2)
    if "mlp_refit" in sel_["grid"]:
        l.dataframe(pd.DataFrame(sel_["grid"]["mlp_refit"]), hide_index=True)
    h = pd.DataFrame(S["mlp_history"])
    if len(h):
        fig = go.Figure()
        fig.add_scatter(x=h.epoch, y=h.train, name="train"); fig.add_scatter(x=h.epoch, y=h.val, name="validation")
        fig.update_layout(title="MLP training curve", xaxis_title="epoch", yaxis_title="normalised loss", height=320)
        r.plotly_chart(fig, width="stretch")
    st.subheader("Validation loss of every method")
    st.dataframe(pd.DataFrame([S["val_loss"]]).style.format("{:.4f}"), hide_index=True)
    st.subheader("Raw protocol")
    st.json(dict(protocol=P, parity=S.get("parity"), data=S["data"], data_info=di, model=S["model"], runtime_s=S["runtime_s"]))
