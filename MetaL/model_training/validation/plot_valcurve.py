"""Training + validation curve of the flown 10k model from train_with_valcurve.py's outputs.
    python MetaL/model_training/validation/plot_valcurve.py model_versions/x500/gz_10k/train_logs/main_s0_steps1500_valcurve.csv \
        model_versions/x500/gz_10k/models/model_main_s0_steps1500_valcurve.pt model_versions/x500/gz_10k/train_logs/valcurve.png"""
import csv, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

rows = list(csv.DictReader(open(sys.argv[1])))
hist = np.asarray(torch.load(sys.argv[2], map_location="cpu", weights_only=False)["hist"], float)
st = np.array([int(r["step"]) for r in rows])
plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "legend.fontsize": 14})
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.plot(np.arange(1, len(hist) + 1), hist, color="#94a3b8", lw=0.6, alpha=0.6, label="training loss, every step")
run = np.convolve(hist, np.ones(100) / 100, mode="valid")
ax.plot(np.arange(100, len(hist) + 1), run, color="#1d4ed8", lw=2.2, label="training loss, 100-step mean")
ax.plot(st, [float(r["val_new200"]) for r in rows], "o-", color="#0f766e", lw=2.2, ms=7,
        label="validation, 200 unseen drones (seed 7022)")
ax.plot(st, [float(r["val_old16"]) for r in rows], "s--", color="#c2410c", lw=1.8, ms=6,
        label="validation, original 16 drones (seed 22)")
ax.set_xlabel("Training step"); ax.set_ylabel("Meta-loss (query MSE / label variance)")
ax.set_ylim(0, 0.10); ax.set_xlim(0, 1500); ax.grid(alpha=0.25)
ax.legend(loc="upper right", framealpha=0.95)
ax.set_title("Meta-L, 10,000 drones, 1,500 steps: training and validation loss", fontsize=17)
fig.tight_layout(); fig.savefig(sys.argv[3], dpi=120)
print("->", sys.argv[3])
