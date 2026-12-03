"""Physics gate for the live demo: the package's own convention check on the MuJoCo adapter.

    python demo/check_mujoco.py [--metal-root DIR] [--config robots/oracle.json]

Flies 4 nominal drones with the Lee collector in MuJoCo and compares the force labels with Y_rb pi + Y_d k (true
parameters); also re-scores them under common convention mistakes. Must print ok: True with 'as logged' ~ 0.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
from metal_root import default_metal_root  # noqa: E402  (MetaL/ in the repo root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal-root", default=default_metal_root())
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(a.metal_root))
    from MetaL.checks import convention_check
    from MetaL.config import RobotConfig
    from mj_drone import MuJoCoDrones
    cfg = RobotConfig.from_json(a.config) if a.config else RobotConfig()
    r = convention_check(MuJoCoDrones(cfg, 4), cfg, B=4, duration=8.0)
    print(json.dumps({"ok": r["ok"], "residual (relative RMS per row x y z a1 a2)": r["residual_rel"],
                      "best reading": r["best_reading"], "kinematics": r["kinematics_rel"]}, indent=1))
    print("ok:", r["ok"])


if __name__ == "__main__":
    main()
