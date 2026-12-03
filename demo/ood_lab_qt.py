"""Meta-L OOD lab, Qt edition: one app, physics in its own process, an audience view and a presenter console.

    python demo/ood_lab_qt.py                      laptop + projector: audience fullscreen on the projector, console on the
                                                   laptop; one screen: console as a sidebar
    python demo/ood_lab_qt.py --tour               the scripted story drives the knobs
    python demo/ood_lab_qt.py --layout single      force one window

Keys (any window): 1 / 2 mode, 3 or space pause, 4 reset, 5-8 presets, 9 record, 0 back to normal, arrows / PageUp /
PageDown story (a presenter clicker works), T theme, F11 fullscreen, F2 swap screens, F3 one / two windows, Ctrl+Q quit.
Ctrl+C in the terminal quits gracefully (the recording is finalised).
3D view: drag rotate, shift-drag rotate horizontally, right-drag pan, scroll zoom, double-click re-frame.
Click a row of the ranking to hide / show that model in the plots; pause (space) and hover the error plot to read values.

The original two-window app (MuJoCo viewer + matplotlib panel) is unchanged: python demo/ood_lab.py
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VIZ = os.path.dirname(HERE)
from metal_root import default_metal_root  # noqa: E402  (MetaL/ in the repo root)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal-root", default=default_metal_root())
    ap.add_argument("--results", default=os.path.join(VIZ, "results", "oracle_demo"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tour", action="store_true", help="run the scripted OOD story")
    ap.add_argument("--clip", choices=("on", "off"), default="on",
                    help="safety clip of the flight baselines at start (key C toggles; evaluations never clip)")
    ap.add_argument("--script", default="", help="timed commands 't:cmd;...' (as ood_lab.py)")
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--layout", choices=["auto", "split", "single"], default="auto")
    ap.add_argument("--audience-screen", default=None, help="screen name (e.g. HDMI-A-0) or index for the audience view")
    ap.add_argument("--console-screen", default=None, help="screen name (e.g. eDP) or index for the presenter console")
    ap.add_argument("--windowed", action="store_true", help="maximised instead of fullscreen (F11 toggles)")
    ap.add_argument("--theme", choices=["dark", "light"], default="dark")
    ap.add_argument("--ui-scale", type=float, default=None)
    ap.add_argument("--fps", type=int, default=30, help="3D view frame rate")
    ap.add_argument("--rec-dir", default=os.path.join(VIZ, "videos", "recordings"))
    ap.add_argument("--rec-fps", type=int, default=15)
    ap.add_argument("--snap-dir", default=None, help=argparse.SUPPRESS)          # test aid: save window screenshots
    ap.add_argument("--snap-every", type=float, default=5.0, help=argparse.SUPPRESS)
    ap.add_argument("--profile-ui", default=None, help=argparse.SUPPRESS)        # test aid: cProfile stats file
    a = ap.parse_args()
    for p in (HERE, os.path.abspath(a.metal_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from qtlab.app import run
    run(a)


if __name__ == "__main__":
    main()
