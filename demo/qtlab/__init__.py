"""Meta-L OOD lab, Qt edition: physics in its own process, an audience window and a presenter console.

    python demo/ood_lab_qt.py            (see ood_lab_qt.py for the flags)

Modules
    control      every user action on the lab, UI-agnostic (runs in the sim process)
    sim_worker   the sim process: Lab + LabControl, real-time pacing, snapshots out, commands in
    state        the UI-side store: accumulates snapshots into ring buffers for plots, trails and readouts
    render3d     MuJoCo offscreen (EGL) renderer + the overlays, and the 3D view widget with mouse camera control
    plots        error-over-time (clip-to-fliers), ranking table, identified mass
    console      the presenter console: story, mode, trajectory, knobs with training bands, toggles, presets
    gauges       OOD headline + gauges (shared by both windows)
    theme        dark / light palettes
    recorder     window capture -> ffmpeg
    app          windows, screens, keys, timers, shutdown
"""
