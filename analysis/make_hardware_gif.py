"""Side-by-side GIF of the two hardware flights of 1 Dec 2026, for the README.

    python analysis/make_hardware_gif.py            (from the repo root; writes docs/assets/hardware_side_by_side.gif)

Left: PX4's built-in position controller, no model (videos/Without_model.mp4).
Right: ASMC + Meta-L v2 (videos/With_model.mp4).

Both clips start 0.3 s into the blade phase (overlay T+38.0 s and T+46.0 s; video time = T + 1 s) and run DUR seconds,
up to just before landing: lap 1 carrying the 30 g bottle, the release, lap 2 without it. The recording's own overlay
panels (phase, live blade RMSE, tracking-error plot) are cropped from the frames, not redrawn, so every number in the
GIF is the one the recording shows. Needs only the ffmpeg that imageio-ffmpeg ships in the metal_viz environment.
"""
from __future__ import annotations

import os
import subprocess

import imageio_ffmpeg

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "docs", "assets", "hardware_side_by_side.gif")

SPEED, FPS, DUR, HOLD = 4.0, 10, 42.0, 2.5   # playback speed-up, GIF frame rate, clip length (s), freeze at the end (s)
W, HEADER = 440, 40                           # width of each side, header height (px)
COLORS, BAYER = 192, 5                        # palette size; ordered-dither scale (higher = finer, smaller file)
BG = "0x0c1218"                               # background of the recording's overlay panel
FONT = next(f for f in ("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") if os.path.exists(f))

# crops are (w, h, x, y) in the 1920x1080 frame; the two recordings were framed slightly differently
SIDES = [
    dict(video="videos/Without_model.mp4", start=47.3, label="PX4 built-in controller  ·  no model", color="0xff6b6b",
         cam=(640, 400, 580, 132), phase=(360, 26, 368, 745), rmse=(265, 26, 1310, 745), plot=(512, 288, 668, 786)),
    dict(video="videos/With_model.mp4", start=39.3, label="ASMC + Meta-L v2  ·  with model", color="0x4da3ff",
         cam=(640, 400, 590, 65), phase=(360, 26, 380, 748), rmse=(255, 26, 1305, 748), plot=(500, 282, 676, 789)),
]


def crop(c):
    return "crop={}:{}:{}:{}".format(*c)


def side(i, s):
    """Filter chain for one side: header, camera, phase line, RMSE line, tracking-error plot, stacked."""
    v = f"v{i}"
    return (
        f"[{i}:v]setpts=(PTS-STARTPTS)/{SPEED},fps={FPS},split=4[{v}c][{v}s][{v}r][{v}p];"
        f"[{v}c]{crop(s['cam'])},scale={W}:-2:flags=lanczos,hqdn3d=4:4:8:8,"   # denoise: sensor noise bloats a GIF
        f"drawtext=fontfile={FONT}:text='{SPEED:g}× speed':fontsize=14:fontcolor=white:"
        f"box=1:boxcolor=black@0.55:boxborderw=4:x=w-tw-10:y=8,"
        f"pad={W}:ih+{HEADER}:0:{HEADER}:color={BG},"
        f"drawtext=fontfile={FONT}:text='{s['label']}':fontsize=19:fontcolor={s['color']}:x=12:y=10,"
        f"drawbox=x=0:y={HEADER - 3}:w={W}:h=3:color={s['color']}:t=fill[{v}C];"
        f"[{v}s]{crop(s['phase'])},pad={W}:ih:10:0:color={BG}[{v}S];"
        f"[{v}r]{crop(s['rmse'])},pad={W}:ih:10:0:color={BG}[{v}R];"
        f"[{v}p]{crop(s['plot'])},scale={W}:248:flags=lanczos[{v}P];"
        f"[{v}C][{v}S][{v}R][{v}P]vstack=4[{v}];"
    )


def main():
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    args = [ff, "-v", "error", "-y"]
    for s in SIDES:
        args += ["-ss", str(s["start"]), "-t", str(DUR), "-an", "-i", os.path.join(REPO, s["video"])]
    graph = "".join(side(i, s) for i, s in enumerate(SIDES))
    graph += (
        f"[v0]pad=iw+6:ih:0:0:color=black[v0p];[v0p][v1]hstack,tpad=stop_mode=clone:stop_duration={HOLD},split[a][b];"
        f"[a]palettegen=max_colors={COLORS}:stats_mode=full[pal];"
        f"[b][pal]paletteuse=dither=bayer:bayer_scale={BAYER}:diff_mode=rectangle"
    )
    subprocess.run(args + ["-filter_complex", graph, "-loop", "0", OUT], check=True)
    print(f"wrote {os.path.relpath(OUT, REPO)} ({os.path.getsize(OUT) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
