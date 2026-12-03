"""Record the audience window (3D + plots + captions, exactly as shown) to mp4: grab at a fixed rate, pipe raw frames to
ffmpeg from a writer thread. ffmpeg runs in its own session, so a terminal Ctrl+C never kills it mid-file; frames are
repeated when the UI falls behind, so the file's timeline stays real-time."""
from __future__ import annotations

import datetime
import os
import queue
import subprocess
import threading
import time

from PySide6 import QtCore, QtGui


class WindowRecorder:
    def __init__(self, out_dir, fps=15, max_w=1920):
        self.out_dir, self.fps, self.max_w = out_dir, fps, max_w
        self.ff = None; self.path = None; self.size = None; self.q = None; self.th = None
        self.t0 = 0.0; self.written = 0; self.grab_ms = 0.0; self.error = None

    @property
    def on(self):
        return self.q is not None

    def start(self):
        from ood_lab import ffmpeg_exe
        exe = ffmpeg_exe()
        if exe is None:
            raise RuntimeError("ffmpeg not found (pip install imageio-ffmpeg, or sudo apt install ffmpeg)")
        os.makedirs(self.out_dir, exist_ok=True)
        self.path = os.path.join(self.out_dir, "ood_lab_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".mp4")
        self.exe, self.size, self.ff, self.error = exe, None, None, None
        self.q = queue.Queue(maxsize=6); self.t0 = time.time(); self.written = 0
        self.th = threading.Thread(target=self._writer, daemon=True); self.th.start()
        return self.path

    def _writer(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            data, reps = item
            try:
                for _ in range(reps):
                    self.ff.stdin.write(data)
            except (BrokenPipeError, OSError) as e:
                self.error = f"ffmpeg stopped: {e}"; break

    def frame(self, widget):
        """Grab the widget once if a frame is due; returns False if recording had to stop (ffmpeg died)."""
        if not self.on:
            return True
        if self.error:
            return False
        due = int((time.time() - self.t0) * self.fps) + 1 - self.written
        if due <= 0:
            return True
        t = time.perf_counter()
        if self.size is None:                                # first frame fixes the size (even, for yuv420p)
            w, h = widget.width(), widget.height()
            if w > self.max_w:
                h, w = int(h * self.max_w / w), self.max_w
            self.size = (w // 2 * 2, h // 2 * 2)
            self.img = QtGui.QImage(self.size[0], self.size[1], QtGui.QImage.Format.Format_RGB32)   # BGRA in memory
            self.ff = subprocess.Popen([self.exe, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s",
                                        f"{self.size[0]}x{self.size[1]}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
                                        "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", self.path],
                                       stdin=subprocess.PIPE, start_new_session=True)
        p = QtGui.QPainter(self.img)                         # render straight into the reused frame: no pixmap, no
        sx, sy = self.size[0] / max(widget.width(), 1), self.size[1] / max(widget.height(), 1)   # format conversion
        if abs(sx - 1) > 1e-3 or abs(sy - 1) > 1e-3:
            p.scale(sx, sy)
        widget.render(p, QtCore.QPoint()); p.end()          # the QPainter overload needs the offset
        data = bytes(self.img.constBits())
        try:
            self.q.put((data, due), timeout=0.5); self.written += due
        except queue.Full:
            pass                                             # encoder behind: the next grab repeats more frames
        self.grab_ms = 0.9 * self.grab_ms + 0.1 * 1e3 * (time.perf_counter() - t)
        return True

    def stop(self):
        path, n, secs = self.path, self.written, time.time() - self.t0
        if self.q is not None:
            self.q.put(None); self.th.join(timeout=3.0)
        self.q = None
        if self.ff is not None:
            try:
                self.ff.stdin.close()
            except OSError:
                pass
            try:
                self.ff.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.ff.kill()
        self.ff = None
        return path, secs, n
