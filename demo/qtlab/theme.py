"""Dark (default) and light palettes. Model colours keep their hue from flight.COLORS (the 3D scene uses the same
ones); for the UI each is nudged in lightness until it reaches 3:1 contrast against the plot background (the WCAG
minimum for graphical objects), so orange stays readable on white and purple on near-black."""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, field
from typing import Dict

# DejaVu Sans Regular (the system default here) misplaces the combining hat of "pi-hat" (U+03C0 U+0302): the hat floats
# onto the line above. Noto Sans and Fira Sans place it correctly in every weight.
FONT = "Noto Sans"


def _lin(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hexc):
    h = hexc.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast(a, b):
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _hex(rgb):
    return "#" + "".join(f"{int(round(max(0, min(1, x)) * 255)):02X}" for x in rgb)


def ensure_contrast(fg, bg, target=3.0):
    """Shift fg's HLS lightness away from bg until contrast >= target (hue and saturation kept)."""
    if contrast(fg, bg) >= target:
        return fg
    h = fg.lstrip("#"); r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    hh, ll, ss = colorsys.rgb_to_hls(r, g, b)
    step = 0.02 if luminance(bg) < 0.2 else -0.02
    while 0.0 <= ll <= 1.0:
        ll += step
        c = _hex(colorsys.hls_to_rgb(hh, min(max(ll, 0), 1), ss))
        if contrast(c, bg) >= target:
            return c
    return fg


@dataclass
class Theme:
    name: str
    bg: str            # window
    panel: str         # cards / plot background
    fg: str
    muted: str
    grid: str
    button: str
    button_hover: str
    accent: str
    good: str
    warn: str
    bad: str
    normal: str        # the BACK TO NORMAL button
    truth: str         # truth line / arrow in plots
    models: Dict[str, str] = field(default_factory=dict)

    def qss(self, S=1.0):
        f = lambda px: f"{int(round(px * S))}px"
        return f"""
        QWidget {{ background: {self.bg}; color: {self.fg}; font-size: {f(15)}; font-family: "{FONT}"; }}
        QLabel#muted {{ color: {self.muted}; font-size: {f(12)}; font-weight: 600; letter-spacing: 1px; }}
        QLabel#h1 {{ font-size: {f(26)}; font-weight: 800; }}
        QLabel#caption {{ font-size: {f(17)}; color: {self.fg}; }}
        QFrame#card {{ background: {self.panel}; border-radius: {f(10)}; }}
        QPushButton {{ background: {self.button}; border: none; border-radius: {f(7)}; padding: {f(8)} {f(10)};
                       color: {self.fg}; font-size: {f(14)}; }}
        QPushButton:hover {{ background: {self.button_hover}; }}
        QPushButton:checked {{ background: {self.accent}; color: white; font-weight: 700; }}
        QPushButton#normal {{ background: {self.normal}; color: white; font-size: {f(17)}; font-weight: 800; padding: {f(12)}; }}
        QPushButton#danger:checked {{ background: {self.bad}; }}
        QPushButton#rec {{ color: {self.bad}; font-weight: 700; }}
        QPushButton#rec:checked {{ background: {self.bad}; color: white; }}
        QListWidget {{ background: {self.panel}; border: none; border-radius: {f(8)}; font-size: {f(14)}; }}
        QListWidget::item {{ padding: {f(5)}; }}
        QListWidget::item:selected {{ background: {self.accent}; color: white; }}
        QToolTip {{ background: {self.panel}; color: {self.fg}; border: 1px solid {self.grid}; }}
        """


_MODEL_HUES = {"nominal": "#888780", "ridge": "#378ADD", "mlp": "#EF9F27", "mlp_refit": "#D4537E", "metal_v2": "#1D9E75",
               "metal_pi": "#7C4DDB"}


def _build(name, **kw):
    t = Theme(name=name, **kw)
    t.models = {k: ensure_contrast(c, t.panel) for k, c in _MODEL_HUES.items()}
    return t


DARK = _build("dark", bg="#0E1116", panel="#171B22", fg="#E8EAED", muted="#9AA0A6", grid="#2A303B", button="#232936",
              button_hover="#2E3646", accent="#2F6FEB", good="#2EB67D", warn="#E8A33D", bad="#E5484D", normal="#1F8A70",
              truth="#E8EAED")
LIGHT = _build("light", bg="#F3F4F6", panel="#FFFFFF", fg="#16191D", muted="#5B626B", grid="#E1E4E8", button="#E6E8EC",
               button_hover="#D9DCE1", accent="#1F5FD6", good="#1C8A57", warn="#B26F12", bad="#C8373C", normal="#17785F",
               truth="#16191D")
THEMES = {"dark": DARK, "light": LIGHT}


if __name__ == "__main__":                                  # print the contrast table (run: python -m qtlab.theme)
    for t in THEMES.values():
        print(t.name, {k: (v, round(contrast(v, t.panel), 2)) for k, v in t.models.items()})
