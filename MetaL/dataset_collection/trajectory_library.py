"""Variation 2 reference library: long episodes chained from many trajectory families, for the drone AND the arm.

Each episode (e.g. 60 s) is a chain of segments (4-20 s each). Every segment picks a family (circle, Hilbert curve, pick-
and-place, Lorenz, step, ...), a size (0.05-3 m, log-uniform), a rate (base 0.05-0.25 cycles/s x speed 0.3-3, log-uniform),
a plane (horizontal / vertical / tilted) and a velocity profile (constant, trapezoidal, sinusoidal, S-curve). Segments start
where the previous one ended. The raw chain then goes through a 4th-order critically damped prefilter (one bandwidth per
episode), which gives p, v, a consistent with each other and never overshoots the raw path (positive impulse response), so
the bounds below hold. Segments that exceed the speed / acceleration limits are slowed and shrunk, then regenerated.

    library_refs(B, t, g) -> (p, v, a, q, dq, ddq), each (B, ch, T) float64     (scenario.TRAJECTORIES signature)

Limits: |v| <= 5 m/s, |a_xy| <= 6 m/s^2 (31 deg tilt), |a_z| <= 4 m/s^2, z in 0.5 .. 2.7 m, xy within 6 m of the start.
Arm (package angles, Tarot range): a1 = -0.81 +- 0.48, a2 = -0.09 +- 1.75, |dq| <= 2.0 rad/s, |ddq| <= 20 rad/s^2.
CATALOG maps every requested trajectory name to the family that produces it; UNSUPPORTED lists the ones this simulator and
collector cannot produce, and why.
"""
from __future__ import annotations

import math

import numpy as np
import torch

D64 = torch.float64
TAU = 2 * math.pi

# ── limits ──
V_MAX, A_XY_MAX, A_Z_MAX = 5.0, 6.0, 4.0
Z_C, Z_H, XY_R = 1.6, 1.1, 6.0                 # z soft-bounded to Z_C +- Z_H, xy radius XY_R
POS_WN = (1.5, 8.0)                            # prefilter bandwidth, rad/s, log-uniform per episode
ARM_C, ARM_H = np.array([-0.81, -0.09]), np.array([0.48, 1.75])   # ~0.1 rad inside the hard limits (overshoot when carrying)
ARM_DQ_MAX, ARM_DDQ_MAX, ARM_WN = 2.0, 20.0, (4.0, 20.0)
SEG_DUR = (4.0, 20.0)
SIZE = (0.05, 3.0)                             # m, half-size, log-uniform
BASE_RATE, SPEED = (0.05, 0.25), (0.3, 3.0)    # cycles/s, multiplier
ARM_RATE = (0.03, 0.6)


def _lu(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


# ═════════════════════════════════════════════ shape helpers (unit size, s = cycles)
def tri(s):                                    # 0 -> 1 -> 0 per cycle
    f = s % 1.0
    return 1.0 - np.abs(2.0 * f - 1.0)


def poly(V, s, mode="closed"):
    """Walk the polyline V (k, d) at constant speed: closed loop, out-and-back ('back') or once and hold ('once')."""
    V = np.asarray(V, float)
    if mode == "closed":
        V = np.vstack([V, V[:1]]); f = s % 1.0
    elif mode == "back":
        f = tri(s)
    else:
        f = np.clip(s, 0.0, 1.0)
    L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(V, axis=0), axis=1))]
    d = f * L[-1]
    i = np.clip(np.searchsorted(L, d, side="right") - 1, 0, len(V) - 2)
    w = ((d - L[i]) / np.maximum(L[i + 1] - L[i], 1e-12))[:, None]
    return V[i] * (1 - w) + V[i + 1] * w


def p3(xy, z=None):
    xy = np.asarray(xy, float)
    if xy.shape[1] == 3:
        return xy
    return np.column_stack([xy, np.zeros(len(xy)) if z is None else z])


def ngon(n, r2=None, rot=0.0):
    k = n * 2 if r2 is not None else n
    th = rot + TAU * np.arange(k) / k
    r = np.ones(k) if r2 is None else np.where(np.arange(k) % 2 == 0, 1.0, r2)
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


def hilbert(order):
    n = 2 ** order; pts = []
    for d in range(n * n):
        x = y = 0; t = d; s = 1
        while s < n:
            rx = 1 & (t // 2); ry = 1 & (t ^ rx)
            if ry == 0:
                if rx == 1:
                    x, y = s - 1 - x, s - 1 - y
                x, y = y, x
            x += s * rx; y += s * ry; t //= 4; s *= 2
        pts.append((x, y))
    P = np.array(pts, float); return 2 * P / (n - 1) - 1


def peano(order):
    if order == 0:
        return np.zeros((1, 2))
    sub = peano(order - 1); S = 3 ** (order - 1); out = []
    for i in range(3):
        for j in (range(3) if i % 2 == 0 else range(2, -1, -1)):
            q = sub.copy()
            if i % 2 == 1:
                q[:, 1] = S - 1 - q[:, 1]
            if j % 2 == 1:
                q[:, 0] = S - 1 - q[:, 0]
            out.append(q + np.array([i * S, j * S]))
    return np.vstack(out)


def zorder(order):
    n = 2 ** order; pts = []
    for d in range(n * n):
        x = y = 0
        for b in range(order):
            x |= ((d >> (2 * b)) & 1) << b; y |= ((d >> (2 * b + 1)) & 1) << b
        pts.append((x, y))
    P = np.array(pts, float); return 2 * P / (n - 1) - 1


def raster(rows, cross=False):
    ys = np.linspace(-1, 1, rows); V = []
    for k, y in enumerate(ys):
        V += [(-1, y), (1, y)] if k % 2 == 0 else [(1, y), (-1, y)]
    V = np.array(V, float)
    return np.vstack([V, V[::-1][:, ::-1]]) if cross else V


def ease(f, kind):
    f = np.clip(f, 0.0, 1.0)
    return {"step": (f > 0.0).astype(float), "ramp": f, "scurve": f * f * (3 - 2 * f),
            "quintic": 10 * f ** 3 - 15 * f ** 4 + 6 * f ** 5,
            "minsnap": 35 * f ** 4 - 84 * f ** 5 + 70 * f ** 6 - 20 * f ** 7,
            "sinvel": 0.5 - 0.5 * np.cos(math.pi * f),
            "trapvel": np.where(f < 0.25, 2 * f * f / 0.75, np.where(f > 0.75, 1 - 2 * (1 - f) ** 2 / 0.75,
                                                                       (f - 0.125) / 0.75))}[kind]


def knots_interp(K, s, kind, ctrl=None):
    """Waypoints K (k, 3) at s = 0, 1, 2, ...; hold at the last one."""
    s = np.clip(s, 0.0, len(K) - 1 - 1e-9); i = np.floor(s).astype(int); f = (s - i)[:, None]
    a, b = K[i], K[i + 1]
    if kind == "bspline":                      # uniform cubic B-spline (approximating) with clamped ends
        Kp = np.vstack([K[:1], K[:1], K, K[-1:], K[-1:]]); j = i + 1
        P0, P1, P2, P3 = Kp[j], Kp[j + 1], Kp[j + 2], Kp[j + 3]; u = f
        return ((1 - u) ** 3 * P0 + (3 * u ** 3 - 6 * u ** 2 + 4) * P1 + (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) * P2
                + u ** 3 * P3) / 6
    if kind == "bezier":                       # cubic Bezier per leg, random interior control points
        c1, c2 = ctrl[i, 0], ctrl[i, 1]; u = f
        return (1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * c1 + 3 * (1 - u) * u * u * c2 + u ** 3 * b
    return a + (b - a) * ease(f[:, 0], kind)[:, None]


# ═════════════════════════════════════════════ families: f(s, P) -> (n, 3), unit size; P = per-segment params
def _rand_knots(rng, k, d3=True, heavy=False):
    if heavy:                                  # Levy flight: Pareto step lengths, random directions
        steps = np.minimum(rng.pareto(1.5, k) * 0.3 + 0.05, 2.0)
        dirs = rng.normal(size=(k, 3)); dirs[:, 2] *= 1.0 if d3 else 0.0
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        K = np.vstack([np.zeros(3), np.cumsum(steps[:, None] * dirs, 0)])
        return K / max(np.abs(K).max(), 1e-9)
    K = rng.uniform(-1, 1, (k + 1, 3)); K[0] = 0
    if not d3:
        K[:, 2] = 0
    return K


def _lorenz(rng, n=4000, dt=0.01):
    x = np.array([1.0, 1.0, 1.0]) + rng.normal(0, 1, 3); out = np.empty((n, 3))
    for _ in range(500):
        x = x + dt * np.array([10 * (x[1] - x[0]), x[0] * (28 - x[2]) - x[1], x[0] * x[1] - 8 / 3 * x[2]])
    for k in range(n):
        x = x + dt * np.array([10 * (x[1] - x[0]), x[0] * (28 - x[2]) - x[1], x[0] * x[1] - 8 / 3 * x[2]])
        out[k] = x
    return (out - np.array([0, 0, 25])) / np.array([20, 25, 20])


def _pursuit(s, P):
    """Pure pursuit of a target on a circle (tracking / interception / rendezvous)."""
    th = TAU * s; tgt = np.column_stack([np.cos(th + P["ph"]), np.sin(th + P["ph"]), np.zeros_like(s)])
    out = np.empty_like(tgt); p = np.zeros(3); ds = np.diff(np.r_[s[0], s])
    for k in range(len(s)):
        p = p + P["k"] * TAU * ds[k] * (tgt[k] - p); out[k] = p
    return out


def make_families():
    F = {}

    def add(name, fn, kind="planar", sampler=lambda rng: {}):
        F[name] = (fn, kind, sampler)

    # closed periodic planar curves
    add("circle", lambda s, P: p3(np.column_stack([np.cos(TAU * s), np.sin(TAU * s)])))
    add("ellipse", lambda s, P: p3(np.column_stack([np.cos(TAU * s), P["e"] * np.sin(TAU * s)])),
        sampler=lambda r: {"e": r.uniform(0.25, 0.9)})
    add("figure8", lambda s, P: p3(np.column_stack([np.sin(TAU * s), 0.5 * np.sin(2 * TAU * s)])))
    add("lemniscate", lambda s, P: p3(np.column_stack([np.cos(TAU * s), np.sin(TAU * s) * np.cos(TAU * s)])
                                      / (1 + np.sin(TAU * s) ** 2)[:, None]))
    add("lissajous", lambda s, P: p3(np.column_stack([np.sin(P["a"] * TAU * s + P["d"]), np.sin(P["b"] * TAU * s)])),
        sampler=lambda r: {"a": int(r.integers(1, 5)), "b": int(r.integers(1, 5)), "d": r.uniform(0, math.pi)})
    add("rose", lambda s, P: p3(np.cos(P["k"] * TAU * s)[:, None]
                                * np.column_stack([np.cos(TAU * s), np.sin(TAU * s)])),
        sampler=lambda r: {"k": float(r.choice([2, 3, 4, 5, 1.5, 2.5]))})
    add("cardioid", lambda s, P: p3(((1 - np.cos(TAU * s)) / 2)[:, None]
                                    * np.column_stack([np.cos(TAU * s), np.sin(TAU * s)])))
    add("astroid", lambda s, P: p3(np.column_stack([np.cos(TAU * s) ** 3, np.sin(TAU * s) ** 3])))

    def cyclo(s, P, epi):
        k, th = P["k"], TAU * s
        if epi:
            x, y = (k + 1) * np.cos(th) - np.cos((k + 1) * th), (k + 1) * np.sin(th) - np.sin((k + 1) * th)
        else:
            x, y = (k - 1) * np.cos(th) + np.cos((k - 1) * th), (k - 1) * np.sin(th) - np.sin((k - 1) * th)
        return p3(np.column_stack([x, y]) / (k + 1))
    add("epicycloid", lambda s, P: cyclo(s, P, True), sampler=lambda r: {"k": int(r.integers(2, 6))})
    add("hypocycloid", lambda s, P: cyclo(s, P, False), sampler=lambda r: {"k": int(r.integers(3, 7))})
    add("trochoid", lambda s, P: p3(np.column_stack([0.3 * s - P["d"] * np.sin(TAU * s) / TAU * 2,
                                                     1 - P["d"] * np.cos(TAU * s)]) * 0.5),
        sampler=lambda r: {"d": float(r.choice([1.0, r.uniform(0.3, 0.9), r.uniform(1.1, 2.0)]))})   # cycloid at d=1
    add("contour", lambda s, P: p3((1 + sum(P["a"][k] * np.sin((k + 2) * TAU * s + P["p"][k]) for k in range(3)))[:, None]
                                   * np.column_stack([np.cos(TAU * s), np.sin(TAU * s)]) / 1.6),
        sampler=lambda r: {"a": r.uniform(0, 0.2, 3), "p": r.uniform(0, TAU, 3)})
    add("concentric", lambda s, P: p3((1 + np.floor(s % P["n"]))[:, None] / P["n"]
                                      * np.column_stack([np.cos(TAU * s), np.sin(TAU * s)])),
        sampler=lambda r: {"n": int(r.integers(2, 5))})
    # spirals
    add("spiral_archimedean", lambda s, P: p3(tri(s / P["n"])[:, None] * np.column_stack([np.cos(TAU * s), np.sin(TAU * s)])),
        sampler=lambda r: {"n": int(r.integers(2, 5))})
    add("spiral_log", lambda s, P: p3(((np.exp(P["b"] * tri(s / P["n"])) - 1) / (np.exp(P["b"]) - 1))[:, None]
                                      * np.column_stack([np.cos(TAU * s), np.sin(TAU * s)])),
        sampler=lambda r: {"n": int(r.integers(2, 5)), "b": r.uniform(1.0, 3.0)})
    add("spiral_fermat", lambda s, P: p3(np.sqrt(tri(s / P["n"]))[:, None] * np.column_stack([np.cos(TAU * s), np.sin(TAU * s)])),
        sampler=lambda r: {"n": int(r.integers(2, 5))})
    add("spiral_sawtooth", lambda s, P: p3(((s / P["n"]) % 1.0)[:, None] * np.column_stack([np.cos(TAU * s), np.sin(TAU * s)])),
        sampler=lambda r: {"n": int(r.integers(2, 4))})
    # arcs and letter / turn shapes (out and back along the polyline / arc)
    def arc(s, P):
        th = P["a0"] + P["span"] * tri(s); return p3(np.column_stack([np.cos(th), np.sin(th)]))
    add("arc", arc, sampler=lambda r: {"a0": r.uniform(0, TAU), "span": float(r.choice([math.pi / 2, math.pi, r.uniform(0.3, 1.8 * math.pi)]))})
    add("semi_ellipse", lambda s, P: p3(np.column_stack([np.cos(math.pi * tri(s)), P["e"] * np.sin(math.pi * tri(s))])),
        sampler=lambda r: {"e": r.uniform(0.25, 0.9)})
    add("compound_arc", lambda s, P: poly(np.vstack([np.column_stack([np.cos(t) - 1, np.sin(t)]) for t in [np.linspace(0, math.pi, 12)]]
                                                    + [np.column_stack([-3 + np.cos(math.pi - t), -np.sin(math.pi - t)])
                                                       for t in [np.linspace(0, math.pi, 12)]]) / 2.5, s, "back"))
    LETTERS = {"U": [(-1, 1), (-1, -0.4), (-0.6, -1), (0.6, -1), (1, -0.4), (1, 1)],
               "V": [(-1, 1), (0, -1), (1, 1)], "W": [(-1, 1), (-0.5, -1), (0, 0.4), (0.5, -1), (1, 1)],
               "M": [(-1, -1), (-0.5, 1), (0, -0.4), (0.5, 1), (1, -1)],
               "C": [(1, 0.8), (0, 1), (-0.9, 0.5), (-0.9, -0.5), (0, -1), (1, -0.8)],
               "S": [(1, 0.8), (0, 1), (-1, 0.5), (0, 0), (1, -0.5), (0, -1), (-1, -0.8)],
               "Z": [(-1, 1), (1, 1), (-1, -1), (1, -1)], "L": [(-1, 1), (-1, -1), (1, -1)],
               "hairpin": [(-1, 0.25), (0.7, 0.25), (1, 0), (0.7, -0.25), (-1, -0.25)],
               "uturn": [(-1, 0.6), (0.4, 0.6), (1, 0), (0.4, -0.6), (-1, -0.6)]}
    add("letter", lambda s, P: p3(poly(LETTERS[P["l"]], s, "back")), sampler=lambda r: {"l": str(r.choice(list(LETTERS)))})
    # polygons (closed)
    def polygon(r):
        k = str(r.choice(["tri", "square", "rect", "pent", "hex", "oct", "star", "cross", "diamond", "trapezoid", "parallelogram"]))
        V = {"tri": ngon(3), "square": ngon(4, rot=math.pi / 4), "rect": np.array([(-1, -.5), (1, -.5), (1, .5), (-1, .5)]),
             "pent": ngon(5), "hex": ngon(6), "oct": ngon(8), "star": ngon(5, r2=0.4),
             "cross": np.array([(-.3, 1), (.3, 1), (.3, .3), (1, .3), (1, -.3), (.3, -.3), (.3, -1), (-.3, -1), (-.3, -.3),
                                (-1, -.3), (-1, .3), (-.3, .3)]),
             "diamond": np.array([(0, 1), (.6, 0), (0, -1), (-.6, 0)]),
             "trapezoid": np.array([(-1, -.6), (1, -.6), (.5, .6), (-.5, .6)]),
             "parallelogram": np.array([(-1, -.5), (.6, -.5), (1, .5), (-.6, .5)])}[k]
        return {"V": V}
    add("polygon", lambda s, P: p3(poly(P["V"], s, "closed")), sampler=polygon)
    # waves along a line (open, drifting: one cycle = one wavelength)
    def wave(s, P):
        x = P["lam"] * s; k = P["k"]
        y = {"sin": np.sin(TAU * s), "cos": np.cos(TAU * s) - 1, "saw": 2 * (s % 1) - 1, "tri": 2 * tri(s) - 1,
             "square": np.sign(np.sin(TAU * s)), "wavy": np.sin(TAU * s) + 0.4 * np.sin(3.3 * TAU * s),
             "meander": np.sin(TAU * s) * (0.5 + 0.5 * np.sin(0.21 * TAU * s))}[k]
        return p3(np.column_stack([x, y])) * 0.5
    add("wave", wave, sampler=lambda r: {"lam": r.uniform(0.3, 1.5),
                                         "k": str(r.choice(["sin", "cos", "saw", "tri", "square", "wavy", "meander"]))})
    add("parabola", lambda s, P: p3(np.column_stack([2 * tri(s) - 1, (2 * tri(s) - 1) ** 2 - 0.5])))
    add("hyperbola", lambda s, P: p3(np.column_stack([np.cosh(1.3 * (2 * tri(s) - 1)) - 1.5, np.sinh(1.3 * (2 * tri(s) - 1))]) / 1.7))
    # scans / coverage (polyline through the cells, out and back)
    def scan(r):
        k = str(r.choice(["raster", "crosshatch", "hilbert", "peano", "zorder", "grid", "radial"]))
        V = {"raster": raster(int(r.integers(3, 7))), "crosshatch": raster(int(r.integers(3, 6)), cross=True),
             "hilbert": hilbert(int(r.integers(2, 4))), "peano": peano(int(r.integers(1, 3))) / 4 - 1, "zorder": zorder(int(r.integers(2, 4))),
             "grid": np.vstack([raster(4), raster(4)[:, ::-1]]),
             "radial": np.vstack([[(0, 0), (math.cos(a), math.sin(a))] for a in np.linspace(0, TAU, int(r.integers(4, 9)), endpoint=False)] + [[(0, 0)]])}[k]
        V = np.asarray(V, float); V = 2 * (V - V.min(0)) / np.maximum(np.ptp(V, 0), 1e-9) - 1
        return {"V": V}
    add("scan", lambda s, P: p3(poly(P["V"], s / max(1.0, len(P["V"]) / 6), "back")), sampler=scan)
    # 3-D families (kind "3d": random yaw only, z stays vertical)
    add("helix", lambda s, P: p3(np.column_stack([np.cos(TAU * s), np.sin(TAU * s)]), P["h"] * (2 * tri(s / P["n"]) - 1)),
        "3d", lambda r: {"h": r.uniform(0.3, 1.0), "n": int(r.integers(2, 5))})
    add("conical", lambda s, P: p3(tri(s / P["n"])[:, None] * np.column_stack([np.cos(TAU * s), np.sin(TAU * s)]),
                                   P["h"] * tri(s / P["n"])), "3d", lambda r: {"h": r.uniform(0.3, 1.0), "n": int(r.integers(2, 5))})
    add("spherical", lambda s, P: (lambda ph, th: p3(np.column_stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th)]),
                                                     np.cos(ph)))(math.pi * (P["top"] + (1 - P["top"]) * tri(s / P["n"])) if False else
                                                                  math.pi * P["cap"] * tri(s / P["n"]), TAU * s),
        "3d", lambda r: {"n": int(r.integers(3, 7)), "cap": float(r.choice([0.5, 1.0])), "top": 0})   # cap 0.5 = hemisphere
    add("lissajous3d", lambda s, P: np.column_stack([np.sin(P["a"] * TAU * s + P["d"]), np.sin(P["b"] * TAU * s),
                                                     0.6 * np.sin(P["c"] * TAU * s + P["e"])]),
        "3d", lambda r: {"a": int(r.integers(1, 4)), "b": int(r.integers(1, 4)), "c": int(r.integers(1, 4)),
                         "d": r.uniform(0, math.pi), "e": r.uniform(0, math.pi)})
    add("figure8_3d", lambda s, P: np.column_stack([np.sin(TAU * s), 0.5 * np.sin(2 * TAU * s), P["h"] * np.sin(TAU * s + P["p"])]),
        "3d", lambda r: {"h": r.uniform(0.2, 0.8), "p": r.uniform(0, TAU)})
    add("sinusoid3d", lambda s, P: np.column_stack([np.sin(TAU * s), np.sin(P["b"] * TAU * s + 1), 0.5 * np.sin(P["c"] * TAU * s + 2)]),
        "3d", lambda r: {"b": r.uniform(0.5, 3), "c": r.uniform(0.5, 3)})
    CUBE = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1),
                     (1, 0, 1), (0, 0, 1), (0, 1, 1), (1, 1, 1), (0, 1, 1), (0, 1, 0)], float) * 2 - 1
    TETRA = np.array([(1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1), (1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)], float)
    OCTA = np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (1, 0, 0), (0, 0, 1), (-1, 0, 0), (0, 0, -1), (1, 0, 0),
                     (0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1), (0, 1, 0)], float)
    def poly3(r):
        k = str(r.choice(["cube", "cuboid", "tetra", "octa", "lattice", "zigzag3d"]))
        V = {"cube": CUBE, "cuboid": CUBE * np.array([1, 0.5, 0.35]), "tetra": TETRA, "octa": OCTA,
             "lattice": np.vstack([p3(raster(3), np.full(6, z)) for z in (-1, 0, 1)]),
             "zigzag3d": np.column_stack([np.linspace(-1, 1, 9), np.tile([-1, 1], 5)[:9], np.tile([-1, -1, 1, 1], 3)[:9]])}[k]
        return {"V": np.asarray(V, float) * np.array([1, 1, 0.6])}
    add("polyhedral", lambda s, P: poly(P["V"], s / max(1.0, len(P["V"]) / 6), "back"), "3d", poly3)
    add("surface_follow", lambda s, P: (lambda xy: p3(xy, 0.3 * np.sin(P["a"] * xy[:, 0]) * np.cos(P["b"] * xy[:, 1])))(
        poly(raster(int(P["n"])), s / 2, "back")), "3d", lambda r: {"a": r.uniform(1, 4), "b": r.uniform(1, 4), "n": r.integers(3, 6)})
    add("corridor", lambda s, P: knots_interp(P["K"], s * 2, "bspline"), "3d",
        lambda r: {"K": np.column_stack([np.linspace(0, 1, 8), r.uniform(-0.12, 0.12, 8), r.uniform(-0.1, 0.1, 8)])})
    add("lorenz", lambda s, P: P["L"][np.clip((s * 150).astype(int), 0, len(P["L"]) - 1)] - P["L"][0], "3d",
        lambda r: {"L": _lorenz(r)})
    add("pursuit", _pursuit, "3d", lambda r: {"ph": r.uniform(0, TAU), "k": r.uniform(0.4, 2.0)})
    # waypoints / polynomials / splines (3-D, s = waypoint index)
    def wp_sampler(kind, heavy=False):
        def f(r):
            K = _rand_knots(r, int(r.integers(3, 8)), d3=r.random() < 0.6, heavy=heavy)
            return {"K": K, "kind": kind, "C": K[:-1, None, :] + r.uniform(-0.6, 0.6, (len(K) - 1, 2, 3))}
        return f
    for kind in ("ramp", "quintic", "minsnap", "bspline", "bezier", "scurve"):
        add("waypoints_" + kind, lambda s, P: knots_interp(P["K"], s * 2, P["kind"], P["C"]), "3d", wp_sampler(kind))
    add("levy", lambda s, P: knots_interp(P["K"], s * 3, "quintic"), "3d", wp_sampler("quintic", heavy=True))
    add("polynomial", lambda s, P: (lambda u: np.column_stack([np.polyval(P["c"][k], u) for k in range(3)]))(np.clip(s, 0, 1) * 2 - 1)
        - np.array([np.polyval(P["c"][k], -1.0) for k in range(3)]), "3d",
        lambda r: {"c": r.uniform(-0.5, 0.5, (3, int(r.integers(4, 7))))})
    # stochastic
    add("brownian", lambda s, P: knots_interp(P["K"], s * 8, "bspline"), "3d",
        lambda r: {"K": np.cumsum(np.vstack([np.zeros(3), r.normal(0, 0.25, (120, 3))]), 0)})
    add("fractal", lambda s, P: np.column_stack([sum(0.6 ** n * np.sin(2.1 ** n * TAU * s + P["p"][k, n]) for n in range(6))
                                                 for k in range(3)]) * np.array([1, 1, 0.5]), "3d",
        lambda r: {"p": r.uniform(0, TAU, (3, 6))})
    add("multisine", lambda s, P: np.column_stack([sum(P["a"][k, n] * np.sin(P["f"][k, n] * TAU * s + P["p"][k, n]) for n in range(3))
                                                   for k in range(3)]), "3d",
        lambda r: {"a": r.uniform(0, 1 / 3, (3, 3)), "f": r.uniform(0.3, 2.0, (3, 3)), "p": r.uniform(0, TAU, (3, 3))})
    # point-to-point manoeuvres and profiles (s in 0..1 = the move, then hold)
    def p2p_sampler(r):
        d = r.normal(size=3); cls = str(r.choice(["any", "horizontal", "vertical", "diagonal"]))
        if cls == "horizontal":
            d[2] = 0
        elif cls == "vertical":
            d[:2] = 0; d[2] = float(r.choice([-1, 1]))     # ascending / descending / takeoff / landing
        elif cls == "diagonal":
            d = np.array([r.choice([-1, 1]), r.choice([-1, 1]), r.choice([-1, 0, 1])], float)
        return {"d": d / max(np.linalg.norm(d), 1e-9),
                "kind": str(r.choice(["step", "ramp", "scurve", "quintic", "minsnap", "sinvel", "trapvel"])),
                "back": bool(r.random() < 0.5)}
    add("point_to_point", lambda s, P: ease(tri(np.clip(s, 0, 1)) if P["back"] else s, P["kind"])[:, None] * P["d"], "3d", p2p_sampler)
    add("hover", lambda s, P: P["j"] * np.column_stack([np.sin(TAU * 3.1 * s), np.sin(TAU * 2.3 * s + 1), np.sin(TAU * 1.7 * s)]),
        "3d", lambda r: {"j": r.uniform(0.0, 0.03)})
    PICK = np.array([(0, 0, 0), (1, 0, 0), (1, 0, -0.5), (1, 0, -0.5), (1, 0, 0), (0, 1, 0), (0, 1, -0.5), (0, 1, -0.5), (0, 1, 0),
                     (0, 0, 0)], float)
    add("pick_and_place", lambda s, P: knots_interp(P["K"], s * (len(P["K"]) - 1), "quintic"), "3d",
        lambda r: {"K": PICK * np.array([1, r.uniform(-1, 1), r.uniform(0.3, 1)])})
    add("approach_retreat", lambda s, P: knots_interp(P["K"], s * 4, "quintic"), "3d",
        lambda r: (lambda d: {"K": np.array([0 * d, 0.9 * d, d, d, 0 * d])})(r.normal(size=3) / 1.7))
    add("docking", lambda s, P: (1 - np.exp(-4 * np.clip(s, 0, 1) * 2))[:, None] * P["d"], "3d",
        lambda r: {"d": r.normal(size=3) / 1.7})
    return F


FAMILIES = make_families()
PLANES = ("horizontal", "vertical", "tilted")
PROFILES = ("constant", "trapezoidal", "sinusoidal", "scurve")
OPEN = {"point_to_point", "pick_and_place", "approach_retreat", "docking", "polynomial", "trochoid", "wave", "corridor"}


def _rot(rng, kind):
    yaw = rng.uniform(0, TAU); cz, sz = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    if kind == "3d":
        return Rz, "3d"
    plane = str(rng.choice(PLANES, p=[0.5, 0.25, 0.25]))
    tilt = {"horizontal": 0.0, "vertical": math.pi / 2, "tilted": rng.uniform(0.2, 1.2)}[plane]
    ct, st = math.cos(tilt), math.sin(tilt)
    return Rz @ np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]]), plane


def _phase(tau, rate, prof, dur):
    """Cycles done at segment time tau, for the velocity profile (mean rate = rate)."""
    f = tau / dur
    if prof == "constant":
        return rate * tau
    if prof == "trapezoidal":
        return rate * dur * ease(f, "trapvel")
    if prof == "scurve":
        return rate * dur * ease(f, "scurve")
    return rate * (tau - 0.7 * dur / (TAU * 2) * (np.cos(TAU * 2 * f) - 1))          # sinusoidal velocity


def sample_pos_segments(rng, T_s):
    segs, t = [], 0.0
    while t < T_s:
        d = min(rng.uniform(*SEG_DUR), T_s - t + 1e-6)
        name = str(rng.choice(list(FAMILIES))); fn, kind, sampler = FAMILIES[name]
        R, plane = _rot(rng, kind)
        rate = _lu(rng, *BASE_RATE) * _lu(rng, *SPEED)
        if name in OPEN:
            rate = 1.0 / (d * rng.uniform(0.25, 0.9))           # the move takes 25-90 % of the segment
        segs.append(dict(name=name, t0=t, dur=d, P=sampler(rng), R=R, plane=plane, size=_lu(rng, *SIZE), rate=rate,
                         prof=str(rng.choice(PROFILES)), s0=0.0 if name in OPEN else float(rng.uniform(0, 1))))
        t += d
    return segs


def raw_pos(segs, t, start):
    out = np.empty((len(t), 3)); p = start.copy()
    for sg in segs:
        m = (t >= sg["t0"]) & (t < sg["t0"] + sg["dur"])
        if not m.any():
            continue
        fn = FAMILIES[sg["name"]][0]
        s = sg["s0"] + _phase(t[m] - sg["t0"], sg["rate"], sg["prof"], sg["dur"])
        loc = p3(fn(s, sg["P"])); loc0 = p3(fn(np.array([sg["s0"]]), sg["P"]))[0]
        out[m] = p + sg["size"] * (loc - loc0) @ sg["R"].T
        p = out[m][-1].copy()
    return out


def soft_bound(P, start):
    P = P.copy()
    P[:, 2] = Z_C + Z_H * np.tanh((P[:, 2] - Z_C) / Z_H)
    d = P[:, :2] - start[:2]; r = np.linalg.norm(d, axis=1, keepdims=True)
    P[:, :2] = start[:2] + d * (XY_R * np.tanh(r / XY_R) / np.maximum(r, 1e-9))
    return P


def prefilter(U, wn, dt):
    """4th-order critically damped (2 cascaded 2nd-order stages), exact ZOH per stage. U (B, T, C), wn (B,)."""
    B, T, C = U.shape
    w = wn[:, None]; e = np.exp(-w * dt)
    f11, f12, f21, f22 = e * (1 + w * dt), e * dt, -w * w * dt * e, e * (1 - w * dt)
    g1, g2 = 1 - e * (1 + w * dt), w * w * dt * e
    x1 = U[:, 0].copy(); v1 = np.zeros((B, C)); x2 = U[:, 0].copy(); v2 = np.zeros((B, C))
    P = np.empty_like(U); V = np.empty_like(U); A = np.empty_like(U)
    for k in range(T):
        P[:, k], V[:, k], A[:, k] = x2, v2, w * w * (x1 - x2) - 2 * w * v2
        u = U[:, k]
        x1n = f11 * x1 + f12 * v1 + g1 * u; v1n = f21 * x1 + f22 * v1 + g2 * u
        x2n = f11 * x2 + f12 * v2 + g1 * x1; v2n = f21 * x2 + f22 * v2 + g2 * x1
        x1, v1, x2, v2 = x1n, v1n, x2n, v2n
    return P, V, A


# ═════════════════════════════════════════════ arm (normalised joint units in [-1, 1])
ARM_FAMILIES = ("multisine", "sine", "chirp", "triangle", "square", "steps", "minjerk", "randomwalk", "reach", "lissajous")
# (no 'hold': the arm swings in every episode)


def sample_arm_segments(rng, T_s):
    segs, t = [], 0.0
    while t < T_s:
        d = min(rng.uniform(*SEG_DUR), T_s - t + 1e-6)
        segs.append(dict(name=str(rng.choice(ARM_FAMILIES)), t0=t, dur=d, rate=_lu(rng, *ARM_RATE) * _lu(rng, *SPEED),
                         amp=rng.uniform(0.3, 1.0, 2), c=rng.uniform(-1, 1, 2), ph=rng.uniform(0, TAU, (2, 3)),
                         f=rng.uniform(0.4, 2.0, (2, 3)), K=rng.uniform(-1, 1, (12, 2)), W=rng.normal(0, 1, (200, 2))))
        t += d
    return segs


def raw_arm(segs, t):
    out = np.zeros((len(t), 2))
    for sg in segs:
        m = (t >= sg["t0"]) & (t < sg["t0"] + sg["dur"])
        if not m.any():
            continue
        s = sg["rate"] * (t[m] - sg["t0"]); n = sg["name"]; c, a = sg["c"], sg["amp"]
        if n == "multisine":
            y = np.column_stack([sum(np.sin(sg["f"][j, k] * TAU * s + sg["ph"][j, k]) for k in range(3)) / 3 for j in range(2)])
        elif n == "sine":
            y = np.column_stack([np.sin(TAU * s + sg["ph"][j, 0]) for j in range(2)])
        elif n == "chirp":
            y = np.column_stack([np.sin(TAU * s * (1 + s / max(s[-1], 1e-9) * 2) + sg["ph"][j, 0]) for j in range(2)])
        elif n == "triangle":
            y = np.column_stack([2 * tri(s + sg["ph"][j, 0] / TAU) - 1 for j in range(2)])
        elif n == "square":
            y = np.column_stack([np.sign(np.sin(TAU * s + sg["ph"][j, 0])) for j in range(2)])
        elif n == "steps":
            y = sg["K"][np.clip(s.astype(int), 0, 11)]
        elif n == "minjerk":
            y = knots_interp(p3(sg["K"]), np.clip(s, 0, 10.99), "quintic")[:, :2]
        elif n == "hold":
            y = np.zeros((m.sum(), 2)); a = np.zeros(2)
        elif n == "randomwalk":
            y = knots_interp(p3(np.cumsum(sg["W"], 0) * 0.3), np.clip(s * 4, 0, 198.99), "bspline")[:, :2]
            y = np.tanh(y)
        elif n == "reach":
            y = (ease(tri(np.clip(s, 0, 1)), "quintic")[:, None] * sg["K"][0])
        else:   # lissajous of the two joints
            y = np.column_stack([np.sin(TAU * s), np.sin(2 * TAU * s + sg["ph"][0, 0])])
        out[m] = np.clip(c * (1 - a) + a * y, -1, 1)
    return out


# ═════════════════════════════════════════════ the generator
def _fit_limits(rng, B, t, dt, kind):
    """Sample, generate, filter; slow + shrink the segments that break a limit; regenerate. Returns P, V, A, segs."""
    T_s = float(t[-1]) + dt
    if kind == "pos":
        starts = np.column_stack([np.zeros(B), np.zeros(B), rng.uniform(0.9, 2.2, B)])
        segs = [sample_pos_segments(rng, T_s) for _ in range(B)]
        wn = np.exp(rng.uniform(math.log(POS_WN[0]), math.log(POS_WN[1]), B))
        gen = lambda b: soft_bound(raw_pos(segs[b], t, starts[b]), starts[b])
    else:
        segs = [sample_arm_segments(rng, T_s) for _ in range(B)]
        wn = np.exp(rng.uniform(math.log(ARM_WN[0]), math.log(ARM_WN[1]), B))
        gen = lambda b: raw_arm(segs[b], t)
    RAW = np.stack([gen(b) for b in range(B)])
    wn_k = np.ones(B)
    for it in range(10):
        P, V, A = prefilter(RAW, wn, dt)
        bad = []
        for b in range(B):
            for sg in segs[b]:
                m = (t >= sg["t0"]) & (t < sg["t0"] + sg["dur"] + 1.0)        # +1 s: the filter's tail
                if not m.any():
                    continue
                if kind == "pos":
                    r = max(np.linalg.norm(V[b, m], axis=1).max() / V_MAX, np.linalg.norm(A[b, m, :2], axis=1).max() / A_XY_MAX,
                            np.abs(A[b, m, 2]).max() / A_Z_MAX)
                else:
                    r = max((np.abs(V[b, m]) * ARM_H).max() / ARM_DQ_MAX, (np.abs(A[b, m]) * ARM_H).max() / ARM_DDQ_MAX)
                if r > 1.0:
                    k = max(1.0 / r, 0.3)
                    sg["rate"] *= math.sqrt(k)
                    if kind == "pos":
                        sg["size"] *= math.sqrt(k)
                    else:                       # arm: keep the swing, smooth it more (steps are limited by wn^2)
                        wn_k[b] = min(wn_k[b], math.sqrt(k))
                    bad.append(b)
        if kind == "arm":
            wn = np.maximum(wn * wn_k, 1.0); wn_k[:] = 1.0
        if not bad:
            break
        for b in sorted(set(bad)):
            RAW[b] = gen(b)
    # anything still over: shrink the whole episode about its start (bounds kept: the start is inside them)
    P, V, A = prefilter(RAW, wn, dt)
    for b in range(B):
        if kind == "pos":
            r = max(np.linalg.norm(V[b], axis=1).max() / V_MAX, np.linalg.norm(A[b, :, :2], axis=1).max() / A_XY_MAX,
                    np.abs(A[b, :, 2]).max() / A_Z_MAX)
        else:
            r = max((np.abs(V[b]) * ARM_H).max() / ARM_DQ_MAX, (np.abs(A[b]) * ARM_H).max() / ARM_DDQ_MAX)
        if r > 1.0:
            P[b] = P[b, :1] + (P[b] - P[b, :1]) / r; V[b] /= r; A[b] /= r
    return P, V, A, segs


def library_refs(B: int, t: torch.Tensor, g: torch.Generator, return_segments=False):
    seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=g))
    rng = np.random.default_rng(seed)
    tt = t.numpy().astype(np.float64); dt = float(tt[1] - tt[0])
    P, V, A, psegs = _fit_limits(rng, B, tt, dt, "pos")
    Q, DQ, DDQ, asegs = _fit_limits(rng, B, tt, dt, "arm")
    Q = ARM_C + ARM_H * Q; DQ = ARM_H * DQ; DDQ = ARM_H * DDQ
    to = lambda X: torch.as_tensor(np.ascontiguousarray(X.transpose(0, 2, 1)), dtype=D64)
    out = (to(P), to(V), to(A), to(Q), to(DQ), to(DDQ))
    return (out, psegs, asegs) if return_segments else out


# ═════════════════════════════════════════════ what the requested names map to
CATALOG = {
    "circle": "circle, concentric, circular scan, circular translation, inspection orbit",
    "ellipse": "elliptical", "semi_ellipse": "semi-elliptical",
    "arc": "circular arc, semicircle, quarter circle, C-shaped (3/4 arc)", "compound_arc": "compound arc, S-curve path",
    "figure8": "figure-eight", "lemniscate": "lemniscate", "lissajous": "Lissajous", "rose": "rose curve",
    "cardioid": "cardioid", "astroid": "astroid", "epicycloid": "epicycloid", "hypocycloid": "hypocycloid",
    "trochoid": "cycloidal (d=1), trochoidal (prolate / curtate)", "contour": "contour / boundary / perimeter following",
    "concentric": "concentric circles", "spiral_archimedean": "Archimedean spiral, spiral-in/out, spiral scan",
    "spiral_log": "logarithmic spiral", "spiral_fermat": "Fermat spiral", "spiral_sawtooth": "sawtooth spiral",
    "letter": "U, V, W, M, C, S, Z, L shapes, U-turn, hairpin turn",
    "polygon": "triangle, square, rectangle, pentagon, hexagon, octagon, star, cross/plus, diamond/rhombus, trapezoid, "
               "parallelogram, polygonal, perimeter",
    "wave": "sinusoidal, cosinusoidal, sawtooth, triangular wave, square wave, zigzag, serpentine, wavy, undulating, meandering",
    "parabola": "parabolic", "hyperbola": "hyperbolic",
    "scan": "raster, boustrophedon, lawn-mower, serpentine scan, crosshatch, grid, Hilbert, Peano, Z-order, space-filling, "
            "coverage, search, exploration, radial scan",
    "helix": "helical, cylindrical, 3D helix, 3D spiral", "conical": "conical",
    "spherical": "spherical, semispherical", "lissajous3d": "3D Lissajous", "figure8_3d": "3D figure-eight",
    "sinusoid3d": "3D sinusoidal", "polyhedral": "cube edge, cuboid edge, tetrahedral, octahedral, polyhedral, 3D lattice, "
                                                 "3D grid, 3D zigzag",
    "surface_follow": "surface following, plane following", "corridor": "corridor following, narrow passage, "
                                                                        "obstacle-avoidance-like / collision-free spline",
    "lorenz": "chaotic", "pursuit": "tracking, pursuit, interception, rendezvous, object following",
    "waypoints_*": "waypoint, multi-waypoint, piecewise linear, minimum-jerk / quintic, minimum-snap, B-spline, Bezier / "
                   "cubic Bezier, S-curve, 3D waypoint / spline / Bezier, piecewise polynomial",
    "levy": "Levy flight", "polynomial": "polynomial, 3D polynomial", "brownian": "Brownian motion, random, stochastic",
    "fractal": "fractal", "multisine": "pseudorandom, the original multisine",
    "point_to_point": "straight line, diagonal, oblique, vertical, horizontal, ascending, descending, takeoff, landing, "
                      "point-to-point, hover-to-point, step, ramp, S-curve, trapezoidal velocity, sinusoidal velocity, "
                      "radial, approach / retreat (with return)",
    "hover": "hover, static, quasi-static, UAV-base stabilisation, and with any arm family: hover-and-manipulate / reach / "
             "grasp / release, pre-grasp, gripper approach / retraction",
    "pick_and_place": "pick-and-place, payload transfer (the path; see UNSUPPORTED for the mass change)",
    "approach_retreat": "approach, retreat, docking-like", "docking": "docking (exponential approach)",
    "(every segment)": "speed profile constant / trapezoidal / sinusoidal / S-curve; horizontal, vertical or tilted plane "
                       "(inclined plane); chaining = compound, periodic + aperiodic, repetitive + non-repetitive, continuous",
    "(arm)": "joint-space, manipulator-joint, wrist (2 joints), moving-base manipulation (any drone family + arm family): "
             "multisine, sine, chirp, triangle, square, steps, min-jerk, hold, random walk, reach, joint Lissajous",
}
UNSUPPORTED = {
    "yaw / roll / pitch / orientation / 6-DOF / 7-DOF / screw / pure rotation trajectories":
        "the collector's reference has no yaw channel and roll/pitch follow from the acceleration (yaw stays 0)",
    "contact, surface-contact, sliding, rolling, pushing, pulling, insertion, extraction, assembly, tool use":
        "the simulation has no objects or ground to touch",
    "force-, impedance-, admittance-controlled, hybrid position-force": "need contact (above) and a force controller",
    "payload-swing-compensated": "the payload is a rigid point mass at the gripper: it cannot swing",
    "pick-and-place mass change mid-episode": "collect() keeps the payload constant per episode (the path is included)",
    "MPC, receding horizon, RL, imitation, demonstration, learned, adaptive, reactive, feedback-corrected":
        "need those planners / policies / demonstrations; their resulting paths are covered by the families above",
    "multi-agent, synchronized, asynchronous": "one drone per environment, no interaction",
    "time-optimal, energy-optimal": "need an optimiser; covered approximately by the limit-saturating fast segments",
}
