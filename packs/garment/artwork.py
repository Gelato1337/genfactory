"""Printed artwork generated in pattern coordinates, so it lands on the right
piece at true size and runs unbroken across the side seams.

The body artwork lives on one strip that wraps the torso: u = 0 at the wearer's
right side seam, front from u = 0..2hw, back from 2hw..4hw. Sleeves have their
own sheet. Everything is a mask (0 = cloth, 1 = ink) sampled in cm.
"""
from __future__ import annotations

import numpy as np

PPC = 14  # raster pixels per cm


class Art:
    def __init__(self, hw, ink, base):
        self.hw, self.ink, self.base = hw, ink, base
        self.sheets = {}                     # name -> (image, x0, y0)

    def add(self, name, img, x0, y0):
        self.sheets[name] = (np.asarray(img, float), x0, y0)

    def _sample(self, name, x, y, wrap=None):
        if name not in self.sheets:
            return np.zeros(np.shape(x))
        img, x0, y0 = self.sheets[name]
        c = np.round((np.asarray(x) - x0) * PPC).astype(int)
        r = np.round((np.asarray(y) - y0) * PPC).astype(int)
        if wrap:
            c = np.mod(c, int(round(wrap * PPC)))
        ok = (c >= 0) & (c < img.shape[1]) & (r >= 0) & (r < img.shape[0])
        out = np.zeros(np.shape(x))
        out[ok] = img[r[ok], c[ok]]
        return out

    def mask(self, piece, x, y):
        """Ink coverage at pattern coordinates of `piece` (outside view)."""
        x = np.asarray(x, float)
        if piece == "front":
            return self._sample("body", x + self.hw, y, wrap=4 * self.hw)
        if piece == "back":
            return self._sample("body", x + 3 * self.hw, y, wrap=4 * self.hw)
        if piece.startswith("sleeve"):
            return self._sample("sleeve", x, y)
        return np.zeros(np.shape(x))

    def colours(self, piece, x, y):
        from matplotlib.colors import to_rgb
        m = self.mask(piece, x, y)[..., None]
        return np.asarray(to_rgb(self.base)) * (1 - m) + np.asarray(to_rgb(self.ink)) * m


def _grid(w, h, x0=0.0, y0=0.0):
    xs = x0 + (np.arange(int(round(w * PPC))) + 0.5) / PPC
    ys = y0 + (np.arange(int(round(h * PPC))) + 0.5) / PPC
    return np.meshgrid(xs, ys)


def _waves(rng, X, Y, period_x, n, min_len, max_len):
    """Smooth random field from plane waves; periodic in x when period_x is set."""
    f = np.zeros_like(X)
    for _ in range(n):
        lam = rng.uniform(min_len, max_len)
        ang = rng.uniform(0, 2 * np.pi)
        kx, ky = 2 * np.pi / lam * np.cos(ang), 2 * np.pi / lam * np.sin(ang)
        if period_x:
            kx = 2 * np.pi * np.round(kx * period_x / (2 * np.pi)) / period_x
        f += rng.uniform(0.6, 1.0) * np.sin(kx * X + ky * Y + rng.uniform(0, 2 * np.pi))
    return f / np.sqrt(n)


def _contours(rng, X, Y, period_x, spacing):
    """Stripes that follow the level lines of a random field: the op-art fill."""
    g = _waves(rng, X, Y, period_x, 7, 14, 40)
    gy, gx = np.gradient(g, 1 / PPC)
    gain = 1.0 / (spacing * np.median(np.hypot(gx, gy)))
    return (np.sin(2 * np.pi * g * gain) > 0).astype(float)


def contour_patches(hw, length, sleeve_half, sleeve_len, ink="#f1eee6", base="#1d1d20", seed=7, spacing=1.7):
    """Cloud-shaped patches filled with warped contour stripes."""
    rng = np.random.default_rng(seed)
    art = Art(hw, ink, base)
    P = 4 * hw
    X, Y = _grid(P, length + 6, 0, -2)
    blob = 0.95 * _waves(rng, X, Y, P, 6, 16, 45)
    band = 1.25 * np.exp(-((Y - 0.70 * length) / (0.13 * length)) ** 2)            # across the lower chest
    du = np.minimum(np.abs(X - (hw + 0.55 * hw)), P - np.abs(X - (hw + 0.55 * hw)))
    patch = 1.5 * np.exp(-(du / 9.0) ** 2 - ((Y - 0.24 * length) / 7.0) ** 2)      # one on the shoulder
    db = np.minimum(np.abs(X - 3 * hw), P - np.abs(X - 3 * hw))
    back = 1.4 * np.exp(-(db / 13.0) ** 2 - ((Y - 0.30 * length) / 9.0) ** 2)      # one across the back yoke
    art.add("body", ((blob + band + patch + back - 0.95) > 0) * _contours(rng, X, Y, P, spacing), 0, -2)

    Xs, Ys = _grid(2 * sleeve_half + 4, sleeve_len + 6, -sleeve_half - 2, -2)
    blob = 0.95 * _waves(rng, Xs, Ys, None, 6, 14, 40)
    band = 1.3 * np.exp(-((Ys - 0.55 * sleeve_len) / (0.13 * sleeve_len)) ** 2)
    art.add("sleeve", ((blob + band - 0.95) > 0) * _contours(rng, Xs, Ys, None, spacing), -sleeve_half - 2, -2)
    return art


# ---------------- hand-drawn line art ----------------

class _Pen:
    """Collects wobbly strokes in cm and rasterises them to a mask."""
    def __init__(self, w, h, x0, y0, rng):
        self.w, self.h, self.x0, self.y0, self.rng = w, h, x0, y0, rng
        self.lines, self.fills = [], []

    def stroke(self, pts, lw=0.22):
        pts = np.asarray(pts, float)
        pts = pts + self.rng.normal(0, 0.035, pts.shape)        # hand wobble
        self.lines.append((pts, lw))

    def disc(self, cx, cy, r):
        self.fills.append((cx, cy, r))

    def raster(self, wrap=None):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(self.w * PPC / 100, self.h * PPC / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor("black"); fig.patch.set_facecolor("black")
        for shift in ((0, -wrap, wrap) if wrap else (0,)):
            for pts, lw in self.lines:
                ax.plot(pts[:, 0] + shift, pts[:, 1], color="white", lw=lw * PPC * 0.72, solid_capstyle="round")
            for cx, cy, r in self.fills:
                ax.add_patch(plt.Circle((cx + shift, cy), r, color="white"))
        ax.set_xlim(self.x0, self.x0 + self.w); ax.set_ylim(self.y0 + self.h, self.y0); ax.axis("off")
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., 0] / 255.0
        plt.close(fig)
        return img


def _pine(pen, x, base, h, rng):
    lean = rng.uniform(-0.04, 0.04) * h
    t = np.linspace(0, 1, 12)
    pen.stroke(np.c_[x + lean * t, base - h * t], 0.26)
    for lv in np.linspace(0.14, 0.97, max(5, int(h / 1.5))):
        half = (1 - lv) * h * 0.27 + 0.35
        for side in (-1, 1):
            s = np.linspace(0, 1, 7)
            reach = half * rng.uniform(0.75, 1.1)
            pen.stroke(np.c_[x + lean * lv + side * reach * s, base - h * lv + 0.42 * reach * s ** 1.7], 0.18)


def _mushroom(pen, x, base, h, rng):
    lean = rng.uniform(-0.12, 0.12) * h
    t = np.linspace(0, 1, 10)
    pen.stroke(np.c_[x + lean * t ** 2, base - h * t], 0.2)
    w = 0.22 * h + 0.7
    a = np.linspace(np.pi, 2 * np.pi, 16)
    cx, cy = x + lean, base - h
    pen.stroke(np.c_[cx + w * np.cos(a), cy + 0.62 * w * np.sin(a)], 0.22)
    pen.stroke(np.c_[np.linspace(cx - w, cx + w, 8), cy + 0.12 * w * np.sin(np.linspace(0, np.pi, 8))], 0.18)


def _fern(pen, x, base, h, rng):
    for _ in range(rng.integers(3, 6)):
        a = rng.uniform(-0.6, 0.6)
        s = np.linspace(0, 1, 6)
        hh = h * rng.uniform(0.6, 1.0)
        pen.stroke(np.c_[x + hh * np.sin(a) * s ** 1.5, base - hh * np.cos(a) * s], 0.16)


def _eye(pen, cx, cy, w, rays=True):
    x = np.linspace(-w / 2, w / 2, 30)
    lid = 1 - (2 * x / w) ** 2
    for k, lw in ((0.30, 0.26), (-0.21, 0.24)):
        pen.stroke(np.c_[cx + x, cy - k * w * lid], lw)
    pen.stroke(np.c_[cx + x, cy - 0.40 * w * lid ** 0.8], 0.16)                 # crease
    a = np.linspace(0, 2 * np.pi, 40)
    for r, lw in ((0.17, 0.22), (0.11, 0.14)):
        pen.stroke(np.c_[cx + r * w * np.cos(a), cy - 0.03 * w + r * w * np.sin(a)], lw)
    pen.disc(cx, cy - 0.03 * w, 0.06 * w)
    if rays:
        for i, ang in enumerate(np.linspace(0, 2 * np.pi, 22, endpoint=False)):
            r0, r1 = 0.66 * w, (0.98 if i % 2 == 0 else 0.82) * w
            s = np.linspace(0, 1, 8)
            rr = r0 + (r1 - r0) * s
            wob = 0.03 * w * np.sin(3 * np.pi * s) * (1 if i % 2 == 0 else 0)
            pen.stroke(np.c_[cx + rr * np.cos(ang) - wob * np.sin(ang), cy + rr * np.sin(ang) + wob * np.cos(ang)], 0.18)


def forest_and_eye(hw, length, sleeve_half, sleeve_len, ink="#c9622b", base="#1c1b1b", seed=4):
    """A forest-floor frieze growing up from the hem all round the body, a small
    eye on the left chest and a large rayed eye across the upper back."""
    rng = np.random.default_rng(seed)
    art = Art(hw, ink, base)
    P = 4 * hw
    pen = _Pen(P, length + 6, 0, -2, rng)
    base_y = length - 1.2
    u = rng.uniform(0, 3)
    while u < P:
        kind = rng.choice(["pine", "mush", "mush", "fern", "fern"])
        if kind == "pine":
            _pine(pen, u, base_y, rng.uniform(15, 30), rng); u += rng.uniform(5, 8)
        elif kind == "mush":
            for _ in range(rng.integers(1, 4)):
                _mushroom(pen, u, base_y, rng.uniform(4.5, 12), rng); u += rng.uniform(1.4, 2.4)
            u += rng.uniform(2, 4)
        else:
            _fern(pen, u, base_y, rng.uniform(3, 6.5), rng); u += rng.uniform(2.5, 4.5)
    _eye(pen, hw + 9.5, 19.0, 5.2, rays=False)                 # wearer's left chest
    _eye(pen, 3 * hw, 23.0, 15.0, rays=True)                   # centre back
    art.add("body", pen.raster(wrap=P), 0, -2)

    spen = _Pen(2 * sleeve_half + 4, sleeve_len + 6, -sleeve_half - 2, -2, rng)
    for x in np.arange(-sleeve_half + 2, sleeve_half - 1, 3.2):
        _fern(spen, x + rng.uniform(-0.6, 0.6), sleeve_len - 1.0, rng.uniform(2.2, 4.2), rng)
    art.add("sleeve", spen.raster(), -sleeve_half - 2, -2)
    return art
