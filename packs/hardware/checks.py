"""Static checks and simple engineering models for printed-case devices.

Geometry is build123d solids in mm. "Printed" solids are checked for bed fit
and overhangs; "bought" solids are envelopes from the parts library.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from build123d import Pos

EPS = 1e-3  # mm3; below this an intersection is numerical noise


def overlap(a, b) -> float:
    try:
        return float((a & b).volume)
    except Exception:
        return 0.0


def collisions(solids: dict) -> list:
    """Every pair of solids that share volume."""
    return [(n1, n2, v) for (n1, s1), (n2, s2) in combinations(solids.items(), 2)
            if (v := overlap(s1, s2)) > EPS]


def min_clearance(parts: dict) -> float:
    return min(a.distance_to(b) for a, b in combinations(parts.values(), 2))


def removal_blocked(fixed: dict, parts: dict, order: list, travel=60.0, step=3.0) -> list:
    """Assembly check by disassembly. `order` is [(part, direction)] in removal
    order; each part must slide out along its direction without touching the
    fixed solids or the parts still in place."""
    remaining, blocked = dict(parts), []
    for name, direction in order:
        part = remaining.pop(name)
        d = np.asarray(direction, float)
        obstacles = {**fixed, **remaining}
        for s in np.arange(step, travel + step, step):
            moved = Pos(*(d * s)) * part
            hit = [o for o, solid in obstacles.items() if overlap(moved, solid) > EPS]
            if hit:
                blocked.append((name, hit, float(s)))
                break
    return blocked


def mesh(solid, tol=0.05):
    v, t = solid.tessellate(tol)
    return np.array([(p.X, p.Y, p.Z) for p in v]), np.array(t)


def overhang_area(solid, max_angle_deg=50.0) -> float:
    """Area (mm2) of faces that hang more than max_angle from vertical and are
    not resting on the bed. Print direction is +Z as modelled."""
    v, t = mesh(solid)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    nz = n[:, 2] / np.maximum(2 * area, 1e-12)
    on_bed = tri[:, :, 2].max(axis=1) < v[:, 2].min() + 0.05
    return float(area[(nz < -math.sin(math.radians(max_angle_deg))) & ~on_bed].sum())


def bbox_size(solid) -> tuple:
    s = solid.bounding_box().size
    return (s.X, s.Y, s.Z)


# ---------- simple models: each number here is a prediction to test ----------

def autonomy_days(currents_ma: dict, volts: float, battery_wh: float, usable: float):
    wh_day = sum(currents_ma.values()) * volts * 24 / 1000
    return battery_wh * usable / wh_day, wh_day


def path_loss_db(d_m, h_m, f_mhz, forest):
    """Larger of free-space and two-ray ground loss, plus Weissberger foliage
    loss (capped at its 400 m validity limit) when in forest."""
    fspl = 20 * math.log10(d_m / 1000) + 20 * math.log10(f_mhz) + 32.44
    two_ray = 40 * math.log10(d_m) - 20 * math.log10(h_m * h_m)
    veg = 1.33 * (f_mhz / 1000) ** 0.284 * min(d_m, 400.0) ** 0.588 if forest else 0.0
    return max(fspl, two_ray) + veg


def radio_range_m(radio: dict, h_m: float, forest: bool) -> float:
    budget = radio["tx_dbm"] + 2 * radio["antenna_gain_dbi"] - radio["sensitivity_dbm"] - radio["fade_margin_db"]
    lo, hi = 1.0, 100_000.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if path_loss_db(mid, h_m, radio["freq_mhz"], forest) < budget else (lo, mid)
    return lo


def models(spec: dict) -> dict:
    """Power and radio predictions shared by every mesh node design."""
    days, wh_day = autonomy_days(spec["power"]["currents_ma"], spec["power"]["volts"],
                                 spec["power"]["battery_wh"], spec["power"]["usable_fraction"])
    r = spec["radio"]
    return {"autonomy_days": days, "energy_wh_per_day": wh_day,
            "range_field_1m_m": radio_range_m(r, 1.0, False), "range_forest_1m_m": radio_range_m(r, 1.0, True),
            "range_field_ground_m": radio_range_m(r, 0.1, False), "range_forest_3m_m": radio_range_m(r, 3.0, True)}


def cost(lib: dict, keys: list, extra: float = 0.0) -> float:
    return sum(lib[k]["price_eur"] for k in keys) + extra


def open_edges(solid) -> int:
    """Edges of the triangle mesh not shared by exactly two triangles. 0 means the STL is a closed, printable skin."""
    v, t = mesh(solid, 0.05)
    _, inv = np.unique(np.round(v, 4), axis=0, return_inverse=True)
    t = inv[t]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts != 2).sum())
