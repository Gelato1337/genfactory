"""Knit tops drafted from scratch from body measurements: T-shirts and
pullover jumpers (optional dropped shoulder, hood, cuffs, hem band, wavy hems).

Units: cm. x to the wearer's left, y down, origin at centre front level with
the high shoulder point. A wavy hem is a cosine with a whole number of periods
per panel, so it peaks at the centre and at every seam.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon, box


def length(pts) -> float:
    pts = np.asarray(pts)
    return float(np.hypot(*np.diff(pts, axis=0).T).sum())


def bezier(p0, p1, p2, p3, n=60):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = map(np.asarray, (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def wave(x, base, amp, lam):
    return base + amp * np.cos(2 * np.pi * np.asarray(x) / lam)


def mirror(half):
    """Half outline (centre top -> ... -> centre bottom, x >= 0) to a full ring."""
    half = np.asarray(half)
    left = half[::-1].copy()
    left[:, 0] *= -1
    return np.vstack([half, left[1:-1]])


def add_allowance(outline, sa, hem_fn, x_extent, hem_allow=0.0, x_hem=None):
    """Seam allowance on every seam; the hem gets `hem_allow` (0 = cut raw)."""
    grown = Polygon(outline).buffer(sa, join_style=2)
    xs = np.linspace(-x_extent - 3 * sa, x_extent + 3 * sa, 600)
    above_hem = Polygon(np.vstack([np.c_[xs, hem_fn(xs)], [[xs[-1], -200], [xs[0], -200]]]))
    cut = grown.intersection(above_hem)
    if hem_allow > 0:
        xh = (x_hem if x_hem is not None else x_extent) + sa
        hx = np.linspace(-xh, xh, 200)
        cut = cut.union(Polygon(np.vstack([np.c_[hx, hem_fn(hx) - 0.01],
                                           np.c_[hx[::-1], hem_fn(hx[::-1]) + hem_allow]])))
    return cut


def rect_piece(w, h, count=1):
    r = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    return {"outline": r, "cut": Polygon(r), "fold": False, "count": count, "grain": "horizontal",
            "seams": {}, "rect": True}


def hood_piece(neck_target, sa, face_hem=2.5):
    """One side of a two-piece hood. Its neck edge is solved to `neck_target`."""
    def shape(N):
        neck = bezier((0, 0), (0.4 * N, 1.5), (0.8 * N, -0.5), (N, -2.5), 40)
        back = bezier((N, -2.5), (N + 6, -10), (N + 5, -30), (N - 7, -36), 50)
        top = bezier((N - 7, -36), (N - 14, -38.5), (6, -36), (1, -33), 40)
        return neck, np.vstack([neck, back[1:], top[1:]])
    lo, hi = 0.5 * neck_target, 1.2 * neck_target
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if length(shape(mid)[0]) < neck_target else (lo, mid)
    neck, outline = shape((lo + hi) / 2)
    cut = Polygon(outline).buffer(sa, join_style=2).union(box(-face_hem, -33 - sa, 0.5, sa))
    return {"outline": outline, "cut": cut, "fold": False, "count": 2, "grain": "vertical",
            "seams": {"neck": neck}}


def draft(body: dict, d: dict) -> dict:
    wv = d.get("wave") or {"amplitude": 0.0, "wavelength": 10.0}
    A, sa = wv["amplitude"], d["seam_allowance"]
    hem_allow = d.get("hem_allowance", 0.0)
    hw = (body["chest"] + d["chest_ease"]) / 4          # half panel width
    nw = d.get("neck_half_width", body["neck"] / 6 + 2.2)
    tip = np.array([body["shoulder_width"] / 2 + d.get("shoulder_ext", 0.0), d["shoulder_drop"]])
    under = np.array([hw, body["chest"] / 4 + 1 + d.get("armhole_extra", 0.0)])
    n_body = max(1, round(2 * hw / wv["wavelength"]))
    lam_body = 2 * hw / n_body
    hem = lambda x: wave(x, d["length"], A, lam_body)   # noqa: E731

    reach = min(4.0, max(1.0, 0.8 * (hw - tip[0])))
    armhole = bezier(tip, tip + [-0.5, 0.55 * (under[1] - tip[1])], under - [reach, 0], under)
    hem_x = np.linspace(hw, 0, 300)
    hem_pts = np.c_[hem_x, hem(hem_x)]

    pieces = {}
    for name, neck_depth in (("front", d.get("front_neck_depth", nw + 0.5)), ("back", d["back_neck_depth"])):
        t = np.linspace(0, np.pi / 2, 40)
        neck = np.c_[nw * np.sin(t), neck_depth * np.cos(t)]
        half = np.vstack([neck, [tip], armhole[1:], hem_pts])
        outline = mirror(half)
        pieces[name] = {
            "outline": outline,
            "cut": add_allowance(outline, sa, hem, hw, hem_allow),
            "fold": True, "count": 1, "grain": "vertical",
            "seams": {"neck": neck, "shoulder": np.array([neck[-1], tip]),
                      "armhole": armhole, "side": np.array([under, hem_pts[0]]),
                      "hem": hem_pts},
        }

    # Sleeve: origin at cap top. Cap is a cosine bell whose length is solved to
    # match the two armholes it is sewn into.
    b = (body["upper_arm"] + d["sleeve_ease"]) / 2
    target = 2 * length(armhole) + d.get("cap_ease", 0.0)
    xs = np.linspace(0, b, 200)
    cap_of = lambda h: np.c_[xs, h * (1 - np.cos(np.pi * xs / b)) / 2]  # noqa: E731
    lo, hi = 0.0, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 2 * length(cap_of(mid)) < target else (lo, mid)
    cap_h = (lo + hi) / 2
    cap = cap_of(cap_h)
    hem_half = d.get("sleeve_hem_half", b - d.get("sleeve_taper", 0.0))
    n_sl = max(1, round(2 * hem_half / wv["wavelength"]))
    lam_sl = 2 * hem_half / n_sl
    sl_hem = lambda x: wave(x, d["sleeve_length"], A, lam_sl)  # noqa: E731
    shx = np.linspace(hem_half, 0, 200)
    sl_hem_pts = np.c_[shx, sl_hem(shx)]
    outline = mirror(np.vstack([cap, sl_hem_pts]))
    pieces["sleeve"] = {
        "outline": outline,
        "cut": add_allowance(outline, sa, sl_hem, b, d.get("sleeve_hem_allowance", hem_allow), hem_half),
        "fold": True, "count": 2, "grain": "vertical",
        "seams": {"cap": cap, "underarm": np.array([cap[-1], sl_hem_pts[0]]), "hem": sl_hem_pts},
    }

    neckline = 2 * (length(pieces["front"]["seams"]["neck"]) + length(pieces["back"]["seams"]["neck"]))
    nb_len = 0.0
    if d.get("hood"):
        pieces["hood"] = hood_piece(neckline / 2, sa)
    else:
        nb_len = d["neckband_ratio"] * neckline + 2 * sa
        pieces["neckband"] = rect_piece(nb_len, d["neckband_width"])
    bands = d.get("bands") or {}
    if "hem" in bands:
        pieces["hem_band"] = rect_piece(bands["hem"]["ratio"] * 4 * hw + 2 * sa, 2 * bands["hem"]["height"] + 2 * sa)
    if "cuff" in bands:
        pieces["cuff"] = rect_piece(bands["cuff"]["ratio"] * 2 * hem_half + 2 * sa,
                                    2 * bands["cuff"]["height"] + 2 * sa, count=2)

    info = dict(hw=hw, nw=nw, tip=tip, under=under, cap_h=cap_h, b=b, hem_half=hem_half,
                n_body=n_body, lam_body=lam_body, n_sl=n_sl, lam_sl=lam_sl, amplitude=A,
                neckline=neckline, neckband_len=nb_len, sleeve_len=d["sleeve_length"])
    return {"pieces": pieces, "info": info}


def layout(pieces: dict, fabric_width: float, gap: float = 1.0):
    """Shelf packing of every piece to cut. Returns placements and length used."""
    items = []
    for name, p in pieces.items():
        x0, y0, x1, y1 = p["cut"].bounds
        for i in range(p["count"]):
            items.append((name if p["count"] == 1 else f"{name} {i + 1}", name, x1 - x0, y1 - y0, x0, y0))
    items.sort(key=lambda it: -it[3])
    placed, x, y, row_h = [], gap, gap, 0.0
    for label, name, w, h, ox, oy in items:
        if x + w + gap > fabric_width:
            x, y, row_h = gap, y + row_h + gap, 0.0
        placed.append({"label": label, "piece": name, "dx": x - ox, "dy": y - oy})
        x, row_h = x + w + gap, max(row_h, h)
    return placed, y + row_h + gap


def metrics(dr: dict, body: dict, d: dict, fabric: dict) -> dict:
    P, I = dr["pieces"], dr["info"]
    f, bk, sl = P["front"]["seams"], P["back"]["seams"], P["sleeve"]["seams"]
    A = I["amplitude"]
    lam_min = min(I["lam_body"], I["lam_sl"])
    _, fab_len = layout(P, fabric["width_cm"])
    m = {
        "pieces_valid": all(Polygon(p["outline"]).is_valid and p["cut"].is_valid
                            and p["cut"].geom_type == "Polygon" for p in P.values()),
        "shoulder_mismatch_cm": abs(length(f["shoulder"]) - length(bk["shoulder"])),
        "side_seam_mismatch_cm": abs(length(f["side"]) - length(bk["side"])),
        "cap_minus_armhole_cm": 2 * length(sl["cap"]) - length(f["armhole"]) - length(bk["armhole"]),
        "hem_step_at_seams_cm": max(abs(f["hem"][0, 1] - bk["hem"][0, 1]),
                                    abs(sl["hem"][0, 1] - (d["sleeve_length"] + A))),
        "wave_min_radius_cm": lam_min ** 2 / (4 * np.pi ** 2 * A) if A > 0 else 999.0,
        "chest_ease_cm": 4 * I["hw"] - body["chest"],
        "neck_stretch_margin_cm": I["neckline"] * (1 + fabric["stretch"]) - body["head"],
        "fabric_length_cm": fab_len,
        "widest_piece_cm": max(p["cut"].bounds[2] - p["cut"].bounds[0] for p in P.values()),
        # reported, not gated
        "waves_around_body": 2 * I["n_body"] if A > 0 else 0,
        "waves_around_sleeve": I["n_sl"] if A > 0 else 0,
        "sleeve_cap_height_cm": I["cap_h"],
        "neckband_cut_length_cm": I["neckband_len"],
        "garment_chest_cm": 4 * I["hw"],
    }
    if "hood" in P:
        m["hood_neck_mismatch_cm"] = abs(length(P["hood"]["seams"]["neck"]) - I["neckline"] / 2)
    return m
