"""Small cloth simulation: sew the flat pattern pieces around a mannequin and
let them hang. Position-based dynamics in numpy. Units: cm, z up, wearer faces -y.

This is a coarse simulator: no cloth-on-cloth collision, a mannequin made of
capsules, and fabric stiffness that is not calibrated to a real swatch.
"""
from __future__ import annotations

import numpy as np
import shapely
from matplotlib.tri import Triangulation
from shapely.geometry import Polygon

Z_HPS = 147.0          # height of the shoulder/neck point on the mannequin
ARM_ANGLE = np.radians(45)


# ---------------- mannequin ----------------

def mannequin(body: dict):
    """Capsules (a, b, radius) sized from the chest and upper-arm measurements."""
    s = body["chest"] / 96.0
    arm_r = body["upper_arm"] / (2 * np.pi)
    caps = [((0, 0, 85), (0, 0, 138), 11.5 * s), ((7 * s, 0, 88), (7 * s, 0, 136), 10.5 * s),
            ((-7 * s, 0, 88), (-7 * s, 0, 136), 10.5 * s),
            ((-17, 0, 139), (17, 0, 139), 6.5), ((0, 0, 143), (0, 0, 153), 5.5),
            ((0, 0, 163), (0, 0, 165), 9.5),
            ((8, 0, 86), (9, 0, 20), 8.5), ((-8, 0, 86), (-9, 0, 20), 8.5)]
    joints = {}
    for sx in (1, -1):
        J = np.array([19.0 * sx, 0, 139])
        a = np.array([np.sin(ARM_ANGLE) * sx, 0, -np.cos(ARM_ANGLE)])
        E = J + 30 * a
        hand = E + 26 * a
        caps += [(J, E, arm_r), (E, hand, 3.6)]
        joints[sx] = (J, a)
    A = np.array([c[0] for c in caps], float)
    B = np.array([c[1] for c in caps], float)
    R = np.array([c[2] for c in caps], float)
    return A, B, R, joints


def sdf(p, A, B, R):
    """Signed distance to the union of capsules and its outward direction."""
    ab = B - A                                           # K,3
    t = np.clip(((p[:, None, :] - A) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
    d = p[:, None, :] - (A + t[..., None] * ab)          # N,K,3
    dist = np.linalg.norm(d, axis=-1)
    k = (dist - R).argmin(1)
    idx = np.arange(len(p))
    n = d[idx, k] / np.maximum(dist[idx, k], 1e-9)[:, None]
    return dist[idx, k] - R[k], n


def capsule_mesh(a, b, r, n=20, m=5):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = b - a
    L = np.linalg.norm(ax)
    ax = ax / L
    u = np.cross(ax, [0, 1, 0] if abs(ax[1]) < 0.9 else [1, 0, 0]); u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    rings = [(a + ax * r * np.sin(phi), r * np.cos(phi)) for phi in np.linspace(-np.pi / 2, 0, m)]
    k = max(2, int(L / 2.5))                      # short faces so depth sorting works
    rings += [(a + ax * L * t, r) for t in np.linspace(0, 1, k)[1:-1]]
    rings += [(b + ax * r * np.sin(phi), r * np.cos(phi)) for phi in np.linspace(0, np.pi / 2, m)]
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.array([c + rr * (np.cos(t) * u + np.sin(t) * v) for c, rr in rings for t in th])
    T = []
    for i in range(len(rings) - 1):
        for j in range(n):
            p, q = i * n + j, i * n + (j + 1) % n
            T += [(p, q, p + n), (q, q + n, p + n)]
    return V, np.array(T)


# ---------------- meshing ----------------

def resample(poly, n):
    poly = np.asarray(poly, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(poly, axis=0).T))]
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])]


def mesh_panel(seams: dict, order: list, h: float, counts: dict):
    """Triangulate a mirrored panel. Returns 2D vertices, triangles and, for
    every seam and side (+1/-1), the vertex indices along it."""
    pts, key, seam_idx = [], {}, {}

    def add(p):
        k = (round(p[0], 3), round(p[1], 3))
        if k not in key:
            key[k] = len(pts); pts.append(p)
        return key[k]

    ring = []
    for sign in (1, -1):
        names = order if sign == 1 else order[::-1]
        for name in names:
            line = resample(seams[name], counts[name]) * [sign, 1]
            idx = [add(p) for p in line]
            seam_idx[(name, sign)] = idx
            ring += idx if sign == 1 else idx[::-1]
    poly = Polygon(np.array(pts)[ring])
    x0, y0, x1, y1 = poly.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, h), np.arange(y0, y1, h * 0.866))
    gx[1::2] += h / 2
    inner = poly.buffer(-0.55 * h)
    keep = shapely.contains_xy(inner, gx.ravel(), gy.ravel())
    P = np.vstack([np.array(pts), np.c_[gx.ravel()[keep], gy.ravel()[keep]]])
    tri = Triangulation(P[:, 0], P[:, 1]).triangles
    cen = P[tri].mean(1)
    tri = tri[shapely.contains_xy(poly.buffer(1e-6), cen[:, 0], cen[:, 1])]
    return P, tri, seam_idx


def build(dr: dict, body: dict, h: float = 1.6):
    """3D start positions, triangles, rest lengths and seam pairs for the tee."""
    P, I = dr["pieces"], dr["info"]
    L = lambda pts: float(np.hypot(*np.diff(np.asarray(pts), axis=0).T).sum())  # noqa: E731
    n_of = lambda pts: max(3, int(round(L(pts) / h)) + 1)                       # noqa: E731
    f = P["front"]["seams"]
    counts = {k: n_of(f[k]) for k in ("shoulder", "armhole", "side", "hem")}
    A, B, R, joints = mannequin(body)

    X, T, panel_of, seam_pairs, off, sidx, flat = [], [], [], [], 0, {}, []
    for name, y_plane in (("front", -22.0), ("back", 22.0)):
        s = P[name]["seams"]
        c = {**counts, "neck": n_of(s["neck"])}
        p2, tri, si = mesh_panel(s, ["neck", "shoulder", "armhole", "side", "hem"], h, c)
        x3 = np.c_[p2[:, 0], np.full(len(p2), y_plane), Z_HPS - p2[:, 1]]
        X.append(x3); T.append(tri + off); panel_of += [name] * len(p2); flat.append(p2)
        sidx[name] = {k: np.array(v) + off for k, v in si.items()}
        off += len(p2)
    for seam in ("shoulder", "side"):
        for sign in (1, -1):
            seam_pairs += list(zip(sidx["front"][(seam, sign)], sidx["back"][(seam, sign)]))

    sl = P["sleeve"]["seams"]
    cs = {"cap": counts["armhole"], "underarm": n_of(sl["underarm"]), "hem": n_of(sl["hem"])}
    for sx in (1, -1):
        p2, tri, si = mesh_panel(sl, ["cap", "underarm", "hem"], h, cs)
        J, a = joints[sx]
        u = np.array([np.cos(ARM_ANGLE) * sx, 0, np.sin(ARM_ANGLE)])
        tip3 = np.array([I["tip"][0] * sx, 0, Z_HPS - I["tip"][1]])
        s0 = max(0.0, float((tip3 - J) @ a)) - 2.0            # where the armhole sits along the arm
        frac = np.clip((p2[:, 1] - I["cap_h"]) / max(I["sleeve_len"] - I["cap_h"], 1e-6), 0, 1)
        half = I["b"] + (I["hem_half"] - I["b"]) * frac       # local half width of the sleeve
        th = np.pi * np.clip(p2[:, 0] / half, -1, 1)
        rad = np.maximum(half / np.pi, 5.6)[:, None]
        x3 = (J + np.outer(p2[:, 1] + s0, a) + rad * (np.outer(np.cos(th), u)
              + np.outer(np.sin(th), [0, -1, 0])))
        X.append(x3); T.append(tri + off); panel_of += [f"sleeve{sx}"] * len(p2); flat.append(p2)
        si = {k: np.array(v) + off for k, v in si.items()}
        seam_pairs += list(zip(si[("cap", 1)], sidx["front"][("armhole", sx)]))      # front half
        seam_pairs += list(zip(si[("cap", -1)], sidx["back"][("armhole", sx)]))      # back half
        seam_pairs += list(zip(si[("underarm", 1)], si[("underarm", -1)]))           # close the tube
        off += len(p2)

    X, T = np.vstack(X), np.vstack(T)
    return {"X": X, "flat": np.vstack(flat), "T": T, "panel": np.array(panel_of), "seams": np.array(seam_pairs),
            "caps": (A, B, R)}


def rest_edges(P2_by_tri, T):
    e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return e


def simulate(m: dict, steps_sew=250, steps_hang=700, iters=12, dt=1 / 300, gravity=600.0, max_move=0.35):
    X, T, seams, rest_xy = m["X"].copy(), m["T"], m["seams"], m["flat"]
    A, B, R = m["caps"]
    E = rest_edges(None, T)
    rest = np.linalg.norm(rest_xy[E[:, 0]] - rest_xy[E[:, 1]], axis=1)
    n = len(X)
    cnt_e = np.bincount(E.ravel(), minlength=n).astype(float)
    cnt_s = np.maximum(np.bincount(seams.ravel(), minlength=n), 1).astype(float)
    V = np.zeros_like(X)
    g = np.array([0, 0, -gravity])

    def scatter(idx, vals):
        out = np.zeros((n, 3))
        for k in range(3):
            out[:, k] = np.bincount(idx, weights=vals[:, k], minlength=n)
        return out

    for step in range(steps_sew + steps_hang):
        hanging = step >= steps_sew
        V += (g * dt) * (1.0 if hanging else 0.15)
        V *= 0.992 if hanging else 0.95
        speed = np.linalg.norm(V, axis=1)
        V *= np.minimum(1.0, max_move / np.maximum(speed * dt, 1e-12))[:, None]   # no tunnelling
        Pn = X + V * dt
        seam_k = min(1.0, 0.15 + step / steps_sew)
        for _ in range(iters):
            d = Pn[E[:, 1]] - Pn[E[:, 0]]
            ln = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            c = (0.5 * (ln - rest) / ln)[:, None] * d
            Pn += 1.3 * (scatter(E[:, 0], c) - scatter(E[:, 1], c)) / cnt_e[:, None]
            d = Pn[seams[:, 1]] - Pn[seams[:, 0]]
            c = 0.5 * seam_k * d
            Pn += (scatter(seams[:, 0], c) - scatter(seams[:, 1], c)) / cnt_s[:, None]
            dist, nrm = sdf(Pn, A, B, R)
            hit = dist < 0.5
            Pn[hit] += (0.5 - dist[hit])[:, None] * nrm[hit]
        V = (Pn - X) / dt
        if hit.any():                                   # friction on the body
            vn = (V[hit] * nrm[hit]).sum(1)[:, None] * nrm[hit]
            V[hit] = vn + 0.35 * (V[hit] - vn)
        X = Pn

    ln = np.linalg.norm(X[E[:, 1]] - X[E[:, 0]], axis=1)
    strain = ln / rest - 1
    gap = np.linalg.norm(X[seams[:, 1]] - X[seams[:, 0]], axis=1)
    dist, _ = sdf(X, A, B, R)
    return X, {"seam_gap_max_cm": float(gap.max()), "strain_p95": float(np.percentile(strain, 95)),
               "strain_max": float(strain.max()), "hem_z_min_cm": float(X[:, 2].min()),
               "body_penetration_cm": float(max(0.0, -dist.min())), "vertices": int(n),
               "triangles": int(len(T))}


# ---------------- rendering ----------------

def subdivide(X, flat, T, n=4):
    """Split every triangle into n*n for rendering. Returns 3D corners (M,3,3)
    and flat-pattern centroids (M,2) with the index of the parent triangle."""
    bary = []
    for i in range(n):
        for j in range(n - i):
            a = np.array([i, j, n - i - j]) / n
            bary.append([a, a + [1 / n, 0, -1 / n], a + [0, 1 / n, -1 / n]])
            if j < n - i - 1:
                bary.append([a + [1 / n, 0, -1 / n], a + [1 / n, 1 / n, -2 / n], a + [0, 1 / n, -1 / n]])
    W = np.array(bary)                                   # K,3,3 barycentric (order: v0,v1,v2 weights)
    W = W[:, :, [2, 0, 1]]
    tri3 = np.einsum("kcv,tvd->tkcd", W, X[T]).reshape(-1, 3, 3)
    cor2 = np.einsum("kcv,tvd->tkcd", W, flat[T]).reshape(-1, 3, 2)
    return tri3, cor2, np.repeat(np.arange(len(T)), len(W))


def render(X, T, caps, path, colour="#a9c8e8", views=((8, -90), (10, -55), (8, 0), (10, 90)),
           titles=("front", "three-quarter", "side", "back"), art=None, flat=None, panel=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    A, B, R = caps
    bv, bt, o = [], [], 0
    for a, b, r in zip(A, B, R):
        v, t = capsule_mesh(a, b, r * 0.92)
        bv.append(v); bt.append(t + o); o += len(v)
    bv, bt = np.vstack(bv), np.vstack(bt)
    if art is not None:
        ctri, cor, parent = subdivide(X, flat, T)
        names = panel[T[:, 0]][parent]
        pts = np.concatenate([cor, cor.mean(1, keepdims=True)], axis=1)      # corners + centre
        ink, base_c = np.asarray(to_rgb(art.ink)), np.asarray(to_rgb(art.base))
        crgb = np.zeros((len(ctri), 3))
        for nm in np.unique(names):
            k = names == nm
            x = -pts[k, :, 0] if nm == "back" else pts[k, :, 0]              # back panel is stored mirrored
            mk = art.mask(nm, x, pts[k, :, 1])
            mk = (0.5 * mk.max(1) + 0.5 * mk.mean(1))[:, None]              # keeps thin lines visible
            crgb[k] = base_c * (1 - mk) + ink * mk
    else:
        ctri, crgb = X[T], np.tile(to_rgb(colour), (len(T), 1))
    tris = np.vstack([bv[bt], ctri])
    base = np.vstack([np.tile(to_rgb("#d8d2c8"), (len(bt), 1)), crgb])
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)[:, None]

    fig = plt.figure(figsize=(5.2 * len(views), 8.6))
    for i, ((el, az), title) in enumerate(zip(views, titles)):
        ax = fig.add_subplot(1, len(views), i + 1, projection="3d")
        azr, elr = np.radians(az), np.radians(el)
        cam = np.array([np.cos(elr) * np.cos(azr), np.cos(elr) * np.sin(azr), np.sin(elr)])
        light = cam + np.array([0.0, 0.0, 0.7]); light /= np.linalg.norm(light)
        shade = 0.5 + 0.6 * np.abs(nrm @ light)            # two-sided cloth
        fc = np.clip(base * shade[:, None], 0, 1)
        ax.add_collection3d(Poly3DCollection(tris, facecolors=fc, edgecolors=fc, linewidths=0.25))
        ax.set_xlim(-45, 45); ax.set_ylim(-45, 45); ax.set_zlim(60, 175)
        ax.set_box_aspect((90, 90, 115)); ax.view_init(el, az); ax.set_axis_off()
        ax.set_title(title, fontsize=11, y=0.96)
    fig.subplots_adjust(wspace=-0.25, left=0, right=1, top=1, bottom=0)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return path


def write_obj(X, T, path):
    with open(path, "w") as fh:
        fh.writelines(f"v {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in X)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in T)
    return path
