"""Pattern outputs: full-size SVG, tiled A4 PDF (half pieces on the fold),
cutting layout, flat sketch preview and sewing order."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from shapely.geometry import box  # noqa: E402

from .tee import layout  # noqa: E402

INK, FOLD = "#1a1a1a", "#b03030"


def ring(poly):
    return np.asarray(poly.exterior.coords)


def write_svg(pieces, fabric_width, path: Path):
    """Every piece at 1:1 (1 unit = 1 cm), arranged as the cutting layout."""
    placed, used = layout(pieces, fabric_width)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{fabric_width}cm" height="{used:.1f}cm" '
           f'viewBox="0 0 {fabric_width} {used:.1f}" fill="none" stroke-width="0.08">']
    for pl in placed:
        p = pieces[pl["piece"]]
        for pts, extra in ((ring(p["cut"]), f'stroke="{INK}"'),
                           (p["outline"], f'stroke="{INK}" stroke-dasharray="0.5 0.3"')):
            d = " ".join(f"{x + pl['dx']:.2f},{y + pl['dy']:.2f}" for x, y in pts)
            out.append(f'<polygon points="{d}" {extra}/>')
        cx, cy = p["cut"].centroid.x + pl["dx"], p["cut"].centroid.y + pl["dy"]
        out.append(f'<text x="{cx:.1f}" y="{cy:.1f}" font-size="1.6" text-anchor="middle" '
                   f'fill="{INK}" stroke="none">{pl["label"]}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out))
    return path


def _paint(ax, name, p, dx, dy, art, res=9):
    """Fill a piece with its printed artwork, clipped to the cut line."""
    from matplotlib.patches import Polygon as MplPoly
    c = ring(p["cut"])
    x0, y0, x1, y1 = p["cut"].bounds
    xs = np.linspace(x0, x1, max(2, int((x1 - x0) * res)))
    ys = np.linspace(y0, y1, max(2, int((y1 - y0) * res)))
    X, Y = np.meshgrid(xs, ys)
    im = ax.imshow(art.colours(name, X, Y), extent=(x0 + dx, x1 + dx, y1 + dy, y0 + dy),
                   interpolation="bilinear", zorder=2)
    clip = MplPoly(np.c_[c[:, 0] + dx, c[:, 1] + dy], closed=True, transform=ax.transData)
    im.set_clip_path(clip)
    ax.plot(c[:, 0] + dx, c[:, 1] + dy, color=INK, lw=1, zorder=3)


def write_layout_png(pieces, fabric_width, path: Path, art=None, title=None):
    placed, used = layout(pieces, fabric_width)
    fig, ax = plt.subplots(figsize=(10, 10 * used / fabric_width + 0.6))
    ax.add_patch(plt.Rectangle((0, 0), fabric_width, used, fc="#f3efe6", ec=INK, lw=1))
    for pl in placed:
        p = pieces[pl["piece"]]
        c, o = ring(p["cut"]), p["outline"]
        if art is not None:
            _paint(ax, pl["piece"], p, pl["dx"], pl["dy"], art)
            seam, text = "#9a9a9a", "#ffffff"
        else:
            ax.fill(c[:, 0] + pl["dx"], c[:, 1] + pl["dy"], fc="#c9d7e8", ec=INK, lw=1)
            seam, text = INK, INK
        ax.plot(np.r_[o[:, 0], o[0, 0]] + pl["dx"], np.r_[o[:, 1], o[0, 1]] + pl["dy"],
                color=seam, lw=0.6, ls="--", zorder=4)
        x0, y0, x1, y1 = p["cut"].bounds
        ax.text((x0 + x1) / 2 + pl["dx"], y0 + pl["dy"] + min(6, (y1 - y0) / 2), pl["label"], ha="center",
                va="center", fontsize=8, color=text, zorder=5,
                bbox=dict(fc="#00000088" if art is not None else "none", ec="none", pad=1.5))
    ax.set_xlim(-2, fabric_width + 2); ax.set_ylim(used + 2, -2); ax.set_aspect("equal")
    ax.set_xlabel(f"fabric width {fabric_width:.0f} cm"); ax.set_ylabel(f"length used {used:.0f} cm")
    ax.set_title(title or "Cutting layout (solid = cut line, dashed = seam line)", fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)
    return path


def write_print_sheets(art, out: Path):
    """The artwork itself, at 14 px per cm, as it would go to a printer."""
    from PIL import Image
    files = []
    for name, (img, _, _) in art.sheets.items():
        m = img[..., None]
        from matplotlib.colors import to_rgb
        arr = np.asarray(to_rgb(art.base)) * (1 - m) + np.asarray(to_rgb(art.ink)) * m
        f = out / f"print_{name}.png"
        Image.fromarray((arr * 255).astype(np.uint8)).save(f)
        files.append(f)
    return files


def write_tiled_pdf(pieces, path: Path, tile=(18.0, 25.7), page=(21.0, 29.7)):
    """A4 pages at exactly 1:1. Half pieces, to be cut on the fabric fold."""
    n_pages = 0
    with PdfPages(path) as pdf:
        for name, p in pieces.items():
            if p.get("rect"):
                continue                       # plain rectangles are given as dimensions
            cut = p["cut"].intersection(box(0, -500, 500, 500)) if p["fold"] else p["cut"]
            x0, y0, x1, y1 = cut.bounds
            x0, y0 = x0 - 0.5, y0 - 0.5
            nx, ny = int(np.ceil((x1 + 0.5 - x0) / tile[0])), int(np.ceil((y1 + 0.5 - y0) / tile[1]))
            first = True
            for r in range(ny):
                for c in range(nx):
                    tx, ty = x0 + c * tile[0], y0 + r * tile[1]
                    if not cut.intersects(box(tx, ty, tx + tile[0], ty + tile[1])):
                        continue
                    fig = plt.figure(figsize=(page[0] / 2.54, page[1] / 2.54))
                    ax = fig.add_axes([1.5 / page[0], 2.0 / page[1], tile[0] / page[0], tile[1] / page[1]])
                    cpts, o = ring(cut), p["outline"]
                    if p["fold"]:               # outline runs centre-top -> right side -> centre-bottom first
                        o = o[: len(o) // 2 + 1]
                    ax.plot(cpts[:, 0], cpts[:, 1], color=INK, lw=1.2)
                    ax.plot(o[:, 0], o[:, 1], color=INK, lw=0.6, ls="--")
                    if p["fold"]:
                        ax.plot([0, 0], [y0, y1 + 1], color=FOLD, lw=1.2, ls="-.")
                        ax.text(0.3, (y0 + y1) / 2, "PLACE ON FOLD", rotation=90, color=FOLD,
                                fontsize=8, va="center", clip_on=True)
                    if first:                   # print-scale check
                        sx, sy = max(tx, 0) + 3, ty + tile[1] / 2
                        ax.add_patch(plt.Rectangle((sx, sy), 5, 5, fill=False, ec=INK, lw=0.8))
                        ax.text(sx + 2.5, sy + 2.5, "5 x 5 cm\nmeasure me", ha="center", va="center", fontsize=7)
                        first = False
                    ax.set_xlim(tx, tx + tile[0]); ax.set_ylim(ty + tile[1], ty)
                    ax.set_xticks([]); ax.set_yticks([])
                    fig.text(0.5, 0.975, f"{name}  row {r + 1}/{ny}  col {c + 1}/{nx}   cut {p['count']}x"
                             f"   join pages edge to edge at the frame", ha="center", fontsize=9)
                    pdf.savefig(fig); plt.close(fig); n_pages += 1
    return path, n_pages


def write_preview(dr, d, path: Path):
    """Flat sketch of the sewn shirt (front view) plus the pattern pieces.
    A drawing from the pattern geometry, not a drape simulation."""
    P, I = dr["pieces"], dr["info"]
    A = d["wave"]["amplitude"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7), gridspec_kw={"width_ratios": [1, 1.25]})

    front = P["front"]["outline"]
    a1.fill(front[:, 0], front[:, 1], fc="#c9d7e8", ec=INK, lw=1.4, zorder=2)
    bn = P["back"]["seams"]["neck"]
    a1.plot(np.r_[-bn[::-1, 0], bn[:, 0]], np.r_[bn[::-1, 1], bn[:, 1]], color=INK, lw=1, zorder=3)
    S, U = I["tip"], I["under"]
    und_len = float(np.hypot(*(P["sleeve"]["seams"]["underarm"][1] - P["sleeve"]["seams"]["underarm"][0])))
    for ang in np.radians(np.arange(15, 70, 2.5)):      # folded sleeve as a four-bar shape
        T = S + d["sleeve_length"] * np.array([np.cos(ang), np.sin(ang)])
        dist = np.hypot(*(U - T))
        if abs(I["hem_half"] - und_len) < dist < I["hem_half"] + und_len:
            a = (I["hem_half"] ** 2 - und_len ** 2 + dist ** 2) / (2 * dist)
            h = np.sqrt(max(I["hem_half"] ** 2 - a ** 2, 0))
            e = (U - T) / dist
            H = max((T + a * e + h * np.array([-e[1], e[0]]), T + a * e - h * np.array([-e[1], e[0]])),
                    key=lambda q: q[0])
            break
    s = np.linspace(0, 1, 80)[:, None]
    axis = (T - S) / np.hypot(*(T - S))
    edge = T + s * (H - T) + (A * np.cos(2 * np.pi * s * I["hem_half"] / I["lam_sl"])) * axis - A * axis
    quad = np.vstack([[S], edge, P["front"]["seams"]["armhole"][::-1]])   # close along the armhole
    for sgn in (1, -1):
        a1.fill(sgn * quad[:, 0], quad[:, 1], fc="#b4c6dc", ec=INK, lw=1.4, zorder=1)
    a1.set_aspect("equal"); a1.invert_yaxis(); a1.axis("off")
    a1.set_title("Flat sketch, front (from pattern geometry, not a simulation)", fontsize=10)

    off = 0.0
    for name in ("front", "back", "sleeve"):
        p = P[name]; c, o = ring(p["cut"]), p["outline"]
        w = c[:, 0].max() - c[:, 0].min()
        dx = off - c[:, 0].min()
        a2.fill(c[:, 0] + dx, c[:, 1], fc="#f3efe6", ec=INK, lw=1.2)
        a2.plot(np.r_[o[:, 0], o[0, 0]] + dx, np.r_[o[:, 1], o[0, 1]], color=INK, lw=0.6, ls="--")
        a2.text(dx, c[:, 1].max() + 4, f"{name} (cut {p['count']})", ha="center", fontsize=9)
        off += w + 3
    a2.set_aspect("equal"); a2.invert_yaxis(); a2.axis("off")
    a2.set_title("Pattern pieces: solid = cut line, dashed = seam line", fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)
    return path


def write_sewing(dr, d, m, fabric, path: Path):
    I = dr["info"]
    path.write_text(f"""# Sewing order

Fabric: {fabric['name']}, {fabric['width_cm']} cm wide. You need {m['fabric_length_cm']:.0f} cm of length.
Seam allowance is {d['seam_allowance']} cm on every straight and curved seam. The wavy edges have none.

## Cut
- Front, back and sleeve pattern pages are half pieces: put the red line on the fabric fold.
- Cut 1 front, 1 back, 2 sleeves.
- Neckband: a rectangle {m['neckband_cut_length_cm']:.1f} x {d['neckband_width']} cm, long side across the fabric width (the stretchy direction).
- Cut the wavy hems exactly on the line. They stay raw, so use sharp scissors or a rotary cutter.

## Sew (stretch stitch or narrow zigzag)
1. Shoulders: front to back, right sides together.
2. Neckband: join the short ends into a ring, fold it in half lengthwise, stretch it evenly onto the neckline and sew.
3. Sleeves: with the shirt lying flat, sew each sleeve cap into its armhole, matching the cap centre to the shoulder seam.
4. Sides: sew from the sleeve hem through the underarm down to the body hem in one pass. The wave peaks meet at the seam.
5. Hems: none. Jersey does not fray; the raw wavy edge will roll slightly.

## Numbers to check on the finished shirt
- Chest, flat across at the underarm: {m['garment_chest_cm'] / 2:.1f} cm
- Waves around the body hem: {m['waves_around_body']}, around each sleeve: {m['waves_around_sleeve']}
- Wave height peak to trough: {2 * d['wave']['amplitude']} cm, every {I['lam_body']:.1f} cm on the body and {I['lam_sl']:.1f} cm on the sleeve
""")
    return path


def write_sewing_generic(dr, d, m, fabric, path: Path, name: str):
    P = dr["pieces"]
    rects = "\n".join(f"- {k.replace('_', ' ').capitalize()}: {p['count']} x rectangle "
                      f"{p['outline'][:, 0].max():.1f} x {p['outline'][:, 1].max():.1f} cm, long side across the stretch."
                      for k, p in P.items() if p.get("rect"))
    hood = "hood" in P
    steps = ["Shoulders: front to back, right sides together."]
    steps.append("Hood: sew the two hood pieces along the curved back seam, hem the face edge, then sew the hood "
                 "neck edge to the neckline, centre back seam to centre back." if hood else
                 "Neckband: join into a ring, fold in half lengthwise, stretch evenly onto the neckline and sew.")
    steps.append("Sleeves: with the garment flat, sew each sleeve cap into its armhole.")
    steps.append("Sides: sew from the sleeve end through the underarm down to the hem in one pass.")
    if "cuff" in P:
        steps.append("Cuffs and hem band: join each into a ring, fold in half lengthwise, stretch onto the sleeve end or body hem and sew.")
    else:
        steps.append(f"Hems: turn up {d.get('hem_allowance', 0)} cm on the body and sleeves and stitch with a twin needle or zigzag.")
    path.write_text(f"""# {name}: sewing order

Fabric: {fabric['name']}, {fabric['width_cm']} cm wide. You need {m['fabric_length_cm']:.0f} cm of length.
Seam allowance is {d['seam_allowance']} cm on every seam.
Print or paint the artwork on the cut pieces before sewing, using print_body.png and print_sleeve.png at 14 pixels per cm.

## Cut
- Front, back and sleeve pattern pages are half pieces: put the red line on the fabric fold. Cut 1 front, 1 back, 2 sleeves.
{"- Hood: cut 2, the second one mirrored." if hood else ""}
{rects}

## Sew (stretch stitch or narrow zigzag)
""" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(steps)) + f"""

## Numbers to check on the finished garment
- Chest, flat across at the underarm: {m['garment_chest_cm'] / 2:.1f} cm
""")
    return path
