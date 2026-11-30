"""Mesh node, frugal tier: a bought junction box and one printed tray.

Frame: box cavity spans x 0..L, y 0..W, z 0..H, lid on +z.
"""
import sys
from pathlib import Path

import yaml
from build123d import Align, Box, Cylinder, Pos, Rot, export_step, export_stl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from factory.core import Result  # noqa: E402
from packs.hardware import checks, render  # noqa: E402

MIN = (Align.MIN, Align.MIN, Align.MIN)


def x_cyl(d, length):
    return Rot(0, 90, 0) * Cylinder(d / 2, length)


def frame(x0, y0, sx, sy, clr=0.4, t=1.6, h=6.0, z=2.0):
    """A low wall round a part's footprint, to locate it on the tray."""
    outer = Pos(x0 - clr - t, y0 - clr - t, z) * Box(sx + 2 * (clr + t), sy + 2 * (clr + t), h, align=MIN)
    return outer - Pos(x0 - clr, y0 - clr, z - 1) * Box(sx + 2 * clr, sy + 2 * clr, h + 2, align=MIN)


def build(spec: dict, out: Path) -> Result:
    lib = yaml.safe_load((ROOT / "packs/hardware/library.yaml").read_text())
    bx, hold, board, mic, sma = (lib[k] for k in ("junction_box_100", "battery_holder_18650", "radio_board",
                                                  "mems_mic", "sma_bulkhead"))
    L, W, H = bx["cavity"]
    w = bx["wall"]
    hold_pos, board_pos = (8, 3.5, 2), (26, 29, 2)
    mic_c, sma_c = (mic["thickness"] / 2, 14, 30), (3, 45, 30)

    box = Pos(-w, -w, -w) * Box(L + 2 * w, W + 2 * w, H + w, align=MIN) - Box(L, W, H + 1, align=MIN)
    box -= Pos(-w / 2, sma_c[1], sma_c[2]) * x_cyl(sma["hole_diameter"], w + 2)      # drilled by hand
    box -= Pos(-w / 2, mic_c[1], mic_c[2]) * x_cyl(2.0, w + 2)                       # drilled by hand

    tray = Pos(2, 1, 0) * Box(L - 4, W - 2, 2, align=MIN)
    tray += frame(hold_pos[0], hold_pos[1], hold["size"][0], hold["size"][1])
    tray += frame(board_pos[0], board_pos[1], board["size"][0], board["size"][1])

    parts = {
        "tray": tray,
        "battery_holder": Pos(*hold_pos) * Box(*hold["size"], align=MIN),
        "radio_board": Pos(*board_pos) * Box(*board["size"], align=MIN),
        "mic": Pos(*mic_c) * x_cyl(mic["diameter"], mic["thickness"]),
        "sma": Pos(*sma_c) * x_cyl(sma["diameter"], sma["thickness"]),
    }
    bought = {k: v for k, v in parts.items() if k != "tray"}
    hits = checks.collisions({"box": box, **parts})
    blocked = checks.removal_blocked({"box": box}, parts, [("radio_board", (0, 0, 1)), ("battery_holder", (0, 0, 1)),
                                                           ("sma", (-1, 0, 0)), ("mic", (0, 0, 1)), ("tray", (0, 0, 1))])
    plastic_g = tray.volume / 1000 * spec["printer"]["density_g_cm3"]
    keys = ["junction_box_100", "battery_holder_18650", "radio_board", "mems_mic", "sma_bulkhead", "antenna_868"]
    m = {
        "collision_count": len(hits),
        "min_part_clearance_mm": checks.min_clearance(bought),
        "blocked_removals": len(blocked),
        "headroom_under_lid_mm": H - max(p.bounding_box().max.Z for p in parts.values()),
        "tray_max_dim_mm": max(checks.bbox_size(tray)),
        "tray_overhang_mm2": checks.overhang_area(tray),
        "printed_part_count": 1,
        "custom_pcb_count": 0,
        "plastic_g": plastic_g,
        "cost_eur": checks.cost(lib, keys, plastic_g * spec["printer"]["filament_eur_per_g"] + 1.0),
        "mass_total_g": plastic_g + sum(lib[k]["mass"] for k in keys),
        "outer_size_mm": [bx["size"][0], bx["size"][1], bx["size"][2]],
        "holes_to_drill": 2,
        **checks.models(spec),
    }
    export_step(tray, str(out / "tray.step")); export_stl(tray, str(out / "tray.stl"))
    cols = {"tray": "#e8e4dc", "battery_holder": "#d9a441", "radio_board": "#3f8f5a", "mic": "#b04a4a", "sma": "#c9b037"}
    img = render.render([(box, "#7d8894", 0.25)] + [(parts[k], c, 1.0) for k, c in cols.items()], out / "assembly.png",
                        "Frugal node: bought box (grey), one printed tray (white), bought electronics")
    (out / "assembly.md").write_text(
        "# Assembly order\n\n1. Drill a 6.5 mm and a 2 mm hole in one short wall of the box, at the marked heights.\n"
        "2. Drop the printed tray into the box.\n3. Glue the microphone over the 2 mm hole, from the inside.\n"
        "4. Fit the antenna connector through the 6.5 mm hole and tighten its nut.\n"
        "5. Press the cell holder and the radio board into their frames on the tray and connect them.\n"
        "6. Screw on the box lid with its gasket.\n")
    notes = [f"collision: {a} x {b} ({v:.1f} mm3)" for a, b, v in hits] + [f"blocked: {n} hits {h}" for n, h, _ in blocked]
    notes += ["The junction box size is a typical value; buy the box first, measure it, then print the tray.",
              "Cost uses unverified list prices and excludes shipping.",
              "The microphone hole has no waterproof membrane in this version."]
    preds = [{"metric": "cost_eur", "value": m["cost_eur"], "measure": "sum of receipts for one node"},
             {"metric": "plastic_g", "value": plastic_g, "measure": "weigh the printed tray"}]
    return Result(m, [out / "tray.step", out / "tray.stl", out / "assembly.md", img], preds, notes)
