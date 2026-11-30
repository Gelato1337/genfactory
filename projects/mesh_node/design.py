"""Mesh node case v0.

Frame: cavity spans x 0..L, y 0..W, z 0..H, opening at +z (print direction).
In use the node hangs from the loop at +x, so the -x wall faces the ground and
carries the antenna connector and the microphone port.
"""
import sys
from pathlib import Path

import yaml
from build123d import (Align, Box, Cylinder, Plane, Polygon, Pos, Rot, export_step,
                       export_stl, extrude)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from factory.core import Result  # noqa: E402
from packs.hardware import checks, render  # noqa: E402

MIN = (Align.MIN, Align.MIN, Align.MIN)
LEDGE_Z, LEDGE_W = 22.0, 3.0          # board shelf height and depth
EAR_R, EAR_OFF = 4.0, 2.2             # screw pilasters outside the long walls
LIP_T, LIP_D, LIP_GAP = 1.2, 1.5, 0.2


def x_cyl(d, length):
    return Rot(0, 90, 0) * Cylinder(d / 2, length)


def build(spec: dict, out: Path) -> Result:
    lib = yaml.safe_load((ROOT / "packs/hardware/library.yaml").read_text())
    w = spec["case"]["wall"]
    L, W, H = spec["case"]["cavity"]
    hold, board, mic, sma = (lib[k] for k in ("battery_holder_18650", "radio_board", "mems_mic", "sma_bulkhead"))

    # ---- positions (the design decisions) ----
    hold_pos = (6.5, (W - hold["size"][1]) / 2, 0)
    board_pos = (L - board["size"][0] - 2, (W - board["size"][1]) / 2, LEDGE_Z)
    mic_c = (mic["thickness"] / 2, 9, 9)                  # flat against the -x wall
    sma_c = (2, 25, 27)                                   # through the -x wall
    ears = [(L / 2, -w - EAR_OFF), (L / 2, W + w + EAR_OFF)]

    # ---- printed body ----
    body = Pos(-w, -w, -w) * Box(L + 2 * w, W + 2 * w, H + w, align=MIN)
    for ex, ey in ears:
        body += Pos(ex, ey, -w) * Cylinder(EAR_R, H + w, align=(Align.CENTER, Align.CENTER, Align.MIN))
    body += Pos(L + w, W / 2 - 7, -w) * Box(12, 14, 4, align=MIN)          # hang tab
    body -= Box(L, W, H + 1, align=MIN)                                     # cavity
    for y0, y1 in ((0, LEDGE_W), (W, W - LEDGE_W)):                         # chamfered shelves
        prof = Plane.YZ * Polygon((y0, LEDGE_Z - 2 - LEDGE_W), (y1, LEDGE_Z - 2), (y1, LEDGE_Z),
                                  (y0, LEDGE_Z), align=None)
        body += Pos(20, 0, 0) * extrude(prof, amount=L - 20, dir=(1, 0, 0))
    body -= Pos(-w / 2, sma_c[1], sma_c[2]) * x_cyl(sma["hole_diameter"], w + 2)
    body -= Pos(-w / 2, mic_c[1], mic_c[2]) * x_cyl(2.0, w + 2)             # sound port
    body -= Pos(L + w + 7, W / 2, -w) * Cylinder(2.5, 10)                   # loop hole
    for ex, ey in ears:
        body -= Pos(ex, ey, H - 12) * Cylinder(1.25, 12.1, align=(Align.CENTER, Align.CENTER, Align.MIN))

    # ---- printed lid (modelled in place; printed upside down) ----
    lid = Pos(-w, -w, H) * Box(L + 2 * w, W + 2 * w, w, align=MIN)
    for ex, ey in ears:
        lid += Pos(ex, ey, H) * Cylinder(EAR_R, w, align=(Align.CENTER, Align.CENTER, Align.MIN))
    lip = Pos(LIP_GAP, LIP_GAP, H - LIP_D) * Box(L - 2 * LIP_GAP, W - 2 * LIP_GAP, LIP_D, align=MIN)
    lip -= Pos(LIP_GAP + LIP_T, LIP_GAP + LIP_T, H - LIP_D - 1) * Box(
        L - 2 * (LIP_GAP + LIP_T), W - 2 * (LIP_GAP + LIP_T), LIP_D + 2, align=MIN)
    lid += lip
    board_top = LEDGE_Z + board["size"][2]
    for px in (board_pos[0] + 12, board_pos[0] + board["size"][0] - 12):    # posts hold the board down
        lid += Pos(px, W / 2, board_top + 0.3) * Cylinder(2, H - board_top - 0.3,
                                                         align=(Align.CENTER, Align.CENTER, Align.MIN))
    for ex, ey in ears:
        lid -= Pos(ex, ey, H - 1) * Cylinder(1.7, w + 2, align=(Align.CENTER, Align.CENTER, Align.MIN))

    # ---- bought parts (library envelopes) ----
    parts = {
        "battery_holder": Pos(*hold_pos) * Box(*hold["size"], align=MIN),
        "radio_board": Pos(*board_pos) * Box(*board["size"], align=MIN),
        "mic": Pos(*mic_c) * x_cyl(mic["diameter"], mic["thickness"]),
        "sma": Pos(*sma_c) * x_cyl(sma["diameter"], sma["thickness"]),
    }

    # ---- checks ----
    hits = checks.collisions({"body": body, "lid": lid, **parts})
    removal = [("radio_board", (0, 0, 1)), ("sma", (-1, 0, 0)), ("mic", (0, 0, 1)), ("battery_holder", (0, 0, 1))]
    blocked = checks.removal_blocked({"body": body}, parts, removal)
    lid_print = Rot(180, 0, 0) * lid
    p = spec["printer"]
    plastic_g = (body.volume + lid.volume) / 1000 * p["density_g_cm3"]
    bought_g = sum(lib[k]["mass"] for k in ("battery_holder_18650", "radio_board", "mems_mic", "sma_bulkhead", "antenna_868"))
    days, wh_day = checks.autonomy_days(spec["power"]["currents_ma"], spec["power"]["volts"],
                                        spec["power"]["battery_wh"], spec["power"]["usable_fraction"])
    m = {
        "collision_count": len(hits),
        "min_part_clearance_mm": checks.min_clearance(parts),
        "blocked_removals": len(blocked),
        "body_max_dim_mm": max(checks.bbox_size(body)),
        "lid_max_dim_mm": max(checks.bbox_size(lid)),
        "body_overhang_mm2": checks.overhang_area(body),
        "lid_overhang_mm2": checks.overhang_area(lid_print),
        "min_wall_mm": min(w, LIP_T),
        "outer_excess_mm": max(s - lim for s, lim in zip(checks.bbox_size(body + lid), spec["case"]["max_outer"])),
        "mass_total_g": plastic_g + bought_g,
        "autonomy_days": days,
        "range_field_1m_m": checks.radio_range_m(spec["radio"], 1.0, forest=False),
        "range_forest_1m_m": checks.radio_range_m(spec["radio"], 1.0, forest=True),
        # reported, not gated
        "plastic_g": plastic_g,
        "energy_wh_per_day": wh_day,
        "outer_size_mm": [round(x, 1) for x in checks.bbox_size(body + lid)],
        "range_field_ground_m": checks.radio_range_m(spec["radio"], 0.1, forest=False),
        "range_field_3m_m": checks.radio_range_m(spec["radio"], 3.0, forest=False),
        "range_forest_3m_m": checks.radio_range_m(spec["radio"], 3.0, forest=True),
    }

    # ---- outputs ----
    export_step(body, str(out / "body.step")); export_stl(body, str(out / "body.stl"))
    export_step(lid, str(out / "lid.step")); export_stl(lid_print, str(out / "lid_print_orientation.stl"))
    colours = {"battery_holder": "#d9a441", "radio_board": "#3f8f5a", "mic": "#b04a4a", "sma": "#c9b037"}
    scene = [(body, "#8fa3b8", 0.28)] + [(parts[k], c, 1.0) for k, c in colours.items()]
    img = render.render(scene + [(Pos(0, 0, 22) * lid, "#8fa3b8", 0.45)], out / "assembly.png",
                        "Mesh node v0: lid lifted. Yellow = cell holder, green = radio board, "
                        "red = microphone, gold = antenna connector")
    (out / "assembly.md").write_text(
        "# Assembly order\n\n1. Glue the microphone flat against the end wall, over the 2 mm port.\n"
        "2. Drop the cell holder onto the floor between the two shelves.\n"
        "3. Push the antenna connector through the end wall and tighten its nut.\n"
        "4. Lay the radio board on the shelves and plug in battery, microphone and antenna.\n"
        "5. Fit the lid (its two posts hold the board down) and drive two M3 x 12 self-tapping screws.\n"
        "6. Thread the hanging line through the loop at the far end.\n")

    predictions = [
        {"metric": "plastic_g", "value": plastic_g, "measure": "weigh the printed body and lid"},
        {"metric": "mass_total_g", "value": m["mass_total_g"], "measure": "weigh the assembled node"},
        {"metric": "energy_wh_per_day", "value": wh_day, "measure": "average current over 24 h with a power profiler"},
        {"metric": "range_field_1m_m", "value": m["range_field_1m_m"], "measure": "distance where packet delivery drops below 90 %, open field, antennas at 1 m"},
        {"metric": "range_forest_1m_m", "value": m["range_forest_1m_m"], "measure": "same in dense forest"},
        {"metric": "range_field_ground_m", "value": m["range_field_ground_m"], "measure": "same with nodes lying on the ground"},
    ]
    notes = [f"collision: {a} x {b} ({v:.1f} mm3)" for a, b, v in hits]
    notes += [f"blocked: {n} hits {h} after {s:.0f} mm" for n, h, s in blocked]
    notes += [
        "All four bought parts are candidate library entries: sizes are typical values, not measured.",
        "Wires are not modelled; the free space is the 21 mm between the end wall and the board.",
        "No slicer is installed, so print time and supports come from a geometric overhang check only.",
        "No seal against rain in v0; this version is for fit checks and dry tests.",
    ]
    return Result(m, [out / f for f in ("body.step", "body.stl", "lid.step", "lid_print_orientation.stl",
                                        "assembly.md")] + [img], predictions, notes)
