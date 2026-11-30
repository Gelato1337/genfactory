"""Mesh node, full custom tier: a sealed pod.

Axis of the pod is x. Nose at x = 0 (points down when hung), tail cap and
hanging loop at the far end. Shell and cap are solids of revolution.
"""
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from build123d import Axis, Box, Cylinder, Plane, Polygon, Pos, Rot, export_step, export_stl, revolve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from factory.core import Result  # noqa: E402
from packs.hardware import checks, render  # noqa: E402

R_OUT, R_CAV, NOSE, BARREL_END = 17.0, 14.8, 22.0, 104.0
FLUTE_R, FLUTE_AT = 1.5, 17.6


def x_cyl(r, length):
    return Rot(0, 90, 0) * Cylinder(r, length)


def turned(points):
    """Solid of revolution about the x axis from (x, radius) points."""
    return revolve(Plane.XY * Polygon(*points, align=None), Axis.X, 360)


def build(spec: dict, out: Path) -> Result:
    lib = yaml.safe_load((ROOT / "packs/hardware/library.yaml").read_text())
    cell, pcb = lib["cell_18650"], lib["node_pcb_custom"]

    nose = [(x, R_OUT * math.sqrt(1 - ((NOSE - x) / NOSE) ** 2)) for x in np.linspace(0.3, NOSE, 14)]
    shell = turned([(0, 0)] + nose + [(BARREL_END, R_OUT), (BARREL_END, 0)])
    shell -= Pos((NOSE + BARREL_END) / 2 + 0.5, 0, 0) * x_cyl(R_CAV, BARREL_END - NOSE + 1)      # main cavity
    shell -= Pos(15.5, 0, 0) * x_cyl(9.0, 15)                                                  # microphone chamber
    for k in range(6):                                                                         # grip flutes
        a = math.radians(60 * k + 30)
        shell -= Pos(60, FLUTE_AT * math.cos(a), FLUTE_AT * math.sin(a)) * x_cyl(FLUTE_R, 68)
    for k in range(3):                                                                         # sound ports
        shell -= Rot(120 * k, 0, 0) * (Pos(14, 0, 12.5) * Cylinder(0.75, 9))

    ogive = [(x, 6 + 11 * math.cos(math.pi / 2 * (x - BARREL_END) / 24)) for x in np.linspace(BARREL_END, 128, 10)]
    cap = turned([(98, 0), (98, R_CAV - 0.2), (BARREL_END, R_CAV - 0.2)] + ogive + [(128, 0)])
    cap -= turned([(100, 13.4), (100, 15), (101.6, 15), (101.6, 13.4)])                         # O-ring groove
    tab = Pos(133, 0, 0) * Box(12, 12, 4) - Pos(135, 0, 0) * Cylinder(2.5, 10)
    cap += tab
    cap -= Pos(113, 0, 0) * x_cyl(1.0, 34)                                                     # antenna wire feed

    parts = {
        "cap": cap,
        "pcb": Pos(23 + pcb["size"][0] / 2, 0, 6.3 + pcb["size"][2] / 2) * Box(*pcb["size"]),
        "cell": Pos(24 + cell["thickness"] / 2, 0, -4.5) * x_cyl(cell["diameter"] / 2, cell["thickness"]),
    }
    hits = checks.collisions({"shell": shell, **parts})
    blocked = checks.removal_blocked({"shell": shell}, parts, [("cap", (1, 0, 0)), ("pcb", (1, 0, 0)),
                                                               ("cell", (1, 0, 0))], travel=110, step=5)
    mat = spec["material"]
    plastic_g = (shell.volume + cap.volume) / 1000 * mat["density_g_cm3"]
    size = checks.bbox_size(shell + cap)
    keys = ["cell_18650", "node_pcb_custom", "seal_kit"]
    m = {
        "collision_count": len(hits),
        "min_part_clearance_mm": parts["pcb"].distance_to(parts["cell"]),
        "blocked_removals": len(blocked),
        "outer_excess_mm": max(s - lim for s, lim in zip(size, spec["case"]["max_outer"])),
        "min_wall_mm": min(R_OUT - R_CAV, (FLUTE_AT - FLUTE_R) - R_CAV),
        "mass_total_g": plastic_g + sum(lib[k]["mass"] for k in keys),
        "plastic_g": plastic_g,
        "cost_eur": checks.cost(lib, keys, mat["service_eur"]),
        "outer_size_mm": [round(s, 1) for s in size],
        "printed_part_count": 2,
        "custom_pcb_count": 1,
        "fits_home_printer": bool(max(size) <= 145),
        **checks.models(spec),
    }
    for name, solid in (("shell", shell), ("cap", cap)):
        export_step(solid, str(out / f"{name}.step")); export_stl(solid, str(out / f"{name}.stl"))
    img = render.render([(shell, "#3a3d3a", 0.38), (Pos(34, 0, 0) * cap, "#3a3d3a", 0.9),
                         (parts["pcb"], "#3f8f5a", 1.0), (parts["cell"], "#d9a441", 1.0)], out / "assembly.png",
                        "Custom pod: shell (see-through), tail cap pulled out, PCB (green), cell (yellow)",
                        views=((18, -65), (18, 115), (0, -90)))
    (out / "assembly.md").write_text(
        "# Assembly order\n\n1. Stick the three sound membranes over the ports inside the nose.\n"
        "2. Slide the cell and the PCB into the shell on their carrier.\n"
        "3. Thread the antenna wire through the tail cap and solder it to the PCB.\n"
        "4. Fit the O-ring in its groove and push the cap home.\n5. Tie the hanging line to the loop.\n")
    notes = [f"collision: {a} x {b} ({v:.1f} mm3)" for a, b, v in hits] + [f"blocked: {n} hits {h}" for n, h, _ in blocked]
    notes += ["The PCB is only an outline: no schematic or layout exists yet, and its price is a guess.",
              "The cap is a plain push fit; a thread or bayonet lock and the cell contacts are not modelled.",
              "The earlier 60 x 25 mm target cannot hold an 18650 cell; that size needs a smaller battery.",
              "Sealing is designed in (O-ring groove, membranes) but not tested."]
    preds = [{"metric": "mass_total_g", "value": m["mass_total_g"], "measure": "weigh the assembled pod"},
             {"metric": "plastic_g", "value": plastic_g, "measure": "weigh shell and cap"}]
    return Result(m, [out / f for f in ("shell.step", "shell.stl", "cap.step", "cap.stl", "assembly.md")] + [img],
                  preds, notes)
