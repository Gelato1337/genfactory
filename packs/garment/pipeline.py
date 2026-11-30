"""Shared build for printed knit tops: draft, check, artwork, drape, exports."""
from pathlib import Path

import yaml

from factory.core import Result
from packs.garment import artwork, drape, export, tee

ROOT = Path(__file__).resolve().parents[2]


def build_garment(spec: dict, out: Path) -> Result:
    fabric = yaml.safe_load((ROOT / "packs/garment/fabrics.yaml").read_text())[spec["fabric"]]
    body, d = spec["body"], spec["design"]
    dr = tee.draft(body, d)
    m = tee.metrics(dr, body, d, fabric)
    P, I = dr["pieces"], dr["info"]
    art = getattr(artwork, d["artwork"])(I["hw"], d["length"], I["b"], d["sleeve_length"],
                                         ink=d["ink"], base=d["colour"])

    pdf, n_pages = export.write_tiled_pdf(P, out / "pattern_A4_tiled.pdf")
    m["a4_pages"] = n_pages
    artifacts = [pdf, export.write_svg(P, fabric["width_cm"], out / "pattern_full_size.svg"),
                 export.write_layout_png(P, fabric["width_cm"], out / "cutting_layout.png", art=art,
                                         title="Pieces with print placement, laid out on the fabric"),
                 export.write_sewing_generic(dr, d, m, fabric, out / "sewing.md", spec["name"])]
    artifacts += export.write_print_sheets(art, out)

    cloth = drape.build(dr, body)
    X, dm = drape.simulate(cloth)
    m.update({f"drape_{k}": v for k, v in dm.items()})
    artifacts += [drape.render(X, cloth["T"], cloth["caps"], out / "drape.png", art=art, flat=cloth["flat"],
                               panel=cloth["panel"], views=((8, -90), (10, -55), (10, 90)),
                               titles=("front", "three-quarter", "back")),
                  drape.write_obj(X, cloth["T"], out / "drape.obj")]

    predictions = [
        {"metric": "chest_flat_cm", "value": m["garment_chest_cm"] / 2,
         "measure": "lay the sewn garment flat, measure across at the underarms"},
        {"metric": "fabric_length_cm", "value": m["fabric_length_cm"], "measure": "fabric length actually used"},
    ]
    notes = [
        "Body measurements are placeholders; replace them before cutting real fabric.",
        f"Fabric '{spec['fabric']}' is a candidate entry: stretch and width are typical values, not measured.",
        "The drape is a coarse in-house simulation and leaves out the hood, cuffs, hem band and neckband.",
    ]
    if "hood" in P:
        notes.append("The hood shape is a generic two-piece hood that has not been sewn or fitted.")
    return Result(m, artifacts, predictions, notes)
