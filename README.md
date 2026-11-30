# genfactory

Design-as-code for physical things, with gates. One neutral core, one pack per domain.

```
factory/            core: spec, freeze, gates, evidence report
packs/hardware/     parts library, geometry checks, power and radio models, renders
packs/garment/      pattern drafting, seam checks, artwork, cloth drape, pattern exports, fabric library
projects/<name>/    spec.yaml (requirements + pass criteria), design.py, out/
```

## Setup

Python 3.12 and these packages: `build123d numpy pyyaml shapely matplotlib pillow mujoco`.

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python build123d numpy pyyaml shapely matplotlib pillow mujoco
```

## Run

```
.venv/bin/python -m factory run projects/eye_forest_tee
.venv/bin/python -m factory run projects/mesh_node
.venv/bin/python -m factory freeze projects/<name>    # human sign-off on the spec
```

`run` builds the design, evaluates every criterion in stage order and writes
`out/gate_report.json` with metrics, predictions and notes. Once a spec is
frozen, editing it makes `run` refuse until a human freezes it again.

## Examples

Garments (A4 tiled pattern, artwork print sheets, sewing order, drape render in `out/`):

- `eye_forest_tee`: black T-shirt with rust line art.
- `contour_jumper`: black hooded jumper with op-art contour patches.

Hardware (STL and STEP in `out/`):

- `mesh_node`: printed two-part case for a LoRa sensor node.
- `mesh_node_frugal`: bought junction box plus one printed tray.
- `mesh_node_custom`: sealed pod, shell and cap.

`PRINT_FILES.md` lists every printable file.

## Status

All examples pass their gates. Nothing has been sliced, printed or sewn. Bought-part
sizes are typical values, not measured, and body measurements are placeholders.

## Not built yet

MCP server wrapper, slicer check, wiring and firmware, the measurement side of the
prediction ledger.
