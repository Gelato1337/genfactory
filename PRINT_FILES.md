# Files ready to print

Nothing here has been sliced, printed or sewn yet. Every bought-part size is a typical value, not a measured one,
so measure the real parts before printing anything that has to fit them.

## 3D parts (STL to print, STEP to edit)

| Device | Print these | Notes |
|---|---|---|
| Mesh node, first version | `projects/mesh_node/out/body.stl`, `lid_print_orientation.stl` | Case for holder, board, mic and antenna connector. |
| Mesh node, frugal | `projects/mesh_node_frugal/out/tray.stl` | One tray that drops into a bought 100 x 68 x 50 mm junction box. |
| Mesh node, full custom | `projects/mesh_node_custom/out/shell.stl`, `cap.stl` | Meant for a nylon print service; both also fit a 150 mm printer. |

Suggested settings for the home printer: 0.2 mm layers, 4 walls, 40 % infill, no supports.

## Sewing patterns (A4, print at 100 % scale, check the 5 cm square)

| Garment | Pattern | Artwork | Sewing order |
|---|---|---|---|
| Eye and forest T-shirt | `projects/eye_forest_tee/out/pattern_A4_tiled.pdf` | `out/print_body.png`, `print_sleeve.png` | `out/sewing.md` |
| Contour jumper | `projects/contour_jumper/out/pattern_A4_tiled.pdf` | `out/print_body.png`, `print_sleeve.png` | `out/sewing.md` |

Body measurements in both are placeholders: edit `body:` in each `spec.yaml` and rerun before cutting fabric.
