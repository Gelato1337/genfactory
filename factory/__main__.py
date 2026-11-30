"""Usage:
  python -m factory run projects/mesh_node
  python -m factory freeze projects/mesh_node     (human sign-off on the spec)
"""
import sys
from pathlib import Path

from .core import freeze, print_report, run

if len(sys.argv) != 3 or sys.argv[1] not in ("run", "freeze"):
    raise SystemExit(__doc__)
project = Path(sys.argv[2])
if sys.argv[1] == "freeze":
    print("frozen", freeze(project))
else:
    rep = run(project)
    print_report(rep)
    sys.exit(0 if rep["passed"] else 1)
