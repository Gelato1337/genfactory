"""Domain-neutral core: spec, freeze, gates, evidence.

A project folder holds:
  spec.yaml   requirements and pass criteria (human freezes it)
  design.py   design as code; exposes build(spec, out_dir) -> Result
  out/        everything generated, including gate_report.json

A criterion is {id, stage, metric, op, value}. Stages are evaluated in the
order listed in the spec; a stage is blocked until every earlier one passes.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

OPS = {
    "<=": lambda a, b: a <= b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "between": lambda a, b: b[0] <= a <= b[1],
}


@dataclass
class Result:
    """What a design's build() returns."""
    metrics: dict                                      # name -> number / bool
    artifacts: list = field(default_factory=list)      # files written
    predictions: list = field(default_factory=list)    # to compare with a real build
    notes: list = field(default_factory=list)          # things a human must know


def spec_hash(project: Path) -> str:
    return hashlib.sha256((project / "spec.yaml").read_bytes()).hexdigest()


def freeze(project: Path) -> str:
    """Human sign-off: pins the spec so criteria cannot drift afterwards."""
    h = spec_hash(project)
    (project / "spec.lock").write_text(h + "\n")
    return h


def frozen_state(project: Path) -> str:
    lock = project / "spec.lock"
    if not lock.exists():
        return "draft"
    return "frozen" if lock.read_text().strip() == spec_hash(project) else "changed"


def load_design(project: Path):
    s = importlib.util.spec_from_file_location(f"design_{project.name}", project / "design.py")
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


def evaluate(spec: dict, metrics: dict) -> list:
    rows, blocked = [], False
    for stage in spec["stages"]:
        stage_ok = True
        for c in (c for c in spec["criteria"] if c["stage"] == stage):
            got = metrics.get(c["metric"])
            if blocked:
                status = "blocked"
            elif got is None:
                status = "missing"
            else:
                status = "pass" if OPS[c["op"]](got, c["value"]) else "FAIL"
            stage_ok &= status == "pass"
            rows.append({**c, "got": got, "status": status})
        blocked |= not stage_ok
    return rows


def run(project: Path) -> dict:
    project = project.resolve()
    spec = yaml.safe_load((project / "spec.yaml").read_text())
    state = frozen_state(project)
    if state == "changed":
        raise SystemExit("spec.yaml changed after freeze; a human must re-freeze it")
    out = project / "out"
    out.mkdir(exist_ok=True)
    res: Result = load_design(project).build(spec, out)
    rows = evaluate(spec, res.metrics)
    report = {
        "project": project.name,
        "spec_state": state,
        "spec_sha256": spec_hash(project),
        "passed": all(r["status"] == "pass" for r in rows),
        "criteria": rows,
        "metrics": res.metrics,
        "predictions": res.predictions,
        "notes": res.notes,
        "artifacts": [str(Path(a).relative_to(project)) for a in res.artifacts],
    }
    (out / "gate_report.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def fmt(v):
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, (int, float)):
        return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"
    return str(v)


def print_report(rep: dict) -> None:
    print(f"\n{rep['project']}  (spec: {rep['spec_state']})")
    for r in rep["criteria"]:
        print(f"  {r['status']:8} {r['stage']:8} {r['id']:28} "
              f"{fmt(r['got']):>8} {r['op']} {r['value']}")
    print("  => " + ("ALL GATES PASS" if rep["passed"] else "NOT PASSED"))
    for n in rep["notes"]:
        print(f"  note: {n}")
