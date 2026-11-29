"""Checks the no-approved-program fallback: proposed toolpath, proposed metrics,
twin scope label, and recovery when an operation is approved again.

Uses a temporary approval log so the real results/approvals file is untouched.
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "webapp")):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend import approval_gate as gate  # noqa: E402
from backend.pipeline_service import run_pipeline_analysis, apply_approval  # noqa: E402

tmpdir = Path(tempfile.mkdtemp(prefix="cnc_approvals_"))
gate.APPROVAL_DIR = tmpdir
gate.APPROVAL_FILE = tmpdir / "approvals.jsonl"


def check(label, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + label + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)


def main():
    r = run_pipeline_analysis(str(ROOT / "data/raw/part6_plate.step"))
    check("initial program is executable", r["gcode"]["available"])
    check("initial toolpath source", r["toolpath_source"] == "approved", r["toolpath_source"])
    check("initial twin ran", r["verification"]["status"] in ("pass", "review"),
          r["verification"]["status"])

    ids = [f["id"] for f in r["features"] if f["approval"]["approvable"]]
    check("features are approvable", len(ids) > 0, str(len(ids)))

    for fid in ids:
        r = apply_approval(r["gcode"]["job_id"], [fid], "reject")

    check("no executable program after rejecting all", not r["gcode"]["available"])
    check("all strategies unavailable",
          all(v["available"] is False for v in r["strategies"].values()))
    check("proposed toolpath parsed", r["toolpath_source"] == "proposed",
          str(r["toolpath_source"]))
    check("proposed toolpath has cuts", len(r["toolpath_proposed"]["cuts"]) > 0,
          str(len(r["toolpath_proposed"]["cuts"])))
    check("proposed program preview present", len(r["gcode"].get("proposed_text", "")) > 0)
    d = r["strategies"]["D"]
    check("proposed metrics measured", d.get("proposed_est_minutes") is not None
          and d.get("proposed_tool_changes") is not None,
          f"{d.get('proposed_est_minutes')} min / {d.get('proposed_tool_changes')} changes")
    check("no fabricated executable metrics",
          d.get("est_minutes") is None and d.get("travel_mm") is None)
    check("twin status is empty", r["verification"]["status"] == "empty")
    pp = r["verification"].get("proposed_program") or {}
    check("twin labels proposed scope", pp.get("scope") == "proposed_only_not_approved",
          str(pp.get("scope")))

    r = apply_approval(r["gcode"]["job_id"], [ids[0]], "approve")
    check("approving one operation restores a program", r["gcode"]["available"])
    check("toolpath switches back to approved", r["toolpath_source"] == "approved",
          str(r["toolpath_source"]))
    print("\nall proposed-fallback checks passed")


if __name__ == "__main__":
    main()
