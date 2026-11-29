"""
webapp/tests/test_machinability_contract.py

Regression test for the feature -> machining contract that the uploaded-STEP
report exposed:

  1. Every detected feature is either an operation or an exclusion with a
     category. Nothing is dropped silently.
  2. A feature whose measured depth is 0.0 mm (a face group that never bounded
     the feature along its approach axis) is NOT turned into a zero-depth
     drilling/pocketing operation. Those operations used to be emitted and
     counted as "machined" while removing no material.
  3. When there are no operations, strategies are reported as unavailable and
     carry no numbers - never as 0 tool changes / 0.0 mm / 0.00 min.
  4. The digital twin reports "empty" rather than "pass"/"review" over a program
     that does not exist.
  5. The toolpath handed to the 3D viewer is empty exactly when the plan is
     empty, which is what gates the simulation Play control.

Run:  python webapp/tests/test_machinability_contract.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "webapp"))

from backend.pipeline_service import run_pipeline_analysis as run  # noqa: E402

CATEGORIES = {
    "machinable", "unsupported_setup", "no_approach",
    "unsupported_feature_type", "tool_incompatible", "too_deep", "unmeasurable",
}

APPROVAL_STATES = {"auto_approved", "approved", "pending_review", "rejected", "excluded"}

failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def contract(result, label, expect_machinable):
    print(f"\n== {label}")
    feats = result["features"]
    summary = result["summary"]

    check(all("machinability" in f for f in feats),
          "every feature carries a machinability record")
    cats = {f["machinability"]["category"] for f in feats}
    check(cats <= CATEGORIES, f"all categories known ({sorted(cats)})")
    check(sum(summary["by_category"].values()) == summary["found"],
          "category counts add up to the feature count")
    check(summary["machined"] <= summary["by_category"].get("machinable", 0),
          "machined count never exceeds the machinable category count")

    # Approval is a separate question from geometry: a geometrically machinable
    # feature may still be pending expert review and therefore absent from the
    # program. "Machined" means "in the approved program", never "has an operation".
    check(all("approval" in f for f in feats),
          "every feature carries an approval record")
    states = {f["approval"]["state"] for f in feats}
    check(states <= APPROVAL_STATES, f"all approval states known ({sorted(states)})")
    appr = summary["approval"]
    check(sum(appr.values()) == summary["found"],
          "approval states add up to the feature count")
    check(summary["machined"] == appr.get("approved", 0) + appr.get("auto_approved", 0),
          "machined count equals the approved feature count")
    check(all(f["approval"]["in_program"] == (f["approval"]["state"] in
                                              ("approved", "auto_approved"))
              for f in feats), "in_program agrees with the approval state")
    check(all(not f["approval"]["in_program"] for f in feats
              if not f["machinability"]["feasible"]),
          "no geometrically excluded feature is in the program")

    bad = [f for f in feats
           if f["machinability"]["feasible"] and (f.get("depth") or 0) <= 1e-6]
    check(not bad, f"no machinable feature has 0.0 mm depth ({len(bad)} found)")

    available = [s for s in result["strategies"].values() if s.get("available")]
    if expect_machinable:
        check(summary["machined"] > 0, f"features machined ({summary['machined']})")
        # The program must contain exactly the approved operations.
        for s in result["strategies"].values():
            if s.get("available"):
                check(s["approved_operations"] == len(s["sequence"]),
                      f"strategy {s['key']} sequence is entirely approved operations")
        check((result["verification"].get("approval") or {}).get("established") is True,
              "digital twin establishes approval from the program markers")
        check(len(available) == 4, "all four strategies have a program")
        for s in available:
            check(isinstance(s["est_minutes"], (int, float)) and s["est_minutes"] > 0,
                  f"strategy {s['key']} reports a real cycle time ({s['est_minutes']} min)")
        check(len(result["toolpath"]["cuts"]) > 0, "toolpath has cutting moves (Play enabled)")
        check(result["verification"]["status"] != "empty", "digital twin inspected a program")
    else:
        check(summary["machined"] == 0, "nothing claimed as machined")
        check(len(available) == 0, "no strategy claims a program")
        for s in result["strategies"].values():
            check(s["available"] is False and s["est_minutes"] is None
                  and s["tool_changes"] is None and s["travel_mm"] is None,
                  f"strategy {s['key']} reports unavailable, not zeros")
            check(bool(s.get("reason")), f"strategy {s['key']} explains why")
        check(result["toolpath"]["cuts"] == [] and result["toolpath"]["rapids"] == [],
              "toolpath is empty (Play must be disabled)")
        check(result["verification"]["status"] == "empty",
              "digital twin says empty, not pass/review")
        check(result["optimizer"]["available"] is False,
              "optimizer reports it could not run")
        check(result["gcode"]["line_count"] == 0, "no G-code was written")


# 1. Bundled part: the full pipeline must still work end to end.
contract(run(str(ROOT / "data/raw/part6_plate.step")), "bundled part6_plate", True)

# 2. External assembly whose +Z face groups are single floor faces (the uploaded
#    file's failure mode): must be reported as unavailable, not as zeros.
contract(run(str(ROOT / "ext_step/as1-oc-214.stp")), "external as1-oc-214", False)

# 3. Small external part with non-library drill sizes.
contract(run(str(ROOT / "ext_step/valve.stp")), "external valve", False)

# 4. External AP214 whose recognised groups are counterbores that open on the
#    stock BOTTOM face: every grouped plane in those features faces -Z and no
#    grouped face reaches the stock top (feature z max 33 mm, stock z max 80 mm).
#    That is a second-setup part, so it must be reported as unsupported setup
#    rather than cut with a +Z path that would remove material above the hole.
contract(run(str(ROOT / "ext_step/as1-ac-214.stp")), "external as1-ac-214", False)

print("\n" + "=" * 60)
if failures:
    print(f"MACHINABILITY CONTRACT FAILED ({len(failures)} checks)")
    for f in failures:
        print("  -", f)
    raise SystemExit(1)
print("MACHINABILITY CONTRACT PASSED")
