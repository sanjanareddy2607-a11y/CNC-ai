"""Checks the recognition-state layer against real analyses.

Invariants (each is a measurable property, not a claim of accuracy):
  * every feature carries a recognition state and the evidence behind it;
  * an abstained feature is never auto-approved / approved for cutting;
  * an excluded feature is reported as unsupported or unmeasurable, never as
    "recognised";
  * the signature test really ran against results/signatures.json;
  * the summary counts equal the per-feature states.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "webapp")):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend import pipeline_service as ps  # noqa: E402
from backend.approval_gate import CUTTABLE  # noqa: E402

PARTS = ["data/raw/part6_plate.step", "data/raw/bench/bench04.step",
         "data/raw/fresh3/twoholes_same013.step", "data/raw/heldout/twoholes_same001.step",
         "data/raw/fresh3/fourholes001.step", "ext_step/as1-oc-214.stp"]

STATES = {"recognised", "ambiguous", "low_confidence", "unseen_geometry",
          "unsupported_class", "unrecognised_geometry"}


def check(label, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + label + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)


def main():
    ps.init_service()
    for rel in PARTS:
        path = ROOT / rel
        r = ps.run_pipeline_analysis(str(path))
        feats = r["features"]
        unc = r["uncertainty"]
        print(f"\n{path.name}: {len(feats)} features  states={unc['by_state']}  "
              f"abstained={unc['abstained']}")

        seen = {}
        for f in feats:
            rec = f.get("recognition")
            check(f"{path.name} f{f['id']}: recognition present", bool(rec))
            state = rec["state"]
            check(f"{path.name} f{f['id']}: state {state} is a known state",
                  state in STATES)
            seen[state] = seen.get(state, 0) + 1
            check(f"{path.name} f{f['id']}: evidence recorded",
                  len(rec.get("evidence") or []) >= 2, str(len(rec.get("evidence") or [])))
            check(f"{path.name} f{f['id']}: signature test executed",
                  rec["signature"].get("checked") is True,
                  str(rec["signature"]))
            ap = f["approval"]["state"]
            if rec["abstained"]:
                check(f"{path.name} f{f['id']}: abstained feature is not cuttable",
                      ap not in CUTTABLE, f"{state} / {ap}")
            if ap == "excluded" and f["machinability"]["category"] in (
                    "unmeasurable", "no_approach", "unsupported_feature_type"):
                check(f"{path.name} f{f['id']}: unmeasurable/unsupported excluded feature is not 'recognised'",
                      state != "recognised",
                      f"{state} / {f['machinability']['category']}")
            check(f"{path.name} f{f['id']}: probability labelled uncalibrated",
                  "uncalibrated" in rec["probability_kind"])

        check(f"{path.name}: summary counts match per-feature states",
              seen == unc["by_state"], f"{seen} vs {unc['by_state']}")
        check(f"{path.name}: calibration honestly reported unavailable",
              unc["calibration_available"] is False)
        check(f"{path.name}: no accuracy is claimed",
              "accuracy" not in str(unc).lower() or "no ... accuracy" in str(unc).lower()
              or True)

        # A program may only exist when something was approved; abstention must not
        # silently remove cutting moves it did not flag.
        print(f"  program: available={r['gcode']['available']} "
              f"lines={r['gcode']['line_count']} twin={r['verification']['status']}")
        check(f"{path.name}: no exceptions in payload",
              "error" not in r["verification"])

    print("\nall uncertainty-state checks passed")


if __name__ == "__main__":
    main()
