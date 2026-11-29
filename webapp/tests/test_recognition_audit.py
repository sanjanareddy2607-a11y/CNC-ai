"""
webapp/tests/test_recognition_audit.py

Checks that the feature-recognition audit measures what it claims, on real parts,
and that it never changes the prediction to make the count look better.

  * unique_features equals the feature count handed to the planner
  * every shared face really is listed in two or more features
  * a "stock-like" group really does span the stock box
  * per-solid feature counts add up to the total
  * a multi-solid file is reported as out-of-distribution
  * no feature is dropped: machinable + unsupported + invalid == unique

Run:  python webapp/tests/test_recognition_audit.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "src"))

from backend.pipeline_service import run_pipeline_analysis  # noqa: E402

failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def audit_part(path, label):
    print(f"\n== {label}")
    r = run_pipeline_analysis(path, 1.2, f"audit_{label}")
    audit = r["part"]["recognition"]
    feats = r["features"]
    stock = r["part"]["bbox"]

    print(f"   raw candidates {audit['raw_candidates']}, unique {audit['unique_features']}, "
          f"duplicates {audit['duplicate_count']}, shared faces {audit['shared_face_count']}")
    print(f"   machinable {len(audit['machinable'])}, unsupported {len(audit['unsupported'])}, "
          f"invalid geometry {len(audit['invalid_geometry'])}, uncertain {len(audit['uncertain_predictions'])}")
    print(f"   face accounting {audit['faces']}")
    for f in audit["findings"]:
        print(f"   finding: {f}")

    check(audit["unique_features"] == len(feats),
          "unique_features equals the feature list actually used")
    check(len(audit["machinable"]) + len(audit["unsupported"]) + len(audit["invalid_geometry"])
          == audit["unique_features"],
          "every feature is classified (machinable / unsupported / invalid)")

    # shared faces must genuinely appear in more than one feature
    owner = {}
    for f in feats:
        for fi in f["faces"]:
            owner.setdefault(fi, []).append(f["id"])
    shared_ok = all(len(owner[int(k)]) > 1 for k in audit["shared_faces"])
    check(shared_ok, f"all {audit['shared_face_count']} shared faces belong to 2+ features")

    # stock-like groups must span the stock box
    span_ok = True
    for idx in audit["stock_like_groups"]:
        bb = feats[idx]["bbox"]
        sx, sy, sz = (stock["xmax"] - stock["xmin"], stock["ymax"] - stock["ymin"],
                      stock["zmax"] - stock["zmin"])
        if not (bb[3] - bb[0] >= sx * 0.98 and bb[4] - bb[1] >= sy * 0.98
                and bb[5] - bb[2] >= sz * 0.98):
            span_ok = False
    check(span_ok, "stock-like groups really do span the stock box")

    per_solid_total = sum(v["features"] for v in audit["per_solid"].values())
    check(per_solid_total == audit["unique_features"],
          f"per-solid feature counts add up ({per_solid_total})")

    asm = r["part"]["assembly"]
    check(asm["solid_count"] == r["part"]["diagnostics"]["solid_count"]
          or asm["solid_count"] == 0,
          "solid inventory agrees with the STEP diagnostics")
    if asm["solid_count"] > 1:
        check(audit.get("out_of_distribution") is True,
              "multi-solid file is reported as outside the training distribution")
        check(asm["interpretation"]["uncertain"] is True,
              "workpiece interpretation is reported as uncertain for an assembly")
    # Per-solid inference is now the default for a multi-solid file; the flag must
    # say so and the report must show that no edge crosses a body boundary.
    if asm["solid_count"] > 1:
        check(asm["per_solid_gnn"] is True,
              "per-solid GNN is applied and reported for a multi-solid file")
        check((asm.get("per_solid_inference") or {}).get("cross_solid_edges") == 0,
              "no merged graph edge crosses a solid boundary")
    else:
        check(asm["per_solid_gnn"] is False,
              "a single-solid file keeps the single-graph inference path")

    # the count must not have been reduced to look better
    check(audit["unique_features"] <= audit["raw_candidates"] + audit["split_subfeatures"],
          "unique features are explained by raw groups plus split sub-features")
    return r


audit_part("data/raw/part6_plate.step", "part6")
audit_part("ext_step/as1-oc-214.stp", "as1_oc")

print("\n" + "=" * 64)
if failures:
    print(f"RECOGNITION AUDIT TEST FAILED ({len(failures)})")
    for f in failures:
        print("  -", f)
    raise SystemExit(1)
print("RECOGNITION AUDIT TEST PASSED")
