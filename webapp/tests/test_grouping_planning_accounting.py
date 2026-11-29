"""
webapp/tests/test_grouping_planning_accounting.py

Regression tests for:
  1. Geometry extraction & measurement (approach detection, single-planar-face
     false-pocket prevention, conical/toroidal/oblique handling).
  2. Feature grouping (splitting >=3-radius coaxial stacks, preserving 1-radius
     and 2-radius counterbored holes, radius-aware cylinder fragment merging).
  3. Machining planning for rectangular slots and steps + G-code + digital twin.
  4. Dashboard accounting invariants and repeatability.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "src"))

from m1_cad_reader import get_faces, face_info  # noqa: E402
from m2_graph_builder import build_graph  # noqa: E402
from m2c_canonical import canonical_axes  # noqa: E402
from m4_feature_grouper import (  # noqa: E402
    extract_features,
    find_approach,
    merge_cylinder_fragments,
    split_multi_radius_group,
)
from m5_process_planner import plan_operations_detailed, TOOLS_BY_ID  # noqa: E402
from m6_gcode_writer import write_gcode  # noqa: E402
from backend.gcode_verify import verify_gcode  # noqa: E402
from backend.pipeline_service import run_pipeline_analysis  # noqa: E402

failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


print("\n== 1. Single-planar-face false-pocket & approach detection")
# Build a simple box and check a single +Z planar face predicted as pocket (14)
box = BRepPrimAPI_MakeBox(40.0, 40.0, 20.0).Shape()
_, box_faces = get_faces(box)
box_infos = [face_info(f) for f in box_faces]
g_box = canonical_axes(build_graph(box, face_infos=box_infos))
probs_box = np.zeros((len(box_faces), 25), dtype=np.float32)
probs_box[:, 24] = 0.99  # stock
top_idx = max(range(len(box_faces)), key=lambda i: box_infos[i]["dir"][2])
probs_box[top_idx, 24] = 0.01
probs_box[top_idx, 14] = 0.99  # force single planar face to class 14 (pocket)
feats_box = extract_features(box_faces, probs_box, g_box, infos=box_infos)
check(len(feats_box) == 1, "single planar face extracted as 1 feature")
check(feats_box[0].get("machining_family") is None,
      "single planar face is NOT classified as pocket")
check("depth" not in feats_box[0],
      "single planar face does NOT fabricate 0.0 mm depth")

# Conical approach detection (synthesised info)
cone_infos = [
    {"type": 2, "area": 12.0, "dir": (0.0, 0.0, 1.0), "radius": 0.0},
    {"type": 2, "area": 12.0, "dir": (0.0, 0.0, 1.0), "radius": 0.0},
]
check(find_approach(cone_infos) == "+Z", "axis-aligned cones yield +Z approach")
oblique_infos = [
    {"type": 1, "area": 20.0, "dir": (0.707, 0.0, 0.707), "radius": 4.0},
]
check(find_approach(oblique_infos) is None, "oblique cylinder yields None approach")


print("\n== 2. Grouping: multi-radius coaxial stack vs legitimate counterbore")
# Build a stepped 4-radius coaxial bore stack (12+ faces) in a block
blk = BRepPrimAPI_MakeBox(60.0, 60.0, 40.0).Shape()
c1 = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30, 30, 30), gp_Dir(0, 0, 1)), 14.0, 12.0).Shape()
c2 = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30, 30, 20), gp_Dir(0, 0, 1)), 11.0, 12.0).Shape()
c3 = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30, 30, 10), gp_Dir(0, 0, 1)), 8.0, 12.0).Shape()
c4 = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30, 30, 0), gp_Dir(0, 0, 1)), 4.0, 12.0).Shape()
part_stack = BRepAlgoAPI_Cut(
    BRepAlgoAPI_Cut(
        BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(blk, c1).Shape(), c2).Shape(), c3
    ).Shape(),
    c4,
).Shape()
_, s_faces = get_faces(part_stack)
s_infos = [face_info(f) for f in s_faces]
cyl_ids = [i for i, inf in enumerate(s_infos) if inf["type"] == 1]
# Duplicate/pad with planar faces from the stack to exceed 12 faces as in weldment stacks
stack_comp = sorted(set(cyl_ids + [i for i, inf in enumerate(s_infos) if inf["type"] == 0 and len(cyl_ids) < 12][:4]))
# If OCC creates 1 cylinder face per cylinder, add a second coaxial cylinder cut or test with >=6 cyls
c5 = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30, 30, 5), gp_Dir(0, 0, 1)), 6.0, 10.0).Shape()
c6 = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30, 30, 15), gp_Dir(0, 0, 1)), 9.5, 10.0).Shape()
part_stack6 = BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(part_stack, c5).Shape(), c6).Shape()
_, s6_faces = get_faces(part_stack6)
s6_infos = [face_info(f) for f in s6_faces]
s6_cyls = [i for i, inf in enumerate(s6_infos) if inf["type"] == 1]
s6_planes = [i for i, inf in enumerate(s6_infos) if inf["type"] == 0]
split_res = split_multi_radius_group(12, sorted(s6_cyls + s6_planes), s6_faces)
check(len(split_res) >= 4, f"multi-radius coaxial stack split into >=4 groups (got {len(split_res)})")

# 2-radius counterbore should NOT be split
cb_ids = [i for i in s6_cyls if round(s6_infos[i]["radius"], 1) in (4.0, 8.0)]
cb_res = split_multi_radius_group(12, cb_ids, s6_faces)
check(len(cb_res) == 1, f"2-radius counterbore preserved as 1 group (got {len(cb_res)})")

# merge_cylinder_fragments must NOT merge >=3-radius incompatible stacks
items_incompat = [
    (12, [i for i in s6_cyls if round(s6_infos[i]["radius"], 1) in (4.0, 6.0)], False),
    (12, [i for i in s6_cyls if round(s6_infos[i]["radius"], 1) in (11.0, 14.0)], False),
]
merged_incompat = merge_cylinder_fragments(items_incompat, s6_faces, {})
check(len(merged_incompat) == 2,
      f"merge_cylinder_fragments keeps >=3-radius stacks separate (got {len(merged_incompat)})")


print("\n== 3. Slot & step planning + G-code + digital twin verification")
stock = {"xmin": 0.0, "ymin": 0.0, "zmin": 0.0, "xmax": 100.0, "ymax": 80.0, "zmax": 25.0}
slot_feat = {
    "class": 17, "name": "Rectangular blind slot", "faces": [1, 2, 3, 4],
    "approach": "+Z", "top_reachable": True, "confidence": 0.96,
    "bbox": (20.0, 10.0, 15.0, 32.0, 70.0, 25.0), "centre": [26.0, 40.0, 20.0],
    "depth": 10.0, "size": (12.0, 60.0), "machining_family": "slot",
    "closed_sides": ["xmin", "xmax", "ymin"], "open_sides": ["ymax"],
    "review": [],
}
step_feat = {
    "class": 22, "name": "Rectangular blind step", "faces": [5, 6, 7],
    "approach": "+Z", "top_reachable": True, "confidence": 0.95,
    "bbox": (60.0, 0.0, 17.0, 100.0, 30.0, 25.0), "centre": [80.0, 15.0, 21.0],
    "depth": 8.0, "size": (40.0, 30.0), "machining_family": "step",
    "closed_sides": ["xmin", "ymax"], "open_sides": ["xmax", "ymin"],
    "review": [],
}
ops, skipped, exclusions = plan_operations_detailed([slot_feat, step_feat], stock)
check(len(ops) == 2 and not exclusions,
      f"slot and step planned cleanly (ops={len(ops)}, excl={len(exclusions)})")
for o in ops:
    o["approval"] = "auto_approved"
with tempfile.TemporaryDirectory() as td:
    nc_path = Path(td) / "slot_step.nc"
    w_res = write_gcode(ops, stock, str(nc_path), "slot_step_test", require_approval=True)
    nc_text = nc_path.read_text(encoding="utf-8")
    twin_feats = [
        {
            "id": 0, "name": "Rectangular blind slot", "class": 17, "status": "machined",
            "bbox": list(slot_feat["bbox"]), "depth": 10.0,
        },
        {
            "id": 1, "name": "Rectangular blind step", "class": 22, "status": "machined",
            "bbox": list(step_feat["bbox"]), "depth": 8.0,
        },
    ]
    ver = verify_gcode(
        nc_text, stock,
        {k: {"diameter": float(v["diameter_mm"]), "type": v["type"]} for k, v in TOOLS_BY_ID.items()},
        features=twin_feats,
    )
    check(ver["status"] == "pass", f"digital twin PASS for slot+step (got {ver['status']})")
    check(not ver["violations"], f"no twin violations (got {ver['violations']})")
    check(not ver["overcut"], f"no twin overcut (got {ver['overcut']})")
    check(not ver["unmachined_features"], f"no unmachined features (got {ver['unmachined_features']})")


print("\n== 4. Dashboard accounting invariants & repeatability on valve.stp")
r1 = run_pipeline_analysis(str(ROOT / "ext_step/valve.stp"), 1.2, "reg_valve_1")
r2 = run_pipeline_analysis(str(ROOT / "ext_step/valve.stp"), 1.2, "reg_valve_2")
acc1 = r1["summary"]["accounting"]
check(acc1["reconciliation"]["invariants_ok"] is True,
      "valve.stp accounting reconciliation invariants_ok == True")
check(r1["summary"]["found"] == r2["summary"]["found"]
      and r1["summary"]["proposed_operations"] == r2["summary"]["proposed_operations"]
      and acc1["measurement"]["measurable_features"] == r2["summary"]["accounting"]["measurement"]["measurable_features"],
      "valve.stp results are repeatable across runs")

if failures:
    print(f"\nFAILED ({len(failures)}): {failures}")
    sys.exit(1)
print("\nALL GROUPING, PLANNING & ACCOUNTING REGRESSION TESTS PASSED")
