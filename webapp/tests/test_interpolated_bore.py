"""
webapp/tests/test_interpolated_bore.py

Regression test for the hole -> tool contract that limited every hole to the
exact drill diameters in tables/tool_library.csv:

  * a hole whose diameter no drill matches is produced by circular
    interpolation with a smaller end mill (kind "bore") at the MEASURED
    diameter - the hole is not silently rounded to a library drill;
  * a drill is never used at a different diameter than the measured hole;
  * the bore path is plain G0/G1 (no G2/G3), so the independent digital twin
    simulates exactly the path that will be cut;
  * the twin finds no violation, no collision, no unmachined bore and no
    material removed outside the recognised features;
  * a hole smaller than every end mill is still excluded honestly.

Two different geometries are generated with the project's own OCC part-builder
style (src/make_test_parts.py), and the nominal diameters are known because the
test creates the geometry: a 5.5 mm through hole + 6.5 mm blind hole + a 3.5 mm
hole that cannot be milled, and a 20 mm through bore + 8.3 mm blind hole.

Run:  python webapp/tests/test_interpolated_bore.py
"""
import math
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "src"))

from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder  # noqa: E402
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut  # noqa: E402
from OCC.Core.gp import gp_Ax2, gp_Pnt, gp_Dir  # noqa: E402
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs  # noqa: E402

from backend import approval_gate as gate  # noqa: E402
from backend.pipeline_service import run_pipeline_analysis  # noqa: E402
from backend.gcode_verify import verify_gcode  # noqa: E402
from m2_graph_builder import load_step, get_faces  # noqa: E402
from m4_feature_grouper import bbox_of  # noqa: E402
from m5_process_planner import (plan_operations_detailed, optimize_sequence,  # noqa: E402
                                TOOLS_BY_ID)
from m6_gcode_writer import write_gcode  # noqa: E402

failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def build_plate(path, L, W, H, holes):
    shape = BRepPrimAPI_MakeBox(L, W, H).Shape()
    for x, y, dia, depth in holes:
        z0 = H - depth if depth < H else -1.0
        cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z0), gp_Dir(0, 0, 1)),
                                       dia / 2.0, H + 1.0 - z0).Shape()
        shape = BRepAlgoAPI_Cut(shape, cyl).Shape()
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    if writer.Write(str(path)) != 1:
        raise RuntimeError("failed to write " + str(path))


def stock_of(path):
    shape = load_step(str(path))
    _, faces = get_faces(shape)
    x0, y0, z0, x1, y1, z1 = bbox_of(faces)
    return {"xmin": float(x0), "ymin": float(y0), "zmin": float(z0),
            "xmax": float(x1), "ymax": float(y1), "zmax": float(z1)}


def twin_features(feats, planned_ids):
    """Only features that actually have an operation are 'intended to be machined'."""
    return [{"id": f["id"], "name": f["name"], "class": f["class"],
             "bbox": f["bbox"], "depth": f.get("depth"),
             "diameter": f.get("diameter"), "status": "machined"}
            for f in feats if f["id"] in planned_ids]


TOOLS = {k: {"diameter": float(v["diameter_mm"]), "type": v["type"]}
         for k, v in TOOLS_BY_ID.items()}


def radial_extent(text, feature, cx, cy):
    """Closest and farthest tool-centre distance from (cx, cy) over the cutting moves
    of ONE feature's operation block.

    Read from the program text, so it measures the path that would actually run.
    """
    pos = [0.0, 0.0, 20.0]
    lo = hi = None
    current = None
    for line in text.splitlines():
        stripped = line.strip()
        marker = re.match(r"^\(OP feature=(\d+)", stripped)
        if marker:
            current = int(marker.group(1))
            continue
        m = re.match(r"^G([01])\b(.*)$", stripped)
        if not m or current != feature:
            continue
        for axis, value in re.findall(r"([XYZ])\s*(-?\d+\.?\d*)", m.group(2)):
            pos["XYZ".index(axis)] = float(value)
        if m.group(1) == "1" and pos[2] < -1e-6:
            d = math.hypot(pos[0] - cx, pos[1] - cy)
            lo = d if lo is None else min(lo, d)
            hi = d if hi is None else max(hi, d)
    return lo, hi


def exercise(label, path, expected_bore_dias, outdir, expected_excluded_dia=None):
    print(f"\n== {label}")
    result = run_pipeline_analysis(str(path), 1.2, f"bore_{label}")
    feats, summary = result["features"], result["summary"]
    stock = stock_of(path)

    wanted = list(expected_bore_dias) + ([expected_excluded_dia]
                                         if expected_excluded_dia is not None else [])
    for dia in wanted:
        found = [f for f in feats if abs((f.get("diameter") or 0.0) - dia) < 0.05]
        check(len(found) == 1,
              f"a {dia:g} mm hole is measured from the B-rep "
              f"({len(found)} match(es), measured " +
              ", ".join(f"{f.get('diameter')}" for f in feats) + ")")
        if found:
            check(found[0]["machinability"]["category"] == (
                "machinable" if dia in expected_bore_dias else "tool_incompatible"),
                f"{dia:g} mm hole is categorised "
                f"'{found[0]['machinability']['category']}'")

    ops, _skipped, _excl = plan_operations_detailed(feats, stock)
    bores = [o for o in ops if o["kind"] == "bore"]
    check(len(bores) == len(expected_bore_dias),
          f"{len(expected_bore_dias)} interpolated bore op(s) planned (found {len(bores)})")
    for i, o in enumerate(bores):
        check(o["tool_type"] == "end_mill",
              f"bore on feature {o['feature']} uses an end mill ({o['tool']})")
        check(o["diameter"] < o["hole_diameter"],
              f"bore tool D{o['diameter']:g} is smaller than the "
              f"D{o['hole_diameter']:g} hole")
        if i < len(expected_bore_dias):
            check(abs(o["hole_diameter"] - expected_bore_dias[i]) < 0.06,
                  f"bore is cut at the measured diameter {o['hole_diameter']:.2f} mm, "
                  "not a library drill size")
    for o in ops:
        if o["kind"] == "drill":
            feat = next(f for f in feats if f["id"] == o["feature"])
            check(abs(o["diameter"] - float(feat["diameter"])) < 0.06,
                  f"drill T{o['tool'].lstrip('T')} matches the measured hole diameter")
    check(summary["proposed_operations"] == len(ops),
          "the pipeline proposes every planned operation "
          f"({summary['proposed_operations']} vs {len(ops)})")

    approved = [dict(o, approval="auto_approved") for o in ops]
    nc = outdir / f"bore_{label}.nc"
    st = write_gcode(optimize_sequence(approved), stock, str(nc),
                     f"interpolated bore test - {label}", require_approval=True)
    text = nc.read_text(encoding="utf-8")
    check(st["operation_count"] == len(ops), "the program holds every operation")
    check(re.search(r"\bG[23]\b", text) is None,
          "the bore is written as G0/G1 moves only (no unsupported G2/G3)")

    # The cut must reach the measured wall radius and clear the centre: the bore
    # diameter comes from the path, not from the op's bookkeeping.
    for o in bores:
        feat = next(f for f in feats if f["id"] == o["feature"])
        cx = (feat["bbox"][0] + feat["bbox"][3]) / 2.0 - stock["xmin"]
        cy = (feat["bbox"][1] + feat["bbox"][4]) / 2.0 - stock["ymin"]
        lo, hi = radial_extent(text, o["feature"], cx, cy)
        wall = hi + o["diameter"] / 2.0
        check(abs(wall - o["hole_diameter"] / 2.0) < 0.05,
              f"program cuts the bore wall at r={wall:.2f} mm "
              f"(nominal r={o['hole_diameter'] / 2.0:.2f} mm)")
        check(lo is not None and lo <= o["diameter"] / 2.0 + 1e-6,
              f"program clears the bore centre (closest cut r={lo:.2f} mm)")

    twin = verify_gcode(text, stock, TOOLS,
                        features=twin_features(feats, {o["feature"] for o in ops}))
    check(not twin["violations"], f"twin: no violations ({len(twin['violations'])})")
    check(not twin["potential_collisions"],
          f"twin: no collision risk ({len(twin['potential_collisions'])})")
    check(not twin["unmachined_features"],
          f"twin: every intended bore reaches its depth ({twin['unmachined_features']})")
    check(not twin["overcut"], f"twin: no material removed outside the features "
                               f"({twin['overcut']})")
    check(twin["status"] != "fail", f"twin status is '{twin['status']}'")
    print(f"   program: {st['lines']} lines, {twin['cutting_moves']} cutting moves, "
          f"twin {twin['status']}")


tmp = Path(tempfile.mkdtemp(prefix="cnc_bore_test_"))
gate.APPROVAL_DIR = tmp
gate.APPROVAL_FILE = tmp / "approvals.jsonl"

# Depths are chosen inside the library's real flute lengths (T9 4 mm -> 11 mm,
# T10 6 mm -> 13 mm, T13 12 mm -> 26 mm): a bore deeper than the tool can reach is
# still excluded honestly, which is not what this test is measuring.
a = tmp / "bore_plate_a.step"
build_plate(a, 100.0, 80.0, 8.0,
            [(20.0, 20.0, 5.5, 100.0), (70.0, 20.0, 6.5, 6.0), (50.0, 60.0, 3.5, 4.0)])
exercise("plate_a", a, [5.5, 6.5], tmp, expected_excluded_dia=3.5)

b = tmp / "bore_plate_b.step"
build_plate(b, 120.0, 100.0, 12.0,
            [(30.0, 30.0, 20.0, 100.0), (90.0, 70.0, 8.3, 10.0)])
exercise("plate_b", b, [20.0, 8.3], tmp)

print("\n" + "=" * 60)
if failures:
    print(f"INTERPOLATED BORE TEST FAILED ({len(failures)} checks)")
    for f in failures:
        print("  -", f)
    raise SystemExit(1)
print("INTERPOLATED BORE TEST PASSED")
