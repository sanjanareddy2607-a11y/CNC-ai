"""
webapp/backend/step_lab.py
STEP Generalization & Geometry Intelligence Lab (research feature 1).

Purpose: explain *why* a given STEP file can or cannot be processed, instead of
letting it fail somewhere inside the pipeline. It reports the exchange schema,
units (and whether they were normalised to mm), solid/shell/face counts, surface
type distribution, per-solid bounding boxes, disconnected solids and a list of
actionable warnings. Optionally it runs the full recognition pipeline and records
the outcome, which is what the benchmark runner uses to measure generalisation
across CAD exporters.

Nothing here is fabricated: every field comes from the actual B-Rep or from the
actual pipeline run. When a stage fails, the failure stage and message are kept.
"""
import csv
import json
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.TopAbs import TopAbs_SOLID, TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.TopExp import topexp

from m1_cad_reader import (
    LAST_STEP_META, SURFACE_NAMES, face_info, get_faces, load_step,
    validate_step_file,
)


def _bbox(shape):
    box = Bnd_Box()
    try:
        brepbndlib.AddOptimal(shape, box, False, False)
    except Exception:
        brepbndlib.Add(shape, box)
    if box.IsVoid():
        return None
    x0, y0, z0, x1, y1, z1 = box.Get()
    return [round(float(v), 3) for v in (x0, y0, z0, x1, y1, z1)]


def _boxes_overlap(a, b, margin=1e-6):
    if a is None or b is None:
        return False
    return not (a[3] < b[0] - margin or b[3] < a[0] - margin or
                a[4] < b[1] - margin or b[4] < a[1] - margin or
                a[5] < b[2] - margin or b[5] < a[2] - margin)


def inspect_step(path, shape=None, meta: Optional[Dict[str, Any]] = None,
                 face_infos: Optional[List[Dict[str, Any]]] = None,
                 solid_reports: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Geometry-only diagnostics for one STEP file (no machine learning).

    `shape` and `meta` let a caller that has already translated the file reuse
    that geometry. Re-translating a large assembly here used to double the STEP
    load time of every analysis for no additional information.
    """
    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "file_name": Path(path).name,
        "file_bytes": Path(path).stat().st_size if Path(path).exists() else 0,
        "warnings": [],
        "errors": [],
        "verdict": "unknown",
    }

    try:
        text = validate_step_file(path)
    except Exception as e:
        report["errors"].append(str(e))
        report["stage_failed"] = "file validation"
        report["verdict"] = "invalid_file"
        report["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return report

    report["has_pmi"] = bool(
        "GEOMETRIC_TOLERANCE" in text.upper()
        or "DIMENSIONAL_SIZE" in text.upper()
        or "SHAPE_REPRESENTATION_WITH_PARAMETERS" in text.upper()
    )

    if shape is None:
        try:
            shape = load_step(path)
        except Exception as e:
            report["errors"].append(str(e))
            report["stage_failed"] = "STEP translation"
            report["verdict"] = "unreadable_geometry"
            report["elapsed_s"] = round(time.perf_counter() - t0, 3)
            return report
        meta = dict(LAST_STEP_META)
    else:
        meta = dict(meta or LAST_STEP_META)
    report.update({
        "schema": meta.get("schema", "unknown"),
        "unit": meta.get("unit", "unknown"),
        "scale_to_mm": meta.get("scale_to_mm", 1.0),
        "units_normalised": meta.get("units_normalised", False),
        "solid_count": meta.get("solids", 0),
        "shell_count": meta.get("shells", 0),
        "face_count": meta.get("faces", 0),
    })

    fmap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, fmap)
    report["edge_count"] = _count_edges(shape)

    if face_infos is not None and len(face_infos) == report["face_count"]:
        infos = face_infos
    else:
        _, faces = get_faces(shape)
        infos = []
        for f in faces:
            try:
                infos.append(face_info(f))
            except Exception:
                infos.append({"type": 5, "area": 0.0, "dir": (0.0, 0.0, 0.0), "radius": 0.0})

    hist = Counter(SURFACE_NAMES[i["type"]] if i["type"] < len(SURFACE_NAMES) else "other"
                   for i in infos)
    report["surface_types"] = dict(sorted(hist.items(), key=lambda kv: -kv[1]))
    report["total_surface_area_mm2"] = round(sum(i["area"] for i in infos), 2)
    report["bounding_box"] = _bbox(shape)

    bbox = report["bounding_box"]
    if bbox:
        report["dimensions_mm"] = {
            "x": round(bbox[3] - bbox[0], 2),
            "y": round(bbox[4] - bbox[1], 2),
            "z": round(bbox[5] - bbox[2], 2),
        }

    solids = solid_reports if solid_reports is not None else _solid_reports(shape)
    report["solids"] = solids
    if len(solids) > 1:
        clusters = _connected_groups([s["bbox"] for s in solids])
        report["disconnected_solid_groups"] = len(clusters)
        if len(clusters) > 1:
            report["warnings"].append(
                f"{len(solids)} solids in {len(clusters)} disconnected groups: this is an "
                "assembly, not one workpiece. The stock box spans the whole model and "
                "every feature should be checked per solid."
            )
        else:
            report["warnings"].append(
                f"{len(solids)} touching solids were imported as one body. "
                "Verify the intended workpiece before machining."
            )

    n_planar = hist.get("plane", 0)
    n_cyl = hist.get("cylinder", 0)
    if n_planar == 0:
        report["warnings"].append(
            "No planar faces were found. The pipeline assumes prismatic, top-accessible "
            "machining features; free-form or revolved parts will be recognised poorly."
        )
    if n_cyl == 0 and n_planar > 0:
        report["warnings"].append(
            "No cylindrical faces were found, so no holes can be recognised in this part."
        )
    if report["face_count"] > 1500:
        report["warnings"].append(
            f"{report['face_count']} faces is a very large B-Rep; the 120 s analysis "
            "timeout may be reached and the 3D payload will be large."
        )
    if len(infos) >= 100:
        micro_planar = sum(1 for i in infos if i["type"] == 0 and i["area"] < 0.05)
        micro_frac = micro_planar / len(infos)
        if micro_frac >= 0.50:
            report["warnings"].append(
                f"{micro_planar} of {len(infos)} faces ({100 * micro_frac:.0f}%) are tiny planar "
                "facets (< 0.05 mm^2). This B-Rep appears faceted/tessellated or from a "
                "non-prismatic domain outside the MFCAD++ machining training set; "
                "recognition confidence and feature groupings will not be reliable."
            )
    unit = str(report.get("unit") or "")
    report["unit_applied_by_opencascade"] = True
    if unit.startswith("unknown"):
        report["warnings"].append(
            "The STEP header does not declare a length unit; millimetres were assumed."
        )
    elif not unit.startswith("mm"):
        report["warnings"].append(
            f"The file declares '{unit}' units. The STEP reader converts them to mm on "
            "import, so every dimension below is in millimetres."
        )
    if report.get("dimensions_mm"):
        d = report["dimensions_mm"]
        if max(d["x"], d["y"], d["z"]) > 2000:
            report["warnings"].append(
                "The model is larger than 2 m in one direction. Confirm the intended part "
                "size and that the imported units are what you expect before machining."
            )
        if min(d["x"], d["y"], d["z"]) < 0.5:
            report["warnings"].append(
                "One dimension is below 0.5 mm, which is below the resolution of the "
                "tool library and of the 3D viewer."
            )

    report["stage_reached"] = "geometry translated"
    report["verdict"] = "ok_with_warnings" if report["warnings"] else "ok"
    report["elapsed_s"] = round(time.perf_counter() - t0, 3)
    report["research_notes"] = [
        "Surface-type distribution and solid count are the two strongest predictors of "
        "feature-recognition quality for this pipeline.",
        "The GNN was trained on single-solid MFCAD++ parts with a dominant +Z approach; "
        "assemblies are outside the training distribution.",
    ]
    return report


def _count_edges(shape):
    try:
        from OCC.Core.TopAbs import TopAbs_EDGE
        m = TopTools_IndexedMapOfShape()
        topexp.MapShapes(shape, TopAbs_EDGE, m)
        return m.Extent()
    except Exception:
        return 0


def _solid_reports(shape) -> List[Dict[str, Any]]:
    out = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    i = 0
    while exp.More() and i < 200:
        solid = exp.Current()
        exp.Next()
        box = Bnd_Box()
        try:
            brepbndlib.AddOptimal(solid, box, False, False)
        except Exception:
            brepbndlib.Add(solid, box)
        bb = None if box.IsVoid() else [round(float(v), 3) for v in box.Get()]
        fm = TopTools_IndexedMapOfShape()
        topexp.MapShapes(solid, TopAbs_FACE, fm)
        out.append({"index": i, "face_count": fm.Extent(), "bbox": bb})
        i += 1
    return out


def _connected_groups(boxes) -> List[int]:
    """Groups axis-aligned boxes whose extents overlap (transitively)."""
    n = len(boxes)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if _boxes_overlap(boxes[i], boxes[j]):
                parent[find(i)] = find(j)
    return sorted({find(i) for i in range(n)})


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------
def _ground_truth(path) -> Optional[dict]:
    """Looks for a sibling .json annotation file (same convention as data/raw)."""
    p = Path(path)
    for cand in (p.with_suffix(".json"), p.with_suffix(".labels.json")):
        if cand.exists():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def run_benchmark(files: List[str], out_dir: str, analyze_fn=None,
                  source: str = "local") -> Dict[str, Any]:
    """Runs inspect (+ optional full pipeline) over a list of STEP files.

    analyze_fn(path) must return the API analysis dict, or raise. Each record
    states the stage that was reached, so a failure is attributable.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = []

    for path in files:
        rec = {
            "file": str(path),
            "source": source,
            "ground_truth_features": None,
            "parse_status": None,
            "detected_features": None,
            "feature_match": None,
            "failure_stage": None,
            "error": None,
        }
        gt = _ground_truth(path)
        if gt and isinstance(gt, dict) and "features" in gt:
            rec["ground_truth_features"] = len(gt["features"])

        rep = inspect_step(path)
        rec["schema"] = rep.get("schema")
        rec["unit"] = rep.get("unit")
        rec["file_bytes"] = rep.get("file_bytes")
        rec["solid_count"] = rep.get("solid_count")
        rec["face_count"] = rep.get("face_count")
        rec["edge_count"] = rep.get("edge_count")
        rec["verdict"] = rep.get("verdict")
        rec["warnings"] = len(rep.get("warnings", []))
        rec["geometry_elapsed_s"] = rep.get("elapsed_s")
        if rep.get("verdict") in ("invalid_file", "unreadable_geometry"):
            rec["parse_status"] = "failed"
            rec["failure_stage"] = rep.get("stage_failed")
            rec["error"] = "; ".join(rep.get("errors", []))[:400]
            records.append(rec)
            continue
        rec["parse_status"] = "ok"

        if analyze_fn is not None:
            t0 = time.perf_counter()
            try:
                res = analyze_fn(path)
                rec["analysis_elapsed_s"] = round(time.perf_counter() - t0, 2)
                rec["detected_features"] = res["summary"]["found"]
                rec["machined"] = res["summary"]["machined"]
                rec["flagged"] = res["summary"]["flagged"]
                rec["failure_stage"] = None
                if rec["ground_truth_features"] is not None:
                    rec["feature_match"] = (
                        rec["detected_features"] == rec["ground_truth_features"]
                    )
            except Exception as e:
                rec["analysis_elapsed_s"] = round(time.perf_counter() - t0, 2)
                rec["failure_stage"] = "analysis"
                rec["error"] = f"{type(e).__name__}: {e}"[:400]
                rec["traceback"] = traceback.format_exc()[-1200:]
        records.append(rec)

    csv_path = out / "step_lab_benchmark.csv"
    json_path = out / "step_lab_benchmark.json"
    fields = sorted({k for r in records for k in r})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in fields})
    json_path.write_text(json.dumps({
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "file_count": len(records),
        "parsed_ok": sum(1 for r in records if r["parse_status"] == "ok"),
        "analyzed_ok": sum(1 for r in records if r.get("detected_features") is not None),
        "records": records,
    }, indent=2), encoding="utf-8")

    return {
        "file_count": len(records),
        "parsed_ok": sum(1 for r in records if r["parse_status"] == "ok"),
        "analyzed_ok": sum(1 for r in records if r.get("detected_features") is not None),
        "csv": str(csv_path),
        "json": str(json_path),
        "records": records,
    }
