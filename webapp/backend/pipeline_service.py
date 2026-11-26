"""
webapp/backend/pipeline_service.py
Wraps the existing research pipeline (src/) for use by the web API.
- Reproduces the CLI run_pipeline.py flow, plus the audit layers below.
- Thread-safe via a single-job threading.Lock (OCC/PyTorch not concurrency-safe).
- Writes generated G-code and temporary files only to webapp/runtime/.
- NEVER modifies any file in src/, tables/, results/, data/.

Audit layers added on top of the research core
  * STEP file diagnostics (schema, units, solids, warnings) from m1_cad_reader
  * per-feature XAI explanation and uncertainty from explain.py
  * APPROVAL GATE (approval_gate.py): detected != machinable != proposed !=
    approved. Only approved operations reach the executable program.
  * per-solid inventory + face->solid mapping (solids.py)
  * reproducible recognition audit: duplicates, shared faces, stock-like groups
  * per-stage timings (part.stage_timings) measured with perf_counter
  * Pareto front from optimizer.py, built from the approved operation set only
  * independent G-code verification from gcode_verify.py
"""
import os
import sys
import uuid
import time
import threading
from pathlib import Path
from typing import Dict, Any, Optional, List

# Project root: cnc-ai/
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Ensure CWD is project root so relative paths (tables/..., results/...) work
os.chdir(str(PROJECT_ROOT))

# Research pipeline imports
from m1_cad_reader import (load_step, get_faces, face_info, LAST_STEP_META,
                           StepFileError)
from m2_graph_builder import build_graph
from m2c_canonical import canonical_axes
from m3_predict import load_model, NAMES
from m4_feature_grouper import predict_probs, extract_features, bbox_of, find_approach
from m4b_mine_signatures import signature
from m4c_validate import load_allowed
from m5_process_planner import (
    plan_operations_detailed, optimize_sequence, sequence_metrics,
    order_points, RAPID_MM_MIN, TOOLS_BY_ID
)
from m6_gcode_writer import write_gcode, UnapprovedOperationError

# Webapp modules
from .mesh import mesh_shape
from .gcode_preview import parse_gcode_toolpath
from .explain import explain_feature, review_flags_from_explanation, build_edge_cache
from .gcode_verify import verify_gcode
from .optimizer import optimize as optimize_multiobjective
from .step_lab import inspect_step
from . import approval_gate as gate_mod
from .approval_gate import (AUTO_APPROVED, APPROVED, PENDING, REJECTED, EXCLUDED,
                            CUTTABLE, can_approve, record_decision)
from .recognition_audit import audit as audit_recognition
from .solids import solid_inventory, feature_solids, interpretation

TOOL_CHANGE_TESTS = (1.2, 3.0, 8.0, 15.0)

# Single job execution lock
_JOB_LOCK = threading.Lock()

# Global model cache (loaded once)
_MODEL = None
_ALLOWED = None
_INIT_LOCK = threading.Lock()

RUNTIME_DIR = PROJECT_ROOT / "webapp" / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

# Last analysed jobs, so an approval can be applied without re-running OCC/GNN.
_JOB_CACHE: Dict[str, Dict[str, Any]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 3


def init_service():
    """Load model and allowed signatures once at startup."""
    global _MODEL, _ALLOWED
    with _INIT_LOCK:
        if _MODEL is None:
            ckpt_path = PROJECT_ROOT / "results" / "best_gnn.pt"
            _MODEL = load_model(str(ckpt_path))
        if _ALLOWED is None:
            sigs_path = PROJECT_ROOT / "results" / "signatures.json"
            if sigs_path.exists():
                _ALLOWED = load_allowed(str(sigs_path), 0.005)


def review_reasons(f, infos, allowed):
    """Exact logic from src/run_pipeline.py lines 20-29."""
    reasons = []
    if f.get("confidence", 1.0) < 0.90:
        reasons.append(f"low AI confidence {f['confidence']:.2f}")
    if allowed is not None and "faces" in f and "class" in f:
        gi = [infos[i] for i in f["faces"]]
        sig = signature(gi, find_approach(gi))
        if f["class"] not in allowed or sig not in allowed[f["class"]]:
            reasons.append("face pattern is unusual for this feature type")
    return reasons


def spatial_only(ops):
    """Exact logic from src/run_pipeline.py lines 39-47."""
    feats = sorted({o["feature"] for o in ops})
    pos = [next((o["x"], o["y"]) for o in ops if o["feature"] == n) for n in feats]
    order = order_points(pos, (0.0, 0.0))
    seq = []
    for i in order:
        seq += [o for o in ops if o["feature"] == feats[i]]
    return seq


def tool_grouped_found_order(ops):
    """Exact logic from src/run_pipeline.py lines 50-57."""
    rank = {"center_drill": 0, "drill": 1, "end_mill": 2}
    keys = sorted({(rank[o["tool_type"]], o["diameter"], o["tool"]) for o in ops})
    seq = []
    for _, _, t in keys:
        seq += [o for o in ops if o["tool"] == t]
    return seq


def time_at(st, tool_change_s):
    """Exact logic from src/run_pipeline.py lines 60-61."""
    return st["cut_min"] + st["rapid_mm"] / RAPID_MM_MIN + st["tool_changes"] * tool_change_s / 60.0


def run_pipeline_analysis(
    step_file_path: str,
    tool_change_s: float = 1.2,
    job_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Executes the research pipeline on the given STEP file with a threading lock.
    Reproduces the exact CLI execution flow from run_pipeline.py main().
    """
    init_service()

    if job_id is None:
        job_id = f"job_{uuid.uuid4().hex[:12]}"

    with _JOB_LOCK:
        return _execute_pipeline(step_file_path, tool_change_s, job_id)


# ---------------------------------------------------------------------------
# Stage 1: geometry -> features -> plan (expensive; cached per job)
# ---------------------------------------------------------------------------
def _execute_pipeline(step_file_path: str, tool_change_s: float, job_id: str) -> Dict[str, Any]:
    t_start = time.perf_counter()
    timings: Dict[str, float] = {}

    def mark(name: str, t0: float) -> None:
        timings[name] = round(time.perf_counter() - t0, 3)

    # 1. Load CAD model (the file is translated once; every later stage reuses
    #    this shape and these per-face properties instead of recomputing them)
    t = time.perf_counter()
    shape = load_step(str(step_file_path))
    step_meta = dict(LAST_STEP_META)
    _, faces = get_faces(shape)
    if not faces:
        raise ValueError("No B-Rep faces found in the STEP model.")
    mark("step_load", t)

    t = time.perf_counter()
    infos = [face_info(f) for f in faces]
    mark("face_properties", t)

    # 2. Per-solid inventory and feature -> solid mapping (assembly awareness).
    #    Runs before diagnostics so one pass over the B-Rep feeds both.
    t = time.perf_counter()
    inv = solid_inventory(shape, face_infos=infos)
    mark("solid_inventory", t)

    t = time.perf_counter()
    diagnostics = inspect_step(str(step_file_path), shape=shape, meta=step_meta,
                               face_infos=infos, solid_reports=inv["solids"])
    mark("step_diagnostics", t)

    # 3. Build graph with canonical axes
    t = time.perf_counter()
    g = canonical_axes(build_graph(shape))
    mark("graph_build", t)

    # 4. GNN feature prediction
    t = time.perf_counter()
    probs = predict_probs(_MODEL, g)
    mark("gnn_inference", t)

    # 5. Face grouping into features
    t = time.perf_counter()
    feats = extract_features(faces, probs, g)
    mark("feature_grouping", t)

    # 6. Review reasons (original rule) + XAI-driven review reasons
    t = time.perf_counter()
    edge_cache = build_edge_cache(g)
    explanations: List[Dict[str, Any]] = []
    for f in feats:
        f["review"] = review_reasons(f, infos, _ALLOWED)
        try:
            ex = explain_feature(f, faces, probs, g, NAMES, extra_infos=infos,
                                 edge_cache=edge_cache)
        except Exception as e:
            ex = {"decision": "unknown", "error": str(e), "evidence": [],
                  "model": {}, "geometry": {}}
        explanations.append(ex)
        for extra in review_flags_from_explanation(f, ex):
            if extra not in f["review"]:
                f["review"].append(extra)
    mark("review_and_xai", t)

    # 6. Stock bounding box
    x0, y0, z0, x1, y1, z1 = bbox_of(faces)
    stock = {
        "xmin": float(x0), "ymin": float(y0), "zmin": float(z0),
        "xmax": float(x1), "ymax": float(y1), "zmax": float(z1)
    }

    # 7. Process planning: every detected feature is either an operation or an
    #    exclusion with a machine-readable category; nothing is dropped silently.
    t = time.perf_counter()
    ops, skipped, exclusions = plan_operations_detailed(feats, stock)
    mark("process_planning", t)

    # 8. Feature -> solid mapping (the inventory itself was built above)
    t = time.perf_counter()
    fsmap = feature_solids(feats, inv["solid_of_face"], max(inv["solid_count"], 1))
    assembly = {
        "solid_count": inv["solid_count"],
        "shell_count": inv["shell_count"],
        "orphan_faces": inv["orphan_faces"],
        "solids": [{k: v for k, v in s.items() if k != "face_indices"}
                   | {"face_index_range": [min(s["face_indices"]) if s["face_indices"] else None,
                                           max(s["face_indices"]) if s["face_indices"] else None]}
                   for s in inv["solids"]],
        "features": {str(k): v for k, v in fsmap["features"].items()},
        "cross_solid_features": fsmap["cross_solid_features"],
        "unmapped_features": fsmap["unmapped_features"],
        "features_per_solid": {str(k): v for k, v in fsmap["features_per_solid"].items()},
        "interpretation": interpretation(inv["solids"], fsmap),
        "inventory_truncated": inv["inventory_truncated"],
        "inventory_cap": inv["inventory_cap"],
        "per_solid_gnn": False,
        "note": ("Solid identity, volume, area and face ownership are preserved and "
                 "each feature is mapped to the solid that owns most of its faces. The "
                 "GNN still predicts on one merged B-Rep graph, so feature grouping "
                 "across solids remains possible; see docs/ASSEMBLY_PLAN.md."),
    }
    mark("feature_solid_mapping", t)

    # 9. Reproducible recognition audit
    t = time.perf_counter()
    recognition = audit_recognition(feats, probs, g, infos, exclusions,
                                    explanations, stock, fsmap)
    recognition.update({
        "solid_count": inv["solid_count"],
        "out_of_distribution": inv["solid_count"] > 1,
        "ood_note": ("The model was trained on single-solid MFCAD++ parts. A file with "
                     f"{inv['solid_count']} solids is outside that distribution, so a high "
                     "feature count is expected from the graph itself, not only from the "
                     "geometry." if inv["solid_count"] > 1 else
                     "The file holds a single solid, inside the training distribution."),
    })
    mark("recognition_audit", t)

    # 10. 3D tessellation (independent of the plan; reused when an approval rebuilds
    #     the program so the browser payload is not recomputed)
    t = time.perf_counter()
    mesh_data = mesh_shape(shape, faces, stock, deflection=0.1)
    mark("mesh_tessellation", t)

    # 11. Reference operation orders. They are computed once and reused by every
    #     strategy AND by the optimizer's warm start (OR-Tools TSP is the cost).
    t = time.perf_counter()
    seqs = {
        "A": list(ops),
        "B": spatial_only(ops),
        "C": tool_grouped_found_order(ops),
        "D": optimize_sequence(ops) if ops else [],
    }
    mark("sequence_optimization", t)

    ctx = {
        "job_id": job_id,
        "step_path": str(step_file_path),
        "file_name": Path(step_file_path).name,
        "part_key": gate_mod.part_key(step_file_path),
        "model_version": gate_mod.model_version(),
        "feats": feats,
        "ops": ops,
        "skipped": skipped,
        "exclusions": exclusions,
        "explanations": explanations,
        "stock": stock,
        "seqs": seqs,
        "mesh": mesh_data,
        "diagnostics": diagnostics,
        "step_meta": step_meta,
        "assembly": assembly,
        "recognition": recognition,
        "infos": infos,
        "face_count": len(faces),
        "tool_change_s": tool_change_s,
        "timings": timings,
        "geometry_elapsed_s": round(time.perf_counter() - t_start, 2),
    }

    result = _assemble(ctx)
    _cache_job(ctx)
    return result


def _cache_job(ctx: Dict[str, Any]) -> None:
    job_id = ctx["job_id"]
    with _CACHE_LOCK:
        _JOB_CACHE[job_id] = ctx
        if len(_JOB_CACHE) > _CACHE_MAX:
            oldest = next(iter(_JOB_CACHE))
            if oldest != job_id:
                _JOB_CACHE.pop(oldest, None)


def cached_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _CACHE_LOCK:
        return _JOB_CACHE.get(job_id)


# ---------------------------------------------------------------------------
# Stage 2: approval gate -> programs -> verification -> payload
# ---------------------------------------------------------------------------
def _assemble(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Builds the API payload from the cached analysis context.

    Called once per analysis and again after every expert approval, so the
    program, toolpath, twin and Pareto front always reflect the current approval
    state without re-running OCC or the GNN.
    """
    t_assemble = time.perf_counter()
    timings: Dict[str, float] = dict(ctx.get("timings") or {})

    job_id = ctx["job_id"]
    feats, ops, stock = ctx["feats"], ctx["ops"], ctx["stock"]
    exclusions, explanations = ctx["exclusions"], ctx["explanations"]
    part_key, model = ctx["part_key"], ctx["model_version"]
    tool_change_s = ctx["tool_change_s"]
    seqs = ctx["seqs"]

    # --- approval gate -----------------------------------------------------
    decisions = gate_mod.latest_decisions(part_key)
    gate = gate_mod.evaluate(feats, exclusions, explanations, model, decisions, part_key)
    gate_feats = gate["features"]
    for o in ops:
        o["approval"] = gate_feats[o["feature"]]["state"]

    approved_ops = [o for o in ops if o["approval"] in CUTTABLE]
    plan_available = len(approved_ops) > 0
    proposed_available = len(ops) > 0

    # --- strategies (approved operation set only) --------------------------
    t = time.perf_counter()
    strategies_defs = [
        ("A", "Strategy A naive: feature by feature, found order"),
        ("B", "Strategy B feature order optimized, no tool grouping"),
        ("C", "Strategy C tool-grouped, found order"),
        ("D", "Strategy D tool-grouped + shortest route (ours)"),
    ]
    strategies_res: Dict[str, Any] = {}
    gcode_files: Dict[str, Path] = {}
    approved_seqs: Dict[str, List[Dict[str, Any]]] = {}
    proposed_files: Dict[str, Path] = {}

    for strat_key, strat_label in strategies_defs:
        seq = seqs[strat_key]
        approved_seq = [o for o in seq if o["approval"] in CUTTABLE]
        approved_seqs[strat_key] = approved_seq

        # The proposed program is always written: it is what an expert reviews,
        # and it is marked so it can never be mistaken for a runnable file.
        if proposed_available:
            try:
                p_file = RUNTIME_DIR / f"{job_id}_{strat_key}_proposed.nc"
                write_gcode(seq, stock, str(p_file), strat_label + " (proposed)",
                            require_approval=False)
                proposed_files[strat_key] = p_file
            except Exception:
                pass

        if not approved_seq:
            awaiting = gate["counts"].get(PENDING, 0)
            if not proposed_available:
                reason = (f"No machinable operations: all {len(feats)} detected features "
                          "were excluded before sequencing, so this strategy has no "
                          "program. The exclusion reasons are on the Features tab.")
            elif awaiting:
                reason = (f"None of the {len(ops)} proposed operations is approved for "
                          f"cutting ({awaiting} feature(s) await expert approval, "
                          f"{gate['counts'].get(REJECTED, 0)} rejected). The proposed "
                          "program exists for review but no executable program is "
                          "generated.")
            else:
                reason = ("Every proposed operation was rejected by an expert, so this "
                          "strategy has no executable program.")
            strategies_res[strat_key] = {
                "key": strat_key,
                "label": strat_label,
                "available": False,
                "tool_changes": None,
                "travel_mm": None,
                "est_minutes": None,
                "times_at": {},
                "line_count": 0,
                "excluded_features": len(feats) - len({o["feature"] for o in approved_seq}),
                "proposed_operations": len(seq),
                "approved_operations": 0,
                "proposed_download_url": (f"/api/proposed/{job_id}/{strat_key}.nc"
                                          if strat_key in proposed_files else ""),
                "sequence": [],
                "reason": reason,
            }
            continue

        nc_file = RUNTIME_DIR / f"{job_id}_{strat_key}.nc"
        st = write_gcode(approved_seq, stock, str(nc_file),
                         strat_label + " (approved operations)", require_approval=True)
        m = sequence_metrics(approved_seq)
        times_map = {f"{t_:g}s": round(time_at(st, t_), 2) for t_ in TOOL_CHANGE_TESTS}
        strategies_res[strat_key] = {
            "key": strat_key,
            "label": strat_label,
            "available": True,
            "tool_changes": m["tool_changes"],
            "travel_mm": m["travel_mm"],
            "est_minutes": round(time_at(st, tool_change_s), 2),
            "times_at": times_map,
            "line_count": st["lines"],
            "excluded_features": len(feats) - len({o["feature"] for o in approved_seq}),
            "proposed_operations": len(seq),
            "approved_operations": len(approved_seq),
            "proposed_download_url": (f"/api/proposed/{job_id}/{strat_key}.nc"
                                      if strat_key in proposed_files else ""),
            "operations_note": ("Built from the same approved operation set as every "
                                "other strategy; rejected and pending operations are "
                                "excluded from all four."),
            # The ordered operation list, so travel / tool changes / time can be
            # recomputed independently of this service (see the validation test).
            "sequence": [{"feature": o["feature"], "kind": o["kind"], "tool": o["tool"],
                          "x": round(float(o["x"]), 3), "y": round(float(o["y"]), 3)}
                         for o in approved_seq],
        }
        gcode_files[strat_key] = nc_file
    timings["strategies_and_gcode"] = round(time.perf_counter() - t, 3)

    if plan_available:
        gcode_full_text = gcode_files["D"].read_text(encoding="utf-8")
    else:
        gcode_full_text = ""
    gcode_lines = gcode_full_text.splitlines()
    preview_text = "\n".join(gcode_lines[:400])

    # --- toolpath for the 3D viewer (Play is gated on this being non-empty) --
    t = time.perf_counter()
    toolpath = parse_gcode_toolpath(gcode_full_text)
    timings["toolpath_parse"] = round(time.perf_counter() - t, 3)

    # --- feature payload ---------------------------------------------------
    features_out: List[Dict[str, Any]] = []
    flagged_count = machined_count = skipped_count = review_required_count = 0
    category_counts: Dict[str, int] = {}
    solid_map = ctx["assembly"].get("features", {})

    for idx, f in enumerate(feats):
        g_rec = gate_feats[idx]
        in_program = g_rec["state"] in CUTTABLE
        review_list = f.get("review", [])
        is_flagged = len(review_list) > 0
        if is_flagged:
            flagged_count += 1
        if in_program:
            machined_count += 1
        else:
            skipped_count += 1
        if is_flagged and not in_program:
            review_required_count += 1

        exclusion = exclusions.get(idx)
        if exclusion is not None:
            machinability = {
                "feasible": False,
                "category": exclusion["category"],
                "label": exclusion["label"],
                "detail": exclusion["detail"],
            }
        elif g_rec["state"] in CUTTABLE:
            machinability = {
                "feasible": True,
                "category": "machinable",
                "label": "Machinable",
                "detail": "An approved operation is part of strategies A-D.",
            }
        else:
            machinability = {
                "feasible": True,
                "category": "machinable",
                "label": "Machinable (not approved)",
                "detail": ("A geometrically valid operation exists but it is not in the "
                           "executable program: " + g_rec["reason"]),
            }
        category_counts[machinability["category"]] = \
            category_counts.get(machinability["category"], 0) + 1

        skip_reason = None
        if not in_program:
            if exclusion is not None:
                for s in ctx["skipped"]:
                    if f"feature {idx}" in s:
                        skip_reason = s
                        break
            if not skip_reason:
                skip_reason = g_rec["reason"]

        feat_dict = {
            "id": idx,
            "name": f.get("name", f"Feature {idx}"),
            "class": int(f.get("class", -1)),
            "faces": list(f.get("faces", [])),
            "confidence": round(float(f.get("confidence", 0.0)), 2),
            "approach": f.get("approach") or "undetermined",
            "status": "machined" if in_program else "skipped",
            "skip_reason": skip_reason,
            "review_flags": review_list,
            "relabelled_by_rule": bool(f.get("relabelled_by_rule", False)),
            "machinability": machinability,
            "approval": {
                "state": g_rec["state"],
                "reason": g_rec["reason"],
                "in_program": in_program,
                "reviewer": g_rec["reviewer"],
                "decided_at": g_rec["decided_at"],
                "model_version": g_rec["model_version_of_decision"] or model,
                "approvable": exclusion is None,
                "confidence": g_rec["confidence"],
                "disclaimer": gate_mod.DISCLAIMER,
            },
            "solid": (solid_map.get(str(idx)) or {}).get("solid"),
            "shares_face_with_other_features": any(
                fi in ctx["recognition"]["shared_faces"] for fi in f.get("faces", [])),
            "bbox": [round(float(v), 2) for v in f.get("bbox", [])],
            "explanation": explanations[idx] if idx < len(explanations) else None,
        }
        if "diameter" in f:
            feat_dict["diameter"] = round(float(f["diameter"]), 2)
        if "depth" in f:
            feat_dict["depth"] = round(float(f["depth"]), 2)
        if "size" in f:
            feat_dict["size"] = [round(float(v), 2) for v in f["size"]]
        if "centre" in f:
            feat_dict["centre"] = [round(float(v), 2) for v in f["centre"]]

        features_out.append(feat_dict)

    # --- independent verification (digital twin) on the approved program ----
    t = time.perf_counter()
    if not plan_available:
        verification = {
            "status": "empty",
            "program_has_cuts": False,
            "commands_inspected": 0,
            "moves_simulated": 0,
            "cutting_moves": 0,
            "tool_changes": 0,
            "tools_used": [],
            "violations": [],
            "potential_collisions": [],
            "overcut": [],
            "unmachined_features": [],
            "intended_features_checked": 0,
            "critical_warnings": [],
            "recommendations": [
                "Nothing was generated to verify. Review the Features tab exclusion "
                "reasons and the approval states before treating this part as machinable."
            ],
            "simulation": {
                "grid": [0, 0], "cell_mm": 0.0, "machined_area_mm2": 0.0,
                "removed_volume_mm3": 0.0, "stock_volume_mm3": 0.0,
                "removal_fraction": 0.0,
            },
            "reason": ("No executable G-code exists: no operation is approved for "
                       "cutting, so the digital twin had no program to inspect."),
            "checks_not_completed": ["every check: there was no program"],
            "approval": {
                "established": False,
                "operation_markers": 0,
                "operation_features": [],
                "unapproved_cutting_operations": [],
                "cutting_moves_without_marker": 0,
            },
            "disclaimer": (
                "Independent simulation of a research prototype program. Not a safety "
                "certification; a qualified CNC machinist must review the toolpaths "
                "before any physical run."
            ),
        }
    else:
        try:
            verification = verify_gcode(
                gcode_full_text, stock,
                {k: {"diameter": float(v["diameter_mm"]), "type": v["type"]}
                 for k, v in TOOLS_BY_ID.items()},
                features=features_out,
            )
            verification.pop("height", None)
            verification["program_has_cuts"] = verification.get("cutting_moves", 0) > 0
        except Exception as e:
            verification = {"status": "error", "error": str(e)}
    timings["digital_twin"] = round(time.perf_counter() - t, 3)

    # --- approval findings on the twin + no unconditional PASS -------------
    unapproved_ops = [o for o in ops if o["approval"] not in CUTTABLE]
    verification["approval_gate"] = {
        "counts": gate["counts"],
        "features_awaiting_approval": sorted(gate["features"][i]["feature"]
                                             for i in gate["features"]
                                             if gate["features"][i]["state"] == PENDING),
        "features_rejected": sorted(i for i in gate["features"]
                                    if gate["features"][i]["state"] == REJECTED),
        "features_excluded_by_geometry": sorted(i for i in gate["features"]
                                                if gate["features"][i]["state"] == EXCLUDED),
        "unapproved_operations": [
            {"feature": o["feature"], "kind": o["kind"], "tool": o["tool"],
             "state": o["approval"]} for o in unapproved_ops
        ],
        "stale_decisions": gate["stale_decisions"],
        "note": ("Pending and rejected operations are absent from the executable program: "
                 "separate proposed and approved programs are written, and the writer "
                 "refuses an unapproved operation."),
        "disclaimer": gate_mod.DISCLAIMER,
    }
    pending_n = gate["counts"].get(PENDING, 0)
    if verification.get("status") == "pass" and pending_n:
        verification["status"] = "review"
        verification.setdefault("critical_warnings", []).append(
            f"{pending_n} proposed operation(s) are not approved, so this program is not "
            "complete for the part and cannot be reported as a clean pass.")
    if verification.get("status") == "pass" and any(
            v.get("state") not in CUTTABLE for v in
            (verification.get("approval") or {}).get("unapproved_cutting_operations", [])):
        verification["status"] = "fail"

    # --- multi-objective optimization on the approved set ------------------
    t = time.perf_counter()
    try:
        if not approved_ops:
            raise ValueError(
                f"No approved operations: {len(ops)} were proposed but none is approved "
                "for cutting, so the optimizer has no operation set."
            )
        pareto = optimize_multiobjective(
            approved_ops, tool_change_s=tool_change_s,
            baseline_sequences={k: v for k, v in approved_seqs.items() if v},
        )
        if pareto.get("available") and pareto.get("baselines", {}).get("D") \
                and strategies_res.get("D", {}).get("est_minutes"):
            analytic_d = pareto["baselines"]["D"]["objectives"]["cycle_time_min"]
            writer_d = strategies_res["D"]["est_minutes"]
            pareto["estimator_cross_check"] = {
                "strategy": "D",
                "optimizer_model_min": analytic_d,
                "gcode_writer_model_min": writer_d,
                "ratio": round(analytic_d / writer_d, 4) if writer_d else None,
                "travel_agrees": abs(pareto["baselines"]["D"]["objectives"]["travel_mm"]
                                     - strategies_res["D"]["travel_mm"]) < 0.15,
                "note": "The optimizer ranks sequences with an analytic time model; "
                        "the reported cycle time comes from the G-code writer. A ratio "
                        "near 1 means the two agree.",
            }
    except Exception as e:
        pareto = {"available": False,
                  "reason": str(e) if not approved_ops else f"optimizer error: {e}"}
    timings["optimizer"] = round(time.perf_counter() - t, 3)

    # --- setup summary -----------------------------------------------------
    approach_counts: Dict[str, int] = {}
    for f in feats:
        key = f.get("approach") or "undetermined"
        approach_counts[key] = approach_counts.get(key, 0) + 1
    setup_summary = {
        "by_approach": approach_counts,
        "machinable_now": len({o["feature"] for o in approved_ops}),
        "single_setup": "+Z",
        "note": ("This prototype machines one setup only (tool from +Z). Features whose "
                 "approach lies on another face are reported as needing another setup "
                 "instead of being machined from the wrong direction."),
    }

    assumptions = [
        "All dimensions in millimetres (mm); STEP units are normalised to mm",
        "Machined side faces +Z (from top)",
        "Single solid workpiece",
        "Material: Aluminium 6061-T6 cutting parameters",
        "Recognised features: Holes (through/blind) and rectangular pockets",
        "Reference machine: Haas VF-2 class spindle (8100 RPM max)",
        "Rapid traverse assumed: 5000 mm/min (for time estimates only)",
        "Only operations approved for cutting are written into the executable program",
    ]
    if ctx["step_meta"].get("units_normalised"):
        assumptions.insert(
            0,
            f"The STEP header declares '{ctx['step_meta'].get('unit')}'; coordinates were "
            f"scaled by {ctx['step_meta'].get('scale_to_mm'):g} to millimetres before "
            "feature recognition (this OCCT reader keeps the file's own numbers)",
        )

    timings["assemble_total"] = round(time.perf_counter() - t_assemble, 3)
    elapsed_s = round(ctx["geometry_elapsed_s"] + timings["assemble_total"], 2)

    return {
        "part": {
            "file_name": ctx["file_name"],
            "face_count": ctx["face_count"],
            "feature_count": len(feats),
            "stock_size": {
                "x": round(stock["xmax"] - stock["xmin"], 2),
                "y": round(stock["ymax"] - stock["ymin"], 2),
                "z": round(stock["zmax"] - stock["zmin"], 2),
            },
            "bbox": stock,
            "elapsed_s": elapsed_s,
            "part_key": part_key,
            "model_version": model,
            "step_meta": ctx["step_meta"],
            "diagnostics": {
                "verdict": ctx["diagnostics"].get("verdict"),
                "schema": ctx["diagnostics"].get("schema"),
                "unit": ctx["diagnostics"].get("unit"),
                "units_normalised": ctx["diagnostics"].get("units_normalised"),
                "solid_count": ctx["diagnostics"].get("solid_count"),
                "shell_count": ctx["diagnostics"].get("shell_count"),
                "edge_count": ctx["diagnostics"].get("edge_count"),
                "surface_types": ctx["diagnostics"].get("surface_types"),
                "warnings": ctx["diagnostics"].get("warnings", []),
                "disconnected_solid_groups": ctx["diagnostics"].get("disconnected_solid_groups"),
            },
            "assembly": ctx["assembly"],
            "recognition": ctx["recognition"],
            "stage_timings": timings,
        },
        "summary": {
            "found": len(feats),
            "machined": machined_count,
            "skipped": skipped_count,
            "flagged": flagged_count,
            "review_required": review_required_count,
            "by_category": category_counts,
            "approval": gate["counts"],
            "proposed_operations": len(ops),
            "approved_operations": len(approved_ops),
            "awaiting_approval": pending_n,
        },
        "features": features_out,
        "skipped": ctx["skipped"],
        "setup_summary": setup_summary,
        "strategies": strategies_res,
        "chosen_strategy": "D",
        "gcode": {
            "job_id": job_id,
            "line_count": len(gcode_lines),
            "text": preview_text,
            "download_url": f"/api/gcode/{job_id}/D.nc" if plan_available else "",
            "available": plan_available,
            "approved_operation_count": len(approved_ops),
            "proposed_operation_count": len(ops),
            "awaiting_approval": pending_n,
            "proposed_download_url": (f"/api/proposed/{job_id}/D.nc"
                                      if "D" in proposed_files else ""),
            "proposed_label": ("PROPOSED ONLY - NOT APPROVED FOR CUTTING" if ops else ""),
            "reason": "" if plan_available else (
                "No executable G-code was generated: "
                + (f"{pending_n} proposed operation(s) await expert approval."
                   if ops else
                   "no detected feature could be machined in the single +Z setup with "
                   "the available tools.")),
        },
        "toolpath": toolpath,
        "mesh": ctx["mesh"],
        "verification": verification,
        "optimizer": pareto,
        "assumptions": assumptions,
        "disclaimers": [
            "Simulation-verified research prototype only. Has not been cut on a physical machine.",
            "AI confidence is uncalibrated and is never a safety certification.",
            "Approval records who signed off on which operation and when; it does not "
            "make the prediction correct.",
            "Contains no tool-length offsets (TLO) or work coordinate system (WCS) probing.",
            "A qualified CNC machinist must verify all toolpaths, speeds, feeds, and clearances prior to execution.",
        ],
    }


# ---------------------------------------------------------------------------
# Stage 3: expert approval (no geometry / GNN recomputation)
# ---------------------------------------------------------------------------
def apply_approval(job_id: str, feature_ids: List[int], decision: str,
                   reviewer: str = "expert", note: Optional[str] = None) -> Dict[str, Any]:
    """Records an expert decision and rebuilds the program-level payload.

    Refuses (ValueError) to approve a feature whose geometry produced no valid
    operation: approval can remove a feature from the program, never add one that
    the planner could not machine.
    """
    ctx = cached_job(job_id)
    if ctx is None:
        raise KeyError(job_id)
    if decision not in ("approve", "reject"):
        raise ValueError("decision must be 'approve' or 'reject'")
    if not feature_ids:
        raise ValueError("no feature ids were supplied")

    with _JOB_LOCK:
        for fid in feature_ids:
            fid = int(fid)
            if not (0 <= fid < len(ctx["feats"])):
                raise ValueError(f"feature {fid} does not exist in job {job_id}")
            if decision == "approve":
                refusal = can_approve(fid, ctx["exclusions"])
                if refusal:
                    raise ValueError(refusal)
            record_decision(
                part=ctx["part_key"], feature_id=fid, decision=decision,
                feature=ctx["feats"][fid], model=ctx["model_version"],
                reviewer=reviewer, note=note,
                context={"job_id": job_id, "file_name": ctx["file_name"],
                         "approval_states": {
                             str(f): g["state"] for f, g in
                             gate_mod.evaluate(ctx["feats"], ctx["exclusions"],
                                               ctx["explanations"],
                                               ctx["model_version"],
                                               gate_mod.latest_decisions(ctx["part_key"]),
                                               ctx["part_key"])["features"].items()}},
            )
        _cache_job(ctx)
        return _assemble(ctx)


def approval_log(job_id: Optional[str] = None) -> Dict[str, Any]:
    """Approval records for one cached job (or the whole log)."""
    ctx = cached_job(job_id) if job_id else None
    part = ctx["part_key"] if ctx else None
    rows = gate_mod.load_records(part)
    return {
        "count": len(rows),
        "part_key": part,
        "model_version": gate_mod.model_version(),
        "records": rows[-50:],
        "log_path": str(gate_mod.APPROVAL_FILE),
        "note": ("Append-only. A decision applies only while the model checksum and the "
                 "feature's face set match; otherwise it is reported as stale."),
    }
