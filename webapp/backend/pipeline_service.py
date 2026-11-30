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
from m2_graph_builder import build_graph, _bbox_diag
from m0_preprocess import load_and_measure, build_model_graph
from m3_predict import load_model, NAMES
from m4_feature_grouper import predict_probs, extract_features, bbox_of, find_approach
from m4b_mine_signatures import signature
from m4c_validate import load_allowed
from m5_process_planner import (
    plan_operations_detailed, optimize_sequence, sequence_metrics,
    order_points, RAPID_MM_MIN, TOOLS_BY_ID, MACHINABLE_CLASSES,
    HOLE_CLASSES, POCKET_CLASSES, SLOT_CLASSES, STEP_CLASSES,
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
from .assembly_inference import graph_and_probs
from .uncertainty import assess as assess_uncertainty, summarise as summarise_uncertainty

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
    conf = float(f.get("confidence", 1.0))
    if conf < 0.90:
        reasons.append(
            f"model confidence {conf:.2f} (mean softmax of its own top-1 class) is "
            "below the 0.90 acceptance threshold; this probability is uncalibrated")
    # A single cylindrical face the model calls an O-ring is the signature of a
    # split feature: the wall and its floor were labelled as different classes, so
    # connected grouping could not join them. Report it; do not relabel it.
    if len(f.get("faces") or []) == 1 and int(f.get("class", -1)) == 11:
        reasons.append(
            "single-face O-ring group: the model may have labelled one hole wall and "
            "its floor as different classes, so one physical feature may be split in "
            "two; the planner has no O-ring strategy")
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
    # One import path for the CLI and the web app: units are normalised to mm
    # before any geometry-dependent measurement (areas, radii, bboxes, tensors).
    measured = load_and_measure(str(step_file_path))
    shape, faces, infos = measured["shape"], measured["faces"], measured["infos"]
    step_meta = measured["step_meta"]
    # Whether the part had to be turned into its machining frame (and how much)
    # travels with the payload so recognition results can never be misread.
    orientation = measured.get("orientation") or {"applied": False}
    if not faces:
        raise ValueError("No B-Rep faces found in the STEP model.")
    mark("step_load", t)
    timings["face_properties"] = 0.0  # measured together with the import

    # 2. Per-solid inventory and feature -> solid mapping (assembly awareness).
    #    Runs before diagnostics so one pass over the B-Rep feeds both.
    t = time.perf_counter()
    inv = solid_inventory(shape, face_infos=infos)
    mark("solid_inventory", t)

    t = time.perf_counter()
    diagnostics = inspect_step(str(step_file_path), shape=shape, meta=step_meta,
                               face_infos=infos, solid_reports=inv["solids"])
    mark("step_diagnostics", t)

    # 3+4. Graph construction and GNN prediction. A single-solid file keeps the
    #      original single-graph path; a multi-solid file is encoded and predicted
    #      solid by solid (own frame, own bounding-box scale), because the model was
    #      trained on single-solid parts. See backend/assembly_inference.py.
    g, probs, per_solid = graph_and_probs(shape, faces, infos, _MODEL,
                                          inv["solid_count"])
    # The axis-canonicalisation setting is recorded so the payload cannot claim a
    # preprocessing step that did (or did not) run.
    per_solid["axis_canonicalised"] = False
    # The helper measures graph construction and inference separately; a combined
    # total is deliberately NOT added, because Research Lab shows each stage's share
    # of the analysis and an overlapping total would double-count them.
    for k, v in (per_solid.get("timings") or {}).items():
        timings[k] = v

    # 5. Face grouping into features
    t = time.perf_counter()
    feats = extract_features(faces, probs, g, infos=infos)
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
            # One confidence statement is enough: the XAI decision and the
            # confidence threshold express the same fact from two modules.
            if extra.startswith("model top-1") and any(
                    r.startswith("model confidence") for r in f["review"]):
                continue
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
        "per_solid_gnn": bool(per_solid.get("applied")),
        "per_solid_inference": per_solid,
        "note": (("Each solid was encoded and predicted in its own canonical frame and "
                  "bounding-box scale (the model was trained on single-solid parts), then "
                  "merged into one disjoint graph: no message passes between solids. "
                  "Features are mapped to the solid that owns most of their faces.")
                 if per_solid.get("applied") else
                 ("Solid identity, volume, area and face ownership are preserved and "
                  "each feature is mapped to the solid that owns most of its faces. "
                  "This file was predicted on one merged B-Rep graph: "
                  + str(per_solid.get("reason") or "single solid") + ".")),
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
        "orientation": orientation,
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
    infos = ctx["infos"]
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
    proposed_stats: Dict[str, Dict[str, Any]] = {}

    for strat_key, strat_label in strategies_defs:
        seq = seqs[strat_key]
        approved_seq = [o for o in seq if o["approval"] in CUTTABLE]
        approved_seqs[strat_key] = approved_seq

        # The proposed program is always written: it is what an expert reviews,
        # and it is marked so it can never be mistaken for a runnable file.
        if proposed_available:
            try:
                p_file = RUNTIME_DIR / f"{job_id}_{strat_key}_proposed.nc"
                proposed_stats[strat_key] = write_gcode(
                    seq, stock, str(p_file), strat_label + " (proposed)",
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
                # Geometry exclusions only: a pending or rejected feature was not
                # "excluded before sequencing", and reporting it as such hid the
                # difference between "cannot be machined" and "not approved yet".
                "excluded_features": len(exclusions),
                "not_in_program_features": len(feats) - len({o["feature"] for o in approved_seq}),
                "proposed_operations": len(seq),
                "approved_operations": 0,
                "proposed_download_url": (f"/api/proposed/{job_id}/{strat_key}.nc"
                                          if strat_key in proposed_files else ""),
                "sequence": [],
                # The proposal is measured even when it is not executable, so the
                # plan is not blank for a part that is merely awaiting approval.
                # These numbers describe the PROPOSED program only.
                "proposed_tool_changes": (sequence_metrics(seq)["tool_changes"] if seq else None),
                "proposed_travel_mm": (sequence_metrics(seq)["travel_mm"] if seq else None),
                "proposed_est_minutes": (round(time_at(proposed_stats[strat_key], tool_change_s), 2)
                                         if strat_key in proposed_stats and seq else None),
                "experimental": True,
                "metrics_source": ("proposed_gcode_writer" if strat_key in proposed_stats else None),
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
            "excluded_features": len(exclusions),
            "not_in_program_features": len(feats) - len({o["feature"] for o in approved_seq}),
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
    # The proposed program is parsed too. Without it, a part whose operations are
    # all awaiting approval had no toolpath at all, so the viewer's Play control
    # disappeared for imported files while bundled parts (whose features happen to
    # be auto-approved) kept it. Playback now always uses the same viewer code and
    # says which program it is animating.
    t = time.perf_counter()
    toolpath = parse_gcode_toolpath(gcode_full_text)
    proposed_text = ""
    if not plan_available and "D" in proposed_files:
        try:
            proposed_text = proposed_files["D"].read_text(encoding="utf-8")
        except OSError:
            proposed_text = ""
    toolpath_proposed = parse_gcode_toolpath(proposed_text) if proposed_text else None
    if toolpath.get("cuts"):
        toolpath_source = "approved"
    elif toolpath_proposed and toolpath_proposed.get("cuts"):
        toolpath_source = "proposed"
    else:
        toolpath_source = "none"
    timings["toolpath_parse"] = round(time.perf_counter() - t, 3)

    # --- feature payload ---------------------------------------------------
    features_out: List[Dict[str, Any]] = []
    flagged_count = machined_count = skipped_count = review_required_count = 0
    category_counts: Dict[str, int] = {}
    assessments: List[Dict[str, Any]] = []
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

        # What the system knows about this feature, as evidence rather than one
        # blended number: geometry completeness, training-signature membership, the
        # (uncalibrated) probability evidence, and the resulting abstention state.
        assessment = assess_uncertainty(
            f, explanations[idx] if idx < len(explanations) else {},
            _ALLOWED, infos, MACHINABLE_CLASSES)
        assessments.append(assessment)

        feat_dict = {
            "id": idx,
            "name": f.get("name", f"Feature {idx}"),
            "class": int(f.get("class", -1)),
            "faces": list(f.get("faces", [])),
            "confidence": round(float(f.get("confidence", 0.0)), 3),
            "confidence_kind": f.get("confidence_kind", "mean softmax probability"),
            "assigned_class_probability": round(
                float(f.get("assigned_class_probability", f.get("confidence", 0.0))), 3),
            "model_predicted_class": f.get("model_predicted_class", int(f.get("class", -1))),
            "label_source": f.get("label_source", "model"),
            "approach": f.get("approach") or "undetermined",
            "status": "machined" if in_program else "skipped",
            "skip_reason": skip_reason,
            "review_flags": review_list,
            "relabelled_by_rule": bool(f.get("relabelled_by_rule", False)),
            "completed_from_floor": bool(f.get("completed_from_floor", False)),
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
            "recognition": assessment,
            "explanation": explanations[idx] if idx < len(explanations) else None,
            # --- Phase 2 hybrid evidence, kept separate from the model's guess --
            # is_machining_feature is the distinction the payload must make
            # explicit: a face the GNN called a feature is a *candidate*; only a
            # candidate whose geometry satisfies its class is a machining feature.
            "recognition_state": f.get("recognition_state"),
            "is_machining_feature": bool(f.get("is_machining_feature", False)),
            "claimed_class": f.get("claimed_class"),
            "claimed_class_name": f.get("claimed_class_name"),
            "evidence": f.get("evidence"),
            "centre_source": f.get("centre_source", "bbox"),
            "split_by_axis_line": f.get("split_by_axis_line"),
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

    # When no executable program exists, the twin has nothing to certify - but the
    # proposed program can still be inspected, clearly labelled as a proposal, so a
    # reviewer has something concrete before approving anything.
    if verification.get("status") == "empty" and proposed_text:
        try:
            vp = verify_gcode(
                proposed_text, stock,
                {k: {"diameter": float(v["diameter_mm"]), "type": v["type"]}
                 for k, v in TOOLS_BY_ID.items()},
                features=features_out,
            )
            vp.pop("height", None)
            # "Not approved" is the definition of a proposed program, so the
            # approval-marker violations are excluded from this check; otherwise
            # every proposal would be reported as FAIL for the wrong reason.
            geom_viol = [v for v in (vp.get("violations") or [])
                         if "approv" not in str(v.get("type", "")).lower()]
            verification["proposed_program"] = {
                "scope": "proposed_only_not_approved",
                "status": ("pass" if not geom_viol and not vp.get("potential_collisions")
                           else "review"),
                "cutting_moves": vp.get("cutting_moves", 0),
                "violations": len(geom_viol),
                "potential_collisions": len(vp.get("potential_collisions") or []),
                "unmachined_features": len(vp.get("unmachined_features") or []),
                "removed_volume_mm3": (vp.get("simulation") or {}).get("removed_volume_mm3"),
                "note": ("This verdict describes the PROPOSED program, which is not "
                         "approved for cutting. It is not an executable-program result "
                         "and does not replace approval."),
            }
        except Exception as e:  # noqa: BLE001
            verification["proposed_program"] = {"scope": "proposed_only_not_approved",
                                                "status": "error", "error": str(e)}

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
    # --- setup analysis (which orientations the part would need) ------------
    # This is an analysis of the recognised geometry, not a second program: the
    # planner still produces toolpaths for the +Z setup only. Grouping the features
    # by tool-approach direction is what tells an operator whether the part needs
    # re-fixturing, and it is reported per setup rather than as one flat count.
    proposed_ids = {o["feature"] for o in ops}
    approved_ids = {o["feature"] for o in approved_ops}
    groups: Dict[str, List[int]] = {}
    for idx, f in enumerate(feats):
        groups.setdefault(f.get("approach") or "undetermined", []).append(idx)
    required_setups = []
    for axis in sorted(groups, key=lambda a: (a != "+Z", a == "undetermined", a)):
        ids = groups[axis]
        planned = [i for i in ids if i in approved_ids]
        proposed_here = [i for i in ids if i in proposed_ids]
        if axis == "+Z":
            status = "planned"
            note = ("Sequenced toolpaths exist for this setup: the tool comes from +Z, "
                    "which is the only orientation the planner generates G-code for.")
        elif axis == "undetermined":
            status = "unknown"
            note = ("No tool-approach direction could be derived from the face normals, "
                    "so this feature cannot be assigned to any setup.")
        else:
            status = "not_planned"
            note = (f"Reaching these features needs the part re-fixtured so the tool can "
                    f"approach from {axis}. No toolpath is generated for that "
                    "orientation, and none is implied: the feature is excluded rather "
                    "than machined from the wrong direction.")
        required_setups.append({
            "approach": axis,
            "feature_ids": ids,
            "feature_count": len(ids),
            "proposed_operation_features": len(proposed_here),
            "approved_operation_features": len(planned),
            "status": status,
            "note": note,
        })
    additional = [s for s in required_setups
                  if s["approach"] not in ("+Z", "undetermined") and s["feature_count"]]
    setup_summary = {
        "by_approach": approach_counts,
        "machinable_now": len(approved_ids),
        "single_setup": "+Z",
        "setup_count": 1 + len(additional),
        "additional_setups_required": len(additional),
        "required_setups": required_setups,
        "multi_setup_supported": False,
        "what_a_second_setup_would_need": [
            "a machining frame per approach direction (rotate the stock box, feature "
            "centres and depths into the new tool axis) - not implemented",
            "a fixture/datum model and work-offset (WCS) handling - not implemented",
            "tool and holder accessibility plus collision checks from the new "
            "direction - only the +Z ray is checked today",
            "a digital-twin discretisation for the re-oriented stock - the twin "
            "rasterises one +Z grid",
            "operation ordering that respects which features must be cut before the "
            "part is turned over - not implemented",
        ],
        "note": ("Feature approach directions are measured from the face normals, so the "
                 "number of setups the part needs is known even though only the +Z setup "
                 "is sequenced. Features on other faces are reported per setup and "
                 "excluded from the program; no setup plan is invented for them."),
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

    unc_summary = summarise_uncertainty(assessments)
    recognised_count = unc_summary["by_state"].get("recognised", 0)
    abstained_count = unc_summary["abstained"]
    measurable_count = 0
    for f in feats:
        d_val = f.get("depth")
        if d_val is None or float(d_val) <= 1e-6:
            continue
        cls_id = int(f.get("class", -1))
        if cls_id in HOLE_CLASSES and "diameter" not in f:
            continue
        if cls_id in (POCKET_CLASSES | SLOT_CLASSES | STEP_CLASSES):
            sz = f.get("size")
            if not sz or min(sz) <= 1e-6:
                continue
        measurable_count += 1

    machinable_count = category_counts.get("machinable", 0)
    planner_excluded_count = len(exclusions)
    proposed_features_count = len(proposed_ids)
    auto_approved_count = gate["counts"].get(AUTO_APPROVED, 0)
    human_approved_count = gate["counts"].get(APPROVED, 0)
    approved_features_count = auto_approved_count + human_approved_count
    pending_features_count = gate["counts"].get(PENDING, 0)
    rejected_features_count = gate["counts"].get(REJECTED, 0)
    excluded_features_count = gate["counts"].get(EXCLUDED, 0)
    awaiting_ops_count = sum(1 for o in ops if o.get("approval") == PENDING)
    rejected_ops_count = sum(1 for o in ops if o.get("approval") == REJECTED)

    accounting = {
        "units": {
            "feature_counts": "detected B-Rep feature groups (partitioned without double-counting)",
            "operation_counts": "planned machining operations (one feature may produce multiple operations, e.g. spot + drill)",
        },
        "detected_features": len(feats),
        "recognition": {
            "recognised_features": recognised_count,
            "abstained_features": abstained_count,
            "by_state": unc_summary["by_state"],
            "note": "Recognition abstentions reflect model uncertainty, unseen signatures, or unmeasurable/unsupported classes.",
        },
        "measurement": {
            "measurable_features": measurable_count,
            "unmeasurable_features": len(feats) - measurable_count,
        },
        "planning": {
            "machinable_features": machinable_count,
            "planner_excluded_features": planner_excluded_count,
            "exclusions_by_category": {k: v for k, v in category_counts.items() if k != "machinable"},
            "note": "Planner exclusions are geometric, setup (+Z), or tool-library constraints; they are independent of AI abstention.",
        },
        "approval": {
            "proposed_features": proposed_features_count,
            "approved_features": approved_features_count,
            "pending_review_features": pending_features_count,
            "rejected_features": rejected_features_count,
            "excluded_features": excluded_features_count,
            "auto_approved_features": auto_approved_count,
            "human_approved_features": human_approved_count,
        },
        "operations": {
            "proposed_operations": len(ops),
            "approved_operations": len(approved_ops),
            "awaiting_approval_operations": awaiting_ops_count,
            "rejected_operations": rejected_ops_count,
        },
        "reconciliation": {
            "flagged_features": flagged_count,
            "abstained_features": abstained_count,
            "planner_excluded_features": planner_excluded_count,
            "skipped_features": skipped_count,
            "skipped_breakdown": {
                "planner_excluded_features": excluded_features_count,
                "pending_review_features": pending_features_count,
                "rejected_features": rejected_features_count,
            },
            "invariants_ok": (
                recognised_count + abstained_count == len(feats)
                and machinable_count + planner_excluded_count == len(feats)
                and approved_features_count + pending_features_count + rejected_features_count + excluded_features_count == len(feats)
                and skipped_count == excluded_features_count + pending_features_count + rejected_features_count
            ),
        },
    }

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
            # Evidence that the part was turned into its machining frame before
            # measurement (empty/false for an axis-aligned part, whose result is
            # unchanged).  Surfaced so a re-orientation is never invisible.
            "orientation": ctx.get("orientation") or {"applied": False},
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
            "accounting": accounting,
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
            "proposed_text": "\n".join(proposed_text.splitlines()[:400]),
            "proposed_line_count": len(proposed_text.splitlines()),
            "reason": "" if plan_available else (
                "No executable G-code was generated: "
                + (f"{pending_n} proposed operation(s) await expert approval."
                   if ops else
                   "no detected feature could be machined in the single +Z setup with "
                   "the available tools.")),
        },
        "toolpath": toolpath,
        "toolpath_proposed": toolpath_proposed,
        "toolpath_source": toolpath_source,
        "mesh": ctx["mesh"],
        "verification": verification,
        "optimizer": pareto,
        "uncertainty": summarise_uncertainty(assessments),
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
