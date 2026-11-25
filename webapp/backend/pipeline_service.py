"""
webapp/backend/pipeline_service.py
Wraps the existing research pipeline (src/) for use by the web API.
- Reproduces the CLI run_pipeline.py flow EXACTLY.
- Thread-safe via a single-job threading.Lock (OCC/PyTorch not concurrency-safe).
- Writes generated G-code and temporary files only to webapp/runtime/.
- NEVER modifies any file in src/, tables/, results/, data/.

Adds (audit/restoration work):
  * STEP file diagnostics (schema, units, solids, warnings) from m1_cad_reader
  * per-feature XAI explanation and uncertainty from explain.py
  * Pareto front from optimizer.py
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
from m6_gcode_writer import write_gcode

# Webapp modules
from .mesh import mesh_shape
from .gcode_preview import parse_gcode_toolpath
from .explain import explain_feature, review_flags_from_explanation
from .gcode_verify import verify_gcode
from .optimizer import optimize as optimize_multiobjective
from .step_lab import inspect_step

TOOL_CHANGE_TESTS = (1.2, 3.0, 8.0, 15.0)

# Single job execution lock
_JOB_LOCK = threading.Lock()

# Global model cache (loaded once)
_MODEL = None
_ALLOWED = None
_INIT_LOCK = threading.Lock()

RUNTIME_DIR = PROJECT_ROOT / "webapp" / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)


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


def _execute_pipeline(
    step_file_path: str,
    tool_change_s: float,
    job_id: str
) -> Dict[str, Any]:
    t_start = time.perf_counter()

    # 0. File diagnostics (independent of the ML pipeline)
    diagnostics = inspect_step(step_file_path)

    # 1. Load CAD model
    shape = load_step(str(step_file_path))
    step_meta = dict(LAST_STEP_META)
    _, faces = get_faces(shape)
    if not faces:
        raise ValueError("No B-Rep faces found in the STEP model.")

    # 2. Build graph with canonical axes
    g = canonical_axes(build_graph(shape))

    # 3. GNN feature prediction
    probs = predict_probs(_MODEL, g)
    feats = extract_features(faces, probs, g)

    # 4. Review reasons (original rule) + XAI-driven review reasons
    infos = [face_info(f) for f in faces]
    explanations: List[Dict[str, Any]] = []
    for f in feats:
        f["review"] = review_reasons(f, infos, _ALLOWED)
        try:
            ex = explain_feature(f, faces, probs, g, NAMES, extra_infos=infos)
        except Exception as e:
            ex = {"decision": "unknown", "error": str(e), "evidence": [],
                  "model": {}, "geometry": {}}
        explanations.append(ex)
        for extra in review_flags_from_explanation(f, ex):
            if extra not in f["review"]:
                f["review"].append(extra)

    # 5. Stock bounding box
    x0, y0, z0, x1, y1, z1 = bbox_of(faces)
    stock = {
        "xmin": float(x0), "ymin": float(y0), "zmin": float(z0),
        "xmax": float(x1), "ymax": float(y1), "zmax": float(z1)
    }

    # 6. Process planning. Every detected feature is either an operation or an
    #    exclusion with a machine-readable category; nothing is dropped silently.
    ops, skipped, exclusions = plan_operations_detailed(feats, stock)
    machined_feat_indices = {o["feature"] for o in ops}
    plan_available = len(ops) > 0

    # 7. Four machining strategies
    strategies_defs = [
        ("A", "Strategy A naive: feature by feature, found order", ops),
        ("B", "Strategy B feature order optimized, no tool grouping", spatial_only(ops)),
        ("C", "Strategy C tool-grouped, found order", tool_grouped_found_order(ops)),
        ("D", "Strategy D tool-grouped + shortest route (ours)", optimize_sequence(ops)),
    ]

    strategies_res = {}
    gcode_files = {}

    for strat_key, strat_label, seq in strategies_defs:
        if not plan_available:
            # No operations means no program. Reporting "0.0 mm travel / 0.00 min"
            # would claim a genuine zero-length machining result, so the strategy is
            # reported as unavailable instead, with the reason attached.
            strategies_res[strat_key] = {
                "key": strat_key,
                "label": strat_label,
                "available": False,
                "tool_changes": None,
                "travel_mm": None,
                "est_minutes": None,
                "times_at": {},
                "line_count": 0,
                "excluded_features": len(feats),
                "reason": (
                    f"No machinable operations: all {len(feats)} detected features "
                    "were excluded before sequencing, so this strategy has no program. "
                    "The exclusion reasons are on the Features tab."
                ),
            }
            continue
        nc_file = RUNTIME_DIR / f"{job_id}_{strat_key}.nc"
        st = write_gcode(seq, stock, str(nc_file), strat_label)
        m = sequence_metrics(seq)
        times_map = {
            f"{t:g}s": round(time_at(st, t), 2) for t in TOOL_CHANGE_TESTS
        }
        strategies_res[strat_key] = {
            "key": strat_key,
            "label": strat_label,
            "available": True,
            "tool_changes": m["tool_changes"],
            "travel_mm": m["travel_mm"],
            "est_minutes": round(time_at(st, tool_change_s), 2),
            "times_at": times_map,
            "line_count": st["lines"],
            "excluded_features": len(feats) - len(machined_feat_indices),
        }
        gcode_files[strat_key] = nc_file

    # Strategy D details (empty when no program was generated)
    if plan_available:
        with open(gcode_files["D"], "r", encoding="utf-8") as f:
            gcode_full_text = f.read()
    else:
        gcode_full_text = ""

    gcode_lines = gcode_full_text.splitlines()
    preview_text = "\n".join(gcode_lines[:400])

    # 8. Toolpath parsing for 3D viewer
    toolpath = parse_gcode_toolpath(gcode_full_text)

    # 9. 3D Face tessellation
    mesh_data = mesh_shape(shape, faces, stock, deflection=0.1)

    # 10. Structured feature cards
    features_out = []
    flagged_count = 0
    machined_count = 0
    skipped_count = 0
    review_required_count = 0
    category_counts: Dict[str, int] = {}

    for idx, f in enumerate(feats):
        is_machined = idx in machined_feat_indices
        review_list = f.get("review", [])
        is_flagged = len(review_list) > 0

        if is_flagged:
            flagged_count += 1
        if is_machined:
            machined_count += 1
        else:
            skipped_count += 1
        if is_flagged and not is_machined:
            review_required_count += 1

        # Machinability is decided from geometry and the tool library, never from
        # the model's confidence. The two are reported separately.
        exclusion = exclusions.get(idx)
        machinability = {
            "feasible": exclusion is None,
            "category": exclusion["category"] if exclusion else "machinable",
            "label": exclusion["label"] if exclusion else "Machinable",
            "detail": exclusion["detail"] if exclusion else
                      "An operation was generated and is part of strategies A-D.",
        }
        category_counts[machinability["category"]] = \
            category_counts.get(machinability["category"], 0) + 1

        # Locate skip reason if skipped
        skip_reason = None
        if not is_machined:
            for s in skipped:
                if f"feature {idx}" in s:
                    skip_reason = s
                    break
            if not skip_reason:
                skip_reason = "Unsupported feature geometry or tool unavailable"

        feat_dict = {
            "id": idx,
            "name": f.get("name", f"Feature {idx}"),
            "class": int(f.get("class", -1)),
            "faces": list(f.get("faces", [])),
            "confidence": round(float(f.get("confidence", 0.0)), 2),
            "approach": f.get("approach") or "undetermined",
            "status": "machined" if is_machined else "skipped",
            "skip_reason": skip_reason,
            "review_flags": review_list,
            "relabelled_by_rule": bool(f.get("relabelled_by_rule", False)),
            "machinability": machinability,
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

    # 11. Independent G-code verification (digital twin) on strategy D
    if not plan_available:
        # There is no program to verify. Saying "pass" or "review" over an empty
        # file would imply a successful check, so the review is reported as not run.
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
                "reasons before treating this part as machinable."
            ],
            "simulation": {
                "grid": [0, 0], "cell_mm": 0.0, "machined_area_mm2": 0.0,
                "removed_volume_mm3": 0.0, "stock_volume_mm3": 0.0,
                "removal_fraction": 0.0,
            },
            "reason": ("No G-code was generated because no feature was machinable, "
                       "so the digital twin had no program to inspect."),
            "checks_not_completed": ["every check: there was no program"],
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
            # keep the payload small: the height field is not sent to the browser
            verification.pop("height", None)
            verification["program_has_cuts"] = verification.get("cutting_moves", 0) > 0
        except Exception as e:
            verification = {"status": "error", "error": str(e)}

    # 12. Multi-objective optimization (Pareto front)
    try:
        if not plan_available:
            raise ValueError(
                f"No machinable operations: all {len(feats)} detected features were "
                "excluded before sequencing, so the optimizer has no operation set."
            )
        pareto = optimize_multiobjective(
            ops, tool_change_s=tool_change_s,
            # The four reference sequences were already built above; passing them
            # in avoids re-running the OR-Tools TSP four more times.
            baseline_sequences={k: seq for k, _label, seq in strategies_defs},
        )
        # Cross-check: the optimizer scores sequences with its own analytic model,
        # while the API reports times from the actual G-code writer. Report the
        # disagreement instead of hiding it.
        if pareto.get("available"):
            analytic_d = pareto["baselines"]["D"]["objectives"]["cycle_time_min"]
            writer_d = strategies_res["D"]["est_minutes"]
            pareto["estimator_cross_check"] = {
                "strategy": "D",
                "optimizer_model_min": analytic_d,
                "gcode_writer_model_min": writer_d,
                "ratio": round(analytic_d / writer_d, 4) if writer_d else None,
                "note": "The optimizer ranks sequences with an analytic time model; "
                        "the reported cycle time comes from the G-code writer. A ratio "
                        "near 1 means the two agree; the gap is the cost of ignoring "
                        "exact per-move geometry.",
            }
    except Exception as e:
        pareto = {"available": False,
                  "reason": str(e) if not plan_available else f"optimizer error: {e}"}

    # 13. Setup / feasibility summary: which faces of the part could be reached at
    #     all, and how many detected features that leaves per approach direction.
    approach_counts: Dict[str, int] = {}
    for f in feats:
        key = f.get("approach") or "undetermined"
        approach_counts[key] = approach_counts.get(key, 0) + 1
    setup_summary = {
        "by_approach": approach_counts,
        "machinable_now": len(machined_feat_indices),
        "single_setup": "+Z",
        "note": (
            "This prototype machines one setup only (tool from +Z). Features whose "
            "approach lies on another face are reported as needing another setup "
            "instead of being machined from the wrong direction."
        ),
    }

    assumptions = [
        "All dimensions in millimetres (mm); STEP units are normalised to mm",
        "Machined side faces +Z (from top)",
        "Single solid workpiece",
        "Material: Aluminium 6061-T6 cutting parameters",
        "Recognised features: Holes (through/blind) and rectangular pockets",
        "Reference machine: Haas VF-2 class spindle (8100 RPM max)",
        "Rapid traverse assumed: 5000 mm/min (for time estimates only)",
    ]
    if step_meta.get("units_normalised"):
        assumptions.insert(
            0,
            f"The STEP header declares '{step_meta.get('unit')}'; coordinates were "
            f"scaled by {step_meta.get('scale_to_mm'):g} to millimetres before feature "
            "recognition (this OCCT reader keeps the file's own numbers)",
        )

    elapsed_s = round(time.perf_counter() - t_start, 2)

    return {
        "part": {
            "file_name": Path(step_file_path).name,
            "face_count": len(faces),
            "feature_count": len(feats),
            "stock_size": {
                "x": round(stock["xmax"] - stock["xmin"], 2),
                "y": round(stock["ymax"] - stock["ymin"], 2),
                "z": round(stock["zmax"] - stock["zmin"], 2),
            },
            "bbox": stock,
            "elapsed_s": elapsed_s,
            "step_meta": step_meta,
            "diagnostics": {
                "verdict": diagnostics.get("verdict"),
                "schema": diagnostics.get("schema"),
                "unit": diagnostics.get("unit"),
                "units_normalised": diagnostics.get("units_normalised"),
                "solid_count": diagnostics.get("solid_count"),
                "shell_count": diagnostics.get("shell_count"),
                "edge_count": diagnostics.get("edge_count"),
                "surface_types": diagnostics.get("surface_types"),
                "warnings": diagnostics.get("warnings", []),
                "disconnected_solid_groups": diagnostics.get("disconnected_solid_groups"),
            },
        },
        "summary": {
            "found": len(feats),
            "machined": machined_count,
            "skipped": skipped_count,
            "flagged": flagged_count,
            "review_required": review_required_count,
            "by_category": category_counts,
        },
        "features": features_out,
        "skipped": skipped,
        "setup_summary": setup_summary,
        "strategies": strategies_res,
        "chosen_strategy": "D",
        "gcode": {
            "job_id": job_id,
            "line_count": len(gcode_lines),
            "text": preview_text,
            "download_url": f"/api/gcode/{job_id}/D.nc" if plan_available else "",
            "available": plan_available,
            "reason": "" if plan_available else (
                "No G-code was generated: no detected feature could be machined in "
                "the single +Z setup with the available tools."),
        },
        "toolpath": toolpath,
        "mesh": mesh_data,
        "verification": verification,
        "optimizer": pareto,
        "assumptions": assumptions,
        "disclaimers": [
            "Simulation-verified research prototype only. Has not been cut on a physical machine.",
            "Contains no tool-length offsets (TLO) or work coordinate system (WCS) probing.",
            "A qualified CNC machinist must verify all toolpaths, speeds, feeds, and clearances prior to execution.",
        ],
    }
