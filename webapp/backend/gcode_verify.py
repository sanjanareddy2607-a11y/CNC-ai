"""
webapp/backend/gcode_verify.py
G-code Digital Twin & Independent Safety Verification (research feature 4).

This is an independent reader. It does not import the G-code writer and never
trusts the generator's own bookkeeping: it re-parses the .nc text, tracks modal
state, re-simulates every move on a 2.5D height field and then compares the
simulated result with the intended machining features that were recognised in
the CAD model.

Checks that are performed (each is reported separately):
  * modal state tracking: G0/G1/G2/G3, G20/G21, G90/G91, G17/18/19, G54..G59
  * tool selection (T.. M6), spindle commands (M3/M4/M5), feed rates (F)
  * every cutting move has an active tool and a running spindle
  * sideway rapids below the retract plane (collision risk)
  * rapid plunge into material that was never cut (collision risk)
  * Z below the stock bottom plus breakthrough allowance (over-deep cutting)
  * XY outside the stock envelope (out-of-stock movement)
  * invalid or missing feed rates, missing end-of-program
  * unsupported/unknown G and M codes
  * 2.5D stock removal vs. intended holes/pockets (overcut + unmachined regions)

Limits of the twin, reported explicitly rather than hidden:
  * no tool holder, fixture or clamp geometry, so holder/fixture collisions are
    not simulated;
  * no controller-specific cycle macros, no tool-length offsets, no machine
    kinematics (the program is 3-axis only);
  * 2.5D height field: undercuts and side-wall scallops are approximated at the
    configured grid resolution.

This is a research/simulation aid. It is NOT certification for physical cutting.
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

WORD_RE = r"([A-Za-z])\s*([-+]?(?:\d+\.?\d*|\.\d+))"
import re
WORD = re.compile(WORD_RE)
COMMENT = re.compile(r"\([^)]*\)")
# The writer marks every operation block with its approval state; the twin reads
# that marker itself instead of trusting the generator's bookkeeping.
OP_MARKER = re.compile(r"\(\s*OP\s+feature\s*=\s*(\d+)\s+approval\s*=\s*([A-Za-z_]+)"
                       r"(?:[^)]*?\bop\s*=\s*(\d+))?",
                       re.IGNORECASE)
CUTTABLE_APPROVAL = ("approved", "auto_approved")
MAX_FEED_MM_MIN = 20000.0     # above this a feed word is treated as a programming error
ALLOWED_G = {0, 1, 17, 20, 21, 40, 49, 54, 55, 56, 57, 58, 59, 80, 90, 94}
DEMO_ONLY_G = {2, 3, 18, 19, 73, 81, 82, 83, 91}
ALLOWED_M = {3, 4, 5, 6, 8, 9, 30}
BREAKTHROUGH_ALLOWANCE = 1.0   # THROUGH_EXTRA in m5_process_planner
SAFE_Z = 2.0                   # R_PLANE in m5_process_planner


def _strip(line: str) -> str:
    return COMMENT.sub("", line).strip()


def parse_program(text: str) -> Dict[str, Any]:
    """Independent modal G-code parser. Returns moves plus programming state."""
    moves: List[Dict[str, Any]] = []
    state = {
        "motion": None, "units_mm": True, "absolute": True, "plane": 17,
        "work_offset": None, "tool": None, "pending_tool": None,
        "spindle_on": False, "spindle_dir": None, "spindle_rpm": None,
        "feed": None, "pos": [0.0, 0.0, 20.0],
    }
    unknown_g, unknown_m, issues = [], [], []
    tool_changes = []
    op_markers = []
    line_count = 0

    for lineno, raw in enumerate(text.splitlines(), 1):
        marker = OP_MARKER.search(raw)
        if marker:
            op_markers.append({"line": lineno, "feature": int(marker.group(1)),
                               "approval": marker.group(2).lower(),
                               "operation": int(marker.group(3)) if marker.group(3) else None})
        line = _strip(raw)
        if not line:
            continue
        line_count += 1
        words = WORD.findall(line)
        coords = {}
        saw_g = None
        for letter, value in words:
            letter, value = letter.upper(), float(value)
            if letter == "G":
                code = int(value)
                if code not in ALLOWED_G:
                    if code in DEMO_ONLY_G:
                        unknown_g.append({"line": lineno, "code": f"G{code}",
                                          "reason": "not produced by the writer; "
                                                    "simulator does not model it"})
                    else:
                        unknown_g.append({"line": lineno, "code": f"G{code}",
                                          "reason": "unknown G code"})
                if code in (0, 1, 2, 3):
                    saw_g = code
                    state["motion"] = code
                elif code == 20:
                    state["units_mm"] = False
                elif code == 21:
                    state["units_mm"] = True
                elif code == 90:
                    state["absolute"] = True
                elif code == 91:
                    state["absolute"] = False
                elif code in (17, 18, 19):
                    state["plane"] = code
                elif 54 <= code <= 59:
                    state["work_offset"] = f"G{code}"
            elif letter == "T":
                state["pending_tool"] = f"T{int(value)}"
            elif letter == "M":
                code = int(value)
                if code not in ALLOWED_M:
                    unknown_m.append({"line": lineno, "code": f"M{code}"})
                if code == 6:
                    if state["pending_tool"] is None:
                        issues.append({"line": lineno, "type": "tool_change_without_T",
                                       "detail": "M6 without a preceding T word"})
                    else:
                        state["tool"] = state["pending_tool"]
                        tool_changes.append({"line": lineno, "tool": state["tool"]})
                        state["spindle_on"] = False
                elif code in (3, 4):
                    state["spindle_on"] = True
                    state["spindle_dir"] = "CW" if code == 3 else "CCW"
                elif code == 5:
                    state["spindle_on"] = False
                elif code == 30:
                    state["ended"] = True
            elif letter == "S":
                state["spindle_rpm"] = value
            elif letter == "F":
                state["feed"] = value
            elif letter in "XYZ":
                coords[letter] = value

        if not coords:
            continue

        start = list(state["pos"])
        end = list(state["pos"])
        for i, k in enumerate("XYZ"):
            if k in coords:
                v = coords[k]
                if state["absolute"]:
                    end[i] = v if state["units_mm"] else v * 25.4
                else:
                    end[i] = start[i] + (v if state["units_mm"] else v * 25.4)

        moves.append({
            "line": lineno,
            "motion": state["motion"],
            "start": start,
            "end": end,
            "tool": state["tool"],
            "spindle_on": state["spindle_on"],
            "feed": state["feed"],
            "work_offset": state["work_offset"],
            "op": op_markers[-1] if op_markers else None,
            "raw": raw,
        })
        state["pos"] = end

    return {
        "moves": moves,
        "tool_changes": tool_changes,
        "unknown_g": unknown_g,
        "unknown_m": unknown_m,
        "issues": issues,
        "op_markers": op_markers,
        "line_count": line_count,
        "final_state": {k: v for k, v in state.items() if k != "pos"},
        "ended": bool(state.get("ended")),
    }


# ---------------------------------------------------------------------------
# 2.5D stock-removal simulation
# ---------------------------------------------------------------------------
def _grid(cell_mm: float, sx: float, sy: float):
    nx = max(1, int(math.ceil(sx / cell_mm)))
    ny = max(1, int(math.ceil(sy / cell_mm)))
    return nx, ny


def _remove_disc(height, xs, ys, x, y, radius, z, cell):
    """Lowers every cell whose centre lies inside the tool disc to depth z."""
    nx, ny = height.shape
    i0 = max(0, int((x - radius) / cell))
    i1 = min(nx, int((x + radius) / cell) + 1)
    j0 = max(0, int((y - radius) / cell))
    j1 = min(ny, int((y + radius) / cell) + 1)
    if i1 <= i0 or j1 <= j0:
        return
    sub_x = xs[i0:i1]
    sub_y = ys[j0:j1]
    d2 = (sub_x[:, None] - x) ** 2 + (sub_y[None, :] - y) ** 2
    mask = d2 <= radius * radius
    reg = height[i0:i1, j0:j1]
    reg[mask] = np.minimum(reg[mask], z)


def _remove_swept_disc(height, xs, ys, x0, y0, x1, y1, radius, z, cell):
    """Sweeps a disc from (x0,y0) to (x1,y1) at depth z (linear move)."""
    seg = math.hypot(x1 - x0, y1 - y0)
    if seg < 1e-9:
        _remove_disc(height, xs, ys, x0, y0, radius, z, cell)
        return
    nx, ny = height.shape
    i0 = max(0, int((min(x0, x1) - radius) / cell))
    i1 = min(nx, int((max(x0, x1) + radius) / cell) + 1)
    j0 = max(0, int((min(y0, y1) - radius) / cell))
    j1 = min(ny, int((max(y0, y1) + radius) / cell) + 1)
    if i1 <= i0 or j1 <= j0:
        return
    sub_x = xs[i0:i1][:, None]
    sub_y = ys[j0:j1][None, :]
    dx, dy = x1 - x0, y1 - y0
    t = ((sub_x - x0) * dx + (sub_y - y0) * dy) / (seg * seg)
    t = np.clip(t, 0.0, 1.0)
    px = x0 + t * dx
    py = y0 + t * dy
    d2 = (sub_x - px) ** 2 + (sub_y - py) ** 2
    mask = d2 <= radius * radius
    reg = height[i0:i1, j0:j1]
    reg[mask] = np.minimum(reg[mask], z)


def simulate(moves, stock, tools, cell_mm: Optional[float] = None) -> Dict[str, Any]:
    """Simulates stock removal for G1 moves with a known tool diameter."""
    sx = float(stock["xmax"] - stock["xmin"])
    sy = float(stock["ymax"] - stock["ymin"])
    sz = float(stock["zmax"] - stock["zmin"])
    cell = cell_mm or max(0.5, min(2.0, max(sx, sy) / 300.0))
    # Hard cap on the height field so a very large or mis-scaled part cannot
    # allocate gigabytes; resolution degrades instead of failing.
    max_cells = 400_000
    if sx * sy / (cell * cell) > max_cells:
        cell = math.sqrt(sx * sy / max_cells)
    nx, ny = _grid(cell, sx, sy)
    height = np.zeros((nx, ny), dtype=np.float32)      # 0 = top of stock
    xs = (np.arange(nx) + 0.5) * cell
    ys = (np.arange(ny) + 0.5) * cell

    removed_from_rapid = 0
    cut_moves = 0
    for m in moves:
        if m["motion"] != 1 or not m["spindle_on"]:
            continue
        tool = tools.get(m["tool"]) or {}
        d = tool.get("diameter")
        if not d:
            continue
        r = float(d) / 2.0
        x0, y0, z0 = m["start"]
        x1, y1, z1 = m["end"]
        cut_moves += 1
        if abs(x1 - x0) < 1e-9 and abs(y1 - y0) < 1e-9:
            _remove_disc(height, xs, ys, x1, y1, r, z1, cell)
        elif abs(z1 - z0) > 1e-9 and abs(x1 - x0) < 1e-9 and abs(y1 - y0) < 1e-9:
            _remove_disc(height, xs, ys, x1, y1, r, z1, cell)
        elif abs(z1 - z0) > 1e-9 and (abs(x1 - x0) > 1e-9 or abs(y1 - y0) > 1e-9):
            # ramping move: treat as plunge at the end point plus a sweep at the end depth
            _remove_swept_disc(height, xs, ys, x0, y0, x1, y1, r, z1, cell)
        else:
            _remove_swept_disc(height, xs, ys, x0, y0, x1, y1, r, z1, cell)

    cutter_volume = float(np.sum(-height) * cell * cell) if height.size else 0.0
    machined_cells = int(np.sum(height < -1e-6))
    return {
        "cell_mm": round(cell, 3),
        "grid": [nx, ny],
        "height": height,
        "xs": xs,
        "ys": ys,
        "cut_moves": cut_moves,
        "removed_volume_mm3": round(cutter_volume, 1),
        "machined_area_mm2": round(machined_cells * cell * cell, 1),
        "stock_volume_mm3": round(sx * sy * sz, 1),
    }


def _sample_height(sim, x, y):
    h, xs, ys = sim["height"], sim["xs"], sim["ys"]
    i = int(x / sim["cell_mm"])
    j = int(y / sim["cell_mm"])
    if 0 <= i < h.shape[0] and 0 <= j < h.shape[1]:
        return float(h[i, j])
    return 0.0


def _feature_footprint(feat, stock):
    x0, y0, _, x1, y1, _ = feat["bbox"]
    return (x0 - stock["xmin"], y0 - stock["ymin"], x1 - stock["xmin"], y1 - stock["ymin"])


def verify_gcode(gcode_text: str, stock: Dict[str, float],
                 tools: Dict[str, Dict[str, Any]],
                 features: Optional[List[Dict[str, Any]]] = None,
                 cell_mm: Optional[float] = None) -> Dict[str, Any]:
    """Full independent verification of one generated program."""
    parsed = parse_program(gcode_text)
    moves = parsed["moves"]
    sx = float(stock["xmax"] - stock["xmin"])
    sy = float(stock["ymax"] - stock["ymin"])
    sz = float(stock["zmax"] - stock["zmin"])

    violations: List[Dict[str, Any]] = []
    collisions: List[Dict[str, Any]] = []
    overcut: List[Dict[str, Any]] = []
    critical: List[str] = []
    recommendations: List[str] = []
    unapproved_cuts: List[Dict[str, Any]] = []
    unmarked_cuts = 0

    # ---- per-move checks ---------------------------------------------------
    cut_positions: Dict[Tuple[float, float], float] = {}
    for m in moves:
        line = m["line"]
        x0, y0, z0 = m["start"]
        x1, y1, z1 = m["end"]

        if m["motion"] is None:
            violations.append({"line": line, "type": "no_motion_mode",
                               "detail": "coordinate words without G0/G1"})
        elif m["motion"] not in (0, 1):
            violations.append({"line": line, "type": "unsupported_motion",
                               "detail": f"G{m['motion']} is not simulated"})

        if m["motion"] == 1:
            if not m["spindle_on"]:
                violations.append({"line": line, "type": "cut_without_spindle",
                                   "detail": f"G1 X{x1:.3f} Y{y1:.3f} Z{z1:.3f} with spindle stopped"})
            if m["tool"] is None:
                violations.append({"line": line, "type": "cut_without_tool",
                                   "detail": "G1 before any T.. M6"})
            if m["feed"] is None or m["feed"] <= 0:
                violations.append({"line": line, "type": "invalid_feed",
                                   "detail": f"G1 with feed {m['feed']}"})
            elif m["feed"] > MAX_FEED_MM_MIN:
                violations.append({"line": line, "type": "invalid_feed",
                                   "detail": f"feed {m['feed']} mm/min is implausible"})

        # envelope
        if not (-0.01 <= x1 <= sx + 0.01) or not (-0.01 <= y1 <= sy + 0.01):
            violations.append({"line": line, "type": "outside_stock_xy",
                               "detail": f"X{x1:.3f} Y{y1:.3f} outside 0..{sx:.2f} x 0..{sy:.2f}"})
        if z1 < -(sz + BREAKTHROUGH_ALLOWANCE) - 0.01:
            violations.append({"line": line, "type": "below_stock_bottom",
                               "detail": f"Z{z1:.3f} deeper than -{sz + BREAKTHROUGH_ALLOWANCE:.2f}"})

        xy_changed = abs(x1 - x0) > 1e-9 or abs(y1 - y0) > 1e-9
        if m["motion"] == 0:
            if xy_changed:
                lowest = min(z0, z1) if z0 is not None else z1
                if lowest < SAFE_Z - 0.01:
                    collisions.append({
                        "line": line, "type": "sideways_rapid_low",
                        "detail": f"G0 with X/Y change at Z{lowest:.3f} "
                                  f"(retract plane is Z{SAFE_Z:.1f})",
                    })
            elif z1 < -1e-9:
                key = (round(x1, 3), round(y1, 3))
                allowed_depth = cut_positions.get(key)
                if allowed_depth is None or z1 < allowed_depth - 0.01:
                    collisions.append({
                        "line": line, "type": "rapid_into_material",
                        "detail": f"rapid plunge to Z{z1:.3f} at X{x1:.3f} Y{y1:.3f} "
                                  f"where nothing was cut",
                    })
        elif m["motion"] == 1 and z1 < -1e-9:
            key = (round(x1, 3), round(y1, 3))
            cut_positions[key] = min(cut_positions.get(key, 0.0), z1)

        # Approval gate: a cutting move must belong to an explicitly approved
        # operation block. This is measured from the program text, not from the
        # pipeline's own state, so a program that acquired an unapproved block by
        # any route is caught here.
        if m["motion"] == 1 and z1 < -1e-9:
            marker = m.get("op")
            if marker is None:
                unmarked_cuts += 1
            elif marker["approval"] not in CUTTABLE_APPROVAL:
                unapproved_cuts.append({
                    "line": line,
                    "feature": marker["feature"],
                    "approval": marker["approval"],
                    "detail": (f"cutting move at Z{z1:.3f} belongs to feature "
                               f"{marker['feature']} whose approval state is "
                               f"'{marker['approval']}'"),
                })

    if not parsed["ended"]:
        critical.append("The program has no M30 / end-of-program stop.")
    if not parsed["tool_changes"]:
        critical.append("The program never selects a tool (no T.. M6).")
    for ch in parsed["tool_changes"]:
        if ch["tool"] not in tools:
            violations.append({"line": ch["line"], "type": "undefined_tool",
                               "detail": f"{ch['tool']} is not in tables/tool_library.csv"})
    for u in parsed["unknown_g"]:
        violations.append({"line": u["line"], "type": "unsupported_g",
                           "detail": f"{u['code']}: {u['reason']}"})
    for u in parsed["unknown_m"]:
        violations.append({"line": u["line"], "type": "unsupported_m",
                           "detail": u["code"]})
    violations.extend({**i, "type": i.get("type", "programming")} for i in parsed["issues"])

    # ---- stock removal simulation -----------------------------------------
    sim = simulate(moves, stock, tools, cell_mm)

    unmachined: List[Dict[str, Any]] = []
    intended_total = 0.0
    for feat in (features or []):
        if feat.get("status") != "machined":
            continue
        intended_total += 1
        fx0, fy0, fx1, fy1 = _feature_footprint(feat, stock)
        depth = float(feat.get("depth") or 0.0)
        if depth <= 0:
            continue
        cx, cy = (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0
        if feat.get("class") in (1, 12):
            r = max(0.2, float(feat.get("diameter") or 2.0) / 2.0)
            samples = [(cx + dx, cy + dy)
                       for dx, dy in ((0, 0), (r / 2, 0), (-r / 2, 0), (0, r / 2), (0, -r / 2))]
            reach = [_sample_height(sim, min(max(x, 0), sx), min(max(y, 0), sy))
                     for x, y in samples]
            deepest = min(reach)
            target = -depth - (BREAKTHROUGH_ALLOWANCE if feat["class"] == 1 else 0.0)
            ok = deepest <= target + 0.6
            if not ok:
                unmachined.append({
                    "feature_id": feat.get("id"),
                    "name": feat.get("name"),
                    "target_depth_mm": round(abs(target), 2),
                    "simulated_depth_mm": round(abs(deepest), 2),
                    "detail": "simulated hole is shallower than the intended depth",
                })
        else:
            w, h = max(0.0, fx1 - fx0), max(0.0, fy1 - fy0)
            nx_s = max(3, int(w / max(sim["cell_mm"], 0.5)))
            ny_s = max(3, int(h / max(sim["cell_mm"], 0.5)))
            need = 0
            got = 0
            for a in range(nx_s):
                for b in range(ny_s):
                    px = fx0 + (a + 0.5) * w / nx_s
                    py = fy0 + (b + 0.5) * h / ny_s
                    need += 1
                    if _sample_height(sim, px, py) <= -depth + 0.6:
                        got += 1
            frac = got / need if need else 0.0
            if frac < 0.85:
                unmachined.append({
                    "feature_id": feat.get("id"),
                    "name": feat.get("name"),
                    "target_depth_mm": round(depth, 2),
                    "floor_coverage": round(frac, 3),
                    "detail": "simulated pocket floor does not cover the intended area",
                })

    # overcut: material removed below any intended feature footprint
    height = sim["height"]
    cell = sim["cell_mm"]
    mask_intended = np.zeros_like(height, dtype=bool)
    for feat in (features or []):
        if feat.get("status") != "machined":
            continue
        fx0, fy0, fx1, fy1 = _feature_footprint(feat, stock)
        extra = 1.0 + float(feat.get("diameter") or 0.0) / 2.0
        i0 = max(0, int((fx0 - extra) / cell))
        i1 = min(height.shape[0], int((fx1 + extra) / cell) + 1)
        j0 = max(0, int((fy0 - extra) / cell))
        j1 = min(height.shape[1], int((fy1 + extra) / cell) + 1)
        mask_intended[i0:i1, j0:j1] = True
    stray = (height < -0.5) & (~mask_intended)
    stray_cells = int(np.sum(stray))
    if stray_cells > 0:
        overcut.append({
            "cells": stray_cells,
            "area_mm2": round(stray_cells * cell * cell, 1),
            "max_depth_mm": round(float(-height[stray].min()), 2),
            "detail": "material removed outside every recognised feature footprint",
        })

    approval_established = bool(parsed["op_markers"]) and unmarked_cuts == 0
    op_ids = [m["operation"] for m in parsed["op_markers"] if m["operation"] is not None]
    op_id_counts = {}
    for i in op_ids:
        op_id_counts[i] = op_id_counts.get(i, 0) + 1
    if unapproved_cuts:
        critical.append(
            f"{len(unapproved_cuts)} cutting move(s) belong to operations that are not "
            "approved for cutting."
        )
    elif not approval_established and sim["cut_moves"] > 0:
        critical.append(
            "The program cuts material but carries no approval markers, so approval "
            "cannot be established from the file."
        )

    # ---- overall verdict ---------------------------------------------------
    if violations or collisions or unapproved_cuts:
        status = "fail"
    elif critical or unmachined or overcut:
        status = "review"
    else:
        status = "pass"

    if collisions:
        recommendations.append(
            "Inspect every reported rapid move before cutting: the twin found rapid "
            "motion at or below the retract plane or into uncut material."
        )
    if unmachined:
        recommendations.append(
            "Re-check tool reach and pecking for the listed features; the simulated "
            "final geometry does not reach the intended depth."
        )
    if overcut:
        recommendations.append(
            "The simulation removed material outside every recognised feature; confirm "
            "the stock origin and that no extra feature exists in the CAD model."
        )
    if not features:
        recommendations.append(
            "No intended-feature list was supplied, so overcut/unmachined comparison "
            "against the CAD model was skipped."
        )
    if unapproved_cuts:
        recommendations.append(
            "Remove the unapproved operation blocks or obtain an explicit expert "
            "approval for them; the program must not be run as it stands."
        )
    recommendations.append(
        "Run an air cut / graphic dry run on the machine. Tool-length offsets, work "
        "offsets, fixture and holder geometry are not simulated."
    )

    checks_not_completed = [
        "whether the approved operation actually matches the design intent (the twin "
        "checks geometry and approval state, not engineering correctness)",
        "tool-holder and fixture collision (no holder or clamp geometry available)",
        "controller-specific macro and subprogram semantics",
        "machine kinematics, acceleration and servo limits",
        "thermal growth, chatter and tool deflection",
        "3-axis undercuts (2.5D height field approximation)",
    ]

    return {
        "status": status,
        "commands_inspected": parsed["line_count"],
        "moves_simulated": len(moves),
        "cutting_moves": sim["cut_moves"],
        "tool_changes": len(parsed["tool_changes"]),
        "tools_used": sorted({c["tool"] for c in parsed["tool_changes"] if c["tool"]}),
        "violations": violations,
        "potential_collisions": collisions,
        "overcut": overcut,
        "unmachined_features": unmachined,
        "approval": {
            "established": approval_established,
            "operation_markers": len(parsed["op_markers"]),
            "operation_features": sorted({m["feature"] for m in parsed["op_markers"]}),
            "operation_ids": op_ids,
            "duplicate_operation_ids": sorted(i for i, n in op_id_counts.items()
                                             if i is not None and n > 1),
            "markers_without_operation_id": sum(1 for m in parsed["op_markers"]
                                                if m["operation"] is None),
            "unapproved_cutting_operations": unapproved_cuts,
            "cutting_moves_without_marker": unmarked_cuts,
            "note": ("Approval is read from the (OP feature=.. approval=..) markers that "
                     "precede each operation block. A cutting move under a marker that "
                     "is not approved/auto_approved is reported as a failure. `op` is the "
                     "1-based operation index: one feature can own several operations "
                     "(spot drill + drill), so operation_markers can exceed "
                     "len(operation_features)."),
        },
        "intended_features_checked": int(intended_total),
        "unsupported_commands": (parsed["unknown_g"] + parsed["unknown_m"]),
        "critical_warnings": critical,
        "recommendations": recommendations,
        "simulation": {
            "grid": sim["grid"],
            "cell_mm": sim["cell_mm"],
            "machined_area_mm2": sim["machined_area_mm2"],
            "removed_volume_mm3": sim["removed_volume_mm3"],
            "stock_volume_mm3": sim["stock_volume_mm3"],
            "removal_fraction": round(sim["removed_volume_mm3"] / sim["stock_volume_mm3"], 4)
            if sim["stock_volume_mm3"] else 0.0,
        },
        "checks_not_completed": checks_not_completed,
        "disclaimer": (
            "Independent simulation of a research prototype program. Not a safety "
            "certification; a qualified CNC machinist must review the toolpaths before "
            "any physical run."
        ),
    }
