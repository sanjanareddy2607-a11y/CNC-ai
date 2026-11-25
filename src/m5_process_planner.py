# src/m5_process_planner.py
import math
import pandas as pd

# ---- settings you can change (all in mm) ----
MAX_RPM = 8100          # Haas VF-2 standard spindle (VF Small Series brochure: 8100 rpm inline)
SAFE_CLEAR = 5.0        # height above stock top for moves between features
R_PLANE = 2.0           # height above stock top where drilling starts to feed
FINISH_ALLOW = 0.3      # left on pocket walls by roughing, removed by a finishing pass
THROUGH_EXTRA = 1.0     # extra depth for through holes so the drill breaks through
SPOT_DEPTH = 1.0        # depth of the spot (centre) drill
RAPID_MM_MIN = 5000.0   # ASSUMPTION, used only for the time estimate
TOOL_CHANGE_S = 8.0     # used only inside write_gcode's own estimate (reported times use time_at)

HOLE_CLASSES = {1: "through", 12: "blind"}   # MFCAD++ class numbers
POCKET_CLASSES = {14}                          # rectangular pocket

TOOL_LIST = pd.read_csv("tables/tool_library.csv").to_dict("records")
TOOLS_BY_ID = {t["tool_id"]: t for t in TOOL_LIST}
PARAMS = {r["tool_id"]: r for r in pd.read_csv("tables/cutting_params.csv").to_dict("records")}

_missing = [t["tool_id"] for t in TOOL_LIST if t["tool_id"] not in PARAMS]
if _missing:
    raise SystemExit("tables/cutting_params.csv has no row for: " + ", ".join(_missing))


def cutting_data(tool):
    p = PARAMS[tool["tool_id"]]
    D = float(tool["diameter_mm"])
    rpm = min(MAX_RPM, 1000.0 * float(p["vc_m_min"]) / (math.pi * D))
    if tool["type"] == "end_mill":
        feed = rpm * int(tool["flutes"]) * float(p["fz_mm_per_tooth"])
    else:
        feed = rpm * float(p["fr_mm_per_rev"])
    return {"rpm": max(100, int(round(rpm / 10.0)) * 10),
            "feed": max(10, int(round(feed))),
            "plunge": max(10, int(round(feed * float(p["plunge_factor"])))),
            "ap": D * float(p["ap_factor"]), "ae": D * float(p["ae_factor"])}


def pick_drill(d):
    for t in TOOL_LIST:
        if t["type"] == "drill" and abs(t["diameter_mm"] - d) < 0.05:
            return t
    return None


def pick_spot():
    return next(t for t in TOOL_LIST if t["type"] == "center_drill")


def pick_endmill(max_d):
    c = [t for t in TOOL_LIST if t["type"] == "end_mill" and t["diameter_mm"] <= max_d + 1e-9]
    return max(c, key=lambda t: t["diameter_mm"]) if c else None


def _op(n, kind, tool, x, y, depth, label, review):
    return {"feature": n, "kind": kind, "tool": tool["tool_id"], "tool_type": tool["type"],
            "diameter": float(tool["diameter_mm"]), "x": x, "y": y, "depth": depth,
            "label": label, "review": review}


# Why a detected feature did not become an operation. The category is
# machine-readable so the UI and the research modules can group exclusions
# without parsing English text; `detail` carries the measured numbers.
EXCLUSION_LABELS = {
    "unsupported_setup": "Unsupported setup",
    "no_approach": "Approach undetermined",
    "unsupported_feature_type": "Feature type unsupported",
    "tool_incompatible": "Tool incompatible",
    "too_deep": "Deeper than tool cutting length",
    "unmeasurable": "Geometry unmeasurable",
}


def _library_diameters(kind, limit=3):
    return sorted({float(t["diameter_mm"]) for t in TOOL_LIST if t["type"] == kind})[:limit]


def plan_operations_detailed(features, stock):
    """features come from m4.

    Returns (operations, skipped messages, exclusions) where exclusions maps a
    feature index to {"feature", "category", "label", "detail"}. Every detected
    feature is either an operation or an exclusion - nothing is dropped silently.

    A feature is only machined when the measured geometry is complete and a real
    tool in the library can produce it from the single +Z setup this planner
    models. Drilling with the nearest diameter instead of the modelled one would
    produce a hole of the wrong size, so a diameter miss is reported as tool
    incompatibility rather than worked around.
    """
    ops, skipped, exclusions = [], [], {}
    for n, f in enumerate(features):
        name = f"feature {n} - {f['name']}"
        review = ", ".join(f.get("review", []))

        def exclude(category, detail):
            exclusions[n] = {"feature": n, "category": category,
                             "label": EXCLUSION_LABELS[category], "detail": detail}
            skipped.append(f"{name}: {detail}")
            return False

        approach = f.get("approach")
        if approach is None:
            exclude("no_approach",
                    "the tool approach direction could not be determined: the face "
                    "group is not bounded by axis-aligned planar and cylindrical "
                    "faces, so no setup can be assigned to it")
            continue
        if approach != "+Z":
            exclude("unsupported_setup",
                    f"tool approach is {approach}; producing it needs a second "
                    "fixturing setup, which this single-setup (+Z) planner does "
                    "not model")
            continue

        bx0, by0, _, bx1, by1, _ = f["bbox"]
        x0, x1 = bx0 - stock["xmin"], bx1 - stock["xmin"]
        y0, y1 = by0 - stock["ymin"], by1 - stock["ymin"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

        if f["class"] in HOLE_CLASSES:
            if "diameter" not in f:
                exclude("unmeasurable",
                        "the group contains no cylindrical face, so its diameter was "
                        "never measured and no drill can be selected")
                continue
            d, depth = f["diameter"], f.get("depth")
            if depth is None or depth <= 1e-6:
                exclude("unmeasurable",
                        "measured depth is 0.0 mm: the face group does not bound the "
                        "hole along its approach axis, so the hole length is unknown")
                continue
            if HOLE_CLASSES[f["class"]] == "through":
                depth += THROUGH_EXTRA
            drill = pick_drill(d)
            if drill is None:
                near = ", ".join(f"{x:g}" for x in _library_diameters("drill"))
                exclude("tool_incompatible",
                        f"no drill of diameter {d:.2f} mm in the library (available: "
                        f"{near} mm); drilling with a different diameter would not "
                        "produce the modelled hole")
                continue
            if depth > drill["cut_length_mm"]:
                exclude("too_deep",
                        f"depth {depth:.1f} mm is more than the {drill['tool_id']} "
                        f"drill's cutting length of {drill['cut_length_mm']:g} mm")
                continue
            ops.append(_op(n, "spot", pick_spot(), cx, cy, SPOT_DEPTH,
                           f"{name}: spot drill", review))
            ops.append(_op(n, "drill", drill, cx, cy, depth,
                           f"{name}: drill D{d:.2f} depth {depth:.2f}", review))
        elif f["class"] in POCKET_CLASSES:
            if "size" not in f or "depth" not in f:
                exclude("unmeasurable",
                        "the pocket's depth or floor size could not be measured from its "
                        "face group")
                continue
            w, l = f["size"]
            depth = f["depth"]
            if depth <= 1e-6:
                exclude("unmeasurable",
                        "measured depth is 0.0 mm: the face group does not bound the "
                        "pocket along its approach axis")
                continue
            if min(w, l) <= 1e-6:
                exclude("unmeasurable",
                        f"measured pocket floor is {w:.1f} x {l:.1f} mm, which cannot "
                        "be a real cavity")
                continue
            em = pick_endmill(0.5 * min(w, l))
            if em is None:
                smallest = _library_diameters("end_mill", 1)
                sm = f"{smallest[0]:g}" if smallest else "none"
                exclude("tool_incompatible",
                        f"pocket is {w:.1f} x {l:.1f} mm, so it needs an end mill no "
                        f"larger than {0.5 * min(w, l):.1f} mm; the smallest available "
                        f"is {sm} mm")
                continue
            if depth > em["cut_length_mm"]:
                exclude("too_deep",
                        f"depth {depth:.1f} mm is more than the {em['tool_id']} end "
                        f"mill's cutting length of {em['cut_length_mm']:g} mm")
                continue
            op = _op(n, "pocket", em, cx, cy, depth,
                     f"{name}: pocket {w:.1f} x {l:.1f} depth {depth:.1f}, "
                     f"end mill D{em['diameter_mm']}", review)
            op["bbox2d"] = (x0, y0, x1, y1)
            ops.append(op)
        else:
            exclude("unsupported_feature_type",
                    f"'{f['name']}' is not a hole or a rectangular pocket, so the "
                    "G-code stage has no strategy for it")
    return ops, skipped, exclusions


def plan_operations(features, stock):
    """Backwards-compatible wrapper: (operations, skipped messages)."""
    ops, skipped, _ = plan_operations_detailed(features, stock)
    return ops, skipped


def order_points(pts, start):
    """Shortest open route through pts, beginning near `start` (OR-Tools; nearest-neighbour fallback)."""
    n = len(pts)
    if n <= 1:
        return list(range(n))
    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
        nodes = [start] + list(pts)
        N = len(nodes)
        D = [[int(round(1000 * math.dist(a, b))) for b in nodes] + [0] for a in nodes]
        D.append([0] * (N + 1))                          # a dummy end node: the route need not return
        mgr = pywrapcp.RoutingIndexManager(N + 1, 1, [0], [N])
        routing = pywrapcp.RoutingModel(mgr)
        cb = routing.RegisterTransitCallback(lambda i, j: D[mgr.IndexToNode(i)][mgr.IndexToNode(j)])
        routing.SetArcCostEvaluatorOfAllVehicles(cb)
        prm = pywrapcp.DefaultRoutingSearchParameters()
        prm.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        prm.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        prm.time_limit.seconds = 1
        sol = routing.SolveWithParameters(prm)
        if sol is None:
            raise RuntimeError("no solution")
        idx, order = routing.Start(0), []
        while not routing.IsEnd(idx):
            node = mgr.IndexToNode(idx)
            if 1 <= node <= n:
                order.append(node - 1)
            idx = sol.Value(routing.NextVar(idx))
        if sorted(order) == list(range(n)):
            return order
    except Exception:
        pass
    order, cur, left = [], start, list(range(n))      # fallback: nearest neighbour
    while left:
        j = min(left, key=lambda k: math.dist(cur, pts[k]))
        order.append(j)
        cur = pts[j]
        left.remove(j)
    return order


def optimize_sequence(ops, home=(0.0, 0.0)):
    """Finish everything with one tool before changing tools (spot drills, drills, end mills),
    and inside each tool use the shortest route."""
    rank = {"center_drill": 0, "drill": 1, "end_mill": 2}
    groups = sorted({(rank[o["tool_type"]], o["diameter"], o["tool"]) for o in ops})
    seq, pos = [], home
    for _, _, tool_id in groups:
        grp = [o for o in ops if o["tool"] == tool_id]
        order = order_points([(o["x"], o["y"]) for o in grp], pos)
        grp = [grp[i] for i in order]
        seq += grp
        pos = (grp[-1]["x"], grp[-1]["y"])
    return seq


def sequence_metrics(seq, home=(0.0, 0.0)):
    changes, travel, last_tool, pos = 0, 0.0, None, home
    for o in seq:
        if o["tool"] != last_tool:
            changes += 1
            last_tool = o["tool"]
        travel += math.dist(pos, (o["x"], o["y"]))
        pos = (o["x"], o["y"])
    return {"tool_changes": changes, "travel_mm": round(travel, 1)}