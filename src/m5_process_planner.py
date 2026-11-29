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
SLOT_CLASSES = {3, 6, 17}                      # rectangular passage, through slot, blind slot
STEP_CLASSES = {8, 9, 22}                      # rectangular through/2-sided/blind step

# Radial clearance per side between an interpolating end mill and the bore wall.
# The tool must be strictly smaller than the hole, otherwise it cannot orbit.
BORE_CLEARANCE = 0.2

# Every class this planner can turn into an operation. Everything else is a
# recognised feature with no strategy here; it is reported as such, never dropped
# and never machined with a path that does not match its geometry.
MACHINABLE_CLASSES = (set(HOLE_CLASSES) | set(POCKET_CLASSES)
                      | SLOT_CLASSES | STEP_CLASSES)

# Classes the GNN can produce (MFCAD++ label set) and why they are not machined.
# Rectangular-cavity classes COULD reuse the pocket strategy, but no test part with
# that geometry exists in this workspace and the floor bounding box of a chamfered
# or rounded cavity would over-cut, so support is not claimed. See
# docs/FEATURE_SUPPORT.md.
UNSUPPORTED_CLASS_REASONS = {
    0: "chamfer/edge break: no cavity to rough, requires a dedicated chamfer path",
    2: "triangular passage: needs a polygon offset path, not a rectangular pocket",
    4: "6-sided passage: needs a polygon offset path",
    5: "triangular through slot: needs a polygon offset path",
    7: "circular through slot: rounded ends would be over-cut by a rectangular path",
    10: "slanted through step: sloped floor is outside the 2.5D model",
    11: "O-ring groove: no tool model for a circular groove",
    13: "triangular pocket: a rectangular path would over-cut the corners",
    15: "6-sided pocket: needs a polygon offset path",
    16: "circular end pocket: rounded end would be over-cut by a rectangular path",
    18: "vertical circular end blind slot: rounded end, no slot strategy",
    19: "horizontal circular end blind slot: rounded end, no slot strategy",
    20: "triangular blind step: needs a polygon step strategy",
    21: "circular blind step: rounded end, no step strategy",
    23: "round/filleted blend: not a cavity",
    24: "stock surface: not a feature",
}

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


def pick_bore_endmill(d):
    """Largest end mill that fits inside a hole of diameter `d` with clearance.

    Used when the library holds no drill of exactly this diameter: the hole is then
    produced by circular interpolation (a helical bore), which is how a mill makes
    an arbitrary clearance-hole size, instead of declaring the feature impossible.
    """
    limit = d - 2.0 * BORE_CLEARANCE
    c = [t for t in TOOL_LIST if t["type"] == "end_mill"
         and t["diameter_mm"] <= limit + 1e-9]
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
    produce a hole of the wrong size, so a diameter miss is never drilled. It is
    either interpolated with an end mill that is smaller than the hole (a bore of
    the measured diameter, any size the tool can reach) or reported as tool
    incompatibility when even the smallest end mill does not fit.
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
            if drill is not None:
                if depth > drill["cut_length_mm"]:
                    exclude("too_deep",
                            f"depth {depth:.1f} mm is more than the {drill['tool_id']} "
                            f"drill's cutting length of {drill['cut_length_mm']:g} mm")
                    continue
                ops.append(_op(n, "spot", pick_spot(), cx, cy, SPOT_DEPTH,
                               f"{name}: spot drill", review))
                ops.append(_op(n, "drill", drill, cx, cy, depth,
                               f"{name}: drill D{d:.2f} depth {depth:.2f}", review))
                continue
            # No drill of this diameter. A hole is not limited to the drill sizes a
            # shop owns: circular interpolation with a smaller end mill produces a
            # bore of the MEASURED diameter, so the modelled hole is not altered.
            bore = pick_bore_endmill(d)
            if bore is None:
                smallest = _library_diameters("end_mill", 1)
                sm = f"{smallest[0]:g}" if smallest else "none"
                near = ", ".join(f"{x:g}" for x in _library_diameters("drill"))
                exclude("tool_incompatible",
                        f"no drill of diameter {d:.2f} mm in the library (available: "
                        f"{near} mm) and the smallest end mill ({sm} mm) is too large "
                        f"to interpolate it: the tool has to be at least "
                        f"{2 * BORE_CLEARANCE:g} mm smaller than the bore")
                continue
            if depth > bore["cut_length_mm"]:
                exclude("too_deep",
                        f"depth {depth:.1f} mm exceeds the {bore['tool_id']} end mill's "
                        f"cutting length of {bore['cut_length_mm']:g} mm, and no drill of "
                        f"diameter {d:.2f} mm is available")
                continue
            op = _op(n, "bore", bore, cx, cy, depth,
                     f"{name}: interpolate bore D{d:.2f} depth {depth:.2f} "
                     f"with end mill D{bore['diameter_mm']:g}", review)
            op["hole_diameter"] = float(d)
            ops.append(op)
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
        elif f["class"] in SLOT_CLASSES | STEP_CLASSES:
            is_slot = f["class"] in SLOT_CLASSES
            kind = "slot" if is_slot else "step"
            if len(f.get("faces") or []) < 2:
                exclude("unmeasurable",
                        f"single-face {kind} group has no bounding walls or cavity depth")
                continue
            if f.get("machining_family") not in ("slot", "step"):
                exclude("unsupported_feature_type",
                        f"'{f['name']}' does not have axis-aligned rectangular walls "
                        "matching a 2.5D slot/step strategy")
                continue
            if "size" not in f or "depth" not in f:
                exclude("unmeasurable",
                        f"the {kind}'s depth or floor size could not be measured from its "
                        "face group")
                continue
            w, l = f["size"]
            depth = f["depth"]
            if depth <= 1e-6 or min(w, l) <= 1e-6:
                exclude("unmeasurable",
                        f"measured {kind} is {w:.1f} x {l:.1f} x {depth:.1f} mm, which "
                        "cannot be a real 2.5D cavity")
                continue
            closed_sides = set(f.get("closed_sides") or [])
            open_sides = set(f.get("open_sides") or [])
            if is_slot:
                x_closed = {"xmin", "xmax"} <= closed_sides
                y_closed = {"ymin", "ymax"} <= closed_sides
                if not (x_closed or y_closed):
                    exclude("unsupported_feature_type",
                            f"slot '{f['name']}' does not have two opposing closed walls")
                    continue
                if x_closed and not y_closed:
                    req_w = w
                elif y_closed and not x_closed:
                    req_w = l
                else:
                    req_w = min(w, l)
            else:
                if not closed_sides or not open_sides:
                    exclude("unsupported_feature_type",
                            f"step '{f['name']}' must have at least one closed wall and "
                            "one open side")
                    continue
                req_w = min(w, l)
            em = pick_endmill(req_w)
            if em is None:
                smallest = _library_diameters("end_mill", 1)
                sm = f"{smallest[0]:g}" if smallest else "none"
                exclude("tool_incompatible",
                        f"{kind} width {req_w:.1f} mm needs an end mill <= {req_w:.1f} mm; "
                        f"the smallest available is {sm} mm")
                continue
            if depth > em["cut_length_mm"]:
                exclude("too_deep",
                        f"depth {depth:.1f} mm is more than the {em['tool_id']} end "
                        f"mill's cutting length of {em['cut_length_mm']:g} mm")
                continue
            op = _op(n, kind, em, cx, cy, depth,
                     f"{name}: {kind} {w:.1f} x {l:.1f} depth {depth:.1f}, "
                     f"end mill D{em['diameter_mm']}", review)
            op["bbox2d"] = (x0, y0, x1, y1)
            op["closed_sides"] = sorted(closed_sides)
            op["open_sides"] = sorted(open_sides)
            ops.append(op)
        else:
            exclude("unsupported_feature_type",
                    f"'{f['name']}' is not a hole, rectangular pocket, slot, or step, so "
                    "the G-code stage has no strategy for it")
    return ops, skipped, exclusions


def plan_operations(features, stock):
    """Backwards-compatible wrapper: (operations, skipped messages)."""
    ops, skipped, _ = plan_operations_detailed(features, stock)
    return ops, skipped


EXACT_ROUTE_MAX = 10          # Held-Karp is optimal and instant below this size
_ROUTE_CACHE = {}
_ROUTE_CACHE_MAX = 512


def _exact_open_route(pts, start):
    """Optimal open route through `pts` from `start` (Held-Karp, dynamic programming).

    Returns the visit order as indices into pts. Exact for the same objective the
    TSP solves (minimum total XY travel, no return leg), so a route from here is
    never longer than a time-limited heuristic's route.
    """
    n = len(pts)
    INF = float("inf")
    d0 = [math.dist(start, p) for p in pts]
    between = [[math.dist(pts[i], pts[j]) for j in range(n)] for i in range(n)]
    full = 1 << n
    # dp[mask][i] = cost of the best path that visits `mask` and ends at i
    dp = [[INF] * n for _ in range(full)]
    parent = [[-1] * n for _ in range(full)]
    for i in range(n):
        dp[1 << i][i] = d0[i]
    for mask in range(full):
        row = dp[mask]
        for i in range(n):
            cost = row[i]
            if cost == INF:
                continue
            for j in range(n):
                if mask & (1 << j):
                    continue
                nxt = mask | (1 << j)
                cand = cost + between[i][j]
                if cand < dp[nxt][j]:
                    dp[nxt][j] = cand
                    parent[nxt][j] = i
    last = min(range(n), key=lambda i: dp[full - 1][i])
    order, mask = [], full - 1
    while last != -1:
        order.append(last)
        prev = parent[mask][last]
        mask &= ~(1 << last)
        last = prev
    return order[::-1]


def order_points(pts, start):
    """Shortest open route through pts, beginning near `start`.

    Three tiers, all measured against the same objective (total XY travel):
      * n <= EXACT_ROUTE_MAX: exact Held-Karp DP - optimal, and this is the case
        every real tool group falls into, where OR-Tools used to burn its whole
        1 s time limit to find the same route;
      * larger groups: OR-Tools with its time limit scaled to the problem size,
        accepted only if it beats the nearest-neighbour route;
      * OR-Tools unavailable: nearest-neighbour.
    Results are memoised per (points, start): the strategies and the optimizer ask
    for the same route more than once, and this is a pure function of its input.
    """
    n = len(pts)
    if n <= 1:
        return list(range(n))

    key = (tuple((round(float(x), 6), round(float(y), 6)) for x, y in pts),
           (round(float(start[0]), 6), round(float(start[1]), 6)))
    hit = _ROUTE_CACHE.get(key)
    if hit is not None:
        return list(hit)

    if n <= EXACT_ROUTE_MAX:
        order = _exact_open_route([(float(x), float(y)) for x, y in pts],
                                  (float(start[0]), float(start[1])))
        _remember_route(key, order)
        return list(order)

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
        # The full second is only worth paying on a genuinely large group; the old
        # fixed 1 s limit was applied to 3-point routes and dominated the analysis.
        prm.time_limit.seconds = 1 if n >= 30 else 0.25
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
            nn = _nearest_route(pts, start)
            best = order if _route_length(pts, start, order) <= _route_length(pts, start, nn) else nn
            _remember_route(key, best)
            return list(best)
    except Exception:
        pass
    order = _nearest_route(pts, start)
    _remember_route(key, order)
    return list(order)


def _nearest_route(pts, start):
    order, cur, left = [], start, list(range(len(pts)))
    while left:
        j = min(left, key=lambda k: math.dist(cur, pts[k]))
        order.append(j)
        cur = pts[j]
        left.remove(j)
    return order


def _route_length(pts, start, order):
    total, cur = 0.0, start
    for i in order:
        total += math.dist(cur, pts[i])
        cur = pts[i]
    return total


def _remember_route(key, order):
    if len(_ROUTE_CACHE) >= _ROUTE_CACHE_MAX:
        _ROUTE_CACHE.clear()          # cheap bound; routes are rebuilt in microseconds
    _ROUTE_CACHE[key] = tuple(order)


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