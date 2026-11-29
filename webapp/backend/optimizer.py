"""
webapp/backend/optimizer.py
Multi-Objective Intelligent Machining Optimizer (research feature 3).

The existing strategies A-D (naive / spatial / tool-grouped / tool-grouped+TSP)
are kept untouched. This module searches the operation-order space with NSGA-II
and returns a Pareto front, so a time-oriented and a tool-change-oriented plan can
be compared directly.

Algorithm choice (justified, not decorative): NSGA-II (Deb et al., 2002) is used
because the problem is a permutation problem with three objectives that conflict
in a non-convex way, the evaluation is cheap (analytic, milliseconds), and a
non-dominated front with crowding distance gives a spread of compromises rather
than one arbitrary weight vector. A weighted sum would silently hide the
trade-off that this research is about.

Objectives actually searched:
  1. estimated cycle time (min)
  2. XY travel distance (mm)
  3. number of tool changes
Derived (reported per candidate, not searched) - this is deliberate and stated
in the response: total tool wear is order-invariant (same cutting length for any
ordering), while energy and cost are monotone combinations of time and changes,
so adding them would not add independent search pressure.

Every constant below is an ASSUMPTION and is labelled as such in the output. No
machine specification is invented as fact.
"""
import math
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import m5_process_planner as m5

# ---- documented assumptions (no machine data is available) -----------------
MACHINE_RATE_PER_H = 40.0       # currency units per spindle hour
ENERGY_PRICE_PER_KWH = 0.15     # currency units per kWh
RAPID_POWER_KW = 0.8            # axis motion + idle electronics
DWELL_POWER_KW = 0.6            # spindle stopped, machine on
TOOL_COST_PER_CHANGE = {"center_drill": 2.0, "drill": 6.0, "end_mill": 22.0}
CUTTING_POWER_KW = {"center_drill": 0.5, "drill": 1.1, "end_mill": 1.8}
TOOL_LIFE_MM = {"center_drill": 400.0, "drill": 900.0, "end_mill": 2500.0}

PECK_CLEAR = 0.5
TOOL_CHANGE_Z = 20.0


def op_metrics(op) -> Dict[str, float]:
    """Analytic time/length model for one operation, matching m6_gcode_writer.

    This mirrors the writer's geometry (peck depth = one diameter, full retract to
    R_PLANE, zig-zag pocket roughing with ap/ae from the tool table) so the
    optimizer ranks sequences with the same physics the G-code uses.
    """
    tool = m5.TOOLS_BY_ID[op["tool"]]
    cd = m5.cutting_data(tool)
    rapid = m5.RAPID_MM_MIN
    depth = float(op["depth"])

    if op["kind"] == "spot":
        air = 2.0 * m5.R_PLANE
        route = air / rapid
        cut = abs(depth) / max(1.0, cd["feed"])
        return {"rapid_mm": air, "cut_mm": abs(depth), "cut_min": cut,
                "rapid_min": route}

    if op["kind"] == "drill":
        q = max(1.0, float(tool["diameter_mm"]))
        pecks = max(1, int(math.ceil(depth / q)))
        # every peck retracts to R_PLANE and rapids back down
        rapid_mm = 0.0
        for i in range(pecks):
            top = min(-(i * q), 0.0)
            rapid_mm += (m5.R_PLANE - top) + (m5.R_PLANE - top + PECK_CLEAR)
        cut_mm = depth + pecks * 0.0
        return {"rapid_mm": rapid_mm, "cut_mm": cut_mm,
                "cut_min": cut_mm / max(1.0, cd["feed"]),
                "rapid_min": rapid_mm / rapid}

    if op["kind"] == "bore":
        # circular interpolation: concentric rings per depth level, matching
        # m6_gcode_writer.bore_block (ring spacing <= tool radius, ap from the table)
        R = float(op.get("hole_diameter") or 0.0) / 2.0
        r = float(tool["diameter_mm"]) / 2.0
        rho = max(0.0, R - r)
        ap = max(0.1, min(cd["ap"], depth))
        step = max(0.1, min(cd["ae"], r))
        ring_mm, rr = 0.0, step
        while rr < rho - 1e-6:
            ring_mm += 2.0 * math.pi * rr
            rr += step
        ring_mm += 2.0 * math.pi * rho
        levels = max(1, int(math.ceil(depth / ap)))
        cut_mm = levels * (ring_mm + depth / levels)      # rings + one plunge per level
        rapid_mm = levels * (2.0 * m5.R_PLANE + depth / levels)
        return {"rapid_mm": rapid_mm, "cut_mm": cut_mm,
                "cut_min": cut_mm / max(1.0, cd["feed"]),
                "rapid_min": rapid_mm / rapid}

    # pocket
    x0, y0, x1, y1 = op["bbox2d"]
    D = float(tool["diameter_mm"])
    r = D / 2.0
    xa, xb = x0 + r + m5.FINISH_ALLOW, x1 - r - m5.FINISH_ALLOW
    ya, yb = y0 + r + m5.FINISH_ALLOW, y1 - r - m5.FINISH_ALLOW
    if xa > xb or ya > yb:
        return {"rapid_mm": 0.0, "cut_mm": 0.0, "cut_min": 0.0, "rapid_min": 0.0}
    ap = max(0.1, min(cd["ap"], depth))
    ae = max(0.1, cd["ae"])
    rows = max(1, int(math.ceil((yb - ya) / ae)) + 1)
    levels = max(1, int(math.ceil(depth / ap)))
    path_per_level = rows * (xb - xa) + max(0, rows - 1) * ae
    cut_mm = path_per_level * levels + depth * levels                      # + plunges
    finish = 2.0 * ((xb - xa) + (yb - ya)) + depth
    cut_mm += finish
    rapid_mm = levels * (2.0 * m5.R_PLANE + max(0.0, depth)) + 2.0 * m5.R_PLANE
    return {"rapid_mm": rapid_mm, "cut_mm": cut_mm,
            "cut_min": cut_mm / max(1.0, cd["feed"]),
            "rapid_min": rapid_mm / rapid}


def evaluate_sequence(seq, home=(0.0, 0.0), tool_change_s: float = 1.2,
                      metrics: Optional[Dict[int, Dict[str, float]]] = None
                      ) -> Dict[str, Any]:
    """Full objective vector + derived metrics for one candidate sequence.

    `metrics` may hold precomputed op_metrics() keyed by id(op); the operation set
    is fixed during a search, so this removes a large amount of repeated work
    without changing any result.
    """
    def _m(op):
        if metrics is not None:
            cached = metrics.get(id(op))
            if cached is not None:
                return cached
        return op_metrics(op)

    travel = 0.0
    cut_min = rapid_min = 0.0
    changes = 0
    last_tool = None
    pos = home
    per_tool_cut: Dict[str, float] = {}
    change_energy = 0.0
    tool_cost = 0.0

    for op in seq:
        m = _m(op)
        cut_min += m["cut_min"]
        rapid_min += m["rapid_min"]
        travel += math.dist(pos, (op["x"], op["y"]))
        pos = (op["x"], op["y"])
        per_tool_cut[op["tool"]] = per_tool_cut.get(op["tool"], 0.0) + m["cut_mm"]
        if op["tool"] != last_tool:
            changes += 1
            if last_tool is not None:
                change_energy += tool_change_s / 3600.0 * DWELL_POWER_KW
                tool_cost += TOOL_COST_PER_CHANGE.get(op["tool_type"], 5.0)
            last_tool = op["tool"]

    travel_min = travel / m5.RAPID_MM_MIN
    change_min = changes * tool_change_s / 60.0
    cycle_min = cut_min + rapid_min + travel_min + change_min

    # energy: cutting power weighted by time per tool type
    by_type: Dict[str, List[Any]] = {}
    for op in seq:
        by_type.setdefault(op["tool_type"], []).append(op)
    cutting_kwh = 0.0
    for ttype, ops in by_type.items():
        t = sum(_m(o)["cut_min"] for o in ops) / 60.0
        cutting_kwh += CUTTING_POWER_KW.get(ttype, 1.0) * t
    motion_kwh = (rapid_min + travel_min) / 60.0 * RAPID_POWER_KW
    energy_kwh = cutting_kwh + motion_kwh + change_energy

    wear_mm = sum(per_tool_cut.values())
    wear_frac = 0.0
    for tool_id, cut in per_tool_cut.items():
        ttype = m5.TOOLS_BY_ID[tool_id]["type"]
        life = TOOL_LIFE_MM.get(ttype, 1000.0)
        wear_frac += cut / life
    cost = (cycle_min / 60.0) * MACHINE_RATE_PER_H + energy_kwh * ENERGY_PRICE_PER_KWH + tool_cost

    return {
        "objectives": {
            "cycle_time_min": round(cycle_min, 3),
            "travel_mm": round(travel, 1),
            "tool_changes": int(changes),
        },
        "derived": {
            "cutting_time_min": round(cut_min, 3),
            "rapid_time_min": round(rapid_min + travel_min, 3),
            "energy_kwh": round(energy_kwh, 4),
            "tool_wear_mm": round(wear_mm, 2),
            "tool_life_consumed_fraction": round(wear_frac, 4),
            "cost_units": round(cost, 3),
        },
    }


def constraint_violations(seq) -> List[str]:
    """Hard constraints: all operations once, spot drill before its drill."""
    problems = []
    ids = [id(o) for o in seq]
    if len(set(ids)) != len(ids):
        problems.append("an operation appears more than once")
    pos = {id(o): i for i, o in enumerate(seq)}
    spot: Dict[int, int] = {}
    drill: Dict[int, int] = {}
    for i, o in enumerate(seq):
        if o["kind"] == "spot":
            spot[o["feature"]] = i
        elif o["kind"] == "drill":
            drill[o["feature"]] = i
    for feat, di in drill.items():
        si = spot.get(feat)
        if si is not None and si > di:
            problems.append(f"feature {feat}: drill before spot drill")
    return problems


def _dominates(a, b):
    """Constrained dominance: feasible beats infeasible, else Pareto dominance."""
    if a["violations"] == 0 and b["violations"] > 0:
        return True
    if a["violations"] > 0 and b["violations"] == 0:
        return False
    if a["violations"] > 0 and b["violations"] > 0 and a["violations"] != b["violations"]:
        return a["violations"] < b["violations"]
    oa, ob = a["objectives"], b["objectives"]
    keys = ("cycle_time_min", "travel_mm", "tool_changes")
    better = any(oa[k] < ob[k] for k in keys)
    worse = any(oa[k] > ob[k] for k in keys)
    return better and not worse


def _fast_nondominated(pop):
    fronts = [[]]
    for p in pop:
        p["dominated"] = []
        p["dom_count"] = 0
        for q in pop:
            if p is q:
                continue
            if _dominates(p, q):
                p["dominated"].append(q)
            elif _dominates(q, p):
                p["dom_count"] += 1
        if p["dom_count"] == 0:
            p["rank"] = 0
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in p["dominated"]:
                q["dom_count"] -= 1
                if q["dom_count"] == 0:
                    q["rank"] = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1] if fronts and not fronts[-1] else fronts


def _crowding(front):
    if not front:
        return
    keys = ("cycle_time_min", "travel_mm", "tool_changes")
    for p in front:
        p["crowd"] = 0.0
    for k in keys:
        front.sort(key=lambda p: p["objectives"][k])
        front[0]["crowd"] = front[-1]["crowd"] = float("inf")
        lo, hi = front[0]["objectives"][k], front[-1]["objectives"][k]
        if hi - lo < 1e-12:
            continue
        for i in range(1, len(front) - 1):
            front[i]["crowd"] += (front[i + 1]["objectives"][k] -
                                  front[i - 1]["objectives"][k]) / (hi - lo)


def _order_crossover(a: List[int], b: List[int], rng: random.Random) -> List[int]:
    n = len(a)
    i, j = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[i:j + 1] = a[i:j + 1]
    fill = [x for x in b if x not in a[i:j + 1]]
    k = 0
    for idx in range(n):
        if child[idx] is None:
            child[idx] = fill[k]
            k += 1
    return child


def _mutate(chrom: List[int], rng: random.Random, rate: float = 0.25):
    if len(chrom) < 2 or rng.random() > rate:
        return chrom
    i, j = rng.sample(range(len(chrom)), 2)
    chrom = list(chrom)
    chrom[i], chrom[j] = chrom[j], chrom[i]
    return chrom


def optimize(ops, tool_change_s: float = 1.2, pop_size: int = 20,
             generations: int = 16, seed: int = 12345,
             max_ops: int = 80,
             baseline_sequences: Optional[Dict[str, list]] = None
             ) -> Dict[str, Any]:
    """Runs NSGA-II over the operation order and returns the Pareto front."""
    if not ops:
        return {"available": False, "reason": "no machinable operations for this part"}
    if len(ops) > max_ops:
        return {
            "available": False,
            "reason": f"{len(ops)} operations exceeds the {max_ops}-operation search "
                      "budget; exhaustive sequencing is not attempted",
        }

    rng = random.Random(seed)
    t0 = time.perf_counter()
    cache: Dict[Tuple[int, ...], Dict[str, Any]] = {}
    # Operation timing/length is independent of order: compute it once.
    pre = {id(o): op_metrics(o) for o in ops}

    def assess(chrom):
        key = tuple(chrom)
        if key in cache:
            return cache[key]
        seq = [ops[i] for i in chrom]
        ev = evaluate_sequence(seq, tool_change_s=tool_change_s, metrics=pre)
        ev["violations"] = len(constraint_violations(seq))
        ev["chrom"] = list(chrom)
        cache[key] = ev
        return ev

    # Warm start with the four reference strategies (A-D) so the Pareto front can
    # never be worse than the strategies this research already reports. Index maps
    # turn each reference sequence back into a chromosome.
    idx = {id(o): i for i, o in enumerate(ops)}

    def _to_chrom(seq):
        seen = set()
        chrom = []
        for o in seq:
            i = idx.get(id(o))
            if i is not None and i not in seen:
                seen.add(i)
                chrom.append(i)
        return chrom

    def _spatial(seq):
        feats = sorted({o["feature"] for o in seq})
        pos = [next((o["x"], o["y"]) for o in seq if o["feature"] == n) for n in feats]
        order = m5.order_points(pos, (0.0, 0.0))
        out = []
        for i in order:
            out += [o for o in seq if o["feature"] == feats[i]]
        return out

    def _grouped(seq):
        rank = {"center_drill": 0, "drill": 1, "end_mill": 2}
        keys = sorted({(rank[o["tool_type"]], o["diameter"], o["tool"]) for o in seq})
        out = []
        for _, _, t in keys:
            out += [o for o in seq if o["tool"] == t]
        return out

    # Compute each reference sequence exactly ONCE: order_points() runs an OR-Tools
    # TSP with a 1 s time limit, so recomputing B and D here dominated the runtime.
    if baseline_sequences:
        base_seqs = {k: baseline_sequences[k] for k in ("A", "B", "C", "D")
                     if k in baseline_sequences and baseline_sequences[k]}
    else:
        base_seqs = {"A": ops, "B": _spatial(ops), "C": _grouped(ops),
                     "D": m5.optimize_sequence(ops)}

    seeds = [_to_chrom(seq) for seq in base_seqs.values()]
    population = []
    for s in seeds:
        if len(s) == len(ops):
            population.append(assess(s))
    base = list(range(len(ops)))
    while len(population) < pop_size:
        c = base[:]
        rng.shuffle(c)
        population.append(assess(c))

    for _ in range(generations):
        fronts = _fast_nondominated([dict(p) for p in population])
        for f in fronts:
            _crowding(f)
        # map back to assessments (fronts hold copies)
        offspring = []
        while len(offspring) < pop_size:
            a = rng.choice(population)
            b = rng.choice(population)
            p1 = a if (a["violations"], a["objectives"]["cycle_time_min"]) <= \
                      (b["violations"], b["objectives"]["cycle_time_min"]) else b
            a = rng.choice(population)
            b = rng.choice(population)
            p2 = a if (a["violations"], a["objectives"]["cycle_time_min"]) <= \
                      (b["violations"], b["objectives"]["cycle_time_min"]) else b
            child = _order_crossover(p1["chrom"], p2["chrom"], rng)
            child = _mutate(child, rng)
            offspring.append(assess(child))
        combined = population + offspring
        fronts = _fast_nondominated([dict(p) for p in combined])
        nxt = []
        for f in fronts:
            _crowding(f)
            f.sort(key=lambda p: (p["rank"], -p["crowd"]))
            for p in f:
                nxt.append(assess(p["chrom"]))
                if len(nxt) >= pop_size:
                    break
            if len(nxt) >= pop_size:
                break
        population = nxt

    fronts = _fast_nondominated(population)
    front = fronts[0] if fronts else population
    pareto = []
    for p in sorted(front, key=lambda p: p["objectives"]["cycle_time_min"]):
        pareto.append({
            "objectives": p["objectives"],
            "derived": p["derived"],
            "constraint_violations": p["violations"],
            "sequence": [
                {"op": i, "feature": ops[i]["feature"], "kind": ops[i]["kind"],
                 "tool": ops[i]["tool"], "x": round(ops[i]["x"], 2),
                 "y": round(ops[i]["y"], 2)}
                for i in p["chrom"]
            ],
        })

    # ---- baselines using the SAME estimator and the SAME sequences ----------
    baselines = {}
    for key, seq in base_seqs.items():
        ev = evaluate_sequence(seq, tool_change_s=tool_change_s, metrics=pre)
        baselines[key] = {"objectives": ev["objectives"], "derived": ev["derived"],
                          "constraint_violations": len(constraint_violations(seq))}

    def pick(metric):
        best = min(pareto, key=lambda p: p["objectives"][metric])
        return {"objectives": best["objectives"], "derived": best["derived"]}

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "available": True,
        "algorithm": {
            "name": "NSGA-II (constrained, non-dominated sorting + crowding distance)",
            "population": pop_size,
            "generations": generations,
            "seed": seed,
            "evaluations": len(cache),
            "objective_count": 3,
            "objectives": ["cycle_time_min", "travel_mm", "tool_changes"],
            "why_not_more": "tool wear is order-invariant and energy/cost are monotone "
                            "functions of time and tool changes, so extra objectives "
                            "would not add independent search pressure; they are "
                            "reported as derived metrics instead",
        },
        "runtime_s": elapsed,
        "pareto_front": pareto,
        "best_cycle_time": pick("cycle_time_min"),
        "best_travel": pick("travel_mm"),
        "best_tool_changes": pick("tool_changes"),
        "baselines": baselines,
        "assumptions": [
            f"Machine rate {MACHINE_RATE_PER_H} currency/hour (assumption)",
            f"Energy price {ENERGY_PRICE_PER_KWH} currency/kWh (assumption)",
            f"Rapid traverse {m5.RAPID_MM_MIN:.0f} mm/min (research baseline, same as A-D)",
            f"Tool-change time {tool_change_s:.1f} s, identical for every candidate",
            "Cutting power and tool life per tool type are stated assumptions, not "
            "measurements from a specific machine",
            "Feeds and speeds come from tables/cutting_params.csv exactly as in m5",
        ],
        "reproducibility": {
            "random_seed": seed,
            "deterministic": True,
            "command": "python src/optimize_multiobjective.py --help",
        },
    }
