# src/m6_gcode_writer.py
import math
from m5_process_planner import (TOOLS_BY_ID, cutting_data, SAFE_CLEAR, R_PLANE, FINISH_ALLOW,
                                RAPID_MM_MIN, TOOL_CHANGE_S)

TOOL_CHANGE_Z = 20.0     # height above stock top for tool changes
PECK_CLEAR = 0.5         # after a retract, rapid back down to this far above the last cut depth
BORE_SEG_TOL = 0.02      # max chord deviation of a circular-interpolation segment (mm)

# States that may appear in an executable program (see webapp/backend/approval_gate.py).
CUTTABLE_APPROVAL = ("approved", "auto_approved")


class UnapprovedOperationError(RuntimeError):
    """Raised instead of writing a cutting move for an operation that is not approved.

    This is the last line of defence: even if a caller forgets to filter, the writer
    itself refuses to emit unapproved or zero-depth cutting commands.
    """


class Emitter:
    def __init__(self):
        self.lines = []
        self.pos = [0.0, 0.0, TOOL_CHANGE_Z]
        self.cut_min = 0.0
        self.rapid_mm = 0.0
        self.tool_changes = 0

    def raw(self, s):
        self.lines.append(s)

    def comment(self, s):
        self.lines.append("(" + s.replace("(", "[").replace(")", "]") + ")")

    def op_marker(self, op, operation=None):
        """Machine-readable approval marker read independently by the digital twin.

        `operation` is the 1-based index of this block in the program. A feature can
        produce more than one operation (a hole is spot-drilled, then drilled), so the
        feature id alone is not a unique operation identifier.
        """
        suffix = f" op={operation}" if operation is not None else ""
        self.comment(f"OP feature={op['feature']} approval={op.get('approval') or 'unapproved'}"
                     f" kind={op['kind']} tool={op['tool']}{suffix}")

    def _move(self, x, y, z):
        new = [self.pos[0] if x is None else x, self.pos[1] if y is None else y,
               self.pos[2] if z is None else z]
        d = math.dist(self.pos, new)
        self.pos = new
        return d

    @staticmethod
    def _fmt(x, y, z):
        s = ""
        if x is not None:
            s += f" X{x:.3f}"
        if y is not None:
            s += f" Y{y:.3f}"
        if z is not None:
            s += f" Z{z:.3f}"
        return s

    def g0(self, x=None, y=None, z=None):
        d = self._move(x, y, z)
        if d < 1e-9:                      # already there: do not print a useless line
            return
        self.rapid_mm += d
        self.lines.append("G0" + self._fmt(x, y, z))

    def g1(self, x=None, y=None, z=None, f=100):
        self.cut_min += self._move(x, y, z) / f
        self.lines.append("G1" + self._fmt(x, y, z) + f" F{f:.0f}")


def drill_block(em, op, tool, cd):
    """Drilling written as plain moves (no G81/G83), so every simulator and machine understands it."""
    x, y, depth = op["x"], op["y"], op["depth"]
    if em.pos[2] < R_PLANE:
        em.g0(z=R_PLANE)
    em.g0(x=x, y=y)
    em.g0(z=R_PLANE)
    if op["kind"] == "spot":
        em.g1(z=-depth, f=cd["feed"])
        em.g0(z=R_PLANE)
        return
    q = max(1.0, float(tool["diameter_mm"]))          # peck depth = one diameter
    z = 0.0
    while z > -depth + 1e-6:
        target = max(z - q, -depth)
        if z < 0:
            em.g0(z=z + PECK_CLEAR)                   # rapid down to just above the last depth
        em.g1(z=target, f=cd["feed"])
        em.g0(z=R_PLANE)                              # full retract to clear the chips
        z = target


def slot_step_block(em, op, tool, cd):
    """2.5D milling block for rectangular slots and steps.

    Respects closed walls (keeping radius r inside, plus FINISH_ALLOW during
    roughing when space permits) and clears up to open boundaries without
    exceeding the feature's stock envelope.
    """
    x0, y0, x1, y1 = op["bbox2d"]
    D = float(tool["diameter_mm"])
    r = D / 2.0
    cx0, cy0, cx1, cy1 = x0 + r, y0 + r, x1 - r, y1 - r
    if cx0 > cx1 + 1e-6 or cy0 > cy1 + 1e-6:
        em.comment("SKIPPED: tool too large for this slot/step")
        return
    cx0, cx1 = min(cx0, cx1), max(cx0, cx1)
    cy0, cy1 = min(cy0, cy1), max(cy0, cy1)
    closed = set(op.get("closed_sides") or [])
    xa = cx0 + (FINISH_ALLOW if "xmin" in closed else 0.0)
    xb = cx1 - (FINISH_ALLOW if "xmax" in closed else 0.0)
    ya = cy0 + (FINISH_ALLOW if "ymin" in closed else 0.0)
    yb = cy1 - (FINISH_ALLOW if "ymax" in closed else 0.0)
    can_finish = (xa <= xb + 1e-6 and ya <= yb + 1e-6
                  and (xa > cx0 + 1e-6 or xb < cx1 - 1e-6
                       or ya > cy0 + 1e-6 or yb < cy1 - 1e-6))
    rx0, rx1 = (xa, xb) if can_finish else (cx0, cx1)
    ry0, ry1 = (ya, yb) if can_finish else (cy0, cy1)
    depth = op["depth"]
    ap = max(0.1, min(cd["ap"], depth))
    ae = max(0.1, cd["ae"])
    ys, y = [], ry0
    while y < ry1 - 1e-6:
        ys.append(y)
        y += ae
    ys.append(ry1)
    levels, z = [], 0.0
    while z > -depth + 1e-6:
        z = max(z - ap, -depth)
        levels.append(z)
    prev = 0.0
    for z in levels:
        em.g0(z=R_PLANE)
        em.g0(x=rx0, y=ry0)
        em.g0(z=prev + PECK_CLEAR)
        em.g1(z=z, f=cd["plunge"])
        for i, yy in enumerate(ys):
            if i > 0:
                em.g1(y=yy, f=cd["feed"])
            em.g1(x=(rx1 if i % 2 == 0 else rx0), f=cd["feed"])
        em.g0(z=R_PLANE)
        prev = z
    if can_finish:
        em.comment("finishing pass along closed walls at full depth")
        em.g0(x=rx0, y=ry0)
        em.g0(z=-depth + PECK_CLEAR)
        em.g1(z=-depth, f=cd["plunge"])
        for px, py in [(cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1), (cx0, cy0), (rx0, ry0)]:
            em.g1(x=px, y=py, f=cd["feed"])
    em.g0(z=SAFE_CLEAR)


def pocket_block(em, op, tool, cd):
    x0, y0, x1, y1 = op["bbox2d"]
    D = float(tool["diameter_mm"])
    r = D / 2.0
    xa, xb = x0 + r + FINISH_ALLOW, x1 - r - FINISH_ALLOW
    ya, yb = y0 + r + FINISH_ALLOW, y1 - r - FINISH_ALLOW
    if xa > xb or ya > yb:
        em.comment("SKIPPED: tool too large for this pocket")
        return
    depth = op["depth"]
    ap = max(0.1, min(cd["ap"], depth))
    ae = max(0.1, cd["ae"])
    ys, y = [], ya
    while y < yb - 1e-6:
        ys.append(y)
        y += ae
    ys.append(yb)
    levels, z = [], 0.0
    while z > -depth + 1e-6:
        z = max(z - ap, -depth)
        levels.append(z)
    prev = 0.0
    for z in levels:                                    # roughing, one zig-zag per depth level
        em.g0(z=R_PLANE)
        em.g0(x=xa, y=ya)
        em.g0(z=prev + PECK_CLEAR)                      # rapid down through air / already-cut area
        em.g1(z=z, f=cd["plunge"])
        for i, yy in enumerate(ys):
            if i > 0:
                em.g1(y=yy, f=cd["feed"])
            em.g1(x=(xb if i % 2 == 0 else xa), f=cd["feed"])
        em.g0(z=R_PLANE)
        prev = z
    em.comment("finishing pass along the walls at full depth")
    em.g0(x=xa, y=ya)
    em.g0(z=-depth + PECK_CLEAR)
    em.g1(z=-depth, f=cd["plunge"])
    cx0, cy0, cx1, cy1 = x0 + r, y0 + r, x1 - r, y1 - r
    for px, py in [(cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1), (cx0, cy0), (xa, ya)]:
        em.g1(x=px, y=py, f=cd["feed"])
    em.g0(z=SAFE_CLEAR)


def _circle_segments(radius, tol=BORE_SEG_TOL):
    """Segments needed so a chord approximates the arc within `tol`.

    The bore is written as straight G1 moves (no G2/G3) so the same program runs on
    any controller and, more importantly, so the independent simulator - which only
    models G0/G1 - verifies exactly the path that will be cut.
    """
    if radius <= tol:
        return 8
    ang = 2.0 * math.acos(max(-1.0, 1.0 - tol / radius))
    return max(8, int(math.ceil(2.0 * math.pi / ang)))


def bore_block(em, op, tool, cd):
    """Circular-interpolation bore: an end mill smaller than the hole orbits the
    measured hole centre, clearing one depth level at a time from the centre outwards.

    Rings are spaced at most one tool radius apart so consecutive passes overlap and
    no core or ring of material is left, and the last ring cuts the bore wall at the
    measured radius. Every move is G0/G1.
    """
    x, y, depth = op["x"], op["y"], op["depth"]
    R = float(op["hole_diameter"]) / 2.0            # measured hole radius
    r = float(tool["diameter_mm"]) / 2.0            # tool radius
    rho = R - r                                      # tool-centre radius at the wall
    if rho <= 1e-6:
        em.comment("SKIPPED: tool is not smaller than the bore")
        return
    ap = max(0.1, min(cd["ap"], depth))
    step = max(0.1, min(cd["ae"], r))               # ring spacing: >= 50 % overlap
    rings, rr = [], step
    while rr < rho - 1e-6:
        rings.append(rr)
        rr += step
    rings.append(rho)                                # final ring on the wall
    levels, z = [], 0.0
    while z > -depth + 1e-6:
        z = max(z - ap, -depth)
        levels.append(z)
    prev = 0.0
    for z in levels:
        em.g0(z=R_PLANE)
        em.g0(x=x, y=y)
        em.g0(z=prev + PECK_CLEAR)                  # rapid down to above the last cut here
        em.g1(z=z, f=cd["plunge"])                  # plunge at the centre (core removed)
        for rad in rings:
            n = _circle_segments(rad)
            for k in range(n + 1):
                a = 2.0 * math.pi * k / n
                em.g1(x=x + rad * math.cos(a), y=y + rad * math.sin(a), f=cd["feed"])
        em.g0(z=R_PLANE)
        prev = z
    em.g0(z=SAFE_CLEAR)


def _check_program_ops(seq, require_approval):
    """Refuses to write a program that contains an unapproved or invalid operation.

    Runs before a single line is written so a refusal never leaves a partial file.
    """
    if not require_approval:
        return
    bad = []
    for op in seq:
        state = op.get("approval")
        if state not in CUTTABLE_APPROVAL:
            bad.append(f"feature {op['feature']} ({op['kind']}) has approval state "
                       f"'{state or 'none'}'")
            continue
        try:
            depth = float(op.get("depth") or 0.0)
        except (TypeError, ValueError):
            depth = 0.0
        if depth <= 1e-6:
            bad.append(f"feature {op['feature']} ({op['kind']}) has depth {depth:g} mm")
    if bad:
        raise UnapprovedOperationError(
            "Refusing to write executable G-code: " + "; ".join(bad[:6]) +
            (f" (+{len(bad) - 6} more)" if len(bad) > 6 else ""))


def write_gcode(seq, stock, path, title, require_approval=True):
    _check_program_ops(seq, require_approval)
    sx, sy, sz = stock["xmax"] - stock["xmin"], stock["ymax"] - stock["ymin"], stock["zmax"] - stock["zmin"]
    em = Emitter()
    em.comment(title)
    if not require_approval:
        em.comment("PROPOSED ONLY - NOT APPROVED FOR CUTTING; do not run this file")
    em.comment("units mm; work zero: X0 Y0 = stock corner (min X, min Y), Z0 = top of stock")
    em.comment(f"stock size X{sx:.2f} Y{sy:.2f} Z{sz:.2f}")
    em.comment("drilling is written as plain G0/G1 moves with pecking (no canned cycles)")
    em.raw("G21 G90 G17 G54 G40 G49 G80 G94")
    em.raw(f"G0 Z{TOOL_CHANGE_Z:.3f}")                 # start from a safe height
    current, tools_used = None, []
    for op_index, op in enumerate(seq, 1):
        tool = TOOLS_BY_ID[op["tool"]]
        cd = cutting_data(tool)
        num = int(op["tool"].lstrip("T"))
        if op["tool"] != current:
            em.g0(z=TOOL_CHANGE_Z)
            em.raw("M5")
            em.raw(f"T{num} M6")
            em.raw(f"S{cd['rpm']} M3")
            em.tool_changes += 1
            current = op["tool"]
            tools_used.append({"number": num, "type": tool["type"], "diameter": float(tool["diameter_mm"])})
        em.op_marker(op, op_index)
        em.comment(op["label"])
        if op.get("review"):
            em.comment("REVIEW NOTES: " + op["review"])
        if op["kind"] in ("spot", "drill"):
            drill_block(em, op, tool, cd)
        elif op["kind"] == "bore":
            bore_block(em, op, tool, cd)
        elif op["kind"] in ("slot", "step"):
            em.g0(z=SAFE_CLEAR)
            em.g0(x=op["bbox2d"][0], y=op["bbox2d"][1])
            slot_step_block(em, op, tool, cd)
        else:
            em.g0(z=SAFE_CLEAR)
            em.g0(x=op["bbox2d"][0], y=op["bbox2d"][1])
            pocket_block(em, op, tool, cd)
    em.raw("M5")
    em.g0(z=TOOL_CHANGE_Z)
    em.g0(x=0.0, y=0.0)
    em.raw("M30")
    with open(path, "w") as f:
        f.write("\n".join(em.lines) + "\n")
    est = em.cut_min + em.rapid_mm / RAPID_MM_MIN + em.tool_changes * TOOL_CHANGE_S / 60.0
    return {"est_min": est, "tool_changes": em.tool_changes, "rapid_mm": em.rapid_mm,
            "cut_min": em.cut_min, "tools": tools_used, "lines": len(em.lines),
            "approved": bool(require_approval),
            "operation_count": len(seq)}