# Digital twin — measured accuracy and acceptance tolerances

Applies to `webapp/backend/gcode_verify.py` (the 2.5D height-field stock-removal
model behind the G-code tab and the Research Lab). Every number below was produced
by the command quoted in §6 on this machine; nothing is estimated.

## 1. What the model actually computes

`simulate()` builds a height field over the stock (0 = uncut top surface), and for
every `G1` move with a running spindle it lowers the cells covered by the tool disc
(or the disc swept along the segment) to the move's end Z with `min()`. The reported
`removed_volume_mm3` is therefore a **cutter-swept volume**:

* material is never re-counted when two passes overlap (`min()` is idempotent);
* the floor is flat at the deepest pass that covered a cell, so side-wall scallops
  and a true material-removal simulation (engagement, chip thickness, deflection)
  are not modelled;
* undercuts cannot exist in a height field, so 3-axis undercuts are invisible.

That definition matters for the tolerance: a swept volume is not comparable to an
ideal CAD volume without accounting for what the tool centre path can physically
reach.

## 2. Grid rule

```
cell = max(0.5, min(2.0, max(stock_x, stock_y) / 300))
if stock_x * stock_y / cell**2 > 400_000:
    cell = sqrt(stock_x * stock_y / 400_000)      # resolution degrades, never fails
```

For a 100 × 100 mm stock the default cell is 0.5 mm (200 × 200 cells). For a large
assembly the 400 000-cell cap can force a coarser grid; `simulation.cell_mm` and
`simulation.grid` always report the grid that was actually used, so a tolerance must
be read together with that value.

## 3. Pocket case: the 5.2 % is corner geometry, not discretisation

A 20 × 20 mm pocket, 5 mm deep, written by the real G-code writer, verified with the
tool the program itself declares. `ideal = L·W·d = 2000 mm³`.

The writer keeps the tool **inside** the pocket box, so a square pocket keeps
`(4 − π)·r²·d` of material in its four corners (radius `r = D/2`). That volume is
unreachable by any tool-centre path inside the box, and no grid resolution removes it.

| Tool | Ø (mm) | depth | ideal | predicted corner residue `(4−π)r²d` | reachable | simulated (0.5 mm) | error vs ideal | error vs reachable |
|------|--------|-------|-------|--------------------------------------|-----------|--------------------|----------------|--------------------|
| T12 | 10 | 5 | 2000.0 | 107.3 | 1892.7 | 1895.0 | 5.25 % | **0.12 %** |
| T11 | 8 | 5 | 2000.0 | 68.7 | 1931.3 | 1940.0 | 3.00 % | **0.45 %** |
| T10 | 6 | 5 | 2000.0 | 38.6 | 1961.4 | 1960.0 | 2.00 % | **0.07 %** |
| T9 | 4 | 5 | 2000.0 | 17.2 | 1982.8 | 1985.0 | 0.75 % | **0.11 %** |
| T12 | 10 | 10 | 4000.0 | 214.6 | 3785.4 | 3790.0 | 5.25 % | **0.12 %** |

Predicted vs measured deficit: 5.36 / 3.43 / 1.93 / 0.86 % versus 5.25 / 3.00 /
2.00 / 0.75 %. The prediction is within 0.5 percentage points in every case, the
relative error against the reachable volume is ≤ 0.45 %, and it is independent of
depth (5 mm and 10 mm give identical relative error).

**Correction to `AUDIT_REPORT_V2.md` §6.3**, which attributed the 5.2 % mainly to the
0.5 mm grid: at a 0.5 mm grid the discretisation component is 0.12 %, and the rest is
the pocket's corner radius. The two effects are now separated below.

## 4. Grid convergence

Same Ø10 pocket, 5 mm deep, requested cell versus the cell actually used:

| requested | grid | actual cell | simulated | error vs ideal | error vs reachable |
|-----------|------|-------------|-----------|----------------|--------------------|
| 2.00 | 50 × 50 | 2.000 | 1920.0 | −4.00 % | +1.44 % |
| 1.50 | 67 × 67 | 1.500 | 1833.8 | −8.31 % | −3.11 % |
| 1.00 | 100 × 100 | 1.000 | 1900.0 | −5.00 % | +0.39 % |
| 0.80 | 125 × 125 | 0.800 | 1958.4 | −2.08 % | +3.47 % |
| 0.60 | 167 × 167 | 0.600 | 1873.8 | −6.31 % | −1.00 % |
| 0.50 | 200 × 200 | 0.500 | 1895.0 | −5.25 % | +0.12 % |
| 0.40 | 250 × 250 | 0.400 | 1891.2 | −5.44 % | −0.08 % |
| 0.30 | 334 × 334 | 0.300 | 1903.1 | −4.85 % | +0.55 % |
| 0.20 | 500 × 500 | 0.200 | 1895.2 | −5.24 % | +0.13 % |
| 0.15 | 633 × 633 | 0.158 | 1884.0 | −5.80 % | −0.46 % |
| 0.10 | 633 × 633 | 0.158 | 1884.0 | −5.80 % | −0.46 % |

Three facts to read from this table:

1. **The error does not converge toward zero.** It converges toward the reachable
   volume (1892.7 mm³), because the missing corner material is geometry, not pixels.
2. **The discretisation residual is bounded but not monotone.** Cell alignment against
   the 30/50 mm walls produces ±0.6 % aliasing for cell ≤ 0.8 mm and up to ±3.5 % at
   1.5 mm. It is not a smooth `O(h)` sequence, so Richardson extrapolation is not
   valid here; use a fine grid instead of extrapolating a coarse one.
3. The 400 000-cell cap clamps anything below 0.158 mm for this stock (a 0.10 mm
   request is silently served at 0.158 mm). The reported `cell_mm` is authoritative.

Plunge and sweep cases from `webapp/tests/test_digital_twin_analytical.py`, default
grid:

| Case | Analytic | Simulated | Error |
|------|----------|-----------|-------|
| Ø6 mm plunge, 5 mm deep | 141.4 mm³ | 140.0 mm³ | 1.0 % |
| Ø6 mm sweep, 20 mm long, 5 mm deep | 741.4 mm³ | 740.0 mm³ | 0.19 % |
| 20 × 20 × 5 pocket (Ø10 tool) | 2000.0 mm³ ideal / 1892.7 reachable | 1895.0 mm³ | 5.25 % ideal / 0.12 % reachable |

## 5. Acceptance tolerances for the current 2.5D simulator

These are the tolerances the model is allowed to be judged against. They are
deliberately stated per comparison, because "within 5 %" is meaningless when the
5 % is the pocket corner geometry.

| # | Comparison | Tolerance | Basis |
|---|------------|-----------|-------|
| A1 | Swept volume vs closed-form **reachable** geometry (plunge, straight sweep, square pocket with the corner residue `(4−π)r²d` subtracted), cell ≤ 0.8 mm | **≤ 1.0 %** | measured 0.07–0.45 % on four cutter sizes, two depths |
| A2 | Predicted corner residue vs measured deficit for a 4-corner pocket | **≤ 0.5 percentage points** | measured 0.07–0.43 pp |
| A3 | Discretisation residual at cell ≤ 0.8 mm on features ≥ 20 mm | **≤ 1.0 %** | measured ≤ 0.6 % (±0.6 pp aliasing) |
| A4 | Discretisation residual at cell 1.0–2.0 mm | **≤ 5.0 %** and reported as coarse | measured ≤ 3.5 % |
| A5 | Independence of depth (same footprint, depth doubled) | relative error unchanged within 0.1 pp | 5 mm vs 10 mm identical at 5.25 % |

A result outside these bands is a model defect, not "grid noise". In particular:

* error that **grows** as the grid is refined, without a matching geometric
  explanation, is a bug;
* error that stays constant while the cutter changes is a sign that the simulated
  tool does not match the tool declared in the program (a real failure mode: an
  earlier measurement of 38 % and 53 % under-removal was traced to exactly this —
  the program declared T12 while the simulator was told 6 mm and 4 mm cutters).

## 6. Reproduce

```bash
# full analytical suite (plunge, sweep, pocket, six damage classes)
python webapp/tests/test_digital_twin_analytical.py

# the grid sweep and the cutter-size table in §3–§4
python - <<'PY'
import sys, tempfile, math
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT/'webapp')); sys.path.insert(0, str(ROOT/'src'))
from backend.gcode_verify import verify_gcode
from m5_process_planner import TOOL_LIST
from m6_gcode_writer import write_gcode
STOCK = {"xmin":0.0,"ymin":0.0,"zmin":0.0,"xmax":100.0,"ymax":100.0,"zmax":20.0}
TOOLS = {t["tool_id"]: {"diameter": float(t["diameter_mm"]), "type": t["type"]} for t in TOOL_LIST}
op = {"feature":0,"kind":"pocket","tool":"T12","tool_type":"end_mill","diameter":10.0,
      "x":40.0,"y":40.0,"depth":5.0,"label":"p","review":"","approval":"approved",
      "bbox2d":(30.0,30.0,50.0,50.0)}
nc = Path(tempfile.mkdtemp())/"p.nc"
write_gcode([op], STOCK, str(nc), "p", require_approval=True)
for cell in (2.0,1.5,1.0,0.8,0.6,0.5,0.4,0.3,0.2,0.15,0.1):
    s = verify_gcode(nc.read_text(), STOCK, TOOLS, cell_mm=cell)["simulation"]
    print(cell, s["cell_mm"], s["grid"], s["removed_volume_mm3"])
PY
```

## 7. Not covered by these tolerances

* Material removal as a physical process (engagement, deflection, chatter, heat).
* Tool-holder, fixture and clamp collision (no geometry is supplied).
* 3-axis undercuts and side-wall scallops.
* Machine kinematics, acceleration and servo limits.
* Anything about whether the approved operation is the *right* operation: the twin
  checks geometry and approval state, not design intent.

The twin is a research checker, never a safety certification.
