# src/m1_cad_reader.py
import re
import sys
from pathlib import Path

from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID, TopAbs_SHELL
from OCC.Core.TopExp import topexp
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.TopoDS import topods
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import (GeomAbs_Plane, GeomAbs_Cylinder,
                              GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus)
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.gp import gp_Trsf, gp_Pnt

SURFACE_NAMES = ["plane", "cylinder", "cone", "sphere", "torus", "other"]
_TYPE_MAP = {GeomAbs_Plane: 0, GeomAbs_Cylinder: 1, GeomAbs_Cone: 2,
             GeomAbs_Sphere: 3, GeomAbs_Torus: 4}

# Metadata of the most recently loaded STEP file (units, schema, solid count).
# A module global keeps the existing load_step(path) signature intact for the
# frozen research scripts while letting the web API report file diagnostics.
LAST_STEP_META = {}


class StepFileError(ValueError):
    """Raised when a file is not a readable STEP file, as opposed to a valid STEP
    file whose geometry the pipeline cannot handle. Subclasses ValueError so the
    web API maps it to HTTP 422 (unprocessable input)."""


_LENGTH_UNIT_STMT = re.compile(r"[^;]*\bLENGTH_UNIT\b[^;]*;", re.IGNORECASE | re.DOTALL)
_SCHEMA_RE = re.compile(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'", re.IGNORECASE)


def _read_text(path):
    """Reads a STEP file as text; latin-1 keeps every byte (STEP is ASCII)."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        raise StepFileError(f"Cannot open the uploaded file: {e}") from e
    return raw.decode("latin-1", errors="ignore")


def validate_step_file(path):
    """Checks that `path` really is an ISO-10303-21 (STEP) exchange file.

    Returns the decoded text. Raises StepFileError naming the failed check, so
    "wrong file" is never confused with "valid STEP file, unsupported geometry".
    """
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        raise StepFileError("The uploaded file is empty (0 bytes).")
    text = _read_text(path)
    stripped = text.lstrip("\ufeff \t\r\n")
    if not stripped.startswith("ISO-10303-21"):
        head = stripped[:60].replace("\n", " ").strip()
        raise StepFileError(
            "This is not a STEP (ISO-10303-21) exchange file. "
            f"The file starts with: {head!r}. "
            "Export the part as STEP AP203/AP214/AP242 (.step/.stp) and retry."
        )
    up = text.upper()
    if "HEADER;" not in up or "DATA;" not in up:
        raise StepFileError(
            "The STEP file is incomplete: its HEADER or DATA section is missing. "
            "The download or export was probably truncated."
        )
    if "END-ISO-10303-21" not in up:
        raise StepFileError(
            "The STEP file is truncated: the END-ISO-10303-21 terminator is missing."
        )
    return text


def detect_units(text):
    """Returns (unit_label, scale_to_mm).

    Detection order matters: a CONVERSION_BASED_UNIT (inch, foot) also carries an
    SI base unit, so the conversion-based unit has to win over the SI one.
    """
    stmts = _LENGTH_UNIT_STMT.findall(text) or [text]
    blob = " ".join(stmts).upper()

    conv = re.search(r"CONVERSION_BASED_UNIT\s*\(\s*'([^']+)'", blob)
    if conv:
        name = conv.group(1).strip().upper()
        factors = {
            "INCH": ("inch", 25.4), "IN": ("inch", 25.4), "INCHES": ("inch", 25.4),
            "FOOT": ("foot", 304.8), "FEET": ("foot", 304.8),
            "MILLIMETRE": ("mm", 1.0), "MILLIMETER": ("mm", 1.0),
            "CENTIMETRE": ("cm", 10.0), "CENTIMETER": ("cm", 10.0),
            "METRE": ("m", 1000.0), "METER": ("m", 1000.0),
        }
        if name in factors:
            return factors[name]

    if re.search(r"SI_UNIT\s*\(\s*\.MILLI\.\s*,\s*\.METRE\.\s*\)", blob):
        return ("mm", 1.0)
    if re.search(r"SI_UNIT\s*\(\s*\.CENTI\.\s*,\s*\.METRE\.\s*\)", blob):
        return ("cm", 10.0)
    if re.search(r"SI_UNIT\s*\(\s*\$\s*,\s*\.METRE\.\s*\)", blob):
        return ("m", 1000.0)
    if "MILLIMETRE" in blob or "MILLIMETER" in blob:
        return ("mm", 1.0)
    if "INCH" in text.upper():
        return ("inch", 25.4)
    return ("unknown (assumed mm)", 1.0)


def detect_schema(text):
    """Best-effort AP203/AP214/AP242 identification from FILE_SCHEMA."""
    m = _SCHEMA_RE.search(text)
    if not m:
        return "unknown"
    raw = m.group(1).strip()
    up = raw.upper()
    if "AP242" in up or "MANAGED_MODEL_BASED" in up:
        return "AP242"
    if "AUTOMOTIVE_DESIGN" in up:
        return "AP214"
    if "CONFIG_CONTROL_DESIGN" in up:
        return "AP203"
    return raw or "unknown"


def count_subshapes(shape):
    """(#solids, #shells, #faces) using indexed maps."""
    out = []
    for kind in (TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE):
        m = TopTools_IndexedMapOfShape()
        topexp.MapShapes(shape, kind, m)
        out.append(m.Extent())
    return tuple(out)


def _scale_shape(shape, factor):
    trsf = gp_Trsf()
    trsf.SetScale(gp_Pnt(0.0, 0.0, 0.0), float(factor))
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


_CARTESIAN_RE = re.compile(r"CARTESIAN_POINT\s*\([^,]*,\s*\(([^)]*)\)", re.IGNORECASE)


def _file_coordinate_extent(text):
    """Largest axis extent of the raw CARTESIAN_POINTs in the file text.

    Independent of any library: it is the geometry as written.  Used only to find
    out what factor the STEP reader applied, never for modelling.
    """
    xs = ys = zs = None
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    n = 0
    for m in _CARTESIAN_RE.finditer(text):
        parts = [p.strip() for p in m.group(1).split(",") if p.strip()]
        if len(parts) != 3:
            continue
        try:
            x, y, z = (float(p) for p in parts)
        except ValueError:
            continue
        lo = [min(lo[0], x), min(lo[1], y), min(lo[2], z)]
        hi = [max(hi[0], x), max(hi[1], y), max(hi[2], z)]
        n += 1
        if n >= 200000:
            break
    if n < 2:
        return None
    return tuple(hi[k] - lo[k] for k in range(3))


def _shape_extent(shape):
    """Largest axis extent of the imported shape, in the reader's working unit."""
    box = Bnd_Box()
    try:
        brepbndlib.AddOptimal(shape, box, False, False)
    except Exception:
        brepbndlib.Add(shape, box)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return (x1 - x0, y1 - y0, z1 - z0)


def _applied_unit_factor(shape, text, declared_factor):
    """How many model units per *file* unit the STEP reader actually applied.

    Measured, not assumed: the ratio between the imported extent and the extent of
    the CARTESIAN_POINTs in the text.  OCCT's ``SystemLengthUnit`` cannot be used
    for this: it reports the unit the reader was *asked to produce* (always 1.0 =
    millimetres here), not the conversion it performed.  A file written in inches
    therefore came back 25.4x too large while that accessor still said 1.0.

    Fallback when the measurement is not decisive (e.g. the text holds many unrelated
    points): assume the reader behaved as declared, which is the historical
    behaviour this function preserves for millimetre files.
    """
    extent_file = _file_coordinate_extent(text)
    extent_model = _shape_extent(shape)
    tol = 1e-6
    candidates = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "inch": 25.4, "foot": 304.8}
    if not extent_file or not extent_model:
        return float(declared_factor), "declared (no coordinate extent to measure)"
    ratios = sorted(a / b for a, b in zip(extent_model, extent_file)
                    if b > 1e-9 and a > 1e-9)
    if not ratios:
        return float(declared_factor), "declared (no coordinate extent to measure)"
    measured = ratios[len(ratios) // 2]
    nearest = min(candidates.items(), key=lambda kv: abs(kv[1] - measured))
    if abs(nearest[1] - measured) / nearest[1] <= 0.02:
        return float(nearest[1]), f"measured {measured:.4g} ({nearest[0]} coordinates)"

    # A ratio far from any single unit means the reader applied the declared
    # conversion on top of coordinates that were already converted - the classic
    # double-scaling defect (an inch-declared file holding millimetre numbers).
    # Undo it by the declared factor and report the residual as the model factor.
    residual = measured / float(declared_factor) if declared_factor else measured
    return (residual,
            f"measured {measured:.4g}: the file declares x{declared_factor:g}, so the "
            f"reader's result is x{measured:.4g}; corrected by dividing by "
            f"{declared_factor:g} (residual x{residual:.4g})")


def load_step(path, normalize_units=False):
    """Reads a STEP file and returns the OCC shape in millimetres.

    Unit handling: STEPControl_Reader applies the file's declared length unit
    during translation *when the schema and the exporter agree with it*.  The
    declared unit is therefore measured after translation instead of assumed
    (see ``_model_scale``), and ``normalize_units=True`` removes whatever
    factor is still outstanding so that every later stage - face areas,
    centroids, bounding boxes, radii, edge lengths and graph tensors - works in
    millimetres.

    The pipeline calls this with ``normalize_units=True``.  The default stays
    ``False`` so frozen research scripts that record the historical behaviour
    keep producing the same numbers.
    """
    text = validate_step_file(path)
    unit_label, factor = detect_units(text)

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(path))
    if status != 1:
        raise StepFileError(
            "OpenCascade could not read this STEP file. The header looks like STEP, "
            f"but the geometry section could not be translated (status {status}). "
            "The file may be corrupt or use an unsupported schema."
        )
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape is None or shape.IsNull():
        raise StepFileError("The STEP file contains no translatable geometry.")

    applied, applied_source = _applied_unit_factor(shape, text, factor)
    # millimetres per model unit after translation
    remaining = 1.0 / applied if applied > 1e-12 else float(factor)
    system_unit_mm = applied
    solids, shells, faces = count_subshapes(shape)
    if faces == 0:
        raise StepFileError(
            "The STEP file parsed, but it contains no B-Rep faces. "
            "It may hold only wireframe, annotation or PMI data."
        )

    meta = {
        "schema": detect_schema(text),
        "unit": unit_label,
        "scale_to_mm": factor,
        "reader_applied_model_units_per_file_unit": round(float(applied), 6),
        "reader_unit_source": applied_source,
        "model_units_to_mm": round(remaining, 9),
        "unit_applied_by_opencascade": True,
        "unit_scale_applied": 1.0,
        "solids": solids,
        "shells": shells,
        "faces": faces,
        "file_bytes": Path(path).stat().st_size,
    }
    if normalize_units and abs(remaining - 1.0) > 1e-9:
        shape = _scale_shape(shape, remaining)
        meta["units_normalised"] = True
        meta["unit_scale_applied"] = round(remaining, 9)
    else:
        meta["units_normalised"] = False
    # Mutated in place (not rebound) so `from m1_cad_reader import LAST_STEP_META`
    # in other modules keeps pointing at the same dict.
    LAST_STEP_META.clear()
    LAST_STEP_META.update(meta)
    return shape


def get_faces(shape):
    """Returns (index map, list of faces). Face number i here = node i in the graph."""
    fmap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, fmap)
    faces = [topods.Face(fmap.FindKey(i)) for i in range(1, fmap.Extent() + 1)]
    return fmap, faces


def face_info(face):
    surf = BRepAdaptor_Surface(face)
    t = _TYPE_MAP.get(surf.GetType(), 5)
    props = GProp_GProps()
    brepgprop.SurfaceProperties(face, props)
    direction, radius = None, 0.0
    if t == 0:
        direction = surf.Plane().Axis().Direction()
    elif t == 1:
        cyl = surf.Cylinder()
        direction = cyl.Axis().Direction()
        radius = cyl.Radius()
    elif t == 2:
        direction = surf.Cone().Axis().Direction()
    d = (0.0, 0.0, 0.0)
    if direction is not None:
        d = (direction.X(), direction.Y(), direction.Z())
        if t == 0 and face.Orientation() == TopAbs_REVERSED:
            d = tuple(-v for v in d)  # make plane normal point outward
    return {"type": t, "area": props.Mass(), "dir": d, "radius": radius}


if __name__ == "__main__":
    shape = load_step(sys.argv[1])
    _, faces = get_faces(shape)
    print("STEP meta:", LAST_STEP_META)
    print("Number of faces:", len(faces))
    for i, f in enumerate(faces):
        info = face_info(f)
        print(i, SURFACE_NAMES[info["type"]], "area=%.1f" % info["area"],
              "radius=%.2f" % info["radius"])
