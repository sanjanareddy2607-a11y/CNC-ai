"""Export the repository's own STEP fixtures in equivalent metric/imperial forms.

Why this exists
---------------
The generalisation question "does the same physical part give the same answer when
it is exported as AP214 millimetres or as AP242 inches?" cannot be answered by
reading code: it needs two files that describe the same solid in two unit systems
and an independent check that the conversion really happened (a 25.4 factor in the
coordinates and a CONVERSION_BASED_UNIT in the header, not a renamed header).

`occ_io` in this module is deliberately the *same* OCCT writer that produced the
repository's fixtures, so the exported files test our reader, not a third-party
exporter's quirks.

Supported exports (one command per case):
    --unit inch             scale the model by 1/25.4 and declare an inch unit
    --rotate X,deg Y,deg    rigid re-orientation of the same geometry
    --translate dx,dy,dz    rigid translation
    --schema AP242|AP214    header schema tag (geometry is unchanged)

The file is written with ``STEPControl_Writer`` then patched only where STEP
headers/units live (unit statement in the header + the entity that declares the
length unit), so a reader that trusts tokens instead of geometry is caught.

Usage:
    python src/m2e_export_step.py data/raw/part6_plate.step \\
        --out /tmp/part6_plate_inch.step --unit inch

Writes a sibling ``<out>.json`` manifest recording the exact transform, the
detected header unit and the face count, so the regression test can assert what
was exported rather than trust the filename.
"""
from __future__ import annotations

import os as _os
import sys as _sys

# dev-only OCC shim (see devtools/occ_compat.py); a no-op on conda pythonocc-core
if _os.environ.get("CNC_AI_OCC_COMPAT") == "1":
    _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
    import devtools.occ_compat  # noqa: F401

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopoDS import topods
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf

from m1_cad_reader import detect_schema, detect_units, get_faces, load_step


def _rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    return mz @ my @ mx


def transform_shape(shape, scale: float = 1.0, rot_deg=(0.0, 0.0, 0.0),
                    translate=(0.0, 0.0, 0.0)):
    """Rigid transform + uniform scale, applied by OCCT (no re-tessellation)."""
    trsf = gp_Trsf()
    rx, ry, rz = (math.radians(v) for v in rot_deg)
    r = _rotation_matrix(rx, ry, rz)
    # gp_Trsf.SetValues takes the 3x3 part row-wise, then the translation
    trsf.SetValues(float(scale * r[0, 0]), float(scale * r[0, 1]), float(scale * r[0, 2]), float(translate[0]),
                   float(scale * r[1, 0]), float(scale * r[1, 1]), float(scale * r[1, 2]), float(translate[1]),
                   float(scale * r[2, 0]), float(scale * r[2, 1]), float(scale * r[2, 2]), float(translate[2]))
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _patch_units(text: str, unit: str) -> str:
    """Rewrites only the length-unit declarations, leaving every coordinate alone.

    The caller has already multiplied the coordinates by the right factor, so the
    file must now *declare* that unit rather than scale again.

    STEP represents a non-SI length unit as a conversion-based unit whose
    ``NAMED_UNIT`` points at the SI metre:

        #a = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
        #b = ( CONVERSION_BASED_UNIT('INCH',#c) NAMED_UNIT(#m) ... );
        #c = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#<metre>);
        GLOBAL_UNIT_ASSIGNED_CONTEXT((#b,#angle,#solid))

    The first version of this function produced a malformed entity and OCCT
    segfaulted on it, which is exactly why the export is validated by re-reading
    the file before it is used.
    """
    if unit != "inch":
        return text
    # Real AP214/AP242 inch exports declare ONE compound unit entity that is both
    # CONVERSION_BASED_UNIT and LENGTH_UNIT, with a DIMENSIONAL_EXPONENTS entity:
    #   #a = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#metre_si);
    #   #b = ( CONVERSION_BASED_UNIT('INCH',#a) LENGTH_UNIT() NAMED_UNIT(#dim) );
    #   GLOBAL_UNIT_ASSIGNED_CONTEXT((#b,#angle,#solid));
    # Building this graph in any other shape (a LENGTH_UNIT that is both SI and
    # conversion-based) makes the OCCT reader segfault, which the read-back
    # validation below now catches before a file reaches a user.
    m = re.search(r"#(\d+)\s*=\s*\(\s*LENGTH_UNIT\(\)\s*NAMED_UNIT\(\*\)\s*"
                  r"SI_UNIT\([^)]*\)\s*\);", text, re.IGNORECASE)
    if not m:
        raise ValueError("no plain SI LENGTH_UNIT entity to convert to inches")
    next_id = max(int(x) for x in re.findall(r"#(\d+)\s*=", text)) + 1
    dim_id, si_metre_id, measure_id, inch_id = (next_id + i for i in range(4))
    angle = re.search(r"#(\d+)\s*=\s*\(\s*NAMED_UNIT\(\*\)\s*PLANE_ANGLE_UNIT\(\)", text)
    solid = re.search(r"#(\d+)\s*=\s*\(\s*NAMED_UNIT\(\*\)\s*SI_UNIT\([^)]*\)\s*SOLID_ANGLE_UNIT",
                      text)
    block = (f"#{dim_id}= DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n"
             f"#{si_metre_id}= ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) );\n"
             f"#{measure_id}= LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#{si_metre_id});\n"
             f"#{inch_id}= ( CONVERSION_BASED_UNIT('INCH',#{measure_id}) LENGTH_UNIT() "
             f"NAMED_UNIT(#{dim_id}) );\n")
    text = text.replace(m.group(0), m.group(0) + "\n" + block, 1)
    extra = [f"#{int(angle.group(1))}"] if angle else []
    extra += [f"#{int(solid.group(1))}"] if solid else []
    ctx = (f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{inch_id},{','.join(extra)}))"
           if extra else f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{inch_id}))")
    text = re.sub(r"GLOBAL_UNIT_ASSIGNED_CONTEXT\s*\(\s*\([^)]*\)\s*\)", ctx, text)
    return text


def _validate_readable(path: str) -> None:
    """Re-reads the exported file with OCCT and returns its face count."""
    _fmap, faces = get_faces(load_step(path, normalize_units=True))
    if not faces:
        raise RuntimeError(f"{path}: OCCT read the export but found no faces")


def export(src: str, out: str, unit: str = "mm", schema: str | None = None,
           rot_deg=(0.0, 0.0, 0.0), translate=(0.0, 0.0, 0.0)) -> dict:
    src_shape = load_step(src, normalize_units=True)
    scale = 1.0 / 25.4 if unit == "inch" else 1.0
    shape = transform_shape(src_shape, scale=scale, rot_deg=rot_deg, translate=translate)
    _fmap, faces_in = get_faces(src_shape)
    _fmap2, faces_out = get_faces(shape)

    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    status = writer.Write(str(out))
    if status != 1:
        raise RuntimeError(f"STEP writer returned {status} for {out}")

    text = Path(out).read_text(encoding="latin-1", errors="ignore")
    patched = _patch_units(text, unit)
    if schema:
        want = {"AP242": "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF",
                "AP214": "AUTOMOTIVE_DESIGN"}.get(schema.upper())
        if want:
            patched = re.sub(r"(FILE_SCHEMA\s*\(\s*\(\s*')AP209[^']*'",
                             rf"\g<1>{want}'", patched)
            patched = re.sub(r"(FILE_SCHEMA\s*\(\s*\(\s*')AP242[^']*'",
                             rf"\g<1>{want}'", patched)
            patched = re.sub(r"(FILE_SCHEMA\s*\(\s*\(\s*')AUTOMOTIVE_DESIGN[^']*'",
                             rf"\g<1>{want}'", patched)
    if patched != text:
        Path(out).write_text(patched, encoding="latin-1")

    # Validate the file by actually reading it back: a malformed unit entity makes
    # OCCT crash, so an unreadable export must fail here, not in a user session.
    _validate_readable(out)

    final_text = Path(out).read_text(encoding="latin-1", errors="ignore")
    unit_label, factor = detect_units(final_text)
    manifest = {
        "source": str(src),
        "output": str(out),
        "requested_unit": unit,
        "header_unit": unit_label,
        "header_scale_to_mm": factor,
        "header_schema": detect_schema(final_text),
        "requested_schema": schema,
        "coordinate_scale_applied": scale,
        "rotation_deg": list(rot_deg),
        "translation": list(translate),
        "faces_in": len(faces_in),
        "faces_out": len(faces_out),
    }
    Path(str(out) + ".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--unit", default="mm", choices=["mm", "inch"])
    ap.add_argument("--schema", default=None, choices=["AP214", "AP242"])
    ap.add_argument("--rotate", default="0,0,0",
                    help="X,Y,Z rotation in degrees")
    ap.add_argument("--translate", default="0,0,0")
    a = ap.parse_args()
    rot = tuple(float(v) for v in a.rotate.split(","))
    tr = tuple(float(v) for v in a.translate.split(","))
    man = export(a.src, a.out, unit=a.unit, schema=a.schema, rot_deg=rot, translate=tr)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
