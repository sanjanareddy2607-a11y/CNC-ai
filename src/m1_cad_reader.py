# src/m1_cad_reader.py
import sys
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCC.Core.TopExp import topexp
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.TopoDS import topods
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import (GeomAbs_Plane, GeomAbs_Cylinder,
                              GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus)
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import brepgprop

SURFACE_NAMES = ["plane", "cylinder", "cone", "sphere", "torus", "other"]
_TYPE_MAP = {GeomAbs_Plane: 0, GeomAbs_Cylinder: 1, GeomAbs_Cone: 2,
             GeomAbs_Sphere: 3, GeomAbs_Torus: 4}


def load_step(path):
    reader = STEPControl_Reader()
    if reader.ReadFile(path) != 1:
        raise RuntimeError("Could not read STEP file: " + path)
    reader.TransferRoots()
    return reader.OneShape()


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
    print("Number of faces:", len(faces))
    for i, f in enumerate(faces):
        info = face_info(f)
        print(i, SURFACE_NAMES[info["type"]], "area=%.1f" % info["area"],
              "radius=%.2f" % info["radius"])