"""Development-only OCC compatibility layer: pythonocc-core API  ->  OCP (PyPI).

Why this file exists
--------------------
The application's deployment target (Render, see render-build.sh) installs
OpenCASCADE through conda-forge as ``pythonocc-core``, which provides the
``OCC.Core.*`` package hierarchy.  On a plain Debian/Ubuntu box (this sandbox,
CI runners without conda) only the PyPI wheel ``cadquery-ocp`` is installable;
it exposes the same OCCT 8.0 kernel under ``OCP.*`` with a slightly different
binding style (``_s`` class methods instead of module functions, no
``TopTools_IndexedMapOfShape`` binding at all).

This module builds an ``OCC.Core.*`` package tree backed by ``OCP`` so the
research pipeline can be executed and regression-tested outside conda.  It is
**development tooling only**:

  * it is imported by ``devtools/dev_env.py`` which the tests reach through
    ``CNC_AI_OCC_COMPAT=1``; nothing in ``src/`` or ``webapp/`` imports it,
  * production still runs real pythonocc-core on Render,
  * the only behaviour it re-implements is the topological index map, whose
    semantics (insertion order, same-first-occurrence identity) are documented
    on the OCCT class it stands in for.

Usage:
    CNC_AI_OCC_COMPAT=1 python -m pytest webapp/tests ...
or
    import devtools.occ_compat  # installs the OCC.Core.* shim in sys.modules
"""
from __future__ import annotations

import sys
import types

import OCP.OCP as _O


# ---------------------------------------------------------------------------
# Shims for behaviour differences between the two bindings
# ---------------------------------------------------------------------------
from OCP.OCP.collections import (  # noqa: E402
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as IndexedMapOfShape,
    Map_TopoDS_Shape_TopTools_ShapeMapHasher as _MapOfShape,
)


class _TopExp:
    """``OCC.Core.TopExp.topexp`` equivalent (``TopExp`` static class)."""

    @staticmethod
    def MapShapes(shape, kind, anmap) -> None:
        _O.TopExp.TopExp.MapShapes_s(shape, kind, anmap)

    @staticmethod
    def MapShapesAndAncestors(shape, kind, kind2, anmap) -> None:
        _O.TopExp.TopExp.MapShapesAndAncestors_s(shape, kind, kind2, anmap)

    @staticmethod
    def FirstVertex(edge, cumOri=True):
        return _O.TopExp.TopExp.FirstVertex_s(edge, cumOri)

    @staticmethod
    def LastVertex(edge, cumOri=True):
        return _O.TopExp.TopExp.LastVertex_s(edge, cumOri)


class _topods:
    """``OCC.Core.TopoDS.topods`` equivalent (down-casts)."""

    @staticmethod
    def Face(shape):
        return _O.TopoDS.TopoDS.Face(shape)

    @staticmethod
    def Edge(shape):
        return _O.TopoDS.TopoDS.Edge(shape)

    @staticmethod
    def Solid(shape):
        return _O.TopoDS.TopoDS.Solid(shape)

    @staticmethod
    def Shell(shape):
        return _O.TopoDS.TopoDS.Shell(shape)

    @staticmethod
    def Wire(shape):
        return _O.TopoDS.TopoDS.Wire(shape)

    @staticmethod
    def Vertex(shape):
        return _O.TopoDS.TopoDS.Vertex(shape)


class _brepgprop:
    """``OCC.Core.BRepGProp.brepgprop`` equivalent."""

    @staticmethod
    def SurfaceProperties(face, props) -> None:
        _O.BRepGProp.BRepGProp.SurfaceProperties_s(face, props)

    @staticmethod
    def LinearProperties(edge, props) -> None:
        _O.BRepGProp.BRepGProp.LinearProperties_s(edge, props)

    @staticmethod
    def VolumeProperties(shape, props) -> None:
        _O.BRepGProp.BRepGProp.VolumeProperties_s(shape, props)


class _brepbndlib:
    """``OCC.Core.BRepBndLib.brepbndlib`` equivalent."""

    @staticmethod
    def Add(shape, box, useTriangulation=True) -> None:
        _O.BRepBndLib.BRepBndLib.Add_s(shape, box, useTriangulation)

    @staticmethod
    def AddOptimal(shape, box, useTriangulation=True, useShapeTolerance=False) -> None:
        _O.BRepBndLib.BRepBndLib.AddOptimal_s(shape, box, useTriangulation, useShapeTolerance)

    @staticmethod
    def AddClose(shape, box) -> None:
        _O.BRepBndLib.BRepBndLib.AddClose_s(shape, box)


class _FloatProxy:
    """Mutable float standing in for a C++ output parameter."""

    __slots__ = ("value",)

    def __init__(self, value=0.0):
        self.value = float(value)

    def __float__(self):
        return self.value

    def __repr__(self):
        return f"_FloatProxy({self.value!r})"


class _EdgePcurve:
    """Cache of Geom2d pcurves per (edge, face): the 4-argument OCP overload
    needs output floats, so ask for the curve once and remember it.

    Keying this cache by ``id(edge.TShape())`` was WRONG: ``TShape()`` returns a
    fresh Python wrapper on every call, so the id is the address of a temporary
    that CPython recycles.  Two different faces could therefore be handed the
    same key and one received the other's pcurve, which produced a wrong surface
    normal and hence a wrong edge-convexity label.  Measured before the fix: the
    shipped graph builder reported 64 convex / 40 concave edges on part6 in some
    processes and 60/44 in others (same file, same code).

    The fix keeps each TShape wrapper alive next to its cache entry, so the
    address can never be recycled while the entry exists.
    """

    _cache = {}
    _alive = {}
    _max_entries = 200_000

    @classmethod
    def get(cls, edge, face):
        et, ft = edge.TShape(), face.TShape()
        key = (id(et), id(ft))
        if len(cls._cache) > cls._max_entries:
            cls._cache.clear()
            cls._alive.clear()
        cls._alive[key] = (et, ft)
        hit = cls._cache.get(key)
        if hit is not None:
            return hit
        first, last = _FloatProxy(), _FloatProxy()
        try:
            curve = _O.BRep.BRep_Tool.CurveOnSurface_s(edge, face, first, last)
        except TypeError:
            curve = None
        cls._cache[key] = curve
        return curve


class _BRep_Tool:
    """``OCC.Core.BRep.BRep_Tool`` equivalent (static methods -> module funcs)."""

    @staticmethod
    def CurveOnSurface(edge, face, oriented=True):
        """pythonocc signature (edge, face) -> (Geom2d_Curve, first, last).

        The parameter range is read with ``BRep_Tool.Range_s``, the OCCT call
        pythonocc's wrapper delegates to, instead of guessing at pybind output
        parameters.
        """
        # OCP only writes into a caller-provided proxy object; pythonocc
        # returns the range through the wrapper, so use the helper chosen here:
        # edge ranges in the pcurve come from Range_s, which is a clean tuple.
        first, last = _O.BRep.BRep_Tool.Range_s(edge, face)
        curve = _EdgePcurve.get(edge, face)
        if curve is None:
            raise RuntimeError("edge has no pcurve on this face")
        return curve, first, last

    @staticmethod
    def Degenerated(edge) -> bool:
        return bool(_O.BRep.BRep_Tool.Degenerated_s(edge))

    @staticmethod
    def Triangulation(face, location):
        res = _O.BRep.BRep_Tool.Triangulation_s(face, location)
        return res

    @staticmethod
    def Surface(face):
        res = _O.BRep.BRep_Tool.Surface_s(face)
        return res

    @staticmethod
    def IsClosed(shape) -> bool:
        return bool(_O.BRep.BRep_Tool.IsClosed_s(shape))


_MODULES: dict[str, types.ModuleType] = {}


def _mod(name: str, attrs: dict) -> types.ModuleType:
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    _MODULES[name] = m
    return m


def _ocp_attr(module_name: str, attr: str):
    mod = getattr(_O, module_name)
    return getattr(mod, attr)


def install() -> None:
    """Registers the OCC.Core.* shim modules in sys.modules (idempotent)."""
    if "OCC.Core.gp" in sys.modules:
        return

    pkg = types.ModuleType("OCC")
    pkg.__path__ = []
    core = types.ModuleType("OCC.Core")
    core.__path__ = []
    sys.modules.setdefault("OCC", pkg)
    sys.modules.setdefault("OCC.Core", core)

    topabs = _mod("OCC.Core.TopAbs", {
        n: getattr(_O.TopAbs, n) for n in dir(_O.TopAbs) if n.startswith("TopAbs_")
    })
    topods_mod = _mod("OCC.Core.TopoDS", {
        "TopoDS": _O.TopoDS.TopoDS,
        "TopoDS_Shape": _O.TopoDS.TopoDS_Shape,
        "TopoDS_Face": _O.TopoDS.TopoDS_Face,
        "TopoDS_Edge": _O.TopoDS.TopoDS_Edge,
        "TopoDS_Solid": _O.TopoDS.TopoDS_Solid,
        "TopoDS_Shell": _O.TopoDS.TopoDS_Shell,
        "TopoDS_Wire": _O.TopoDS.TopoDS_Wire,
        "TopoDS_Vertex": _O.TopoDS.TopoDS_Vertex,
        "TopoDS_Compound": _O.TopoDS.TopoDS_Compound,
        "topods": _topods,
    })
    class TopExp_Explorer(_O.TopExp.TopExp_Explorer):
        """pythonocc accepts a bare int for the shape kind; OCP needs the enum."""

        def __init__(self, *args, **kwargs):
            args = tuple(_O.TopAbs.TopAbs_ShapeEnum(a) if isinstance(a, int) else a
                         for a in args)
            super().__init__(*args, **kwargs)

    topexp_mod = _mod("OCC.Core.TopExp", {
        "TopExp_Explorer": TopExp_Explorer,
        "TopExp": _O.TopExp.TopExp,
        "topexp": _TopExp,
    })
    toptools_mod = _mod("OCC.Core.TopTools", {
        "TopTools_IndexedMapOfShape": IndexedMapOfShape,
        "TopTools_ShapeMapHasher": _O.TopTools.TopTools_ShapeMapHasher,
    })
    gp_mod = _mod("OCC.Core.gp", {
        n: getattr(_O.gp, n) for n in dir(_O.gp) if n.startswith("gp_")
    })
    geomabs = _mod("OCC.Core.GeomAbs", {
        n: getattr(_O.GeomAbs, n) for n in dir(_O.GeomAbs) if n.startswith("GeomAbs_")
    })
    gprop = _mod("OCC.Core.GProp", {"GProp_GProps": _O.GProp.GProp_GProps})
    brepgprop_mod = _mod("OCC.Core.BRepGProp", {
        "brepgprop": _brepgprop,
        "BRepGProp": _O.BRepGProp.BRepGProp,
    })
    brepbndlib_mod = _mod("OCC.Core.BRepBndLib", {
        "brepbndlib": _brepbndlib,
        "BRepBndLib": _O.BRepBndLib.BRepBndLib,
    })
    bnd = _mod("OCC.Core.Bnd", {"Bnd_Box": _O.Bnd.Bnd_Box})
    brep = _mod("OCC.Core.BRep", {
        "BRep_Tool": _BRep_Tool,
        "BRep_Builder": _O.BRep.BRep_Builder,
        "BRep_Tool_Degenerated": _BRep_Tool.Degenerated,
        "BRep_Tool_CurveOnSurface": _BRep_Tool.CurveOnSurface,
    })
    brepclass = _mod("OCC.Core.BRepClass", {
        "BRepClass_FaceClassifier": _O.BRepClass.BRepClass_FaceClassifier,
    })
    brepadaptor = _mod("OCC.Core.BRepAdaptor", {
        "BRepAdaptor_Surface": _O.BRepAdaptor.BRepAdaptor_Surface,
        "BRepAdaptor_Curve": _O.BRepAdaptor.BRepAdaptor_Curve,
        "BRepAdaptor_Curve2d": _O.BRepAdaptor.BRepAdaptor_Curve2d,
    })
    brepbuilder = _mod("OCC.Core.BRepBuilderAPI", {
        "BRepBuilderAPI_Transform": _O.BRepBuilderAPI.BRepBuilderAPI_Transform,
        "BRepBuilderAPI_Copy": _O.BRepBuilderAPI.BRepBuilderAPI_Copy,
        "BRepBuilderAPI_MakeFace": _O.BRepBuilderAPI.BRepBuilderAPI_MakeFace,
        "BRepBuilderAPI_MakePolygon": _O.BRepBuilderAPI.BRepBuilderAPI_MakePolygon,
    })
    stepcontrol = _mod("OCC.Core.STEPControl", {
        "STEPControl_Reader": _O.STEPControl.STEPControl_Reader,
        "STEPControl_Writer": _O.STEPControl.STEPControl_Writer,
        "STEPControl_AsIs": _O.STEPControl.STEPControl_AsIs,
        "STEPControl_StepModelType": _O.STEPControl.STEPControl_StepModelType,
    })
    brepmesh = _mod("OCC.Core.BRepMesh", {
        "BRepMesh_IncrementalMesh": _O.BRepMesh.BRepMesh_IncrementalMesh,
    })
    toploc = _mod("OCC.Core.TopLoc", {
        "TopLoc_Location": _O.TopLoc.TopLoc_Location,
    })
    brepprim = _mod("OCC.Core.BRepPrimAPI", {
        "BRepPrimAPI_MakeBox": _O.BRepPrimAPI.BRepPrimAPI_MakeBox,
        "BRepPrimAPI_MakeCylinder": _O.BRepPrimAPI.BRepPrimAPI_MakeCylinder,
    })
    brepalgo = _mod("OCC.Core.BRepAlgoAPI", {
        "BRepAlgoAPI_Cut": _O.BRepAlgoAPI.BRepAlgoAPI_Cut,
    })
    poly = _mod("OCC.Core.Poly", {
        n: getattr(_O.Poly, n) for n in dir(_O.Poly) if n.startswith("Poly_")
    })
    quantity = _mod("OCC.Core.Quantity", {
        n: getattr(_O.Quantity, n) for n in dir(_O.Quantity) if n.startswith("Quantity_")
    })
    basetypes = _mod("OCC.Core.BRepTools", {
        "BRepTools": _O.BRepTools.BRepTools,
    })

    for name, mod in _MODULES.items():
        sys.modules[name] = mod
        parent, _, leaf = name.rpartition(".")
        setattr(sys.modules[parent], leaf, mod)
    setattr(pkg, "Core", core)


install()


# ---------------------------------------------------------------------------
# STEP entity naming (used only to read MFCAD++ per-face labels)
# ---------------------------------------------------------------------------
class _StepShape_AdvancedFace:
    @staticmethod
    def DownCast(entity):
        return entity


def _register_stepshape() -> None:
    mod = _mod("OCC.Core.StepShape", {"StepShape_AdvancedFace": _StepShape_AdvancedFace})
    sys.modules["OCC.Core.StepShape"] = mod
    setattr(sys.modules["OCC.Core"], "StepShape", mod)


_register_stepshape()


# ---------------------------------------------------------------------------
# Bnd_Box.Get(): OCP returns an opaque Limits struct, pythonocc a 6-tuple
# ---------------------------------------------------------------------------
_OrigBndBox = _O.Bnd.Bnd_Box


class Bnd_Box(_OrigBndBox):
    def Get(self):  # noqa: D401 - pythonocc compatibility
        return (self.GetXMin(), self.GetYMin(), self.GetZMin(),
                self.GetXMax(), self.GetYMax(), self.GetZMax())

    def CornerMin(self):  # keep pythonocc's gp_Pnt semantics
        return _OrigBndBox.CornerMin(self)

    def CornerMax(self):
        return _OrigBndBox.CornerMax(self)


sys.modules["OCC.Core.Bnd"].Bnd_Box = Bnd_Box


def pytest_bootstrap() -> None:
    """Re-export for tests that set CNC_AI_OCC_COMPAT=1 from inside themselves."""
    install()
