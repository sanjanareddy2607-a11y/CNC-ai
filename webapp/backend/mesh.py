"""
webapp/backend/mesh.py
Tessellates a CAD STEP model using OpenCascade's BRepMesh_IncrementalMesh.
Returns per-face mesh data (vertices and triangle indices) oriented outwards,
with coordinates shifted so the bounding box minimum is (0, 0, 0).
"""
from typing import List, Dict, Any, Tuple
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopAbs import TopAbs_REVERSED


def tessellate_faces(faces: list, stock: Dict[str, float], deflection: float = 0.1) -> Dict[str, Any]:
    """
    Tessellates each face in `faces` (in the exact order returned by get_faces(shape)).
    
    stock: dict with xmin, ymin, zmin, xmax, ymax, zmax
    deflection: linear deflection in mm for triangulation
    
    Returns:
    {
        "faces": [
            {
                "face_index": int,
                "vertices": [x, y, z, ...],  # flat list of floats, shifted by min corner
                "indices": [i0, i1, i2, ...], # flat list of integer triangle indices
                "triangle_count": int,
                "vertex_count": int
            },
            ...
        ],
        "bounds": {
            "x_size": float,
            "y_size": float,
            "z_size": float
        }
    }
    """
    x0 = stock["xmin"]
    y0 = stock["ymin"]
    z0 = stock["zmin"]

    faces_mesh_data = []

    for fi, face in enumerate(faces):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation(face, loc)
        if tri is None or tri.NbTriangles() == 0:
            faces_mesh_data.append({
                "face_index": fi,
                "vertices": [],
                "indices": [],
                "triangle_count": 0,
                "vertex_count": 0,
            })
            continue

        reversed_face = (face.Orientation() == TopAbs_REVERSED)
        trsf = loc.Transformation() if not loc.IsIdentity() else None

        flat_vertices: List[float] = []
        for i in range(1, tri.NbNodes() + 1):
            pt = tri.Node(i)
            if trsf:
                pt = pt.Transformed(trsf)
            flat_vertices.extend([
                round(pt.X() - x0, 4),
                round(pt.Y() - y0, 4),
                round(pt.Z() - z0, 4)
            ])

        flat_indices: List[int] = []
        for i in range(1, tri.NbTriangles() + 1):
            t = tri.Triangle(i)
            n1, n2, n3 = (t.Get() if hasattr(t, "Get") else t)
            # Triangulation node indices are 1-based, convert to 0-based
            # If face is reversed, swap vertex 2 and 3 so triangles face outwards
            if reversed_face:
                flat_indices.extend([n1 - 1, n3 - 1, n2 - 1])
            else:
                flat_indices.extend([n1 - 1, n2 - 1, n3 - 1])

        faces_mesh_data.append({
            "face_index": fi,
            "vertices": flat_vertices,
            "indices": flat_indices,
            "triangle_count": tri.NbTriangles(),
            "vertex_count": tri.NbNodes(),
        })

    return {
        "faces": faces_mesh_data,
        "bounds": {
            "x_size": round(stock["xmax"] - x0, 3),
            "y_size": round(stock["ymax"] - y0, 3),
            "z_size": round(stock["zmax"] - z0, 3),
        }
    }


def mesh_shape(shape, faces: list, stock: Dict[str, float], deflection: float = 0.1) -> Dict[str, Any]:
    """
    Runs BRepMesh on the whole shape, then extracts per-face mesh data.
    """
    mesh = BRepMesh_IncrementalMesh(shape, deflection)
    mesh.Perform()
    return tessellate_faces(faces, stock, deflection)
