# src/make_demo_part.py   (run from the cnc-ai folder)
import os
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.gp import gp_Ax2, gp_Pnt, gp_Dir
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs

L, W, H = 160.0, 100.0, 20.0


def hole(shape, x, y, dia, depth):
    z0 = H - depth if depth < H else -1.0
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z0), gp_Dir(0, 0, 1)),
                                   dia / 2, H + 1 - z0).Shape()
    return BRepAlgoAPI_Cut(shape, cyl).Shape()


def pocket(shape, cx, cy, sx, sy, depth):
    cutter = BRepPrimAPI_MakeBox(gp_Pnt(cx - sx / 2, cy - sy / 2, H - depth),
                                 sx, sy, depth + 1).Shape()
    return BRepAlgoAPI_Cut(shape, cutter).Shape()


if __name__ == "__main__":
    p = BRepPrimAPI_MakeBox(L, W, H).Shape()
    for x, y, d, depth in [(20, 20, 6, 12), (140, 80, 6, 12), (20, 80, 10, 99), (140, 20, 10, 99),
                           (80, 50, 6, 12), (50, 20, 10, 99), (110, 80, 6, 12), (50, 80, 10, 99)]:
        p = hole(p, x, y, d, depth)
    p = pocket(p, 80, 20, 30, 20, 8)
    p = pocket(p, 110, 50, 24, 16, 6)
    os.makedirs(os.path.join("data", "raw"), exist_ok=True)
    w = STEPControl_Writer()
    w.Transfer(p, STEPControl_AsIs)
    w.Write(os.path.join("data", "raw", "part6_plate.step"))
    print("saved data/raw/part6_plate.step")