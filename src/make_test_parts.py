# src/make_test_parts.py   (run from the cnc-ai folder)
import os
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.gp import gp_Ax2, gp_Pnt, gp_Dir
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs

L, W, H = 100.0, 80.0, 30.0   # block size in mm


def block():
    return BRepPrimAPI_MakeBox(L, W, H).Shape()


def add_hole(shape, x, y, dia, depth):
    """Drill from the top face. depth >= H means a through hole."""
    z0 = H - depth if depth < H else -1.0
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z0), gp_Dir(0, 0, 1)),
                                   dia / 2, H + 1 - z0).Shape()
    return BRepAlgoAPI_Cut(shape, cyl).Shape()


def add_pocket(shape, cx, cy, size_x, size_y, depth):
    """Rectangular pocket cut from the top face."""
    cutter = BRepPrimAPI_MakeBox(gp_Pnt(cx - size_x / 2, cy - size_y / 2, H - depth),
                                 size_x, size_y, depth + 1).Shape()
    return BRepAlgoAPI_Cut(shape, cutter).Shape()


def save(shape, name):
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    path = os.path.join("data", "raw", name)
    if w.Write(path) != 1:
        raise RuntimeError("write failed: " + path)
    print("saved", path)


if __name__ == "__main__":
    os.makedirs(os.path.join("data", "raw"), exist_ok=True)

    save(block(), "part1_block.step")                                   # plain block

    p = add_hole(block(), 50, 40, 10, 100)                              # through hole, 10 mm
    save(p, "part2_through_hole.step")

    p = add_hole(block(), 30, 40, 8, 15)                                # blind hole, 8 mm, 15 deep
    save(p, "part3_blind_hole.step")

    p = add_pocket(block(), 50, 40, 30, 20, 10)                         # pocket 30x20x10
    save(p, "part4_pocket.step")

    p = block()                                                         # mixed part
    p = add_hole(p, 20, 20, 6, 12)
    p = add_hole(p, 80, 20, 10, 100)
    p = add_pocket(p, 50, 55, 30, 20, 8)
    p = add_pocket(p, 50, 20, 40, 8, 6)                                 # slot-like pocket
    save(p, "part5_mixed.step")