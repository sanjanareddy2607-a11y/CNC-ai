# src/check_labels.py
import re, sys
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.StepShape import StepShape_AdvancedFace
from m1_cad_reader import get_faces


def labels_from_text(path):
    """Labels in the order they appear in the file."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    return [int(m) for m in re.findall(r"ADVANCED_FACE\s*\(\s*'(\d+)'", txt)]


def labels_from_occ(path):
    """Labels in the order OpenCascade numbers the faces (the order my graph uses)."""
    reader = STEPControl_Reader()
    if reader.ReadFile(path) != 1:
        raise RuntimeError("could not read " + path)
    reader.TransferRoots()
    shape = reader.OneShape()
    tr = reader.WS().TransferReader()
    _, faces = get_faces(shape)
    out = []
    for f in faces:
        ent = tr.EntityFromShapeResult(f, 1)
        adv = StepShape_AdvancedFace.DownCast(ent)
        out.append(int(adv.Name().ToCString()))
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print("FILE:", path)
        t = labels_from_text(path)
        print("  file order      :", t)
        try:
            o = labels_from_occ(path)
            print("  OpenCascade order:", o)
            print("  RESULT:", "MATCH" if t == o else "DIFFERENT ORDER")
        except Exception as e:
            print("  could not read names through OpenCascade:", repr(e))