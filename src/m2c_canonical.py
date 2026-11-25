# src/m2c_canonical.py
import copy
import numpy as np


def canonical_axes(g):
    """Make every cylinder axis that has a floor point the same way as that floor's normal
    (the convention seen in MFCAD++). Returns a corrected copy of the graph."""
    is_dict = isinstance(g, dict)
    x = np.array(g["x"] if is_dict else g.x, copy=True)
    ei = np.asarray(g["edge_index"] if is_dict else g.edge_index)
    ea = np.asarray(g["edge_attr"] if is_dict else g.edge_attr)
    for i in range(x.shape[0]):
        if x[i, 1] < 0.5:                          # not a cylinder
            continue
        d = x[i, 7:10].astype(float)
        dots = []
        for e in np.where(ei[0] == i)[0]:
            j = int(ei[1, e])
            if x[j, 0] > 0.5 and ea[e, 1] > 0.5:   # a plane joined by a concave edge
                dot = float(np.dot(d, x[j, 7:10].astype(float)))
                if abs(dot) > 0.99:                # floor is perpendicular to the axis
                    dots.append(dot)
        if dots and all(v < 0 for v in dots):
            x[i, 7:10] = -x[i, 7:10]
    g2 = copy.copy(g)
    if is_dict:
        g2["x"] = x
    else:
        g2.x = x
    return g2