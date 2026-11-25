"""
webapp/backend/gcode_preview.py
Parses generated CNC G-code (.nc) into 3D line segments for the web viewer.
Distinguishes rapids (G0) and cuts (G1).
Handles modal XYZ coordinates, comments in parentheses, and feed/speed words.
Does not alter the .nc file.
"""
import re
from typing import List, Dict, Any, Tuple


def parse_gcode_toolpath(gcode_text: str) -> Dict[str, Any]:
    """
    Parses G-code text and extracts:
    - rapids: list of [[x0, y0, z0], [x1, y1, z1]] line segments for G0
    - cuts:   list of [[x0, y0, z0], [x1, y1, z1]] line segments for G1
    - bounds: min and max coordinates encountered
    - tool_segments: dict mapping tool_id to list of cut segments
    """
    rapids: List[List[List[float]]] = []
    cuts: List[List[List[float]]] = []

    # Current state
    cur_x = 0.0
    cur_y = 0.0
    cur_z = 20.0  # default TOOL_CHANGE_Z
    modal_motion = "G0"  # default modal motion
    cur_tool = "T0"

    # Regex patterns
    comment_pattern = re.compile(r"\(.*?\)")
    g_pattern = re.compile(r"G([0-9]+)")
    t_pattern = re.compile(r"T([0-9]+)")
    x_pattern = re.compile(r"X([-+]?[0-9]*\.?[0-9]+)")
    y_pattern = re.compile(r"Y([-+]?[0-9]*\.?[0-9]+)")
    z_pattern = re.compile(r"Z([-+]?[0-9]*\.?[0-9]+)")

    for line in gcode_text.splitlines():
        line = line.strip()
        if not line:
            continue

        # Strip comments
        cleaned_line = comment_pattern.sub("", line).strip()
        if not cleaned_line:
            continue

        # Tool change check
        t_match = t_pattern.search(cleaned_line)
        if t_match and "M6" in cleaned_line:
            cur_tool = f"T{t_match.group(1)}"

        # Check motion codes
        g_matches = g_pattern.findall(cleaned_line)
        for g_code in g_matches:
            if g_code in ("0", "00"):
                modal_motion = "G0"
            elif g_code in ("1", "01"):
                modal_motion = "G1"

        # Check coordinates
        x_match = x_pattern.search(cleaned_line)
        y_match = y_pattern.search(cleaned_line)
        z_match = z_pattern.search(cleaned_line)

        # If no coordinate was changed on this line, skip segment creation
        if not (x_match or y_match or z_match):
            continue

        next_x = float(x_match.group(1)) if x_match else cur_x
        next_y = float(y_match.group(1)) if y_match else cur_y
        next_z = float(z_match.group(1)) if z_match else cur_z

        start_pt = [round(cur_x, 3), round(cur_y, 3), round(cur_z, 3)]
        end_pt = [round(next_x, 3), round(next_y, 3), round(next_z, 3)]

        # Only add if there is actual movement
        if start_pt != end_pt:
            segment = [start_pt, end_pt]
            if modal_motion == "G0":
                rapids.append(segment)
            elif modal_motion == "G1":
                cuts.append(segment)

        cur_x = next_x
        cur_y = next_y
        cur_z = next_z

    return {
        "rapids": rapids,
        "cuts": cuts,
        "rapid_count": len(rapids),
        "cut_count": len(cuts),
    }
