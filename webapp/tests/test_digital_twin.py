"""Regression test for the independent G-code digital twin.

Run from the project root with the cnc_web environment:

    python webapp/tests/test_digital_twin.py

It generates a real program through the pipeline, then checks that the twin
accepts it and that deliberately damaged variants are rejected. Damage that the
twin does not catch is reported as a MISS instead of being hidden.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "src"))

from backend.pipeline_service import run_pipeline_analysis  # noqa: E402
from backend.gcode_verify import verify_gcode, parse_program  # noqa: E402
from m5_process_planner import TOOLS_BY_ID  # noqa: E402

TOOLS = {k: {"diameter": float(v["diameter_mm"]), "type": v["type"]}
         for k, v in TOOLS_BY_ID.items()}


def main():
    result = run_pipeline_analysis("data/raw/part6_plate.step", 1.2, "twin_test")
    stock = result["part"]["bbox"]
    features = result["features"]
    text = result["gcode"]["text"]

    # The preview is truncated at 400 lines; read the full program from disk.
    nc = ROOT / "webapp" / "runtime" / "twin_test_D.nc"
    if nc.exists():
        text = nc.read_text(encoding="utf-8")

    base = verify_gcode(text, stock, TOOLS, features=features)
    print(f"clean program: status={base['status']} "
          f"violations={len(base['violations'])} "
          f"collisions={len(base['potential_collisions'])} "
          f"unmachined={len(base['unmachined_features'])} "
          f"overcut={len(base.get('overcut') or [])}")
    assert base["status"] == "pass", "clean generated program should pass"
    assert base["cutting_moves"] > 0, "no cutting moves were simulated"
    assert base["simulation"]["removed_volume_mm3"] > 0, "nothing was removed"

    lines = text.splitlines()
    variants = {
        "rapid through the part at depth": "\n".join(
            lines[:-1] + ["G0 X5.000 Y5.000 Z-3.000", "M30"]) + "\n",
        "cut 80 mm too deep": "\n".join(
            lines[:-1] + ["G1 Z-99.000 F100", "M30"]) + "\n",
        "no program end": "\n".join(lines[:-1]) + "\n",
        "cut with spindle stopped": "\n".join(
            lines[:-1] + ["M5", "G1 X10.000 Y10.000 Z-2.000 F200", "M30"]) + "\n",
        "feed rate removed from a cut": "\n".join(
            re.sub(r"\s*F\d+", "", ln) if ln.startswith("G1") else ln
            for ln in (lines[:-1] + ["M30"])) + "\n",
    }

    missed = []
    for name, body in variants.items():
        rep = verify_gcode(body, stock, TOOLS, features=features)
        caught = rep["status"] in ("fail", "review")
        print(f"  damage '{name}': {'caught' if caught else 'MISSED'} "
              f"(status={rep['status']})")
        if not caught:
            missed.append(name)

    # Modal parser sanity: tool changes and units must be tracked.
    parsed = parse_program(text)
    print(f"parser: {parsed['line_count']} commands, "
          f"{len(parsed['tool_changes'])} tool changes, ended={parsed['ended']}")
    assert parsed["tool_changes"], "tool changes were not tracked"
    assert parsed["ended"], "M30 was not detected"

    if missed:
        print("SELF-TEST FAILED, missed damage:", missed)
        sys.exit(1)
    print("DIGITAL TWIN SELF-TEST PASSED")


if __name__ == "__main__":
    main()
