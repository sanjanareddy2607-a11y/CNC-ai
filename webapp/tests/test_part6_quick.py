import sys
from pathlib import Path

# Add project root and webapp
root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "webapp"))

from backend.pipeline_service import run_pipeline_analysis

res = run_pipeline_analysis("data/raw/part6_plate.step", tool_change_s=1.2, job_id="test_part6")
print("Features count:", len(res["features"]))
print("Strat A:", res["strategies"]["A"])
print("Strat D:", res["strategies"]["D"])
print("G-code lines:", res["gcode"]["line_count"])
print("Mesh faces:", len(res["mesh"]["faces"]))
print("Rapid segments:", res["toolpath"]["rapid_count"])
print("Cut segments:", res["toolpath"]["cut_count"])

# Check hard anchors
feats_len = len(res["features"])
assert feats_len == 10, f"Expected 10 features, got {feats_len}"

a_tc = res["strategies"]["A"]["tool_changes"]
assert a_tc == 18, f"Expected 18 changes for A, got {a_tc}"

a_tr = res["strategies"]["A"]["travel_mm"]
assert abs(a_tr - 444.9) < 0.2, f"Expected 444.9 travel for A, got {a_tr}"

d_tc = res["strategies"]["D"]["tool_changes"]
assert d_tc == 5, f"Expected 5 changes for D, got {d_tc}"

d_tr = res["strategies"]["D"]["travel_mm"]
assert abs(d_tr - 849.8) < 0.2, f"Expected 849.8 travel for D, got {d_tr}"

print("ALL PART6 HARD ANCHORS PASSED!")
