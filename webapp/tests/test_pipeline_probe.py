"""End-to-end probe of the analysis payload for one or more STEP files.

Prints, per file: feature counts, approval states, confidence distribution,
exclusion categories, strategy availability, toolpath segment counts and the
twin verdict. Used to compare behaviour before/after a fix on the same inputs.

    python webapp/tests/test_pipeline_probe.py data/raw/part6_plate.step [more.step ...]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "webapp") not in sys.path:
    sys.path.insert(0, str(ROOT / "webapp"))

from backend.pipeline_service import run_pipeline_analysis  # noqa: E402


def probe(path: str) -> dict:
    r = run_pipeline_analysis(str(ROOT / path))
    feats = r["features"]
    conf = [f["confidence"] for f in feats]
    out = {
        "file": path,
        "faces": r["part"]["face_count"],
        "features": len(feats),
        "confidence": {
            "min": round(min(conf), 4) if conf else None,
            "max": round(max(conf), 4) if conf else None,
            "below_0.60": sum(1 for c in conf if c < 0.60),
            "exactly_zero": sum(1 for c in conf if c == 0.0),
        },
        "approval": r["summary"]["approval"],
        "machinability": r["summary"]["by_category"],
        "strategies": {k: bool(v.get("available")) for k, v in r["strategies"].items()},
        "strategy_D": {k: r["strategies"]["D"].get(k)
                       for k in ("tool_changes", "travel_mm", "est_minutes")},
        "gcode_available": bool(r["gcode"].get("available")),
        "toolpath": {"cuts": len(r["toolpath"]["cuts"]), "rapids": len(r["toolpath"]["rapids"])},
        "toolpath_proposed": ({"cuts": len(r.get("toolpath_proposed", {}).get("cuts", []))}
                              if r.get("toolpath_proposed") else None),
        "toolpath_source": r.get("toolpath_source"),
        "verification": r["verification"].get("status"),
        "exclusions": sorted({(f.get("machinability") or {}).get("category") for f in feats
                              if f.get("machinability")}),
        "review_flags_head": [f["review_flags"] for f in feats[:3]],
    }
    return out


if __name__ == "__main__":
    paths = sys.argv[1:] or ["data/raw/part6_plate.step"]
    rows = []
    for p in paths:
        try:
            rows.append(probe(p))
        except Exception as e:  # noqa: BLE001
            rows.append({"file": p, "error": f"{type(e).__name__}: {e}"})
    print(json.dumps(rows, indent=2, default=str))
