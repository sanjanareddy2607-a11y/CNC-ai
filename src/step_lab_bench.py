# src/step_lab_bench.py
"""STEP generalisation benchmark runner (research feature 1, CLI).

Runs the geometry lab (and optionally the full recognition pipeline) over a set of
STEP files and writes a reproducible CSV + JSON record per file.

Examples (from the project root, with the cnc_web environment):

    python src/step_lab_bench.py --dirs data/raw data/raw/bench ext_step
    python src/step_lab_bench.py --dirs data/raw ext_step --analyze \
        --out results/step_lab
"""
import argparse
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "src"))
os.chdir(str(ROOT))

from backend.step_lab import run_benchmark  # noqa: E402


def collect(dirs):
    files = []
    for d in dirs:
        files.extend(sorted(glob.glob(os.path.join(d, "**", "*.st*p"), recursive=True)))
    return [f for f in files if not f.endswith(".json")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["data/raw", "ext_step"],
                    help="directories scanned recursively for .step/.stp files")
    ap.add_argument("--out", default="results/step_lab", help="output directory")
    ap.add_argument("--analyze", action="store_true",
                    help="also run the full recognition pipeline on each file")
    ap.add_argument("--limit", type=int, default=0, help="max files (0 = all)")
    a = ap.parse_args()

    files = collect(a.dirs)
    if a.limit:
        files = files[:a.limit]
    if not files:
        print("No STEP files found in:", a.dirs)
        return

    analyze_fn = None
    if a.analyze:
        from backend.pipeline_service import run_pipeline_analysis

        def analyze_fn(path):
            return run_pipeline_analysis(path, 1.2, None)

    print(f"Benchmarking {len(files)} file(s); full analysis = {a.analyze}")
    result = run_benchmark(files, a.out, analyze_fn=analyze_fn,
                          source="local+external")

    print(f"\nparsed OK        : {result['parsed_ok']}/{result['file_count']}")
    print(f"analyzed OK      : {result['analyzed_ok']}/{result['file_count']}")
    print(f"records          : {result['json']}")
    print(f"csv              : {result['csv']}")

    print(f"\n{'file':38s} {'schema':10s} {'unit':6s} {'faces':>6s} {'feats':>6s} "
          f"{'gt':>4s} {'verdict':18s} stage")
    for r in result["records"]:
        print(f"{Path(r['file']).name[:38]:38s} {str(r.get('schema'))[:10]:10s} "
              f"{str(r.get('unit'))[:6]:6s} {str(r.get('face_count')):>6s} "
              f"{str(r.get('detected_features')):>6s} "
              f"{str(r.get('ground_truth_features')):>4s} "
              f"{str(r.get('verdict'))[:18]:18s} {r.get('failure_stage') or '-'}")

    if a.analyze:
        with_gt = [r for r in result["records"] if r.get("ground_truth_features")]
        if with_gt:
            exact = sum(1 for r in with_gt if r.get("feature_match"))
            print(f"\nfeature-count match vs ground truth: {exact}/{len(with_gt)}")


if __name__ == "__main__":
    main()
