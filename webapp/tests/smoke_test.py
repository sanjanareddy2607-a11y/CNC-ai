"""
webapp/tests/smoke_test.py
End-to-end integration and smoke test for the CNC-AI web application:
1. Starts the FastAPI server via uvicorn subprocess on port 8008
2. Tests GET /api/health
3. Tests GET /api/samples
4. Tests GET /api/paper_stats
5. Tests POST /api/analyze with sample_id="part6_plate" (validates schema & hard anchors)
6. Tests GET /api/gcode/{job_id}/D.nc (validates G-code download)
7. Tests POST /api/analyze with an invalid file (verifies 400 error handling)
8. Safely terminates the uvicorn server
Uses only standard library (urllib.request, json, subprocess) - no extra dependencies.
"""
import os
import sys
import time
import json
import socket
import urllib.request
import urllib.parse
import urllib.error
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

PYTHON_EXE = r"C:\Users\sanja\anaconda3\envs\cnc_web\python.exe"
TEST_PORT = 8008
BASE_URL = f"http://127.0.0.1:{TEST_PORT}"


def wait_for_server(timeout=25.0):
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection(("127.0.0.1", TEST_PORT), timeout=1.0):
                return True
        except (ConnectionRefusedError, socket.timeout, OSError):
            time.sleep(0.5)
    return False


def http_get(path: str) -> dict:
    url = f"{BASE_URL}{path}"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200, f"GET {path} returned status {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def http_get_raw(path: str) -> str:
    url = f"{BASE_URL}{path}"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200, f"GET {path} returned status {resp.status}"
        return resp.read().decode("utf-8")


def http_post_multipart(path: str, fields: dict, files: dict = None) -> tuple:
    url = f"{BASE_URL}{path}"
    boundary = "----WebKitFormBoundary" + os.urandom(16).hex()
    body = bytearray()

    for k, v in fields.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        body.extend(f"{v}\r\n".encode("utf-8"))

    if files:
        for k, (fname, fcontent, ftype) in files.items():
            body.extend(f"--{boundary}\r\n".encode("utf-8"))
            body.extend(f'Content-Disposition: form-data; name="{k}"; filename="{fname}"\r\n'.encode("utf-8"))
            body.extend(f"Content-Type: {ftype}\r\n\r\n".encode("utf-8"))
            body.extend(fcontent)
            body.extend(b"\r\n")

    body.extend(f"--{boundary}--\r\n".encode("utf-8"))

    req = urllib.request.Request(
        url,
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def run_tests():
    print(f"Connecting to test server at {BASE_URL}...")

    # 1. Test /api/health
    print("Testing GET /api/health...")
    h = http_get("/api/health")
    assert h["status"] == "ok"
    assert h["model_loaded"] is True
    print("[OK] /api/health passed")

    # 2. Test /api/samples
    print("Testing GET /api/samples...")
    samples_data = http_get("/api/samples")
    assert "samples" in samples_data
    assert len(samples_data["samples"]) >= 4
    sample_ids = [s["id"] for s in samples_data["samples"]]
    assert "part6_plate" in sample_ids
    print(f"[OK] /api/samples passed ({len(samples_data['samples'])} samples cataloged)")

    # 3. Test /api/paper_stats
    print("Testing GET /api/paper_stats...")
    stats = http_get("/api/paper_stats")
    assert "reference_machine" in stats
    assert stats["max_spindle_rpm"] == 8100
    print("[OK] /api/paper_stats passed")

    # 4. Test POST /api/analyze with sample_id="part6_plate"
    print("Testing POST /api/analyze (sample_id='part6_plate')...")
    status, res = http_post_multipart("/api/analyze", {"sample_id": "part6_plate", "tool_change_s": "1.2"})
    assert status == 200, f"Analyze failed with status {status}: {res}"

    # Verify Hard Anchors
    assert len(res["features"]) == 10, f"Expected 10 features, got {len(res['features'])}"
    strat_a = res["strategies"]["A"]
    strat_d = res["strategies"]["D"]
    assert strat_a["tool_changes"] == 18, f"Expected 18 for A, got {strat_a['tool_changes']}"
    assert abs(strat_a["travel_mm"] - 444.9) < 0.2, f"Expected 444.9 travel for A, got {strat_a['travel_mm']}"
    assert strat_d["tool_changes"] == 5, f"Expected 5 for D, got {strat_d['tool_changes']}"
    assert abs(strat_d["travel_mm"] - 849.8) < 0.2, f"Expected 849.8 travel for D, got {strat_d['travel_mm']}"
    print("[OK] /api/analyze passed hard anchors for part6_plate!")

    # 5. Test GET /api/gcode/{job_id}/D.nc
    job_id = res["gcode"]["job_id"]
    dl_url = f"/api/gcode/{job_id}/D.nc"
    print(f"Testing GET {dl_url}...")
    gcode_text = http_get_raw(dl_url)
    assert len(gcode_text) > 500
    assert "G21" in gcode_text
    assert "M30" in gcode_text
    print(f"[OK] G-code download passed ({len(gcode_text.splitlines())} lines)")

    # 6. Test Bad Upload (.txt file rejected)
    print("Testing POST /api/analyze with invalid file extension (.txt)...")
    bad_status, bad_res = http_post_multipart(
        "/api/analyze",
        {},
        {"file": ("test_part.txt", b"This is invalid text CAD data", "text/plain")}
    )
    assert bad_status == 400, f"Expected 400, got {bad_status}"
    assert "Invalid file type" in str(bad_res)
    print("[OK] Invalid file validation passed with HTTP 400")


def main():
    print("\n==========================================")
    print("STARTING SERVER AND RUNNING SMOKE TEST")
    print("==========================================")

    # Start uvicorn server in background
    cmd = [
        PYTHON_EXE, "-m", "uvicorn",
        "backend.app:app",
        "--host", "127.0.0.1",
        "--port", str(TEST_PORT),
        "--log-level", "warning"
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "webapp") + os.pathsep + str(ROOT / "src")

    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
    try:
        ready = wait_for_server(timeout=25.0)
        if not ready:
            raise RuntimeError("FastAPI server failed to start within 25 seconds.")
        print("Server is up and listening on port", TEST_PORT)

        run_tests()

        print("\n==========================================")
        print("ALL API SMOKE TESTS PASSED PERFECTLY!")
        print("==========================================")
    finally:
        print("Shutting down test server...")
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("Server stopped.")


if __name__ == "__main__":
    main()
