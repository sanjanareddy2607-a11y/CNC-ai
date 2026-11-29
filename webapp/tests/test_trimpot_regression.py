"""
webapp/tests/test_trimpot_regression.py

Phase 6 acceptance & regression test for the 180-feature Trimpot_3296W.STEP
upload case via the actual FastAPI /api/analyze multipart upload workflow.
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

PYTHON_EXE = sys.executable
TEST_PORT = 8009
BASE_URL = f"http://127.0.0.1:{TEST_PORT}"
TRIMPOT_PATH = Path(r"c:\Users\sanja\Downloads\Trimpot_3296W.STEP")


def wait_for_server(timeout=30.0):
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection(("127.0.0.1", TEST_PORT), timeout=1.0):
                return True
        except (ConnectionRefusedError, socket.timeout, OSError):
            time.sleep(0.5)
    return False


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
        url, data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def main():
    if not TRIMPOT_PATH.exists():
        print(f"SKIP: {TRIMPOT_PATH} not found on disk")
        return

    proc = subprocess.Popen(
        [PYTHON_EXE, "-m", "uvicorn", "webapp.backend.app:app", "--host", "127.0.0.1", "--port", str(TEST_PORT)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert wait_for_server(), "uvicorn test server failed to start"
        # 1. Upload Trimpot_3296W.STEP via /api/analyze (exact frontend upload path)
        raw = TRIMPOT_PATH.read_bytes()
        st, res = http_post_multipart("/api/analyze", {"tool_change_s": "1.2"},
                                      {"file": ("Trimpot_3296W.STEP", raw, "application/octet-stream")})
        assert st == 200, f"expected 200, got {st}"
        s = res["summary"]
        acc = s["accounting"]
        print(f"Trimpot API result: found={s['found']} machined={s['machined']} skipped={s['skipped']} "
              f"proposed_ops={s['proposed_operations']} invariants_ok={acc['reconciliation']['invariants_ok']}")
        assert s["found"] == 180, f"expected 180 features, got {s['found']}"
        assert s["machined"] == 0 and s["proposed_operations"] == 0
        assert acc["reconciliation"]["invariants_ok"] is True
        assert res["verification"]["status"] == "empty"
        warnings = res["part"]["diagnostics"]["warnings"]
        assert any("tiny planar facets" in w for w in warnings), f"missing faceted warning in {warnings}"
        print("PASS  Trimpot_3296W.STEP /api/analyze acceptance check")

        # 2. Verify normal CNC part upload via /api/analyze still succeeds
        p6 = (ROOT / "data/raw/part6_plate.step").read_bytes()
        st2, res2 = http_post_multipart("/api/analyze", {"tool_change_s": "1.2"},
                                        {"file": ("part6_plate.step", p6, "application/octet-stream")})
        assert st2 == 200
        assert res2["summary"]["machined"] == 10
        assert res2["verification"]["status"] == "pass"
        print("PASS  part6_plate.step /api/analyze acceptance check")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
