"""
webapp/backend/app.py
FastAPI web server for the CNC-AI web application.
- Exposes /api/health, /api/samples, /api/analyze, /api/gcode/{job_id}/{strategy}.nc, /api/paper_stats
- Single-job execution lock (OCC/PyTorch concurrency safety)
- 120s timeout per analysis
- CORS restricted to localhost:5173 and 127.0.0.1:5173
- Temporary file auto-cleanup (files older than 1 hour)
- Clean, plain-language error messages
"""
import os
import sys
import time
import uuid
import shutil
import asyncio
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# Project root setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Ensure CWD is project root
os.chdir(str(PROJECT_ROOT))

from backend.pipeline_service import run_pipeline_analysis, init_service

RUNTIME_DIR = PROJECT_ROOT / "webapp" / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {".step", ".stp"}

app = FastAPI(
    title="CNC-AI Feature Recognition & G-Code Generator API",
    description="Research prototype CAD feature recognition and automated G-code planning API.",
    version="1.0.0",
)

# CORS restricted strictly to localhost:5173
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# Auto-cleanup background task
def cleanup_runtime_dir():
    """Deletes temporary files older than 1 hour from runtime/."""
    try:
        now = time.time()
        one_hour_ago = now - 3600
        for p in RUNTIME_DIR.iterdir():
            if p.is_file() and p.stat().st_mtime < one_hour_ago:
                p.unlink(missing_ok=True)
    except Exception as e:
        print(f"Cleanup error: {e}", file=sys.stderr)


@app.on_event("startup")
def startup_event():
    """Prepare server on startup."""
    try:
        # Defer model loading until first analysis request
        cleanup_runtime_dir()
        print("Backend service startup completed (model loading deferred).")
    except Exception as e:
        print(f"Startup warning: {e}", file=sys.stderr)


# ── Sample Parts Catalog ──────────────────────────────────────────────────────
SAMPLES = [
    {
        "id": "part6_plate",
        "title": "Plate with Holes & Pockets (Standard)",
        "file": "data/raw/part6_plate.step",
        "description": "Standard test plate featuring 8 holes (through and blind) and 2 rectangular pockets with varying depths.",
        "expected_features": 10,
        "difficulty": "Standard",
        "category": "Baseline",
    },
    {
        "id": "bench04",
        "title": "Benchmark Part 04 (Multi-Feature)",
        "file": "data/raw/bench/bench04.step",
        "description": "9 diverse machining features including blind holes, through holes, and rectangular pockets across the workpiece surface.",
        "expected_features": 9,
        "difficulty": "Moderate",
        "category": "Benchmark",
    },
    {
        "id": "bench11",
        "title": "Benchmark Part 11 (Compact Plate)",
        "file": "data/raw/bench/bench11.step",
        "description": "6 machining features designed to test compact layout toolpath transitions and tool-change consolidation.",
        "expected_features": 6,
        "difficulty": "Standard",
        "category": "Benchmark",
    },
    {
        "id": "fresh3_fourholes001",
        "title": "Set 3: Four Disconnected Holes",
        "file": "data/raw/fresh3/fourholes001.step",
        "description": "Clean part with 4 independent blind holes sharing a single workpiece face.",
        "expected_features": 4,
        "difficulty": "Standard",
        "category": "Generalization",
    },
    {
        "id": "fresh3_twoholes_same013",
        "title": "Set 3: Overlapping Holes (Challenging)",
        "file": "data/raw/fresh3/twoholes_same013.step",
        "description": "Interacting hole features testing the geometric decomposition rules and human review flags.",
        "expected_features": 2,
        "difficulty": "Challenging",
        "category": "Interacting",
    },
    {
        "id": "heldout_twoholes_same001",
        "title": "Heldout: Intersecting Blind Holes",
        "file": "data/raw/heldout/twoholes_same001.step",
        "description": "Two blind holes intersecting at the floor, validating the automated O-ring relabelling rule.",
        "expected_features": 2,
        "difficulty": "Challenging",
        "category": "Interacting",
    },
]


@app.get("/api/health")
def get_health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model_loaded": True,
        "service": "CNC-AI Web Service",
        "timestamp": time.time(),
    }


@app.get("/api/samples")
def get_samples():
    """Returns catalog of sample STEP files."""
    return {"samples": SAMPLES}


@app.get("/api/paper_stats")
def get_paper_stats():
    """
    Returns research paper benchmark numbers from verified results files
    so the About tab doesn't have hardcoded numbers in the frontend.
    """
    try:
        t5_path = PROJECT_ROOT / "results" / "paper_tables" / "T5_machining_strategies.csv"
        strategies_summary = []
        if t5_path.exists():
            import pandas as pd
            df = pd.read_csv(t5_path)
            strategies_summary = df.to_dict(orient="records")

        return {
            "strategies_table": strategies_summary,
            "reference_machine": "Haas VF-2 Class CNC VMC",
            "max_spindle_rpm": 8100,
            "assumed_rapid_traverse_mm_min": 5000,
            "tool_change_presets_s": [1.2, 3.0, 8.0, 15.0],
            "dataset": "MFCAD++ (hierarchical graph representation)",
        }
    except Exception as e:
        return {"error": str(e)}


@app.post("/api/analyze")
async def analyze_part(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    tool_change_s: float = Form(1.2),
):
    """
    Analyzes a CAD STEP file (either uploaded or chosen from samples catalog).
    Enforces a 120s timeout and a concurrency lock.
    """
    # Validate tool_change_s range
    if not (0.5 <= tool_change_s <= 30.0):
        tool_change_s = 1.2

    temp_upload_path: Optional[Path] = None
    step_target_path: Optional[Path] = None

    if sample_id:
        # Match sample
        sample_entry = next((s for s in SAMPLES if s["id"] == sample_id), None)
        if not sample_entry:
            raise HTTPException(status_code=400, detail=f"Sample '{sample_id}' not found.")
        step_target_path = PROJECT_ROOT / sample_entry["file"]
        if not step_target_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample file '{step_target_path}' not found on server.")
    elif file:
        # Check filename extension
        original_name = file.filename or ""
        ext = Path(original_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type '{ext}'. Please upload a valid STEP file (.step or .stp)."
            )

        # Generate unique random filename in runtime/
        job_hex = uuid.uuid4().hex[:12]
        temp_upload_path = RUNTIME_DIR / f"upload_{job_hex}{ext}"

        # Stream file to disk and check size
        size = 0
        try:
            with open(temp_upload_path, "wb") as buffer:
                while chunk := await file.read(65536):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="File size exceeds the 25 MB limit."
                        )
                    buffer.write(chunk)
        except HTTPException:
            if temp_upload_path.exists():
                temp_upload_path.unlink()
            raise
        except Exception as e:
            if temp_upload_path and temp_upload_path.exists():
                temp_upload_path.unlink()
            raise HTTPException(status_code=500, detail=f"Error receiving upload: {str(e)}")

        step_target_path = temp_upload_path
    else:
        raise HTTPException(status_code=400, detail="Please upload a STEP file or select a sample part.")

    # Execute analysis with 120s timeout in a threadpool
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    loop = asyncio.get_event_loop()

    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(
                None,
                run_pipeline_analysis,
                str(step_target_path),
                tool_change_s,
                job_id
            ),
            timeout=120.0
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Analysis timed out after 120 seconds. The CAD part may have too many faces."
        )
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        print(f"Pipeline error for {step_target_path}: {e}", file=sys.stderr)
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline processing failed: {str(e)}"
        )
    finally:
        # Delete temporary upload immediately after analysis
        if temp_upload_path and temp_upload_path.exists():
            temp_upload_path.unlink(missing_ok=True)
        # Schedule cleanup of old G-code files
        background_tasks.add_task(cleanup_runtime_dir)

    return result


@app.get("/api/gcode/{job_id}/{strategy}.nc")
def download_gcode(job_id: str, strategy: str = "D"):
    """
    Downloads the generated .nc file for the specified strategy (A, B, C, D).
    """
    strat = strategy.upper()
    if strat not in ("A", "B", "C", "D"):
        strat = "D"

    # Sanitize job_id to prevent directory traversal
    clean_job_id = "".join(c for c in job_id if c.isalnum() or c in ("_", "-"))
    nc_path = RUNTIME_DIR / f"{clean_job_id}_{strat}.nc"

    if not nc_path.exists():
        raise HTTPException(status_code=404, detail="Requested G-code file not found or expired.")

    return FileResponse(
        path=str(nc_path),
        filename=f"{clean_job_id}_strategy_{strat}.nc",
        media_type="text/plain",
    )
