"""
webapp/backend/app.py
FastAPI web server for the CNC-AI web application.
- Exposes /api/health, /api/samples, /api/analyze, /api/gcode/{job_id}/{strategy}.nc,
  /api/paper_stats, /api/step-lab, /api/feedback
- Single-job execution lock (OCC/PyTorch concurrency safety)
- 120s timeout per analysis
- CORS restricted to localhost:5173 and 127.0.0.1:5173
- Temporary file auto-cleanup (files older than 1 hour)
- Clean, plain-language error messages that name the failing stage
"""
import os
import sys
import time
import json
import uuid
import hashlib
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# Project root setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
WEBAPP_DIR = PROJECT_ROOT / "webapp"

for p in (str(SRC_DIR), str(WEBAPP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Ensure CWD is project root
os.chdir(str(PROJECT_ROOT))

from backend.pipeline_service import (run_pipeline_analysis, init_service,  # noqa: E402
                                      apply_approval, approval_log)
from backend.step_lab import inspect_step  # noqa: E402
from backend import pipeline_service  # noqa: E402
from backend import approval_gate  # noqa: E402

RUNTIME_DIR = PROJECT_ROOT / "webapp" / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
FEEDBACK_DIR = PROJECT_ROOT / "results" / "feedback"
FEEDBACK_FILE = FEEDBACK_DIR / "corrections.jsonl"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {".step", ".stp"}

app = FastAPI(
    title="CNC-AI Feature Recognition & G-Code Generator API",
    description="Research prototype CAD feature recognition and automated G-code planning API.",
    version="1.1.0",
)

# CORS restricted strictly to the Vite dev server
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
    """Prepare server on startup.

    The GNN checkpoint and the mined signature table are loaded here rather than on
    the first request: /api/health can then report model_loaded truthfully, and the
    first analysis is not several seconds slower than the rest.
    """
    try:
        cleanup_runtime_dir()
        init_service()
        print("Backend service startup completed (model loaded).")
    except Exception as e:
        print(f"Startup warning: model not loaded: {e}", file=sys.stderr)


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
        "title": "Set 3: Four-Hole Chain + Isolated Holes",
        "file": "data/raw/fresh3/fourholes001.step",
        "description": ("A chain of four overlapping blind holes (6-12 mm, adjacent walls cut "
                        "by their neighbours) plus one isolated blind hole and two through "
                        "holes: 7 modelled features."),
        "expected_features": 7,
        "expected_note": ("The chain is the hard part: an interior hole's wall arrives as two "
                          "cylindrical faces, a composition absent from the training "
                          "signatures, so those groups are reported but withheld from the "
                          "executable program pending review. The feature count is not "
                          "inflated: every modelled feature maps to exactly one reported "
                          "group (measured on all 20 parts of this category)."),
        "difficulty": "Challenging",
        "category": "Interacting",
    },
    {
        "id": "fresh3_twoholes_same013",
        "title": "Set 3: Overlapping Holes (Challenging)",
        "file": "data/raw/fresh3/twoholes_same013.step",
        "description": "Interacting hole features testing the geometric decomposition rules and human review flags.",
        "expected_features": 2,
        "expected_note": ("Two modelled holes. The pipeline can report more face groups here: "
                          "the two cavities share a floor, and the model may label one hole's "
                          "wall and floor as different classes, which splits the group. "
                          "Extra groups are reported and excluded, never merged silently."),
        "difficulty": "Challenging",
        "category": "Interacting",
    },
    {
        "id": "heldout_twoholes_same001",
        "title": "Heldout: Intersecting Blind Holes",
        "file": "data/raw/heldout/twoholes_same001.step",
        "description": "Two blind holes intersecting at the floor, validating the automated O-ring relabelling rule.",
        "expected_features": 2,
        "expected_note": ("Two modelled holes per pair, and the shared floor is split into one feature "
                          "per hole axis, so four groups are expected for the two pairs in this file."),
        "difficulty": "Challenging",
        "category": "Interacting",
    },
]


@app.get("/api/health")
def get_health():
    """Health check endpoint. model_loaded reflects the real cached model."""
    return {
        "status": "ok",
        "model_loaded": pipeline_service._MODEL is not None,
        "service": "CNC-AI Web Service",
        "version": app.version,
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


async def _persist_upload(file: UploadFile) -> Path:
    """Validates and streams an upload to runtime/. Returns the saved path."""
    original_name = file.filename or ""
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{ext or '(none)'}'. Please upload a valid STEP "
                   "file (.step or .stp).",
        )

    job_hex = uuid.uuid4().hex[:12]
    temp_upload_path = RUNTIME_DIR / f"upload_{job_hex}{ext}"
    size = 0
    try:
        with open(temp_upload_path, "wb") as buffer:
            while chunk := await file.read(65536):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="File size exceeds the 25 MB limit.",
                    )
                buffer.write(chunk)
    except HTTPException:
        temp_upload_path.unlink(missing_ok=True)
        raise
    except Exception as e:
        temp_upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Error receiving upload: {e}")
    if size == 0:
        temp_upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded file is empty (0 bytes).")
    return temp_upload_path


def _resolve_target(file: Optional[UploadFile], sample_id: Optional[str]) -> Path:
    """Shared target resolution for /analyze and /step-lab."""
    if sample_id:
        sample_entry = next((s for s in SAMPLES if s["id"] == sample_id), None)
        if not sample_entry:
            raise HTTPException(status_code=400, detail=f"Sample '{sample_id}' not found.")
        path = PROJECT_ROOT / sample_entry["file"]
        if not path.exists():
            raise HTTPException(
                status_code=404, detail=f"Sample file '{path}' not found on server.")
        return path
    raise HTTPException(status_code=400,
                        detail="Please upload a STEP file or select a sample part.")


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
    if sample_id:
        step_target_path = _resolve_target(file, sample_id)
    elif file:
        temp_upload_path = await _persist_upload(file)
        step_target_path = temp_upload_path
    else:
        raise HTTPException(status_code=400,
                            detail="Please upload a STEP file or select a sample part.")

    import asyncio

    job_id = f"job_{uuid.uuid4().hex[:12]}"
    loop = asyncio.get_event_loop()

    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(
                None,
                run_pipeline_analysis,
                str(step_target_path),
                tool_change_s,
                job_id,
            ),
            timeout=120.0,
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Analysis timed out after 120 seconds. The CAD part may have too "
                   "many faces. Try a simpler part or a smaller assembly.",
        )
    except ValueError as ve:
        # Includes StepFileError -> invalid / unreadable STEP input.
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        print(f"Pipeline error for {step_target_path}: {e}", file=sys.stderr)
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline processing failed after the geometry stage: "
                   f"{type(e).__name__}: {e}",
        )
    finally:
        if temp_upload_path and temp_upload_path.exists():
            temp_upload_path.unlink(missing_ok=True)
        background_tasks.add_task(cleanup_runtime_dir)

    # The service already sets these; only keep the download link when a program exists.
    result["gcode"]["job_id"] = job_id
    if result["gcode"].get("available"):
        result["gcode"]["download_url"] = f"/api/gcode/{job_id}/D.nc"
    else:
        result["gcode"]["download_url"] = ""
    return result


@app.post("/api/step-lab")
async def step_lab(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
):
    """Geometry-only STEP diagnostics: schema, units, solids, topology, warnings.

    Answers "can this file be processed, and if not, at which stage", independently
    of the machine-learning pipeline.
    """
    temp_upload_path: Optional[Path] = None
    if sample_id:
        target = _resolve_target(file, sample_id)
    elif file:
        temp_upload_path = await _persist_upload(file)
        target = temp_upload_path
    else:
        raise HTTPException(status_code=400,
                            detail="Please upload a STEP file or select a sample part.")

    try:
        report = inspect_step(str(target))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Diagnostics failed: {e}")
    finally:
        if temp_upload_path and temp_upload_path.exists():
            temp_upload_path.unlink(missing_ok=True)
        background_tasks.add_task(cleanup_runtime_dir)
    return report


# ── Machining approval (safety gate, Priority 1) ─────────────────────────
class ApprovalRequest(BaseModel):
    job_id: str
    feature_ids: List[int]
    decision: str = Field(description="'approve' or 'reject'")
    reviewer: str = "expert"
    note: Optional[str] = None


@app.post("/api/approve")
def approve_operations(req: ApprovalRequest):
    """Records an expert decision and returns the rebuilt analysis payload.

    Approving is only possible for a feature that already produced a geometrically
    valid operation. A feature excluded by the planner (unsupported setup, wrong
    tool, zero measured depth) is refused with 422: an expert sign-off cannot
    create an executable operation where no valid toolpath exists.
    """
    try:
        return apply_approval(req.job_id, req.feature_ids, req.decision,
                              reviewer=req.reviewer, note=req.note)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail="That analysis is no longer cached on the server. Re-run the part, "
                   "then approve the feature. Approvals already recorded are kept.",
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Approval failed: {e}")


@app.get("/api/approvals")
def get_approvals(job_id: Optional[str] = None):
    """Approval/rejection records (append-only log) for one job or the whole log."""
    return approval_log(job_id)


@app.get("/api/proposed/{job_id}/{strategy}.nc")
def download_proposed_gcode(job_id: str, strategy: str = "D"):
    """The PROPOSED (unapproved) program, for expert review only."""
    strat = strategy.upper()
    if strat not in ("A", "B", "C", "D"):
        strat = "D"
    clean_job_id = "".join(c for c in job_id if c.isalnum() or c in ("_", "-"))
    path = RUNTIME_DIR / f"{clean_job_id}_{strat}_proposed.nc"
    if not path.exists():
        raise HTTPException(status_code=404,
                            detail="No proposed program exists for this job/strategy.")
    return FileResponse(path=str(path),
                        filename=f"{clean_job_id}_strategy_{strat}_PROPOSED.nc",
                        media_type="text/plain")


# ── Human-in-the-loop feedback (research feature 2) ─────────────────────────
class FeedbackItem(BaseModel):
    job_id: Optional[str] = None
    part_key: Optional[str] = None
    feature_id: int
    predicted_class: int
    corrected_class: int
    predicted_name: Optional[str] = None
    corrected_name: Optional[str] = None
    confidence: Optional[float] = None
    geometry: Dict[str, Any] = Field(default_factory=dict)
    note: Optional[str] = None
    reviewer: Optional[str] = None


def _model_version() -> str:
    ckpt = PROJECT_ROOT / "results" / "best_gnn.pt"
    if not ckpt.exists():
        return "missing"
    h = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:16]
    return f"best_gnn.pt@sha256:{h}"


@app.post("/api/feedback")
def submit_feedback(item: FeedbackItem):
    """Stores an expert correction. Corrections are recorded as UNVERIFIED and are
    never used to retrain the live model automatically.

    Duplicate handling: an identical correction (same part fingerprint, feature id,
    predicted class, corrected class and model checksum) is not appended twice; the
    existing record is returned and the response says so.
    """
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_version": _model_version(),
        "review_status": "unverified",
        "used_for_training": False,
        **item.model_dump(),
    }
    if FEEDBACK_FILE.exists():
        with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    prev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (prev.get("feature_id") == record["feature_id"]
                        and prev.get("corrected_class") == record["corrected_class"]
                        and prev.get("predicted_class") == record["predicted_class"]
                        and prev.get("model_version") == record["model_version"]
                        and (prev.get("part_key") or None) == (record.get("part_key") or None)):
                    return {"stored": False, "duplicate": True, "record": prev,
                            "note": ("This identical correction is already recorded; it was "
                                     "not stored twice. Duplicate corrections would bias the "
                                     "training set toward one part.")}
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return {"stored": True, "duplicate": False, "record": record,
            "note": "Correction stored as unverified. It enters training only through "
                    "the explicit retraining workflow (src/feedback_retrain.py)."}


@app.get("/api/feedback")
def feedback_summary():
    """Aggregate statistics over stored corrections (no raw geometry returned)."""
    if not FEEDBACK_FILE.exists():
        return {"count": 0, "by_transition": {}, "model_versions": [],
                "note": "No corrections recorded yet."}
    rows = []
    with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    by_transition: Dict[str, int] = {}
    for r in rows:
        k = f"{r.get('predicted_name')} -> {r.get('corrected_name')}"
        by_transition[k] = by_transition.get(k, 0) + 1
    return {
        "count": len(rows),
        "by_transition": by_transition,
        "model_versions": sorted({r.get("model_version", "?") for r in rows}),
        "by_feature": {str(k): v for k, v in
                       ((fid, sum(1 for r in rows if r.get("feature_id") == fid))
                        for fid in {r.get("feature_id") for r in rows})},
        "parts_without_fingerprint": sum(1 for r in rows if not r.get("part_key")),
        "current_model": _model_version(),
        "stale_for_current_model": sum(1 for r in rows
                                       if r.get("model_version") != _model_version()),
        "note": ("Corrections are unverified until an expert reviews them; the live model "
                 "is never retrained automatically. Records without a part_key (stored "
                 "before part fingerprints were added) can only be matched to a part by "
                 "job id or bounding box, which is weaker than a content hash."),
    }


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
        raise HTTPException(status_code=404,
                            detail="Requested G-code file not found or expired.")

    return FileResponse(
        path=str(nc_path),
        filename=f"{clean_job_id}_strategy_{strat}.nc",
        media_type="text/plain",
    )
