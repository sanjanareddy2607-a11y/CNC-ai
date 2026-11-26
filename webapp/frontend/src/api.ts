import type {
  AnalysisResponse,
  SamplePart,
  PaperStats,
  StepLabReport,
  FeedbackSummary,
} from "./types";

// The backend binds 127.0.0.1:8000 (run_backend.py). Using "localhost" makes the
// browser try ::1 first on Windows, which is not listening - that produced
// flaky ERR_ALPN_NEGOTIATION_FAILED / connection failures in the console.
export const API_BASE_URL = "http://127.0.0.1:8000";

export async function fetchHealth(): Promise<{ status: string; model_loaded: boolean }> {
  const resp = await fetch(`${API_BASE_URL}/api/health`);
  if (!resp.ok) {
    throw new Error(`Health check failed: ${resp.statusText}`);
  }
  return resp.json();
}

export async function fetchSamples(): Promise<SamplePart[]> {
  const resp = await fetch(`${API_BASE_URL}/api/samples`);
  if (!resp.ok) {
    throw new Error(`Failed to load samples: ${resp.statusText}`);
  }
  const data = await resp.json();
  return data.samples || [];
}

export async function fetchPaperStats(): Promise<PaperStats> {
  const resp = await fetch(`${API_BASE_URL}/api/paper_stats`);
  if (!resp.ok) {
    throw new Error(`Failed to load paper stats: ${resp.statusText}`);
  }
  return resp.json();
}

async function errorDetail(resp: Response, fallback: string): Promise<string> {
  let detail = fallback;
  try {
    const body = await resp.json();
    if (body && typeof body.detail === "string") {
      detail = body.detail;
    } else if (body && Array.isArray(body.detail)) {
      detail = body.detail.map((d: any) => d.msg || JSON.stringify(d)).join("; ");
    }
  } catch {
    // keep the fallback when the body is not JSON
  }
  return detail;
}

function connectionHint(err: unknown): string {
  if (err instanceof TypeError) {
    return (
      `Cannot reach the analysis backend at ${API_BASE_URL}. ` +
      "Start it with:  python run_backend.py   (from the project root)."
    );
  }
  return err instanceof Error ? err.message : String(err);
}

export async function analyzeCAD(
  file?: File,
  sampleId?: string,
  toolChangeS: number = 1.2
): Promise<AnalysisResponse> {
  const formData = new FormData();
  if (file) {
    formData.append("file", file);
  }
  if (sampleId) {
    formData.append("sample_id", sampleId);
  }
  formData.append("tool_change_s", toolChangeS.toString());

  let resp: Response;
  try {
    resp = await fetch(`${API_BASE_URL}/api/analyze`, {
      method: "POST",
      body: formData,
    });
  } catch (err) {
    throw new Error(connectionHint(err));
  }

  if (!resp.ok) {
    throw new Error(await errorDetail(resp, `Server returned status ${resp.status}`));
  }

  return resp.json();
}

export async function fetchStepLab(
  file?: File,
  sampleId?: string
): Promise<StepLabReport> {
  const formData = new FormData();
  if (file) formData.append("file", file);
  if (sampleId) formData.append("sample_id", sampleId);

  let resp: Response;
  try {
    resp = await fetch(`${API_BASE_URL}/api/step-lab`, {
      method: "POST",
      body: formData,
    });
  } catch (err) {
    throw new Error(connectionHint(err));
  }
  if (!resp.ok) {
    throw new Error(await errorDetail(resp, `Diagnostics failed (${resp.status})`));
  }
  return resp.json();
}

export interface FeedbackPayload {
  job_id?: string;
  part_key?: string;
  feature_id: number;
  predicted_class: number;
  corrected_class: number;
  predicted_name?: string;
  corrected_name?: string;
  confidence?: number;
  geometry?: Record<string, any>;
  note?: string;
  reviewer?: string;
}

export async function submitFeedback(payload: FeedbackPayload) {
  const resp = await fetch(`${API_BASE_URL}/api/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(await errorDetail(resp, `Feedback rejected (${resp.status})`));
  }
  return resp.json();
}

export async function approveFeature(
  jobId: string,
  featureIds: number[],
  decision: "approve" | "reject",
  note?: string,
  reviewer: string = "browser-expert"
): Promise<AnalysisResponse> {
  let resp: Response;
  try {
    resp = await fetch(`${API_BASE_URL}/api/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: jobId, feature_ids: featureIds, decision, note, reviewer }),
    });
  } catch (err) {
    throw new Error(connectionHint(err));
  }
  if (!resp.ok) {
    throw new Error(await errorDetail(resp, `Approval rejected (${resp.status})`));
  }
  return resp.json();
}

export async function fetchFeedbackSummary(): Promise<FeedbackSummary> {
  const resp = await fetch(`${API_BASE_URL}/api/feedback`);
  if (!resp.ok) {
    throw new Error(`Failed to load feedback summary: ${resp.statusText}`);
  }
  return resp.json();
}

export function getGcodeDownloadUrl(jobId: string, strategy: string = "D"): string {
  return `${API_BASE_URL}/api/gcode/${jobId}/${strategy}.nc`;
}

export function getProposedGcodeUrl(jobId: string, strategy: string = "D"): string {
  return `${API_BASE_URL}/api/proposed/${jobId}/${strategy}.nc`;
}
