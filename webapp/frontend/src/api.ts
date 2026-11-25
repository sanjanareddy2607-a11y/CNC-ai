import type { AnalysisResponse, SamplePart, PaperStats } from "./types";

// Base URL in one single config constant as requested
export const API_BASE_URL = "http://localhost:8000";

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

  const resp = await fetch(`${API_BASE_URL}/api/analyze`, {
    method: "POST",
    body: formData,
  });

  if (!resp.ok) {
    let errDetail = `Server returned status ${resp.status}`;
    try {
      const errJson = await resp.json();
      if (errJson.detail) {
        errDetail = errJson.detail;
      }
    } catch {
      // ignore JSON parse error
    }
    throw new Error(errDetail);
  }

  return resp.json();
}

export function getGcodeDownloadUrl(jobId: string, strategy: string = "D"): string {
  return `${API_BASE_URL}/api/gcode/${jobId}/${strategy}.nc`;
}
