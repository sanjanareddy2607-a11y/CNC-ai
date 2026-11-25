export interface StockSize {
  x: number;
  y: number;
  z: number;
}

export interface BoundingBox {
  xmin: number;
  ymin: number;
  zmin: number;
  xmax: number;
  ymax: number;
  zmax: number;
}

export interface PartInfo {
  file_name: string;
  face_count: number;
  feature_count: number;
  stock_size: StockSize;
  bbox: BoundingBox;
  elapsed_s: number;
}

export interface SummaryCounters {
  found: number;
  machined: number;
  skipped: number;
  flagged: number;
}

export interface FeatureItem {
  id: number;
  name: string;
  class: number;
  faces: number[];
  confidence: number;
  approach: string;
  status: "machined" | "skipped";
  skip_reason?: string;
  review_flags: string[];
  relabelled_by_rule: boolean;
  bbox: number[];
  diameter?: number;
  depth?: number;
  size?: number[];
  centre?: number[];
}

export interface StrategyData {
  key: string;
  label: string;
  tool_changes: number;
  travel_mm: number;
  est_minutes: number;
  times_at: Record<string, number>;
  line_count: number;
}

export interface GcodeData {
  job_id: string;
  line_count: number;
  text: string;
  download_url: string;
}

export interface ToolpathData {
  rapids: [number, number, number][][];
  cuts: [number, number, number][][];
  rapid_count: number;
  cut_count: number;
}

export interface MeshFace {
  face_index: number;
  vertices: number[];
  indices: number[];
  triangle_count: number;
  vertex_count: number;
}

export interface MeshData {
  faces: MeshFace[];
  bounds: {
    x_size: number;
    y_size: number;
    z_size: number;
  };
}

export interface AnalysisResponse {
  part: PartInfo;
  summary: SummaryCounters;
  features: FeatureItem[];
  skipped: string[];
  strategies: Record<string, StrategyData>;
  chosen_strategy: string;
  gcode: GcodeData;
  toolpath: ToolpathData;
  mesh: MeshData;
  assumptions: string[];
  disclaimers: string[];
}

export interface SamplePart {
  id: string;
  title: string;
  file: string;
  description: string;
  expected_features: number;
  difficulty: string;
  category: string;
}

export interface PaperStats {
  strategies_table?: Array<Record<string, any>>;
  reference_machine: string;
  max_spindle_rpm: number;
  assumed_rapid_traverse_mm_min: number;
  tool_change_presets_s: number[];
  dataset: string;
}
