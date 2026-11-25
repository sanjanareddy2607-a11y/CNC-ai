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

export interface StepMeta {
  schema?: string;
  unit?: string;
  scale_to_mm?: number;
  unit_applied_by_opencascade?: boolean;
  units_normalised?: boolean;
  solids?: number;
  shells?: number;
  faces?: number;
  file_bytes?: number;
}

export interface PartDiagnostics {
  verdict?: string;
  schema?: string;
  unit?: string;
  units_normalised?: boolean;
  solid_count?: number;
  shell_count?: number;
  edge_count?: number;
  surface_types?: Record<string, number>;
  warnings: string[];
  disconnected_solid_groups?: number;
}

export interface PartInfo {
  file_name: string;
  face_count: number;
  feature_count: number;
  stock_size: StockSize;
  bbox: BoundingBox;
  elapsed_s: number;
  step_meta?: StepMeta;
  diagnostics?: PartDiagnostics;
}

export interface SummaryCounters {
  found: number;
  machined: number;
  skipped: number;
  flagged: number;
}

export interface EvidenceAlternative {
  class: number;
  name: string;
  probability: number;
}

export interface FeatureExplanation {
  decision: "confident" | "ambiguous" | "abstain" | "unknown";
  model: {
    top1_probability: number;
    probability_margin: number;
    normalised_entropy: number;
    calibration: string;
    alternatives: EvidenceAlternative[];
  };
  geometry: {
    face_count: number;
    surface_types: Record<string, number>;
    cylinder_diameter_mm: number | null;
    edge_convexity: Record<string, number>;
  };
  evidence: string[];
  thresholds?: Record<string, number>;
  error?: string;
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
  explanation?: FeatureExplanation | null;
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

/* ---------- Digital twin (independent G-code verification) ---------- */
export interface VerificationViolation {
  line: number;
  type: string;
  detail: string;
}

export interface UnmachinedFeature {
  feature_id?: number;
  name?: string;
  target_depth_mm?: number;
  simulated_depth_mm?: number;
  floor_coverage?: number;
  detail: string;
}

export interface OvercutRegion {
  cells: number;
  area_mm2: number;
  max_depth_mm: number;
  detail: string;
}

export interface VerificationReport {
  status: "pass" | "review" | "fail" | "error";
  error?: string;
  commands_inspected?: number;
  moves_simulated?: number;
  cutting_moves?: number;
  tool_changes?: number;
  tools_used?: string[];
  violations?: VerificationViolation[];
  potential_collisions?: VerificationViolation[];
  overcut?: OvercutRegion[];
  unmachined_features?: UnmachinedFeature[];
  intended_features_checked?: number;
  unsupported_commands?: { line?: number; code?: string; reason?: string }[];
  critical_warnings?: string[];
  recommendations?: string[];
  simulation?: {
    grid: number[];
    cell_mm: number;
    machined_area_mm2: number;
    removed_volume_mm3: number;
    stock_volume_mm3: number;
    removal_fraction: number;
  };
  checks_not_completed?: string[];
  disclaimer?: string;
}

/* ---------- Multi-objective optimizer ---------- */
export interface ParetoPoint {
  objectives: {
    cycle_time_min: number;
    travel_mm: number;
    tool_changes: number;
  };
  derived: {
    cutting_time_min: number;
    rapid_time_min: number;
    energy_kwh: number;
    tool_wear_mm: number;
    tool_life_consumed_fraction: number;
    cost_units: number;
  };
  constraint_violations: number;
  sequence: {
    op: number;
    feature: number;
    kind: string;
    tool: string;
    x: number;
    y: number;
  }[];
}

export interface OptimizerResult {
  available: boolean;
  reason?: string;
  algorithm?: {
    name: string;
    population: number;
    generations: number;
    seed: number;
    evaluations: number;
    objective_count: number;
    objectives: string[];
    why_not_more: string;
  };
  runtime_s?: number;
  pareto_front?: ParetoPoint[];
  best_cycle_time?: { objectives: ParetoPoint["objectives"]; derived: ParetoPoint["derived"] };
  best_travel?: { objectives: ParetoPoint["objectives"]; derived: ParetoPoint["derived"] };
  best_tool_changes?: { objectives: ParetoPoint["objectives"]; derived: ParetoPoint["derived"] };
  baselines?: Record<
    string,
    {
      objectives: ParetoPoint["objectives"];
      derived: ParetoPoint["derived"];
      constraint_violations: number;
    }
  >;
  assumptions?: string[];
  reproducibility?: Record<string, unknown>;
}

/* ---------- STEP lab ---------- */
export interface StepLabReport {
  file_name: string;
  file_bytes: number;
  schema?: string;
  unit?: string;
  scale_to_mm?: number;
  units_normalised?: boolean;
  solid_count?: number;
  shell_count?: number;
  face_count?: number;
  edge_count?: number;
  surface_types?: Record<string, number>;
  total_surface_area_mm2?: number;
  bounding_box?: number[] | null;
  dimensions_mm?: StockSize;
  solids?: { index: number; face_count: number; bbox: number[] | null }[];
  disconnected_solid_groups?: number;
  warnings: string[];
  errors: string[];
  verdict: string;
  stage_reached?: string;
  stage_failed?: string;
  has_pmi?: boolean;
  elapsed_s: number;
  research_notes?: string[];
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
  verification?: VerificationReport;
  optimizer?: OptimizerResult;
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

export interface FeedbackSummary {
  count: number;
  by_transition: Record<string, number>;
  model_versions: string[];
  by_feature: Record<string, number>;
  note: string;
}
