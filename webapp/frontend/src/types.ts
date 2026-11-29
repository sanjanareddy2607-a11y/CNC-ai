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
  unit_scale_applied?: number;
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
  part_key?: string;
  model_version?: string;
  step_meta?: StepMeta;
  diagnostics?: PartDiagnostics;
  setup_summary?: SetupSummary;
  assembly?: AssemblyInfo;
  recognition?: RecognitionAudit;
  stage_timings?: Record<string, number>;
}

/** Approval state of one detected feature. Detection, geometry, machinability and
 *  approval are separate questions and are reported separately. */
export type ApprovalState =
  | "auto_approved"
  | "pending_review"
  | "approved"
  | "rejected"
  | "excluded";

export interface FeatureApproval {
  state: ApprovalState;
  reason: string;
  in_program: boolean;
  reviewer?: string | null;
  decided_at?: string | null;
  model_version?: string;
  approvable: boolean;
  confidence: number;
  disclaimer: string;
}

export interface SolidRecord {
  index: number;
  face_count: number;
  bbox: number[] | null;
  volume_mm3: number;
  surface_area_mm2: number;
  surface_types_sampled?: Record<string, number>;
  face_index_range?: (number | null)[];
}

export interface AssemblyInfo {
  solid_count: number;
  shell_count: number;
  orphan_faces?: number;
  solids: SolidRecord[];
  cross_solid_features: number[];
  unmapped_features: number[];
  features_per_solid: Record<string, number>;
  interpretation: {
    uncertain: boolean;
    workpiece: number | null;
    roles: Record<string, string>;
    evidence: string[];
  };
  per_solid_gnn: boolean;
  note: string;
}

export interface RecognitionAudit {
  raw_candidates: number;
  split_subfeatures: number;
  unique_features: number;
  duplicate_count: number;
  duplicate_candidates: { a: number; b: number; class: number; centre_distance_mm: number }[];
  shared_face_count: number;
  shared_faces: Record<string, number[]>;
  stock_like_groups: number[];
  cross_solid_groups: number[];
  uncertain_predictions: number[];
  invalid_geometry: number[];
  unsupported: number[];
  machinable: number[];
  counts: Record<string, number>;
  faces: { total: number; in_features: number; stock: number; unassigned: number };
  per_solid: Record<string, Record<string, number>>;
  findings: string[];
  method: string;
  out_of_distribution?: boolean;
  ood_note?: string;
}

export interface SummaryCounters {
  found: number;
  machined: number;
  skipped: number;
  flagged: number;
  review_required?: number;
  by_category?: Record<string, number>;
  /** Approval states counted over every detected feature. */
  approval?: Record<string, number>;
  proposed_operations?: number;
  approved_operations?: number;
  awaiting_approval?: number;
}

export type MachinabilityCategory =
  | "machinable"
  | "unsupported_setup"
  | "no_approach"
  | "unsupported_feature_type"
  | "tool_incompatible"
  | "too_deep"
  | "unmeasurable";

/** Machining feasibility: decided from geometry and the tool library, never from
 *  the model's confidence. */
export interface Machinability {
  feasible: boolean;
  category: MachinabilityCategory | string;
  label: string;
  detail: string;
}

export interface SetupRequirement {
  approach: string;
  feature_ids: number[];
  feature_count: number;
  proposed_operation_features: number;
  approved_operation_features: number;
  /** planned (+Z) | not_planned (other face) | unknown (no approach found) */
  status: "planned" | "not_planned" | "unknown";
  note: string;
}

export interface SetupSummary {
  by_approach: Record<string, number>;
  machinable_now: number;
  single_setup: string;
  setup_count?: number;
  additional_setups_required?: number;
  required_setups?: SetupRequirement[];
  multi_setup_supported?: boolean;
  what_a_second_setup_would_need?: string[];
  note: string;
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

/** What the system knows about a feature, kept as separate evidence rather than
 *  one blended score. `probability_kind` says the softmax is uncalibrated. */
export type RecognitionState =
  | "recognised"
  | "ambiguous"
  | "low_confidence"
  | "unseen_geometry"
  | "unsupported_class"
  | "unrecognised_geometry";

export interface RecognitionAssessment {
  state: RecognitionState;
  abstained: boolean;
  probability_kind: string;
  top1_probability: number | null;
  probability_margin: number | null;
  normalised_entropy: number | null;
  assigned_class_probability: number;
  signature: {
    checked: boolean;
    seen: boolean | null;
    class_in_training_table?: boolean;
    composition?: {
      faces: number;
      planes: number;
      cylinders: number;
      other: number;
      approach: string;
    };
    table_size?: number;
    note?: string;
  };
  geometry_measurable: boolean;
  missing_measurements: string[];
  thresholds: Record<string, number>;
  evidence: string[];
  note: string;
}

export interface UncertaintySummary {
  by_state: Record<string, number>;
  abstained: number;
  total: number;
  probability_kind: string;
  calibration_available: boolean;
  calibration_note: string;
  states: Record<string, string>;
}

export interface FeatureItem {
  id: number;
  name: string;
  class: number;
  faces: number[];
  /** Mean softmax probability of the model's own top-1 class (uncalibrated). */
  confidence: number;
  confidence_kind?: string;
  /** Probability of the class the feature was finally assigned. Differs from
   *  `confidence` when a geometry rule relabelled or split the group. */
  assigned_class_probability?: number;
  model_predicted_class?: number;
  label_source?: "model" | "geometry_rule";
  approach: string;
  status: "machined" | "skipped";
  skip_reason?: string;
  review_flags: string[];
  relabelled_by_rule: boolean;
  machinability?: Machinability;
  approval?: FeatureApproval;
  solid?: number | null;
  shares_face_with_other_features?: boolean;
  bbox: number[];
  diameter?: number;
  depth?: number;
  size?: number[];
  centre?: number[];
  /** Evidence-based recognition state (recognised / ambiguous / unseen ...). */
  recognition?: RecognitionAssessment;
  explanation?: FeatureExplanation | null;
}

export interface StrategyData {
  key: string;
  label: string;
  /** false means no program was generated (no machinable operations). */
  available?: boolean;
  /** Measured on the PROPOSED program only; present when nothing is approved yet. */
  proposed_tool_changes?: number | null;
  proposed_travel_mm?: number | null;
  proposed_est_minutes?: number | null;
  experimental?: boolean;
  metrics_source?: string | null;
  tool_changes: number | null;
  travel_mm: number | null;
  est_minutes: number | null;
  times_at: Record<string, number>;
  line_count: number;
  /** Features with no geometrically valid operation (geometry exclusions only). */
  excluded_features?: number;
  /** Features absent from the program because they are pending or rejected. */
  not_in_program_features?: number;
  proposed_operations?: number;
  approved_operations?: number;
  proposed_download_url?: string;
  operations_note?: string;
  reason?: string;
}

export interface GcodeData {
  job_id: string;
  line_count: number;
  text: string;
  download_url: string;
  available?: boolean;
  reason?: string;
  approved_operation_count?: number;
  proposed_operation_count?: number;
  awaiting_approval?: number;
  proposed_download_url?: string;
  proposed_label?: string;
  proposed_text?: string;
  proposed_line_count?: number;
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
  /** "empty" = no program was generated, so nothing was inspected. */
  status: "pass" | "review" | "fail" | "error" | "empty";
  error?: string;
  reason?: string;
  program_has_cuts?: boolean;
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
  approval?: {
    established: boolean;
    operation_markers: number;
    operation_features: number[];
    unapproved_cutting_operations: {
      line: number;
      feature: number;
      approval: string;
      detail: string;
    }[];
    cutting_moves_without_marker: number;
    note?: string;
  };
  /** Present only when no executable program exists: the twin result for the
   *  proposed program, which is NOT approved for cutting. */
  proposed_program?: {
    scope: "proposed_only_not_approved";
    status: string;
    error?: string;
    cutting_moves?: number;
    violations?: number;
    potential_collisions?: number;
    unmachined_features?: number;
    removed_volume_mm3?: number;
    note?: string;
  };
  approval_gate?: {
    counts: Record<string, number>;
    features_awaiting_approval: number[];
    features_rejected: number[];
    features_excluded_by_geometry: number[];
    unapproved_operations: { feature: number; kind: string; tool: string; state: string }[];
    stale_decisions: { feature: number; decision: string; reason: string }[];
    note: string;
    disclaimer: string;
  };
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
  /** Setup analysis: which tool approaches the recognised features need. Top-level
   *  in the API payload (the planner sequences the +Z setup only). */
  setup_summary?: SetupSummary;
  chosen_strategy: string;
  gcode: GcodeData;
  toolpath: ToolpathData;
  /** Parsed toolpath of the PROPOSED program when no approved program exists. */
  toolpath_proposed?: ToolpathData | null;
  toolpath_source?: "approved" | "proposed" | "none";
  mesh: MeshData;
  assumptions: string[];
  disclaimers: string[];
  verification?: VerificationReport;
  optimizer?: OptimizerResult;
  /** Counts by recognition state + the honest statement that no calibration
   *  split exists, so no accuracy figure is claimed. */
  uncertainty?: UncertaintySummary;
}

export interface SamplePart {
  id: string;
  title: string;
  file: string;
  description: string;
  expected_features: number;
  /** Explains a designed-vs-reported feature-count difference (shared floors, splits). */
  expected_note?: string;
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
