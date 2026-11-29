import React from "react";
import type { FeatureItem, SummaryCounters } from "../types";
import { getFeatureColor } from "./Viewer3D";
import { CLASS_NAMES } from "../classes";

// Approval badge text. Deliberately distinct from the machinability pill: the
// geometry can be machinable while the operation is still waiting for a human.
const APPROVAL_PILL: Record<string, string> = {
  auto_approved: "APPROVED (DEFAULT)",
  approved: "APPROVED BY EXPERT",
  pending_review: "AWAITING APPROVAL",
  rejected: "REJECTED",
  excluded: "NOT APPROVABLE",
};

const APPROVAL_COLOUR: Record<string, string> = {
  auto_approved: "var(--accent-green)",
  approved: "var(--accent-green)",
  pending_review: "var(--accent-amber)",
  rejected: "var(--accent-vermilion)",
  excluded: "var(--text-muted)",
};

// Recognition states: why the system is (not) willing to accept a label. Geometry
// evidence outranks the uncalibrated softmax here, so "unseen geometry" can appear
// even at high confidence.
const RECOGNITION_PILL: Record<string, string> = {
  ambiguous: "AMBIGUOUS PREDICTION",
  low_confidence: "LOW CONFIDENCE",
  unseen_geometry: "UNSEEN GEOMETRY",
  unsupported_class: "CLASS NOT MACHINABLE",
  unrecognised_geometry: "GEOMETRY UNMEASURABLE",
};

// Grammar-safe phrases for the abstention summary ("2 features withheld for unseen
// geometry" rather than "2 unseen geometrys").
const ABSTENTION_PHRASE: Record<string, [string, string]> = {
  ambiguous: ["ambiguous prediction", "ambiguous predictions"],
  low_confidence: ["low-confidence prediction", "low-confidence predictions"],
  unseen_geometry: [
    "feature withheld for unseen geometry",
    "features withheld for unseen geometry",
  ],
  unsupported_class: [
    "feature of an unsupported class",
    "features of an unsupported class",
  ],
  unrecognised_geometry: ["unmeasurable feature", "unmeasurable features"],
};

const RECOGNITION_COLOUR: Record<string, string> = {
  ambiguous: "var(--accent-amber)",
  low_confidence: "var(--accent-vermilion)",
  unseen_geometry: "var(--accent-amber)",
  unsupported_class: "var(--text-muted)",
  unrecognised_geometry: "var(--accent-vermilion)",
};

// Short, unambiguous feasibility labels. These describe whether the part can be
// cut, which is a different question from how sure the model is about the class.
const CATEGORY_PILL: Record<string, string> = {
  machinable: "MACHINABLE",
  unsupported_setup: "UNSUPPORTED SETUP",
  no_approach: "APPROACH UNKNOWN",
  unsupported_feature_type: "TYPE UNSUPPORTED",
  tool_incompatible: "TOOL INCOMPATIBLE",
  too_deep: "TOO DEEP FOR TOOL",
  unmeasurable: "GEOMETRY UNMEASURED",
};

interface FeaturesTabProps {
  features: FeatureItem[];
  summary: SummaryCounters;
  selectedFeatureId: number | null;
  onSelectFeature: (id: number | null) => void;
  isolatedFeatureId: number | null;
  onToggleIsolate: (id: number | null) => void;
  onApproval: (featureIds: number[], decision: "approve" | "reject") => Promise<void>;
  approving?: boolean;
  approvalError?: string | null;
}

export const FeaturesTab: React.FC<FeaturesTabProps> = ({
  features,
  summary,
  selectedFeatureId,
  onSelectFeature,
  isolatedFeatureId,
  onToggleIsolate,
  onApproval,
  approving = false,
  approvalError = null,
}) => {
  const awaiting = summary.awaiting_approval ?? summary.approval?.pending_review ?? 0;
  const abstentionCounts: Record<string, number> = {};
  for (const f of features) {
    const st = f.recognition?.state;
    if (st && st !== "recognised") abstentionCounts[st] = (abstentionCounts[st] ?? 0) + 1;
  }
  const abstained = Object.values(abstentionCounts).reduce((a, b) => a + b, 0);
  return (
    <div className="tab-pane features-tab">
      {/* Summary KPI Counters */}
      <div className="counters-grid">
        <div className="counter-card found">
          <span className="counter-val">{summary.found}</span>
          <span className="counter-lbl">Found</span>
        </div>
        <div className="counter-card machined">
          <span className="counter-val">{summary.machined}</span>
          <span className="counter-lbl">Machined</span>
        </div>
        <div className="counter-card skipped">
          <span className="counter-val">{summary.skipped}</span>
          <span className="counter-lbl">Skipped</span>
        </div>
        <div className="counter-card flagged">
          <span className="counter-val">{summary.flagged}</span>
          <span className="counter-lbl">Flagged</span>
        </div>
      </div>

      <p className="feasibility-note">
        <strong>AI confidence and machinability are separate.</strong> Confidence is the
        model's mean softmax probability for the predicted class; it is not calibrated
        and says nothing about whether the part can be cut. Machinability is decided
        afterwards, from the measured geometry, the approach direction and the tool
        library. A 100% prediction can still be unmanufacturable, and a skipped feature
        is not necessarily a misprediction.
      </p>

      {abstained > 0 && (
        <p className="feasibility-note">
          <strong>{abstained} of {features.length} feature(s) were not accepted outright:</strong>{" "}
          {Object.entries(abstentionCounts)
            .map(([state, n]) => {
              const [one, many] =
                ABSTENTION_PHRASE[state] ?? ["withheld feature", "withheld features"];
              return `${n} ${n > 1 ? many : one}`;
            })
            .join(", ")}
          . Each one keeps its reason on its card below. Geometry evidence (a face pattern
          absent from the training signatures) can withhold acceptance even when the
          softmax is high, because the softmax is uncalibrated.
        </p>
      )}

      <p className="feasibility-note">
        <strong>Approval is a third, separate step.</strong> Only approved operations are
        written into the executable program. {summary.approved_operations ?? 0} of{" "}
        {summary.proposed_operations ?? 0} proposed operation(s) are approved
        {awaiting > 0 && (
          <>
            {" "}
            — <strong>{awaiting} feature(s) await expert approval</strong> and are absent
            from the program (their proposed toolpath is downloadable for review on the
            G-Code tab).
          </>
        )}
        . Approval records who signed off, when and on which model checksum; it does not
        certify the prediction.
      </p>

      {approvalError && (
        <div className="review-warning-banner">
          <div className="banner-icon">⚠️</div>
          <div className="banner-text">{approvalError}</div>
        </div>
      )}

      {/* Mandatory Review Warning Banner if any feature is flagged */}
      {summary.flagged > 0 && (
        <div className="review-warning-banner">
          <div className="banner-icon">⚠️</div>
          <div className="banner-text">
            <strong>REVIEW BEFORE CUTTING:</strong> A human machinist must inspect flagged features. The AI model indicated low confidence or unusual face topology for one or more features.
          </div>
        </div>
      )}

      {/* Feature Cards List */}
      <div className="feature-cards-list">
        {features.map((feat) => {
          const isSelected = feat.id === selectedFeatureId;
          const isIsolated = feat.id === isolatedFeatureId;
          const isFlagged = feat.review_flags.length > 0;
          const color = getFeatureColor(feat.class, isFlagged);

          return (
            <div
              key={feat.id}
              className={`feature-card ${isSelected ? "selected" : ""} ${isFlagged ? "flagged-card" : ""}`}
              onClick={() => onSelectFeature(isSelected ? null : feat.id)}
            >
              <div className="card-header">
                <div className="card-title-group">
                  <span
                    className="feature-color-indicator"
                    style={{ background: color }}
                    title={`Class ${feat.class}`}
                  />
                  <h4>Feature #{feat.id}: {feat.name}</h4>
                </div>
                <div className="card-badges">
                  <span
                    className={`status-pill ${feat.status}`}
                    title={feat.machinability?.detail}
                  >
                    {feat.machinability
                      ? CATEGORY_PILL[feat.machinability.category] ??
                        feat.machinability.label
                      : feat.status === "machined"
                      ? "MACHINABLE"
                      : "SKIPPED"}
                  </span>
                  {feat.recognition && feat.recognition.state !== "recognised" ? (
                    <span
                      className="rule-pill"
                      style={{ color: RECOGNITION_COLOUR[feat.recognition.state] }}
                      title={(feat.recognition.evidence ?? []).join(" | ")}
                    >
                      {RECOGNITION_PILL[feat.recognition.state] ?? feat.recognition.state}
                    </span>
                  ) : (
                    !feat.recognition &&
                    feat.explanation &&
                    (feat.explanation.decision === "abstain" ||
                      feat.explanation.decision === "ambiguous") && (
                      <span
                        className="rule-pill"
                        title="The model's uncertainty check asked for a human decision. This is independent of whether the feature is machinable."
                      >
                        PREDICTION UNCERTAIN
                      </span>
                    )
                  )}
                  {feat.approval && (
                    <span
                      className="rule-pill"
                      style={{ color: APPROVAL_COLOUR[feat.approval.state] }}
                      title={feat.approval.reason}
                    >
                      {APPROVAL_PILL[feat.approval.state] ?? feat.approval.state}
                    </span>
                  )}
                  {feat.relabelled_by_rule && (
                    <span className="rule-pill" title="Decomposed by multi-axis blind hole geometric rule">
                      RULE APPLIED
                    </span>
                  )}
                </div>
              </div>

              {/* Geometric Specs */}
              <div className="feature-specs-grid">
                {feat.diameter !== undefined && (
                  <div className="spec-item">
                    <span className="spec-lbl">Diameter:</span>
                    <span className="spec-val">⌀{feat.diameter.toFixed(2)} mm</span>
                  </div>
                )}
                {feat.depth !== undefined && (
                  <div className="spec-item">
                    <span className="spec-lbl">Depth:</span>
                    <span className="spec-val">{feat.depth.toFixed(1)} mm</span>
                  </div>
                )}
                {feat.size && (
                  <div className="spec-item">
                    <span className="spec-lbl">Size (L×W):</span>
                    <span className="spec-val">{feat.size[0].toFixed(1)} × {feat.size[1].toFixed(1)} mm</span>
                  </div>
                )}
                <div className="spec-item">
                  <span className="spec-lbl">Approach:</span>
                  <span className="spec-val">{feat.approach}</span>
                </div>
                <div className="spec-item">
                  <span className="spec-lbl">Faces:</span>
                  <span className="spec-val">[{feat.faces.join(", ")}]</span>
                </div>
              </div>

              {/* Confidence Bar. This is the model's own top-1 probability, not a
                  verified accuracy, and not the probability of a rule-assigned class. */}
              <div className="confidence-row">
                <span className="conf-lbl">
                  Model confidence:{" "}
                  {feat.confidence >= 0.995
                    ? "≥99.5"
                    : (feat.confidence * 100).toFixed(0)}
                  %<span className="conf-sub"> (mean softmax, uncalibrated)</span>
                </span>
                <div className="conf-bar-bg">
                  <div
                    className="conf-bar-fill"
                    style={{
                      width: `${feat.confidence * 100}%`,
                      background: feat.confidence >= 0.9 ? "#009E73" : "#D55E00",
                    }}
                  />
                </div>
              </div>

              {feat.label_source === "geometry_rule" &&
                feat.assigned_class_probability !== undefined && (
                  <div className="conf-note">
                    🔧 Class assigned by a geometry rule, not by the model's top-1: the
                    model's probability for <strong>{feat.name}</strong> is{" "}
                    {(feat.assigned_class_probability * 100).toFixed(0)}%
                    {feat.model_predicted_class !== undefined &&
                      ` (it preferred ${CLASS_NAMES[feat.model_predicted_class] ?? `class ${feat.model_predicted_class}`})`}
                    . Confidence above refers to the model's own preference.
                  </div>
                )}

              {/* Explainable-AI evidence (research feature 2) */}
              {feat.explanation && (feat.explanation.evidence?.length ?? 0) > 0 && (
                <details className="xai-block">
                  <summary>
                    Why this prediction?{" "}
                    <span className={`xai-decision ${feat.explanation.decision}`}>
                      {feat.explanation.decision}
                    </span>
                  </summary>
                  <ul className="xai-evidence">
                    {feat.explanation.evidence.map((ev, i) => (
                      <li key={i}>{ev}</li>
                    ))}
                  </ul>
                  {(feat.explanation.model?.alternatives?.length ?? 0) > 0 && (
                    <div className="xai-alts">
                      <strong>Class alternatives:</strong>{" "}
                      {feat.explanation.model.alternatives
                        .map((a) => `${a.name} ${(a.probability * 100).toFixed(1)}%`)
                        .join(" · ")}
                    </div>
                  )}
                  <div className="xai-alts">
                    Uncertainty: entropy{" "}
                    {feat.explanation.model?.normalised_entropy?.toFixed(3)}, margin{" "}
                    {feat.explanation.model?.probability_margin?.toFixed(3)} —{" "}
                    {feat.explanation.model?.calibration}
                  </div>
                                    {feat.recognition?.signature?.checked && (
                    <div className="xai-alts">
                      <strong>Training-signature check:</strong>{" "}
                      {feat.recognition.signature.seen
                        ? "this face pattern appears in the signatures mined from the training graphs for this class"
                        : "this face pattern does NOT appear in the signatures mined from the training graphs for this class"}{" "}
                      (results/signatures.json).
                      {feat.recognition.signature.composition && (
                        <>
                          {" "}
                          This feature: {feat.recognition.signature.composition.faces} face(s) —{" "}
                          {feat.recognition.signature.composition.planes} plane(s),{" "}
                          {feat.recognition.signature.composition.cylinders} cylinder(s),{" "}
                          {feat.recognition.signature.composition.other} other, approach{" "}
                          {feat.recognition.signature.composition.approach};{" "}
                          {feat.recognition.signature.table_size ?? 0} distinct signature(s){" "}
                          mined for this class.
                        </>
                      )}
                    </div>
                  )}
                </details>
              )}

              {/* Why it was not machined: a feasibility decision, not a failed prediction */}
              {feat.status === "skipped" && (
                <div className="skip-reason-box">
                  ⛔ <strong>Not machined — {feat.machinability?.label ?? "excluded"}:</strong>{" "}
                  {feat.machinability?.detail ?? feat.skip_reason}
                </div>
              )}

              {/* Review Flags (if flagged) */}
              {isFlagged && (
                <div className="flags-box">
                  <strong>Review Required:</strong>
                  <ul>
                    {feat.review_flags.map((flag, idx) => (
                      <li key={idx}>⚠️ {flag}</li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Action buttons */}
              <div className="card-actions" onClick={(e) => e.stopPropagation()}>
                <button
                  type="button"
                  className={`btn-isolate ${isIsolated ? "active" : ""}`}
                  onClick={() => onToggleIsolate(isIsolated ? null : feat.id)}
                >
                  {isIsolated ? "Show All Faces" : "Isolate in 3D"}
                </button>
                {feat.approval?.approvable &&
                  (feat.approval.state === "pending_review" ||
                    feat.approval.state === "rejected") && (
                    <button
                      type="button"
                      className="btn-secondary btn-sm"
                      disabled={approving}
                      onClick={() => onApproval([feat.id], "approve")}
                      title="Add this proposed operation to the executable program"
                    >
                      {approving ? "Recording…" : "Approve for cutting"}
                    </button>
                  )}
                {feat.approval?.approvable &&
                  (feat.approval.state === "approved" ||
                    feat.approval.state === "auto_approved") && (
                    <button
                      type="button"
                      className="btn-secondary btn-sm"
                      disabled={approving}
                      onClick={() => onApproval([feat.id], "reject")}
                      title="Remove this operation from the executable program"
                    >
                      Withdraw approval
                    </button>
                  )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
