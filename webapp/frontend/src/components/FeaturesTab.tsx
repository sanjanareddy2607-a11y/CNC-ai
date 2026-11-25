import React from "react";
import type { FeatureItem, SummaryCounters } from "../types";
import { getFeatureColor } from "./Viewer3D";

interface FeaturesTabProps {
  features: FeatureItem[];
  summary: SummaryCounters;
  selectedFeatureId: number | null;
  onSelectFeature: (id: number | null) => void;
  isolatedFeatureId: number | null;
  onToggleIsolate: (id: number | null) => void;
}

export const FeaturesTab: React.FC<FeaturesTabProps> = ({
  features,
  summary,
  selectedFeatureId,
  onSelectFeature,
  isolatedFeatureId,
  onToggleIsolate,
}) => {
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
                  <span className={`status-pill ${feat.status}`}>
                    {feat.status.toUpperCase()}
                  </span>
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

              {/* Confidence Bar */}
              <div className="confidence-row">
                <span className="conf-lbl">AI Confidence: {(feat.confidence * 100).toFixed(0)}%</span>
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
                </details>
              )}

              {/* Skip Reason (if skipped) */}
              {feat.status === "skipped" && feat.skip_reason && (
                <div className="skip-reason-box">
                  ⛔ <strong>Skipped Reason:</strong> {feat.skip_reason}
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
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
