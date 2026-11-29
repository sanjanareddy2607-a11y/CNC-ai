import React, { useState } from "react";
import type { GcodeData, StrategyData, VerificationReport } from "../types";
import { getGcodeDownloadUrl, getProposedGcodeUrl } from "../api";

interface GcodeTabProps {
  gcode: GcodeData;
  strategies: Record<string, StrategyData>;
  verification?: VerificationReport;
}

export const GcodeTab: React.FC<GcodeTabProps> = ({ gcode, strategies, verification }) => {
  const [selectedStrat, setSelectedStrat] = useState<string>("D");
  const [copied, setCopied] = useState(false);

  const downloadUrl = getGcodeDownloadUrl(gcode.job_id, selectedStrat);

  // When nothing is approved there is no executable program, but the proposed
  // program is still shown here (labelled) so the review has something concrete
  // to read instead of an empty pane.
  const shownText =
    gcode.line_count > 0 ? gcode.text : gcode.proposed_text ?? "";
  const showingProposed = gcode.line_count === 0 && shownText.length > 0;

  const handleCopy = () => {
    navigator.clipboard.writeText(shownText).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  };

  const lines = shownText.length ? shownText.split("\n") : [];

  return (
    <div className="tab-pane gcode-tab">
      {/* Top Warning Banner */}
      <div className="gcode-warning-banner">
        ⚠️ <strong>Notice:</strong> This G-code is simulation-verified research code. It assumes 6061-T6 aluminium on a Haas VF-2 class machine. No tool length offsets or fixture touches are embedded. Always run an air cut or graphic dry run first.
      </div>

      {gcode.line_count === 0 && (
        <div className="gcode-meta">
          <span>
            {gcode.reason ||
              "No G-code was generated for this part: no detected feature was machinable."}
          </span>
        </div>
      )}

      {showingProposed && (
        <div className="gcode-warning-banner">
          ⚠️ <strong>PROPOSED PROGRAM — NOT APPROVED FOR CUTTING.</strong> Every
          operation below is awaiting an expert decision, so this file exists for review
          only. It is not executable and the digital-twin verdict covers the proposed
          program, not an approved one.
        </div>
      )}

      {/* Approval state of this program: pending operations are not in it */}
      {(gcode.proposed_operation_count ?? 0) > 0 && (
        <div className="gcode-meta">
          <span>
            Operations: <strong>{gcode.approved_operation_count ?? 0}</strong> approved of{" "}
            {gcode.proposed_operation_count} proposed
            {(gcode.awaiting_approval ?? 0) > 0 && (
              <>
                {" "}
                — <strong>{gcode.awaiting_approval}</strong> feature(s) await expert approval
                and are not in this file
              </>
            )}
            .
          </span>
          {/* Only offer the review copy when there is no executable program: with an
              approved program present it holds the same operation set, and a
              "not for cutting" download beside a runnable one reads as a contradiction. */}
          {!gcode.available && gcode.proposed_download_url && (
            <a
              href={getProposedGcodeUrl(gcode.job_id, selectedStrat)}
              download={`${gcode.job_id}_strategy_${selectedStrat}_PROPOSED.nc`}
              className="btn-secondary btn-sm"
              title="Proposed toolpath for expert review only. Marked NOT APPROVED FOR CUTTING."
            >
              ⬇️ Proposed program (not for cutting)
            </a>
          )}
        </div>
      )}

      {/* Toolbar Controls (only meaningful when a program exists) */}
      {gcode.line_count > 0 && (
      <div className="gcode-toolbar">
        <div className="strategy-selector">
          <label htmlFor="strategy-select">
            <strong>Strategy:</strong>
          </label>
          <select
            id="strategy-select"
            value={selectedStrat}
            onChange={(e) => setSelectedStrat(e.target.value)}
            className="select-strategy"
          >
            <option value="D">Strategy D (Tool-Grouped + TSP Route) - Recommended</option>
            <option value="C">Strategy C (Tool-Grouped, Found Order)</option>
            <option value="B">Strategy B (Spatial Only, Found Tools)</option>
            <option value="A">Strategy A (Naive Feature-by-Feature)</option>
          </select>
        </div>

        <div className="gcode-actions">
          <button type="button" className="btn-secondary btn-sm" onClick={handleCopy}>
            {copied ? "✓ Copied!" : "📋 Copy to Clipboard"}
          </button>
          <a
            href={downloadUrl}
            download={`${gcode.job_id}_strategy_${selectedStrat}.nc`}
            className="btn-primary btn-sm"
          >
            ⬇️ Download .nc File
          </a>
        </div>
      </div>
      )}

      {/* Independent digital-twin verdict for this program */}
      {verification && verification.status !== "error" && (
        <div className="gcode-meta">
          <span>
            Digital twin:{" "}
            <strong
              style={{
                color:
                  verification.status === "pass"
                    ? "var(--accent-green)"
                    : verification.status === "review"
                    ? "var(--accent-amber)"
                    : "var(--accent-vermilion)",
              }}
            >
              {verification.status.toUpperCase()}
            </strong>{" "}
            — {verification.violations?.length ?? 0} violations,{" "}
            {verification.potential_collisions?.length ?? 0} collision risks,{" "}
            {verification.unmachined_features?.length ?? 0} unmachined
            {verification.approval &&
              `, approval markers: ${verification.approval.operation_markers}`}
          </span>
        </div>
      )}

      {/* G-code metadata */}
      <div className="gcode-meta">
        <span>Job ID: <code>{gcode.job_id}</code></span>
        <span>
          {showingProposed ? "Proposed program" : "Approved program"} — showing preview
          (first {Math.min(lines.length, 400)} lines of{" "}
          {showingProposed ? gcode.proposed_line_count ?? lines.length : gcode.line_count}{" "}
          total)
        </span>
      </div>

      {/* Syntax Highlighted G-code Viewer */}
      <div className="gcode-viewer">
        <pre className="code-content">
          {lines.map((line, idx) => {
            const lineNum = idx + 1;
            let className = "code-line";

            if (line.startsWith("(")) {
              className += " comment-line";
            } else if (line.startsWith("G0")) {
              className += " rapid-line";
            } else if (line.startsWith("G1")) {
              className += " cut-line";
            } else if (line.includes("M6") || line.startsWith("T")) {
              className += " toolchange-line";
            }

            return (
              <div key={idx} className={className}>
                <span className="line-number">{lineNum}</span>
                <span className="line-text">{line}</span>
              </div>
            );
          })}
        </pre>
      </div>
    </div>
  );
};
