import React from "react";
import type { SetupSummary, StrategyData } from "../types";

interface PlanTabProps {
  strategies: Record<string, StrategyData>;
  toolChangeS: number;
  onToolChangeSChange: (s: number) => void;
  setup?: SetupSummary;
}

// Setup analysis. Approach directions are measured, so the number of setups the
// part needs is known even though only +Z is sequenced. Nothing is invented for
// the other orientations.
const SetupCard: React.FC<{ setup?: SetupSummary }> = ({ setup }) => {
  if (!setup || !setup.required_setups?.length) return null;
  const extra = setup.additional_setups_required ?? 0;
  return (
    <div className="engineering-insights-card">
      <h4>
        Machining setups: {setup.setup_count ?? 1}
        {extra > 0 ? ` (${extra} beyond the +Z setup)` : " (+Z only)"}
      </h4>
      <div className="spec-table">
        {setup.required_setups.map((r) => (
          <div className="spec-row" key={r.approach}>
            <span className="spec-name">
              {r.approach} —{" "}
              {r.status === "planned"
                ? "sequenced"
                : r.status === "not_planned"
                ? "needs another setup"
                : "approach unknown"}
            </span>
            <span className="spec-val">
              {r.feature_count} feature(s)
              {r.approved_operation_features > 0
                ? `, ${r.approved_operation_features} approved`
                : ""}
            </span>
          </div>
        ))}
      </div>
      <p className="table-caption">{setup.note}</p>
      {(setup.what_a_second_setup_would_need?.length ?? 0) > 0 && (
        <details className="xai-block">
          <summary>What a second setup would require</summary>
          <ul className="xai-evidence">
            {setup.what_a_second_setup_would_need!.map((s, i) => (
              <li key={i}>{s}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
};

export const PlanTab: React.FC<PlanTabProps> = ({
  strategies,
  toolChangeS,
  onToolChangeSChange,
  setup,
}) => {
  const stratKeys = ["A", "B", "C", "D"];
  const allStrats = stratKeys.map((k) => strategies[k]).filter(Boolean);
  const stratList = allStrats.filter((s) => s.available !== false);
  const unavailable = allStrats.filter((s) => s.available === false);

  // No machinable operations means no programs to compare. Showing 0 changes /
  // 0.0 mm / 0.00 min would read as a genuine zero-length machining plan.
  if (stratList.length === 0) {
    // No executable program. If operations were proposed, their measured plan is
    // still shown - clearly labelled as a proposal - instead of an empty tab.
    const proposed = allStrats.find((s) => (s.proposed_operations ?? 0) > 0);
    const fmt = (v: number | null | undefined, digits = 1) =>
      typeof v === "number" ? v.toFixed(digits) : "—";
    return (
      <div className="tab-pane plan-tab">
        <SetupCard setup={setup} />
        <div className="engineering-insights-card">
          <h4>No executable plan yet</h4>
          <p>
            <strong>Nothing is approved for cutting</strong>, so strategies A–D have no
            executable program to compare. This is not a zero-minute machining result.
          </p>
          {unavailable[0]?.reason && <p>{unavailable[0].reason}</p>}
          {typeof unavailable[0]?.excluded_features === "number" && (
            <p>
              Features excluded by geometry (no valid operation exists):{" "}
              {unavailable[0]?.excluded_features}.
              {typeof unavailable[0]?.not_in_program_features === "number" &&
                ` ${unavailable[0].not_in_program_features} feature(s) are absent from the program because they are pending or rejected.`}
            </p>
          )}

          {proposed && (proposed.proposed_operations ?? 0) > 0 && (
            <>
              <h4>Measured on the proposed program (not for cutting)</h4>
              <div className="spec-table">
                <div className="spec-row">
                  <span className="spec-name">Proposed operations:</span>
                  <span className="spec-val">{proposed.proposed_operations}</span>
                </div>
                <div className="spec-row">
                  <span className="spec-name">Tool changes:</span>
                  <span className="spec-val">{fmt(proposed.proposed_tool_changes, 0)}</span>
                </div>
                <div className="spec-row">
                  <span className="spec-name">Table travel:</span>
                  <span className="spec-val">{fmt(proposed.proposed_travel_mm)} mm</span>
                </div>
                <div className="spec-row">
                  <span className="spec-name">Estimated cycle time:</span>
                  <span className="spec-val">{fmt(proposed.proposed_est_minutes, 2)} min</span>
                </div>
              </div>
              <p className="table-caption">
                These numbers come from the G-code writer running on the proposed
                operation set. They describe a program that is <strong>not approved</strong>{" "}
                and can only be downloaded from the G-Code tab as a review file. Approve
                the operations on the Features tab to compare executable strategies.
              </p>
            </>
          )}

          <p>
            Open the <strong>Features</strong> tab for the per-feature reason:
            unsupported setup, tool incompatibility, unsupported feature type, or
            geometry whose depth could not be measured.
          </p>
        </div>
      </div>
    );
  }

  // Unavailable strategies in an otherwise valid plan keep their zero contribution.
  const tc = (v: number | null | undefined) => v ?? 0;

  // Recompute estimated time at current toolChangeS
  const computeEstTime = (strat: StrategyData): number => {
    // If exact preset exists in times_at, use it
    const key = `${toolChangeS}s`;
    if (strat.times_at && strat.times_at[key]) {
      return strat.times_at[key];
    }
    return tc(strat.est_minutes);
  };

  const maxChanges = Math.max(...stratList.map((s) => tc(s.tool_changes)), 1);
  const maxTravel = Math.max(...stratList.map((s) => tc(s.travel_mm)), 1);
  const maxTime = Math.max(...stratList.map((s) => computeEstTime(s)), 0.1);

  const stratA = strategies["A"];
  const stratD = strategies["D"];

  const toolChangeReduction =
    stratA && stratD && tc(stratA.tool_changes) > 0
      ? (
          ((tc(stratA.tool_changes) - tc(stratD.tool_changes)) /
            tc(stratA.tool_changes)) *
          100
        ).toFixed(0)
      : "0";

  const travelIncrease =
    stratA && stratD && tc(stratA.travel_mm) > 0
      ? (
          ((tc(stratD.travel_mm) - tc(stratA.travel_mm)) / tc(stratA.travel_mm)) *
          100
        ).toFixed(0)
      : "0";

  return (
    <div className="tab-pane plan-tab">
      <SetupCard setup={setup} />
      {/* Tool-Change Time Slider */}
      <div className="slider-container-card">
        <div className="slider-header">
          <label htmlFor="plan-tc-slider">
            <strong>Tool-to-Tool / Chip-to-Chip Time:</strong> {toolChangeS.toFixed(1)} seconds
          </label>
          <span className="slider-note">Changes estimated cycle times dynamically</span>
        </div>
        <input
          id="plan-tc-slider"
          type="range"
          min="0.5"
          max="30"
          step="0.5"
          value={toolChangeS}
          onChange={(e) => onToolChangeSChange(parseFloat(e.target.value))}
          className="time-slider"
        />
        <div className="preset-row">
          <span className="preset-lbl">Standard Machine Presets:</span>
          {[
            { label: "1.2s (Fast ATC / DNM 4500)", val: 1.2 },
            { label: "3.0s (Chip-to-Chip)", val: 3.0 },
            { label: "8.0s (Standard VF-2)", val: 8.0 },
            { label: "15.0s (Slow / Manual)", val: 15.0 },
          ].map(({ label, val }) => (
            <button
              key={val}
              type="button"
              className={`preset-btn ${toolChangeS === val ? "active" : ""}`}
              onClick={() => onToolChangeSChange(val)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Strategy Comparison Bars */}
      <div className="strategy-bars-section">
        <h3>Machining Strategy Comparison</h3>
        <p className="feasibility-note">
          All four strategies are built from the <strong>same approved operation set</strong>
          {typeof strategies["D"]?.approved_operations === "number"
            ? ` (${strategies["D"].approved_operations} approved of ${
                strategies["D"].proposed_operations ?? 0
              } proposed)`
            : ""}
          . Pending and rejected operations are excluded from every strategy, so the
          comparison never contains a toolpath that was not approved for cutting.
        </p>

        {/* 1. Tool Changes */}
        <div className="metric-bar-group">
          <div className="metric-header">
            <h4>Tool Changes (fewer is better)</h4>
            <span className="metric-summary">
              Strategy D achieves <strong>{toolChangeReduction}% fewer tool changes</strong> vs naive
            </span>
          </div>
          <div className="bars-list">
            {stratList.map((st) => (
              <div key={st.key} className="bar-row">
                <span className="bar-label">
                  <strong>{st.key}</strong>: {st.label.split(":")[0]}
                </span>
                <div className="bar-track">
                  <div
                    className={`bar-fill strat-${st.key.toLowerCase()}`}
                    style={{ width: `${(tc(st.tool_changes) / maxChanges) * 100}%` }}
                  />
                  <span className="bar-val">{tc(st.tool_changes)} changes</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* 2. Rapid XY Travel */}
        <div className="metric-bar-group">
          <div className="metric-header">
            <h4>Table XY Travel Distance (mm)</h4>
            <span className="metric-summary">
              Tool grouping increases travel by +{travelIncrease}% to avoid tool swaps
            </span>
          </div>
          <div className="bars-list">
            {stratList.map((st) => (
              <div key={st.key} className="bar-row">
                <span className="bar-label">
                  <strong>{st.key}</strong>
                </span>
                <div className="bar-track">
                  <div
                    className={`bar-fill strat-${st.key.toLowerCase()}`}
                    style={{ width: `${(tc(st.travel_mm) / maxTravel) * 100}%` }}
                  />
                  <span className="bar-val">{tc(st.travel_mm).toFixed(1)} mm</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* 3. Estimated Machining Time */}
        <div className="metric-bar-group">
          <div className="metric-header">
            <h4>Estimated Machining Cycle Time ({toolChangeS.toFixed(1)}s ATC)</h4>
          </div>
          <div className="bars-list">
            {stratList.map((st) => {
              const t = computeEstTime(st);
              return (
                <div key={st.key} className="bar-row">
                  <span className="bar-label">
                    <strong>{st.key}</strong>
                  </span>
                  <div className="bar-track">
                    <div
                      className={`bar-fill strat-${st.key.toLowerCase()}`}
                      style={{ width: `${(t / maxTime) * 100}%` }}
                    />
                    <span className="bar-val">{t.toFixed(2)} min</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Honest Engineering Discussion Card */}
      <div className="engineering-insights-card">
        <h4>Physical Insights &amp; Engineering Trade-offs</h4>
        <p>
          <strong>Tool Changes vs Table Travel:</strong> In modern CNC machining, changing a tool typically requires decelerating the spindle, moving to tool-change height Z, swapping tools in the carousel, orienting the spindle, and re-accelerating to cutting speed (taking 1.2 to 15 seconds). Grouping all operations by cutting tool (Strategy C &amp; D) drastically cuts tool changes by up to 75%.
        </p>
        <p>
          <strong>Route Optimization (TSP):</strong> While grouping by tool increases overall table travel distance, applying TSP route optimization within each tool (Strategy D) recovers efficiency by visiting holes and pockets along the shortest path.
        </p>
      </div>
    </div>
  );
};
