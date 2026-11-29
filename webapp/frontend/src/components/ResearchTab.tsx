import React, { useEffect, useState } from "react";
import type { AnalysisResponse, FeedbackSummary } from "../types";
import { fetchFeedbackSummary, submitFeedback } from "../api";
import { CLASS_NAMES } from "../classes";

interface ResearchTabProps {
  result: AnalysisResponse;
}

const STATUS_LABEL: Record<string, string> = {
  pass: "PASS",
  review: "REVIEW REQUIRED",
  fail: "FAIL",
  error: "NOT RUN",
  empty: "NOT RUN (NO PROGRAM)",
};

export const ResearchTab: React.FC<ResearchTabProps> = ({ result }) => {
  const diag = result.part.diagnostics;
  const ver = result.verification;
  const opt = result.optimizer;

  const [featureId, setFeatureId] = useState<number | null>(
    result.features.length > 0 ? result.features[0].id : null
  );
  const [correctedClass, setCorrectedClass] = useState<number>(0);
  const [note, setNote] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [feedbackMsg, setFeedbackMsg] = useState<string | null>(null);
  const [feedbackErr, setFeedbackErr] = useState<string | null>(null);
  const [summary, setSummary] = useState<FeedbackSummary | null>(null);

  const loadSummary = () => {
    fetchFeedbackSummary()
      .then(setSummary)
      .catch(() => setSummary(null));
  };

  useEffect(() => {
    loadSummary();
  }, []);

  const selected = result.features.find((f) => f.id === featureId) || null;

  const handleSubmit = async () => {
    if (!selected || featureId === null) return;
    setSubmitting(true);
    setFeedbackMsg(null);
    setFeedbackErr(null);
    try {
      const res = await submitFeedback({
        job_id: result.gcode.job_id,
        part_key: result.part.part_key,
        feature_id: featureId,
        predicted_class: selected.class,
        corrected_class: correctedClass,
        predicted_name: selected.name,
        corrected_name: CLASS_NAMES[correctedClass],
        confidence: selected.confidence,
        geometry: {
          faces: selected.faces,
          bbox: selected.bbox,
          diameter: selected.diameter ?? null,
          depth: selected.depth ?? null,
          surface_types: selected.explanation?.geometry?.surface_types ?? null,
        },
        note: note || undefined,
        reviewer: "browser-reviewer",
      });
      setFeedbackMsg(res.note || "Correction recorded.");
      loadSummary();
    } catch (err: any) {
      setFeedbackErr(err.message || "Could not record the correction.");
    } finally {
      setSubmitting(false);
    }
  };

  const pareto = opt?.pareto_front || [];
  const baselines = opt?.baselines || {};

  return (
    <div className="tab-pane research-tab">
      {/* ---------------- STEP interoperability ---------------- */}
      <div className="about-section">
        <h3>STEP File Diagnostics</h3>
        <p>
          Independent geometry report for the analysed file. A file can be valid STEP
          yet still be outside what this pipeline can machine, and the two cases are
          reported differently.
        </p>
        {diag ? (
          <>
            <div className="spec-table">
              <div className="spec-row">
                <span className="spec-name">Exchange schema:</span>
                <span className="spec-val">{diag.schema || "unknown"}</span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Declared units:</span>
                <span className="spec-val">
                  {diag.unit || "unknown"}
                  {result.part.step_meta?.units_normalised
                    ? ` (scaled ×${result.part.step_meta?.unit_scale_applied ?? 1} to mm: this OCCT reader keeps the file's own numbers)`
                    : (result.part.step_meta?.scale_to_mm ?? 1) !== 1
                    ? ` (converted to mm by the STEP reader: ×${result.part.step_meta?.scale_to_mm})`
                    : " (used as stored: coordinates are already millimetres)"}
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Bodies / shells / faces / edges:</span>
                <span className="spec-val">
                  {diag.solid_count ?? "?"} / {diag.shell_count ?? "?"} /{" "}
                  {result.part.face_count} / {diag.edge_count ?? "?"}
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Surface mix:</span>
                <span className="spec-val">
                  {diag.surface_types
                    ? Object.entries(diag.surface_types)
                        .map(([k, v]) => `${v} ${k}`)
                        .join(", ")
                    : "n/a"}
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Verdict:</span>
                <span className="spec-val">{diag.verdict || "unknown"}</span>
              </div>
            </div>
            {diag.warnings.length > 0 && (
              <div className="research-warning-list">
                {diag.warnings.map((w, i) => (
                  <div key={i} className="research-warning-item">
                    ⚠️ {w}
                  </div>
                ))}
              </div>
            )}
          </>
        ) : (
          <p>No diagnostics were returned for this analysis.</p>
        )}
      </div>

      {/* ---------------- Approval gate ---------------- */}
      <div className="about-section">
        <h3>Machining Approval Gate</h3>
        <p>
          Detection, machinability, proposal and approval are four different questions. A
          detected feature is not automatically machinable, a machinable feature is only
          proposed, and only an approved operation is written into the executable program.
          The expert decision, its time, reviewer and the model checksum are stored in an
          append-only log.
        </p>
        <div className="spec-table">
          {Object.entries(result.summary.approval || {}).map(([state, count]) => (
            <div className="spec-row" key={state}>
              <span className="spec-name">{state.replace(/_/g, " ")}:</span>
              <span className="spec-val">{count}</span>
            </div>
          ))}
          <div className="spec-row">
            <span className="spec-name">Operations approved / proposed:</span>
            <span className="spec-val">
              {result.summary.approved_operations ?? 0} /{" "}
              {result.summary.proposed_operations ?? 0}
            </span>
          </div>
          {ver?.approval && (
            <div className="spec-row">
              <span className="spec-name">Twin: approval markers in program:</span>
              <span className="spec-val">
                {ver.approval?.operation_markers ?? 0}{" "}
                {ver.approval?.established ? "(approval established)" : "(not established)"}
              </span>
            </div>
          )}
        </div>
        {(ver?.approval_gate?.features_awaiting_approval?.length ?? 0) > 0 && (
          <div className="research-warning-list">
            <div className="research-warning-item">
              ⏳ Awaiting expert approval (excluded from the program):{" "}
              {ver?.approval_gate?.features_awaiting_approval.slice(0, 40).join(", ")}
              {(ver?.approval_gate?.features_awaiting_approval.length ?? 0) > 40 ? " …" : ""}
            </div>
          </div>
        )}
        {(ver?.approval_gate?.stale_decisions?.length ?? 0) > 0 && (
          <div className="research-warning-list">
            {ver?.approval_gate?.stale_decisions.slice(0, 5).map((s, i) => (
              <div key={`stale-${i}`} className="research-warning-item">
                ⚠️ Approval of feature {s.feature} was not applied: {s.reason}
              </div>
            ))}
          </div>
        )}
        <p className="table-caption">{ver?.approval_gate?.disclaimer}</p>
      </div>

      {/* ---------------- Feature recognition audit ---------------- */}
      <div className="about-section">
        <h3>Feature Recognition Audit</h3>
        {result.part.recognition ? (
          <>
            <p>
              Measured on this model, not asserted: raw face groups, the extra features
              created by the split rules, duplicates, faces shared by two features and
              groups that span the whole stock box.
            </p>
            <div className="spec-table">
              {Object.entries(result.part.recognition.counts).map(([k, v]) => (
                <div className="spec-row" key={k}>
                  <span className="spec-name">{k.replace(/_/g, " ")}:</span>
                  <span className="spec-val">{v}</span>
                </div>
              ))}
              <div className="spec-row">
                <span className="spec-name">Faces in / stock / unassigned:</span>
                <span className="spec-val">
                  {result.part.recognition.faces.in_features} /{" "}
                  {result.part.recognition.faces.stock} /{" "}
                  {result.part.recognition.faces.unassigned} of{" "}
                  {result.part.recognition.faces.total}
                </span>
              </div>
            </div>
            {result.part.recognition.findings.length > 0 && (
              <div className="research-warning-list">
                {result.part.recognition.findings.map((f, i) => (
                  <div key={i} className="research-warning-item">
                    🔎 {f}
                  </div>
                ))}
              </div>
            )}
            {result.part.recognition.ood_note && (
              <p className="table-caption">{result.part.recognition.ood_note}</p>
            )}
            <p className="table-caption">{result.part.recognition.method}</p>
          </>
        ) : (
          <p>No recognition audit was returned for this analysis.</p>
        )}
      </div>

      {/* ---------------- Per-solid assembly layer ---------------- */}
      <div className="about-section">
        <h3>Per-Solid Assembly Layer</h3>
        {result.part.assembly ? (
          <>
            <div className="spec-table">
              <div className="spec-row">
                <span className="spec-name">Solids / shells:</span>
                <span className="spec-val">
                  {result.part.assembly.solid_count} / {result.part.assembly.shell_count}
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Workpiece interpretation:</span>
                <span className="spec-val">
                  {result.part.assembly.interpretation.uncertain
                    ? "UNCERTAIN"
                    : `solid ${result.part.assembly.interpretation.workpiece}`}
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Per-solid GNN prediction:</span>
                <span className="spec-val">
                  {result.part.assembly.per_solid_gnn ? "yes" : "no (merged graph)"}
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Cross-solid feature groups:</span>
                <span className="spec-val">
                  {result.part.assembly.cross_solid_features.length}
                </span>
              </div>
            </div>
            <div className="research-warning-list">
              {result.part.assembly.interpretation.evidence.map((e, i) => (
                <div key={i} className="research-warning-item">
                  📦 {e}
                </div>
              ))}
            </div>
            {result.part.assembly.solids.length > 1 && (
              <div className="table-responsive">
                <table className="benchmark-table">
                  <thead>
                    <tr>
                      <th>Solid</th>
                      <th>Faces</th>
                      <th>Volume (mm³)</th>
                      <th>Features</th>
                      <th>Role</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.part.assembly.solids.slice(0, 15).map((s) => (
                      <tr key={s.index}>
                        <td>{s.index}</td>
                        <td>{s.face_count}</td>
                        <td>{s.volume_mm3.toFixed(1)}</td>
                        <td>
                          {result.part.assembly?.features_per_solid[
                            String(s.index)
                          ] ?? 0}
                        </td>
                        <td>
                          {result.part.assembly?.interpretation.roles[String(s.index)] ??
                            "unresolved"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <p className="table-caption">{result.part.assembly.note}</p>
          </>
        ) : (
          <p>No per-solid data was returned for this analysis.</p>
        )}
      </div>

      {/* ---------------- Stage timings ---------------- */}
      <div className="about-section">
        <h3>Pipeline Stage Timings</h3>
        <p>
          Measured with <code>perf_counter</code> for this exact analysis, so the
          bottleneck is visible instead of being summarised as one total.
        </p>
        {result.part.stage_timings ? (
          <div className="table-responsive">
            <table className="benchmark-table">
              <thead>
                <tr>
                  <th>Stage</th>
                  <th>Seconds</th>
                  <th>Share</th>
                </tr>
              </thead>
              <tbody>
                {(() => {
                  const t = result.part.stage_timings || {};
                  // assemble_total is the SUM of the stages below it, so including
                  // it in the denominator made the shares add up to ~200%.
                  const { assemble_total, ...stages } = t as Record<string, number>;
                  const total = Math.max(
                    Object.values(stages).reduce((a, b) => a + b, 0),
                    1e-6
                  );
                  const rows = Object.entries(stages)
                    .sort((a, b) => b[1] - a[1])
                    .map(([k, v]) => (
                      <tr key={k}>
                        <td>{k}</td>
                        <td>{v.toFixed(3)}</td>
                        <td>{((v / total) * 100).toFixed(0)}%</td>
                      </tr>
                    ));
                  if (typeof assemble_total === "number") {
                    rows.push(
                      <tr key="assemble_total">
                        <td className="table-caption">assemble_total (sum of the stages above)</td>
                        <td className="table-caption">{assemble_total.toFixed(3)}</td>
                        <td className="table-caption">—</td>
                      </tr>
                    );
                  }
                  return rows;
                })()}
              </tbody>
            </table>
          </div>
        ) : (
          <p>No timings were returned for this analysis.</p>
        )}
      </div>

      {/* ---------------- Multi-objective optimizer ---------------- */}
      <div className="about-section">
        <h3>Multi-Objective Optimizer (Pareto front)</h3>
        {opt?.available ? (
          <>
            <p>
              <strong>{opt.algorithm?.name}</strong> — {opt.algorithm?.population}{" "}
              individuals, {opt.algorithm?.generations} generations,{" "}
              {opt.algorithm?.evaluations} sequence evaluations, seed{" "}
              {opt.algorithm?.seed}, {opt.runtime_s}s.
            </p>
            <p className="table-caption">
              Trade-off note: {opt.algorithm?.why_not_more}
            </p>

            <div className="counters-grid">
              <div className="counter-card found">
                <span className="counter-val">
                  {opt.best_cycle_time?.objectives.cycle_time_min.toFixed(2)}
                </span>
                <span className="counter-lbl">Best time (min)</span>
              </div>
              <div className="counter-card machined">
                <span className="counter-val">
                  {opt.best_travel?.objectives.travel_mm.toFixed(0)}
                </span>
                <span className="counter-lbl">Best travel (mm)</span>
              </div>
              <div className="counter-card skipped">
                <span className="counter-val">
                  {opt.best_tool_changes?.objectives.tool_changes}
                </span>
                <span className="counter-lbl">Fewest changes</span>
              </div>
              <div className="counter-card flagged">
                <span className="counter-val">{pareto.length}</span>
                <span className="counter-lbl">Pareto points</span>
              </div>
            </div>

            <div className="table-responsive">
              <table className="benchmark-table">
                <thead>
                  <tr>
                    <th>Plan</th>
                    <th>Time (min)</th>
                    <th>Travel (mm)</th>
                    <th>Changes</th>
                    <th>Energy (kWh)</th>
                    <th>Tool wear (mm)</th>
                    <th>Cost</th>
                    <th>Violations</th>
                  </tr>
                </thead>
                <tbody>
                  {["A", "B", "C", "D"].map((k) => {
                    const b = baselines[k];
                    if (!b) return null;
                    return (
                      <tr key={`base-${k}`}>
                        <td>
                          <strong>Strategy {k}</strong>
                        </td>
                        <td>{b.objectives.cycle_time_min.toFixed(2)}</td>
                        <td>{b.objectives.travel_mm.toFixed(1)}</td>
                        <td>{b.objectives.tool_changes}</td>
                        <td>{b.derived.energy_kwh.toFixed(3)}</td>
                        <td>{b.derived.tool_wear_mm.toFixed(0)}</td>
                        <td>{b.derived.cost_units.toFixed(2)}</td>
                        <td>{b.constraint_violations}</td>
                      </tr>
                    );
                  })}
                  {pareto.slice(0, 10).map((p, i) => (
                    <tr key={`pareto-${i}`}>
                      <td>
                        <strong>Pareto {i + 1}</strong>
                      </td>
                      <td>{p.objectives.cycle_time_min.toFixed(2)}</td>
                      <td>{p.objectives.travel_mm.toFixed(1)}</td>
                      <td>{p.objectives.tool_changes}</td>
                      <td>{p.derived.energy_kwh.toFixed(3)}</td>
                      <td>{p.derived.tool_wear_mm.toFixed(0)}</td>
                      <td>{p.derived.cost_units.toFixed(2)}</td>
                      <td>{p.constraint_violations}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {opt.assumptions && (
              <ul className="research-assumption-list">
                {opt.assumptions.map((a, i) => (
                  <li key={i}>{a}</li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p>{opt?.reason || "The optimizer did not run for this part."}</p>
        )}
      </div>

      {/* ---------------- Digital twin ---------------- */}
      <div className="about-section">
        <h3>G-Code Digital Twin &amp; Safety Verification</h3>
        {ver && ver.status !== "error" ? (
          <>
            <div className="spec-table">
              <div className="spec-row">
                <span className="spec-name">Overall status:</span>
                <span
                  className="spec-val"
                  style={{
                    color:
                      ver.status === "pass"
                        ? "var(--accent-green)"
                        : ver.status === "review"
                        ? "var(--accent-amber)"
                        : "var(--accent-vermilion)",
                  }}
                >
                  {STATUS_LABEL[ver.status] || ver.status}
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Commands / moves inspected:</span>
                <span className="spec-val">
                  {ver.commands_inspected} / {ver.moves_simulated}
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Violations / collision risks:</span>
                <span className="spec-val">
                  {ver.violations?.length ?? 0} / {ver.potential_collisions?.length ?? 0}
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Cutting moves in the program:</span>
                <span className="spec-val">
                  {ver.cutting_moves ?? 0}
                  {ver.program_has_cuts === false ? " (none)" : ""}
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Simulated material removed:</span>
                <span className="spec-val">
                  {ver.status === "empty"
                    ? "n/a (no program)"
                    : ver.simulation
                    ? `${ver.simulation.removed_volume_mm3.toFixed(0)} mm³ over a ${ver.simulation.grid[0]}×${ver.simulation.grid[1]} grid at ${ver.simulation.cell_mm} mm`
                    : "n/a"}
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-name">Unmachined / overcut findings:</span>
                <span className="spec-val">
                  {ver.unmachined_features?.length ?? 0} / {ver.overcut?.length ?? 0}
                </span>
              </div>
            </div>

            {ver.program_has_cuts === false && (
              <p className="table-caption">
                {ver.reason ||
                  "The program contains no cutting moves, so zero material removal is the expected result of an empty program, not evidence that a cut succeeded."}
              </p>
            )}

            {ver.proposed_program && (
              <div className="research-warning-list">
                <div className="research-warning-item">
                  ⏳ Proposed program (not approved): status{" "}
                  <strong>{String(ver.proposed_program.status).toUpperCase()}</strong>,{" "}
                  {ver.proposed_program.cutting_moves ?? 0} cutting moves,{" "}
                  {ver.proposed_program.violations ?? 0} violations
                  {ver.proposed_program.removed_volume_mm3 !== undefined &&
                    `, ${Number(ver.proposed_program.removed_volume_mm3).toFixed(0)} mm³ removed`}
                  . {ver.proposed_program.note}
                </div>
              </div>
            )}

            {(ver.violations?.length || ver.potential_collisions?.length) ? (
              <div className="research-warning-list">
                {[...(ver.violations || []), ...(ver.potential_collisions || [])]
                  .slice(0, 8)
                  .map((v, i) => (
                    <div key={i} className="research-warning-item">
                      Line {v.line}: {v.type} — {v.detail}
                    </div>
                  ))}
              </div>
            ) : null}

            {(ver.unmachined_features || []).slice(0, 6).map((u, i) => (
              <div key={`un-${i}`} className="research-warning-item">
                ⛔ {u.name || `Feature ${u.feature_id}`}: {u.detail}
              </div>
            ))}
            {(ver.overcut || []).map((o, i) => (
              <div key={`oc-${i}`} className="research-warning-item">
                ⚠️ Overcut: {o.area_mm2} mm² outside the intended features ({o.detail})
              </div>
            ))}

            <p className="table-caption">
              {ver.disclaimer}
            </p>
            <ul className="research-assumption-list">
              {(ver.checks_not_completed || []).map((c, i) => (
                <li key={i}>Not simulated: {c}</li>
              ))}
            </ul>
          </>
        ) : (
          <p>
            Verification unavailable{ver?.error ? `: ${ver.error}` : "."}
          </p>
        )}
      </div>

      {/* ---------------- Human in the loop ---------------- */}
      <div className="about-section">
        <h3>Expert Review &amp; Correction Dataset</h3>
        <p>
          Corrections are stored with the model checksum, geometry and timestamp as
          <strong> unverified</strong> records. The live model is never retrained
          automatically; promotion happens only through the documented retraining
          workflow.
        </p>

        <div className="feedback-form">
          <label className="feedback-field">
            <span>Feature</span>
            <select
              value={featureId ?? ""}
              onChange={(e) => setFeatureId(Number(e.target.value))}
            >
              {result.features.slice(0, 200).map((f) => (
                <option key={f.id} value={f.id}>
                  #{f.id} {f.name} ({f.confidence.toFixed(2)})
                </option>
              ))}
            </select>
          </label>

          <label className="feedback-field">
            <span>Correct class</span>
            <select
              value={correctedClass}
              onChange={(e) => setCorrectedClass(Number(e.target.value))}
            >
              {CLASS_NAMES.map((n, idx) => (
                <option key={idx} value={idx}>
                  {idx} — {n}
                </option>
              ))}
            </select>
          </label>

          <label className="feedback-field feedback-note">
            <span>Note</span>
            <input
              type="text"
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="Why is the prediction wrong?"
            />
          </label>

          <button
            type="button"
            className="btn-secondary btn-sm"
            onClick={handleSubmit}
            disabled={submitting || !selected}
          >
            {submitting ? "Recording…" : "Record correction"}
          </button>
        </div>

        {feedbackMsg && <p className="feedback-ok">{feedbackMsg}</p>}
        {feedbackErr && <p className="feedback-err">{feedbackErr}</p>}

        {summary && (
          <p className="table-caption">
            Stored corrections: {summary.count}
            {summary.model_versions.length > 0
              ? ` (model ${summary.model_versions.join(", ")})`
              : ""}
          </p>
        )}
      </div>
    </div>
  );
};
