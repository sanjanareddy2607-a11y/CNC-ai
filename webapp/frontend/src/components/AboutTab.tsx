import React, { useEffect, useState } from "react";
import type { PaperStats } from "../types";
import { fetchPaperStats } from "../api";

export const AboutTab: React.FC = () => {
  const [stats, setStats] = useState<PaperStats | null>(null);

  useEffect(() => {
    fetchPaperStats()
      .then((data) => setStats(data))
      .catch((err) => console.warn("Could not load paper stats:", err));
  }, []);

  return (
    <div className="tab-pane about-tab">
      <div className="about-section">
        <h3>About the CNC-AI Research Pipeline</h3>
        <p>
          This application connects directly to a verified end-to-end CAD-to-CNC pipeline developed for peer-reviewed IEEE research. It translates boundary representation (B-Rep) solids into hierarchical face-adjacency graphs, uses a trained Graph Neural Network (GNN) to predict manufacturing classes, performs geometric clustering into discrete machining features, applies Travelling Salesperson Problem (TSP) sequencing, and outputs Haas-compatible G-code.
        </p>
      </div>

      <div className="about-section">
        <h4>Machine Tool &amp; Cutting Reference</h4>
        <div className="spec-table">
          <div className="spec-row">
            <span className="spec-name">Reference Machine Class:</span>
            <span className="spec-val">{stats?.reference_machine || "Haas VF-2 Class VMC"}</span>
          </div>
          <div className="spec-row">
            <span className="spec-name">Maximum Spindle Speed:</span>
            <span className="spec-val">{stats?.max_spindle_rpm || 8100} RPM</span>
          </div>
          <div className="spec-row">
            <span className="spec-name">Reference Rapid Speed:</span>
            <span className="spec-val">{stats?.assumed_rapid_traverse_mm_min || 5000} mm/min</span>
          </div>
          <div className="spec-row">
            <span className="spec-name">Model Dataset:</span>
            <span className="spec-val">{stats?.dataset || "MFCAD++ (hierarchical face graphs)"}</span>
          </div>
          <div className="spec-row">
            <span className="spec-name">Cutting Tool Library:</span>
            <span className="spec-val">Center drills, high-speed steel twist drills, carbide end mills</span>
          </div>
        </div>
      </div>

      {/* Verified Research Benchmark Strategies Table (from results/paper_tables) */}
      {stats?.strategies_table && stats.strategies_table.length > 0 && (
        <div className="about-section">
          <h4>Empirical Benchmark Comparison (Paper Table 5)</h4>
          <p className="table-caption">
            Verified experimental results across the 12-part benchmark suite comparing tool changes, XY travel distance, and cycle times:
          </p>
          <div className="table-responsive">
            <table className="benchmark-table">
              <thead>
                <tr>
                  <th>Part</th>
                  <th>Features</th>
                  <th>Strat A Changes</th>
                  <th>Strat A Travel</th>
                  <th>Strat D Changes</th>
                  <th>Strat D Travel</th>
                  <th>Strat D Time (1.2s)</th>
                </tr>
              </thead>
              <tbody>
                {stats.strategies_table.map((row, idx) => (
                  <tr key={idx}>
                    <td><strong>{row.part}</strong></td>
                    <td>{row.gt_features}</td>
                    <td>{row.A_changes}</td>
                    <td>{row.A_travel?.toFixed ? row.A_travel.toFixed(1) : row.A_travel} mm</td>
                    <td className="highlight-cell">{row.D_changes}</td>
                    <td>{row.D_travel?.toFixed ? row.D_travel.toFixed(1) : row.D_travel} mm</td>
                    <td className="highlight-cell">{row["D_t1.2"]?.toFixed ? row["D_t1.2"].toFixed(2) : row["D_t1.2"]} min</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="about-section">
        <h4>Scope &amp; Deliberate Limitations</h4>
        <ul>
          <li><strong>Orientation:</strong> Workpiece features must be accessible from the top (+Z approach direction). Side or multi-axis setups require separate fixturing setups not handled in this version.</li>
          <li><strong>Supported Classes:</strong> Through holes, blind holes, and rectangular pockets. Unsupported features are gracefully reported as SKIPPED.</li>
          <li><strong>Zero Overwrite Policy:</strong> Research weights and frozen datasets are read-only and preserved permanently.</li>
        </ul>
      </div>
    </div>
  );
};
