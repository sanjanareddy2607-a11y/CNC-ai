import React, { useState, useRef, useEffect } from "react";
import type { SamplePart } from "../types";
import { fetchSamples } from "../api";

interface UploadSectionProps {
  onAnalyze: (file?: File, sampleId?: string, toolChangeS?: number) => void;
  isLoading: boolean;
  toolChangeS: number;
  onToolChangeSChange: (s: number) => void;
}

export const UploadSection: React.FC<UploadSectionProps> = ({
  onAnalyze,
  isLoading,
  toolChangeS,
  onToolChangeSChange,
}) => {
  const [samples, setSamples] = useState<SamplePart[]>([]);
  const [isDragOver, setIsDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetchSamples()
      .then((data) => setSamples(data))
      .catch((err) => console.warn("Failed to load sample parts catalog:", err));
  }, []);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      handleFileSelected(file);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileSelected(e.target.files[0]);
    }
  };

  const handleFileSelected = (file: File) => {
    const ext = file.name.substring(file.name.lastIndexOf(".")).toLowerCase();
    if (ext !== ".step" && ext !== ".stp") {
      alert("Invalid format: Please select a valid STEP file (.step or .stp).");
      return;
    }
    setSelectedFile(file);
    onAnalyze(file, undefined, toolChangeS);
  };

  const handleSelectSample = (sampleId: string) => {
    setSelectedFile(null);
    onAnalyze(undefined, sampleId, toolChangeS);
  };

  return (
    <div className="upload-container">
      <div className="hero-banner">
        <h2>Automated CAD Feature Recognition &amp; CNC Process Planning</h2>
        <p className="hero-desc">
          Upload any engineering CAD model (STEP) to recognize holes, pockets, and complex intersecting geometry using our trained Graph Neural Network. View 3D face segmentations, compare 4 operation sequencing strategies, and download simulation-verified Haas-compatible CNC G-code.
        </p>
        <div className="privacy-pill">
          🔒 <strong>100% Local Processing</strong> — CAD geometry never leaves your local machine.
        </div>
      </div>

      <div className="upload-grid">
        {/* Drag and Drop Zone */}
        <div
          className={`dropzone ${isDragOver ? "drag-over" : ""} ${isLoading ? "disabled" : ""}`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => !isLoading && fileInputRef.current?.click()}
        >
          <input
            type="file"
            ref={fileInputRef}
            onChange={handleFileChange}
            accept=".step,.stp"
            style={{ display: "none" }}
            disabled={isLoading}
          />
          <div className="dropzone-icon">📁</div>
          <h3>{selectedFile ? selectedFile.name : "Choose or drag a STEP file"}</h3>
          <p className="dropzone-hint">Supports .step and .stp files up to 25 MB</p>
          <button className="btn-primary" type="button" disabled={isLoading}>
            Browse Computer
          </button>
        </div>

        {/* Assumptions Box */}
        <div className="assumptions-card">
          <h4>Engineering Assumptions &amp; Scope</h4>
          <ul>
            <li><strong>Units:</strong> Millimetres (mm)</li>
            <li><strong>Workpiece:</strong> Single solid prismatic block, +Z tool approach</li>
            <li><strong>Material:</strong> Aluminium 6061-T6 tooling parameters</li>
            <li><strong>Supported Features:</strong> Through holes, blind holes, rectangular pockets</li>
            <li><strong>Spindle Constraint:</strong> Haas VF-2 class spindle (8,100 RPM maximum)</li>
            <li><strong>Rapid Traverse:</strong> 5,000 mm/min (estimated baseline)</li>
          </ul>

          <div className="tool-change-control">
            <label htmlFor="tool-change-slider">
              <strong>Tool-Change Time Setting:</strong> {toolChangeS.toFixed(1)} s
            </label>
            <input
              id="tool-change-slider"
              type="range"
              min="0.5"
              max="30"
              step="0.5"
              value={toolChangeS}
              onChange={(e) => onToolChangeSChange(parseFloat(e.target.value))}
              disabled={isLoading}
            />
            <div className="preset-buttons">
              <span className="preset-label">Presets:</span>
              {[1.2, 3.0, 8.0, 15.0].map((val) => (
                <button
                  key={val}
                  type="button"
                  className={`preset-btn ${toolChangeS === val ? "active" : ""}`}
                  onClick={() => onToolChangeSChange(val)}
                  disabled={isLoading}
                >
                  {val}s
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Try a Sample Row */}
      <div className="samples-section">
        <div className="samples-header">
          <h3>Try a Verified Research Sample</h3>
          <p>Explore real engineering benchmarks and intersecting hole challenge parts</p>
        </div>

        <div className="samples-grid">
          {samples.map((s) => (
            <div
              key={s.id}
              className="sample-card"
              onClick={() => !isLoading && handleSelectSample(s.id)}
            >
              <div className="sample-card-top">
                <span className={`difficulty-badge ${s.difficulty.toLowerCase()}`}>
                  {s.difficulty}
                </span>
                <span className="sample-category">{s.category}</span>
              </div>
              <h4>{s.title}</h4>
              <p className="sample-desc">{s.description}</p>
              <div className="sample-card-bottom">
                <span
                  className="sample-feat-count"
                  title={s.expected_note ?? undefined}
                >
                  🎯 ~{s.expected_features} features
                </span>
                <button className="btn-sample-run" disabled={isLoading}>
                  Analyze Part →
                </button>
              </div>
              {s.expected_note && (
                <p className="sample-note">{s.expected_note}</p>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
