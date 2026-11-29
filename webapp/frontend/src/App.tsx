import React, { useState, useEffect } from "react";
import { Header } from "./components/Header";
import { Footer } from "./components/Footer";
import { UploadSection } from "./components/UploadSection";
import { Viewer3D } from "./components/Viewer3D";
import { FeaturesTab } from "./components/FeaturesTab";
import { PlanTab } from "./components/PlanTab";
import { GcodeTab } from "./components/GcodeTab";
import { AboutTab } from "./components/AboutTab";
import { ResearchTab } from "./components/ResearchTab";
import type { AnalysisResponse } from "./types";
import { analyzeCAD, approveFeature } from "./api";

export const App: React.FC = () => {
  // Theme state
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    return (localStorage.getItem("cnc_theme") as "dark" | "light") || "dark";
  });

  // Tool change time (stored in localStorage)
  const [toolChangeS, setToolChangeS] = useState<number>(() => {
    const saved = localStorage.getItem("cnc_tool_change_s");
    return saved ? parseFloat(saved) : 1.2;
  });

  // Analysis result state
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [loadingStage, setLoadingStage] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [approving, setApproving] = useState(false);
  const [approvalError, setApprovalError] = useState<string | null>(null);

  // Tab & Selection state
  const [activeTab, setActiveTab] = useState<
    "features" | "plan" | "gcode" | "research" | "about"
  >("features");
  const [selectedFeatureId, setSelectedFeatureId] = useState<number | null>(null);
  const [isolatedFeatureId, setIsolatedFeatureId] = useState<number | null>(null);

  // Persist theme
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("cnc_theme", theme);
  }, [theme]);

  // Persist tool change time
  const handleToolChangeSChange = (val: number) => {
    setToolChangeS(val);
    localStorage.setItem("cnc_tool_change_s", val.toString());
  };

  const handleToggleTheme = () => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  };

  const handleReset = () => {
    setResult(null);
    setError(null);
    setSelectedFeatureId(null);
    setIsolatedFeatureId(null);
  };

  // Run analysis pipeline
  const handleAnalyze = async (file?: File, sampleId?: string, tcTime?: number) => {
    setIsLoading(true);
    setError(null);
    setSelectedFeatureId(null);
    setIsolatedFeatureId(null);

    const stages = [
      "Reading STEP CAD geometry & topology...",
      "Extracting B-Rep boundary faces and building graph...",
      "Running Graph Neural Network (GNN) inference...",
      "Clustering faces into discrete manufacturing features...",
      "Planning operations and optimizing TSP cutting sequence...",
      "Tessellating 3D surface mesh & writing G-code...",
    ];

    let stageIdx = 0;
    setLoadingStage(stages[0]);
    const timer = setInterval(() => {
      stageIdx = (stageIdx + 1) % stages.length;
      setLoadingStage(stages[stageIdx]);
    }, 1800);

    try {
      const data = await analyzeCAD(file, sampleId, tcTime ?? toolChangeS);
      setResult(data);
      setActiveTab("features");
    } catch (err: any) {
      setError(err.message || "Failed to analyze the CAD model.");
    } finally {
      clearInterval(timer);
      setIsLoading(false);
    }
  };

  // Expert approval / rejection of a proposed operation. The backend rebuilds the
  // program, toolpath, twin and Pareto front from the same cached geometry, so the
  // analysis does not have to be re-run.
  const handleApproval = async (
    featureIds: number[],
    decision: "approve" | "reject"
  ) => {
    if (!result) return;
    setApproving(true);
    setApprovalError(null);
    try {
      const data = await approveFeature(result.gcode.job_id, featureIds, decision);
      setResult(data);
    } catch (err: any) {
      setApprovalError(err.message || "The approval could not be recorded.");
    } finally {
      setApproving(false);
    }
  };

  // Export JSON Report (W8 extras)
  const handleExportJson = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${result.part.file_name.replace(".step", "")}_report.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Print Report (W8 extras)
  const handlePrint = () => {
    window.print();
  };

  return (
    <div className={`app-root ${theme}`}>
      <Header
        theme={theme}
        onToggleTheme={handleToggleTheme}
        onReset={handleReset}
        hasResult={result !== null}
      />

      <main className="app-main">
        {/* Loading State */}
        {isLoading && (
          <div className="state-overlay">
            <div className="spinner-large" />
            <h3>Processing CAD Geometry</h3>
            <p className="loading-stage-text">{loadingStage}</p>
            <span className="loading-subhint">
              This typically takes 4 to 8 seconds depending on face count.
            </span>
          </div>
        )}

        {/* Error State */}
        {error && !isLoading && (
          <div className="error-card">
            <div className="error-icon">❌</div>
            <h3>Analysis Encountered an Issue</h3>
            <p className="error-msg">{error}</p>
            <div className="error-actions">
              <button className="btn-primary" onClick={handleReset}>
                Try Another Part
              </button>
            </div>
          </div>
        )}

        {/* Home / Upload Screen */}
        {!result && !isLoading && !error && (
          <UploadSection
            onAnalyze={handleAnalyze}
            isLoading={isLoading}
            toolChangeS={toolChangeS}
            onToolChangeSChange={handleToolChangeSChange}
          />
        )}

        {/* Results Screen */}
        {result && !isLoading && (
          <div className="results-container">
            {/* Top Results Meta Bar */}
            <div className="results-header-bar">
              <div className="part-meta">
                <h2>{result.part.file_name}</h2>
                <div className="meta-pills">
                  <span className="meta-pill">
                    📦 Stock: {result.part.stock_size.x} × {result.part.stock_size.y} × {result.part.stock_size.z} mm
                  </span>
                  <span className="meta-pill">
                    📐 {result.part.face_count} Faces
                  </span>
                  <span className="meta-pill">
                    🎯 {result.summary.found} Features ({result.summary.machined} Machined)
                  </span>
                  <span className="meta-pill">
                    ⏱️ Processed in {result.part.elapsed_s}s
                  </span>
                </div>
              </div>

              <div className="results-actions">
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  onClick={handleExportJson}
                  title="Download full JSON analysis report"
                >
                  📥 Export JSON
                </button>
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  onClick={handlePrint}
                  title="Print friendly report view"
                >
                  🖨️ Print Report
                </button>
              </div>
            </div>

            {/* Split Screen: Left = 3D Viewer, Right = Navigation Tabs */}
            <div className="results-split-view">
              {/* Left Column: 3D Interactive Canvas */}
              <div className="viewer-column">
                <Viewer3D
                  mesh={result.mesh}
                  toolpath={
                    result.toolpath?.cuts?.length
                      ? result.toolpath
                      : result.toolpath_proposed ?? {
                          rapids: [],
                          cuts: [],
                          rapid_count: 0,
                          cut_count: 0,
                        }
                  }
                  toolpathRole={result.toolpath_source ?? "none"}
                  features={result.features}
                  selectedFeatureId={selectedFeatureId}
                  onSelectFeature={setSelectedFeatureId}
                  isolatedFeatureId={isolatedFeatureId}
                  onToggleIsolate={setIsolatedFeatureId}
                />
              </div>

              {/* Right Column: Tabbed Information Panel */}
              <div className="details-column">
                {/* Tabs Navigation Header */}
                <div className="tabs-nav">
                  <button
                    className={`tab-btn ${activeTab === "features" ? "active" : ""}`}
                    onClick={() => setActiveTab("features")}
                  >
                    Features ({result.summary.found})
                  </button>
                  <button
                    className={`tab-btn ${activeTab === "plan" ? "active" : ""}`}
                    onClick={() => setActiveTab("plan")}
                  >
                    Strategy Plan
                  </button>
                  <button
                    className={`tab-btn ${activeTab === "gcode" ? "active" : ""}`}
                    onClick={() => setActiveTab("gcode")}
                  >
                    G-Code ({result.gcode.line_count}L)
                  </button>
                  <button
                    className={`tab-btn ${activeTab === "research" ? "active" : ""}`}
                    onClick={() => setActiveTab("research")}
                  >
                    Research Lab
                  </button>
                  <button
                    className={`tab-btn ${activeTab === "about" ? "active" : ""}`}
                    onClick={() => setActiveTab("about")}
                  >
                    About &amp; Research
                  </button>
                </div>

                {/* Tab Contents */}
                <div className="tab-body">
                  {activeTab === "features" && (
                    <FeaturesTab
                      features={result.features}
                      summary={result.summary}
                      selectedFeatureId={selectedFeatureId}
                      onSelectFeature={setSelectedFeatureId}
                      isolatedFeatureId={isolatedFeatureId}
                      onToggleIsolate={setIsolatedFeatureId}
                      onApproval={handleApproval}
                      approving={approving}
                      approvalError={approvalError}
                    />
                  )}
                  {activeTab === "plan" && (
                    <PlanTab
                      strategies={result.strategies}
                      toolChangeS={toolChangeS}
                      onToolChangeSChange={handleToolChangeSChange}
                      setup={result.setup_summary}
                    />
                  )}
                  {activeTab === "gcode" && (
                    <GcodeTab
                      gcode={result.gcode}
                      strategies={result.strategies}
                      verification={result.verification}
                    />
                  )}
                  {activeTab === "research" && <ResearchTab result={result} />}
                  {activeTab === "about" && <AboutTab />}
                </div>
              </div>
            </div>
          </div>
        )}
      </main>

      <Footer />
    </div>
  );
};

export default App;
