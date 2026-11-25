import React from "react";

interface HeaderProps {
  theme: "dark" | "light";
  onToggleTheme: () => void;
  onReset: () => void;
  hasResult: boolean;
}

export const Header: React.FC<HeaderProps> = ({
  theme,
  onToggleTheme,
  onReset,
  hasResult,
}) => {
  return (
    <header className="app-header">
      <div className="header-brand">
        <div className="brand-logo" onClick={onReset} style={{ cursor: "pointer" }}>
          <span className="logo-icon">⚙</span>
          <div className="brand-text">
            <h1>CNC-AI <span className="brand-subtitle">CAM Studio</span></h1>
            <span className="prototype-badge">RESEARCH PROTOTYPE</span>
          </div>
        </div>
      </div>

      <div className="header-actions">
        {hasResult && (
          <button className="btn-secondary btn-sm" onClick={onReset} title="Analyze another CAD model">
            ← Upload New Part
          </button>
        )}
        <button
          className="theme-toggle-btn"
          onClick={onToggleTheme}
          aria-label="Toggle light/dark theme"
          title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
        >
          {theme === "dark" ? "☀️ Light" : "🌙 Dark"}
        </button>
      </div>
    </header>
  );
};
