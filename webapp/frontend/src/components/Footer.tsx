import React from "react";

export const Footer: React.FC = () => {
  return (
    <footer className="app-footer">
      <div className="footer-content">
        <p className="disclaimer-text">
          <strong>Mandatory Safety Disclaimer:</strong> Research prototype. G-code is verified in simulation only and has not been cut on a physical machine. It contains no tool-length offsets and assumes 6061-T6 aluminium. A qualified person must review it before cutting.
        </p>
      </div>
    </footer>
  );
};
