# Frontend Dependencies Documentation

This document records all npm packages installed in `webapp/frontend/` and the exact rationale for each, as required by the system specification.

| Package | Version | Purpose / Rationale |
|---|---|---|
| `react` | ^19.x | Core UI library for rendering component hierarchy, state management, and user interaction. |
| `react-dom` | ^19.x | DOM renderer for React web application. |
| `three` | ^0.174.x | WebGL 3D graphics library for rendering CAD triangle mesh, axis indicators, and CNC toolpath lines. |
| `@types/three` | ^0.174.x | TypeScript type definitions for Three.js. |
| `@react-three/fiber` | ^8.x / ^9.x | Declarative React wrapper for Three.js scene graph, canvas, and camera controls. |
| `@react-three/drei` | ^9.x | Helper components for R3F (OrbitControls, GizmoViewHelper, Line, Text). |
| `recharts` | ^2.x | Lightweight SVG charting library for Strategy A-D performance comparison bar charts. |
| `vite` | ^6.x / ^8.x | Modern frontend development server and production bundler. |
| `typescript` | ~5.x / ~6.x | Static type checker for reliable front-end code. |
| `@vitejs/plugin-react` | ^4.x / ^6.x | Vite plugin providing fast HMR and React JSX transformation. |

No unauthorized third-party libraries or external dependencies are installed. All styling is implemented using clean, modern CSS modules and responsive CSS variables.
