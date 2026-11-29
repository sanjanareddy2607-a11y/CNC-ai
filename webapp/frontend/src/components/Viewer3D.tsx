import React, { useEffect, useRef, useState, useMemo } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { MeshData, ToolpathData, FeatureItem } from "../types";

interface Viewer3DProps {
  mesh: MeshData;
  toolpath: ToolpathData;
  /** Which program the animated toolpath came from. "proposed" means the
   *  operations are not approved for cutting; the viewer says so on screen. */
  toolpathRole?: "approved" | "proposed" | "none";
  features: FeatureItem[];
  selectedFeatureId: number | null;
  onSelectFeature: (id: number | null) => void;
  isolatedFeatureId: number | null;
  onToggleIsolate: (id: number | null) => void;
}

// Okabe-Ito Color Palette (Colorblind safe)
export const OKABE_ITO = {
  through_hole: "#0072B2",      // Blue
  blind_hole: "#56B4E9",        // Sky Blue
  rectangular_pocket: "#009E73",// Bluish Green
  skipped_other: "#E69F00",     // Orange
  review_flagged: "#D55E00",    // Vermilion
  stock_surface: "#8A9099",     // Neutral Slate
};

export function getFeatureColor(classId: number, isFlagged: boolean): string {
  if (isFlagged) return OKABE_ITO.review_flagged;
  if (classId === 1) return OKABE_ITO.through_hole;
  if (classId === 12) return OKABE_ITO.blind_hole;
  if (classId === 14) return OKABE_ITO.rectangular_pocket;
  if (classId === 24) return OKABE_ITO.stock_surface;
  return OKABE_ITO.skipped_other;
}

export const Viewer3D: React.FC<Viewer3DProps> = ({
  mesh,
  toolpath,
  toolpathRole = "approved",
  features,
  selectedFeatureId,
  onSelectFeature,
  isolatedFeatureId,
  onToggleIsolate,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);

  // Viewer options state
  const [showToolpath, setShowToolpath] = useState(true);
  const [transparentStock, setTransparentStock] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [animProgress, setAnimProgress] = useState(0); // 0 to 1
  const [playbackSpeed, setPlaybackSpeed] = useState(1); // 0.5x .. 4x
  const [hoveredInfo, setHoveredInfo] = useState<string | null>(null);

  // Playback is possible only when the generated program contains cutting moves.
  const hasToolpath = toolpath.cuts.length > 0;

  // Toolpath segments cache
  const toolpathPoints = useMemo(() => {
    const pts: THREE.Vector3[] = [];
    toolpath.cuts.forEach((seg) => {
      pts.push(new THREE.Vector3(seg[0][0], seg[0][1], seg[0][2]));
      pts.push(new THREE.Vector3(seg[1][0], seg[1][1], seg[1][2]));
    });
    return pts;
  }, [toolpath]);

  // Map face index to feature
  const faceToFeatureMap = useMemo(() => {
    const map = new Map<number, FeatureItem>();
    features.forEach((feat) => {
      feat.faces.forEach((fi) => {
        map.set(fi, feat);
      });
    });
    return map;
  }, [features]);

  // Initialize Three.js scene
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth;
    const height = container.clientHeight;

    // Scene
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x13171f);
    sceneRef.current = scene;

    // Camera with +Z as UP vector (strictly CAD oriented, no rotation)
    const camera = new THREE.PerspectiveCamera(45, width / height, 1, 3000);
    camera.up.set(0, 0, 1);
    cameraRef.current = camera;

    // Renderer
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // Orbit Controls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controlsRef.current = controls;

    // Lights
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
    scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.8);
    dirLight1.position.set(200, 200, 400);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0xffffff, 0.4);
    dirLight2.position.set(-200, -200, 300);
    scene.add(dirLight2);

    // Coordinate Axes Helper (X=Red, Y=Green, Z=Blue)
    const axesHelper = new THREE.AxesHelper(30);
    axesHelper.position.set(0, 0, 0);
    scene.add(axesHelper);

    // Initial Camera position
    const { x_size, y_size, z_size } = mesh.bounds;
    const maxDim = Math.max(x_size, y_size, z_size, 50);
    camera.position.set(x_size * 0.5 - maxDim * 1.5, y_size * 0.5 - maxDim * 1.5, maxDim * 1.8);
    controls.target.set(x_size * 0.5, y_size * 0.5, z_size * 0.5);
    controls.update();

    // Render loop
    let animId: number;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    // Resize observer
    const handleResize = () => {
      if (!container || !renderer || !camera) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", handleResize);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", handleResize);
      renderer.dispose();
      controls.dispose();
    };
  }, [mesh.bounds]);

  // Build Meshes & Toolpaths in Scene
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;

    // Clear previous CAD & Toolpath objects (preserve lights and axes)
    const toRemove: THREE.Object3D[] = [];
    scene.children.forEach((child) => {
      if (child.name === "cad_group" || child.name === "toolpath_group" || child.name === "tool_marker") {
        toRemove.push(child);
      }
    });
    toRemove.forEach((obj) => scene.remove(obj));

    // 1. Build CAD Face Meshes
    const cadGroup = new THREE.Group();
    cadGroup.name = "cad_group";

    mesh.faces.forEach((f) => {
      if (f.vertices.length === 0 || f.indices.length === 0) return;

      const feat = faceToFeatureMap.get(f.face_index);
      const isFlagged = feat ? feat.review_flags.length > 0 : false;
      const isSelected = feat ? feat.id === selectedFeatureId : false;
      const isIsolated = isolatedFeatureId !== null;
      const isThisIsolated = feat ? feat.id === isolatedFeatureId : false;

      // Handle isolation visibility
      if (isIsolated && !isThisIsolated) {
        return; // Skip rendering non-isolated faces
      }

      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.Float32BufferAttribute(f.vertices, 3));
      geom.setIndex(f.indices);
      geom.computeVertexNormals();

      let hexColor = feat
        ? getFeatureColor(feat.class, isFlagged)
        : OKABE_ITO.stock_surface;

      if (isSelected) {
        hexColor = "#FFD700"; // Bright Gold highlight
      }

      const opacity = transparentStock && !feat ? 0.35 : 0.95;
      const isTransparent = opacity < 0.9;

      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(hexColor),
        roughness: 0.35,
        metalness: 0.15,
        side: THREE.DoubleSide,
        transparent: isTransparent,
        opacity: opacity,
      });

      const faceMesh = new THREE.Mesh(geom, mat);
      faceMesh.userData = {
        faceIndex: f.face_index,
        feature: feat,
      };

      cadGroup.add(faceMesh);
    });

    scene.add(cadGroup);

    // 2. Build Toolpath Lines
    if (showToolpath) {
      const tpGroup = new THREE.Group();
      tpGroup.name = "toolpath_group";

      // Cuts (G1) - Bright Cyan
      if (toolpath.cuts.length > 0) {
        const cutPositions: number[] = [];
        toolpath.cuts.forEach((seg) => {
          cutPositions.push(seg[0][0], seg[0][1], seg[0][2]);
          cutPositions.push(seg[1][0], seg[1][1], seg[1][2]);
        });
        const cutGeom = new THREE.BufferGeometry();
        cutGeom.setAttribute("position", new THREE.Float32BufferAttribute(cutPositions, 3));
        const cutMat = new THREE.LineBasicMaterial({
          color: 0x00ffff,
          linewidth: 2,
        });
        const cutLines = new THREE.LineSegments(cutGeom, cutMat);
        tpGroup.add(cutLines);
      }

      // Rapids (G0) - Dim Amber Dashed
      if (toolpath.rapids.length > 0) {
        const rapidPositions: number[] = [];
        toolpath.rapids.forEach((seg) => {
          rapidPositions.push(seg[0][0], seg[0][1], seg[0][2]);
          rapidPositions.push(seg[1][0], seg[1][1], seg[1][2]);
        });
        const rapidGeom = new THREE.BufferGeometry();
        rapidGeom.setAttribute("position", new THREE.Float32BufferAttribute(rapidPositions, 3));
        const rapidMat = new THREE.LineDashedMaterial({
          color: 0xffaa00,
          dashSize: 3,
          gapSize: 2,
          opacity: 0.5,
          transparent: true,
        });
        const rapidLines = new THREE.LineSegments(rapidGeom, rapidMat);
        rapidLines.computeLineDistances();
        tpGroup.add(rapidLines);
      }

      scene.add(tpGroup);

      // Tool marker (Cylindrical cutter indicator)
      const cutterGeom = new THREE.CylinderGeometry(3, 3, 15, 16);
      cutterGeom.rotateX(Math.PI / 2); // Orient along Z
      const cutterMat = new THREE.MeshStandardMaterial({
        color: 0xff3366,
        roughness: 0.2,
      });
      const cutterMesh = new THREE.Mesh(cutterGeom, cutterMat);
      cutterMesh.name = "tool_marker";

      if (toolpathPoints.length > 0) {
        cutterMesh.position.copy(toolpathPoints[0]);
      }
      scene.add(cutterMesh);
    }
  }, [
    mesh,
    toolpath,
    selectedFeatureId,
    isolatedFeatureId,
    transparentStock,
    showToolpath,
    faceToFeatureMap,
    toolpathPoints,
  ]);

  // A different part must not inherit the previous animation position or play
  // state: the marker would otherwise jump into the new toolpath at an old
  // fraction of its length.
  useEffect(() => {
    setIsPlaying(false);
    setAnimProgress(0);
  }, [toolpath]);

  // Toolpath Animation Scrub / Play
  useEffect(() => {
    let intervalId: any;
    if (isPlaying && toolpathPoints.length > 0) {
      intervalId = setInterval(() => {
        setAnimProgress((prev) => {
          const next = prev + 0.005 * playbackSpeed;
          if (next >= 1) {
            setIsPlaying(false);
            return 1;
          }
          return next;
        });
      }, 30);
    }
    return () => clearInterval(intervalId);
  }, [isPlaying, toolpathPoints, playbackSpeed]);

  // Update Tool Marker Position on Progress change
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || toolpathPoints.length === 0) return;
    const marker = scene.getObjectByName("tool_marker");
    if (!marker) return;

    const totalPts = toolpathPoints.length;
    const targetIdx = Math.min(Math.floor(animProgress * totalPts), totalPts - 1);
    marker.position.copy(toolpathPoints[targetIdx]);
  }, [animProgress, toolpathPoints]);

  // Reset Camera View
  const handleResetView = () => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;
    const { x_size, y_size, z_size } = mesh.bounds;
    const maxDim = Math.max(x_size, y_size, z_size, 50);
    camera.position.set(x_size * 0.5 - maxDim * 1.5, y_size * 0.5 - maxDim * 1.5, maxDim * 1.8);
    controls.target.set(x_size * 0.5, y_size * 0.5, z_size * 0.5);
    controls.update();
  };

  return (
    <div className="viewer-panel">
      {/* 3D Viewport */}
      <div className="canvas-wrapper" ref={containerRef}>
        {/* Hover Tooltip Overlay */}
        {hoveredInfo && (
          <div className="viewer-tooltip">
            {hoveredInfo}
          </div>
        )}
      </div>

      {/* Viewer Toolbar Controls */}
      <div className="viewer-controls-bar">
        <div className="control-group">
          <button
            type="button"
            className="btn-viewer"
            onClick={handleResetView}
            title="Reset to default isometric view"
          >
            🎯 Reset View
          </button>
          <button
            type="button"
            className={`btn-viewer ${transparentStock ? "active" : ""}`}
            onClick={() => setTransparentStock(!transparentStock)}
            title="Toggle stock workpiece transparency"
          >
            🧊 Transparent Stock
          </button>
          <button
            type="button"
            className={`btn-viewer ${showToolpath ? "active" : ""}`}
            onClick={() => setShowToolpath(!showToolpath)}
            title="Toggle Strategy D CNC toolpath overlay"
          >
            📍 {showToolpath ? "Hide Toolpath" : "Show Toolpath"}
          </button>
          {isolatedFeatureId !== null && (
            <button
              type="button"
              className="btn-viewer active"
              onClick={() => onToggleIsolate(null)}
              title="Show all workpiece faces"
            >
              👁️ Show All Faces
            </button>
          )}
        </div>

        {/* Toolpath Animation Play/Scrub Controls */}
        {showToolpath && hasToolpath && toolpathRole === "proposed" && (
          <span className="anim-note anim-note-warning">
            ▶️ Animating the <strong>PROPOSED</strong> program (not approved for cutting).
            Approve operations to animate the executable program instead.
          </span>
        )}
        {showToolpath && hasToolpath && (
          <div className="anim-control-group">
            <button
              type="button"
              className="btn-play-pause"
              onClick={() => setIsPlaying(!isPlaying)}
              title={isPlaying ? "Pause simulation" : "Play simulation"}
            >
              {isPlaying ? "⏸️" : "▶️"}
            </button>
            <button
              type="button"
              className="btn-viewer"
              onClick={() => {
                setIsPlaying(false);
                setAnimProgress(0);
              }}
              title="Stop the simulation and return the tool to the start of the program"
            >
              ⏮️ Reset
            </button>
            <input
              type="range"
              min="0"
              max="1"
              step="0.001"
              value={animProgress}
              onChange={(e) => {
                setIsPlaying(false);
                setAnimProgress(parseFloat(e.target.value));
              }}
              className="anim-slider"
              title="Scrub toolpath timeline"
            />
            <span className="anim-pct">
              {(animProgress * 100).toFixed(0)}%
            </span>
            <select
              className="anim-speed"
              value={playbackSpeed}
              onChange={(e) => setPlaybackSpeed(parseFloat(e.target.value))}
              title="Playback speed"
            >
              {[0.5, 1, 2, 4].map((s) => (
                <option key={s} value={s}>
                  {s}×
                </option>
              ))}
            </select>
          </div>
        )}
        {(!showToolpath || !hasToolpath) && (
          <span className="anim-note">
            {!showToolpath
              ? "Toolpath overlay hidden."
              : "No toolpath to animate: neither the executable program nor a proposed program contains cutting moves for this part, so playback is disabled rather than animating an invented path."}
          </span>
        )}
      </div>

      {/* Okabe-Ito Color Legend */}
      <div className="viewer-legend">
        <div className="legend-item">
          <span className="color-box" style={{ background: OKABE_ITO.through_hole }} />
          <span>Through Hole</span>
        </div>
        <div className="legend-item">
          <span className="color-box" style={{ background: OKABE_ITO.blind_hole }} />
          <span>Blind Hole</span>
        </div>
        <div className="legend-item">
          <span className="color-box" style={{ background: OKABE_ITO.rectangular_pocket }} />
          <span>Rectangular Pocket</span>
        </div>
        <div className="legend-item">
          <span className="color-box" style={{ background: OKABE_ITO.skipped_other }} />
          <span>Other / Skipped</span>
        </div>
        <div className="legend-item">
          <span className="color-box" style={{ background: OKABE_ITO.review_flagged }} />
          <span>Review Flagged</span>
        </div>
        <div className="legend-item">
          <span className="color-box" style={{ background: OKABE_ITO.stock_surface }} />
          <span>Stock Surface</span>
        </div>
      </div>
    </div>
  );
};
