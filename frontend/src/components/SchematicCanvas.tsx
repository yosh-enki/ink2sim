import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AddablePartType,
  CircuitIR,
  ComponentNode,
  DcOpResult,
  ErcReport,
  NetNode,
  PIN_REGISTRY,
  pinGridAnchor,
  ToolMode,
} from "../types/circuit";
import { formatEngineeringValue } from "../utils/siUnits";
import { GRID_PX, SchematicSymbol } from "./symbols";

export interface PinTarget {
  kind: "pin";
  compId: string;
  slot: string;
  netId: string | null;
}

export interface NetTarget {
  kind: "net";
  netId: string;
}

export type WireConnectTarget = PinTarget | NetTarget;

export interface HoverInfo {
  kind: "net" | "component" | "idle";
  id?: string;
  label?: string;
  text: string;
}

export interface SchematicCanvasProps {
  ir: CircuitIR;
  toolMode: ToolMode;
  addPartType: AddablePartType;
  probedNets: string[];
  probedComponents: string[];
  traceColors: Record<string, string>;
  dcOp: DcOpResult | null;
  showDcLabels: boolean;
  ercReport: ErcReport | null;
  onToggleNetProbe: (netId: string) => void;
  onToggleComponentProbe: (compId: string) => void;
  onHoverInfo: (info: HoverInfo) => void;
  onMoveComponent: (compId: string, gx: number, gy: number) => void;
  onAddComponent: (partType: AddablePartType, gx: number, gy: number) => void;
  onConnectPins: (source: PinTarget, target: WireConnectTarget) => void;
  onDeleteComponent: (compId: string) => void;
  onRightClickComponent: (compId: string) => void;
  onRightClickNet: (netId: string) => void;
  onRightClickDiagnostic: (compId?: string, netId?: string) => void;
  svgRef?: React.RefObject<SVGSVGElement | null>;
}

interface ViewBoxState {
  x: number;
  y: number;
  w: number;
  h: number;
}

function computeFitViewBox(ir: CircuitIR): ViewBoxState {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const comp of ir.components) {
    const cx = comp.schematic_layout.gx * GRID_PX;
    const cy = comp.schematic_layout.gy * GRID_PX;
    minX = Math.min(minX, cx - GRID_PX * 1.5);
    minY = Math.min(minY, cy - GRID_PX * 1.5);
    maxX = Math.max(maxX, cx + GRID_PX * 1.5);
    maxY = Math.max(maxY, cy + GRID_PX * 1.5);
  }
  for (const net of ir.nets) {
    for (const poly of net.schematic_polylines) {
      for (const [gx, gy] of poly) {
        minX = Math.min(minX, gx * GRID_PX - GRID_PX);
        minY = Math.min(minY, gy * GRID_PX - GRID_PX);
        maxX = Math.max(maxX, gx * GRID_PX + GRID_PX);
        maxY = Math.max(maxY, gy * GRID_PX + GRID_PX);
      }
    }
  }

  if (!Number.isFinite(minX)) {
    return { x: -48, y: -48, w: 624, h: 480 };
  }
  const pad = GRID_PX * 1.25;
  return {
    x: minX - pad,
    y: minY - pad,
    w: Math.max(420, maxX - minX + pad * 2),
    h: Math.max(320, maxY - minY + pad * 2),
  };
}

function computeSameNetJunctionDots(net: NetNode): [number, number][] {
  const degree = new Map<string, { pt: [number, number]; count: number }>();
  for (const poly of net.schematic_polylines) {
    for (let i = 0; i < poly.length - 1; i += 1) {
      const a = poly[i];
      const b = poly[i + 1];
      if (a[0] === b[0] && a[1] === b[1]) continue;
      for (const pt of [a, b]) {
        const key = `${pt[0]},${pt[1]}`;
        const prev = degree.get(key);
        if (prev) {
          prev.count += 1;
        } else {
          degree.set(key, { pt, count: 1 });
        }
      }
    }
  }
  const dots: [number, number][] = [];
  for (const entry of degree.values()) {
    if (entry.count >= 3) {
      dots.push(entry.pt);
    }
  }
  return dots;
}

function findNetLabelAnchor(
  net: NetNode,
  ir: CircuitIR
): [number, number] | null {
  for (const poly of net.schematic_polylines) {
    if (poly.length >= 2) {
      const a = poly[0];
      const b = poly[1];
      return [((a[0] + b[0]) / 2) * GRID_PX, ((a[1] + b[1]) / 2) * GRID_PX];
    }
  }
  for (const comp of ir.components) {
    for (const pin of comp.pins) {
      if (pin.net_id === net.id && PIN_REGISTRY[comp.type].pin_slots.includes(pin.slot)) {
        const [gx, gy] = pinGridAnchor(comp, pin.slot);
        return [gx * GRID_PX, gy * GRID_PX];
      }
    }
  }
  return null;
}

export function serializeSchematicSvg(svgEl: SVGSVGElement): string {
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const bg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  const vb = (clone.getAttribute("viewBox") ?? "0 0 600 400").split(/\s+/);
  bg.setAttribute("x", vb[0] ?? "0");
  bg.setAttribute("y", vb[1] ?? "0");
  bg.setAttribute("width", vb[2] ?? "600");
  bg.setAttribute("height", vb[3] ?? "400");
  bg.setAttribute("fill", "#c8ccd0");
  clone.insertBefore(bg, clone.firstChild);

  const style = document.createElementNS("http://www.w3.org/2000/svg", "style");
  style.textContent = "text { font-family: monospace; }";
  clone.insertBefore(style, clone.firstChild);

  const serializer = new XMLSerializer();
  return `<?xml version="1.0" encoding="UTF-8"?>\n${serializer.serializeToString(clone)}`;
}

export const SchematicCanvas: React.FC<SchematicCanvasProps> = ({
  ir,
  toolMode,
  addPartType,
  probedNets,
  probedComponents,
  traceColors,
  dcOp,
  showDcLabels,
  ercReport,
  onToggleNetProbe,
  onToggleComponentProbe,
  onHoverInfo,
  onMoveComponent,
  onAddComponent,
  onConnectPins,
  onDeleteComponent,
  onRightClickComponent,
  onRightClickNet,
  onRightClickDiagnostic,
  svgRef,
}) => {
  const internalRef = useRef<SVGSVGElement | null>(null);
  const resolvedRef = svgRef ?? internalRef;

  const fitBox = useMemo(() => computeFitViewBox(ir), [ir]);
  const [viewBox, setViewBox] = useState<ViewBoxState>(fitBox);
  const [wireSource, setWireSource] = useState<PinTarget | null>(null);
  const [dragState, setDragState] = useState<{
    compId: string;
    startClientX: number;
    startClientY: number;
    moved: boolean;
    gx: number;
    gy: number;
  } | null>(null);
  const suppressNextClickRef = useRef(false);

  const layoutSignature = useMemo(
    () =>
      ir.components
        .map((c) => `${c.id}:${c.type}`)
        .sort()
        .join("|"),
    [ir.components]
  );

  useEffect(() => {
    setViewBox(fitBox);
    // Reset fit view only when the component roster changes (new sketch / sample / reset)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layoutSignature]);

  useEffect(() => {
    if (toolMode !== "wire") {
      setWireSource(null);
    }
  }, [toolMode]);

  const errorCompIds = useMemo(() => {
    const s = new Set<string>();
    for (const d of ercReport?.diagnostics ?? []) {
      if (d.severity === "error") {
        d.component_ids.forEach((id) => s.add(id));
      }
    }
    return s;
  }, [ercReport]);

  const warnCompIds = useMemo(() => {
    const s = new Set<string>();
    for (const d of ercReport?.diagnostics ?? []) {
      if (d.severity === "warning") {
        d.component_ids.forEach((id) => s.add(id));
      }
    }
    return s;
  }, [ercReport]);

  const errorNetIds = useMemo(() => {
    const s = new Set<string>();
    for (const d of ercReport?.diagnostics ?? []) {
      if (d.severity === "error") {
        d.net_ids.forEach((id) => s.add(id));
      }
    }
    return s;
  }, [ercReport]);

  const clientToGrid = (clientX: number, clientY: number): [number, number] => {
    const svg = resolvedRef.current;
    if (!svg) return [2, 2];
    if (typeof svg.createSVGPoint === "function" && typeof svg.getScreenCTM === "function") {
      const ctm = svg.getScreenCTM();
      if (ctm) {
        try {
          const pt = svg.createSVGPoint();
          pt.x = clientX;
          pt.y = clientY;
          const svgPt = pt.matrixTransform(ctm.inverse());
          if (Number.isFinite(svgPt.x) && Number.isFinite(svgPt.y)) {
            return [Math.round(svgPt.x / GRID_PX), Math.round(svgPt.y / GRID_PX)];
          }
        } catch {
          // Fall through to bounding-rect fallback if matrix is singular
        }
      }
    }
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return [2, 2];
    const svgX = viewBox.x + ((clientX - rect.left) / rect.width) * viewBox.w;
    const svgY = viewBox.y + ((clientY - rect.top) / rect.height) * viewBox.h;
    return [Math.round(svgX / GRID_PX), Math.round(svgY / GRID_PX)];
  };

  const handleZoom = (factor: number) => {
    setViewBox((prev) => {
      const nw = prev.w * factor;
      const nh = prev.h * factor;
      return {
        x: prev.x + (prev.w - nw) / 2,
        y: prev.y + (prev.h - nh) / 2,
        w: Math.max(180, Math.min(4000, nw)),
        h: Math.max(140, Math.min(3000, nh)),
      };
    });
  };

  const handleWheel = (e: React.WheelEvent<SVGSVGElement>) => {
    e.preventDefault();
    handleZoom(e.deltaY > 0 ? 1.12 : 0.89);
  };

  const handleSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!dragState) return;
    const dist = Math.hypot(
      e.clientX - dragState.startClientX,
      e.clientY - dragState.startClientY
    );
    if (dist > 6 || dragState.moved) {
      const [gx, gy] = clientToGrid(e.clientX, e.clientY);
      setDragState({ ...dragState, moved: true, gx, gy });
    }
  };

  const handleSvgPointerUp = () => {
    if (!dragState) return;
    if (dragState.moved) {
      suppressNextClickRef.current = true;
      onMoveComponent(dragState.compId, dragState.gx, dragState.gy);
    }
    setDragState(null);
  };

  const handleBackgroundClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (toolMode === "add") {
      const [gx, gy] = clientToGrid(e.clientX, e.clientY);
      onAddComponent(addPartType, gx, gy);
    }
  };

  const handleComponentClick = (
    comp: ComponentNode,
    e: React.MouseEvent<SVGGElement>
  ) => {
    e.stopPropagation();
    if (suppressNextClickRef.current) {
      suppressNextClickRef.current = false;
      return;
    }
    if (toolMode === "delete") {
      onDeleteComponent(comp.id);
      return;
    }
    if (toolMode === "probe" && comp.type !== "gnd" && comp.type !== "unsupported_symbol") {
      onToggleComponentProbe(comp.refdes);
    }
  };

  const handleWireClick = (net: NetNode, e: React.MouseEvent<SVGPathElement>) => {
    e.stopPropagation();
    if (toolMode === "wire" && wireSource) {
      onConnectPins(wireSource, { kind: "net", netId: net.id });
      setWireSource(null);
      return;
    }
    if (toolMode === "label") {
      onRightClickNet(net.id);
      return;
    }
    if (toolMode === "probe" && !net.is_ground) {
      onToggleNetProbe(net.id);
    }
  };

  const handlePinAnchorClick = (
    comp: ComponentNode,
    slot: string,
    netId: string | null,
    e: React.MouseEvent<SVGCircleElement>
  ) => {
    e.stopPropagation();
    const target: PinTarget = { kind: "pin", compId: comp.id, slot, netId };
    if (!wireSource) {
      setWireSource(target);
      return;
    }
    if (wireSource.compId === comp.id && wireSource.slot === slot) {
      setWireSource(null);
      return;
    }
    onConnectPins(wireSource, target);
    setWireSource(null);
  };

  const canvasCursor =
    toolMode === "add"
      ? "crosshair"
      : toolMode === "wire"
        ? "cell"
        : toolMode === "delete"
          ? "not-allowed"
          : "default";

  return (
    <div className="schematic-wrapper">
      <div className="schematic-hud">
        <button
          type="button"
          className="lt-btn"
          title="Fit schematic to view"
          onClick={() => setViewBox(fitBox)}
        >
          Fit
        </button>
        <button
          type="button"
          className="lt-btn"
          title="Zoom in"
          onClick={() => handleZoom(0.84)}
        >
          +
        </button>
        <button
          type="button"
          className="lt-btn"
          title="Zoom out"
          onClick={() => handleZoom(1.18)}
        >
          −
        </button>
      </div>

      {toolMode === "wire" && (
        <div className="schematic-banner">
          <span>
            {wireSource
              ? `Wire Mode: Selected ${wireSource.compId}.${wireSource.slot} — click another pin or wire to connect.`
              : "Wire Mode: Click a blue pin anchor to start connecting."}
          </span>
          {wireSource && (
            <button type="button" className="lt-btn" onClick={() => setWireSource(null)}>
              Cancel
            </button>
          )}
        </div>
      )}

      <svg
        ref={resolvedRef}
        className="schematic-svg"
        viewBox={`${viewBox.x} ${viewBox.y} ${viewBox.w} ${viewBox.h}`}
        style={{ cursor: canvasCursor, background: "#c8ccd0" }}
        onWheel={handleWheel}
        onPointerMove={handleSvgPointerMove}
        onPointerUp={handleSvgPointerUp}
        onPointerCancel={() => setDragState(null)}
        onClick={handleBackgroundClick}
        onContextMenu={(e) => e.preventDefault()}
        onMouseLeave={() =>
          onHoverInfo({
            kind: "idle",
            text: "Left-click wire to plot V(net) · Left-click part for I(comp) · Right-click to edit",
          })
        }
      >
        <defs>
          <pattern
            id="ltspice-dot-grid"
            width={GRID_PX}
            height={GRID_PX}
            patternUnits="userSpaceOnUse"
          >
            <rect width={GRID_PX} height={GRID_PX} fill="#c8ccd0" />
            <circle cx={0} cy={0} r={1.4} fill="#8a9099" />
            <circle cx={GRID_PX / 2} cy={0} r={0.9} fill="#aeb4bc" />
            <circle cx={0} cy={GRID_PX / 2} r={0.9} fill="#aeb4bc" />
            <circle cx={GRID_PX / 2} cy={GRID_PX / 2} r={0.9} fill="#aeb4bc" />
          </pattern>
        </defs>

        <rect
          x={viewBox.x - 1000}
          y={viewBox.y - 1000}
          width={viewBox.w + 2000}
          height={viewBox.h + 2000}
          fill="url(#ltspice-dot-grid)"
        />

        {/* Manhattan Wires & Solder Dots */}
        {ir.nets.map((net) => {
          const isProbed = probedNets.includes(net.id);
          const hasErr = errorNetIds.has(net.id);
          const strokeColor = hasErr
            ? "#dc2626"
            : isProbed
              ? traceColors[`V:${net.id}`] ?? "#16a34a"
              : "#0000b8";
          const pathData = net.schematic_polylines
            .filter((poly) => poly.length >= 2)
            .map((poly) =>
              poly
                .map(
                  ([gx, gy], idx) =>
                    `${idx === 0 ? "M" : "L"} ${gx * GRID_PX} ${gy * GRID_PX}`
                )
                .join(" ")
            )
            .join(" ");

          const dots = computeSameNetJunctionDots(net);
          const anchor = findNetLabelAnchor(net, ir);
          const displayLabel = net.label || (net.is_ground ? "0" : net.id);
          const dcVoltage =
            net.is_ground
              ? 0
              : dcOp?.node_voltages[net.id] ??
                (net.label ? dcOp?.node_voltages[net.label] : undefined);

          return (
            <g key={net.id} data-testid={`wire-net-${net.id}`}>
              {pathData && (
                <>
                  <path
                    d={pathData}
                    fill="none"
                    stroke={strokeColor}
                    strokeWidth={isProbed ? 3.2 : 2.1}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                  {/* Generous invisible hit-target */}
                  <path
                    data-testid={`wire-hit-${net.id}`}
                    d={pathData}
                    fill="none"
                    stroke="transparent"
                    strokeWidth={12}
                    style={{ cursor: toolMode === "probe" ? "pointer" : canvasCursor }}
                    onClick={(e) => handleWireClick(net, e)}
                    onContextMenu={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      onRightClickNet(net.id);
                    }}
                    onMouseEnter={() => {
                      const vText =
                        dcVoltage !== undefined
                          ? `DC .op: V(${displayLabel}) = ${formatEngineeringValue(dcVoltage, "V")}`
                          : "Run simulation to inspect DC voltage";
                      onHoverInfo({
                        kind: "net",
                        id: net.id,
                        label: displayLabel,
                        text: `Left-click wire to plot V(${displayLabel}). Right-click to edit. ${vText}`,
                      });
                    }}
                  />
                </>
              )}

              {dots.map(([gx, gy], idx) => (
                <circle
                  key={`${net.id}-dot-${idx}`}
                  cx={gx * GRID_PX}
                  cy={gy * GRID_PX}
                  r={3.8}
                  fill={strokeColor}
                />
              ))}

              {/* Explicit net label badge */}
              {anchor && net.label && !net.is_ground && (
                <g
                  transform={`translate(${anchor[0]}, ${anchor[1] - 12})`}
                  style={{ cursor: "pointer" }}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    onRightClickNet(net.id);
                  }}
                >
                  <rect
                    x={-20}
                    y={-10}
                    width={40}
                    height={16}
                    rx={2}
                    fill="#f8fafc"
                    stroke="#475569"
                    strokeWidth={1}
                  />
                  <text
                    x={0}
                    y={2}
                    textAnchor="middle"
                    fill="#0f172a"
                    fontSize={10}
                    fontWeight={700}
                    fontFamily="monospace"
                  >
                    {net.label}
                  </text>
                </g>
              )}

              {/* Live DC operating-point voltage pill */}
              {showDcLabels && anchor && !net.is_ground && dcVoltage !== undefined && (
                <g
                  data-testid={`dc-label-${net.id}`}
                  transform={`translate(${anchor[0]}, ${anchor[1] + 14})`}
                >
                  <rect
                    x={-32}
                    y={-9}
                    width={64}
                    height={17}
                    rx={3}
                    fill="#0f172a"
                    stroke="#22c55e"
                    strokeWidth={1}
                  />
                  <text
                    x={0}
                    y={3}
                    textAnchor="middle"
                    fill="#22c55e"
                    fontSize={10}
                    fontWeight={700}
                    fontFamily="monospace"
                  >
                    {formatEngineeringValue(dcVoltage, "V")}
                  </text>
                </g>
              )}

              {/* ERC red '!' badge on net if not already shown on a component */}
              {hasErr && anchor && (
                <g
                  data-testid={`erc-net-badge-${net.id}`}
                  transform={`translate(${anchor[0] + 22}, ${anchor[1] - 12})`}
                  style={{ cursor: "pointer" }}
                  onClick={(e) => {
                    e.stopPropagation();
                    onRightClickDiagnostic(undefined, net.id);
                  }}
                >
                  <circle cx={0} cy={0} r={8} fill="#dc2626" stroke="#fff" strokeWidth={1.2} />
                  <text
                    x={0}
                    y={3.5}
                    textAnchor="middle"
                    fill="#ffffff"
                    fontSize={10}
                    fontWeight={800}
                    fontFamily="monospace"
                  >
                    !
                  </text>
                </g>
              )}
            </g>
          );
        })}

        {/* Circuit Components */}
        {ir.components.map((comp) => {
          const isProbedCurr = probedComponents.includes(comp.refdes);
          const currColor = isProbedCurr
            ? traceColors[`I:${comp.refdes}`] ?? "#00e5ff"
            : null;
          return (
            <SchematicSymbol
              key={comp.id}
              component={comp}
              probedCurrentColor={currColor}
              hasError={errorCompIds.has(comp.id)}
              hasWarning={warnCompIds.has(comp.id)}
              cursor={
                toolMode === "delete"
                  ? "not-allowed"
                  : toolMode === "probe"
                    ? "pointer"
                    : canvasCursor
              }
              onPointerDown={(e) => {
                if (toolMode === "probe" && e.button === 0) {
                  try {
                    e.currentTarget.setPointerCapture?.(e.pointerId);
                  } catch {
                    // Ignore in synthetic jsdom pointer events without active pointerId
                  }
                  setDragState({
                    compId: comp.id,
                    startClientX: e.clientX,
                    startClientY: e.clientY,
                    moved: false,
                    gx: comp.schematic_layout.gx,
                    gy: comp.schematic_layout.gy,
                  });
                }
              }}
              onClick={(e) => handleComponentClick(comp, e)}
              onContextMenu={(e) => {
                e.preventDefault();
                e.stopPropagation();
                onRightClickComponent(comp.id);
              }}
              onBadgeClick={() => onRightClickDiagnostic(comp.id, undefined)}
              onMouseEnter={() => {
                const curr = dcOp?.branch_currents[comp.refdes];
                const pwr = dcOp?.element_powers[comp.refdes];
                const stats =
                  curr !== undefined
                    ? `I(${comp.refdes}) = ${formatEngineeringValue(curr, "A")}${
                        pwr !== undefined
                          ? `  Dissipation = ${formatEngineeringValue(pwr, "W")}`
                          : ""
                      }`
                    : "Right-click to edit parameters";
                onHoverInfo({
                  kind: "component",
                  id: comp.id,
                  label: comp.refdes,
                  text: `Left-click ${comp.refdes} to plot I(${comp.refdes}). Right-click to edit. ${stats}`,
                });
              }}
            />
          );
        })}

        {/* Drag-to-snap ghost */}
        {dragState?.moved && (
          <rect
            x={dragState.gx * GRID_PX - 28}
            y={dragState.gy * GRID_PX - 22}
            width={56}
            height={44}
            rx={4}
            fill="rgba(37, 99, 235, 0.16)"
            stroke="#1d4ed8"
            strokeWidth={2}
            strokeDasharray="4 3"
            pointerEvents="none"
          />
        )}

        {/* Clickable pin anchors in Wire Mode */}
        {toolMode === "wire" &&
          ir.components.flatMap((comp) =>
            PIN_REGISTRY[comp.type].pin_slots.map((slot) => {
              const [gx, gy] = pinGridAnchor(comp, slot);
              const binding = comp.pins.find((p) => p.slot === slot);
              const isSelected =
                wireSource?.compId === comp.id && wireSource.slot === slot;
              return (
                <circle
                  key={`pin-${comp.id}-${slot}`}
                  data-testid={`pin-${comp.id}-${slot}`}
                  cx={gx * GRID_PX}
                  cy={gy * GRID_PX}
                  r={isSelected ? 8 : 6}
                  fill={isSelected ? "#16a34a" : "#2563eb"}
                  fillOpacity={0.85}
                  stroke="#ffffff"
                  strokeWidth={2}
                  style={{ cursor: "crosshair" }}
                  onClick={(e) =>
                    handlePinAnchorClick(comp, slot, binding?.net_id ?? null, e)
                  }
                />
              );
            })
          )}
      </svg>
    </div>
  );
};
