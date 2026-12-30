import React from "react";
import { ComponentNode } from "../types/circuit";
import { formatComponentDisplayValue } from "../utils/siUnits";

export const GRID_PX = 48;

export interface SchematicSymbolProps {
  component: ComponentNode;
  selected?: boolean;
  probedCurrentColor?: string | null;
  hasError?: boolean;
  hasWarning?: boolean;
  cursor?: string;
  onPointerDown?: (e: React.PointerEvent<SVGGElement>) => void;
  onClick?: (e: React.MouseEvent<SVGGElement>) => void;
  onContextMenu?: (e: React.MouseEvent<SVGGElement>) => void;
  onMouseEnter?: () => void;
  onMouseLeave?: () => void;
  onBadgeClick?: (e: React.MouseEvent<SVGGElement>) => void;
}

export const SchematicSymbol: React.FC<SchematicSymbolProps> = ({
  component,
  selected = false,
  probedCurrentColor = null,
  hasError = false,
  hasWarning = false,
  cursor = "pointer",
  onPointerDown,
  onClick,
  onContextMenu,
  onMouseEnter,
  onMouseLeave,
  onBadgeClick,
}) => {
  const { gx, gy, orientation_deg } = component.schematic_layout;
  const cx = gx * GRID_PX;
  const cy = gy * GRID_PX;
  const isVertical = orientation_deg === 90 || orientation_deg === 270;
  const stroke =
    component.type === "unsupported_symbol"
      ? "#dc2626"
      : probedCurrentColor ?? "#0000b8";
  const displayValue = formatComponentDisplayValue(component);

  const renderGlyph = () => {
    switch (component.type) {
      case "resistor":
        return (
          <g stroke={stroke} strokeWidth={2.2} fill="none" strokeLinecap="round" strokeLinejoin="round">
            <line x1={-48} y1={0} x2={-24} y2={0} />
            <polyline points="-24,0 -20,-9 -12,9 -4,-9 4,9 12,-9 20,9 24,0" />
            <line x1={24} y1={0} x2={48} y2={0} />
          </g>
        );
      case "inductor":
        return (
          <g stroke={stroke} strokeWidth={2.2} fill="none" strokeLinecap="round">
            <line x1={-48} y1={0} x2={-24} y2={0} />
            <path d="M -24 0 A 6 6 0 0 1 -12 0 A 6 6 0 0 1 0 0 A 6 6 0 0 1 12 0 A 6 6 0 0 1 24 0" />
            <line x1={24} y1={0} x2={48} y2={0} />
          </g>
        );
      case "capacitor":
        return (
          <g stroke={stroke} strokeWidth={2.2} fill="none" strokeLinecap="round">
            <line x1={-48} y1={0} x2={-6} y2={0} />
            <line x1={-6} y1={-15} x2={-6} y2={15} strokeWidth={2.6} />
            <line x1={6} y1={-15} x2={6} y2={15} strokeWidth={2.6} />
            <line x1={6} y1={0} x2={48} y2={0} />
          </g>
        );
      case "vdc":
        return (
          <g stroke={stroke} strokeWidth={2.2} fill="none" strokeLinecap="round">
            <line x1={-48} y1={0} x2={-20} y2={0} />
            <circle cx={0} cy={0} r={20} fill="#e2e8f0" fillOpacity={0.35} />
            <line x1={20} y1={0} x2={48} y2={0} />
            {/* '+' aligned toward pos (-48), '-' aligned toward neg (+48) */}
            <line x1={-13} y1={0} x2={-5} y2={0} strokeWidth={2} />
            <line x1={-9} y1={-4} x2={-9} y2={4} strokeWidth={2} />
            <line x1={6} y1={0} x2={13} y2={0} strokeWidth={2} />
          </g>
        );
      case "vac":
        return (
          <g stroke={stroke} strokeWidth={2.2} fill="none" strokeLinecap="round">
            <line x1={-48} y1={0} x2={-20} y2={0} />
            <circle cx={0} cy={0} r={20} fill="#e2e8f0" fillOpacity={0.35} />
            <line x1={20} y1={0} x2={48} y2={0} />
            <path d="M -11 0 C -8 -9, -3 -9, 0 0 C 3 9, 8 9, 11 0" strokeWidth={2} />
            {component.params.polarity_explicit && (
              <g strokeWidth={1.6}>
                <line x1={-15} y1={-11} x2={-11} y2={-11} />
                <line x1={-13} y1={-13} x2={-13} y2={-9} />
              </g>
            )}
          </g>
        );
      case "idc":
        return (
          <g stroke={stroke} strokeWidth={2.2} fill="none" strokeLinecap="round" strokeLinejoin="round">
            <line x1={-48} y1={0} x2={-20} y2={0} />
            <circle cx={0} cy={0} r={20} fill="#e2e8f0" fillOpacity={0.35} />
            <line x1={20} y1={0} x2={48} y2={0} />
            {/* Arrow from tail (-12) toward head (+12) */}
            <line x1={-12} y1={0} x2={12} y2={0} strokeWidth={2} />
            <polyline points="5,-5 12,0 5,5" strokeWidth={2} />
          </g>
        );
      case "iac":
        return (
          <g stroke={stroke} strokeWidth={2.2} fill="none" strokeLinecap="round" strokeLinejoin="round">
            <line x1={-48} y1={0} x2={-20} y2={0} />
            <circle cx={0} cy={0} r={20} fill="#e2e8f0" fillOpacity={0.35} />
            <line x1={20} y1={0} x2={48} y2={0} />
            <line x1={-12} y1={-4} x2={12} y2={-4} strokeWidth={2} />
            <polyline points="5,-9 12,-4 5,1" strokeWidth={2} />
            <path d="M -9 8 C -6 3, -2 3, 0 8 C 2 13, 6 13, 9 8" strokeWidth={1.6} />
          </g>
        );
      case "gnd":
        return (
          <g stroke={stroke} strokeWidth={2.2} fill="none" strokeLinecap="round">
            <line x1={0} y1={-48} x2={0} y2={-8} />
            <line x1={-16} y1={-8} x2={16} y2={-8} strokeWidth={2.4} />
            <line x1={-10} y1={-1} x2={10} y2={-1} strokeWidth={2.2} />
            <line x1={-4} y1={6} x2={4} y2={6} strokeWidth={2.0} />
          </g>
        );
      default:
        return (
          <g>
            <rect
              x={-26}
              y={-18}
              width={52}
              height={36}
              rx={4}
              fill="#fee2e2"
              stroke="#dc2626"
              strokeWidth={2}
              strokeDasharray="5 3"
            />
            <text
              x={0}
              y={6}
              textAnchor="middle"
              fill="#dc2626"
              fontSize={18}
              fontWeight={700}
              fontFamily="monospace"
            >
              ?
            </text>
          </g>
        );
    }
  };

  const labelX = isVertical ? 26 : 0;
  const labelY = isVertical ? -4 : -24;
  const valY = isVertical ? 11 : 32;
  const textAnchor = isVertical ? "start" : "middle";

  return (
    <g
      data-testid={`comp-${component.id}`}
      transform={`translate(${cx}, ${cy})`}
      style={{ cursor }}
      onPointerDown={onPointerDown}
      onClick={onClick}
      onContextMenu={onContextMenu}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
    >
      {/* Generous transparent hit area for effortless clicking/dragging */}
      <rect
        x={isVertical ? -24 : -34}
        y={isVertical ? -34 : -24}
        width={isVertical ? 48 : 68}
        height={isVertical ? 68 : 48}
        fill="transparent"
      />

      {selected && (
        <rect
          x={-30}
          y={-26}
          width={60}
          height={52}
          rx={4}
          fill="rgba(37, 99, 235, 0.12)"
          stroke="#2563eb"
          strokeWidth={1.5}
          strokeDasharray="4 2"
        />
      )}

      <g transform={`rotate(${orientation_deg})`}>{renderGlyph()}</g>

      {probedCurrentColor && (
        <circle
          cx={0}
          cy={0}
          r={24}
          fill="none"
          stroke={probedCurrentColor}
          strokeWidth={2}
          strokeDasharray="4 3"
        />
      )}

      {component.type !== "gnd" && (
        <>
          <text
            x={labelX}
            y={labelY}
            textAnchor={textAnchor}
            fill="#0f172a"
            fontSize={12}
            fontWeight={700}
            fontFamily="JetBrains Mono, Consolas, monospace"
          >
            {component.refdes}
          </text>
          {displayValue && (
            <text
              x={labelX}
              y={valY}
              textAnchor={textAnchor}
              fill={displayValue.includes("?") ? "#dc2626" : "#1e293b"}
              fontSize={11}
              fontFamily="JetBrains Mono, Consolas, monospace"
            >
              {displayValue}
            </text>
          )}
        </>
      )}

      {(hasError || hasWarning) && (
        <g
          data-testid={`erc-badge-${component.id}`}
          transform="translate(22, -22)"
          onClick={(e) => {
            e.stopPropagation();
            onBadgeClick?.(e);
          }}
        >
          <circle
            cx={0}
            cy={0}
            r={9}
            fill={hasError ? "#dc2626" : "#d97706"}
            stroke="#ffffff"
            strokeWidth={1.5}
          />
          <text
            x={0}
            y={4}
            textAnchor="middle"
            fill="#ffffff"
            fontSize={11}
            fontWeight={800}
            fontFamily="monospace"
          >
            !
          </text>
        </g>
      )}
    </g>
  );
};
