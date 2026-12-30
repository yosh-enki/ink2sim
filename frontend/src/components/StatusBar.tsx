import React from "react";
import { ErcReport } from "../types/circuit";

export interface StatusBarProps {
  hoverText: string;
  ercReport: ErcReport | null;
  onClickErcPill: () => void;
}

export const StatusBar: React.FC<StatusBarProps> = ({
  hoverText,
  ercReport,
  onClickErcPill,
}) => {
  const diagnostics = ercReport?.diagnostics ?? [];
  const errorCount = diagnostics.filter((d) => d.severity === "error").length;
  const warnCount = diagnostics.filter((d) => d.severity === "warning").length;

  let pillClass = "erc-pill";
  let pillLabel = "✓ ERC OK (GND=0 · DC-Path OK)";
  if (!ercReport) {
    pillClass = "erc-pill warn";
    pillLabel = "ERC Idle — Click to inspect";
  } else if (errorCount > 0) {
    pillClass = "erc-pill error";
    pillLabel = `⚠ ${errorCount} ERC Error${errorCount > 1 ? "s" : ""}${
      warnCount > 0 ? ` · ${warnCount} Warn` : ""
    } — Click to inspect`;
  } else if (warnCount > 0) {
    pillClass = "erc-pill warn";
    pillLabel = `⚠ ${warnCount} ERC Warning${warnCount > 1 ? "s" : ""} — Click to inspect`;
  }

  return (
    <footer className="lt-statusbar">
      <span className="status-left" title={hoverText}>
        {hoverText}
      </span>
      <button type="button" className={pillClass} onClick={onClickErcPill}>
        {pillLabel}
      </button>
    </footer>
  );
};
