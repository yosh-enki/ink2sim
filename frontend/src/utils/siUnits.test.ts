import { describe, expect, test } from "vitest";
import {
  formatEngineeringValue,
  formatSpiceValue,
  parseEngineeringValue,
} from "./siUnits";

describe("SI engineering value parser & formatter", () => {
  test("parses SI prefixes including Meg, M, u/µ, n, p, k, m and rejects invalid/negative/NaN", () => {
    expect(parseEngineeringValue("10k")).toBeCloseTo(1e4);
    expect(parseEngineeringValue("100nF")).toBeCloseTo(1e-7);
    expect(parseEngineeringValue("4.7µH")).toBeCloseTo(4.7e-6);
    expect(parseEngineeringValue("2.2uF")).toBeCloseTo(2.2e-6);
    expect(parseEngineeringValue("1Meg")).toBeCloseTo(1e6);
    expect(parseEngineeringValue("4.7M")).toBeCloseTo(4.7e6);
    expect(parseEngineeringValue("100pF")).toBeCloseTo(1e-10);
    expect(parseEngineeringValue("330Ω")).toBeCloseTo(330);
    expect(parseEngineeringValue("50mH")).toBeCloseTo(0.05);
    expect(parseEngineeringValue("1.5G")).toBeCloseTo(1.5e9);
    expect(parseEngineeringValue("-5k")).toBeNull();
    expect(parseEngineeringValue("0")).toBeNull();
    expect(parseEngineeringValue("NaN")).toBeNull();
    expect(parseEngineeringValue("Infinity")).toBeNull();
    expect(parseEngineeringValue("abc")).toBeNull();
    expect(parseEngineeringValue("")).toBeNull();
  });

  test("allows zero and negative values when allowZeroOrNegative is true (for DC sources)", () => {
    expect(parseEngineeringValue("0", { allowZeroOrNegative: true })).toBe(0);
    expect(parseEngineeringValue("-5V", { allowZeroOrNegative: true })).toBeCloseTo(-5);
  });

  test("formats voltages, currents, powers, and frequencies with clean engineering prefixes", () => {
    expect(formatEngineeringValue(0.0005, "A")).toBe("500.0 µA");
    expect(formatEngineeringValue(2.5e-3, "W")).toBe("2.50 mW");
    expect(formatEngineeringValue(1591.5, "Hz")).toBe("1.59 kHz");
    expect(formatEngineeringValue(5.0, "V")).toBe("5.00 V");
    expect(formatEngineeringValue(0, "V")).toBe("0.00 V");
  });

  test("formats compact SPICE values", () => {
    expect(formatSpiceValue(10000)).toBe("10k");
    expect(formatSpiceValue(1e-7)).toBe("100n");
    expect(formatSpiceValue(1e6)).toBe("1Meg");
  });
});
