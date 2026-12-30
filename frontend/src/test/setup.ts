import "@testing-library/jest-dom/vitest";

// Prevent noisy jsdom "Not implemented: HTMLCanvasElement.prototype.getContext" stderr
if (typeof HTMLCanvasElement !== "undefined") {
  Object.defineProperty(HTMLCanvasElement.prototype, "getContext", {
    configurable: true,
    value: () => null,
  });
}
