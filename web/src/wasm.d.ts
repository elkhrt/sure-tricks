/// <reference types="vite/client" />

declare module '*.wasm?url' {
  const src: string;
  export default src;
}

declare module '../pkg/sure_tricks_wasm.js' {
  export default function init(
    module_or_path?:
      | RequestInfo
      | URL
      | Response
      | BufferSource
      | WebAssembly.Module
      | { module_or_path: RequestInfo | URL | Response | BufferSource | WebAssembly.Module },
  ): Promise<unknown>;
  export function solve(request: unknown, onProgress?: (progress: unknown) => void): unknown;
  export function solve_deal(request: unknown, onProgress?: (progress: unknown) => void): unknown;
  export function solve_with_progress(
    request: unknown,
    onProgress?: (progress: unknown) => void,
  ): unknown;
  export function step(request: unknown, onProgress?: (progress: unknown) => void): unknown;
  export function step_deal(request: unknown, onProgress?: (progress: unknown) => void): unknown;
  export function solve_max_prob(request: unknown): unknown;
  export function solve_max_prob_with_progress(
    request: unknown,
    onProgress?: (progress: unknown) => void,
  ): unknown;
}
