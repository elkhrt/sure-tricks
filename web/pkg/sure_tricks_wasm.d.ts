/* tslint:disable */
/* eslint-disable */

export function analyze_by_shape(req_js: any, on_progress?: Function | null): any;

export function compare_plays(req_js: any): any;

export function solve_deal(req_js: any, on_progress?: Function | null): any;

export function solve_max_prob(req_js: any): any;

export function solve_max_prob_with_progress(req_js: any, on_progress?: Function | null): any;

export function specify_play(req_js: any): any;

export function validate_and_inspect(req_js: any): any;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly analyze_by_shape: (a: any, b: number) => [number, number, number];
    readonly compare_plays: (a: any) => [number, number, number];
    readonly solve_deal: (a: any, b: number) => [number, number, number];
    readonly solve_max_prob: (a: any) => [number, number, number];
    readonly solve_max_prob_with_progress: (a: any, b: number) => [number, number, number];
    readonly specify_play: (a: any) => [number, number, number];
    readonly validate_and_inspect: (a: any) => [number, number, number];
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
