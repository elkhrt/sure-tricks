/// <reference lib="webworker" />

import wasmUrl from '../pkg/sure_tricks_wasm_bg.wasm?url';
import * as wasmBindings from '../pkg/sure_tricks_wasm.js';
import type {
  MaxProbRequest,
  MaxProbResponse,
  ProgressUpdate,
  SolveRequest,
  SolveResponse,
  WorkerRequest,
  WorkerResponse,
} from './types';

interface WasmModule {
  default: (moduleOrPath?: unknown) => Promise<unknown>;
  solve?: (req: unknown, onProgress?: (...args: unknown[]) => void) => unknown;
  solve_deal?: (req: unknown, onProgress?: (...args: unknown[]) => void) => unknown;
  solve_with_progress?: (req: unknown, onProgress?: (...args: unknown[]) => void) => unknown;
  step?: (req: unknown, onProgress?: (...args: unknown[]) => void) => unknown;
  step_deal?: (req: unknown, onProgress?: (...args: unknown[]) => void) => unknown;
  solve_max_prob?: (req: unknown) => unknown;
  solve_max_prob_with_progress?: (req: unknown, onProgress?: (...args: unknown[]) => void) => unknown;
}

let wasmModulePromise: Promise<WasmModule> | null = null;

async function loadWasm(): Promise<WasmModule> {
  if (!wasmModulePromise) {
    wasmModulePromise = (async () => {
      const mod = wasmBindings as unknown as WasmModule;
      if (typeof mod.default === 'function') {
        await mod.default({ module_or_path: wasmUrl });
      }
      return mod;
    })().catch((err) => {
      wasmModulePromise = null;
      throw err;
    });
  }
  return wasmModulePromise;
}

function normalizeProgress(
  startMs: number,
  arg0: unknown,
  arg1?: unknown,
): ProgressUpdate | null {
  try {
    // Handle (target: number, nodes: number) callback signature from wasm-bindgen
    if (typeof arg0 === 'number') {
      return {
        testingTarget: arg0,
        nodes: typeof arg1 === 'number' ? arg1 : 0,
        elapsedMs: Math.max(0, performance.now() - startMs),
      };
    }

    const obj = typeof arg0 === 'string' ? JSON.parse(arg0) : arg0;
    if (!obj || typeof obj !== 'object') return null;
    const rec = obj as Record<string, unknown>;
    return {
      testingTarget: Number(rec.testingTarget ?? rec.testing_target ?? 0),
      nodes: Number(rec.nodes ?? 0),
      elapsedMs: Number(rec.elapsedMs ?? rec.elapsed_ms ?? Math.max(0, performance.now() - startMs)),
    };
  } catch {
    return null;
  }
}

function normalizeMoveScores(raw: unknown): Record<string, number> | undefined {
  if (!raw) return undefined;
  if (raw instanceof Map) {
    const scores: Record<string, number> = {};
    for (const [k, v] of raw.entries()) {
      if (typeof k === 'string' && typeof v === 'number' && Number.isFinite(v)) {
        scores[k] = v;
      }
    }
    return Object.keys(scores).length > 0 ? scores : undefined;
  }
  if (typeof raw === 'object') {
    const scores: Record<string, number> = {};
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (typeof v === 'number' && Number.isFinite(v)) {
        scores[k] = v;
      }
    }
    return Object.keys(scores).length > 0 ? scores : undefined;
  }
  return undefined;
}

function normalizeResponse(raw: unknown): SolveResponse {
  const obj = typeof raw === 'string' ? JSON.parse(raw) : raw;
  if (!obj || typeof obj !== 'object') {
    throw new Error('Solver returned an invalid response.');
  }
  const rec = obj as Record<string, unknown>;
  const moveScores = normalizeMoveScores(rec.moveScores ?? rec.move_scores);
  const rawLayouts = rec.validLayoutsCount ?? rec.valid_layouts_count;
  const validLayoutsCount =
    typeof rawLayouts === 'string' && rawLayouts.length > 0
      ? rawLayouts
      : typeof rawLayouts === 'number' && Number.isFinite(rawLayouts)
        ? String(rawLayouts)
        : undefined;

  return {
    sureTricks: Number(rec.sureTricks ?? rec.sure_tricks ?? 0),
    tricksWonSoFar: Number(rec.tricksWonSoFar ?? rec.tricks_won_so_far ?? 0),
    currentPlayer: (rec.currentPlayer ?? rec.current_player ?? 'S') as SolveResponse['currentPlayer'],
    validShapesCount: Number(rec.validShapesCount ?? rec.valid_shapes_count ?? 0),
    validLayoutsCount,
    nodes: Number(rec.nodes ?? 0),
    elapsedMs: Number(rec.elapsedMs ?? rec.elapsed_ms ?? 0),
    bestMove: (rec.bestMove ?? rec.best_move ?? null) as string | null,
    legalMoves: Array.isArray(rec.legalMoves ?? rec.legal_moves)
      ? ((rec.legalMoves ?? rec.legal_moves) as string[])
      : [],
    moveScores,
    aborted: Boolean(rec.aborted),
    error: typeof rec.error === 'string' && rec.error.length > 0 ? rec.error : undefined,
  };
}

function invokeWasmFn(
  fn: (req: unknown, onProgress?: (...args: unknown[]) => void) => unknown,
  payload: SolveRequest,
  onProgress: (...args: unknown[]) => void,
): unknown {
  try {
    // Prefer JS object for serde-wasm-bindgen
    return fn(payload, onProgress);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    // Fallback to JSON string if the WASM binding expects a string argument
    if (
      msg.toLowerCase().includes('string') ||
      msg.toLowerCase().includes('json') ||
      msg.toLowerCase().includes('expected')
    ) {
      return fn(JSON.stringify(payload), onProgress);
    }
    throw err;
  }
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  const { id } = msg;

  const post = (res: WorkerResponse) => {
    self.postMessage(res);
  };

  try {
    const wasm = await loadWasm();
    const startMs = performance.now();

    if (msg.type === 'maxProb') {
      const mpProgFn = wasm.solve_max_prob_with_progress;
      const mpFn = wasm.solve_max_prob;
      if (!mpProgFn && !mpFn) {
        throw new Error(
          'WASM module loaded, but `solve_max_prob` export was not found in sure_tricks_wasm.js. Rebuild the WASM bundle.',
        );
      }
      const onMpProgress = (rawPayload: unknown) => {
        if (
          rawPayload &&
          typeof rawPayload === 'object' &&
          'bestLine' in (rawPayload as Record<string, unknown>)
        ) {
          post({
            type: 'maxProbSnapshot',
            id,
            payload: rawPayload as MaxProbResponse,
          });
          return;
        }
        const parsed = normalizeMoveScores(rawPayload);
        if (parsed) {
          post({ type: 'maxProbProgress', id, payload: parsed });
        }
      };
      const rawMp = (
        mpProgFn
          ? mpProgFn(msg.payload as MaxProbRequest, onMpProgress)
          : mpFn!(msg.payload as MaxProbRequest)
      ) as MaxProbResponse;
      if (rawMp.error) {
        post({ type: 'error', id, error: rawMp.error });
      } else {
        post({ type: 'maxProbResult', id, payload: rawMp });
      }
      return;
    }

    const onProgress = (arg0: unknown, arg1?: unknown) => {
      const parsed = normalizeProgress(startMs, arg0, arg1);
      if (parsed) {
        post({ type: 'progress', id, payload: parsed });
      }
    };

    let solverFn: ((req: unknown, onProgress?: (...args: unknown[]) => void) => unknown) | undefined;

    if (msg.type === 'step') {
      solverFn = wasm.step ?? wasm.step_deal ?? wasm.solve_with_progress ?? wasm.solve ?? wasm.solve_deal;
    } else {
      solverFn = wasm.solve_with_progress ?? wasm.solve ?? wasm.solve_deal;
    }

    if (!solverFn) {
      throw new Error(
        'WASM module loaded, but no `solve` / `solve_deal` / `step` export was found in sure_tricks_wasm.js.',
      );
    }

    const enrichedPayload: SolveRequest = {
      ...msg.payload,
      includeMoveScores: msg.payload.includeMoveScores ?? true,
    };

    const rawResult = invokeWasmFn(solverFn, enrichedPayload, onProgress);
    const response = normalizeResponse(rawResult);

    if (response.error) {
      post({ type: 'error', id, error: response.error });
    } else {
      post({ type: 'result', id, mode: msg.type, payload: response });
    }
  } catch (err) {
    const message =
      err instanceof Error
        ? err.message
        : typeof err === 'string'
          ? err
          : 'Unknown error running WASM solver.';
    post({
      type: 'error',
      id,
      error: message.includes('Failed to fetch') || message.includes('import')
        ? `WASM solver bundle not found at web/pkg/sure_tricks_wasm.js. Build it with wasm-pack first. (${message})`
        : message,
    });
  }
};
