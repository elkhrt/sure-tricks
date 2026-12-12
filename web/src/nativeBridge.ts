import type { SolveRequest, SolveResponse } from './types';

interface SureTricksNativePlugin {
  solve(options: { requestJson: string }): Promise<{ responseJson?: string } & Partial<SolveResponse>>;
}

interface CapacitorWindow extends Window {
  Capacitor?: {
    isNativePlatform?: () => boolean;
    Plugins?: {
      SureTricksNative?: SureTricksNativePlugin;
    };
  };
}

function getNativePlugin(): SureTricksNativePlugin | undefined {
  if (typeof window === 'undefined') {
    return undefined;
  }
  return (window as CapacitorWindow).Capacitor?.Plugins?.SureTricksNative;
}

/**
 * Returns true when running inside the Capacitor native iOS/Android shell
 * with the ARM64 Rust FFI plugin (`SureTricksNative`) registered.
 */
export function isNativeRustAvailable(): boolean {
  const plugin = getNativePlugin();
  return Boolean(plugin && typeof plugin.solve === 'function');
}

/**
 * Runs the solver through the native ARM64 Rust FFI plugin (`crates/mobile-ffi`).
 * Throws if the native plugin is unavailable or returns an invalid payload.
 */
export async function solveWithNativeRust(req: SolveRequest): Promise<SolveResponse> {
  const plugin = getNativePlugin();
  if (!plugin || typeof plugin.solve !== 'function') {
    throw new Error('SureTricksNative Capacitor plugin is not available in this environment.');
  }

  const raw = await plugin.solve({ requestJson: JSON.stringify(req) });

  if (raw && typeof raw.responseJson === 'string') {
    return JSON.parse(raw.responseJson) as SolveResponse;
  }

  if (raw && typeof raw.sureTricks === 'number') {
    return raw as SolveResponse;
  }

  throw new Error('SureTricksNative.solve returned an unexpected response payload.');
}
