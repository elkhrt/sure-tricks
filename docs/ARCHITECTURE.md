# System Architecture

Sure Tricks is split into a pure-Rust solver engine compiled to WebAssembly, a React + TypeScript PWA that runs solvers off the main thread in Web Workers, and an optional Cloudflare Worker proxy for vision-based deal scanning and AI line narration.

## High-Level Data Flow

```mermaid
flowchart LR
    UI["React PWA (web/src/App.tsx)"]
    W1["Web Worker 1: Sure Tricks (solve_deal)"]
    W2["Web Worker 2: Single-Dummy (solve_max_prob_with_progress)"]
    WASM["Rust/WASM Engine (web/pkg/sure_tricks_wasm_bg.wasm)"]
    PROXY["Cloudflare Worker AI Proxy (worker-ai-proxy/)"]

    UI -->|"SolveRequest"| W1
    UI -->|"MaxProbRequest"| W2
    W1 --> WASM
    W2 --> WASM
    W1 -->|"progress (Try N) / SolveResponse"| UI
    W2 -->|"streaming snapshots / MaxProbResponse"| UI
    UI -.->|"Optional: scan image / AI explain"| PROXY
```

## Workspace Crates

| Crate | Purpose |
| --- | --- |
| `crates/engine` | Pure-Rust, zero-IO solver core: card/hand bitmasks (`types.rs`), deterministic hashing (`hash.rs`), symbolic E/W state (`state.rs`), layout counter (`count.rs`), double-dummy solver (`dd.rs`), quick-tricks bound (`quick_tricks.rs`), partition transposition table (`tt.rs`), exact sure-tricks minimax + lossless `HintTable` (`solver.rs`), symbolic DD & `V_C` refutation (`dominance.rs`), symbolic set algebra (`region_algebra.rs`), multi-state union & locked-domain strategy verifier (`union_solver.rs`), unified anytime single-dummy solver (`worklist_sd/`, `exact_sd.rs`), small-deal exact oracle (`exact_oracle.rs`), shared JSON/FFI driver (`api.rs`), and clause formatting (`spec.rs`). |
| `crates/wasm` | `wasm-bindgen` exports (`solve_deal`, `solve_max_prob`, `solve_max_prob_with_progress`, `compare_plays`) serialized via `serde-wasm-bindgen`. Built into `web/pkg/`. |
| `crates/mobile-ffi` | Native FFI entrypoints for mobile embedding plus offline batch evaluation binaries (`examples/eval_deep_100.rs`). |

## Dual-Worker Concurrency Model

`web/src/App.tsx` maintains two independent Web Workers (`workerRef` and `maxProbWorkerRef`), both loading the same `web/src/worker.ts` module:

1. **Sure Tricks Worker (`solve` / `step`):**
   - Computes exact guaranteed sure tricks (plus per-move sure-trick badges on each legal card).
   - Streams `ProgressUpdate` (`Try N…`) back to the HUD pill.
   - Applies a node budget cap on large hands (`2.5M` nodes for 10+ cards, `4.5M` for 9 cards, unlimited for `≤ 8` cards) so full 13-card hands stop cleanly with a guaranteed lower bound (`≥N/M Sure`) instead of spinning indefinitely.
2. **Single-Dummy Max-Prob Worker (`maxProb`):**
   - Runs in parallel for the current trick target (`probTarget`, defaulting to contract tricks).
   - On `≤ 8` cards remaining, runs a single exact full-depth pass.
   - On `9+` cards remaining, runs progressive anytime refinement, posting intermediate `maxProbSnapshot` updates so the UI shows verified lines immediately and deepens them in the background.
3. **Superseding & Cancellation:**
   - Any change to the deal, played cards, pins, or suit-length constraints increments `requestIdRef` / `maxProbRequestIdRef` and terminates stale workers immediately so the UI stays responsive.

## Opening-Lead Gating & Play Simulation

- `web/src/bridge.ts` (`simulatePlay`) is the single source of truth on the frontend for legal moves, trick winners, remaining hands, and turn order.
- **Opening-lead gate (`awaitingOpeningLead`):** When a deal starts at Trick 1 (`playedCards.length === 0`) with a defender (`W` or `E`) on lead and no intro replay is active, both workers stay idle and the Defender Play Tray opens directly on the felt so the user can pick the opening lead first. Users can also specify an optional opening lead card directly in `ScanDealModal.tsx`.
- **Canonical card equivalence:** Both `crates/wasm/src/lib.rs` (`canonicalize_first`) and `PlayExplorer.tsx` (`canonicalizeActiveCard`) map touching equivalent honors in the active hand (e.g. `♣K`/`♣Q` from `♣AKQ`) to the highest touching card so equivalent plays never fragment competing lines.
- **First-branch-point title truncation:** `PlayExplorer.tsx` truncates each displayed line's header right after the first move that distinguishes it from the other displayed lines (e.g. `♣K` vs `♣7` instead of `♣K, ♦A, ♦Q` vs `♣7, ♦A, ♣K`).

## Zero-Latency Weight Re-Scoring

Each `MaxProbResponse` includes:
- `shapeTotals`: exact layout count per legal East/West shape (`S-H-D-C`).
- `shapeWins` on `bestLine` and every `altLine`: exact winning layout count per shape for that verified strategy.

When the user tweaks suit-split weights (`1× → 3× → 10× → 0×`) in `ConstraintsPanel.tsx`, `App.tsx` re-computes weighted win percentages and re-ranks the displayed lines in `< 0.1ms` on the client without re-running WASM.

## Deal Curation & Showcase Library

`web/src/data/showcaseDeals.json` stores 100 curated real tournament deals (1996–2025: Bermuda Bowl, Venice Cup, European Championships, Vanderbilt/Spingold, USBC, Cavendish) mined from vugraph archives via `scripts/`:
- Every deal was selected where two tables reached the same contract and diverged at a declarer decision point.
- Deals with strong auction inferences carry conservative default constraints (`eastSuitMin`, `eastSuitMax`, `constraintNote`) verified against the actual at-the-table layout.
- Each deal includes pre-solved line metadata, concise human-readable condition summaries (`phoneNarrative.shortSummary`), and an `AT THE TABLE` narrative audited card-by-card against the actual remaining hands and prior tricks.

## Optional AI Proxy (`worker-ai-proxy/`)

The solver itself uses **zero AI/LLM calls** and works 100% offline. Two optional convenience features use Gemini (either via a user-supplied key in `localStorage` or the Cloudflare Worker proxy in `worker-ai-proxy/`):
- **Scan Deal (`web/src/vision.ts`):** Extracts hands, contract, auction, and declarer from a photo or screenshot, rotating any declarer to South.
- **AI Explain (`web/src/llmNarrator.ts`):** Turns symbolic solver clauses into short natural-language contrasts on custom deals.
