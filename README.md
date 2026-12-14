# Sure Tricks

An exact minimax **Sure Tricks** and **Single-Dummy** bridge play analyzer that runs locally in the browser via Rust and WebAssembly — with zero Monte Carlo sampling.

**Live app:** https://elkhrt.github.io/sure-tricks/

## Features

- **Exact Sure Tricks:** Computes the true minimax trick guarantee over *every* legal East/West distribution consistent with your constraints.
- **Competing Single-Dummy Lines:** Surfaces distinct lines of play (e.g. finesse vs. drop vs. endplay) with exact win percentages, a guaranteed double-dummy ceiling (`DD ceiling`), and plain-English condition summaries.
- **Interactive Inference Controls:** Pin honors (`Any / E / W`), constrain East/West suit lengths, and adjust suit-split weights (`1× → 3× → 10× → 0×`) to re-rank lines instantaneously.
- **Deal Entry & Image Scanner:** Browse 100 curated tournament deals (1996–2025), enter hands manually (with optional opening lead), or paste/upload a photo or screenshot of a hand record, book page, or Bridge Winners diagram.
- **Offline-Ready PWA:** Runs entirely client-side in Rust/WASM (`Add to Home Screen` supported on iOS/Android).

## Repository Layout

```text
sure-tricks/
├── crates/
│   ├── engine/          # Core Rust solver (symbolic state, minimax sure-tricks, symbolic single-dummy)
│   ├── wasm/            # wasm-bindgen bridge compiled to web/pkg/
│   └── mobile-ffi/      # Native FFI bindings & offline evaluation harness (eval_deep_100)
├── web/                 # React + TypeScript + Vite PWA
│   ├── pkg/             # Compiled WASM package (imported by web/src/worker.ts)
│   └── src/
│       ├── components/  # PlayExplorer, DealPickerDrawer, ConstraintsPanel, ScanDealModal
│       ├── data/        # showcaseDeals.json (100 curated vugraph deals)
│       ├── worker.ts    # Web Worker hosting the WASM solver
│       └── App.tsx      # Dual-worker orchestration and play state
├── worker-ai-proxy/     # Optional Cloudflare Worker proxy for Gemini deal scanning & narration
├── scripts/             # Vugraph mining, curation, and validation scripts
└── docs/
    ├── ARCHITECTURE.md  # System architecture, worker model, and UI/data flow
    ├── ALGORITHM.md     # Symbolic state, exact sure-tricks, and single-dummy solver design
    ├── EXACT_SINGLE_DUMMY_DESIGN.md  # Earlier design exploration notes
    └── LITERATURE_SURVEY.md          # Literature review on single-dummy bridge solvers
```

## Quickstart

### Prerequisites
- Rust toolchain + [`wasm-pack`](https://rustwasm.github.io/wasm-pack/)
- Node.js 20+ and `npm`

### 1. Run Engine Unit Tests
```bash
cargo test -p sure-tricks-engine --lib --release
```

### 2. Rebuild WebAssembly (whenever `crates/engine` or `crates/wasm` changes)
```bash
cd crates/wasm
wasm-pack build --target web --out-dir ../../web/pkg
```
> **Note:** Always output to `../../web/pkg` — that is the directory imported by `web/src/worker.ts`.

### 3. Run the Web App Locally
```bash
cd web
npm install
npm run dev
```

### 4. Production Build
```bash
cd web
npm run build
```

Pushing to `main` automatically triggers `.github/workflows/deploy.yml` to build and deploy `web/dist` to GitHub Pages.

## Design Documentation

- **[System Architecture](docs/ARCHITECTURE.md)** — Crate structure, dual Web Worker pipeline, opening-lead gating, client-side weight re-scoring, and AI proxy design.
- **[Solver Algorithms](docs/ALGORITHM.md)** — Symbolic E/W state representation, exact sure-tricks minimax, symbolic single-dummy Stages 1–6, soundness invariants, and known limitations.
