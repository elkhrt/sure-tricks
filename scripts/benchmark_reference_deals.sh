#!/usr/bin/env bash
# Runs the two full 13-card (2,704,156-layout) SD reference deal benchmarks:
#   Deal 1: 4S T2 by North  (true SD opt ~8.60% HK)
#   Deal 2: 6NT T2 by South (true SD opt ~63.7% CT/C7)
#
# Examples:
#   ./scripts/benchmark_reference_deals.sh                   # 120s per deal (default)
#   ./scripts/benchmark_reference_deals.sh --seconds 60      # 60s per deal
#   ./scripts/benchmark_reference_deals.sh --deal 2 --seconds 300
#   ./scripts/benchmark_reference_deals.sh --steps 100 --seconds 0  # deterministic step count

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"

cd "$ROOT_DIR"
exec cargo run -p sure-tricks-engine --release --example benchmark_reference_deals -- "$@"
