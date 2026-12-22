//! Unified priority-queue (worklist) single-dummy solver (`WorklistSymbolicSuitPlay`).
//!
//! Parallel alternative to the 6-phase `AnytimeSymbolicSuitPlay` pipeline in `exact_sd.rs`,
//! built around our design principles (`DESIGN_PRINCIPLES.md`):
//! - 100% exact symbolic proofs (zero Monte Carlo, zero strategy fusion).
//! - Unified `CandidateLine` model: every root line (incumbent, alternative opening lead, or
//!   later-trick challenger) tracks its own exact `[LB(L), UB(L)]` interval and persistent
//!   residual worklist (`pending_live` / `pending_dead`).
//! - Per-item iterative deepening: aborted items re-queue at `2×` node budget.
//! - Fast `hint_tt` pin-family generalization (`unpin_seed` + `sweep_pin_with_hints`) runs directly
//!   when a line spawns or merges a new region — zero legacy multi-phase sweeps.
//! - Strict-dominance-only pruning at the root: a root line `B` is discarded ONLY when another
//!   root line `A` is proven to win all layouts `B` wins or could still win
//!   (`Covered(B) ∪ Pending(B) ⊆ Covered(A)` and `LB(A) > LB(B)`).

use std::collections::BinaryHeap;
use crate::hash::{FastHashMap, FastHashSet};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use crate::count::count_layouts;
use crate::dd::DdSolver;
use crate::dominance::{
    can_ever_make_fast_with_tt_nodes, can_ever_make_fast_with_vc, split_dd_region_guided,
};
use crate::exact_sd::{
    build_state_with_explicit_pins, can_make_union, can_make_union_following_hints,
    can_make_union_following_hints_no_strict, compress_states_by_pins, compress_union_states,
    explicit_pins_relative_to_root, extend_strict_hints_with_hull, extract_line_leads,
    extract_up_to_two_witnesses, generalize_merged_state, insert_merged_state_into_combo,
    insert_merged_states_into_combo, subtract_combo_from_state, subtract_state_from_region,
    uncovered_weight_vs_combo, AnytimeSuitPlayConfig, AnytimeSuitPlayPhase,
    AnytimeSuitPlaySnapshot, LockedHintSet, SharedState, SingleDummyCombination,
};
use crate::solver::{SolveConfig, Solver};
use crate::state::{RootContext, State};
use crate::tt::TranspositionTable;
use crate::types::{Card, ShapeSet, SuitMask};

#[cfg(not(target_arch = "wasm32"))]
mod parallel_phase_a {
    use std::cell::RefCell;
    use std::sync::OnceLock;

    use rayon::prelude::*;

    use crate::dd::DdSolver;
    use crate::dominance::can_ever_make_fast_with_tt_nodes;
    use crate::exact_sd::{extract_up_to_two_witnesses, SharedState};
    use crate::solver::{HintWrite, SolveConfig, Solver};
    use crate::state::{RootContext, State};
    use crate::tt::TranspositionTable;
    use crate::types::{Card, SuitMask};

    struct PhaseAWorker {
        dd: DdSolver,
        solver: Solver,
        dead_tt: TranspositionTable,
    }

    impl PhaseAWorker {
        fn new() -> Self {
            Self {
                dd: DdSolver::new(2),
                solver: Solver::new(SolveConfig {
                    tt_mb: 4,
                    max_nodes: Some(60_000),
                    use_quick_tricks: true,
                    use_dd_upper_bound: true,
                }),
                dead_tt: TranspositionTable::new_mb(2),
            }
        }
    }

    /// Fixed chunk and wave sizes independent of thread count so every parallel Phase A scan is
    /// 100% bit-for-bit deterministic across runs and core counts (DESIGN_PRINCIPLES.md #5).
    const DET_CHUNK: usize = 2;
    pub(super) const WAVE_SIZE: usize = 16;

    static PHASE_A_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

    fn pool() -> &'static rayon::ThreadPool {
        PHASE_A_POOL.get_or_init(|| {
            let env_n = std::env::var("RAYON_NUM_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v >= 1);
            let n = env_n
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|c| c.get())
                        .unwrap_or(4)
                })
                .clamp(1, 16);
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(|i| format!("sure-tricks-pa-{}", i))
                .build()
                .expect("build Phase A rayon pool")
        })
    }

    #[inline]
    pub(super) fn is_parallel() -> bool {
        pool().current_num_threads() > 1
    }

    thread_local! {
        static WORKER: RefCell<Option<PhaseAWorker>> = const { RefCell::new(None) };
    }

    pub(super) enum PhaseAOutcome {
        DdLoss(([SuitMask; 4], [SuitMask; 4]), u64),
        Win(Vec<HintWrite>),
        NonWin(u64),
    }

    pub(super) fn run_phase_a(
        to_check: &[(u32, u128, State, State)],
        ctx: &RootContext,
        target: u8,
        phase_a_b: u64,
        full_covering: bool,
        active_hints: &[(u64, Card)],
    ) -> Vec<PhaseAOutcome> {
        let chunks: Vec<Vec<PhaseAOutcome>> = pool().install(|| {
            to_check
                .par_chunks(DET_CHUNK)
                .map(|chunk| {
                    WORKER.with(|cell| {
                        let mut borrow = cell.borrow_mut();
                        let w = borrow.get_or_insert_with(PhaseAWorker::new);
                        w.dd.clear();
                        let mut solver_ready = false;
                        let mut out = Vec::with_capacity(chunk.len());
                        let mut dd_aborts = 0u32;
                        let mut dd_kills = 0u32;
                        for &(n_fl, _, _, probe) in chunk {
                            if dd_kills > 0 || dd_aborts < 4 {
                                let (lw, dd_n, ab) = super::phase_a_dd_loss(
                                    &mut w.dd,
                                    &probe,
                                    ctx,
                                    target,
                                    n_fl,
                                    phase_a_b,
                                    full_covering,
                                );
                                if let Some(lw) = lw {
                                    dd_kills += 1;
                                    out.push(PhaseAOutcome::DdLoss(lw, dd_n));
                                    continue;
                                }
                                if ab {
                                    dd_aborts += 1;
                                }
                            }
                            if phase_a_b == 0 {
                                out.push(PhaseAOutcome::NonWin(0));
                                continue;
                            }
                            if !solver_ready {
                                w.solver.reset_worker_with_hints(active_hints);
                                solver_ready = true;
                            }
                            w.solver.clear_hint_write_log();
                            let tx = w.solver.begin_hint_tx();
                            w.solver.reset_search_limits(Some(phase_a_b));
                            if w.solver.can_make_following_hints(&probe, ctx, target) {
                                let writes = w.solver.drain_hint_writes();
                                w.solver.finish_hint_tx(tx, false);
                                out.push(PhaseAOutcome::Win(writes));
                            } else {
                                let used = w.solver.nodes();
                                w.solver.finish_hint_tx(tx, false);
                                out.push(PhaseAOutcome::NonWin(used));
                            }
                        }
                        out
                    })
                })
                .collect()
        });
        let mut flat = Vec::with_capacity(to_check.len());
        for c in chunks {
            flat.extend(c);
        }
        flat
    }

    pub(super) fn run_hint_harvest(
        remaining: &[(u32, u128, State, State)],
        ctx: &RootContext,
        target: u8,
        phase_a_b: u64,
        active_hints: &[(u64, Card)],
    ) -> Vec<Result<Vec<HintWrite>, u64>> {
        let chunks: Vec<Vec<Result<Vec<HintWrite>, u64>>> = pool().install(|| {
            remaining
                .par_chunks(DET_CHUNK)
                .map(|chunk| {
                    WORKER.with(|cell| {
                        let mut borrow = cell.borrow_mut();
                        let w = borrow.get_or_insert_with(PhaseAWorker::new);
                        w.solver.reset_worker_with_hints(active_hints);
                        let mut out = Vec::with_capacity(chunk.len());
                        for &(_, _, _, probe) in chunk {
                            w.solver.clear_hint_write_log();
                            let tx = w.solver.begin_hint_tx();
                            w.solver.reset_search_limits(Some(phase_a_b));
                            if w.solver.can_make_following_hints(&probe, ctx, target) {
                                let writes = w.solver.drain_hint_writes();
                                w.solver.finish_hint_tx(tx, false);
                                out.push(Ok(writes));
                            } else {
                                let used = w.solver.nodes();
                                w.solver.finish_hint_tx(tx, false);
                                out.push(Err(used));
                            }
                        }
                        out
                    })
                })
                .collect()
        });
        let mut flat = Vec::with_capacity(remaining.len());
        for c in chunks {
            flat.extend(c);
        }
        flat
    }

    /// Deterministic parallel read-only strict-hint screening over single-shape probes:
    /// `Solver` is immutable (`Sync`), producing results bit-identical to serial screening
    /// and across all thread counts.
    pub(super) fn run_strict_hints_batch(
        items: &[(u32, u128, State, State)],
        ctx: &RootContext,
        target: u8,
        solver: &Solver,
        node_budget: u64,
    ) -> Vec<bool> {
        let chunks: Vec<Vec<bool>> = pool().install(|| {
            items
                .par_chunks(8)
                .map(|chunk| {
                    let mut out = Vec::with_capacity(chunk.len());
                    for &(_, _, _, ref probe) in chunk {
                        out.push(
                            crate::exact_sd::can_make_union_strict_hints_with_hull(
                                std::slice::from_ref(probe),
                                probe.valid_shapes,
                                ctx,
                                target,
                                solver,
                                node_budget,
                            )
                            .0,
                        );
                    }
                    out
                })
                .collect()
        });
        let mut flat = Vec::with_capacity(items.len());
        for c in chunks {
            flat.extend(c);
        }
        flat
    }

    /// Deterministic fixed-chunk parallel Phase B read-only strict-hint verification (preserving
    /// exact consulted `LockedHintSet` keys for every passing state).
    pub(super) fn run_phase_b_strict_batch(
        items: &[State],
        hull: crate::types::ShapeSet,
        ctx: &RootContext,
        target: u8,
        solver: &Solver,
        per_state_budget: u64,
    ) -> Vec<(bool, u64, Vec<u64>)> {
        let chunks: Vec<Vec<(bool, u64, Vec<u64>)>> = pool().install(|| {
            items
                .par_chunks(4)
                .map(|chunk| {
                    let mut out = Vec::with_capacity(chunk.len());
                    for probe in chunk {
                        out.push(crate::exact_sd::strict_hints_with_hull_and_locks(
                            probe,
                            hull,
                            ctx,
                            target,
                            solver,
                            per_state_budget,
                        ));
                    }
                    out
                })
                .collect()
        });
        let mut flat = Vec::with_capacity(items.len());
        for c in chunks {
            flat.extend(c);
        }
        flat
    }

    /// Deterministic fixed-chunk parallel concrete DD pre-filter for multi-shape core synthesis.
    pub(super) fn run_core_dd_batch(
        items: &[(usize, u128, State)],
        ctx: &RootContext,
        target: u8,
    ) -> Vec<super::CoreDdResult> {
        let chunks: Vec<Vec<super::CoreDdResult>> = pool().install(|| {
            items
                .par_chunks(4)
                .map(|chunk| {
                    WORKER.with(|cell| {
                        let mut borrow = cell.borrow_mut();
                        let w = borrow.get_or_insert_with(PhaseAWorker::new);
                        w.dd.clear();
                        let mut out = Vec::with_capacity(chunk.len());
                        for &(si, _, ref probe) in chunk {
                            out.push(super::core_dd_screen(&mut w.dd, probe, si, ctx, target));
                        }
                        out
                    })
                })
                .collect()
        });
        let mut flat = Vec::with_capacity(items.len());
        for c in chunks {
            flat.extend(c);
        }
        flat
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum DdDeadOutcome {
        ProvenDead,
        AllWitnessesLost,
        HasWinOrAbort,
    }

    /// Deterministic fixed-chunk parallel exact DD-dead certification: tests 2 concrete witnesses
    /// first, and when all tested witnesses lose DD, runs exact `can_ever_make_fast_with_tt_nodes`.
    pub(super) fn run_dd_dead_batch(
        items: &[(State, u64)],
        ctx: &RootContext,
        target: u8,
    ) -> Vec<DdDeadOutcome> {
        let chunks: Vec<Vec<DdDeadOutcome>> = pool().install(|| {
            items
                .par_chunks(DET_CHUNK)
                .map(|chunk| {
                    WORKER.with(|cell| {
                        let mut borrow = cell.borrow_mut();
                        let w = borrow.get_or_insert_with(PhaseAWorker::new);
                        w.dd.clear();
                        w.dead_tt.clear();
                        let mut out = Vec::with_capacity(chunk.len());
                        for &(st, dead_b) in chunk {
                            let shared = SharedState::from_state(&st, ctx);
                            let ws = extract_up_to_two_witnesses(&st, ctx);
                            let mut any_win = false;
                            let mut any_lose = false;
                            for &(ew, ww) in &ws {
                                w.dd.reset_search_limits(Some(100_000));
                                let (ok, _) = w.dd.can_make(&shared.to_dd_state(ew, ww), target);
                                if !w.dd.aborted() {
                                    if ok {
                                        any_win = true;
                                        break;
                                    } else {
                                        any_lose = true;
                                    }
                                }
                            }
                            if !any_win && any_lose {
                                if let Some((ew, ww)) = super::high_to_east_witness(&st, ctx) {
                                    if !ws.contains(&(ew, ww)) {
                                        w.dd.reset_search_limits(Some(100_000));
                                        let (ok, _) =
                                            w.dd.can_make(&shared.to_dd_state(ew, ww), target);
                                        if !w.dd.aborted() && ok {
                                            any_win = true;
                                        }
                                    }
                                }
                            }
                            if any_win || !any_lose {
                                out.push(DdDeadOutcome::HasWinOrAbort);
                                continue;
                            }
                            let (ce, ab, _) = can_ever_make_fast_with_tt_nodes(
                                &st,
                                ctx,
                                target,
                                dead_b,
                                &mut w.dd,
                                &mut w.dead_tt,
                                None,
                            );
                            if !ab && !ce {
                                out.push(DdDeadOutcome::ProvenDead);
                            } else {
                                out.push(DdDeadOutcome::AllWitnessesLost);
                            }
                        }
                        out
                    })
                })
                .collect()
        });
        let mut flat = Vec::with_capacity(items.len());
        for c in chunks {
            flat.extend(c);
        }
        flat
    }
}

/// Swaps a single floating card `bit` in suit `s` from its current holder (`in_e`) to partner in
/// exchange for partner's lowest floating card in `s`, preserving both defenders' exact suit lengths.
#[inline]
fn swap_floating_card(
    ew: [SuitMask; 4],
    ww: [SuitMask; 4],
    floating_s: SuitMask,
    s: usize,
    bit: SuitMask,
    in_e: bool,
) -> Option<([SuitMask; 4], [SuitMask; 4])> {
    let opp_fl = (if in_e { ww[s] } else { ew[s] }) & floating_s;
    if opp_fl == 0 {
        return None;
    }
    let swap_bit = 1u16 << (opp_fl.trailing_zeros() as u8);
    let mut e2 = ew;
    let mut w2 = ww;
    if in_e {
        e2[s] = (e2[s] & !bit) | swap_bit;
        w2[s] = (w2[s] & !swap_bit) | bit;
    } else {
        w2[s] = (w2[s] & !bit) | swap_bit;
        e2[s] = (e2[s] & !swap_bit) | bit;
    }
    Some((e2, w2))
}

/// Builds a deterministic single-shape concrete `(east, west)` witness assigning East the highest
/// (`pat[s] == true`) or lowest (`pat[s] == false`) floating cards in each suit `s`.
#[inline]
fn extreme_witness_for_pattern(
    st: &State,
    ctx: &RootContext,
    sidx: usize,
    pat: [bool; 4],
) -> Option<([SuitMask; 4], [SuitMask; 4])> {
    let sh = ctx.shapes[sidx];
    let mut ew = st.pinned_e;
    let mut ww = st.pinned_w;
    for s in 0..4 {
        let fixed_e = st.played_e[s].saturating_add(st.pinned_e[s].count_ones() as u8);
        if sh[s] < fixed_e {
            return None;
        }
        let need_e = (sh[s] - fixed_e) as u32;
        let fl = st.floating[s];
        if need_e > fl.count_ones() {
            return None;
        }
        let mut take_e = 0u16;
        let mut rem = fl;
        for _ in 0..need_e {
            let bit = if pat[s] {
                1u16 << (15 - rem.leading_zeros() as u8)
            } else {
                1u16 << (rem.trailing_zeros() as u8)
            };
            take_e |= bit;
            rem ^= bit;
        }
        ew[s] |= take_e;
        ww[s] |= fl & !take_e;
    }
    Some((ew, ww))
}

/// Deterministic antipodal single-shape witness assigning the highest floating cards in every
/// suit to East (complement of `extract_up_to_two_witnesses`'s lowest-to-East ordering), exposing
/// concentrated high-card holdings (e.g. `♥J9` / `♥AJ` doubleton) in O(1).
fn high_to_east_witness(st: &State, ctx: &RootContext) -> Option<([SuitMask; 4], [SuitMask; 4])> {
    let mut it = st.valid_shapes.iter_ones();
    let sidx = it.next()?;
    if it.next().is_some() {
        return None;
    }
    extreme_witness_for_pattern(st, ctx, sidx, [true; 4])
}

/// Generates up to 8 deterministic concrete witnesses forming the `S_4`-symmetric strength-3
/// orthogonal array `OA(8, 4, 2, 3)` (all even-parity vectors in `{false, true}^4`): every triple
/// of suits covers all 8 high/low honor orientations uniformly, exposing multi-suit disjunctions.
fn covering_witnesses_for(st: &State, ctx: &RootContext) -> Vec<([SuitMask; 4], [SuitMask; 4])> {
    let mut it = st.valid_shapes.iter_ones();
    let Some(sidx) = it.next() else {
        return extract_up_to_two_witnesses(st, ctx);
    };
    if it.next().is_some() {
        return extract_up_to_two_witnesses(st, ctx);
    }
    const PATTERNS: [[bool; 4]; 8] = [
        [true, true, true, true],
        [false, false, false, false],
        [true, false, true, false],
        [false, true, false, true],
        [true, true, false, false],
        [false, false, true, true],
        [true, false, false, true],
        [false, true, true, false],
    ];
    let mut out = Vec::with_capacity(8);
    for pat in PATTERNS {
        if let Some(w) = extreme_witness_for_pattern(st, ctx, sidx, pat) {
            if !out.contains(&w) {
                out.push(w);
            }
        }
    }
    if out.is_empty() {
        extract_up_to_two_witnesses(st, ctx)
    } else {
        out
    }
}

/// Fast, abort-aware Phase A concrete DD pre-filter shared by 1-core/WASM and multi-core paths.
/// Probes up to two extreme witnesses (`12K` nodes each, stopping on the first abort), and probes
/// additional covering witnesses (`8K` nodes) only when both extreme witnesses resolved cheaply.
fn phase_a_dd_loss(
    dd: &mut DdSolver,
    probe: &State,
    ctx: &RootContext,
    target: u8,
    n_fl: u32,
    phase_a_b: u64,
    full_covering: bool,
) -> (Option<([SuitMask; 4], [SuitMask; 4])>, u64, bool) {
    let shared = SharedState::from_state(probe, ctx);
    let ws = extract_up_to_two_witnesses(probe, ctx);
    let mut saw_win = false;
    let mut total_nodes = 0u64;
    for &(ew, ww) in &ws {
        dd.reset_search_limits(Some(12_000));
        let (ok, _) = dd.can_make(&shared.to_dd_state(ew, ww), target);
        total_nodes = total_nodes.saturating_add(dd.nodes());
        if dd.aborted() {
            return (None, total_nodes, true);
        }
        if ok {
            saw_win = true;
        } else {
            return (Some((ew, ww)), total_nodes, false);
        }
    }
    let mut any_abort = false;
    if saw_win && total_nodes <= 8_000 && n_fl > 16 && phase_a_b > 0 {
        // Complete pairwise `(suit_a, suit_b)` honor-polarity screen (`[0xF, 0b0101, 0b1010, 0b0011,
        // 0b1100]`) when the primary witness passed cheaply: catches cross-suit split-tenace losses
        // (East behind dummy in suit A + West behind hand in suit B) in ~0.1ms and caches the
        // witness in `lead_shape_dd_losses` before spending 250K-3.2M symbolic nodes in Phase A!
        if full_covering {
            for (ew, ww) in covering_witnesses_for(probe, ctx) {
                if ws.contains(&(ew, ww)) {
                    continue;
                }
                dd.reset_search_limits(Some(8_000));
                let (ok, _) = dd.can_make(&shared.to_dd_state(ew, ww), target);
                total_nodes = total_nodes.saturating_add(dd.nodes());
                if dd.aborted() {
                    any_abort = true;
                    break;
                }
                if !ok {
                    return (Some((ew, ww)), total_nodes, false);
                }
                if total_nodes > 16_000 {
                    break;
                }
            }
        } else if let Some(sidx) = {
            let mut it = probe.valid_shapes.iter_ones();
            it.next().filter(|_| it.next().is_none())
        } {
            let mut hi_w = None;
            for mask in [0xFu8, 0b0101, 0b1010, 0b0011, 0b1100] {
                let Some((ew, ww)) = probe.extract_witness_for_shape_mask(ctx, sidx, mask) else {
                    continue;
                };
                if ws.contains(&(ew, ww)) || hi_w == Some((ew, ww)) {
                    continue;
                }
                if mask == 0xF {
                    hi_w = Some((ew, ww));
                }
                dd.reset_search_limits(Some(8_000));
                let (ok, _) = dd.can_make(&shared.to_dd_state(ew, ww), target);
                total_nodes = total_nodes.saturating_add(dd.nodes());
                if dd.aborted() {
                    any_abort = true;
                    break;
                }
                if !ok {
                    return (Some((ew, ww)), total_nodes, false);
                }
                if total_nodes > 14_000 {
                    break;
                }
            }
        }
    }
    (None, total_nodes, any_abort)
}

enum CoreDdResult {
    Clean,
    Aborted,
    Failed(([SuitMask; 4], [SuitMask; 4])),
}

/// Shared 1-core/WASM and deterministic multi-core dual-polarity + covering concrete DD screen for
/// `try_same_family_chunked_core_upgrade`.
fn core_dd_screen(
    dd_concrete: &mut DdSolver,
    probe: &State,
    si: usize,
    ctx: &RootContext,
    target: u8,
) -> CoreDdResult {
    let mut dd_sum = 0u64;
    let mut low_pair = None;
    let mut hi_pair = None;
    for high_to_east in [false, true] {
        let Some((ew, ww)) = probe.extract_witness_for_shape_polarity(ctx, si, high_to_east) else {
            continue;
        };
        if high_to_east && low_pair == Some((ew, ww)) {
            continue;
        }
        if !high_to_east {
            low_pair = Some((ew, ww));
        } else {
            hi_pair = Some((ew, ww));
        }
        let dd = crate::dd::DdState::from_concrete(probe, ctx, ew, ww);
        dd_concrete.reset_search_limits(Some(6_000));
        let (ok, _) = dd_concrete.can_make(&dd, target);
        dd_sum = dd_sum.saturating_add(dd_concrete.nodes());
        if dd_concrete.aborted() {
            return CoreDdResult::Aborted;
        } else if !ok {
            return CoreDdResult::Failed((ew, ww));
        }
    }
    if dd_sum <= 8_000 {
        for (ew, ww) in covering_witnesses_for(probe, ctx) {
            if low_pair == Some((ew, ww)) || hi_pair == Some((ew, ww)) {
                continue;
            }
            let dd = crate::dd::DdState::from_concrete(probe, ctx, ew, ww);
            dd_concrete.reset_search_limits(Some(5_000));
            let (ok, _) = dd_concrete.can_make(&dd, target);
            dd_sum = dd_sum.saturating_add(dd_concrete.nodes());
            if dd_concrete.aborted() {
                return CoreDdResult::Aborted;
            } else if !ok {
                return CoreDdResult::Failed((ew, ww));
            }
            if dd_sum > 12_000 {
                break;
            }
        }
    }
    CoreDdResult::Clean
}

#[derive(Clone, Eq, PartialEq)]
struct GlobalWorkItem {
    /// 3 = active first-line bootstrap drill-down, 2 = all sampled witnesses won DD,
    /// 1 = mixed / untested, 0 = all lost DD.
    win_tier: u8,
    weight: u128,
    budget: u64,
    seq: u32,
    state: State,
}

impl Ord for GlobalWorkItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if (self.win_tier >= 3) != (other.win_tier >= 3) {
            return (self.win_tier >= 3).cmp(&(other.win_tier >= 3));
        }
        if self.win_tier == 0 && other.win_tier == 0 {
            let su = (self.budget / 100_000).max(1) as u128;
            let ou = (other.budget / 100_000).max(1) as u128;
            return (self.weight / su)
                .cmp(&(other.weight / ou))
                .then_with(|| self.weight.cmp(&other.weight))
                .then_with(|| other.seq.cmp(&self.seq));
        }
        let self_units = (self.budget / 100_000).max(1) as u128;
        let other_units = (other.budget / 100_000).max(1) as u128;
        let self_mult = if self.win_tier >= 2 { 16u128 } else { 1u128 };
        let other_mult = if other.win_tier >= 2 { 16u128 } else { 1u128 };
        let self_score = self.weight.saturating_mul(self_mult) / self_units;
        let other_score = other.weight.saturating_mul(other_mult) / other_units;
        self_score
            .cmp(&other_score)
            .then_with(|| self.win_tier.cmp(&other.win_tier))
            .then_with(|| self.weight.cmp(&other.weight))
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for GlobalWorkItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Eq, PartialEq)]
struct LineWorkItem {
    /// 2 = DD-live witness after `first_lead`, 1 = untested, 0 = all-failing witnesses (Unm target).
    tier: u8,
    weight: u128,
    budget: u64,
    seq: u32,
    state: State,
}

impl Ord for LineWorkItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if self.tier == 0 && other.tier == 0 {
            let su = (self.budget / 100_000).max(1) as u128;
            let ou = (other.budget / 100_000).max(1) as u128;
            return (self.weight / su)
                .cmp(&(other.weight / ou))
                .then_with(|| self.weight.cmp(&other.weight))
                .then_with(|| other.seq.cmp(&self.seq));
        }
        let self_units = (self.budget / 100_000).max(1) as u128;
        let other_units = (other.budget / 100_000).max(1) as u128;
        let self_mult = if self.tier >= 2 { 16u128 } else { 1u128 };
        let other_mult = if other.tier >= 2 { 16u128 } else { 1u128 };
        let self_pins: u32 = self
            .state
            .pinned_e
            .iter()
            .chain(self.state.pinned_w.iter())
            .map(|m| m.count_ones())
            .sum();
        let other_pins: u32 = other
            .state
            .pinned_e
            .iter()
            .chain(other.state.pinned_w.iter())
            .map(|m| m.count_ones())
            .sum();
        let self_score = self
            .weight
            .checked_shr(self_pins)
            .unwrap_or(0)
            .saturating_mul(self_mult)
            / self_units;
        let other_score = other
            .weight
            .checked_shr(other_pins)
            .unwrap_or(0)
            .saturating_mul(other_mult)
            / other_units;
        self_score
            .cmp(&other_score)
            .then_with(|| self.tier.cmp(&other.tier))
            .then_with(|| self.weight.cmp(&other.weight))
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for LineWorkItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn apply_root_lead(state: &State, ctx: &RootContext, root_lead: Option<Card>) -> Option<State> {
    match root_lead {
        Some(c) => state.apply_move(ctx, c),
        None => Some(*state),
    }
}

#[inline]
fn leads_for_root_lead(root_lead: Option<Card>) -> Vec<Card> {
    root_lead.into_iter().collect()
}

struct CandidateLine {
    id: usize,
    /// Canonical declarer play at `root`, or `None` when a defender acts first at `root`.
    root_lead: Option<Card>,
    combo: SingleDummyCombination,
    /// Explicit branch-excluded regions `D_branch` for `(C, D, U)` conflict-driven branching:
    /// `extend` (`sweep_pin_with_hints` & `pending`) strictly avoids `forbidden`, preventing a
    /// challenger branch from re-absorbing its parent's conflicting local-optimum commitment!
    forbidden: Vec<State>,
    pending_live: BinaryHeap<LineWorkItem>,
    pending_dead: BinaryHeap<LineWorkItem>,
    pending_layouts: u128,
    swept_pins: FastHashMap<([u16; 4], [u16; 4]), u64>,
    /// Deterministic queue of discovered 2-pin refinements (including Boolean 2-variable cells)
    /// awaiting promotion once primary 1-pin sweeps complete.
    queued_2pins: std::collections::BTreeMap<([u16; 4], [u16; 4]), u128>,
    steps_taken: u64,
    seq: u32,
    /// Per-line strategy hint overlay: preserves this line's own proven Trick 2–12 hints across
    /// interleaved steps of other lines without wiping shared endgame hints in `solver.hint_tt`.
    hint_overlay: FastHashMap<u64, Card>,
    /// Monotonic cache of `(public_path_after_first_lead, move)` proven non-viable for this
    /// line's covered set `C` (used by anytime Lazy Viable-Move Pruning `V_C`).
    vc_pruned_moves: FastHashSet<(Vec<Card>, Card)>,
    /// True once any layout was excluded from `pending` via `C`-conditional (`V_C`) refutation
    /// rather than `C`-independent post-lead DD refutation.
    has_vc_unmergeable: bool,
    /// Last `warm_b` at which `try_same_family_chunked_core_upgrade` failed to improve `LB`;
    /// retries escalate strictly (`warm_b >= prev * 2`, reset to `0` on improvement).
    core_synth_fail_budget: u64,
}

impl CandidateLine {
    #[inline]
    fn lb(&self) -> u128 {
        self.combo.layouts
    }

    #[inline]
    fn ub(&self) -> u128 {
        self.combo.layouts.saturating_add(self.pending_layouts)
    }

    #[inline]
    fn has_work(&self) -> bool {
        !self.pending_live.is_empty() || !self.pending_dead.is_empty()
    }

    fn push_item(&mut self, tier: u8, weight: u128, budget: u64, state: State) {
        if weight == 0 {
            return;
        }
        let item = LineWorkItem {
            tier,
            weight,
            budget,
            seq: self.seq,
            state,
        };
        self.seq = self.seq.wrapping_add(1);
        self.pending_layouts = self.pending_layouts.saturating_add(weight);
        if tier == 0 {
            self.pending_dead.push(item);
        } else {
            self.pending_live.push(item);
        }
    }

    /// Subtracts `sub_st` from all pending regions in `pending_live` and `pending_dead`,
    /// preserving the exact disjoint partition invariant.
    fn subtract_from_pending(&mut self, root: &State, ctx: &RootContext, sub_st: &State) {
        let mut all_items: Vec<LineWorkItem> = std::mem::take(&mut self.pending_live).into_vec();
        all_items.extend(std::mem::take(&mut self.pending_dead).into_vec());
        let mut total = 0u128;
        for it in all_items {
            if it.state.valid_shapes.and(sub_st.valid_shapes).is_empty() {
                total = total.saturating_add(it.weight);
                if it.tier == 0 {
                    self.pending_dead.push(it);
                } else {
                    self.pending_live.push(it);
                }
                continue;
            }
            for rem in subtract_state_from_region(root, ctx, &it.state, sub_st) {
                let w = count_layouts(&rem, ctx);
                if w > 0 {
                    total = total.saturating_add(w);
                    let ni = LineWorkItem {
                        tier: it.tier,
                        weight: w,
                        budget: it.budget,
                        seq: self.seq,
                        state: rem,
                    };
                    self.seq = self.seq.wrapping_add(1);
                    if it.tier == 0 {
                        self.pending_dead.push(ni);
                    } else {
                        self.pending_live.push(ni);
                    }
                }
            }
        }
        self.pending_layouts = total;
    }

    fn promote_pending_intersecting(
        &mut self,
        root: &State,
        ctx: &RootContext,
        region: &State,
        min_tier: u8,
        min_budget: u64,
    ) -> u128 {
        let mut all_items: Vec<LineWorkItem> = std::mem::take(&mut self.pending_live).into_vec();
        all_items.extend(std::mem::take(&mut self.pending_dead).into_vec());
        let mut total = 0u128;
        let mut matched = 0u128;
        for it in all_items {
            if it.state.valid_shapes.and(region.valid_shapes).is_empty() {
                total = total.saturating_add(it.weight);
                if it.tier == 0 {
                    self.pending_dead.push(it);
                } else {
                    self.pending_live.push(it);
                }
                continue;
            }
            let outside = subtract_state_from_region(root, ctx, &it.state, region);
            let mut out_w = 0u128;
            let mut out_pieces = Vec::with_capacity(outside.len());
            for rem in outside {
                let rw = count_layouts(&rem, ctx);
                if rw > 0 {
                    out_w = out_w.saturating_add(rw);
                    out_pieces.push((rw, rem));
                }
            }
            if out_w == it.weight {
                total = total.saturating_add(it.weight);
                if it.tier == 0 {
                    self.pending_dead.push(it);
                } else {
                    self.pending_live.push(it);
                }
                continue;
            }
            let mut inside = vec![it.state];
            for &(_, ref o) in &out_pieces {
                let mut nxt = Vec::new();
                for p in inside {
                    nxt.extend(subtract_state_from_region(root, ctx, &p, o));
                }
                inside = nxt;
            }
            for (rw, rem) in out_pieces {
                total = total.saturating_add(rw);
                let ni = LineWorkItem {
                    tier: it.tier,
                    weight: rw,
                    budget: it.budget,
                    seq: self.seq,
                    state: rem,
                };
                self.seq = self.seq.wrapping_add(1);
                if it.tier == 0 {
                    self.pending_dead.push(ni);
                } else {
                    self.pending_live.push(ni);
                }
            }
            let new_tier = it.tier.max(min_tier);
            let new_budget = it.budget.max(min_budget);
            for ins in inside {
                let iw = count_layouts(&ins, ctx);
                if iw > 0 {
                    matched = matched.saturating_add(iw);
                    total = total.saturating_add(iw);
                    let ni = LineWorkItem {
                        tier: new_tier,
                        weight: iw,
                        budget: new_budget,
                        seq: self.seq,
                        state: ins,
                    };
                    self.seq = self.seq.wrapping_add(1);
                    if new_tier == 0 {
                        self.pending_dead.push(ni);
                    } else {
                        self.pending_live.push(ni);
                    }
                }
            }
        }
        self.pending_layouts = total;
        matched
    }
}

/// Anytime exact zero-fusion single-dummy solver over symbolic layout partitions.
pub struct WorklistSymbolicSuitPlay<'a> {
    root: State,
    ctx: &'a RootContext,
    target: u8,
    cfg: AnytimeSuitPlayConfig,
    total_layouts: u128,
    root_checked: bool,
    done: bool,
    step_count: u64,

    // Shared solvers (WASM-safe memory footprint: one TT, one concrete DD solver, one dead TT)
    solver: Solver,
    dd_concrete: DdSolver,
    dead_tt: TranspositionTable,

    // Global DD partition state
    dd_heap: BinaryHeap<GlobalWorkItem>,
    dead_heap: BinaryHeap<GlobalWorkItem>,
    dead_shapes: ShapeSet,
    dd_seq: u32,
    dd_splits_used: u32,
    dd_win_layouts: u128,
    dd_dead_layouts: u128,
    dd_unknown_layouts: u128,
    live_regions_count: usize,

    // Unified root-level CandidateLine pool (strict-dominance-only pruning!)
    lines: Vec<CandidateLine>,
    next_line_id: usize,
    /// Tracks `(line_a_id, pe, pw)` pairs already attempted by `try_fuse_same_lead_peer` at a
    /// given budget so we never repeat the same peer fusion at the same budget.
    fused_peer_pins: FastHashMap<(usize, [u16; 4], [u16; 4]), u64>,
    /// Sound concrete DD-loss witness cache keyed by `(first_lead, shape_idx)`: a concrete
    /// losing layout `(ew, ww)` consistent with any `(pe, pw)` proves `(first_lead, sidx, pe, pw)`
    /// is NOT 100% SD-winnable in O(1) bitwise ops (~1ns), skipping Phase A symbolic search!
    lead_shape_dd_losses: FastHashMap<(Option<Card>, usize), Vec<([SuitMask; 4], [SuitMask; 4])>>,
    /// Deferred `(weight, src_line_id, seed_state, leads)` conflict branches queued during primary
    /// pin sweeps so existing lines harvest their core layouts before spawning conflict branches.
    deferred_spawns: Vec<(u128, usize, State, Vec<Card>)>,
    /// Incremental `(weight, seed_state, lead, budget)` queue of unrepresented legal root plays
    /// discovered on proven live global blocks; aborted probes re-queue with doubled budget.
    pending_alt_leads: std::collections::VecDeque<(u128, State, Card, u64)>,
    /// Escalating per-lead discovery budget for legal root plays not yet represented in `lines`.
    unspawned_lead_budgets: FastHashMap<Card, u64>,
    /// Legal declarer root plays proven globally DD-dead or strictly dominated at the root.
    retired_root_leads: FastHashSet<Card>,
    strictly_pruned_count: usize,
}

impl<'a> WorklistSymbolicSuitPlay<'a> {
    pub fn new(
        root: &State,
        ctx: &'a RootContext,
        target: u8,
        cfg: AnytimeSuitPlayConfig,
    ) -> Self {
        let total_layouts = count_layouts(root, ctx);
        let solver = Solver::new(SolveConfig {
            tt_mb: cfg.tt_mb,
            max_nodes: Some(cfg.initial_dd_win_budget),
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        });
        let dd_concrete = DdSolver::new(cfg.tt_mb.clamp(4, 16));
        let dead_tt = TranspositionTable::new_mb(cfg.tt_mb.clamp(4, 16));
        Self {
            root: *root,
            ctx,
            target,
            cfg,
            total_layouts,
            root_checked: false,
            done: total_layouts == 0,
            step_count: 0,
            solver,
            dd_concrete,
            dead_tt,
            dd_heap: BinaryHeap::new(),
            dead_heap: BinaryHeap::new(),
            dead_shapes: ShapeSet::EMPTY,
            dd_seq: 0,
            dd_splits_used: 0,
            dd_win_layouts: 0,
            dd_dead_layouts: 0,
            dd_unknown_layouts: total_layouts,
            live_regions_count: 0,
            lines: Vec::new(),
            next_line_id: 0,
            fused_peer_pins: FastHashMap::default(),
            lead_shape_dd_losses: FastHashMap::default(),
            deferred_spawns: Vec::new(),
            pending_alt_leads: std::collections::VecDeque::new(),
            unspawned_lead_budgets: FastHashMap::default(),
            retired_root_leads: FastHashSet::default(),
            strictly_pruned_count: 0,
        }
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.done
    }

    #[inline]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Diagnostic summary of active root lines `(id, lb_pct, ub_pct, states_len, first_lead)`.
    pub fn lines_summary(&self) -> Vec<(usize, f64, f64, usize, Option<Card>)> {
        let pct = |n: u128| -> f64 {
            if self.total_layouts == 0 {
                0.0
            } else {
                (n as f64 / self.total_layouts as f64) * 100.0
            }
        };
        let mut out: Vec<_> = self
            .lines
            .iter()
            .map(|l| {
                (
                    l.id,
                    pct(l.lb()),
                    pct(l.ub()),
                    l.combo.states.len(),
                    l.root_lead,
                )
            })
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    #[inline]
    pub fn strictly_pruned_count(&self) -> usize {
        self.strictly_pruned_count
    }

    #[inline]
    pub fn best_layouts(&self) -> u128 {
        self.best_line_idx().map_or(0, |i| self.lines[i].lb())
    }

    #[inline]
    pub fn dd_dead_layouts(&self) -> u128 {
        self.dd_dead_layouts
    }

    #[inline]
    fn canonical_root_lead(&self, leads: &[Card]) -> Option<Card> {
        if self.root.current_player().is_declarer_side() {
            leads
                .first()
                .copied()
                .map(|c| self.root.canonicalize_touching_card(c))
                .filter(|&c| self.root.apply_move(self.ctx, c).is_some())
        } else {
            None
        }
    }

    #[inline]
    fn is_root_lead_active_or_retired(&self, c: Card) -> bool {
        let c = self.root.canonicalize_touching_card(c);
        self.retired_root_leads.contains(&c)
            || self.lines.iter().any(|l| l.root_lead == Some(c))
    }

    fn concrete_root_state(
        &self,
        r_after: &State,
        ew: [SuitMask; 4],
        ww: [SuitMask; 4],
    ) -> Option<State> {
        let orig_sh = [
            ew[0].count_ones() as u8 + r_after.played_e[0],
            ew[1].count_ones() as u8 + r_after.played_e[1],
            ew[2].count_ones() as u8 + r_after.played_e[2],
            ew[3].count_ones() as u8 + r_after.played_e[3],
        ];
        let sidx = self.ctx.shapes.binary_search(&orig_sh).ok()?;
        let mut one_sh = ShapeSet::EMPTY;
        one_sh.set(sidx);
        let mut c_pe = [0u16; 4];
        let mut c_pw = [0u16; 4];
        for s in 0..4 {
            c_pe[s] = ew[s] & self.root.floating[s];
            c_pw[s] = ww[s] & self.root.floating[s];
        }
        build_state_with_explicit_pins(&self.root, self.ctx, one_sh, &c_pe, &c_pw)
    }

    fn find_dd_winning_witness(
        &mut self,
        r_after: &State,
        budget: u64,
    ) -> Option<([SuitMask; 4], [SuitMask; 4])> {
        let mut cur = *r_after;
        for _ in 0..52 {
            let shared = SharedState::from_state(&cur, self.ctx);
            for (ew, ww) in extract_up_to_two_witnesses(&cur, self.ctx) {
                self.dd_concrete.reset_search_limits(Some(100_000));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&shared.to_dd_state(ew, ww), self.target);
                if !self.dd_concrete.aborted() && ok {
                    return Some((ew, ww));
                }
            }
            if cur.floating == [0; 4] {
                return None;
            }
            let (_, left, right) = split_dd_region_guided(&cur, self.ctx, None)?;
            let (ce_l, ab_l, _) = can_ever_make_fast_with_tt_nodes(
                &left,
                self.ctx,
                self.target,
                budget,
                &mut self.dd_concrete,
                &mut self.dead_tt,
                None,
            );
            if !ab_l && ce_l {
                cur = left;
            } else if !ab_l && !ce_l {
                cur = right;
            } else {
                let (ce_r, ab_r, _) = can_ever_make_fast_with_tt_nodes(
                    &right,
                    self.ctx,
                    self.target,
                    budget,
                    &mut self.dd_concrete,
                    &mut self.dead_tt,
                    None,
                );
                cur = if !ab_r && !ce_r {
                    left
                } else if !ab_r && ce_r {
                    right
                } else {
                    return None;
                };
            }
        }
        None
    }

    fn record_dd_loss_witness(
        &mut self,
        root_lead: Option<Card>,
        sidx: usize,
        lw: ([SuitMask; 4], [SuitMask; 4]),
    ) {
        let entry = self
            .lead_shape_dd_losses
            .entry((root_lead, sidx))
            .or_default();
        if !entry.contains(&lw) {
            entry.push(lw);
        }
    }

    fn best_line_idx(&self) -> Option<usize> {
        self.lines
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.lb().cmp(&b.lb()).then_with(|| b.id.cmp(&a.id)))
            .map(|(i, _)| i)
    }

    pub fn snapshot(&self) -> AnytimeSuitPlaySnapshot {
        let pct = |n: u128| -> f64 {
            if self.total_layouts == 0 {
                0.0
            } else {
                (n as f64 / self.total_layouts as f64) * 100.0
            }
        };
        let best_idx = self.best_line_idx();
        let best_combo = best_idx
            .map(|i| self.lines[i].combo.clone())
            .unwrap_or_else(|| SingleDummyCombination {
                layouts: 0,
                prob_pct: 0.0,
                leads: Vec::new(),
                states: Vec::new(),
                clauses: Vec::new(),
            });
        let (res_unm, res_unk) = if let Some(bi) = best_idx {
            let l = &self.lines[bi];
            let unm = self
                .total_layouts
                .saturating_sub(l.lb().saturating_add(l.pending_layouts));
            (unm, l.pending_layouts)
        } else {
            (self.dd_dead_layouts, self.total_layouts.saturating_sub(self.dd_dead_layouts))
        };

        // Top distinct-opening-lead non-strictly-dominated lines for UI display.
        let mut sorted: Vec<&CandidateLine> = self.lines.iter().collect();
        sorted.sort_by(|a, b| b.lb().cmp(&a.lb()).then_with(|| a.id.cmp(&b.id)));
        let mut best_combo = best_combo;
        if let Some(bi) = best_idx {
            if let (Some(rl), Some(first)) =
                (self.lines[bi].root_lead, best_combo.leads.first_mut())
            {
                *first = rl;
            }
        }
        let mut seen_leads: Vec<Card> = Vec::new();
        if let Some(bl) = best_idx.and_then(|bi| self.lines[bi].root_lead) {
            seen_leads.push(bl);
        }
        let mut alts = Vec::new();
        for l in sorted {
            if let Some(c0) = l.root_lead {
                if !seen_leads.contains(&c0) && l.lb() > 0 {
                    seen_leads.push(c0);
                    let mut c = l.combo.clone();
                    if let Some(first) = c.leads.first_mut() {
                        *first = c0;
                    }
                    alts.push(c);
                }
            }
        }

        let eff_dd_win = self.dd_win_layouts.max(best_combo.layouts);
        let eff_dd_unk = self
            .total_layouts
            .saturating_sub(eff_dd_win.saturating_add(self.dd_dead_layouts));
        let phase = if self.done {
            AnytimeSuitPlayPhase::Done
        } else if !self.root_checked {
            AnytimeSuitPlayPhase::RootCheck
        } else if self.lines.is_empty() {
            AnytimeSuitPlayPhase::Partitioning
        } else {
            AnytimeSuitPlayPhase::ResidualClosure
        };

        AnytimeSuitPlaySnapshot {
            phase,
            done: self.done,
            steps_completed: self.step_count,
            total_layouts: self.total_layouts,
            dd_splits_used: self.dd_splits_used,
            dd_win_layouts: eff_dd_win,
            dd_dead_layouts: self.dd_dead_layouts,
            dd_unknown_layouts: eff_dd_unk,
            dd_win_pct: pct(eff_dd_win),
            dd_dead_pct: pct(self.dd_dead_layouts),
            dd_unknown_pct: pct(eff_dd_unk),
            regions_count: self.live_regions_count,
            residual_unmergeable_layouts: res_unm,
            residual_unknown_layouts: res_unk,
            residual_unmergeable_pct: pct(res_unm),
            residual_unknown_pct: pct(res_unk),
            best_combination: best_combo,
            alt_combinations: alts,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn run_for(&mut self, duration: Duration) -> AnytimeSuitPlaySnapshot {
        let deadline = Instant::now() + duration;
        while !self.done && Instant::now() < deadline {
            if !self.step() {
                break;
            }
        }
        self.snapshot()
    }

    /// Executes one atomic unit of work from the unified priority-queue scheduler.
    pub fn step(&mut self) -> bool {
        if self.done {
            return false;
        }
        self.step_count = self.step_count.saturating_add(1);

        // 0. RootCheck (100% sure win or 100% DD-dead fast exit, else seed global heap).
        if !self.root_checked {
            self.root_checked = true;
            return self.do_root_check();
        }

        // 1. Bootstrap: if no CandidateLine exists yet, run GlobalDdStep.
        if self.lines.is_empty() {
            if self.dd_heap.is_empty() && self.dead_heap.is_empty() {
                self.done = true;
                return false;
            }
            self.do_global_dd_step();
            return true;
        }

        // 2. Steady-state deterministic 4-slot scheduler:
        //    Slot 0: GlobalDdStep (tightens UB of ALL lines & discovers new live seeds)
        //    Slot 1: Incumbent L* (highest LB)
        //    Slot 2: Optimistic contending challenger (highest UB > best_LB, fair round-robin)
        //    Slot 3: Incumbent/challenger OR periodic Tier-2 non-strictly-dominated line
        let best_idx = self.best_line_idx();
        let best_lb = best_idx.map_or(0, |i| self.lines[i].lb());
        let slot = self.step_count % 4;
        let global_has_work = !self.dd_heap.is_empty() || !self.dead_heap.is_empty();
        let mut did_work = false;

        // Interleave incremental alternative-lead spawns on odd non-`slot 3` steps (1:2 until the
        // first 4 distinct-suit leads exist, then `% 4 == 1` so `slot 3` challenger & conflict-
        // spawn turns are never shadowed), preventing multi-lead step stalls while keeping all
        // root leads live.
        let alt_turn = if self.lines.len() < 4 {
            self.step_count % 2 == 1
        } else {
            self.step_count % 4 == 1
        };
        if !self.pending_alt_leads.is_empty() && alt_turn {
            did_work = self.pop_pending_alt_lead();
        }

        if !did_work {
        match slot {
            0 if global_has_work && self.step_count % 8 == 0 => {
                self.do_global_dd_step();
                did_work = true;
            }
            0 | 1 => {
                if let Some(bi) = best_idx {
                    if self.lines[bi].has_work() {
                        self.do_line_residual_step(bi);
                        did_work = true;
                    }
                }
            }
            2 => {
                if let Some(ci) = self.pick_contending_challenger(best_idx, best_lb) {
                    self.do_line_residual_step(ci);
                    did_work = true;
                }
            }
            _ => {
                // Alternate Slot 3: on `step % 8 == 3`, give a turn to a Tier-2 non-strictly-
                // dominated line (if any); on `step % 8 == 7`, pop major `<= 1`-pin same-lead
                // alternative plans (or any conflict branch on `% 16 == 15` once primary lines
                // have matured), else give a second turn to contending challengers.
                if self.step_count % 8 == 3 {
                    if let Some(t2) = self.pick_tier2_line(best_idx, best_lb) {
                        self.do_line_residual_step(t2);
                        did_work = true;
                    }
                } else if !self.deferred_spawns.is_empty() {
        // Reject trivial conflict clones (`<= 1` layout) and allow `<= 1`-pin major alternative
        // plans promptly once their parent has taken 2 steps.
        let allow_all = self.step_count % 16 == 15
                        && self.lines.iter().all(|l| {
                            !l.forbidden.is_empty()
                                || l.combo.states.len() >= 2
                                || (self.lines.len() < 8 && l.steps_taken >= 2)
                                || !l.has_work()
                        });
                    if allow_all {
                        did_work = self.pop_deferred_spawn(None);
                    } else if self.step_count % 8 == 7 {
                        did_work = self.pop_deferred_spawn(Some(1));
                    }
                }
                if !did_work && self.step_count % 8 == 7 {
                    if let Some(ci) = self.pick_contending_challenger(best_idx, best_lb) {
                        self.do_line_residual_step(ci);
                        did_work = true;
                    }
                }
            }
        }
        }

        // Fallback if the chosen slot had no work: pick any available work in priority order.
        if !did_work {
            if let Some(bi) = best_idx {
                if self.lines[bi].has_work() {
                    self.do_line_residual_step(bi);
                    did_work = true;
                }
            }
        }
        if !did_work {
            if let Some(ci) = self.pick_contending_challenger(best_idx, best_lb) {
                self.do_line_residual_step(ci);
                did_work = true;
            }
        }
        if !did_work && global_has_work {
            self.do_global_dd_step();
            did_work = true;
        }
        if !did_work && !self.pending_alt_leads.is_empty() {
            did_work = self.pop_pending_alt_lead();
        }
        if !did_work && !self.deferred_spawns.is_empty() {
            did_work = self.pop_deferred_spawn(None);
        }
        if !did_work {
            if let Some(t2) = self.pick_tier2_line(best_idx, best_lb) {
                self.do_line_residual_step(t2);
                did_work = true;
            }
        }

        let seed_unspawned = if !self.pending_alt_leads.is_empty() {
            false
        } else if self.best_layouts().saturating_mul(16) < self.total_layouts {
            self.step_count >= 10 && self.step_count % 8 == 2
        } else {
            self.step_count >= 24 && self.step_count % 24 == 0
        };
        if seed_unspawned {
            self.try_seed_unspawned_root_play();
        }

        if self.step_count % 8 == 0 {
            self.run_root_strict_dominance_pass();
            self.try_fuse_same_lead_peer();
            if let Some(bi) = self.best_line_idx() {
                let ready = self.lines[bi].steps_taken >= 6
                    || (self.lines[bi].steps_taken >= 3 && self.lines[bi].combo.states.len() >= 2);
                if ready {
                    let prev_lb = self.lines[bi].lb();
                    self.try_resweep_line_active_pin(bi, false);
                    if self.lines[bi]
                        .lb()
                        .saturating_sub(prev_lb)
                        .saturating_mul(32)
                        >= prev_lb.max(1)
                    {
                        self.try_resweep_line_active_pin(bi, false);
                    }
                }
            }
        } else if self.step_count % 8 == 4 {
            // Promptly sweep newly unlocked disjoint-suit conjunctions `A ∧ B` on the incumbent
            // (chaining a second iff the first improved LB), plus one on the strongest near-tied
            // distinct-lead challenger (`LB >= 90% * best_LB`) so a superior opening lead waiting
            // on cross-suit conjunctions can overtake immediately.
            if let Some(bi) = self.best_line_idx() {
                if self.lines[bi].steps_taken >= 2 || !self.lines[bi].queued_2pins.is_empty() {
                    let prev_lb = self.lines[bi].lb();
                    self.try_resweep_line_active_pin(bi, true);
                    if self.lines[bi].lb() > prev_lb {
                        self.try_resweep_line_active_pin(bi, true);
                    }
                }
                let cur_best_lb = self.lines[bi].lb();
                let near_ci = self
                    .lines
                    .iter()
                    .enumerate()
                    .filter(|&(i, l)| {
                        i != bi
                            && (l.steps_taken >= 1 || !l.forbidden.is_empty())
                            && l.has_work()
                            && l.lb().saturating_mul(20) >= cur_best_lb.saturating_mul(17)
                    })
                    .max_by_key(|&(_, l)| l.lb())
                    .map(|(i, _)| i);
                if let Some(ci) = near_ci {
                    let pre_c = self.lines[ci].lb();
                    self.try_resweep_line_active_pin(ci, true);
                    if self.lines[ci].lb() > pre_c {
                        self.try_resweep_line_active_pin(ci, true);
                    }
                }
            }
        } else if self.step_count % 2 == 0 {
            // Fast distinct-lead peer-pin transfer & fair active-pin re-sweep:
            // - On `% 8 == 6`: full distinct-lead active-pin re-sweep + conjunction chain.
            // - On `% 8 == 2`: lightweight transfer when a non-incumbent lead still has unswept
            //   proven peer 1-pins (`prev_b == 0`), lifting every alternative lead rapidly to its
            //   core confirmed SD% without repeating causal-split DD searches.
            let full_alt = self.step_count % 8 == 6;
            if let Some(bi) = self.best_line_idx() {
                let best_lb = self.lines[bi].lb();
                let best_lead = self.lines[bi].root_lead;
                // Collect proven peer 1-pin states (`(pe, pw, raw_w, line_idx, state_idx)`) so
                // `% 8 == 2` triggers strictly on genuine `prev_b == 0` core transfers whose
                // UNCOVERED weight against `l.combo` is `>= l.lb() / 16` (matching
                // `try_resweep_line_active_pin` exactly and never firing ghost double re-sweeps on
                // `< lb/16` dust or already-covered unpinned overlaps).
                let peer_1pins: Vec<([u16; 4], [u16; 4], u128, usize, State)> = if !full_alt {
                    let mut v: Vec<([u16; 4], [u16; 4], u128, usize, State)> = Vec::new();
                    for (li, l) in self.lines.iter().enumerate() {
                        for st in &l.combo.states {
                            let (pe, pw) =
                                explicit_pins_relative_to_root(st, &self.root, self.ctx);
                            let np: u32 =
                                pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                            if np != 1 {
                                continue;
                            }
                            let sw = count_layouts(st, self.ctx);
                            if sw <= 1 {
                                continue;
                            }
                            v.push((pe, pw, sw, li, *st));
                        }
                    }
                    v
                } else {
                    Vec::new()
                };
                let root_cp = self.root;
                let ctx_ref = self.ctx;
                let line_pinned_suits = |l: &CandidateLine| -> u8 {
                    let llb = l.lb();
                    let mut m = 0u8;
                    for st in &l.combo.states {
                        let (spe, spw) = explicit_pins_relative_to_root(st, &root_cp, ctx_ref);
                        let np: u32 = spe.iter().chain(spw.iter()).map(|x| x.count_ones()).sum();
                        if np == 1 && count_layouts(st, ctx_ref).saturating_mul(64) >= llb {
                            for s in 0..4 {
                                if (spe[s] | spw[s]) != 0 {
                                    m |= 1u8 << s;
                                }
                            }
                        }
                    }
                    m
                };
                let has_core_peer_1pin =
                    |lines: &[CandidateLine],
                     li_self: usize,
                     p1s: &[([u16; 4], [u16; 4], u128, usize, State)]|
                     -> bool {
                        let l = &lines[li_self];
                        let llb = l.lb();
                        let sm = line_pinned_suits(l);
                        p1s.iter().any(|&(pe, pw, sw, li, ref st)| {
                            if li == li_self || l.swept_pins.contains_key(&(pe, pw)) {
                                return false;
                            }
                            let is_new_suit = (0..4)
                                .any(|s| (pe[s] | pw[s]) != 0 && (sm & (1u8 << s)) == 0);
                            let mult = if is_new_suit { 64u128 } else { 16u128 };
                            sw.saturating_mul(mult) >= llb
                                && uncovered_weight_vs_combo(&root_cp, ctx_ref, st, &l.combo)
                                    .saturating_mul(mult)
                                    >= llb
                        })
                    };
                let has_core_queued_1pin = |l: &CandidateLine| -> bool {
                    let llb = l.lb();
                    l.queued_2pins.iter().any(|(&(qpe, qpw), &qw)| {
                        qw.saturating_mul(16) >= llb
                            && !l.swept_pins.contains_key(&(qpe, qpw))
                            && qpe
                                .iter()
                                .chain(qpw.iter())
                                .map(|m| m.count_ones())
                                .sum::<u32>()
                                == 1
                    })
                };
                let same_pick = self
                    .lines
                    .iter()
                    .enumerate()
                    .filter(|&(i, l)| {
                        i != bi
                            && l.root_lead == best_lead
                            && l.has_work()
                            && l.lb() > 0
                            && l.ub() > best_lb
                            && (l.steps_taken >= 1
                                || l.combo.states.len() >= 2
                                || !l.forbidden.is_empty())
                            && (full_alt
                                || (l.lb().saturating_mul(4) >= best_lb
                                    && (has_core_peer_1pin(&self.lines, i, &peer_1pins)
                                        || has_core_queued_1pin(l))))
                    })
                    .max_by_key(|&(_, l)| {
                        let denom = (l.swept_pins.len() as u128).saturating_add(1);
                        l.lb() / denom
                    })
                    .map(|(i, _)| i);
                let prefer_same_lead = full_alt
                    && self.step_count % 16 == 14
                    && same_pick.is_some_and(|si| {
                        let sl = &self.lines[si];
                        sl.lb().saturating_mul(5) >= best_lb.saturating_mul(2)
                            || (sl.swept_pins.len() <= 3 && sl.lb().saturating_mul(4) >= best_lb)
                    });
                let mut ran_alt = false;
                if !prefer_same_lead
                    && (self.lines[bi].combo.states.len() >= 3
                        || (full_alt && self.lines[bi].steps_taken >= 2))
                {
                    let mut best_per_lead: Vec<(Option<Card>, usize, u128)> = Vec::new();
                    for (i, l) in self.lines.iter().enumerate() {
                        let ld = l.root_lead;
                        if i == bi || ld == best_lead || !l.has_work() || l.lb() == 0 {
                            continue;
                        }
                        if !full_alt
                            && (l.lb().saturating_mul(4) < best_lb
                                || !has_core_peer_1pin(&self.lines, i, &peer_1pins))
                        {
                            continue;
                        }
                        let line_resweep_score = |li: usize| -> u128 {
                            let ll = &self.lines[li];
                            let has_fresh_primary = ll.combo.states.iter().any(|st| {
                                let (spe, spw) =
                                    explicit_pins_relative_to_root(st, &self.root, self.ctx);
                                let np: u32 =
                                    spe.iter().chain(spw.iter()).map(|m| m.count_ones()).sum();
                                np <= 1
                                    && ll
                                        .swept_pins
                                        .get(&(spe, spw))
                                        .copied()
                                        .unwrap_or(0)
                                        <= 800_000
                            });
                            let freshness = if has_fresh_primary { 2u128 } else { 1u128 };
                            ll.lb().saturating_mul(freshness)
                                / (ll.swept_pins.len() as u128).saturating_add(1)
                        };
                        if let Some(entry) = best_per_lead.iter_mut().find(|e| e.0 == ld) {
                            let better = if full_alt {
                                line_resweep_score(i) > line_resweep_score(entry.1)
                            } else {
                                l.lb() > entry.2
                            };
                            if better {
                                entry.1 = i;
                                entry.2 = l.lb();
                            }
                        } else {
                            best_per_lead.push((ld, i, l.lb()));
                        }
                    }
                    let pick = best_per_lead
                        .into_iter()
                        .max_by_key(|&(_, i, lb)| {
                            let denom =
                                (self.lines[i].swept_pins.len() as u128).saturating_add(1);
                            lb / denom
                        })
                        .map(|(_, i, _)| i);
                    if let Some(ai) = pick {
                        ran_alt = true;
                        let pre = self.lines[ai].lb();
                        let pre_swept = self.lines[ai].swept_pins.len();
                        self.try_resweep_line_active_pin(ai, false);
                        if !full_alt {
                            if self.lines[ai].swept_pins.len() > pre_swept
                                && has_core_peer_1pin(&self.lines, ai, &peer_1pins)
                            {
                                self.try_resweep_line_active_pin(ai, false);
                            }
                        } else if self.lines[ai].lb() > pre && self.lines[ai].combo.states.len() >= 3 {
                            self.try_resweep_line_active_pin(ai, true);
                        }
                    }
                }
                if !ran_alt && (full_alt || self.lines[bi].combo.states.len() >= 2) {
                    if let Some(si) = same_pick {
                        let pre = self.lines[si].lb();
                        let pre_swept = self.lines[si].swept_pins.len();
                        self.try_resweep_line_active_pin(si, false);
                        let has_more_1pin = !full_alt
                            && self.lines[si].swept_pins.len() > pre_swept
                            && (has_core_peer_1pin(&self.lines, si, &peer_1pins)
                                || has_core_queued_1pin(&self.lines[si]));
                        if has_more_1pin
                            || (full_alt
                                && self.lines[si].lb() > pre
                                && self.lines[si].combo.states.len() >= 2)
                        {
                            self.try_resweep_line_active_pin(si, false);
                        }
                    }
                }
            }
        }
        self.check_done();
        did_work
    }

    /// Anytime Active-Pin Re-Sweep: periodically re-sweeps one of `bi`'s active pin
    /// families `(pe, pw)` at an escalating `2×` budget (e.g. `600K → 1.2M → 2.4M`) if uncovered
    /// shapes still remain for `(pe, pw)`. This ensures small remaining shapes in a winning family
    /// are harvested cleanly instead of sitting buried behind heavy dead shapes in `pending_live`.
    fn try_resweep_line_active_pin(&mut self, bi: usize, conj_only: bool) {
        if !self.lines[bi].has_work() {
            return;
        }
        // Pick the pin family for `lines[bi]` with the lowest `(tier, prev_b)` (breaking ties by
        // weight descending), excluding `u64::MAX` (100%-covered families):
        //   tier 0: active compact families (`n_pins <= 2`) in `combo.states`, unpinned `([0;4],[0;4])`,
        //           and unswept 1-pin families proven on peer lines (`prev_b == 0`).
        //   tier 1: previously swept compact families (`n_pins <= 2`) in `swept_pins` that had not
        //           yet merged at a lower budget (e.g. squeezes/2-pin chances needing 2× budget).
        //   tier 2: deep split states (`n_pins > 2`) for full anytime convergence.
        let mut best_fam: Option<(u8, u64, u128, [u16; 4], [u16; 4])> = None;
        let mut consider = |tier: u8, prev_b: u64, w: u128, pe: [u16; 4], pw: [u16; 4]| {
            if prev_b == u64::MAX {
                return;
            }
            // Active proven families (`tier == 0`) get a 2× priority lead over previously-empty
            // `swept_pins` (`tier == 1`), so a partially merged active family (e.g. at 800K) gets
            // promoted before empty 400K pins, while empty 400K pins still escalate smoothly once
            // active families reach 1.6M! Deep (`tier == 2`) stays behind compact (`tier <= 1`).
            // Bucket nearby initial budgets (e.g. 300K 2-pin vs 400K 1-pin) so heavy active
            // families (`w = 185K` at 400K) re-sweep ahead of tiny 300K families before both
            // advance to their 2× tier (800K -> 1.6M -> 3.2M).
            let eff_key = |t: u8, pb: u64| -> (bool, u64, u8) {
                let eff_b = if t == 1 { pb.saturating_mul(2) } else { pb };
                let bucket = if eff_b <= 3 {
                    eff_b
                } else {
                    2 + (64 - (eff_b / 350_000).max(1).leading_zeros()) as u64
                };
                (t >= 2, bucket, t)
            };
            if best_fam.as_ref().map_or(true, |bf| {
                let sk = eff_key(tier, prev_b);
                let bk = eff_key(bf.0, bf.1);
                sk < bk || (sk == bk && (w, pe, pw) > (bf.2, bf.3, bf.4))
            }) {
                best_fam = Some((tier, prev_b, w, pe, pw));
            }
        };
        let mut active_set: FastHashSet<([u16; 4], [u16; 4])> = FastHashSet::default();
        if !conj_only {
        for st in &self.lines[bi].combo.states {
            let n_fl: u32 = st.floating.iter().map(|m| m.count_ones()).sum();
            if n_fl == 0 {
                continue;
            }
            let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
            active_set.insert((pe, pw));
            let prev_b = self.lines[bi]
                .swept_pins
                .get(&(pe, pw))
                .copied()
                .unwrap_or(0);
            let n_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
            let tier = if n_pins <= 2 { 0 } else { 2 };
            let w = count_layouts(st, self.ctx);
            consider(tier, prev_b, w, pe, pw);
            // Defender E<->W mirror: if a proven compact `1..=2`-pin family's exact mirror
            // `(pw, pe)` has never been swept on `bi`, queue it immediately (e.g. `♥J9(W) -> ♥J9(E)`
            // or singleton `♣J(E) -> ♣J(W)` across symmetric two-way breaks).
            if n_pins >= 1
                && n_pins <= 2
                && (pe != pw)
                && !self.lines[bi].swept_pins.contains_key(&(pw, pe))
            {
                consider(0, 1, w, pw, pe);
            }
        }
        // Unpinned family `([0; 4], [0; 4])` is always an anytime re-sweep candidate.
        let unpinned_prev_b = self.lines[bi]
            .swept_pins
            .get(&([0; 4], [0; 4]))
            .copied()
            .unwrap_or(0);
        consider(0, unpinned_prev_b, 0, [0; 4], [0; 4]);
        // Deterministic re-sweep of previously discovered compact (`1..=2` pin) families that
        // aborted at lower budgets (sorted deterministically so HashMap order never affects choice).
        let mut swept_compact: Vec<(([u16; 4], [u16; 4]), u64)> = self.lines[bi]
            .swept_pins
            .iter()
            .filter_map(|(&(pe, pw), &pb)| {
                if pb == u64::MAX || active_set.contains(&(pe, pw)) || (pe == [0; 4] && pw == [0; 4])
                {
                    return None;
                }
                let np: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                if np <= 2 { Some(((pe, pw), pb)) } else { None }
            })
            .collect();
        swept_compact.sort_unstable_by_key(|&((pe, pw), pb)| (pb, pe, pw));
        for ((pe, pw), pb) in swept_compact {
            let np: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
            // Deterministic tie-break favoring 1-pin before 2-pin at equal `prev_b`.
            let w_tie = if np == 1 { 2 } else { 1 };
            consider(1, pb, w_tie, pe, pw);
        }
        // Also consider any 1-pin honor family (tier 0) — and, once `bi` already has multiple
        // states, any 2-pin honor family (tier 1, strictly after `bi`'s own 1-pin sweeps) —
        // already proven on any peer line that `bi` has not yet swept.
        let allow_peer_2pin = self.lines[bi].combo.states.len() >= 3;
        let bi_lb = self.lines[bi].lb();
        let mut bi_pinned_suits = 0u8;
        for st in &self.lines[bi].combo.states {
            let (spe, spw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
            let np: u32 = spe.iter().chain(spw.iter()).map(|x| x.count_ones()).sum();
            if np == 1 && count_layouts(st, self.ctx).saturating_mul(64) >= bi_lb {
                for s in 0..4 {
                    if (spe[s] | spw[s]) != 0 {
                        bi_pinned_suits |= 1u8 << s;
                    }
                }
            }
        }
        for (oi, other) in self.lines.iter().enumerate() {
            if oi == bi {
                continue;
            }
            for st in &other.combo.states {
                let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                let n_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                if n_pins == 0 || n_pins > if allow_peer_2pin { 2 } else { 1 } {
                    continue;
                }
                if self.lines[bi].swept_pins.contains_key(&(pe, pw)) {
                    continue;
                }
                let uncov =
                    uncovered_weight_vs_combo(&self.root, self.ctx, st, &self.lines[bi].combo);
                if uncov == 0 {
                    continue;
                }
                if n_pins == 1 {
                    // Substantial peer 1-pins (`>= 1/16` of `bi`'s LB, or `>= 1/64` when opening
                    // an entirely unpinned new suit on `bi` such as a 3rd-suit fallback finesse)
                    // sweep immediately at bucket 0; tiny sliver 1-pins run after `bi`'s primary
                    // `<= 800K` family completes its first escalation.
                    let is_new_suit = (0..4)
                        .any(|s| (pe[s] | pw[s]) != 0 && (bi_pinned_suits & (1u8 << s)) == 0);
                    let mult = if is_new_suit { 64u128 } else { 16u128 };
                    let p1_pb = if uncov.saturating_mul(mult) >= self.lines[bi].lb() {
                        0
                    } else {
                        3
                    };
                    consider(0, p1_pb, uncov, pe, pw);
                } else {
                    // Rank proven peer 2-pins right after `bi`'s initial 1-pin and mirror sweeps
                    // and ahead of empty `swept_pins` retries (`eff_key(1, 1) = (false, 2, 1)`).
                    consider(1, 1, uncov, pe, pw);
                }
            }
        }
        }
        // Also consider cross-suit conjunctions `A ∧ B` of two proven active families in `bi`
        // over disjoint suits (e.g. a 1-pin in suit s1 combined with a 1- or 2-pin in suit s2,
        // `|A| + |B| <= 3`) that have not yet been swept: harvests shapes where both independent
        // suit conditions are simultaneously required, using already-warm hints from `A` and `B`!
        let max_conj_pins = 3u32.saturating_add((self.step_count / 256) as u32);
        let max_part_pins = max_conj_pins.saturating_sub(1);
        let line_lb = self.lines[bi].lb();
        let mut active_small: Vec<(u128, u32, u8, u64, [u16; 4], [u16; 4])> = self.lines[bi]
            .combo
            .states
            .iter()
            .filter_map(|st| {
                let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                let np: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                if np == 0 || np > max_part_pins {
                    return None;
                }
                let w = count_layouts(st, self.ctx);
                let min_div = if conj_only { 128u128 } else { 256u128 };
                if w <= 1 || w.saturating_mul(min_div) < line_lb {
                    return None;
                }
                let parent_b = self.lines[bi]
                    .swept_pins
                    .get(&(pe, pw))
                    .copied()
                    .unwrap_or(0);
                let mut smask = 0u8;
                for s in 0..4 {
                    if (pe[s] | pw[s]) != 0 {
                        smask |= 1u8 << s;
                    }
                }
                Some((w, np, smask, parent_b, pe, pw))
            })
            .collect();
        let own_small_len = active_small.len();
        // On conflict-constrained branches (`!forbidden.is_empty()`), a cross-suit 1-pin `B`
        // proven on a peer line (e.g. `♦K(E)` on the parent) may have no standalone shapes outside
        // `forbidden` yet still combine productively as `A ∧ B` with `bi`'s own active pins `A`!
        if !self.lines[bi].forbidden.is_empty() && own_small_len > 0 {
            for (oi, other) in self.lines.iter().enumerate() {
                if oi == bi {
                    continue;
                }
                for st in &other.combo.states {
                    let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                    let np: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                    if np != 1 {
                        continue;
                    }
                    let w = count_layouts(st, self.ctx);
                    if w <= 1 || w.saturating_mul(128) < line_lb {
                        continue;
                    }
                    if active_small.iter().any(|x| x.4 == pe && x.5 == pw) {
                        continue;
                    }
                    let parent_b = other.swept_pins.get(&(pe, pw)).copied().unwrap_or(0);
                    let mut smask = 0u8;
                    for s in 0..4 {
                        if (pe[s] | pw[s]) != 0 {
                            smask |= 1u8 << s;
                        }
                    }
                    active_small.push((w, 1, smask, parent_b, pe, pw));
                }
            }
        }
        for i in 0..own_small_len {
            for j in (i + 1)..active_small.len() {
                let (wi, npi, smi, pbi, pei, pwi) = active_small[i];
                let (wj, npj, smj, pbj, pej, pwj) = active_small[j];
                if npi + npj > max_conj_pins || (smi & smj) != 0 {
                    continue;
                }
                let cpe = [
                    pei[0] | pej[0],
                    pei[1] | pej[1],
                    pei[2] | pej[2],
                    pei[3] | pej[3],
                ];
                let cpw = [
                    pwi[0] | pwj[0],
                    pwi[1] | pwj[1],
                    pwi[2] | pwj[2],
                    pwi[3] | pwj[3],
                ];
                let score_w = wi.min(wj);
                if let Some(&prev_cb) = self.lines[bi].swept_pins.get(&(cpe, cpw)) {
                    // If either parent family `A` or `B` has since been expanded at a higher
                    // budget (e.g. a secondary suit-break finesse unlocked `B`'s hints), re-sweep
                    // `A ∧ B` promptly at escalating `2 * prev_cb`!
                    let max_pb = pbi.max(pbj);
                    if prev_cb != u64::MAX
                        && npi + npj <= 3
                        && max_pb > prev_cb
                        && max_pb != u64::MAX
                    {
                        consider(0, prev_cb, score_w, cpe, cpw);
                    }
                } else {
                    let conj_tier = if npi + npj <= 3 { 0 } else { 1 };
                    let conj_pb = if npi + npj <= 2 { 1 } else { 2 };
                    consider(conj_tier, conj_pb, score_w, cpe, cpw);
                }
                // Exact Boolean fallback conjunctions `¬A ∧ B` and `A ∧ ¬B` for distinct-suit
                // 1-pins (`A ∨ B = A ⊔ (¬A ∧ B)`): when a major primary 1-pin `A` fails (`¬A`
                // swaps East <-> West), conditioning `B` on `¬A` eliminates `A`'s floating honor
                // and harvests disjoint second-chance shapes at half the search depth.
                let min_neg_div = 32u128.saturating_add((self.step_count / 128) as u128);
                if npi == 1 && npj == 1 && j < own_small_len {
                    if wi.saturating_mul(12) >= line_lb
                        && wi.saturating_mul(min_neg_div) >= self.total_layouts
                    {
                        let npe = [
                            pwi[0] | pej[0],
                            pwi[1] | pej[1],
                            pwi[2] | pej[2],
                            pwi[3] | pej[3],
                        ];
                        let npw = [
                            pei[0] | pwj[0],
                            pei[1] | pwj[1],
                            pei[2] | pwj[2],
                            pei[3] | pwj[3],
                        ];
                        if !self.lines[bi].swept_pins.contains_key(&(npe, npw)) {
                            consider(0, 2, score_w, npe, npw);
                        }
                    }
                    if wj.saturating_mul(12) >= line_lb
                        && wj.saturating_mul(min_neg_div) >= self.total_layouts
                    {
                        let npe = [
                            pei[0] | pwj[0],
                            pei[1] | pwj[1],
                            pei[2] | pwj[2],
                            pei[3] | pwj[3],
                        ];
                        let npw = [
                            pwi[0] | pej[0],
                            pwi[1] | pej[1],
                            pwi[2] | pej[2],
                            pwi[3] | pej[3],
                        ];
                        if !self.lines[bi].swept_pins.contains_key(&(npe, npw)) {
                            consider(0, 2, score_w, npe, npw);
                        }
                    }
                }
            }
        }
        // Promote queued causal/Boolean 2-pin refinements (strictly after `prev_b == 0` unswept
        // peer 1-pins, competing purely by uncovered weight against `prev_b == 1` conjunctions).
        let queued: Vec<(([u16; 4], [u16; 4]), u128)> = self.lines[bi]
            .queued_2pins
            .iter()
            .filter_map(|(&p, &w2)| {
                if !self.lines[bi].swept_pins.contains_key(&p) && w2 > 0 {
                    Some((p, w2))
                } else {
                    None
                }
            })
            .collect();
        for ((pe2, pw2), w2) in queued {
            let q_np: u32 = pe2.iter().chain(pw2.iter()).map(|m| m.count_ones()).sum();
            // Queued causal 1-pins (discovered from mixed non-winning breaks of an unpinned sweep,
            // e.g. a fallback side-suit finesse or doubleton honor drop on `4-2`) promote at top
            // `prev_b == 0` when substantial (`>= 1/16` of `line_lb`), or `prev_b == 3` when tiny;
            // 2-pins promote at `prev_b == 1` (`prev_b == 3` when tiny).
            let q_pb = if w2.saturating_mul(16) < line_lb {
                3
            } else if q_np <= 1 {
                0
            } else {
                1
            };
            consider(0, q_pb, w2, pe2, pw2);
        }
        if let Some((_, prev_b, cand_w, pe, pw)) = best_fam {
            let was_queued_2pin = self.lines[bi].queued_2pins.remove(&(pe, pw)).is_some();
            let base_floor = self.cfg.initial_leaf_budget.max(400_000);
            let purely_unpinned = self.lines[bi].combo.states.len() == 1
                && explicit_pins_relative_to_root(
                    &self.lines[bi].combo.states[0],
                    &self.root,
                    self.ctx,
                ) == ([0; 4], [0; 4]);
            let min_unpin_steps = if purely_unpinned {
                if !self.lines[bi].forbidden.is_empty() || Some(bi) != self.best_line_idx() {
                    0
                } else {
                    2
                }
            } else {
                16
            };
            if self.lines[bi].combo.states.len() <= 1
                && pe == [0; 4]
                && pw == [0; 4]
                && prev_b > 0
                && self.lines[bi].steps_taken < min_unpin_steps
            {
                return;
            }
            let pace_mult = (2u64).saturating_add(self.lines[bi].steps_taken / 8);
            if prev_b > base_floor.saturating_mul(pace_mult) {
                return;
            }
            let next_b = if prev_b <= 3 {
                // Fresh unswept family (peer 1-pin, mirror, cross-suit conjunction, or queued
                // 2-pin): harvest quickly at `base_floor` first, doubling smoothly (`800K -> 1.6M
                // -> 3.2M -> ...`) on subsequent anytime re-sweeps.
                base_floor
            } else {
                prev_b
                    .max(base_floor)
                    .saturating_mul(2)
                    .min(u64::MAX / 2)
            };
            let spawn_2pin =
                was_queued_2pin && cand_w.saturating_mul(4) >= self.lines[bi].lb().max(1);
            self.sweep_pin_with_hints(bi, pe, pw, next_b, false, spawn_2pin, true);
        }
    }

    /// Same-Lead Peer Fusion: when two active lines `A` and `B` share the same opening lead `c0`
    /// and `B` covers a pin family `(b_pe, b_pw)` with uncovered weight outside `A` (e.g. `♥J(W)`
    /// on `4♠ T2` vs `A`'s `♥J(E)`, or `♣Q(W)∧♣J(W)` / `♦K(E)` on `6NT T2` vs `A`'s `♣Q(W)`),
    /// warm `hint_tt` on a compact Core Pair `[1-shape rep(A), 1-shape rep(B)]` (~50ms) and
    /// sweep `(b_pe, b_pw)` directly into `A` via `sweep_pin_with_hints`!
    /// 100% sound (Phase B verifies the full exact union against `A`), zero new lines spawned!
    fn try_fuse_same_lead_peer(&mut self) {
        if self.lines.len() < 2 {
            return;
        }
        let stage = (self.step_count / 64).min(8) as u32;
        let fuse_b = self
            .cfg
            .initial_leaf_budget
            .max(600_000)
            .saturating_mul(1u64 << stage.min(3));

        // Pick the unfused same-lead pair `(A, B)` with the MAXIMUM projected post-fusion LB
        // `LB(A) + uncov(B \ A)`. On routine `% 8 == 0` ticks, require `proj > best_lb` so fusion
        // only fires when it can actually overtake the global incumbent; on `% 32 == 0` ticks,
        // also fuse secondary branches for full anytime consolidation.
        let best_lb = self.best_line_idx().map_or(0, |bi| self.lines[bi].lb());
        let allow_sub_incumbent = self.step_count % 32 == 0;
        let mut target_pair: Option<(u128, u128, usize, State, [u16; 4], [u16; 4], Option<Card>)> =
            None;
        for ai in 0..self.lines.len() {
            let c0 = self.lines[ai].root_lead;
            let a_id = self.lines[ai].id;
            let a_lb = self.lines[ai].lb();
            for bi in 0..self.lines.len() {
                if bi == ai || self.lines[bi].root_lead != c0 {
                    continue;
                }
                // Fuse when `A` is at least half as strong as `B` (`2 * LB(A) >= LB(B)`):
                // skips tiny junk lines (`0.4%`) while letting strong same-lead challengers
                // (`28%` vs `31%`) absorb compatible pin families from their sibling!
                if a_lb.saturating_mul(2) < self.lines[bi].lb() {
                    continue;
                }
                for st in &self.lines[bi].combo.states {
                    let (b_pe, b_pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                    if self
                        .fused_peer_pins
                        .get(&(a_id, b_pe, b_pw))
                        .is_some_and(|&prev_b| prev_b >= fuse_b)
                    {
                        continue;
                    }
                    // Never fuse a region that overlaps `A`'s explicit forbidden set `D`.
                    let mut st_allowed = vec![*st];
                    for f in &self.lines[ai].forbidden {
                        let mut next = Vec::new();
                        for p in st_allowed {
                            next.extend(subtract_state_from_region(&self.root, self.ctx, &p, f));
                        }
                        st_allowed = next;
                        if st_allowed.is_empty() {
                            break;
                        }
                    }
                    let uncov: u128 = st_allowed
                        .iter()
                        .map(|p| {
                            uncovered_weight_vs_combo(&self.root, self.ctx, p, &self.lines[ai].combo)
                        })
                        .sum();
                    let proj = a_lb.saturating_add(uncov);
                    if uncov > 0
                        && (allow_sub_incumbent || proj > best_lb)
                        && target_pair.as_ref().map_or(true, |tp| {
                            (proj, uncov) > (tp.0, tp.1)
                        })
                    {
                        target_pair = Some((proj, uncov, ai, *st, b_pe, b_pw, c0));
                    }
                }
            }
        }

        let Some((_, _, ai, b_st, b_pe, b_pw, c0)) = target_pair else {
            return;
        };
        let a_id = self.lines[ai].id;
        self.fused_peer_pins.insert((a_id, b_pe, b_pw), fuse_b);

        let Some(root_after) = apply_root_lead(&self.root, self.ctx, c0) else {
            return;
        };
        // Pick 1 heaviest shape from `A`'s heaviest state + 1 heaviest uncovered shape from `b_st`.
        let a_rep_after = self.lines[ai]
            .combo
            .states
            .iter()
            .max_by_key(|s| count_layouts(s, self.ctx))
            .and_then(|s0| {
                let (ape, apw) = explicit_pins_relative_to_root(s0, &self.root, self.ctx);
                s0.valid_shapes
                    .iter_ones()
                    .filter_map(|si| {
                        let mut one_sh = ShapeSet::EMPTY;
                        one_sh.set(si);
                        let one_st = build_state_with_explicit_pins(
                            &self.root, self.ctx, one_sh, &ape, &apw,
                        )?;
                        let w = count_layouts(&one_st, self.ctx);
                        let after = apply_root_lead(&one_st, self.ctx, c0)?;
                        Some((w, after))
                    })
                    .max_by_key(|&(w, _)| w)
                    .map(|(_, after)| after)
            });
        let mut b_cands: Vec<(u128, [u8; 4], State)> = b_st
            .valid_shapes
            .iter_ones()
            .filter_map(|si| {
                let mut one_sh = ShapeSet::EMPTY;
                one_sh.set(si);
                let one_st = build_state_with_explicit_pins(
                    &self.root, self.ctx, one_sh, &b_pe, &b_pw,
                )?;
                let uncov = uncovered_weight_vs_combo(
                    &self.root,
                    self.ctx,
                    &one_st,
                    &self.lines[ai].combo,
                );
                if uncov == 0 {
                    return None;
                }
                let after = apply_root_lead(&one_st, self.ctx, c0)?;
                Some((uncov, self.ctx.shapes[si], after))
            })
            .collect();

        if let Some(ra) = a_rep_after {
            self.solver.apply_hint_overlay(&self.lines[ai].hint_overlay);
            self.solver.clear_hint_write_log();
            let mut failed_shapes: Vec<[u8; 4]> = Vec::new();
            for _ in 0..3 {
                if b_cands.is_empty() {
                    break;
                }
                let pick_idx = if failed_shapes.is_empty() {
                    b_cands
                        .iter()
                        .enumerate()
                        .max_by_key(|&(_, (w, _, _))| *w)
                        .map(|(i, _)| i)
                } else {
                    b_cands
                        .iter()
                        .enumerate()
                        .max_by_key(|&(_, (w, sh, _))| {
                            let min_d: u32 = failed_shapes
                                .iter()
                                .map(|fsh| {
                                    (0..4)
                                        .map(|s| (sh[s] as i32 - fsh[s] as i32).unsigned_abs())
                                        .sum::<u32>()
                                })
                                .min()
                                .unwrap_or(0);
                            (min_d, *w)
                        })
                        .map(|(i, _)| i)
                };
                let Some(pi) = pick_idx else {
                    break;
                };
                let (_, b_sh, rb) = b_cands.swap_remove(pi);
                let pair = compress_states_by_pins(&root_after, self.ctx, &[ra, rb]);
                match can_make_union(&pair, self.ctx, self.target, &mut self.solver, fuse_b) {
                    Some(true) => {
                        // Save the freshly-warmed joint `[ra, rb]` hints into `ai`'s overlay so
                        // `sweep_pin_with_hints` does NOT overwrite them with stale pre-fusion hints!
                        let mut merged_overlay = self.lines[ai].hint_overlay.clone();
                        self.solver.drain_hint_writes_into(&mut merged_overlay);
                        let prev_lb = self.lines[ai].lb();
                        let saved_overlay = std::mem::replace(&mut self.lines[ai].hint_overlay, merged_overlay);
                        self.sweep_pin_with_hints(ai, b_pe, b_pw, fuse_b, true, false, true);
                        if self.lines[ai].lb() == prev_lb {
                            // Restore old overlay if fusion didn't grow `ai`.
                            self.lines[ai].hint_overlay = saved_overlay;
                        }
                        break;
                    }
                    Some(false) => {
                        failed_shapes.push(b_sh);
                    }
                    None => break,
                }
            }
        }
    }

    fn pick_contending_challenger(&self, best_idx: Option<usize>, best_lb: u128) -> Option<usize> {
        // UCB-style economic priority per active opening lead (including `best_idx` so once the
        // incumbent's lead is already getting Slot 1, Slot 2 gives fair turns to alternative
        // opening leads like `♣T`/`♣7` vs `♥5` on 6NT T2, while multiple sub-lines of a losing
        // lead like `♣A` on 4♠ T2 still share their lead's budget!).
        let lead_steps = |lead: Option<Card>| -> u128 {
            self.lines
                .iter()
                .filter(|l| l.root_lead == lead)
                .map(|l| l.steps_taken as u128)
                .sum()
        };
        let best_combo = best_idx.map(|bi| &self.lines[bi].combo);
        let best_lead = best_idx.and_then(|bi| self.lines[bi].root_lead);
        let novelty_bonus = |l: &CandidateLine| -> u128 {
            let Some(bc) = best_combo else {
                return 1;
            };
            if l.root_lead != best_lead {
                return 2;
            }
            let has_novel = l
                .combo
                .states
                .iter()
                .any(|st| uncovered_weight_vs_combo(&self.root, self.ctx, st, bc) > 0);
            if has_novel { 2 } else { 1 }
        };
        self.lines
            .iter()
            .enumerate()
            .filter(|&(i, l)| Some(i) != best_idx && l.ub() > best_lb && l.has_work())
            .max_by(|(_, a), (_, b)| {
                let da = (a.steps_taken as u128)
                    .saturating_mul(3)
                    .saturating_add(lead_steps(a.root_lead))
                    .saturating_add(4);
                let db = (b.steps_taken as u128)
                    .saturating_mul(3)
                    .saturating_add(lead_steps(b.root_lead))
                    .saturating_add(4);
                let sa = a
                    .lb()
                    .saturating_mul(10)
                    .saturating_add(a.ub())
                    .saturating_mul(novelty_bonus(a))
                    / da;
                let sb = b
                    .lb()
                    .saturating_mul(10)
                    .saturating_add(b.ub())
                    .saturating_mul(novelty_bonus(b))
                    / db;
                sa.cmp(&sb)
                    .then_with(|| b.steps_taken.cmp(&a.steps_taken))
                    .then_with(|| a.ub().cmp(&b.ub()))
                    .then_with(|| b.id.cmp(&a.id))
            })
            .map(|(i, _)| i)
    }

    fn pick_tier2_line(&self, best_idx: Option<usize>, best_lb: u128) -> Option<usize> {
        self.lines
            .iter()
            .enumerate()
            .filter(|&(i, l)| Some(i) != best_idx && l.ub() <= best_lb && l.has_work())
            .min_by(|(_, a), (_, b)| {
                a.steps_taken
                    .cmp(&b.steps_taken)
                    .then_with(|| b.lb().cmp(&a.lb()))
                    .then_with(|| a.id.cmp(&b.id))
            })
            .map(|(i, _)| i)
    }

    fn check_done(&mut self) {
        let global_empty = self.dd_heap.is_empty() && self.dead_heap.is_empty();
        let lines_empty = self.lines.iter().all(|l| !l.has_work());
        if global_empty
            && lines_empty
            && self.pending_alt_leads.is_empty()
            && self.deferred_spawns.is_empty()
        {
            self.done = true;
        }
    }

    fn do_root_check(&mut self) -> bool {
        // Fast concrete witness probe first.
        let shared = SharedState::from_state(&self.root, self.ctx);
        let witnesses = extract_up_to_two_witnesses(&self.root, self.ctx);
        let mut all_win = !witnesses.is_empty();
        let mut all_lose = !witnesses.is_empty();
        for &(ew, ww) in &witnesses {
            self.dd_concrete.reset_search_limits(Some(100_000));
            let (ok, _) = self
                .dd_concrete
                .can_make(&shared.to_dd_state(ew, ww), self.target);
            if !self.dd_concrete.aborted() {
                if ok {
                    all_lose = false;
                } else {
                    all_win = false;
                }
            }
        }
        if all_win {
            self.solver
                .reset_search_limits(Some(self.cfg.initial_dd_win_budget));
            let (ok, _) = self.solver.can_make(&self.root, self.ctx, self.target);
            if !self.solver.aborted() && ok {
                let leads = extract_line_leads(
                    &self.root,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    self.cfg.initial_dd_win_budget.min(150_000),
                );
                self.dd_win_layouts = self.total_layouts;
                self.dd_unknown_layouts = 0;
                self.spawn_line(self.root, leads);
                if let Some(l) = self.lines.first_mut() {
                    l.pending_live.clear();
                    l.pending_dead.clear();
                    l.pending_layouts = 0;
                }
                self.done = true;
                return true;
            }
        }
        if all_lose {
            let (ce, ab, _) = can_ever_make_fast_with_tt_nodes(
                &self.root,
                self.ctx,
                self.target,
                self.cfg.initial_dd_dead_budget,
                &mut self.dd_concrete,
                &mut self.dead_tt,
                None,
            );
            if !ab && !ce {
                self.dd_dead_layouts = self.total_layouts;
                self.dd_unknown_layouts = 0;
                self.done = true;
                return true;
            }
        }

        // Seed GlobalPartition with one unpinned item per valid shape (sorted by weight in the
        // heap), so unpinned winning shapes (e.g. ♥3-3, ♣3-3) certify immediately before honor
        // pins shatter them, and dead shapes certify cleanly!
        let mut shape_seeds: Vec<(u128, State)> = Vec::new();
        for sidx in self.root.valid_shapes.iter_ones() {
            let mut sh_st = self.root;
            sh_st.valid_shapes = ShapeSet::EMPTY;
            sh_st.valid_shapes.set(sidx);
            sh_st.propagate_forced_pins(self.ctx);
            let w = count_layouts(&sh_st, self.ctx);
            if w > 0 {
                shape_seeds.push((w, sh_st));
            }
        }
        if shape_seeds.is_empty() {
            self.done = true;
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if shape_seeds.len() >= 8 && parallel_phase_a::is_parallel() {
            let prescreen_b = (self.cfg.initial_dd_dead_budget / 4).max(20_000);
            let batch: Vec<(State, u64)> = shape_seeds
                .iter()
                .map(|&(_, st)| (st, prescreen_b))
                .collect();
            let outcomes = parallel_phase_a::run_dd_dead_batch(&batch, self.ctx, self.target);
            for ((w, sh_st), out) in shape_seeds.into_iter().zip(outcomes) {
                match out {
                    parallel_phase_a::DdDeadOutcome::ProvenDead => {
                        self.record_dd_dead(&sh_st, w);
                    }
                    parallel_phase_a::DdDeadOutcome::AllWitnessesLost => {
                        self.push_global_item(0, w, self.cfg.initial_dd_dead_budget, sh_st);
                    }
                    parallel_phase_a::DdDeadOutcome::HasWinOrAbort => {
                        self.push_global_item(1, w, self.cfg.initial_dd_win_budget, sh_st);
                    }
                }
            }
            self.check_done();
            return true;
        }
        for (w, sh_st) in shape_seeds {
            self.push_global_item(1, w, self.cfg.initial_dd_win_budget, sh_st);
        }
        true
    }

    fn push_global_item(&mut self, win_tier: u8, weight: u128, budget: u64, state: State) {
        if weight == 0 {
            return;
        }
        let item = GlobalWorkItem {
            win_tier,
            weight,
            budget,
            seq: self.dd_seq,
            state,
        };
        self.dd_seq = self.dd_seq.wrapping_add(1);
        if win_tier == 0 {
            self.dead_heap.push(item);
        } else {
            self.dd_heap.push(item);
        }
    }

    fn record_dd_dead(&mut self, st: &State, weight: u128) {
        self.dd_dead_layouts = self.dd_dead_layouts.saturating_add(weight);
        self.dd_unknown_layouts = self.dd_unknown_layouts.saturating_sub(weight);
        let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
        if pe == [0; 4] && pw == [0; 4] {
            for sidx in st.valid_shapes.iter_ones() {
                self.dead_shapes.set(sidx);
            }
        }
        // Prune from every active line's pending heaps (tightens UB of all lines!).
        for line in &mut self.lines {
            line.subtract_from_pending(&self.root, self.ctx, st);
        }
    }

    /// Collects ALL causally decisive honor refinements `(base_pe | p_pe, base_pw | p_pw)` on
    /// `state` (evaluated after `first_lead`) via **Causal Pin Duality** (~0.3ms/honor):
    /// 1. Conjunctive sensitivity (`WIN -> LOSS` on `win_ws`): exposes necessary honors in `A ∧ B`.
    /// 2. Disjunctive sensitivity (`LOSS -> WIN` on `loss_w`): exposes sufficient honors in `A ∨ B`
    ///    (e.g. both `♦K(E)` and `♣Q(W)` when a winning witness happens to satisfy both!).
    fn discover_causal_pins(
        &mut self,
        idx: usize,
        state: &State,
        first_lead: Option<Card>,
        win_ws: &[([SuitMask; 4], [SuitMask; 4])],
        loss_w: Option<([SuitMask; 4], [SuitMask; 4])>,
        base_pe: [u16; 4],
        base_pw: [u16; 4],
        sweep_budget: u64,
    ) -> Vec<([u16; 4], [u16; 4])> {
        let mut out: Vec<([u16; 4], [u16; 4])> = Vec::new();
        if state.valid_shapes.iter_ones().count() != 1 || (win_ws.is_empty() && loss_w.is_none()) {
            return out;
        }
        let eval_st = match first_lead {
            Some(c0) => state.apply_move(self.ctx, c0).unwrap_or(*state),
            None => *state,
        };
        let shared = SharedState::from_state(&eval_st, self.ctx);
        let dd_b = (sweep_budget / 3).max(100_000);
        for &(w_ew, w_ww) in win_ws {
            for s in 0..4 {
                // Focus on honors & high intermediates (rank >= 7, i.e. 9..A) when scanning all
                // causal pins so we don't waste DD probes on 15 spot cards.
                let mut m = state.floating[s] & !((1u16 << 7) - 1);
                while m != 0 {
                    let r = 15 - m.leading_zeros() as u8;
                    let bit = 1u16 << r;
                    m ^= bit;
                    let in_e = (w_ew[s] & bit) != 0;
                    let mut pe = base_pe;
                    let mut pw = base_pw;
                    if in_e {
                        pe[s] |= bit;
                    } else {
                        pw[s] |= bit;
                    }
                    if self
                        .lines[idx]
                        .swept_pins
                        .get(&(pe, pw))
                        .is_some_and(|&prev_b| prev_b >= sweep_budget)
                        || out.contains(&(pe, pw))
                    {
                        continue;
                    }
                    let Some((e2, w2)) =
                        swap_floating_card(w_ew, w_ww, state.floating[s], s, bit, in_e)
                    else {
                        continue;
                    };
                    self.dd_concrete.reset_search_limits(Some(dd_b));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(e2, w2), self.target);
                    if !self.dd_concrete.aborted() && !ok {
                        out.push((pe, pw));
                    }
                }
            }
        }
        // Dual pass: flip honors on `loss_w` (`LOSS -> WIN`) to expose disjunctive pins `A ∨ B`!
        if let Some((l_ew, l_ww)) = loss_w {
            for s in 0..4 {
                let mut m = state.floating[s] & !((1u16 << 7) - 1);
                while m != 0 {
                    let r = 15 - m.leading_zeros() as u8;
                    let bit = 1u16 << r;
                    m ^= bit;
                    let currently_in_e = (l_ew[s] & bit) != 0;
                    let target_in_e = !currently_in_e;
                    let mut pe = base_pe;
                    let mut pw = base_pw;
                    if target_in_e {
                        pe[s] |= bit;
                    } else {
                        pw[s] |= bit;
                    }
                    if self
                        .lines[idx]
                        .swept_pins
                        .get(&(pe, pw))
                        .is_some_and(|&prev_b| prev_b >= sweep_budget)
                        || out.contains(&(pe, pw))
                    {
                        continue;
                    }
                    let Some((e2, w2)) =
                        swap_floating_card(l_ew, l_ww, state.floating[s], s, bit, currently_in_e)
                    else {
                        continue;
                    };
                    self.dd_concrete.reset_search_limits(Some(dd_b));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(e2, w2), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        out.push((pe, pw));
                    }
                }
            }
        }
        // Order discovered pins by highest newly-pinned card rank descending (preserving
        // WIN->LOSS before LOSS->WIN on ties) so major honors (A, K, Q, J) always sweep before
        // minor intermediates (T, 9) across all four suits.
        let added_rank = |p: &([u16; 4], [u16; 4])| -> u8 {
            let mut best = 0u8;
            for s in 0..4 {
                let added = (p.0[s] & !base_pe[s]) | (p.1[s] & !base_pw[s]);
                if added != 0 {
                    let r = 15 - added.leading_zeros() as u8;
                    if r > best {
                        best = r;
                    }
                }
            }
            best
        };
        out.sort_by_key(|p| std::cmp::Reverse(added_rank(p)));
        out
    }

    /// Counterfactual causal split: given one or more concrete DD-winning witnesses `win_ws` on a
    /// single-shape region, tests flipping floating cards (swapping with a same-suit partner card
    /// to preserve suit lengths) via fast concrete DD (~0.3ms) to find a causally decisive card
    /// that turns a winning witness into a loss (e.g. `♦K` or `♣Q` instead of an irrelevant `♠Q`)!
    /// Returns `(win_child, lose_child, proved_mixed)`:
    /// - `proved_mixed == true` means a concrete DD-losing layout inside `state` was found, so
    ///   `state` is **mathematically proven NOT 100% SD-winnable** and must be split immediately
    ///   (zero wasted budget escalation!).
    /// - `proved_mixed == false` means no single-card flip lost DD (fallback guided split).
    fn split_region_causal(
        &mut self,
        state: &State,
        first_lead: Option<Card>,
        win_ws: &[([SuitMask; 4], [SuitMask; 4])],
        loss_w: Option<([SuitMask; 4], [SuitMask; 4])>,
    ) -> Option<(State, State, bool)> {
        if state.valid_shapes.iter_ones().count() == 1 && !win_ws.is_empty() {
            let eval_st = match first_lead {
                Some(c0) => state.apply_move(self.ctx, c0).unwrap_or(*state),
                None => *state,
            };
            let shared = SharedState::from_state(&eval_st, self.ctx);
            let (base_pe, base_pw) = explicit_pins_relative_to_root(state, &self.root, self.ctx);
            for &(w_ew, w_ww) in win_ws {
                // Prefer cards that differ from `loss_w` if available; otherwise test all floating
                // cards (highest rank first) on `w_ew`.
                let mut cand_cards: Vec<(u8, usize, u16, bool)> = Vec::new();
                for s in 0..4 {
                    let mask = if let Some((l_ew, _)) = loss_w {
                        let d = (w_ew[s] ^ l_ew[s]) & state.floating[s];
                        if d != 0 { d } else { state.floating[s] }
                    } else {
                        state.floating[s]
                    };
                    let mut m = mask;
                    while m != 0 {
                        let r = 15 - m.leading_zeros() as u8;
                        let bit = 1u16 << r;
                        m ^= bit;
                        let in_e = (w_ew[s] & bit) != 0;
                        cand_cards.push((r, s, bit, in_e));
                    }
                }
                cand_cards.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                for &(_, s, bit, in_e) in &cand_cards {
                    let Some((e2, w2)) =
                        swap_floating_card(w_ew, w_ww, state.floating[s], s, bit, in_e)
                    else {
                        continue;
                    };
                    self.dd_concrete.reset_search_limits(Some(150_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(e2, w2), self.target);
                    if !self.dd_concrete.aborted() && !ok {
                        let mut pe_l = base_pe;
                        let mut pw_r = base_pw;
                        pe_l[s] |= bit;
                        pw_r[s] |= bit;
                        if let (Some(east_st), Some(west_st)) = (
                            build_state_with_explicit_pins(
                                &self.root,
                                self.ctx,
                                state.valid_shapes,
                                &pe_l,
                                &base_pw,
                            ),
                            build_state_with_explicit_pins(
                                &self.root,
                                self.ctx,
                                state.valid_shapes,
                                &base_pe,
                                &pw_r,
                            ),
                        ) {
                            return Some(if in_e {
                                (east_st, west_st, true)
                            } else {
                                (west_st, east_st, true)
                            });
                        }
                    }
                }
            }
            // Dual causal split (`LOSS -> WIN`): when `win_ws` satisfies a disjunction `A ∨ B`
            // (so no single-card flip on `win_ws` turns it into a loss), test single-card flips on
            // `loss_w` among cards differing from `win_ws[0]` (highest rank first) so we split on
            // a causally sufficient honor `A` rather than an irrelevant syntactic difference!
            if let Some((l_ew, l_ww)) = loss_w {
                let (w0_ew, _) = win_ws[0];
                let mut diff_cards: Vec<(u8, usize, u16, bool)> = Vec::new();
                for s in 0..4 {
                    let mut m = (w0_ew[s] ^ l_ew[s]) & state.floating[s];
                    while m != 0 {
                        let r = 15 - m.leading_zeros() as u8;
                        let bit = 1u16 << r;
                        m ^= bit;
                        let loss_in_e = (l_ew[s] & bit) != 0;
                        diff_cards.push((r, s, bit, loss_in_e));
                    }
                }
                diff_cards.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                // Prefer any pure 1-pin sufficient flip (`0` covering-witness DD losses) over a
                // higher-rank partial flip; otherwise preserve the first (highest-rank) flip.
                let mut first_dual: Option<(State, State)> = None;
                for &(_, s, bit, loss_in_e) in &diff_cards {
                    let Some((e2, w2)) =
                        swap_floating_card(l_ew, l_ww, state.floating[s], s, bit, loss_in_e)
                    else {
                        continue;
                    };
                    self.dd_concrete.reset_search_limits(Some(150_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(e2, w2), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        let mut pe_l = base_pe;
                        let mut pw_r = base_pw;
                        pe_l[s] |= bit;
                        pw_r[s] |= bit;
                        if let (Some(east_st), Some(west_st)) = (
                            build_state_with_explicit_pins(
                                &self.root,
                                self.ctx,
                                state.valid_shapes,
                                &pe_l,
                                &base_pw,
                            ),
                            build_state_with_explicit_pins(
                                &self.root,
                                self.ctx,
                                state.valid_shapes,
                                &base_pe,
                                &pw_r,
                            ),
                        ) {
                            let (win_st, lose_st) = if !loss_in_e {
                                (east_st, west_st)
                            } else {
                                (west_st, east_st)
                            };
                            let cov = self.extract_covering_witnesses(&win_st);
                            let all_cov_win = !cov.is_empty()
                                && cov.iter().all(|&(ce, cw)| {
                                    self.dd_concrete.reset_search_limits(Some(150_000));
                                    let (cok, _) = self
                                        .dd_concrete
                                        .can_make(&shared.to_dd_state(ce, cw), self.target);
                                    !self.dd_concrete.aborted() && cok
                                });
                            if all_cov_win {
                                return Some((win_st, lose_st, true));
                            }
                            if first_dual.is_none() {
                                first_dual = Some((win_st, lose_st));
                            }
                        }
                    }
                }
                if let Some((ws, ls)) = first_dual {
                    return Some((ws, ls, true));
                }
            }
            // Counterfactual DD-PV divergence split (when `loss_w.is_none()` and no 1-card flip on
            // `win_ws` lost DD — e.g. a 100% DD-live two-way guess `E:Q ∨ W:Q` or multi-lead
            // disjunction `(lead1 ∧ A) ∨ (lead2 ∧ B)`): walk `w0`'s winning DD line alongside an
            // opposing witness `w1` until the first declarer play `dc` that fails on `w1`, then
            // causally isolate the floating card separating `w0` from `w1` after `dc`.
            if loss_w.is_none() && win_ws.len() >= 2 {
                if let Some(pair) =
                    self.split_by_pv_divergence(state, &eval_st, &base_pe, &base_pw, win_ws)
                {
                    return Some(pair);
                }
            }
        }
        if let (Some(&(w_ew, _)), Some((l_ew, _))) = (win_ws.first(), loss_w) {
            if let Some((_, left, right)) =
                split_dd_region_guided(state, self.ctx, Some((&w_ew, &l_ew)))
            {
                return Some((left, right, true));
            }
        }
        split_dd_region_guided(state, self.ctx, None).map(|(_, l, r)| (l, r, false))
    }

    fn split_by_pv_divergence(
        &mut self,
        state: &State,
        eval_st: &State,
        base_pe: &[u16; 4],
        base_pw: &[u16; 4],
        win_ws: &[([SuitMask; 4], [SuitMask; 4])],
    ) -> Option<(State, State, bool)> {
        self.split_by_pv_divergence_pins(state, eval_st, base_pe, base_pw, win_ws, false)
            .map(|(l, r, _)| (l, r, true))
    }

    fn split_by_pv_divergence_pins(
        &mut self,
        state: &State,
        eval_st: &State,
        base_pe: &[u16; 4],
        base_pw: &[u16; 4],
        win_ws: &[([SuitMask; 4], [SuitMask; 4])],
        obey_hints: bool,
    ) -> Option<(State, State, Vec<([u16; 4], [u16; 4])>)> {
        if win_ws.len() < 2 {
            return None;
        }
        let (mut e0, mut w0) = win_ws[0];
        let (mut e1, mut w1) = win_ws[1..]
            .iter()
            .copied()
            .max_by_key(|&(ea, _)| {
                (0..4)
                    .map(|s| ((ea[s] ^ e0[s]) & state.floating[s]).count_ones())
                    .sum::<u32>()
            })?;
        let mut cur_sym = *eval_st;
        for _ in 0..48 {
            if cur_sym.tricks_ns >= self.target || cur_sym.remaining_tricks_ctx(self.ctx) == 0 {
                break;
            }
            let cp = cur_sym.current_player();
            if cp.is_declarer_side() {
                let hinted = if obey_hints {
                    self.solver
                        .probe_strategy_hint(&cur_sym, self.ctx.trump)
                        .filter(|&hc| cur_sym.apply_move(self.ctx, hc).is_some())
                } else {
                    None
                };
                let dc = if let Some(hc) = hinted {
                    hc
                } else {
                    let sh = SharedState::from_state(&cur_sym, self.ctx);
                    self.dd_concrete.reset_search_limits(Some(50_000));
                    let (ok0, mv0, _) = self
                        .dd_concrete
                        .can_make_full(&sh.to_dd_state(e0, w0), self.target);
                    if self.dd_concrete.aborted() || !ok0 {
                        break;
                    }
                    mv0?
                };
                let next_sym = cur_sym.apply_move(self.ctx, dc)?;
                if hinted.is_none() {
                    let nsh = SharedState::from_state(&next_sym, self.ctx);
                    self.dd_concrete.reset_search_limits(Some(50_000));
                    let (ok1, _) = self
                        .dd_concrete
                        .can_make(&nsh.to_dd_state(e1, w1), self.target);
                    if self.dd_concrete.aborted() {
                        break;
                    }
                    if !ok1 {
                        let mut diffs: Vec<(u8, usize, u16, bool)> = Vec::new();
                        for s in 0..4 {
                            let mut m = (e0[s] ^ e1[s]) & state.floating[s] & next_sym.floating[s];
                            while m != 0 {
                                let r = 15 - m.leading_zeros() as u8;
                                let bit = 1u16 << r;
                                m ^= bit;
                                diffs.push((r, s, bit, (e0[s] & bit) != 0));
                            }
                        }
                        diffs.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                        let mut split_choice: Option<(usize, u16, bool)> = None;
                        let mut pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
                        let make_pin = |s: usize, bit: u16, in_e: bool| {
                            let (mut pe, mut pw) = (*base_pe, *base_pw);
                            if in_e {
                                pe[s] |= bit;
                            } else {
                                pw[s] |= bit;
                            }
                            (pe, pw)
                        };
                        // 1. Disjunctive `LOSS -> WIN` flips on `w1` (exposes standalone 1-pin rescues).
                        for &(_, s, bit, in_e0) in &diffs {
                            let Some((eb, wb)) =
                                swap_floating_card(e1, w1, next_sym.floating[s], s, bit, !in_e0)
                            else {
                                continue;
                            };
                            self.dd_concrete.reset_search_limits(Some(50_000));
                            let (okb, _) = self
                                .dd_concrete
                                .can_make(&nsh.to_dd_state(eb, wb), self.target);
                            if !self.dd_concrete.aborted() && okb {
                                if split_choice.is_none() {
                                    split_choice = Some((s, bit, in_e0));
                                }
                                let p = make_pin(s, bit, in_e0);
                                if !pins.contains(&p) {
                                    pins.push(p);
                                    if pins.len() >= 4 {
                                        break;
                                    }
                                }
                            }
                        }
                        // 2. Conjunctive `WIN -> LOSS` flips on `w0`.
                        if pins.len() < 4 {
                            for &(_, s, bit, in_e0) in &diffs {
                                let p = make_pin(s, bit, in_e0);
                                if pins.contains(&p) {
                                    continue;
                                }
                                let Some((ea, wa)) =
                                    swap_floating_card(e0, w0, next_sym.floating[s], s, bit, in_e0)
                                else {
                                    continue;
                                };
                                self.dd_concrete.reset_search_limits(Some(50_000));
                                let (oka, _) = self
                                    .dd_concrete
                                    .can_make(&nsh.to_dd_state(ea, wa), self.target);
                                if !self.dd_concrete.aborted() && !oka {
                                    if split_choice.is_none() {
                                        split_choice = Some((s, bit, in_e0));
                                    }
                                    pins.push(p);
                                    if pins.len() >= 4 {
                                        break;
                                    }
                                }
                            }
                        }
                        let (s, bit, win_in_e) = split_choice?;
                        let (mut pe_l, mut pw_r) = (*base_pe, *base_pw);
                        pe_l[s] |= bit;
                        pw_r[s] |= bit;
                        let est = build_state_with_explicit_pins(
                            &self.root,
                            self.ctx,
                            state.valid_shapes,
                            &pe_l,
                            base_pw,
                        )?;
                        let wst = build_state_with_explicit_pins(
                            &self.root,
                            self.ctx,
                            state.valid_shapes,
                            base_pe,
                            &pw_r,
                        )?;
                        return Some(if win_in_e {
                            (est, wst, pins)
                        } else {
                            (wst, est, pins)
                        });
                    }
                }
                cur_sym = next_sym;
            } else {
                let is_east = cp == crate::types::Player::East;
                let (h0, o0, h1, o1) = if is_east {
                    (&mut e0, &mut w0, &mut e1, &mut w1)
                } else {
                    (&mut w0, &mut e0, &mut w1, &mut e1)
                };
                let _ = o0;
                let cs = if cur_sym.trick_len > 0 {
                    let ls = cur_sym.trick_cards[0].suit_idx();
                    if h0[ls] != 0 && h1[ls] != 0 {
                        Some(ls)
                    } else if h0[ls] == 0 && h1[ls] == 0 {
                        (0..4)
                            .find(|&s| (h0[s] & h1[s]) != 0)
                            .or_else(|| (0..4).find(|&s| h0[s] != 0 && h1[s] != 0))
                    } else {
                        None
                    }
                } else {
                    (0..4)
                        .find(|&s| (h0[s] & h1[s]) != 0)
                        .or_else(|| (0..4).find(|&s| h0[s] != 0 && h1[s] != 0))
                }?;
                let shared_m = h0[cs] & h1[cs];
                let r = if shared_m != 0 {
                    shared_m.trailing_zeros() as u8
                } else {
                    // Disjoint extremes (e.g. `low-to-East` vs `high-to-East`): align a floating
                    // low spot card `r0` from `o1[cs]` with `h1[cs]`'s lowest floating card `r1`,
                    // preserving suit lengths and every high honor in `(e1, w1)`.
                    let fl = cur_sym.floating[cs];
                    let m0 = h0[cs] & o1[cs] & fl;
                    let m1 = h1[cs] & fl;
                    if m0 == 0 || m1 == 0 {
                        return None;
                    }
                    let r0 = m0.trailing_zeros() as u8;
                    let r1 = m1.trailing_zeros() as u8;
                    let swap = (1u16 << r0) | (1u16 << r1);
                    h1[cs] ^= swap;
                    o1[cs] ^= swap;
                    r0
                };
                let bit = 1u16 << r;
                let card = Card::new(crate::types::Suit::from_usize(cs), r);
                cur_sym = cur_sym.apply_move(self.ctx, card)?;
                h0[cs] ^= bit;
                h1[cs] ^= bit;
            }
        }
        None
    }

        /// Generates up to 6 deterministic concrete witnesses forming a strength-2 covering array over
    /// the 4 suits: for every pair of suits `(s1, s2)`, all 4 honor-orientation combinations
    /// `(E,E), (E,W), (W,E), (W,W)` are tested! This immediately exposes opposite-direction
    /// 2-finesse disjunctions (e.g. `♦K(E) ∨ ♣Q(W)`) in ~1ms instead of falsely passing 2/2.
    fn extract_covering_witnesses(&self, st: &State) -> Vec<([SuitMask; 4], [SuitMask; 4])> {
        covering_witnesses_for(st, self.ctx)
    }

    fn do_global_dd_step(&mut self) {
        // Interleave 1 dead_heap batch every 4 global steps so both DD_dead and DD_win advance.
        let use_dead = !self.dead_heap.is_empty()
            && (self.dd_heap.is_empty()
                || if !self.lines.is_empty() {
                    (self.step_count / 4) % 2 == 1
                } else {
                    (self.step_count / 4) % 4 == 3
                });
        #[cfg(not(target_arch = "wasm32"))]
        if use_dead && self.dead_heap.len() >= 4 && parallel_phase_a::is_parallel() {
            let mut popped = Vec::with_capacity(16);
            while popped.len() < 16 {
                let Some(it) = self.dead_heap.pop() else {
                    break;
                };
                popped.push(it);
            }
            let batch: Vec<(State, u64)> = popped
                .iter()
                .map(|it| {
                    let n_fl: u32 = it.state.floating.iter().map(|m| m.count_ones()).sum();
                    let eb = if n_fl > 18 {
                        (it.budget / 4).max(20_000)
                    } else {
                        it.budget
                    };
                    (it.state, eb)
                })
                .collect();
            let outcomes = parallel_phase_a::run_dd_dead_batch(&batch, self.ctx, self.target);
            for (it, out) in popped.into_iter().zip(outcomes) {
                match out {
                    parallel_phase_a::DdDeadOutcome::ProvenDead => {
                        self.record_dd_dead(&it.state, it.weight);
                    }
                    parallel_phase_a::DdDeadOutcome::AllWitnessesLost => {
                        if let Some((_, left, right)) =
                            split_dd_region_guided(&it.state, self.ctx, None)
                        {
                            let wl = count_layouts(&left, self.ctx);
                            let wr = count_layouts(&right, self.ctx);
                            if wl > 0 && wr > 0 && wl + wr == it.weight {
                                self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                                self.push_global_item(
                                    0,
                                    wl,
                                    self.cfg.initial_dd_dead_budget,
                                    left,
                                );
                                self.push_global_item(
                                    0,
                                    wr,
                                    self.cfg.initial_dd_dead_budget,
                                    right,
                                );
                                continue;
                            }
                        }
                        self.push_global_item(
                            0,
                            it.weight,
                            it.budget.saturating_mul(2).min(u64::MAX / 2),
                            it.state,
                        );
                    }
                    parallel_phase_a::DdDeadOutcome::HasWinOrAbort => {
                        self.push_global_item(1, it.weight, it.budget, it.state);
                    }
                }
            }
            return;
        }
        let Some(item) = (if use_dead {
            self.dead_heap.pop()
        } else {
            self.dd_heap.pop()
        }) else {
            return;
        };

        let st = item.state;
        let w = item.weight;
        let shared = SharedState::from_state(&st, self.ctx);
        let witnesses = extract_up_to_two_witnesses(&st, self.ctx);
        let mut any_win = false;
        let mut any_lose = false;
        let mut win_ws: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::new();
        let mut first_loss_witness: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        for &(ew, ww) in &witnesses {
            self.dd_concrete.reset_search_limits(Some(100_000));
            let (ok, _) = self
                .dd_concrete
                .can_make(&shared.to_dd_state(ew, ww), self.target);
            if !self.dd_concrete.aborted() {
                if ok {
                    any_win = true;
                    win_ws.push((ew, ww));
                } else {
                    any_lose = true;
                    if first_loss_witness.is_none() {
                        first_loss_witness = Some((ew, ww));
                    }
                }
            }
        }
        let n_fl_st: u32 = st.floating.iter().map(|m| m.count_ones()).sum();
        // Match `do_line_residual_step` witness coverage on large single-shape regions:
        // 1. If both low-to-East witnesses lost, probe the antipodal high-to-East witness (~0.2ms)
        //    so East-honor-dependent lines split immediately instead of diverting to `dead_heap`.
        // 2. If both extreme witnesses won, probe the OA(8,4,2,3) strength-3 covering array (~0.8ms)
        //    so opposite-direction 2/3-suit disjunctions split causally instead of burning millions
        //    of symbolic nodes on unpinned aborts.
        if (!self.lines.is_empty() || item.win_tier >= 2 || self.step_count >= 2)
            && !any_win
            && any_lose
            && n_fl_st > 12
        {
            if let Some((ew, ww)) = high_to_east_witness(&st, self.ctx) {
                if !witnesses.contains(&(ew, ww)) {
                    self.dd_concrete.reset_search_limits(Some(80_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        any_win = true;
                        win_ws.push((ew, ww));
                    }
                }
            }
            // If no line has spawned after the initial shapes, also probe the OA(8,4,2,3) covering
            // array on substantial single-shape regions (~0.4ms) so mixed East+West honor contracts
            // (where both all-W and all-E lose DD) split causally instead of emptying into `dead_heap`.
            if !any_win
                && self.lines.is_empty()
                && self.step_count >= 2
                && st.valid_shapes.single_index().is_some()
                && w.saturating_mul(128) >= self.total_layouts
            {
                for (ew, ww) in self.extract_covering_witnesses(&st) {
                    if witnesses.contains(&(ew, ww)) {
                        continue;
                    }
                    self.dd_concrete.reset_search_limits(Some(60_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        any_win = true;
                        win_ws.push((ew, ww));
                        break;
                    }
                }
            }
        } else if any_win && !any_lose && n_fl_st > 14 {
            for (ew, ww) in self.extract_covering_witnesses(&st) {
                if witnesses.contains(&(ew, ww)) {
                    continue;
                }
                self.dd_concrete.reset_search_limits(Some(80_000));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&shared.to_dd_state(ew, ww), self.target);
                if !self.dd_concrete.aborted() {
                    if ok {
                        if win_ws.len() < 4 {
                            win_ws.push((ew, ww));
                        }
                    } else {
                        any_lose = true;
                        first_loss_witness = Some((ew, ww));
                        break;
                    }
                }
            }
        }

        // Case 1: All sampled witnesses lost DD -> try certifying DD-dead, else split.
        if !any_win && any_lose {
            let n_fl: u32 = st.floating.iter().map(|m| m.count_ones()).sum();
            let eff_dead_b = if n_fl > 18 {
                (item.budget / 4).max(20_000)
            } else {
                item.budget
            };
            let (ce, ab, _) = can_ever_make_fast_with_tt_nodes(
                &st,
                self.ctx,
                self.target,
                eff_dead_b,
                &mut self.dd_concrete,
                &mut self.dead_tt,
                None,
            );
            if !ab && !ce {
                self.record_dd_dead(&st, w);
                return;
            }
            if let Some((_, left, right)) = split_dd_region_guided(&st, self.ctx, None) {
                let wl = count_layouts(&left, self.ctx);
                let wr = count_layouts(&right, self.ctx);
                if wl > 0 && wr > 0 && wl + wr == w {
                    self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                    self.push_global_item(0, wl, self.cfg.initial_dd_dead_budget, left);
                    self.push_global_item(0, wr, self.cfg.initial_dd_dead_budget, right);
                    return;
                }
            }
            // Unsplittable: re-queue at 2x budget (iterative deepening).
            self.push_global_item(0, w, item.budget.saturating_mul(2).min(u64::MAX / 2), st);
            return;
        }

        // Depth-first continuation tier for the single active winning child during first-line
        // bootstrap: once a `win_tier >= 2` region already has `>= 4` explicit pins (`16 / 2^4 <= 1`),
        // promote only `win_c` to `win_tier = 3` so it finishes certifying the first seed in O(n_fl)
        // steps (then peels redundant pins in `unpin_seed`) instead of triggering breadth-first
        // splitting across hundreds of unsplit shapes while `lines` is still empty.
        let cur_npins: u32 = if self.lines.is_empty() && item.win_tier >= 2 {
            let (spe, spw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
            spe.iter().chain(spw.iter()).map(|m| m.count_ones()).sum()
        } else {
            0
        };
        let drill_wt: u8 = if self.lines.is_empty() && item.win_tier >= 2 && cur_npins >= 4 {
            3
        } else {
            2
        };

        // Case 2: All sampled witnesses won DD -> try certifying SD-live, else escalate/split.
        if any_win && !any_lose {
            let n_sh = st.valid_shapes.iter_ones().count();
            if n_sh <= 4 {
                // Fast unpinned bootstrap: if no line exists yet and an unpinned single shape has
                // all sampled witnesses winning DD, check single-card counterfactual flips first.
                // If any flip loses DD, split immediately (zero wasted symbolic solve); if every
                // single-card flip still wins DD, give `can_make` enough budget to certify the
                // core unpinned suit-break family in one step instead of 3 escalation rounds.
                let is_unpinned_bootstrap = self.lines.is_empty()
                    && n_sh == 1
                    && w.saturating_mul(32) >= self.total_layouts
                    && {
                        let (spe, spw) =
                            explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                        spe == [0; 4] && spw == [0; 4]
                    };
                if self.lines.is_empty() && n_sh == 1 {
                    // Counterfactual soundness: if flipping any single floating card in `win_ws[0]`
                    // loses DD, `st` contains a DD-dead layout and CANNOT be 100% SD-winnable —
                    // split immediately (~0.5ms) instead of running a doomed 1M-node solve. Passing
                    // `&win_ws[..1]` skips PV-divergence splits so truly 100%-SD-cold shapes go
                    // straight to `can_make(&st)`.
                    if let Some((win_c, lose_c, true)) =
                        self.split_region_causal(&st, None, &win_ws[..1], None)
                    {
                        let wl = count_layouts(&win_c, self.ctx);
                        let wr = count_layouts(&lose_c, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                            self.push_global_item(
                                drill_wt,
                                wl,
                                self.cfg.initial_dd_win_budget,
                                win_c,
                            );
                            self.push_global_item(1, wr, self.cfg.initial_dd_win_budget, lose_c);
                            return;
                        }
                    }
                }
                let pre_b = if is_unpinned_bootstrap {
                    item.budget.max(1_200_000)
                } else if self.lines.is_empty() && item.budget == self.cfg.initial_dd_win_budget {
                    // Fast first-line bootstrap on pinned single-shape regions: certify fast 1/2-pin
                    // seeds in ~50ms and split slow multi-way junctions causally without burning 1M
                    // nodes per intermediate split (unsplittable regions still escalate 2× to ∞).
                    self.cfg.initial_leaf_budget.max(250_000).min(item.budget)
                } else {
                    item.budget
                };
                self.solver.clear_hint_tt();
                self.solver.reset_search_limits(Some(pre_b));
                let (ok, _) = self.solver.can_make(&st, self.ctx, self.target);
                if !self.solver.aborted() && ok {
                    let leads = extract_line_leads(
                        &st,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        pre_b.min(300_000),
                    );
                    self.dd_win_layouts = self.dd_win_layouts.saturating_add(w);
                    self.dd_unknown_layouts = self.dd_unknown_layouts.saturating_sub(w);
                    self.live_regions_count = self.live_regions_count.saturating_add(1);
                    self.route_global_live_block(st, leads);
                    return;
                }
                // If a 1-shape region with 2/2 winning witnesses aborted, first test counterfactual
                // flips: if a concrete DD-losing layout exists inside `st`, split immediately!
                // Only escalate budget when no single-card flip loses DD.
                if self.solver.aborted() && n_sh == 1 {
                    if let Some((win_c, lose_c, true)) =
                        self.split_region_causal(&st, None, &win_ws, first_loss_witness)
                    {
                        let wl = count_layouts(&win_c, self.ctx);
                        let wr = count_layouts(&lose_c, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                            self.push_global_item(
                                drill_wt,
                                wl,
                                self.cfg.initial_dd_win_budget,
                                win_c,
                            );
                            self.push_global_item(1, wr, self.cfg.initial_dd_win_budget, lose_c);
                            return;
                        }
                    }
                    if self.lines.is_empty() {
                        // On a compact `1..=2`-pin region whose extreme, covering, and 1-card-flip
                        // witnesses all won DD, run one full-budget certification pass before
                        // splitting further so 500K-1.2M-node 1/2-pin seeds certify intact.
                        let esc_b = self
                            .cfg
                            .initial_dd_win_budget
                            .max(self.cfg.initial_leaf_budget.saturating_mul(5));
                        if pre_b < esc_b && self.cfg.initial_dd_win_budget >= 250_000 {
                            let (spe, spw) =
                                explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                            let sp_npins: u32 =
                                spe.iter().chain(spw.iter()).map(|m| m.count_ones()).sum();
                            if sp_npins >= 1 && sp_npins <= 2 {
                                self.push_global_item(item.win_tier, w, esc_b, st);
                                return;
                            }
                        }
                    } else if item.budget < 3_000_000 {
                        self.push_global_item(
                            item.win_tier,
                            w,
                            item.budget.saturating_mul(2).min(u64::MAX / 2),
                            st,
                        );
                        return;
                    }
                }
            }
            if let Some((win_c, lose_c, proved_mixed)) =
                self.split_region_causal(&st, None, &win_ws, first_loss_witness)
            {
                let wl = count_layouts(&win_c, self.ctx);
                let wr = count_layouts(&lose_c, self.ctx);
                if wl > 0 && wr > 0 && wl + wr == w {
                    self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                    // Keep initial unpinned non-causal splits at `tier = 1` so a sibling shape with
                    // a clean 1-pin causal split can run first, but preserve `tier = 2` once an
                    // active causal drill-down is already underway (or after 4 initial splits) so
                    // high-slack deals finish certifying their first seed (`unpin_seed` strips any
                    // redundant pins) instead of cycling across all shapes at depth 2.
                    let win_tier = if proved_mixed
                        || !self.lines.is_empty()
                        || item.win_tier >= 2
                        || self.dd_splits_used >= 4
                    {
                        drill_wt
                    } else {
                        1
                    };
                    self.push_global_item(win_tier, wl, self.cfg.initial_dd_win_budget, win_c);
                    self.push_global_item(1, wr, self.cfg.initial_dd_win_budget, lose_c);
                    return;
                }
            }
            self.push_global_item(
                item.win_tier.max(2),
                w,
                item.budget.saturating_mul(2).min(u64::MAX / 2),
                st,
            );
            return;
        }

        // Case 3: Mixed witnesses -> counterfactual causal split!
        // `win_child` contains the winning witness (boost to tier 2/3 for depth-first drill-down).
        if let Some((win_child, lose_child, _)) =
            self.split_region_causal(&st, None, &win_ws, first_loss_witness)
        {
            let wl = count_layouts(&win_child, self.ctx);
            let wr = count_layouts(&lose_child, self.ctx);
            if wl > 0 && wr > 0 && wl + wr == w {
                self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                self.push_global_item(drill_wt, wl, self.cfg.initial_dd_win_budget, win_child);
                self.push_global_item(1, wr, self.cfg.initial_dd_win_budget, lose_child);
                return;
            }
        }
        self.push_global_item(1, w, item.budget.saturating_mul(2).min(u64::MAX / 2), st);
    }

    /// Anytime root-play coverage: periodically picks the least-explored legal root move not yet
    /// represented in `lines`, drills down causally on a top live shape, and spawns its line if a
    /// seed certifies within the escalating budget (doubling on revisit so no lead is ever starved).
    fn try_seed_unspawned_root_play(&mut self) -> bool {
        if !self.root.current_player().is_declarer_side() {
            return false;
        }
        let mut root_plays: Vec<Card> = Vec::new();
        self.root.legal_moves_equiv(self.ctx, &mut root_plays);
        let mut chosen: Option<(Card, u64)> = None;
        for c in root_plays {
            let c = self.root.canonicalize_touching_card(c);
            if self.is_root_lead_active_or_retired(c) {
                continue;
            }
            let prev = self.unspawned_lead_budgets.get(&c).copied().unwrap_or(0);
            if chosen.is_none_or(|(_, best_p)| prev < best_p) {
                chosen = Some((c, prev));
            }
        }
        let Some((lead, prev_b)) = chosen else {
            return false;
        };
        let base_b = self.cfg.initial_leaf_budget.max(300_000);
        let budget = if prev_b == 0 {
            base_b
        } else {
            prev_b.saturating_mul(2).min(u64::MAX / 2)
        };
        self.unspawned_lead_budgets.insert(lead, budget);

        // Pick up to 4 heaviest non-dead root shapes and locate one with a DD-winning layout for `lead`.
        let mut top_shapes: Vec<(u128, usize)> = Vec::new();
        for sidx in self.root.valid_shapes.iter_ones() {
            if self.dead_shapes.contains(sidx) {
                continue;
            }
            let mut single = self.root;
            single.valid_shapes = ShapeSet::EMPTY;
            single.valid_shapes.set(sidx);
            let sw = count_layouts(&single, self.ctx);
            if sw > 0 {
                top_shapes.push((sw, sidx));
            }
        }
        top_shapes.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let round = if prev_b == 0 {
            0usize
        } else {
            (budget / base_b).ilog2() as usize
        };
        let shape_limit = 4usize.saturating_mul(1usize << round.min(20));
        let scanned_all = shape_limit >= top_shapes.len();
        let mut start: Option<(State, Vec<([SuitMask; 4], [SuitMask; 4])>, Option<([SuitMask; 4], [SuitMask; 4])>)> =
            None;
        for &(_, sidx) in top_shapes.iter().take(shape_limit) {
            let mut single = self.root;
            single.valid_shapes = ShapeSet::EMPTY;
            single.valid_shapes.set(sidx);
            let Some(after) = single.apply_move(self.ctx, lead) else {
                continue;
            };
            let (wins, loss) = self.sample_lead_witnesses(&after);
            if !wins.is_empty() {
                start = Some((single, wins, loss));
                break;
            }
        }
        let Some((mut cur_st, mut cur_wins, mut cur_loss)) = start else {
            if scanned_all {
                if let Some(root_after) = self.root.apply_move(self.ctx, lead) {
                    let (ce, ab, _) = can_ever_make_fast_with_tt_nodes(
                        &root_after,
                        self.ctx,
                        self.target,
                        budget,
                        &mut self.dd_concrete,
                        &mut self.dead_tt,
                        None,
                    );
                    if !ab && !ce {
                        self.retired_root_leads.insert(lead);
                    }
                }
            }
            return false;
        };

        let max_depth = 3usize.saturating_add((budget / 500_000).min(24) as usize);
        for depth in 0..=max_depth {
            if cur_loss.is_none() {
                if let Some(after) = cur_st.apply_move(self.ctx, lead) {
                    self.solver.clear_hint_tt();
                    self.solver.reset_search_limits(Some(budget));
                    let (ok, _) = self.solver.can_make(&after, self.ctx, self.target);
                    if !self.solver.aborted() && ok {
                        let gen = self.unpin_seed(cur_st, Some(lead), budget.min(300_000));
                        self.spawn_line(gen, vec![lead]);
                        return true;
                    }
                }
            }
            if depth == max_depth {
                break;
            }
            let Some((win_c, _, _)) =
                self.split_region_causal(&cur_st, Some(lead), &cur_wins, cur_loss)
            else {
                break;
            };
            let Some(wc_after) = win_c.apply_move(self.ctx, lead) else {
                break;
            };
            let (wins, loss) = self.sample_lead_witnesses(&wc_after);
            if wins.is_empty() {
                break;
            }
            cur_st = win_c;
            cur_wins = wins;
            cur_loss = loss;
        }
        false
    }

    fn sample_lead_witnesses(
        &mut self,
        after: &State,
    ) -> (
        Vec<([SuitMask; 4], [SuitMask; 4])>,
        Option<([SuitMask; 4], [SuitMask; 4])>,
    ) {
        let sh = SharedState::from_state(after, self.ctx);
        let mut ws = extract_up_to_two_witnesses(after, self.ctx);
        let mut wins = Vec::new();
        let mut loss = None;
        for &(ew, ww) in &ws {
            self.dd_concrete.reset_search_limits(Some(60_000));
            let (ok, _) = self.dd_concrete.can_make(&sh.to_dd_state(ew, ww), self.target);
            if !self.dd_concrete.aborted() {
                if ok {
                    wins.push((ew, ww));
                } else if loss.is_none() {
                    loss = Some((ew, ww));
                }
            }
        }
        if wins.is_empty() {
            if let Some(hi) = high_to_east_witness(after, self.ctx) {
                if !ws.contains(&hi) {
                    ws.push(hi);
                    self.dd_concrete.reset_search_limits(Some(60_000));
                    let (ok, _) =
                        self.dd_concrete.can_make(&sh.to_dd_state(hi.0, hi.1), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        wins.push(hi);
                    }
                }
            }
        } else if loss.is_none() {
            for cw in self.extract_covering_witnesses(after) {
                if ws.contains(&cw) {
                    continue;
                }
                self.dd_concrete.reset_search_limits(Some(60_000));
                let (ok, _) =
                    self.dd_concrete.can_make(&sh.to_dd_state(cw.0, cw.1), self.target);
                if !self.dd_concrete.aborted() {
                    if ok {
                        if wins.len() < 4 {
                            wins.push(cw);
                        }
                    } else {
                        loss = Some(cw);
                        break;
                    }
                }
            }
        }
        (wins, loss)
    }

    /// Evaluates whether a concrete defender layout `(ew, ww)` of `cur_sym` wins when declarer
    /// obeys every committed move in `self.solver`'s current `hint_tt` and plays freely (DD) only
    /// after leaving the committed hint tree. Used strictly for heuristic causal pin discovery.
    fn concrete_makes_under_hints(
        &mut self,
        cur_sym: &State,
        ew: [SuitMask; 4],
        ww: [SuitMask; 4],
        depth: u8,
        nodes: &mut u32,
    ) -> Option<bool> {
        if cur_sym.tricks_ns >= self.target {
            return Some(true);
        }
        let rem = cur_sym.remaining_tricks_ctx(self.ctx);
        if rem == 0 || cur_sym.tricks_ns + rem < self.target {
            return Some(false);
        }
        if *nodes >= 36 {
            return None;
        }
        *nodes += 1;

        let cp = cur_sym.current_player();
        if cp.is_declarer_side() {
            if let Some(hc) = self.solver.probe_strategy_hint(cur_sym, self.ctx.trump) {
                if let Some(next_sym) = cur_sym.apply_move(self.ctx, hc) {
                    return self.concrete_makes_under_hints(&next_sym, ew, ww, depth + 1, nodes);
                }
            }
            let sh = SharedState::from_state(cur_sym, self.ctx);
            self.dd_concrete.reset_search_limits(Some(50_000));
            let (ok, _) = self.dd_concrete.can_make(&sh.to_dd_state(ew, ww), self.target);
            return (!self.dd_concrete.aborted()).then_some(ok);
        }

        let sh = SharedState::from_state(cur_sym, self.ctx);
        self.dd_concrete.reset_search_limits(Some(50_000));
        let (dd_ok, dd_mv, _) = self
            .dd_concrete
            .can_make_full(&sh.to_dd_state(ew, ww), self.target);
        if self.dd_concrete.aborted() {
            return None;
        }
        if !dd_ok {
            return Some(false);
        }
        let is_east = cp == crate::types::Player::East;
        let step_def = |c: Card| -> (Option<State>, [SuitMask; 4], [SuitMask; 4]) {
            let (mut ne, mut nw) = (ew, ww);
            let s = c.suit_idx();
            let bit = 1u16 << c.rank();
            if is_east {
                ne[s] &= !bit;
            } else {
                nw[s] &= !bit;
            }
            (cur_sym.apply_move(self.ctx, c), ne, nw)
        };
        if depth >= 5 || *nodes >= 24 {
            let dc = dd_mv?;
            let (next_opt, ne, nw) = step_def(dc);
            let next_sym = next_opt?;
            return self.concrete_makes_under_hints(&next_sym, ne, nw, depth + 1, nodes);
        }

        let hand = if is_east { ew } else { ww };
        let other = if is_east { ww } else { ew };
        let mut cands: Vec<Card> = Vec::with_capacity(8);
        if let Some(dc) = dd_mv {
            cands.push(dc);
        }
        let suit_range = if cur_sym.trick_len > 0 {
            let ls = cur_sym.trick_cards[0].suit_idx();
            if hand[ls] != 0 { ls..ls + 1 } else { 0..4 }
        } else {
            0..4
        };
        for s in suit_range {
            let h = hand[s];
            if h == 0 {
                continue;
            }
            let others_live = cur_sym.ns_cards[0][s] | cur_sym.ns_cards[1][s] | other[s];
            let mut m = h;
            let mut prev_r: Option<u8> = None;
            while m != 0 {
                let r = m.trailing_zeros() as u8;
                let bit = 1u16 << r;
                m ^= bit;
                let same_run = prev_r.is_some_and(|pr| {
                    let between = bit.wrapping_sub(1) & !((1u16 << (pr + 1)).wrapping_sub(1));
                    (others_live & between) == 0
                });
                prev_r = Some(r);
                if !same_run {
                    let c = Card::new(crate::types::Suit::ALL[s], r);
                    if !cands.contains(&c) {
                        cands.push(c);
                    }
                }
            }
        }
        let mut saw_abort = false;
        for c in cands {
            let (Some(next_sym), ne, nw) = step_def(c) else {
                continue;
            };
            match self.concrete_makes_under_hints(&next_sym, ne, nw, depth + 1, nodes) {
                Some(false) => return Some(false),
                Some(true) => {}
                None => saw_abort = true,
            }
        }
        if saw_abort { None } else { Some(true) }
    }

    /// Strategy-conditioned counterfactual split for a residual region `r_st` where unconstrained
    /// DD cannot separate the line-compatible slice (e.g. `r_st` is DD-live via an incompatible
    /// line, yet a subset `W:♦K ∨ W:♦Q` or `E:♣A` or `E:♦K` merges cleanly into `lines[idx]`).
    /// Finds a witness pair `(w_ok, w_bad)` that splits under `lines[idx]`'s current `hint_tt`,
    /// tests both `WIN -> LOSS` and `LOSS -> WIN` single-card flips, and returns `(win_c, lose_c,
    /// discovered_pins)` for immediate standalone-1-pin promotion and sweep.
    fn split_region_strategy_causal(
        &mut self,
        idx: usize,
        r_st: &State,
        r_after: &State,
        seed_ws: &[([SuitMask; 4], [SuitMask; 4])],
        sweep_b: u64,
    ) -> Option<(State, State, Vec<([u16; 4], [u16; 4])>)> {
        if r_st.valid_shapes.iter_ones().count() != 1 || self.lines[idx].hint_overlay.is_empty() {
            return None;
        }
        let mut pool: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::with_capacity(12);
        let max_ws = 4usize.saturating_add((sweep_b / 1_000_000) as usize);
        for &w in seed_ws.iter().take(max_ws) {
            if !pool.contains(&w) {
                pool.push(w);
            }
        }
        if let Some(hi) = high_to_east_witness(r_after, self.ctx) {
            if !pool.contains(&hi) {
                pool.push(hi);
            }
        }
        for cw in self.extract_covering_witnesses(r_after) {
            if !pool.contains(&cw) {
                pool.push(cw);
            }
        }
        let (base_pe, base_pw) = explicit_pins_relative_to_root(r_st, &self.root, self.ctx);
        let mut ok_ws: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::with_capacity(4);
        let mut w_bad: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        for (ew, ww) in pool {
            let mut nodes = 0;
            match self.concrete_makes_under_hints(r_after, ew, ww, 0, &mut nodes) {
                Some(true) => {
                    if ok_ws.len() < 4 {
                        ok_ws.push((ew, ww));
                    }
                }
                Some(false) if w_bad.is_none() => w_bad = Some((ew, ww)),
                _ => {}
            }
            if !ok_ws.is_empty() && w_bad.is_some() {
                break;
            }
        }
        let &(e_ok, w_ok_h) = ok_ws.first()?;
        let Some((e_bad, w_bad_h)) = w_bad else {
            // Every sampled witness succeeded when leaving `hint_tt` via free DD (e.g. a multi-way
            // off-hint disjunction `E:♦Q ∨ W:♥K` or `W:♦K ∨ W:♦Q`): isolate the causal off-hint
            // card where `ok_ws[0]`'s continuation diverges from an antipodal witness in `ok_ws`.
            return self.split_by_pv_divergence_pins(
                r_st, r_after, &base_pe, &base_pw, &ok_ws, true,
            );
        };
        let mut diffs: Vec<(u8, usize, u16, bool)> = Vec::new();
        for s in 0..4 {
            let mut m = (e_ok[s] ^ e_bad[s]) & r_st.floating[s] & r_after.floating[s];
            while m != 0 {
                let r = 15 - m.leading_zeros() as u8;
                let bit = 1u16 << r;
                m ^= bit;
                diffs.push((r, s, bit, (e_ok[s] & bit) != 0));
            }
        }
        diffs.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut split_choice: Option<(usize, u16, bool)> = None;
        let mut pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
        let make_pin = |s: usize, bit: u16, in_e: bool| {
            let (mut pe, mut pw) = (base_pe, base_pw);
            if in_e {
                pe[s] |= bit;
            } else {
                pw[s] |= bit;
            }
            (pe, pw)
        };

        // 1. Disjunctive `LOSS -> WIN` flips on `w_bad` (directly isolates single-card rescues `B`
        //    in `A ∨ B`, e.g. `E:♣A`, `E:♦Q`, `E:♦A`, `E:♦K`, `W:♦Q`, `W:♦K`).
        for &(_, s, bit, in_e_ok) in &diffs {
            let Some((eb, wb)) =
                swap_floating_card(e_bad, w_bad_h, r_after.floating[s], s, bit, !in_e_ok)
            else {
                continue;
            };
            let mut nodes = 0;
            if self.concrete_makes_under_hints(r_after, eb, wb, 0, &mut nodes) == Some(true) {
                if split_choice.is_none() {
                    split_choice = Some((s, bit, in_e_ok));
                }
                let p = make_pin(s, bit, in_e_ok);
                if !pins.contains(&p)
                    && !self.lines[idx]
                        .swept_pins
                        .get(&p)
                        .is_some_and(|&pb| pb >= sweep_b)
                {
                    pins.push(p);
                    if pins.len() >= 4 {
                        break;
                    }
                }
            }
        }
        // 2. Conjunctive `WIN -> LOSS` flips on `w_ok` (also exposes `W:♦K` & `W:♦Q` when `w_ok`
        //    holds `W:♦KQ` and losing either card crosses into a narrow old hint branch).
        if pins.len() < 4 {
            for &(_, s, bit, in_e_ok) in &diffs {
                let p = make_pin(s, bit, in_e_ok);
                if pins.contains(&p) {
                    continue;
                }
                let Some((ea, wa)) =
                    swap_floating_card(e_ok, w_ok_h, r_after.floating[s], s, bit, in_e_ok)
                else {
                    continue;
                };
                let mut nodes = 0;
                if self.concrete_makes_under_hints(r_after, ea, wa, 0, &mut nodes) == Some(false) {
                    if split_choice.is_none() {
                        split_choice = Some((s, bit, in_e_ok));
                    }
                    if !self.lines[idx]
                        .swept_pins
                        .get(&p)
                        .is_some_and(|&pb| pb >= sweep_b)
                    {
                        pins.push(p);
                        if pins.len() >= 4 {
                            break;
                        }
                    }
                }
            }
        }

        let (s, bit, win_in_e) = split_choice?;
        let (mut pe_e, mut pw_w) = (base_pe, base_pw);
        pe_e[s] |= bit;
        pw_w[s] |= bit;
        let est =
            build_state_with_explicit_pins(&self.root, self.ctx, r_st.valid_shapes, &pe_e, &base_pw)?;
        let wst =
            build_state_with_explicit_pins(&self.root, self.ctx, r_st.valid_shapes, &base_pe, &pw_w)?;
        let (win_c, lose_c) = if win_in_e { (est, wst) } else { (wst, est) };
        Some((win_c, lose_c, pins))
    }

    /// Handles a newly proven individually SD-winnable block `seed_st` from `GlobalDdStep`:
    /// - Spawns a `CandidateLine` for `leads[0]` if not yet represented.
    /// - Also probes any other unrepresented legal root play on `seed_st` so alternative opening
    ///   leads (e.g. `♥K` vs `♣A` on `4♠` T2) are never masked by move ordering!
    /// - Promotes any uncovered residual of `seed_st` onto the best existing line at `tier = 2`.
    fn route_global_live_block(&mut self, seed_st: State, leads: Vec<Card>) {
        let seed_root_lead = self.canonical_root_lead(&leads);
        if let Some(lead0) = seed_root_lead {
            if !self.is_root_lead_active_or_retired(lead0) {
                let mut canon_leads = leads.clone();
                if let Some(first) = canon_leads.first_mut() {
                    *first = lead0;
                }
                self.spawn_line(seed_st, canon_leads);
            }
        } else if !self.root.current_player().is_declarer_side() && self.lines.is_empty() {
            self.spawn_line(seed_st, leads.clone());
            return;
        }

        if self.root.current_player().is_declarer_side() {
            let seed_w = count_layouts(&seed_st, self.ctx);
            if seed_w > 0 {
                let init_alt_b = self.cfg.initial_leaf_budget.max(250_000);
                let mut root_plays: Vec<Card> = Vec::new();
                self.root.legal_moves_equiv(self.ctx, &mut root_plays);
                let mut by_suit: [Vec<Card>; 4] = Default::default();
                for c in root_plays {
                    let c = self.root.canonicalize_touching_card(c);
                    if self.is_root_lead_active_or_retired(c) {
                        continue;
                    }
                    by_suit[c.suit_idx()].push(c);
                }
                let mut rank_idx = 0usize;
                loop {
                    let mut any = false;
                    for sc in &by_suit {
                        if let Some(&c) = sc.get(rank_idx) {
                            any = true;
                            if let Some(existing) =
                                self.pending_alt_leads.iter_mut().find(|e| e.2 == c)
                            {
                                if seed_w > existing.0 {
                                    *existing = (seed_w, seed_st, c, existing.3.min(init_alt_b));
                                }
                            } else {
                                self.pending_alt_leads
                                    .push_back((seed_w, seed_st, c, init_alt_b));
                            }
                        }
                    }
                    if !any {
                        break;
                    }
                    rank_idx += 1;
                }
            }
        }

        // Promote only portions of `seed_st` still present in `pending` (keeping `UB` strictly
        // monotone), and offer excluded same-lead live blocks as conflict branches.
        if let Some(bi) = self.best_line_idx() {
            let uncov =
                uncovered_weight_vs_combo(&self.root, self.ctx, &seed_st, &self.lines[bi].combo);
            if uncov > 0 {
                let promo_tier = if self.lines[bi].combo.states.len() >= 2 { 2 } else { 1 };
                let promo_b = self.cfg.initial_leaf_budget.max(300_000);
                let mut in_pending = 0u128;
                for p in subtract_combo_from_state(
                    &self.root,
                    self.ctx,
                    &seed_st,
                    &self.lines[bi].combo,
                ) {
                    if count_layouts(&p, self.ctx) > 0 {
                        in_pending = in_pending.saturating_add(
                            self.lines[bi].promote_pending_intersecting(
                                &self.root,
                                self.ctx,
                                &p,
                                promo_tier,
                                promo_b,
                            ),
                        );
                    }
                }
                if in_pending < uncov && self.lines[bi].root_lead == seed_root_lead {
                    self.offer_incompatible_seed(bi, seed_st, leads);
                }
            }
        }
    }

    /// Offers an individually SD-winnable region `seed_st` that was PROVEN INCOMPATIBLE with an
    /// existing line `src_idx` as a new `CandidateLine` if `src_idx` is still contending
    /// (`src_idx == best_idx || UB(src_idx) > best_LB`) AND `seed_st \ ⋃_{same lead} Covered(L_j)`
    /// is non-empty.
    fn offer_incompatible_seed(&mut self, src_idx: usize, seed_st: State, leads: Vec<Card>) {
        let w = count_layouts(&seed_st, self.ctx);
        if w == 0 {
            return;
        }
        let src_id = self.lines[src_idx].id;
        // Defer conflict-branch spawning onto its own scheduler turn so primary 1-pin/conjunction
        // sweeps complete in sub-second steps without nested multi-second spawn cascades.
        if self.deferred_spawns.iter().any(|&(_, sid, st, ref lds)| {
            sid == src_id
                && st.valid_shapes == seed_st.valid_shapes
                && st.pinned_e == seed_st.pinned_e
                && st.pinned_w == seed_st.pinned_w
                && self.canonical_root_lead(lds) == self.canonical_root_lead(&leads)
        }) {
            return;
        }
        self.deferred_spawns.push((w, src_id, seed_st, leads));
    }

    /// Drains queued alternative root plays until one spawns a new `CandidateLine` or the per-step
    /// probe budget is reached (so refuted leads clear quickly while live leads spawn one per step).
    fn pop_pending_alt_lead(&mut self) -> bool {
        let alt_lead_b = self.cfg.initial_leaf_budget.max(250_000);
        let step_probe_cap = alt_lead_b.saturating_mul(3);
        let mut probe_spent = 0u64;
        let max_iters = self.pending_alt_leads.len();
        for _ in 0..max_iters {
            let Some((seed_w, seed_st, c, item_b)) = self.pending_alt_leads.pop_front() else {
                break;
            };
            let c = self.root.canonicalize_touching_card(c);
            if self.is_root_lead_active_or_retired(c) {
                continue;
            }
            let Some(st_after) = seed_st.apply_move(self.ctx, c) else {
                continue;
            };
            let shared = SharedState::from_state(&st_after, self.ctx);
            let mut dd_lost = false;
            for (ew, ww) in extract_up_to_two_witnesses(&st_after, self.ctx) {
                self.dd_concrete.reset_search_limits(Some(60_000));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&shared.to_dd_state(ew, ww), self.target);
                if !self.dd_concrete.aborted() && !ok {
                    dd_lost = true;
                    break;
                }
            }
            if dd_lost {
                continue;
            }
            let probe_b = item_b.max(alt_lead_b);
            let pre_n = self.lines.len();
            self.solver.clear_hint_tt();
            self.solver.reset_search_limits(Some(probe_b));
            let (ok, _) = self.solver.can_make(&st_after, self.ctx, self.target);
            probe_spent = probe_spent.saturating_add(self.solver.nodes());
            if self.solver.aborted() {
                self.pending_alt_leads.push_back((
                    seed_w,
                    seed_st,
                    c,
                    probe_b.saturating_mul(2).min(u64::MAX / 2),
                ));
            } else if ok {
                let b0 = self.solver.nodes();
                self.spawn_line(seed_st, vec![c]);
                probe_spent = probe_spent.saturating_add(self.solver.nodes().max(b0));
                if self.lines.len() > pre_n && probe_spent >= alt_lead_b / 2 {
                    return true;
                }
            }
            if probe_spent >= step_probe_cap {
                return true;
            }
        }
        // Only consume the whole step when the probe spent substantial work; cheap DD/symbolic
        // refutations fall through so the scheduled line step still executes immediately.
        probe_spent >= alt_lead_b
    }

    fn pop_deferred_spawn(&mut self, max_pins: Option<u32>) -> bool {
        let best_lb = self.lines.iter().map(|l| l.lb()).max().unwrap_or(0);
        let best_id = self.best_line_idx().map(|i| self.lines[i].id);
        let any_contending_work = self
            .lines
            .iter()
            .any(|l| l.has_work() && (l.ub() > best_lb || Some(l.id) == best_id));
        loop {
            let best_pos = self
                .deferred_spawns
                .iter()
                .enumerate()
                .filter_map(|(pos, (w, src_id, seed_st, _))| {
                    let src = self.lines.iter().find(|l| l.id == *src_id);
                    let contending = src.is_some_and(|l| {
                        l.ub() > best_lb
                            || Some(l.id) == best_id
                            || (l.forbidden.is_empty()
                                && l.has_vc_unmergeable
                                && best_id.is_some_and(|bid| {
                                    self.lines
                                        .iter()
                                        .find(|b| b.id == bid)
                                        .is_some_and(|b| b.root_lead == l.root_lead)
                                }))
                    });
                    if let Some(mp) = max_pins {
                        if !contending && any_contending_work {
                            return None;
                        }
                        let (pe, pw) = explicit_pins_relative_to_root(seed_st, &self.root, self.ctx);
                        let np: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                        if np > mp || !src.is_some_and(|l| l.steps_taken >= 2 || !l.has_work()) {
                            return None;
                        }
                    }
                    Some((pos, (contending, *w, std::cmp::Reverse(pos))))
                })
                .max_by_key(|&(_, key)| key)
                .map(|(pos, _)| pos);
            let Some(best_pos) = best_pos else {
                return false;
            };
            let (_, src_id, seed_st, leads) = self.deferred_spawns.swap_remove(best_pos);
            let Some(src_idx) = self.lines.iter().position(|l| l.id == src_id) else {
                continue;
            };
            let pre_n = self.lines.len();
            self.offer_incompatible_seed_now(src_idx, seed_st, leads);
            if self.lines.len() > pre_n {
                return true;
            }
        }
    }

    fn offer_incompatible_seed_now(&mut self, src_idx: usize, seed_st: State, leads: Vec<Card>) {
        let target_lead = self.canonical_root_lead(&leads);
        let same_lead_best_lb = self
            .lines
            .iter()
            .filter(|l| l.root_lead == target_lead)
            .map(|l| l.lb())
            .max()
            .unwrap_or(0);
        // Same-lead B&B only (Principle 8): skip spawning a conflict branch off `src_idx` only
        // when `src_idx` already has a restricted `forbidden` set whose `UB` cannot exceed the
        // best same-lead `LB` (never suppress a distinct opening lead using another lead's `LB`,
        // and never suppress an unforbidden line whose `V_C`-excluded layouts can form a stronger
        // same-lead line).
        if !self.lines[src_idx].forbidden.is_empty()
            && self.lines[src_idx].ub() <= same_lead_best_lb
        {
            return;
        }
        let mut rem = vec![seed_st];
        for (li, line) in self.lines.iter().enumerate() {
            if line.root_lead != target_lead {
                continue;
            }
            // A conflict-constrained branch `line` (`!line.forbidden.is_empty()`) that has already
            // been pruned/capped at `UB(line) <= same_lead_best_lb` with forbidden regions outside
            // `src`'s forbidden set must NOT block `src` from branching onto an unconstrained
            // combination containing `seed_st`.
            if li != src_idx
                && self.lines[src_idx].forbidden.is_empty()
                && !line.forbidden.is_empty()
                && line.ub() <= same_lead_best_lb
                && line.forbidden.iter().any(|lf| count_layouts(lf, self.ctx) > 0)
            {
                continue;
            }
            let mut next = Vec::new();
            for st in rem {
                next.extend(subtract_combo_from_state(
                    &self.root,
                    self.ctx,
                    &st,
                    &line.combo,
                ));
            }
            rem = next;
            if rem.is_empty() {
                return;
            }
        }
        let Some((_, u_st)) = rem
            .into_iter()
            .map(|st| (count_layouts(&st, self.ctx), st))
            .filter(|&(w, _)| w > 0)
            .max_by_key(|&(w, _)| w)
        else {
            return;
        };
        self.solver.clear_hint_tt();
        self.spawn_line_inner(u_st, leads, Some(src_idx));
        if src_idx < self.lines.len() {
            self.solver
                .apply_hint_overlay(&self.lines[src_idx].hint_overlay);
        }
    }

    fn spawn_line(&mut self, seed_st: State, leads: Vec<Card>) {
        self.spawn_line_inner(seed_st, leads, None);
    }

    /// Spawns a new `(C, D, U)` branch. When `conflict_parent = Some(p_idx)`, performs
    /// **Conflict-Driven `(C_compat ∪ {R}, D ∪ Δ_conflict)` branching**:
    /// - Tests each symbolic pin family in `parent.combo` against `clean_seed` (`R`) using diverse
    ///   L1-shape representatives: compatible families join `C_new`, while conflicting families
    ///   are added to `D_new` (`forbidden`) so the new branch can NEVER re-absorb its parent's
    ///   conflicting commitment!
    fn spawn_line_inner(
        &mut self,
        seed_st: State,
        leads: Vec<Card>,
        conflict_parent: Option<usize>,
    ) {
        let first_lead = self.canonical_root_lead(&leads);
        let mut leads = leads;
        if let Some(c0) = first_lead {
            if let Some(first) = leads.first_mut() {
                *first = c0;
            } else {
                leads.push(c0);
            }
        }
        let (orig_pe, orig_pw) = explicit_pins_relative_to_root(&seed_st, &self.root, self.ctx);
        let orig_npins: u32 = orig_pe
            .iter()
            .chain(orig_pw.iter())
            .map(|m| m.count_ones())
            .sum();
        let clean_seed = self.unpin_seed(
            seed_st,
            first_lead,
            self.cfg.initial_leaf_budget.max(300_000),
        );
        // Suppress duplicate same-lead clones: if `unpin_seed` generalized a tiny sliver back
        // into a region already 100% covered by an active (non-dominated) line with the same
        // opening lead, skip spawning a redundant copy!
        let cur_same_lead_lb = self
            .lines
            .iter()
            .filter(|l| l.root_lead == first_lead)
            .map(|l| l.lb())
            .max()
            .unwrap_or(0);
        if self.lines.iter().any(|l| {
            l.root_lead == first_lead
                && (l.forbidden.is_empty() || l.ub() > cur_same_lead_lb)
                && uncovered_weight_vs_combo(&self.root, self.ctx, &clean_seed, &l.combo) == 0
        })
        {
            return;
        }
        let (pe, pw) = explicit_pins_relative_to_root(&clean_seed, &self.root, self.ctx);

        let mut compat_reps: Vec<(State, [u16; 4], [u16; 4])> = Vec::new();
        let mut forbidden_d: Vec<State> = conflict_parent
            .filter(|&p| p < self.lines.len())
            .map(|p| self.lines[p].forbidden.clone())
            .unwrap_or_default();

        {
            if let Some(clean_after) = apply_root_lead(&clean_seed, self.ctx, first_lead) {
                if let Some(ra) = apply_root_lead(&self.root, self.ctx, first_lead) {
                    // Gather candidate symbolic pin families from `conflict_parent` (if present)
                    // or from the heaviest same-lead peer state otherwise.
                    let mut peer_fams: Vec<(u128, State, [u16; 4], [u16; 4])> = Vec::new();
                    if let Some(p_idx) = conflict_parent.filter(|&p| p < self.lines.len()) {
                        for st in &self.lines[p_idx].combo.states {
                            let (ope, opw) =
                                explicit_pins_relative_to_root(st, &self.root, self.ctx);
                            let w = count_layouts(st, self.ctx);
                            if w > 0 {
                                peer_fams.push((w, *st, ope, opw));
                            }
                        }
                        peer_fams.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                    } else {
                        let mut best_peer: Option<(u128, State, [u16; 4], [u16; 4])> = None;
                        for other in &self.lines {
                            if other.root_lead != first_lead {
                                continue;
                            }
                            for st in &other.combo.states {
                                let (ope, opw) =
                                    explicit_pins_relative_to_root(st, &self.root, self.ctx);
                                if ope == pe && opw == pw {
                                    continue;
                                }
                                let w = count_layouts(st, self.ctx);
                                if w <= 1 {
                                    continue;
                                }
                                if best_peer.as_ref().map_or(true, |bp| w > bp.0) {
                                    best_peer = Some((w, *st, ope, opw));
                                }
                            }
                        }
                        if let Some(bp) = best_peer {
                            peer_fams.push(bp);
                        }
                    }

                    let pair_b = if conflict_parent.is_some() {
                        self.cfg.initial_leaf_budget.max(400_000)
                    } else {
                        self.cfg.initial_leaf_budget.max(600_000)
                    };
                    let init_forb_len = forbidden_d.len();
                    // Check compact symbolic families (`n_pins <= 2`) first, and only probe deep
                    // subtraction slivers (`n_pins > 2`) if no conflict family has been identified
                    // yet (avoids 15+ multi-state probes when spawning from a fragmented parent).
                    peer_fams.sort_unstable_by(|a, b| {
                        let na: u32 = a.2.iter().chain(a.3.iter()).map(|m| m.count_ones()).sum();
                        let nb: u32 = b.2.iter().chain(b.3.iter()).map(|m| m.count_ones()).sum();
                        (na > 2).cmp(&(nb > 2)).then_with(|| b.0.cmp(&a.0))
                    });
                    let parent_lb = conflict_parent
                        .filter(|&p| p < self.lines.len())
                        .map_or(0, |p| self.lines[p].lb());
                    let mut forbidden_w: u128 = 0;
                    let mut aborts_seen: usize = 0;
                    let mut peer_probes: usize = 0;
                    let mut active_reps_after: Vec<State> = vec![clean_after];
                    for (peer_w, peer_st, ope, opw) in peer_fams {
                        let o_npins: u32 =
                            ope.iter().chain(opw.iter()).map(|m| m.count_ones()).sum();
                        if conflict_parent.is_some() {
                            if peer_probes >= 6
                                || (peer_probes >= 3
                                    && forbidden_d.len() > init_forb_len
                                    && !compat_reps.is_empty())
                            {
                                break;
                            }
                            if o_npins > 2 && forbidden_d.len() > init_forb_len {
                                break;
                            }
                            if peer_w.saturating_mul(128) < parent_lb
                                && (forbidden_d.len() > init_forb_len || !compat_reps.is_empty())
                            {
                                continue;
                            }
                            if o_npins >= 2
                                && (forbidden_w.saturating_mul(2) > parent_lb
                                    || compat_reps.len() >= 2)
                            {
                                continue;
                            }
                            if aborts_seen >= 2 && o_npins >= 1 {
                                break;
                            }
                        }
                        let mut rep_cands: Vec<(u128, [u8; 4], State)> = Vec::new();
                        for si in peer_st.valid_shapes.iter_ones() {
                            let mut one_sh = ShapeSet::EMPTY;
                            one_sh.set(si);
                            if let Some(one_st) = build_state_with_explicit_pins(
                                &self.root, self.ctx, one_sh, &ope, &opw,
                            ) {
                                for piece in subtract_state_from_region(
                                    &self.root,
                                    self.ctx,
                                    &one_st,
                                    &clean_seed,
                                ) {
                                    let pw_l = count_layouts(&piece, self.ctx);
                                    if pw_l > 0 {
                                        rep_cands.push((pw_l, self.ctx.shapes[si], piece));
                                    }
                                }
                            }
                        }
                        let mut failed_shapes: Vec<[u8; 4]> = Vec::new();
                        let mut direct_false_reps: Vec<State> = Vec::new();
                        let mut fam_compat = false;
                        let mut saw_false = false;
                        let max_rep_tries = if conflict_parent.is_some() && active_reps_after.len() >= 2 {
                            1
                        } else if active_reps_after.len() >= 3 {
                            2
                        } else {
                            3
                        };
                        for _ in 0..max_rep_tries {
                            if rep_cands.is_empty() {
                                break;
                            }
                            let pick_idx = if failed_shapes.is_empty() {
                                rep_cands
                                    .iter()
                                    .enumerate()
                                    .max_by_key(|&(_, (w, _, _))| *w)
                                    .map(|(i, _)| i)
                            } else {
                                rep_cands
                                    .iter()
                                    .enumerate()
                                    .max_by_key(|&(_, (w, sh, _))| {
                                        let min_d: u32 = failed_shapes
                                            .iter()
                                            .map(|fsh| {
                                                (0..4)
                                                    .map(|s| {
                                                        (sh[s] as i32 - fsh[s] as i32)
                                                            .unsigned_abs()
                                                    })
                                                    .sum::<u32>()
                                            })
                                            .min()
                                            .unwrap_or(0);
                                        (min_d, *w)
                                    })
                                    .map(|(i, _)| i)
                            };
                            let Some(pi) = pick_idx else {
                                break;
                            };
                            let (_, rep_sh, rep_st) = rep_cands.swap_remove(pi);
                            let Some(rep_after) = apply_root_lead(&rep_st, self.ctx, first_lead) else {
                                continue;
                            };
                            peer_probes += 1;
                            // Fast 2-state incompatibility pre-check before testing the full
                            // `active_reps_after` union: leverages native 2-state multi-pin
                            // Partition-TT (`try_build_native_cond_union`) and avoids burning
                            // k-state union nodes on families already incompatible with `clean_after`!
                            if active_reps_after.len() >= 2 {
                                let pair2 = compress_states_by_pins(
                                    &ra,
                                    self.ctx,
                                    &[clean_after, rep_after],
                                );
                                match can_make_union(
                                    &pair2,
                                    self.ctx,
                                    self.target,
                                    &mut self.solver,
                                    pair_b,
                                ) {
                                    Some(false) => {
                                        saw_false = true;
                                        failed_shapes.push(rep_sh);
                                        direct_false_reps.push(rep_st);
                                        continue;
                                    }
                                    None => {
                                        aborts_seen += 1;
                                        break;
                                    }
                                    Some(true) => {}
                                }
                            }
                            let mut trial = active_reps_after.clone();
                            trial.push(rep_after);
                            let pair = compress_states_by_pins(&ra, self.ctx, &trial);
                            match can_make_union(
                                &pair,
                                self.ctx,
                                self.target,
                                &mut self.solver,
                                pair_b,
                            ) {
                                Some(true) => {
                                    compat_reps.push((rep_st, ope, opw));
                                    active_reps_after.push(rep_after);
                                    fam_compat = true;
                                    break;
                                }
                                Some(false) => {
                                    saw_false = true;
                                    failed_shapes.push(rep_sh);
                                    if active_reps_after.len() == 1 {
                                        direct_false_reps.push(rep_st);
                                    }
                                }
                                None => {
                                    aborts_seen += 1;
                                    break;
                                }
                            }
                        }
                        // If this parent pin family conflicted with `clean_seed` (never compatible
                        // across diverse reps), add its conflicting anti-cell to `D_new`
                        // (`forbidden_d`) so this branch never re-absorbs the parent's conflicting
                        // commitment while keeping overlapping sub-cells compatible with `(pe, pw)`
                        // (e.g. `peer_st ∧ x∈W` when `clean_seed` pins `x∈W` and only `peer_st ∧ x∈E`
                        // conflicts!) completely open for the new branch to harvest.
                        let narrow_forb = |base_forb: State| -> State {
                            let (anti_pe, anti_pw) = if orig_npins == 2 {
                                (orig_pe, orig_pw)
                            } else {
                                (pe, pw)
                            };
                            if anti_pe != [0; 4] || anti_pw != [0; 4] {
                                let mut ape = ope;
                                let mut apw = opw;
                                for s in 0..4 {
                                    let free = !(ope[s] | opw[s]);
                                    ape[s] |= anti_pw[s] & free;
                                    apw[s] |= anti_pe[s] & free;
                                }
                                build_state_with_explicit_pins(
                                    &self.root,
                                    self.ctx,
                                    base_forb.valid_shapes,
                                    &ape,
                                    &apw,
                                )
                                .filter(|cand| {
                                    subtract_state_from_region(
                                        &self.root,
                                        self.ctx,
                                        cand,
                                        &clean_seed,
                                    )
                                    .iter()
                                    .any(|p| count_layouts(p, self.ctx) > 0)
                                })
                                .unwrap_or(base_forb)
                            } else {
                                base_forb
                            }
                        };
                        if conflict_parent.is_some() && !fam_compat && saw_false && (ope != pe || opw != pw) {
                            let base_forb = narrow_forb(peer_st);
                            let fw = count_layouts(&base_forb, self.ctx);
                            forbidden_d.push(base_forb);
                            forbidden_w = forbidden_w.saturating_add(fw);
                        } else if conflict_parent.is_some() && !direct_false_reps.is_empty() {
                            // Same-pin or partial within-family conflict: forbid only the exact
                            // shapes directly proven 2-state incompatible with `clean_seed`,
                            // leaving all compatible sibling shapes free while guaranteeing
                            // `D_child ⊋ D_parent` strictly (preventing empty-`D` upgrade loops).
                            for fr in direct_false_reps {
                                let forb_st = if ope == pe && opw == pw {
                                    fr
                                } else {
                                    narrow_forb(fr)
                                };
                                let fw = count_layouts(&forb_st, self.ctx);
                                forbidden_d.push(forb_st);
                                forbidden_w = forbidden_w.saturating_add(fw);
                            }
                        }
                    }
                    // Strict conflict-exclusion witness (`D_child ⊋ D_parent`): when sampled
                    // parent reps were all compatible with `clean_seed` (e.g. a within-family
                    // shape conflict), binary-search the parent's uncovered states in `O(log S)`
                    // probes to isolate a single shape incompatible with `active_reps_after`,
                    // preventing empty-`D` conflict children from cycling back into parent clones.
                    if let Some(p_idx) = conflict_parent.filter(|&p| {
                        p < self.lines.len() && forbidden_d.len() == init_forb_len && aborts_seen < 2
                    }) {
                        let mut rem_states: Vec<(u128, State)> = Vec::new();
                        for st in &self.lines[p_idx].combo.states {
                            let mut parts =
                                subtract_state_from_region(&self.root, self.ctx, st, &clean_seed);
                            for &(cr, _, _) in &compat_reps {
                                let mut nxt = Vec::new();
                                for p in parts {
                                    nxt.extend(subtract_state_from_region(
                                        &self.root, self.ctx, &p, &cr,
                                    ));
                                }
                                parts = nxt;
                                if parts.is_empty() {
                                    break;
                                }
                            }
                            for p in parts {
                                let pw_l = count_layouts(&p, self.ctx);
                                if pw_l > 0 {
                                    rem_states.push((pw_l, p));
                                }
                            }
                        }
                        rem_states.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                        let split_shapes_half = |st: &State| -> Option<(State, State)> {
                            let ones: Vec<usize> = st.valid_shapes.iter_ones().collect();
                            if ones.len() <= 1 {
                                return None;
                            }
                            let (ope, opw) =
                                explicit_pins_relative_to_root(st, &self.root, self.ctx);
                            let mid = ones.len() / 2;
                            let mut s1 = ShapeSet::EMPTY;
                            let mut s2 = ShapeSet::EMPTY;
                            for &si in &ones[..mid] {
                                s1.set(si);
                            }
                            for &si in &ones[mid..] {
                                s2.set(si);
                            }
                            Some((
                                build_state_with_explicit_pins(&self.root, self.ctx, s1, &ope, &opw)?,
                                build_state_with_explicit_pins(&self.root, self.ctx, s2, &ope, &opw)?,
                            ))
                        };
                        let extra_node_cap = pair_b.saturating_mul(4);
                        let mut extra_nodes = 0u64;
                        for (_, rem_st) in rem_states {
                            if aborts_seen >= 2 || extra_nodes >= extra_node_cap {
                                break;
                            }
                            let Some(rem_after) = apply_root_lead(&rem_st, self.ctx, first_lead)
                            else {
                                continue;
                            };
                            let mut trial = active_reps_after.clone();
                            trial.push(rem_after);
                            let pair = compress_states_by_pins(&ra, self.ctx, &trial);
                            let res = can_make_union(
                                &pair,
                                self.ctx,
                                self.target,
                                &mut self.solver,
                                pair_b,
                            );
                            extra_nodes = extra_nodes.saturating_add(self.solver.nodes());
                            match res {
                                Some(true) => {
                                    let (ope, opw) = explicit_pins_relative_to_root(
                                        &rem_st, &self.root, self.ctx,
                                    );
                                    compat_reps.push((rem_st, ope, opw));
                                    active_reps_after.push(rem_after);
                                }
                                None => aborts_seen += 1,
                                Some(false) => {
                                    // Invariant: `active_reps_after ∪ {cur}` is proven `Some(false)`.
                                    let mut cur = rem_st;
                                    let isolated = loop {
                                        let Some((h1, h2)) = split_shapes_half(&cur) else {
                                            break true;
                                        };
                                        if extra_nodes >= extra_node_cap {
                                            break false;
                                        }
                                        let Some(h1_after) =
                                            apply_root_lead(&h1, self.ctx, first_lead)
                                        else {
                                            break false;
                                        };
                                        let mut t1 = active_reps_after.clone();
                                        t1.push(h1_after);
                                        let p1 = compress_states_by_pins(&ra, self.ctx, &t1);
                                        let r1 = can_make_union(
                                            &p1,
                                            self.ctx,
                                            self.target,
                                            &mut self.solver,
                                            pair_b,
                                        );
                                        extra_nodes =
                                            extra_nodes.saturating_add(self.solver.nodes());
                                        match r1 {
                                            Some(false) => cur = h1,
                                            None => break false,
                                            Some(true) => {
                                                let Some(h2_after) =
                                                    apply_root_lead(&h2, self.ctx, first_lead)
                                                else {
                                                    break false;
                                                };
                                                let mut t2 = active_reps_after.clone();
                                                t2.push(h2_after);
                                                let p2 =
                                                    compress_states_by_pins(&ra, self.ctx, &t2);
                                                let r2 = can_make_union(
                                                    &p2,
                                                    self.ctx,
                                                    self.target,
                                                    &mut self.solver,
                                                    pair_b,
                                                );
                                                extra_nodes = extra_nodes
                                                    .saturating_add(self.solver.nodes());
                                                match r2 {
                                                    Some(false) => cur = h2,
                                                    Some(true) => {
                                                        // 3-way conflict across `h1` and `h2`:
                                                        // commit `h1` so `active' ∪ {h2}` is false.
                                                        let (ope, opw) =
                                                            explicit_pins_relative_to_root(
                                                                &h1, &self.root, self.ctx,
                                                            );
                                                        compat_reps.push((h1, ope, opw));
                                                        active_reps_after.push(h1_after);
                                                        cur = h2;
                                                    }
                                                    None => break false,
                                                }
                                            }
                                        }
                                    };
                                    if isolated {
                                        forbidden_d.push(cur);
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut combo = SingleDummyCombination {
            layouts: 0,
            prob_pct: 0.0,
            leads,
            states: Vec::new(),
            clauses: Vec::new(),
        };
        insert_merged_state_into_combo(
            &self.root,
            self.ctx,
            self.total_layouts,
            &mut combo,
            clean_seed,
        );
        for &(rep_st, _, _) in &compat_reps {
            for piece in subtract_combo_from_state(&self.root, self.ctx, &rep_st, &combo) {
                if count_layouts(&piece, self.ctx) > 0 {
                    insert_merged_state_into_combo(
                        &self.root,
                        self.ctx,
                        self.total_layouts,
                        &mut combo,
                        piece,
                    );
                }
            }
        }
        if combo.layouts == 0 {
            return;
        }
        // Keep `forbidden_d` strictly disjoint from `combo` (`C ∩ D = ∅`).
        let mut clean_forbidden: Vec<State> = Vec::new();
        for f in forbidden_d {
            for piece in subtract_combo_from_state(&self.root, self.ctx, &f, &combo) {
                if count_layouts(&piece, self.ctx) > 0 {
                    clean_forbidden.push(piece);
                }
            }
        }
        // Suppress any conflict branch whose `(clean_seed, clean_forbidden)` is already subsumed
        // by an existing same-lead branch `l` (`clean_seed ⊆ C_l` and `D_l ⊆ clean_forbidden`),
        // guaranteeing strict progress and finite termination.
        if self.lines.iter().any(|l| {
            l.root_lead == first_lead
                && uncovered_weight_vs_combo(&self.root, self.ctx, &clean_seed, &l.combo) == 0
                    && l.forbidden.iter().all(|lf| {
                        let mut rem_f = vec![*lf];
                        for cf in &clean_forbidden {
                            let mut nxt = Vec::new();
                            for p in rem_f {
                                nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, cf));
                            }
                            rem_f = nxt;
                            if rem_f.is_empty() {
                                break;
                            }
                        }
                        rem_f.iter().all(|p| count_layouts(p, self.ctx) == 0)
                    })
            })
        {
            return;
        }
        let id = self.next_line_id;
        self.next_line_id += 1;
        let mut combo = combo;
        if combo.leads.is_empty() && first_lead.is_none() {
            combo.leads = extract_line_leads(&self.root, self.ctx, self.target, &mut self.solver, 8);
        }
        let mut line = CandidateLine {
            id,
            root_lead: first_lead,
            combo,
            forbidden: clean_forbidden,
            pending_live: BinaryHeap::new(),
            pending_dead: BinaryHeap::new(),
            pending_layouts: 0,
            swept_pins: FastHashMap::default(),
            queued_2pins: std::collections::BTreeMap::new(),
            steps_taken: 0,
            seq: 0,
            hint_overlay: FastHashMap::default(),
            vc_pruned_moves: FastHashSet::default(),
            has_vc_unmergeable: false,
            core_synth_fail_budget: 0,
        };
        // Initialize exact per-shape disjoint partition of `U = root \ (C ∪ D)` (excluding known
        // `dead_shapes`) so residual steps operate on clean single-shape regions immediately!
        let has_same_lead_peer = self.lines.iter().any(|l| l.root_lead == first_lead);
        for sidx in self.root.valid_shapes.iter_ones() {
            if self.dead_shapes.contains(sidx) {
                continue;
            }
            let mut sh_st = self.root;
            sh_st.valid_shapes = ShapeSet::EMPTY;
            sh_st.valid_shapes.set(sidx);
            sh_st.propagate_forced_pins(self.ctx);
            let mut rem_pieces = subtract_combo_from_state(&self.root, self.ctx, &sh_st, &line.combo);
            for f in &line.forbidden {
                let mut next = Vec::new();
                for p in rem_pieces {
                    next.extend(subtract_state_from_region(&self.root, self.ctx, &p, f));
                }
                rem_pieces = next;
                if rem_pieces.is_empty() {
                    break;
                }
            }
            for rem in rem_pieces {
                let w = count_layouts(&rem, self.ctx);
                if w > 0 {
                    let covered_by_peer = has_same_lead_peer
                        && self.lines.iter().any(|l| {
                            l.root_lead == first_lead
                                && uncovered_weight_vs_combo(&self.root, self.ctx, &rem, &l.combo) == 0
                        });
                    let init_tier = if has_same_lead_peer && !covered_by_peer { 2 } else { 1 };
                    line.push_item(init_tier, w, self.cfg.initial_leaf_budget.max(300_000), rem);
                }
            }
        }
        let idx = self.lines.len();
        self.lines.push(line);
        self.solver.drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
        let seed_npins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
        let sweep_b = if conflict_parent.is_some() {
            self.cfg.initial_leaf_budget.max(600_000)
        } else {
            self.cfg.initial_leaf_budget.max(350_000)
        };
        let warm_seed_sweep = seed_npins <= 4;
        // For a 1-pin conflict challenger without substantial cross-family `compat_reps` (e.g. a
        // primary honor-finesse plan branching off an unpinned drop parent), synthesize across all
        // DD-live non-forbidden shapes jointly in one native `State` first: prevents single-shape
        // side-suit shortcuts and certifies dozens of shapes in one PartitionTT pass (~0.5s vs 8s).
        let mut chunked_spawn_ok = false;
        let seed_w = count_layouts(&clean_seed, self.ctx);
        if conflict_parent.is_some()
            && seed_npins == 1
            && seed_w > 1
            && seed_w.saturating_mul(256) >= self.total_layouts
            && self.lines[idx].lb() <= seed_w.saturating_mul(4)
        {
            {
                let saved_overlay = std::mem::take(&mut self.lines[idx].hint_overlay);
                self.solver.clear_hint_tt();
                let sp_tx = self.solver.begin_hint_tx();
                let cur_lb = self.lines[idx].lb();
                if self.try_same_family_chunked_core_upgrade(
                    idx,
                    first_lead,
                    pe,
                    pw,
                    clean_seed.valid_shapes,
                    &clean_seed,
                    0,
                    sweep_b,
                    cur_lb,
                    false,
                    sp_tx,
                ) {
                    self.lines[idx].swept_pins.insert((pe, pw), sweep_b);
                    compat_reps.retain(|&(_, ope, opw)| {
                        self.lines[idx].combo.states.iter().any(|s| {
                            explicit_pins_relative_to_root(s, &self.root, self.ctx) == (ope, opw)
                        })
                    });
                    chunked_spawn_ok = true;
                } else {
                    self.solver.finish_hint_tx(sp_tx, false);
                    self.lines[idx].hint_overlay = saved_overlay;
                    self.solver
                        .apply_hint_overlay(&self.lines[idx].hint_overlay);
                }
            }
        }
        if !chunked_spawn_ok {
            self.sweep_pin_with_hints(
                idx,
                pe,
                pw,
                sweep_b,
                warm_seed_sweep,
                false,
                warm_seed_sweep,
            );
        }
        // On a 2-pin conflict branch `a ∧ b` whose parent was narrowed via its anti-cell `¬a ∧ ¬b`,
        // sweep each 1-pin relaxation `a` and `b` directly (warming iff `a ∧ b` already covers a
        // substantial `>= 1/5` share of its parent's LB; otherwise zero-cost hint-only harvest):
        // captures full disjunctive `a ∨ b` coverage across the unlocked shapes at spawn time!
        if let Some(p_idx) = conflict_parent {
            if orig_npins == 2 {
                let warm_relax = self.lines[idx].lb().saturating_mul(5)
                    >= self.lines[p_idx].lb().max(1);
                for s in 0..4 {
                    for is_e in [true, false] {
                        let mut m = if is_e { orig_pe[s] } else { orig_pw[s] };
                        while m != 0 {
                            let bit = 1u16 << (m.trailing_zeros() as u8);
                            m ^= bit;
                            let mut rpe = [0u16; 4];
                            let mut rpw = [0u16; 4];
                            if is_e {
                                rpe[s] = bit;
                            } else {
                                rpw[s] = bit;
                            }
                            if !self.lines[idx].swept_pins.contains_key(&(rpe, rpw)) {
                                self.sweep_pin_with_hints(
                                    idx,
                                    rpe,
                                    rpw,
                                    sweep_b,
                                    false,
                                    false,
                                    warm_relax,
                                );
                            }
                        }
                    }
                }
                if warm_relax
                    && seed_npins == 1
                    && !self.lines[idx].swept_pins.contains_key(&(orig_pe, orig_pw))
                {
                    self.sweep_pin_with_hints(
                        idx, orig_pe, orig_pw, sweep_b, false, false, true,
                    );
                }
            }
        }
        if !compat_reps.is_empty() {
            // Warm the top 2 heaviest inherited `<= 1`-pin families immediately; harvest all
            // remaining inherited `<= 2`-pin families via fast hint-only sweep (avoiding O(k^2)
            // recursive 2-pin warm cascades during spawn — they escalate anytime via re-sweep
            // and same-lead peer fusion!).
            let mut warmed_compat = 0usize;
            for (_, ope, opw) in compat_reps {
                let cn: u32 = ope.iter().chain(opw.iter()).map(|m| m.count_ones()).sum();
                if cn <= 2 {
                    // Conflict branches seeded by an unpinned or 1-pin core continuation (e.g. a
                    // 4-1 trump safety play or 1-pin finesse competing against an unpinned drop)
                    // also warm the single heaviest compatible `<= 1`-pin parent family so they
                    // inherit all shared layouts immediately instead of stalling behind Line 0.
                    let warm_cap = if conflict_parent.is_none() {
                        2
                    } else if seed_npins <= 1 {
                        1
                    } else {
                        0
                    };
                    let do_warm = cn <= 1 && warmed_compat < warm_cap;
                    if do_warm {
                        warmed_compat += 1;
                    }
                    self.sweep_pin_with_hints(idx, ope, opw, sweep_b, do_warm, false, do_warm);
                }
            }
        } else if (pe != [0; 4] || pw != [0; 4]) && count_layouts(&clean_seed, self.ctx) > 1 {
            // Harvest hint-compatible unpinned shapes at spawn (~10ms); full unpinned joint
            // warming runs on the incumbent via `try_resweep_line_active_pin`.
            self.sweep_pin_with_hints(idx, [0; 4], [0; 4], sweep_b, false, false, false);
        }
        // E<->W defender symmetry: if a freshly spawned 1-pin line `(x in E)` has uncovered
        // complement `(x in W)` (e.g. two-way suit combination `♥J(W) ⊔ ♥J(E)` or either-side
        // squeeze `♦K(E) ⊔ ♦K(W)`), immediately try sweeping `(pw, pe)` directly into the line!
        if seed_npins == 1
            && count_layouts(&clean_seed, self.ctx) > 1
            && !self.lines[idx].swept_pins.contains_key(&(pw, pe))
        {
            self.sweep_pin_with_hints(
                idx,
                pw,
                pe,
                sweep_b,
                false,
                false,
                conflict_parent.is_none(),
            );
        }
        if conflict_parent.is_none() && count_layouts(&clean_seed, self.ctx) > 1 {
            let mut peer_pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
            for (j, other) in self.lines.iter().enumerate() {
                if j == idx {
                    continue;
                }
                for st in &other.combo.states {
                    if count_layouts(st, self.ctx).saturating_mul(64) < self.total_layouts {
                        continue;
                    }
                    let (ope, opw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                    let np: u32 = ope.iter().chain(opw.iter()).map(|m| m.count_ones()).sum();
                    if np == 1
                        && (ope != pe || opw != pw)
                        && !self.lines[idx].swept_pins.contains_key(&(ope, opw))
                        && !peer_pins.contains(&(ope, opw))
                    {
                        peer_pins.push((ope, opw));
                    }
                }
            }
            for (ope, opw) in peer_pins {
                self.sweep_pin_with_hints(idx, ope, opw, sweep_b, false, false, false);
            }
        }
    }

    /// Greedily removes any unnecessary explicit pins from a proven-winnable `seed_st` so newly
    /// spawned lines start as general as possible (e.g. stripping an irrelevant `♠Q` pin from
    /// `♠Q in East ∧ ♣Q in West` to yield pure `♣Q in West`).
    fn unpin_seed(&mut self, mut st: State, first_lead: Option<Card>, budget: u64) -> State {
        let (mut pe, mut pw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
        if pe == [0; 4] && pw == [0; 4] {
            return st;
        }
        let orig_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
        let allow_deep_esc = self.lines.is_empty() && orig_pins >= 3;
        let mut esc_left = 4u8;

        // Multi-pin suit relaxation for heavily pinned (`>= 3`-pin) suits: when a causal drill-down
        // pins all East and West cards in a suit (`floating[s] == 0`), dropping any single card is
        // a no-op because `propagate_forced_pins` immediately re-pins it from the fixed suit count!
        // Try unpinning the whole suit first, then keeping only its top 1 (or top 2) pinned honors,
        // and finally unlocking `floating[s] == 0` by dropping the lowest `(East, West)` pair together
        // so the 1-card pass below can peel every remaining non-essential pin.
        let mut try_multi_relax =
            |this: &mut Self, st_cur: &mut State, pe2: [u16; 4], pw2: [u16; 4]| -> bool {
                let Some(cand) = build_state_with_explicit_pins(
                    &this.root,
                    this.ctx,
                    st_cur.valid_shapes,
                    &pe2,
                    &pw2,
                ) else {
                    return false;
                };
                if cand.floating == st_cur.floating {
                    return false;
                }
                let probe = match first_lead {
                    Some(c0) => match cand.apply_move(this.ctx, c0) {
                        Some(ca) => ca,
                        None => return false,
                    },
                    None => cand,
                };
                let shared = SharedState::from_state(&probe, this.ctx);
                let base_ws = extract_up_to_two_witnesses(&probe, this.ctx);
                for (ew, ww) in base_ws
                    .iter()
                    .copied()
                    .chain(high_to_east_witness(&probe, this.ctx))
                    .chain(this.extract_covering_witnesses(&probe))
                {
                    this.dd_concrete.reset_search_limits(Some(50_000));
                    let (wok, _) = this
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), this.target);
                    if !this.dd_concrete.aborted() && !wok {
                        return false;
                    }
                }
                this.solver.reset_search_limits(Some(budget));
                let (mut ok, _) = this.solver.can_make(&probe, this.ctx, this.target);
                let mut aborted = this.solver.aborted();
                if aborted && allow_deep_esc && esc_left > 0 {
                    let cand_np: u32 = pe2.iter().chain(pw2.iter()).map(|m| m.count_ones()).sum();
                    if cand_np <= 8 {
                        esc_left -= 1;
                        let esc_b = budget.saturating_mul(3).max(1_000_000);
                        this.solver.reset_search_limits(Some(esc_b));
                        ok = this.solver.can_make(&probe, this.ctx, this.target).0;
                        aborted = this.solver.aborted();
                    }
                }
                if !aborted && ok {
                    *st_cur = cand;
                    true
                } else {
                    false
                }
            };

        for s in 0..4 {
            let union_s = pe[s] | pw[s];
            if union_s.count_ones() < 3 || (st.floating[s] != 0 && orig_pins < 5) {
                continue;
            }
            // 1. Drop all explicit pins in suit `s`.
            let (mut pe0, mut pw0) = (pe, pw);
            pe0[s] = 0;
            pw0[s] = 0;
            if try_multi_relax(self, &mut st, pe0, pw0) {
                (pe, pw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                continue;
            }
            // 2. Keep only the single highest pinned card in suit `s`.
            let top1 = 1u16 << (15 - union_s.leading_zeros() as u8);
            let (mut pe1, mut pw1) = (pe0, pw0);
            if (pe[s] & top1) != 0 {
                pe1[s] = top1;
            } else {
                pw1[s] = top1;
            }
            if try_multi_relax(self, &mut st, pe1, pw1) {
                (pe, pw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                continue;
            }
            // 3. Keep only the top two pinned cards in suit `s`.
            let rem_s = union_s ^ top1;
            if rem_s.count_ones() >= 2 {
                let top2 = 1u16 << (15 - rem_s.leading_zeros() as u8);
                let (mut pe2, mut pw2) = (pe1, pw1);
                if (pe[s] & top2) != 0 {
                    pe2[s] |= top2;
                } else {
                    pw2[s] |= top2;
                }
                if try_multi_relax(self, &mut st, pe2, pw2) {
                    (pe, pw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                    continue;
                }
            }
            // 4. If suit `s` is completely pinned (`floating[s] == 0`), drop the lowest East and
            //    lowest West pins together to break the forced-count lock.
            if st.floating[s] == 0 && pe[s] != 0 && pw[s] != 0 {
                let (mut pep, mut pwp) = (pe, pw);
                pep[s] &= pep[s].wrapping_sub(1);
                pwp[s] &= pwp[s].wrapping_sub(1);
                if try_multi_relax(self, &mut st, pep, pwp) {
                    (pe, pw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                }
            }
        }

        let mut rem_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
        for s in 0..4 {
            for is_e in [true, false] {
                let mut m = if is_e { pe[s] } else { pw[s] };
                while m != 0 {
                    let bit = 1u16 << (m.trailing_zeros() as u8);
                    m ^= bit;
                    let mut pe2 = pe;
                    let mut pw2 = pw;
                    if is_e {
                        pe2[s] &= !bit;
                    } else {
                        pw2[s] &= !bit;
                    }
                    let Some(cand) = build_state_with_explicit_pins(
                        &self.root,
                        self.ctx,
                        st.valid_shapes,
                        &pe2,
                        &pw2,
                    ) else {
                        continue;
                    };
                    if cand.floating == st.floating {
                        continue;
                    }
                    let probe = match first_lead {
                        Some(c0) => match cand.apply_move(self.ctx, c0) {
                            Some(ca) => ca,
                            None => continue,
                        },
                        None => cand,
                    };
                    // Exact DD necessary condition: `cand` contains the opposite-side slice where
                    // `bit` belongs to `!is_e`; if any concrete layout in that slice fails DD,
                    // `cand` cannot be universally SD-winnable (~0.1ms vs 300K symbolic nodes).
                    let (mut ope, mut opw) = (pe2, pw2);
                    if is_e {
                        opw[s] |= bit;
                    } else {
                        ope[s] |= bit;
                    }
                    let opp_probe = build_state_with_explicit_pins(
                        &self.root,
                        self.ctx,
                        st.valid_shapes,
                        &ope,
                        &opw,
                    )
                    .and_then(|opp_cand| match first_lead {
                        Some(c0) => opp_cand.apply_move(self.ctx, c0),
                        None => Some(opp_cand),
                    });
                    if let Some(op) = &opp_probe {
                        let shared = SharedState::from_state(op, self.ctx);
                        let mut dd_lost = false;
                        for (ew, ww) in extract_up_to_two_witnesses(op, self.ctx) {
                            self.dd_concrete.reset_search_limits(Some(60_000));
                            let (ok, _) = self
                                .dd_concrete
                                .can_make(&shared.to_dd_state(ew, ww), self.target);
                            if !self.dd_concrete.aborted() && !ok {
                                dd_lost = true;
                                break;
                            }
                        }
                        if dd_lost {
                            continue;
                        }
                    }
                    self.solver.reset_search_limits(Some(budget));
                    let (mut ok, _) = self.solver.can_make(&probe, self.ctx, self.target);
                    let mut aborted = self.solver.aborted();
                    // When generalizing a deep (`>= 3`-pin) initial bootstrap seed, if dropping a
                    // pin merely aborted at `budget` (not refuted) and the opposite slice passes
                    // the antipodal + strength-2 covering witnesses, escalate once (`3×`, `>= 1M`)
                    // so 1/2-pin cores needing 400K-1M nodes peel cleanly before spawning Line #0.
                    if aborted && allow_deep_esc && esc_left > 0 && rem_pins <= 5 {
                        let cov_ok = opp_probe.as_ref().is_some_and(|op| {
                            let shared = SharedState::from_state(op, self.ctx);
                            high_to_east_witness(op, self.ctx)
                                .into_iter()
                                .chain(self.extract_covering_witnesses(op))
                                .all(|(ew, ww)| {
                                    self.dd_concrete.reset_search_limits(Some(50_000));
                                    let (wok, _) = self
                                        .dd_concrete
                                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                                    self.dd_concrete.aborted() || wok
                                })
                        });
                        if cov_ok {
                            esc_left -= 1;
                            let esc_b = budget.saturating_mul(3).max(1_000_000);
                            self.solver.reset_search_limits(Some(esc_b));
                            ok = self.solver.can_make(&probe, self.ctx, self.target).0;
                            aborted = self.solver.aborted();
                        }
                    }
                    if !aborted && ok {
                        st = cand;
                        pe = pe2;
                        pw = pw2;
                        rem_pins = rem_pins.saturating_sub(1);
                    }
                }
            }
        }
        st
    }

    /// Pure single-queue pin-family generalization: given an explicit pin pair `(pe, pw)`,
    /// scans all remaining uncovered shapes with `(pe, pw)` via `self.solver`'s `hint_tt`,
    /// warming `hint_tt` on the easiest uncovered shape if needed, then batch-verifies winners
    /// with `can_make_union_following_hints` (binary-splitting on conflict), inserts them into
    /// `self.lines[idx].combo`, and subtracts them from `pending_*`.
    /// Deduplicated per line via `swept_pins` so each `(pe, pw)` family is swept at most once
    /// unless a new region explicitly merges with it.
    fn sweep_pin_with_hints(
        &mut self,
        idx: usize,
        pe: [u16; 4],
        pw: [u16; 4],
        budget: u64,
        force: bool,
        allow_spawn: bool,
        warm_if_miss: bool,
    ) {
        if !force
            && self.lines[idx]
                .swept_pins
                .get(&(pe, pw))
                .is_some_and(|&prev_b| prev_b >= budget)
        {
            return;
        }
        if warm_if_miss {
            self.lines[idx]
                .swept_pins
                .entry((pe, pw))
                .and_modify(|b| *b = (*b).max(budget))
                .or_insert(budget);
        }
        self.solver.apply_hint_overlay(&self.lines[idx].hint_overlay);
        self.solver.clear_hint_write_log();
        let first_lead = self.lines[idx].root_lead;
        let root_eff = match first_lead {
            Some(c0) => match self.root.apply_move(self.ctx, c0) {
                Some(ra) => ra,
                None => return,
            },
            None => self.root,
        };

        // Collect all uncovered shapes for `(pe, pw)` strictly outside `forbidden` (`D`).
        let mut cands: Vec<(u32, u128, State, State)> = Vec::new();
        for sidx in self.root.valid_shapes.iter_ones() {
            if self.dead_shapes.contains(sidx) {
                continue;
            }
            let mut one_sh = ShapeSet::EMPTY;
            one_sh.set(sidx);
            let Some(sh_st) =
                build_state_with_explicit_pins(&self.root, self.ctx, one_sh, &pe, &pw)
            else {
                continue;
            };
            let mut allowed_pieces = vec![sh_st];
            for f in &self.lines[idx].forbidden {
                let mut next = Vec::new();
                for p in allowed_pieces {
                    next.extend(subtract_state_from_region(&self.root, self.ctx, &p, f));
                }
                allowed_pieces = next;
                if allowed_pieces.is_empty() {
                    break;
                }
            }
            for piece_st in allowed_pieces {
                let uncov = uncovered_weight_vs_combo(
                    &self.root,
                    self.ctx,
                    &piece_st,
                    &self.lines[idx].combo,
                );
                if uncov == 0 {
                    continue;
                }
                let probe = match first_lead {
                    Some(c0) => match piece_st.apply_move(self.ctx, c0) {
                        Some(sa) => sa,
                        None => continue,
                    },
                    None => piece_st,
                };
                let n_fl: u32 = probe.floating.iter().map(|m| m.count_ones()).sum();
                cands.push((n_fl, uncov, piece_st, probe));
            }
        }
        if cands.is_empty() {
            self.lines[idx].swept_pins.insert((pe, pw), u64::MAX);
            return;
        }

        let swept_n_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
        let max_spawn_pins = 2u32.saturating_add((budget / 1_000_000) as u32);
        let allow_spawn = allow_spawn && swept_n_pins <= max_spawn_pins;

        // Phase A: fast concrete DD pre-filter (with O(1) cached loss lookup across all pin
        // families!) BEFORE running 1-shape `can_make_following_hints`. Any shape with a proven
        // concrete DD-losing layout can NEVER be 100% SD-winnable, saving millions of wasted
        // symbolic nodes on dead/mixed shapes!
        // Smoothly escalating per-shape Phase A hint-verification budget: shapes already matching
        // `hint_tt` verify in a few hundred to ~20K nodes (branching factor 1), while unhinted
        // shapes fail fast to the single joint warm probe instead of repeating multi-hundred-K
        // unguided searches across 200 shapes (critical for single-core mobile speed).
        // Smoothly escalating per-shape Phase A hint-verification budget (`budget / 8`, zero step
        // cliffs): shapes matching `hint_tt` verify fast (branching factor 1), unhinted shapes fail
        // fast to the joint warm probe on mobile, and `800K -> 1.6M -> 3.2M` anytime re-sweeps
        // automatically widen to `100K -> 200K -> 400K` to sweep every remaining corner shape.
        let guided_a_b = if budget >= 800_000 {
            (budget / 5).max(160_000)
        } else {
            (budget / 8).max(60_000)
        };
        // Anytime sequential Phase A budgets:
        // - `phase_a_fail_cap` charges only failed/aborted searches (`3 * budget -> ∞`), so a
        //   winning streak across compatible shapes runs unimpeded while dead sweeps fail fast.
        // - `zero_win_cap` (`2 + budget / 1.2M -> ∞`) provides blame-free suit-length failure
        //   dampening: once a suit length `(s, len)` has failed `zero_win_cap` times with zero
        //   wins, redundant shapes carrying `(s, len)` (and no untested `(s2, len2)`) skip full
        //   search (still running the O(1) strict-hint pass) and defer to re-sweeps/warm.
        let phase_a_fail_cap = budget.saturating_mul(4);
        let zero_win_cap = 3u16.saturating_add((budget / 800_000).min(1_000) as u16);
        let iso_fail_cap = 1u16.saturating_add((budget / 1_200_000).min(1_000) as u16);
        let phase_a_b = if warm_if_miss && self.lines[idx].hint_overlay.is_empty() {
            // Brand-new line with an empty hint table: skip repeated unguided single-shape searches
            // in Phase A (still running the fast DD pre-filter!), warm once on the heaviest shape,
            // and harvest all remaining shapes in a single guided pass.
            0
        } else {
            guided_a_b
        };
        let mut winners: Vec<State> = Vec::new();
        let mut non_winners: Vec<(u32, u128, State, State)> = Vec::new();
        let mut mixed_1pin_for_2pin: Vec<(u128, State, State)> = Vec::new();
        let mut win_weight = 0u128;
        let mut total_cand_weight = 0u128;
        let mut to_check: Vec<(u32, u128, State, State)> = Vec::with_capacity(cands.len());
        for &(n_fl, uncov, sh_st, probe) in &cands {
            total_cand_weight = total_cand_weight.saturating_add(uncov);
            let sidx = sh_st.valid_shapes.iter_ones().next().unwrap_or(0);
            // 1. O(1) cached concrete DD-loss check (~1ns): does any previously discovered
            //    DD-losing layout for `(first_lead, sidx)` satisfy `(pe, pw)`?
            let cached_loss = self
                .lead_shape_dd_losses
                .get(&(first_lead, sidx))
                .and_then(|losses| {
                    losses.iter().copied().find(|&(ew, ww)| {
                        (0..4).all(|s| {
                            (ew[s] & probe.pinned_e[s]) == probe.pinned_e[s]
                                && (ww[s] & probe.pinned_w[s]) == probe.pinned_w[s]
                        })
                    })
                });
            if cached_loss.is_some() {
                if swept_n_pins <= 1 {
                    mixed_1pin_for_2pin.push((uncov, sh_st, probe));
                }
                continue;
            }
            to_check.push((n_fl, uncov, sh_st, probe));
        }
        // Order deterministically by descending layout weight (`cands` is ordered by `sidx`).
        to_check.sort_by_key(|item| std::cmp::Reverse(item.1));

        #[cfg(not(target_arch = "wasm32"))]
        let mut ran_parallel = false;
        #[cfg(not(target_arch = "wasm32"))]
        if to_check.len() >= 4 && parallel_phase_a::is_parallel() {
            ran_parallel = true;
            // Deterministic wave-batched parallel Phase A:
            //   1. Main-thread O(1) read-only strict-hint sweep certifies all already-hinted
            //      shapes before and after every hint-extending wave (~0.01ms/shape).
            //   2. Fixed `WAVE_SIZE` batches (thread-count-independent = 100% deterministic) run
            //      DD pre-filter + hint-guided search in parallel, applying the exact same anytime
            //      `phase_a_fail_cap` and blame-free cold-suit-length dampening as sequential mode
            //      while propagating wave-1 hint discoveries into wave 2+ with zero clobbering.
            let par_fail_cap = budget.saturating_mul(4);
            let mut pa_fail_nodes = 0u64;
            let mut any_pa_win = false;
            let mut sl_wins = [[0u16; 14]; 4];
            let mut sl_fails = [[0u16; 14]; 4];
            let mut sl_iso_fails = [[0u16; 14]; 4];
            for cst in &self.lines[idx].combo.states {
                let (cpe, cpw) = explicit_pins_relative_to_root(cst, &self.root, self.ctx);
                if cpe == pe && cpw == pw {
                    any_pa_win = true;
                    for csi in cst.valid_shapes.iter_ones() {
                        let csh = self.ctx.shapes[csi];
                        for s in 0..4 {
                            sl_wins[s][csh[s] as usize] =
                                sl_wins[s][csh[s] as usize].saturating_add(1);
                        }
                    }
                }
            }
            let mut has_hints = !self.solver.hint_tt_is_empty();
            let mut hints_dirty = true;
            let mut strict_dirty = true;
            let mut strict_base = 0usize;
            let mut strict_cache: Vec<bool> = Vec::new();
            let mut active_hints: Vec<(u64, Card)> = Vec::new();
            let mut wave: Vec<(u32, u128, State, State)> =
                Vec::with_capacity(parallel_phase_a::WAVE_SIZE);
            let mut cursor = 0usize;
            while cursor < to_check.len() {
                if strict_dirty && phase_a_b > 0 && has_hints {
                    strict_dirty = false;
                    strict_base = cursor;
                    strict_cache = if to_check.len() - cursor >= 16 {
                        parallel_phase_a::run_strict_hints_batch(
                            &to_check[cursor..],
                            self.ctx,
                            self.target,
                            &self.solver,
                            4_096,
                        )
                    } else {
                        Vec::new()
                    };
                }
                wave.clear();
                while cursor < to_check.len() && wave.len() < parallel_phase_a::WAVE_SIZE {
                    let pos = cursor;
                    let item @ (n_fl, uncov, sh_st, probe) = to_check[pos];
                    cursor += 1;
                    let sidx = sh_st.valid_shapes.iter_ones().next().unwrap_or(0);
                    let sh = self.ctx.shapes[sidx];
                    let strict_ok = if phase_a_b == 0 || !has_hints {
                        false
                    } else if !strict_cache.is_empty() {
                        strict_cache[pos - strict_base]
                    } else {
                        crate::exact_sd::can_make_union_strict_hints_with_hull(
                            std::slice::from_ref(&probe),
                            probe.valid_shapes,
                            self.ctx,
                            self.target,
                            &self.solver,
                            4_096,
                        )
                        .0
                    };
                    if strict_ok {
                        any_pa_win = true;
                        for s in 0..4 {
                            sl_wins[s][sh[s] as usize] =
                                sl_wins[s][sh[s] as usize].saturating_add(1);
                        }
                        winners.push(sh_st);
                        win_weight = win_weight.saturating_add(uncov);
                        continue;
                    }
                    if phase_a_b > 0 && pa_fail_nodes >= par_fail_cap {
                        non_winners.push((n_fl, uncov, sh_st, probe));
                        continue;
                    }
                    let has_cold_len = (0..4).any(|s| {
                        let l = sh[s] as usize;
                        sl_wins[s][l] == 0
                            && (sl_fails[s][l] >= zero_win_cap
                                || sl_iso_fails[s][l] >= iso_fail_cap)
                    });
                    let has_untested_len = !any_pa_win
                        && (0..4).any(|s| {
                            let l = sh[s] as usize;
                            sl_wins[s][l] == 0 && sl_fails[s][l] == 0
                        });
                    if phase_a_b > 0 && has_cold_len && !has_untested_len {
                        non_winners.push((n_fl, uncov, sh_st, probe));
                        continue;
                    }
                    wave.push(item);
                }
                if wave.is_empty() {
                    break;
                }
                if phase_a_b > 0 && hints_dirty {
                    active_hints = self.solver.active_hint_entries();
                    hints_dirty = false;
                }
                let outcomes = parallel_phase_a::run_phase_a(
                    &wave,
                    self.ctx,
                    self.target,
                    phase_a_b,
                    swept_n_pins <= 1,
                    &active_hints,
                );
                for (&(n_fl, uncov, sh_st, probe), outcome) in wave.iter().zip(outcomes) {
                    let sidx = sh_st.valid_shapes.iter_ones().next().unwrap_or(0);
                    let sh = self.ctx.shapes[sidx];
                    match outcome {
                        parallel_phase_a::PhaseAOutcome::DdLoss(lw, dd_n) => {
                            pa_fail_nodes = pa_fail_nodes.saturating_add(dd_n / 4);
                            self.record_dd_loss_witness(first_lead, sidx, lw);
                            if swept_n_pins <= 1 {
                                mixed_1pin_for_2pin.push((uncov, sh_st, probe));
                            }
                        }
                        parallel_phase_a::PhaseAOutcome::Win(writes) => {
                            if !writes.is_empty() {
                                self.solver.replay_hint_writes(&writes);
                                has_hints = true;
                                hints_dirty = true;
                                strict_dirty = true;
                            }
                            any_pa_win = true;
                            for s in 0..4 {
                                sl_wins[s][sh[s] as usize] =
                                    sl_wins[s][sh[s] as usize].saturating_add(1);
                            }
                            winners.push(sh_st);
                            win_weight = win_weight.saturating_add(uncov);
                        }
                        parallel_phase_a::PhaseAOutcome::NonWin(used) => {
                            pa_fail_nodes = pa_fail_nodes.saturating_add(used);
                            if phase_a_b > 0 {
                                let mut non_hot_cnt = 0u8;
                                let mut last_non_hot = 0usize;
                                for s in 0..4 {
                                    if sl_wins[s][sh[s] as usize] == 0 {
                                        non_hot_cnt += 1;
                                        last_non_hot = s;
                                    }
                                }
                                if any_pa_win && non_hot_cnt == 1 {
                                    let li = sh[last_non_hot] as usize;
                                    sl_iso_fails[last_non_hot][li] =
                                        sl_iso_fails[last_non_hot][li].saturating_add(1);
                                }
                                let mut cold_s = [false; 4];
                                for s in 0..4 {
                                    let l = sh[s] as usize;
                                    cold_s[s] = sl_wins[s][l] == 0
                                        && (sl_fails[s][l] >= zero_win_cap
                                            || sl_iso_fails[s][l] >= iso_fail_cap);
                                }
                                for s in 0..4 {
                                    if !(0..4).any(|s2| s2 != s && cold_s[s2]) {
                                        let l = sh[s] as usize;
                                        sl_fails[s][l] = sl_fails[s][l].saturating_add(1);
                                    }
                                }
                            }
                            non_winners.push((n_fl, uncov, sh_st, probe));
                        }
                    }
                }
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        let run_seq = !ran_parallel;
        #[cfg(target_arch = "wasm32")]
        let run_seq = true;

        if run_seq {
            let mut has_hints = !self.solver.hint_tt_is_empty();
            let mut pa_fail_nodes = 0u64;
            let mut dd_aborts = 0u32;
            let mut dd_kills = 0u32;
            let mut any_pa_win = false;
            let mut sl_wins = [[0u16; 14]; 4];
            let mut sl_fails = [[0u16; 14]; 4];
            let mut sl_iso_fails = [[0u16; 14]; 4];
            // Seed baseline hot lengths from the line's existing unpinned/same-pin seed shape (if any)
            // so isolated single-suit deviations (e.g. changing only 1 of 4 suit lengths from a known
            // winner and failing) fail fast in `iso_fail_cap` probes instead of scanning all 200 shapes.
            for cst in &self.lines[idx].combo.states {
                let (cpe, cpw) = explicit_pins_relative_to_root(cst, &self.root, self.ctx);
                if cpe == pe && cpw == pw {
                    any_pa_win = true;
                    for csi in cst.valid_shapes.iter_ones() {
                        let csh = self.ctx.shapes[csi];
                        for s in 0..4 {
                            sl_wins[s][csh[s] as usize] =
                                sl_wins[s][csh[s] as usize].saturating_add(1);
                        }
                    }
                }
            }
            for &(n_fl, uncov, sh_st, probe) in &to_check {
                let sidx = sh_st.valid_shapes.iter_ones().next().unwrap_or(0);
                let sh = self.ctx.shapes[sidx];
                // Fast read-only strict-hint check (~0.01ms): runs on ALL shapes (even past
                // `phase_a_fail_cap`), certifying every already-hinted shape with zero DD cost.
                if phase_a_b > 0
                    && has_hints
                    && crate::exact_sd::can_make_union_strict_hints_with_hull(
                        std::slice::from_ref(&probe),
                        probe.valid_shapes,
                        self.ctx,
                        self.target,
                        &self.solver,
                        4_096,
                    )
                    .0
                {
                    any_pa_win = true;
                    for s in 0..4 {
                        sl_wins[s][sh[s] as usize] = sl_wins[s][sh[s] as usize].saturating_add(1);
                    }
                    winners.push(sh_st);
                    win_weight = win_weight.saturating_add(uncov);
                    continue;
                }
                if pa_fail_nodes >= phase_a_fail_cap {
                    non_winners.push((n_fl, uncov, sh_st, probe));
                    continue;
                }
                let has_cold_len = (0..4).any(|s| {
                    let l = sh[s] as usize;
                    sl_wins[s][l] == 0
                        && (sl_fails[s][l] >= zero_win_cap || sl_iso_fails[s][l] >= iso_fail_cap)
                });
                let has_untested_len = !any_pa_win
                    && (0..4).any(|s| {
                        let l = sh[s] as usize;
                        sl_wins[s][l] == 0 && sl_fails[s][l] == 0
                    });
                if phase_a_b > 0 && has_cold_len && !has_untested_len {
                    non_winners.push((n_fl, uncov, sh_st, probe));
                    continue;
                }
                // Adaptive DD filter: bail out for the rest of this sweep once 4 consecutive
                // probes aborted with zero losses (hard 12-card deals where DdSolver(12K) never
                // refutes), while keeping full filtering on deals where losses resolve cheaply.
                if dd_kills > 0 || dd_aborts < 4 {
                    let (dd_loss, dd_nodes, dd_ab) = phase_a_dd_loss(
                        &mut self.dd_concrete,
                        &probe,
                        self.ctx,
                        self.target,
                        n_fl,
                        phase_a_b,
                        swept_n_pins <= 1,
                    );
                    if let Some(lw) = dd_loss {
                        dd_kills += 1;
                        pa_fail_nodes = pa_fail_nodes.saturating_add(dd_nodes / 4);
                        self.record_dd_loss_witness(first_lead, sidx, lw);
                        if swept_n_pins <= 1 {
                            mixed_1pin_for_2pin.push((uncov, sh_st, probe));
                        }
                        continue;
                    }
                    if dd_ab {
                        dd_aborts += 1;
                        pa_fail_nodes = pa_fail_nodes.saturating_add(dd_nodes / 2);
                    }
                }
                if phase_a_b == 0 || pa_fail_nodes >= phase_a_fail_cap {
                    non_winners.push((n_fl, uncov, sh_st, probe));
                    continue;
                }
                // Give 2× guided budget when all 4 suit lengths of `sh` have already won in this
                // sweep (very high win rate; harvests the remaining 2-4 shapes of a winning suit
                // break on the first pass without paying extra on speculative shapes).
                let all_hot = any_pa_win && (0..4).all(|s| sl_wins[s][sh[s] as usize] > 0);
                let eff_pa_b = if all_hot {
                    phase_a_b.saturating_mul(2)
                } else {
                    phase_a_b
                };
                let pa_tx = self.solver.begin_hint_tx();
                self.solver.reset_search_limits(Some(eff_pa_b));
                let pa_ok = self
                    .solver
                    .can_make_following_hints(&probe, self.ctx, self.target);
                let used = self.solver.nodes();
                self.solver.finish_hint_tx(pa_tx, pa_ok);
                if pa_ok {
                    has_hints = true;
                    any_pa_win = true;
                    for s in 0..4 {
                        sl_wins[s][sh[s] as usize] = sl_wins[s][sh[s] as usize].saturating_add(1);
                    }
                    winners.push(sh_st);
                    win_weight = win_weight.saturating_add(uncov);
                } else {
                    pa_fail_nodes = pa_fail_nodes.saturating_add(used);
                    // Isolated deviation: if 3 of 4 suits already have a winning shape at `sh[s2]`
                    // and only 1 suit `s_iso` has `sl_wins == 0`, attribute an isolated miss to `s_iso`.
                    let mut non_hot_cnt = 0u8;
                    let mut last_non_hot = 0usize;
                    for s in 0..4 {
                        if sl_wins[s][sh[s] as usize] == 0 {
                            non_hot_cnt += 1;
                            last_non_hot = s;
                        }
                    }
                    if any_pa_win && non_hot_cnt == 1 {
                        let li = sh[last_non_hot] as usize;
                        sl_iso_fails[last_non_hot][li] =
                            sl_iso_fails[last_non_hot][li].saturating_add(1);
                    }
                    // Blame-free accounting: only attribute a failure to `(s, sh[s])` when no
                    // other suit in `sh` is already cold.
                    let mut cold_s = [false; 4];
                    for s in 0..4 {
                        let l = sh[s] as usize;
                        cold_s[s] = sl_wins[s][l] == 0
                            && (sl_fails[s][l] >= zero_win_cap
                                || sl_iso_fails[s][l] >= iso_fail_cap);
                    }
                    for s in 0..4 {
                        if !(0..4).any(|s2| s2 != s && cold_s[s2]) {
                            let l = sh[s] as usize;
                            sl_fails[s][l] = sl_fails[s][l].saturating_add(1);
                        }
                    }
                    non_winners.push((n_fl, uncov, sh_st, probe));
                }
            }
        }

        // Prepare `base_eff` for joint union verification.
        let mut base_eff: Vec<State> = self.lines[idx]
            .combo
            .states
            .iter()
            .filter_map(|s| match first_lead {
                Some(c0) => s.apply_move(self.ctx, c0),
                None => Some(*s),
            })
            .collect();

        // If `hint_tt` missed most of the uncovered weight for `(pe, pw)` (e.g. Phase A only
        // caught a tiny freak void shape), warm `hint_tt` JOINTLY using a compact Core Representative
        // (1 heaviest shape per existing pin family in `combo.states`, up to 3 families, + `probe`),
        // which solves in ~20-100ms while preserving ALL existing families in `hint_tt`!
        let mut incompat_seed: Option<State> = None;
        let mut incompat_seed_w: u128 = 0;
        let mut core0_upgrade_seed: Option<State> = None;
        let mut core0_upgrade_w: u128 = 0;
        let warmed_joint = win_weight.saturating_mul(4) >= total_cand_weight;
        let mut found_new_warm = false;
        let mut discovered_2pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
        let mut non_winners_copy_for_2pin: Vec<(u128, State, State)> = if swept_n_pins <= 1 {
            let mut v: Vec<(u128, State, State)> = non_winners
                .iter()
                .map(|&(_, u, s, p)| (u, s, p))
                .collect();
            v.extend(mixed_1pin_for_2pin);
            v
        } else {
            Vec::new()
        };
        // Fast initial harvest: when a first-pass sequential sweep (`budget <= 600K`) already
        // picked up a meaningful family directly from `hint_tt` (`>= 1/32` of candidate weight),
        // merge those proven shapes immediately without speculative joint-warm searches; anytime
        // re-sweeps (`800K -> 1.6M -> ...`) and cold pins run full joint warming.
        let skip_initial_warm = budget <= 600_000
            && !winners.is_empty()
            && win_weight.saturating_mul(32) >= total_cand_weight;
        if warm_if_miss && !warmed_joint && !skip_initial_warm && !non_winners.is_empty() {
            // Pick 1 heaviest shape from the top-k heaviest existing pin families in `combo.states`,
            // where `k` scales anytime with `budget`.
            let max_core_fams = 3usize.saturating_add((budget / 1_000_000) as usize);
            let mut ranked_fams: Vec<(u128, usize)> = self.lines[idx]
                .combo
                .states
                .iter()
                .enumerate()
                .filter_map(|(fi, s)| {
                    let w = count_layouts(s, self.ctx);
                    if w > 1 { Some((w, fi)) } else { None }
                })
                .collect();
            ranked_fams.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut core_reps: Vec<State> = Vec::new();
            for &(_, fi) in ranked_fams.iter().take(max_core_fams) {
                let s_fam = &self.lines[idx].combo.states[fi];
                let (f_pe, f_pw) = explicit_pins_relative_to_root(s_fam, &self.root, self.ctx);
                if let Some((_, rep_after)) = s_fam
                    .valid_shapes
                    .iter_ones()
                    .filter_map(|si| {
                        let mut one_sh = ShapeSet::EMPTY;
                        one_sh.set(si);
                        let one_st = build_state_with_explicit_pins(
                            &self.root, self.ctx, one_sh, &f_pe, &f_pw,
                        )?;
                        let w = count_layouts(&one_st, self.ctx);
                        let after = match first_lead {
                            Some(c0) => one_st.apply_move(self.ctx, c0)?,
                            None => one_st,
                        };
                        Some((w, after))
                    })
                    .max_by_key(|&(w, _)| w)
                {
                    core_reps.push(rep_after);
                }
            }
            let per_probe_b = budget.max(300_000);
            let mut spent = 0u64;
            // When Phase A already harvested a substantial compatible family directly from
            // `hint_tt`, keep initial sweeps (`<= 800K`) crisp (1× probe budget to check any
            // missed secondary regime) and open full `2..3×` probing on escalated re-sweeps and
            // cold families.
            let warm_mult = if (!winners.is_empty()
                && budget <= 800_000
                && win_weight.saturating_mul(32) >= total_cand_weight)
                || (swept_n_pins >= 2
                    && budget <= 600_000
                    && !self.lines[idx].combo.states.is_empty())
            {
                1
            } else if swept_n_pins >= 2 {
                2
            } else {
                3
            };
            let total_warm_b = per_probe_b.saturating_mul(warm_mult);
            let mut failed_len_mask = [0u16; 4];
            let mut total_fails = 0usize;
            let diversify_after = if swept_n_pins >= 1 { 1 } else { 2 };
            let mut remaining = non_winners;
            while !remaining.is_empty()
                && spent < total_warm_b
                && win_weight.saturating_mul(4) < total_cand_weight
            {
                // Sort strictly by uncovered layout weight descending so distinct high-weight
                // suit-break regimes (e.g. a symmetric `2-0` vs `0-2` break) are warmed immediately
                // instead of trying tiny corner shapes adjacent to already-harvested winners!
                remaining.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut warmed_this_pass = false;
                let mut next_remaining: Vec<(u32, u128, State, State)> = Vec::new();
                while !remaining.is_empty() {
                    if spent >= total_warm_b {
                        next_remaining.append(&mut remaining);
                        break;
                    }
                    // Persistent suit-length covering diversification (prioritizing unprobed
                    // lengths in explicitly pinned suits first): reaches every winning suit-break
                    // regime in 1-2 probes instead of re-testing failing breaks.
                    let pick_i = if total_fails < diversify_after {
                        0
                    } else {
                        remaining
                            .iter()
                            .enumerate()
                            .max_by_key(|&(_, &(_, uncov_c, ref st_c, _))| {
                                let (pin_novel, other_novel) = st_c
                                    .valid_shapes
                                    .iter_ones()
                                    .next()
                                    .map(|si| {
                                        let sh = self.ctx.shapes[si];
                                        let (mut pn, mut on) = (0u32, 0u32);
                                        for s in 0..4 {
                                            if (failed_len_mask[s] & (1u16 << sh[s])) == 0 {
                                                if (pe[s] | pw[s]) != 0 {
                                                    pn += 1;
                                                } else {
                                                    on += 1;
                                                }
                                            }
                                        }
                                        (pn, on.min(3))
                                    })
                                    .unwrap_or((0, 0));
                                let shift = (4 * pin_novel + 2 * other_novel).min(12);
                                let score = uncov_c << shift;
                                (score, uncov_c)
                            })
                            .map(|(i, _)| i)
                            .unwrap_or(0)
                    };
                    let item_r = remaining.remove(pick_i);
                    let (_, uncov_r, sh_st, probe) = item_r;
                    // Note: every entry in `remaining` already passed Phase A's 2-witness and
                    // covering-array concrete DD pre-filter (and mixed shapes were routed directly
                    // to `non_winners_copy_for_2pin`), so go straight to joint core-rep warming.
                    let mut trial = if core_reps.is_empty() {
                        base_eff.clone()
                    } else {
                        core_reps.clone()
                    };
                    trial.push(probe);
                    let trial_c = compress_states_by_pins(&root_eff, self.ctx, &trial);
                    // Pairwise Core-Rep Hint Warming: when `core_reps` has 2+ symbolic pin
                    // families, `trial_c` has 3+ states. Each 2-state `[core_reps[k], probe]`
                    // solves natively in `Solver::can_make` (full 16MB `PartitionTT` + defender
                    // equivalence collapsing):
                    // - Any `Some(false)` is a 100%-sound proof that `trial_c` is impossible.
                    // - Checking every `core_reps[k]` (hint-fast-path first for `k >= 1`) warms
                    //   `hint_tt` across all existing families so `can_make_union_following_hints`
                    //   certifies the full multi-state `trial_c` in milliseconds!
                    let warm_tx = self.solver.begin_hint_tx();
                    let mut compat_with_core0 = false;
                    let mut warm_nodes = 0u64;
                    let warm_res = if core_reps.len() >= 2 {
                        let mut pair_outcome: Option<bool> = Some(true);
                        for (ki, &crep) in core_reps.iter().take(3).enumerate() {
                            let pair2 = compress_states_by_pins(
                                &root_eff,
                                self.ctx,
                                &[crep, probe],
                            );
                            if ki >= 1
                                && can_make_union_following_hints(
                                    &pair2,
                                    self.ctx,
                                    self.target,
                                    &mut self.solver,
                                    (per_probe_b / 2).max(150_000),
                                )
                            {
                                warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                                continue;
                            }
                            let pr = can_make_union(
                                &pair2,
                                self.ctx,
                                self.target,
                                &mut self.solver,
                                per_probe_b,
                            );
                            warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                            match pr {
                                Some(true) => {
                                    if ki == 0 {
                                        compat_with_core0 = true;
                                    }
                                }
                                Some(false) => {
                                    pair_outcome = Some(false);
                                    break;
                                }
                                None => {
                                    if ki == 0 {
                                        pair_outcome = None;
                                    }
                                    break;
                                }
                            }
                        }
                        match pair_outcome {
                            Some(true) => {
                                if can_make_union_following_hints(
                                    &trial_c,
                                    self.ctx,
                                    self.target,
                                    &mut self.solver,
                                    per_probe_b,
                                ) {
                                    warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                                    Some(true)
                                } else {
                                    warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                                    let tr = can_make_union(
                                        &trial_c,
                                        self.ctx,
                                        self.target,
                                        &mut self.solver,
                                        per_probe_b,
                                    );
                                    warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                                    tr
                                }
                            }
                            other => other,
                        }
                    } else {
                        let tr = can_make_union(
                            &trial_c,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            per_probe_b,
                        );
                        warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                        tr
                    };
                    self.solver.finish_hint_tx(warm_tx, warm_res == Some(true));
                    match warm_res {
                        Some(true) => {
                            found_new_warm = true;
                            warmed_this_pass = true;
                            spent = spent.saturating_add((per_probe_b / 8).max(20_000));
                            winners.push(sh_st);
                            win_weight = win_weight.saturating_add(uncov_r);
                            // Immediately harvest ALL remaining shapes that now pass `hint_tt`!
                            let harvest_b = guided_a_b;
                            let tail = &remaining[..];
                            #[cfg(not(target_arch = "wasm32"))]
                            let harvest_par =
                                tail.len() >= 4 && parallel_phase_a::is_parallel();
                            #[cfg(target_arch = "wasm32")]
                            let harvest_par = false;
                            #[cfg(not(target_arch = "wasm32"))]
                            if harvest_par {
                                let h_fail_cap = budget.saturating_mul(4);
                                let mut h_fail_nodes = 0u64;
                                let mut hl_wins = [[0u16; 14]; 4];
                                let mut hl_fails = [[0u16; 14]; 4];
                                if let Some(wsi) = sh_st.valid_shapes.iter_ones().next() {
                                    let wsh = self.ctx.shapes[wsi];
                                    for s in 0..4 {
                                        hl_wins[s][wsh[s] as usize] = 1;
                                    }
                                }
                                let mut h_dirty = true;
                                let mut h_strict_dirty = true;
                                let mut h_strict_base = 0usize;
                                let mut h_strict_cache: Vec<bool> = Vec::new();
                                let mut active_hints: Vec<(u64, Card)> = Vec::new();
                                let mut h_wave: Vec<(u32, u128, State, State)> =
                                    Vec::with_capacity(parallel_phase_a::WAVE_SIZE);
                                let mut hc = 0usize;
                                while hc < tail.len() {
                                    if h_strict_dirty {
                                        h_strict_dirty = false;
                                        h_strict_base = hc;
                                        h_strict_cache = if tail.len() - hc >= 16 {
                                            parallel_phase_a::run_strict_hints_batch(
                                                &tail[hc..],
                                                self.ctx,
                                                self.target,
                                                &self.solver,
                                                4_096,
                                            )
                                        } else {
                                            Vec::new()
                                        };
                                    }
                                    h_wave.clear();
                                    while hc < tail.len()
                                        && h_wave.len() < parallel_phase_a::WAVE_SIZE
                                    {
                                        let hpos = hc;
                                        let rem_item = tail[hpos];
                                        hc += 1;
                                        let rsi =
                                            rem_item.2.valid_shapes.iter_ones().next().unwrap_or(0);
                                        let rsh = self.ctx.shapes[rsi];
                                        let h_strict_ok = if !h_strict_cache.is_empty() {
                                            h_strict_cache[hpos - h_strict_base]
                                        } else {
                                            crate::exact_sd::can_make_union_strict_hints_with_hull(
                                                std::slice::from_ref(&rem_item.3),
                                                rem_item.3.valid_shapes,
                                                self.ctx,
                                                self.target,
                                                &self.solver,
                                                4_096,
                                            )
                                            .0
                                        };
                                        if h_strict_ok {
                                            for s in 0..4 {
                                                hl_wins[s][rsh[s] as usize] =
                                                    hl_wins[s][rsh[s] as usize].saturating_add(1);
                                            }
                                            winners.push(rem_item.2);
                                            win_weight = win_weight.saturating_add(rem_item.1);
                                            continue;
                                        }
                                        let h_untested = (0..4).any(|s| {
                                            let l = rsh[s] as usize;
                                            hl_wins[s][l] == 0 && hl_fails[s][l] == 0
                                        });
                                        let h_cold = (0..4).any(|s| {
                                            let l = rsh[s] as usize;
                                            hl_wins[s][l] == 0 && hl_fails[s][l] >= zero_win_cap
                                        });
                                        if h_fail_nodes >= h_fail_cap || (h_cold && !h_untested) {
                                            next_remaining.push(rem_item);
                                            continue;
                                        }
                                        h_wave.push(rem_item);
                                    }
                                    if h_wave.is_empty() {
                                        break;
                                    }
                                    if h_dirty {
                                        active_hints = self.solver.active_hint_entries();
                                        h_dirty = false;
                                    }
                                    let h_res = parallel_phase_a::run_hint_harvest(
                                        &h_wave,
                                        self.ctx,
                                        self.target,
                                        harvest_b,
                                        &active_hints,
                                    );
                                    for (&rem_item, res_i) in h_wave.iter().zip(h_res) {
                                        let rsi =
                                            rem_item.2.valid_shapes.iter_ones().next().unwrap_or(0);
                                        let rsh = self.ctx.shapes[rsi];
                                        match res_i {
                                            Ok(writes) => {
                                                if !writes.is_empty() {
                                                    self.solver.replay_hint_writes(&writes);
                                                    h_dirty = true;
                                                    h_strict_dirty = true;
                                                }
                                                for s in 0..4 {
                                                    hl_wins[s][rsh[s] as usize] =
                                                        hl_wins[s][rsh[s] as usize]
                                                            .saturating_add(1);
                                                }
                                                winners.push(rem_item.2);
                                                win_weight = win_weight.saturating_add(rem_item.1);
                                            }
                                            Err(h_used) => {
                                                h_fail_nodes = h_fail_nodes.saturating_add(h_used);
                                                for s in 0..4 {
                                                    let other_cold = (0..4).any(|s2| {
                                                        s2 != s && {
                                                            let l2 = rsh[s2] as usize;
                                                            hl_wins[s2][l2] == 0
                                                                && hl_fails[s2][l2] >= zero_win_cap
                                                        }
                                                    });
                                                    if !other_cold {
                                                        let l = rsh[s] as usize;
                                                        hl_fails[s][l] =
                                                            hl_fails[s][l].saturating_add(1);
                                                    }
                                                }
                                                next_remaining.push(rem_item);
                                            }
                                        }
                                    }
                                }
                            }
                            if !harvest_par {
                                let mut h_fail_nodes = 0u64;
                                let mut hl_wins = [[0u16; 14]; 4];
                                let mut hl_fails = [[0u16; 14]; 4];
                                if let Some(wsi) = sh_st.valid_shapes.iter_ones().next() {
                                    let wsh = self.ctx.shapes[wsi];
                                    for s in 0..4 {
                                        hl_wins[s][wsh[s] as usize] = 1;
                                    }
                                }
                                for &rem_item in tail {
                                    let rsi = rem_item.2.valid_shapes.iter_ones().next().unwrap_or(0);
                                    let rsh = self.ctx.shapes[rsi];
                                    if crate::exact_sd::can_make_union_strict_hints_with_hull(
                                        std::slice::from_ref(&rem_item.3),
                                        rem_item.3.valid_shapes,
                                        self.ctx,
                                        self.target,
                                        &self.solver,
                                        4_096,
                                    )
                                    .0
                                    {
                                        for s in 0..4 {
                                            hl_wins[s][rsh[s] as usize] =
                                                hl_wins[s][rsh[s] as usize].saturating_add(1);
                                        }
                                        winners.push(rem_item.2);
                                        win_weight = win_weight.saturating_add(rem_item.1);
                                        continue;
                                    }
                                    let h_untested = (0..4).any(|s| {
                                        let l = rsh[s] as usize;
                                        hl_wins[s][l] == 0 && hl_fails[s][l] == 0
                                    });
                                    let h_cold = (0..4).any(|s| {
                                        let l = rsh[s] as usize;
                                        hl_wins[s][l] == 0 && hl_fails[s][l] >= zero_win_cap
                                    });
                                    if h_fail_nodes >= phase_a_fail_cap || (h_cold && !h_untested) {
                                        next_remaining.push(rem_item);
                                        continue;
                                    }
                                    let h_tx = self.solver.begin_hint_tx();
                                    self.solver.reset_search_limits(Some(harvest_b));
                                    let h_ok = self.solver.can_make_following_hints(
                                        &rem_item.3,
                                        self.ctx,
                                        self.target,
                                    );
                                    let h_used = self.solver.nodes();
                                    self.solver.finish_hint_tx(h_tx, h_ok);
                                    if h_ok {
                                        for s in 0..4 {
                                            hl_wins[s][rsh[s] as usize] =
                                                hl_wins[s][rsh[s] as usize].saturating_add(1);
                                        }
                                        winners.push(rem_item.2);
                                        win_weight = win_weight.saturating_add(rem_item.1);
                                    } else {
                                        h_fail_nodes = h_fail_nodes.saturating_add(h_used);
                                        for s in 0..4 {
                                            let other_cold = (0..4).any(|s2| {
                                                s2 != s && {
                                                    let l2 = rsh[s2] as usize;
                                                    hl_wins[s2][l2] == 0
                                                        && hl_fails[s2][l2] >= zero_win_cap
                                                }
                                            });
                                            if !other_cold {
                                                let l = rsh[s] as usize;
                                                hl_fails[s][l] = hl_fails[s][l].saturating_add(1);
                                            }
                                        }
                                        next_remaining.push(rem_item);
                                    }
                                }
                            }
                            break;
                        }
                        Some(false) => {
                            total_fails += 1;
                            if let Some(si) = sh_st.valid_shapes.iter_ones().next() {
                                let sh = self.ctx.shapes[si];
                                for s in 0..4 {
                                    failed_len_mask[s] |= 1u16 << sh[s];
                                }
                            }
                            // Charge actual search work (floored at `1/4` for >=2-pin, `1/8` for
                            // <=1-pin): instant refutations still allow exploring every break, while
                            // expensive multi-hundred-K rejections respect `total_warm_b` on mobile.
                            let rej_div = if swept_n_pins >= 2 { 4 } else { 8 };
                            let min_charge = (per_probe_b / rej_div).max(20_000);
                            let charge = warm_nodes.clamp(min_charge, per_probe_b);
                            spent = spent.saturating_add(charge);
                            if compat_with_core0 && uncov_r > core0_upgrade_w {
                                core0_upgrade_seed = Some(sh_st);
                                core0_upgrade_w = uncov_r;
                            }
                            if allow_spawn && compat_with_core0 && uncov_r > incompat_seed_w {
                                incompat_seed = Some(sh_st);
                                incompat_seed_w = uncov_r;
                            } else if allow_spawn
                                && incompat_seed.is_none()
                                && uncov_r > win_weight
                            {
                                let seed_tx = self.solver.begin_hint_tx();
                                self.solver.reset_search_limits(Some(per_probe_b));
                                let (ok, _) = self.solver.can_make(&probe, self.ctx, self.target);
                                spent = spent.saturating_add(self.solver.nodes() / 2);
                                let solo_ok = !self.solver.aborted() && ok;
                                // Never leak an incompatible seed's strategy into `lines[idx]`!
                                self.solver.finish_hint_tx(seed_tx, false);
                                if solo_ok {
                                    incompat_seed = Some(sh_st);
                                    incompat_seed_w = uncov_r;
                                }
                            }
                        }
                        None => {
                            total_fails += 1;
                            if let Some(si) = sh_st.valid_shapes.iter_ones().next() {
                                let sh = self.ctx.shapes[si];
                                for s in 0..4 {
                                    failed_len_mask[s] |= 1u16 << sh[s];
                                }
                            }
                            if compat_with_core0
                                && swept_n_pins <= 1
                                && budget >= 600_000
                                && uncov_r > core0_upgrade_w
                            {
                                core0_upgrade_seed = Some(sh_st);
                                core0_upgrade_w = uncov_r;
                            }
                            spent = spent.saturating_add(per_probe_b);
                        }
                    }
                }
                if !warmed_this_pass {
                    break;
                }
                remaining = next_remaining;
            }
        }
        // Record `budget` (not `u64::MAX`) so higher anytime budgets can still re-sweep `(pe, pw)`
        // if uncovered shapes remain!
        if warm_if_miss || warmed_joint {
            self.lines[idx]
                .swept_pins
                .entry((pe, pw))
                .and_modify(|b| *b = (*b).max(budget))
                .or_insert(budget);
        }
        if winners.is_empty() {
            if self.try_sweep_sliver_upgrade(
                idx,
                pe,
                pw,
                swept_n_pins,
                first_lead,
                &root_eff,
                core0_upgrade_seed,
                0,
                core0_upgrade_w,
                budget,
            ) {
                return;
            }
            if let Some(seed_st) = incompat_seed {
                self.offer_incompatible_seed(idx, seed_st, leads_for_root_lead(first_lead));
            }
            return;
        }

        // Phase B: exact joint verification with `combo`, binary-splitting on conflict,
        // bounded by an anytime exact-node budget `12 * budget`.
        // Decomposable O(|chunk|) fast path + persistent cross-call `UnionCache` + batched
        // disjoint combo insertion.
        let mut newly_merged: Vec<State> = Vec::new();
        let mut rejected_winners: Vec<State> = Vec::new();
        let phase_b_total = if warm_if_miss {
            budget.saturating_mul(8)
        } else {
            budget.saturating_mul(2)
        };
        let mut phase_b_spent = 0u64;
        // Exact monotonic shape hull `all_hull = shapes(base_eff) ∪ shapes(winners)`: strictly
        // contains `base_eff ∪ chunk` for every chunk in Phase B while excluding irrelevant
        // show-out shapes absent from both `base_eff` and `winners`!
        let mut all_hull = ShapeSet::EMPTY;
        for s in &base_eff {
            all_hull = all_hull.or(s.valid_shapes);
        }
        for s in &winners {
            all_hull = all_hull.or(s.valid_shapes);
        }
        // Order `winners` heaviest-first so monotone hint extensions lock mainstream shapes'
        // continuations before tiny void slivers, and high-weight shapes verify first under budget.
        if winners.len() > 1 {
            winners.sort_by_cached_key(|s| std::cmp::Reverse(count_layouts(s, self.ctx)));
        }
        let mut base_locked = LockedHintSet::new();
        let mut base_strict_ok = false;
        let mut base_strict_dirty = !base_eff.is_empty();
        let mut used_prewarm_overlay = false;
        let mut saved_warm_writes: Vec<crate::solver::HintWrite> = Vec::new();
        let fill_cap = (budget / 3).max(120_000);
        let all_winners = winners.clone();
        let mut base_c_cached = compress_states_by_pins(&root_eff, self.ctx, &base_eff);
        compress_union_states(&mut base_c_cached);
        let mut base_c_dirty = false;
        let mut tried_lead_rewrite = false;
        let mut rewrites_left = 4usize.saturating_add((budget / 500_000) as usize);
        let pb_sl_fail_cap = 2u16.saturating_add((budget / 800_000).min(1_000) as u16);
        let mut pb_sl_wins = [[0u16; 14]; 4];
        let mut pb_sl_fails = [[0u16; 14]; 4];
        let mut pb_any_merge = false;
        // Fast whole-batch joint hint check (~1-15ms): when every candidate in `winners` already
        // shares a single hint-guided strategy with `base_c_cached`, certify the entire union in
        // one shot without locking/repairing all defender falsecard permutations of `base_c_cached`.
        let mut stack: Vec<Vec<State>> = Vec::new();
        {
            let all_eff: Vec<State> = winners
                .iter()
                .filter_map(|s| match first_lead {
                    Some(c0) => s.apply_move(self.ctx, c0),
                    None => Some(*s),
                })
                .collect();
            let mut whole_ok = false;
            if all_eff.len() == winners.len() {
                let mut all_c = compress_states_by_pins(&root_eff, self.ctx, &all_eff);
                let mut trial_all = Vec::with_capacity(base_c_cached.len() + all_c.len());
                trial_all.extend_from_slice(&base_c_cached);
                trial_all.append(&mut all_c);
                compress_union_states(&mut trial_all);
                let whole_b = (budget / 2).max(150_000);
                let (s_ok, s_nodes) = crate::exact_sd::can_make_union_strict_hints_with_hull(
                    &trial_all,
                    all_hull,
                    self.ctx,
                    self.target,
                    &self.solver,
                    whole_b,
                );
                if s_ok {
                    phase_b_spent = phase_b_spent.saturating_add(s_nodes.max(1));
                    whole_ok = true;
                } else {
                    let tx = self.solver.begin_hint_tx();
                    let (h_ok, h_nodes) = can_make_union_following_hints_no_strict(
                        &trial_all,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        whole_b,
                    );
                    self.solver.finish_hint_tx(tx, h_ok);
                    phase_b_spent = phase_b_spent.saturating_add(h_nodes.max(1));
                    whole_ok = h_ok;
                }
            }
            if whole_ok {
                for st in winners {
                    let mut pieces = subtract_combo_from_state(
                        &self.root,
                        self.ctx,
                        &st,
                        &self.lines[idx].combo,
                    );
                    for prev in &newly_merged {
                        let mut next = Vec::new();
                        for p in pieces {
                            next.extend(subtract_state_from_region(
                                &self.root, self.ctx, &p, prev,
                            ));
                        }
                        pieces = next;
                        if pieces.is_empty() {
                            break;
                        }
                    }
                    for piece in pieces {
                        if count_layouts(&piece, self.ctx) > 0 {
                            newly_merged.push(piece);
                        }
                    }
                }
            } else {
                // Note: `stack` pops from the back, so push `[mid..]` first and `[..mid]` last so
                // the heaviest half is ALWAYS verified and merged first!
                stack.push(winners);
            }
        }
        while let Some(chunk) = stack.pop() {
            if phase_b_spent >= phase_b_total {
                break;
            }
            if base_c_dirty && (!base_strict_ok || base_strict_dirty) {
                base_c_dirty = false;
                base_c_cached = compress_states_by_pins(&root_eff, self.ctx, &base_eff);
                compress_union_states(&mut base_c_cached);
            }
            if base_strict_dirty {
                base_strict_dirty = false;
                base_locked = LockedHintSet::new();
                // Cap `base_b` to `budget` on sequential runs (`<= 800K`) so falsecard fanout on
                // multi-state bases falls back quickly to `can_make_union_following_hints_no_strict`
                // instead of burning 2× budget before binary splitting.
                let base_mult = if budget <= 800_000 { 1 } else { 2 };
                let base_b = budget
                    .saturating_mul(base_mult)
                    .min(phase_b_total.saturating_sub(phase_b_spent))
                    .max(120_000);
                let init_repairs = if found_new_warm && newly_merged.is_empty() { 2 } else { 4 };
                let (mut b_ok, b_nodes) = extend_strict_hints_with_hull(
                    &base_c_cached,
                    all_hull,
                    &mut base_locked,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    base_b,
                    fill_cap,
                    init_repairs,
                );
                phase_b_spent = phase_b_spent.saturating_add(b_nodes.max(1));
                // If a 3-rep Phase A warm probe (or unverified single-shape Phase A write)
                // overwrote an endgame move needed by another state in `base_c`, reload
                // `lines[idx]`'s pre-warm certified overlay, lock `base_c` in O(|base_c|), and
                // replay all newly warmed post-show-out hints strictly into unlocked empty slots!
                // Skip the duplicate prewarm reload if `b_nodes >= base_b` (falsecard budget
                // exhaustion rather than a stale hint collision — fall back directly to whole-union
                // `can_make_union_following_hints_no_strict`).
                if !b_ok
                    && b_nodes < base_b
                    && !self.lines[idx].hint_overlay.is_empty()
                    && newly_merged.is_empty()
                    && phase_b_spent < phase_b_total
                {
                    let warm_writes = self.solver.drain_hint_writes();
                    self.solver.apply_hint_overlay(&self.lines[idx].hint_overlay);
                    base_locked = LockedHintSet::new();
                    let base_b2 = budget
                        .saturating_mul(2)
                        .min(phase_b_total.saturating_sub(phase_b_spent))
                        .max(120_000);
                    let (b_ok2, b_nodes2) = extend_strict_hints_with_hull(
                        &base_c_cached,
                        all_hull,
                        &mut base_locked,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        base_b2,
                        fill_cap,
                        2,
                    );
                    phase_b_spent = phase_b_spent.saturating_add(b_nodes2.max(1));
                    if b_ok2 {
                        self.solver
                            .replay_unlocked_empty_hints(&warm_writes, base_locked.keys());
                        saved_warm_writes = warm_writes;
                        used_prewarm_overlay = true;
                        b_ok = true;
                    } else {
                        self.solver.replay_hint_overwrites(&warm_writes);
                    }
                }
                base_strict_ok = b_ok;
            }
            let chunk_eff: Vec<State> = chunk
                .iter()
                .filter_map(|s| match first_lead {
                    Some(c0) => s.apply_move(self.ctx, c0),
                    None => Some(*s),
                })
                .collect();
            if chunk_eff.len() != chunk.len() {
                if chunk.len() > 1 {
                    let mid = chunk.len() / 2;
                    stack.push(chunk[mid..].to_vec());
                    stack.push(chunk[..mid].to_vec());
                }
                continue;
            }
            let call_b = budget
                .min(phase_b_total.saturating_sub(phase_b_spent))
                .max(1);
            let mut ok = false;
            if base_strict_ok {
                let mut chunk_c = compress_states_by_pins(&root_eff, self.ctx, &chunk_eff);
                compress_union_states(&mut chunk_c);
                // First try zero-fill O(|chunk|) check (~1ms) on the whole chunk; enable monotone
                // unlocked-slot hint filling only on singleton leaves (heaviest-first!) so a single
                // unhinted or conflicting shape never triggers repeated multi-shape fill searches!
                let singleton_sh = if chunk.len() == 1 {
                    chunk[0]
                        .valid_shapes
                        .iter_ones()
                        .next()
                        .map(|si| self.ctx.shapes[si])
                } else {
                    None
                };
                let pb_cold = singleton_sh.is_some_and(|sh| {
                    let any_cold = (0..4).any(|s| {
                        let l = sh[s] as usize;
                        pb_sl_wins[s][l] == 0 && pb_sl_fails[s][l] >= pb_sl_fail_cap
                    });
                    let any_new = !pb_any_merge
                        && (0..4).any(|s| {
                            let l = sh[s] as usize;
                            pb_sl_wins[s][l] == 0 && pb_sl_fails[s][l] == 0
                        });
                    any_cold && !any_new
                });
                let allow_fill = chunk.len() == 1 && !pb_cold;
                let chunk_fill = if allow_fill { fill_cap } else { 0 };
                let chunk_repairs = if allow_fill { 2 } else { 0 };
                let (c_ok, c_nodes) = extend_strict_hints_with_hull(
                    &chunk_c,
                    all_hull,
                    &mut base_locked,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    call_b,
                    chunk_fill,
                    chunk_repairs,
                );
                phase_b_spent = phase_b_spent.saturating_add(c_nodes.max(1));
                if c_ok {
                    ok = true;
                    pb_any_merge = true;
                    for cst in &chunk {
                        for csi in cst.valid_shapes.iter_ones() {
                            let csh = self.ctx.shapes[csi];
                            for s in 0..4 {
                                pb_sl_wins[s][csh[s] as usize] =
                                    pb_sl_wins[s][csh[s] as usize].saturating_add(1);
                            }
                        }
                    }
                } else if let (true, Some(sh)) = (allow_fill, singleton_sh) {
                    let mut cs = [false; 4];
                    for s in 0..4 {
                        let l = sh[s] as usize;
                        cs[s] = pb_sl_wins[s][l] == 0 && pb_sl_fails[s][l] >= pb_sl_fail_cap;
                    }
                    for s in 0..4 {
                        if !(0..4).any(|s2| s2 != s && cs[s2]) {
                            let l = sh[s] as usize;
                            pb_sl_fails[s][l] = pb_sl_fails[s][l].saturating_add(1);
                        }
                    }
                }
            }
            // When `base_strict_ok` holds:
            // - For multi-shape chunks (`len > 1`), binary-split directly in O(|chunk|).
            // - For singleton leaves (`len == 1`), `extend_strict_hints_with_hull` ALREADY proved
            //   no unlocked-slot extension of `base`'s hints succeeds, so `following_hints` on the
            //   full `|base ∪ {s}|` union is 100% redundant! Only run full strategy-rewriting
            //   `can_make_union` on singletons when `warm_if_miss` and either `base` is still small
            //   or the singleton itself carries major weight (`>= 1/64` of the deal, escalating
            //   smoothly with `budget` so tiny corners still merge at high anytime budgets).
        // When `base_strict_ok` holds and `chunk.len() > 2`, sweep all strictly-compatible shapes
        // in one O(|chunk|) zero-fill linear pass (~1ms total) instead of O(k log n) binary-split
        // re-traversals, pushing only the non-trivial minority back as singletons!
            if !ok && base_strict_ok && chunk.len() > 2 && phase_b_spent < phase_b_total {
                let mut strict_pass: Vec<(State, State)> = Vec::new();
                let mut strict_miss: Vec<State> = Vec::new();
                #[cfg(not(target_arch = "wasm32"))]
                let use_pb_par = chunk.len() >= 8
                    && parallel_phase_a::is_parallel()
                    && phase_b_total.saturating_sub(phase_b_spent) >= budget;
                #[cfg(not(target_arch = "wasm32"))]
                if use_pb_par {
                    let results = parallel_phase_a::run_phase_b_strict_batch(
                        &chunk_eff,
                        all_hull,
                        self.ctx,
                        self.target,
                        &self.solver,
                        budget.max(1),
                    );
                    for ((&st, &st_eff), (s_ok, s_nodes, locks)) in
                        chunk.iter().zip(chunk_eff.iter()).zip(results)
                    {
                        if s_ok && phase_b_spent < phase_b_total {
                            phase_b_spent = phase_b_spent.saturating_add(s_nodes.max(1));
                            for k in locks {
                                base_locked.insert(k);
                            }
                            strict_pass.push((st, st_eff));
                        } else {
                            if phase_b_spent < phase_b_total {
                                phase_b_spent = phase_b_spent.saturating_add(s_nodes.max(1));
                            }
                            strict_miss.push(st);
                        }
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                let run_pb_serial = !use_pb_par;
                #[cfg(target_arch = "wasm32")]
                let run_pb_serial = true;
                if run_pb_serial {
                    for (&st, &st_eff) in chunk.iter().zip(chunk_eff.iter()) {
                        let rem_sb = budget
                            .min(phase_b_total.saturating_sub(phase_b_spent))
                            .max(1);
                        let (s_ok, s_nodes) = extend_strict_hints_with_hull(
                            std::slice::from_ref(&st_eff),
                            all_hull,
                            &mut base_locked,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            rem_sb,
                            0,
                            0,
                        );
                        phase_b_spent = phase_b_spent.saturating_add(s_nodes.max(1));
                        if s_ok {
                            strict_pass.push((st, st_eff));
                        } else {
                            strict_miss.push(st);
                        }
                    }
                }
                for (st, st_eff) in strict_pass {
                    pb_any_merge = true;
                    if let Some(csi) = st.valid_shapes.iter_ones().next() {
                        let csh = self.ctx.shapes[csi];
                        for s in 0..4 {
                            pb_sl_wins[s][csh[s] as usize] =
                                pb_sl_wins[s][csh[s] as usize].saturating_add(1);
                        }
                    }
                    base_eff.push(st_eff);
                    base_c_dirty = true;
                    let mut pieces = subtract_combo_from_state(
                        &self.root,
                        self.ctx,
                        &st,
                        &self.lines[idx].combo,
                    );
                    for prev in &newly_merged {
                        let mut next = Vec::new();
                        for p in pieces {
                            next.extend(subtract_state_from_region(&self.root, self.ctx, &p, prev));
                        }
                        pieces = next;
                        if pieces.is_empty() {
                            break;
                        }
                    }
                    for piece in pieces {
                        if count_layouts(&piece, self.ctx) > 0 {
                            newly_merged.push(piece);
                        }
                    }
                }
                // Push misses in reverse so heaviest singleton pops first!
                for st in strict_miss.into_iter().rev() {
                    stack.push(vec![st]);
                }
                continue;
            }
            if !ok && !base_strict_ok && phase_b_spent < phase_b_total {
                let mut chunk_c = compress_states_by_pins(&root_eff, self.ctx, &chunk_eff);
                let mut trial_c = Vec::with_capacity(base_c_cached.len() + chunk_c.len());
                trial_c.extend_from_slice(&base_c_cached);
                trial_c.append(&mut chunk_c);
                compress_union_states(&mut trial_c);
                let call_b2 = (budget / 2)
                    .max(150_000)
                    .min(phase_b_total.saturating_sub(phase_b_spent))
                    .max(1);
                let (hint_ok, hint_nodes) = can_make_union_following_hints_no_strict(
                    &trial_c,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    call_b2,
                );
                phase_b_spent = phase_b_spent.saturating_add(hint_nodes.max(1));
                if hint_ok {
                    ok = true;
                    base_strict_dirty = !stack.is_empty();
                    base_strict_ok = false;
                }
            }
            if !ok
                && warm_if_miss
                && chunk.len() == 1
                && phase_b_spent < phase_b_total
            {
                let leaf_scale = 64u128.saturating_mul((budget / 400_000).max(1) as u128);
                let chunk_heavy = count_layouts(&chunk[0], self.ctx).saturating_mul(leaf_scale)
                    >= self.total_layouts;
                let worth_rewrite = rewrites_left > 0
                    && ((newly_merged.is_empty() && base_c_cached.len() <= 3)
                        || (!base_strict_ok && newly_merged.is_empty() && !tried_lead_rewrite)
                        || (chunk_heavy && (newly_merged.is_empty() || budget >= 800_000)));
                if worth_rewrite {
                    if base_c_dirty {
                        base_c_dirty = false;
                        base_c_cached = compress_states_by_pins(&root_eff, self.ctx, &base_eff);
                        compress_union_states(&mut base_c_cached);
                    }
                    rewrites_left -= 1;
                    tried_lead_rewrite = true;
                    let rem_b = (budget / 2)
                        .min(phase_b_total.saturating_sub(phase_b_spent))
                        .max(1);
                    // Fast 2-state native incompatibility pre-check when `base` has 3+ families:
                    // avoids a full multi-state union search when `chunk_eff[0]` already conflicts
                    // with `base`'s primary state alone!
                    let pair_incompat = base_c_cached.len() >= 3 && {
                        let pair_tx = self.solver.begin_hint_tx();
                        let pair2 = compress_states_by_pins(
                            &root_eff,
                            self.ctx,
                            &[base_c_cached[0], chunk_eff[0]],
                        );
                        let pres = can_make_union(
                            &pair2,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            rem_b,
                        );
                        self.solver.finish_hint_tx(pair_tx, false);
                        pres == Some(false)
                    };
                    if pair_incompat {
                        phase_b_spent = phase_b_spent.saturating_add(10_000);
                    } else {
                        let mut chunk_c = compress_states_by_pins(&root_eff, self.ctx, &chunk_eff);
                        let mut trial_c = Vec::with_capacity(base_c_cached.len() + chunk_c.len());
                        trial_c.extend_from_slice(&base_c_cached);
                        trial_c.append(&mut chunk_c);
                        compress_union_states(&mut trial_c);
                        let res = can_make_union(
                            &trial_c,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            rem_b,
                        );
                        phase_b_spent = phase_b_spent.saturating_add(if res == Some(true) {
                            (rem_b / 4).max(10_000)
                        } else if res == Some(false) {
                            (rem_b / 6).max(10_000)
                        } else {
                            rem_b
                        });
                        if res == Some(true) {
                            ok = true;
                            base_strict_dirty = !stack.is_empty();
                            base_strict_ok = false;
                        }
                    }
                }
            }
            if ok {
                base_eff.extend_from_slice(&chunk_eff);
                base_c_dirty = true;
                for st in chunk {
                    let mut pieces =
                        subtract_combo_from_state(&self.root, self.ctx, &st, &self.lines[idx].combo);
                    for prev in &newly_merged {
                        let mut next = Vec::new();
                        for p in pieces {
                            next.extend(subtract_state_from_region(&self.root, self.ctx, &p, prev));
                        }
                        pieces = next;
                        if pieces.is_empty() {
                            break;
                        }
                    }
                    for piece in pieces {
                        if count_layouts(&piece, self.ctx) > 0 {
                            newly_merged.push(piece);
                        }
                    }
                }
            } else if chunk.len() > 1 {
                let mid = chunk.len() / 2;
                stack.push(chunk[mid..].to_vec());
                stack.push(chunk[..mid].to_vec());
            } else if allow_spawn || swept_n_pins <= 2 {
                rejected_winners.extend(chunk);
            }
            // If pre-warm locked hints couldn't absorb the new pin family because merging it
            // genuinely upgrades an early shared declarer move (rather than just extending
            // unlocked post-show-out branches), restore the warmed strategy overwrites and run a
            // strategy-upgrading joint `can_make_union_following_hints` pass!
            if stack.is_empty()
                && used_prewarm_overlay
                && !saved_warm_writes.is_empty()
                && phase_b_spent < phase_b_total
            {
                let cur_mrg_w: u128 = newly_merged.iter().map(|s| count_layouts(s, self.ctx)).sum();
                if cur_mrg_w.saturating_mul(4) < win_weight.saturating_mul(3) {
                    used_prewarm_overlay = false;
                    base_strict_ok = false;
                    base_strict_dirty = false;
                    self.solver
                        .replay_hint_overwrites(&std::mem::take(&mut saved_warm_writes));
                    let rem_winners: Vec<State> = all_winners
                        .iter()
                        .copied()
                        .filter(|ws| {
                            !newly_merged
                                .iter()
                                .any(|ms| ms.valid_shapes == ws.valid_shapes)
                        })
                        .collect();
                    if !rem_winners.is_empty() {
                        rejected_winners.clear();
                        stack.push(rem_winners);
                    }
                }
            }
        }
        if !newly_merged.is_empty() {
            insert_merged_states_into_combo(
                &self.root,
                self.ctx,
                self.total_layouts,
                &mut self.lines[idx].combo,
                &newly_merged,
            );
        }
        let mut merged_w = 0u128;
        let mut max_merged_shape_w = 0u128;
        for s in &newly_merged {
            let sw = count_layouts(s, self.ctx);
            merged_w = merged_w.saturating_add(sw);
            if sw > max_merged_shape_w {
                max_merged_shape_w = sw;
            }
        }
        let rejected_w: u128 = rejected_winners.iter().map(|s| count_layouts(s, self.ctx)).sum();
        let eff_rejected_w = if allow_spawn {
            rejected_w
        } else {
            win_weight.saturating_sub(merged_w).max(rejected_w)
        };
        if !newly_merged.is_empty() {
            self.solver.drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
            let sub_compressed = compress_states_by_pins(&self.root, self.ctx, &newly_merged);
            for st in &sub_compressed {
                self.lines[idx].subtract_from_pending(&self.root, self.ctx, st);
            }
        }
        let rej_substantial =
            allow_spawn || eff_rejected_w.saturating_mul(8) >= self.lines[idx].lb();
        let upgrade_cand = if newly_merged.is_empty() {
            core0_upgrade_seed.or_else(|| {
                if found_new_warm && rej_substantial {
                    rejected_winners
                        .iter()
                        .copied()
                        .max_by_key(|s| count_layouts(s, self.ctx))
                } else {
                    None
                }
            })
        } else if swept_n_pins <= 1
            && (budget >= 800_000
                || (found_new_warm
                    && rej_substantial
                    && eff_rejected_w > merged_w.saturating_mul(8)))
        {
            core0_upgrade_seed.or_else(|| {
                if found_new_warm
                    && rej_substantial
                    && eff_rejected_w > merged_w.saturating_mul(8)
                {
                    rejected_winners
                        .iter()
                        .copied()
                        .max_by_key(|s| count_layouts(s, self.ctx))
                } else {
                    None
                }
            })
        } else {
            None
        };
        if self.try_sweep_sliver_upgrade(
            idx,
            pe,
            pw,
            swept_n_pins,
            first_lead,
            &root_eff,
            upgrade_cand,
            merged_w,
            eff_rejected_w,
            budget,
        ) {
            return;
        }
        let spawn_seed = if !allow_spawn {
            None
        } else if newly_merged.is_empty() {
            incompat_seed.or_else(|| {
                if found_new_warm {
                    rejected_winners
                        .into_iter()
                        .max_by_key(|s| count_layouts(s, self.ctx))
                } else {
                    None
                }
            })
        } else if incompat_seed.is_some()
            && (incompat_seed_w > merged_w.saturating_mul(2)
                || (incompat_seed_w > max_merged_shape_w.saturating_mul(2)
                    && incompat_seed_w.saturating_mul(2) >= merged_w))
        {
            // Even when minor/secondary shapes of this pin family merged, a single incompatible
            // shape `incompat_seed` is strictly > 2× heavier than every individual merged shape
            // (and >= half of all merged shapes combined) — branch cleanly onto the higher-weight
            // strategy (e.g. a double finesse vs dropping split doubleton honors)!
            incompat_seed
        } else if found_new_warm && rejected_w > merged_w {
            // Even if a minor shape merged, a larger proven-winnable shape in this pin family
            // was rejected by Phase B (incompatible with `base_eff`) — spawn a challenger!
            rejected_winners
                .into_iter()
                .max_by_key(|s| count_layouts(s, self.ctx))
        } else {
            None
        };
        if let Some(seed_st) = spawn_seed {
            self.offer_incompatible_seed(idx, seed_st, leads_for_root_lead(first_lead));
        }
        // Skip synchronous 2-pin fanout on opportunistic hint-only (`!warm_if_miss`) calls and on
        // freshly spawned pinned conflict branches (unpinned conflict branches still enqueue their
        // lightweight ~1ms causal 1-pin fallback queue with zero synchronous sub-sweeps).
        let in_fresh_conflict_spawn = !allow_spawn
            && swept_n_pins >= 1
            && self.lines[idx].steps_taken == 0
            && !self.lines[idx].forbidden.is_empty();
        if !warm_if_miss || in_fresh_conflict_spawn {
            return;
        }
        // On a fresh root 1-pin line (before any 2-pins enter `combo`), warm the symmetric E<->W
        // 1-pin mirror `(pw, pe)` immediately so both primary 1-pins join without interference
        // from one-sided 2-pin hints (subsequent 1-pins mirror via `sweep_causal_split_pins` or
        // `try_resweep_line_active_pin`, avoiding duplicate back-to-back Phase A scans).
        if swept_n_pins == 1
            && merged_w > 0
            && self.lines[idx].steps_taken == 0
            && self.lines[idx].forbidden.is_empty()
            && self.lines[idx].combo.states.len() == 1
            && merged_w.saturating_mul(32) >= self.lines[idx].lb().max(1)
            && !self.lines[idx].swept_pins.contains_key(&(pw, pe))
        {
            self.sweep_pin_with_hints(idx, pw, pe, budget, false, false, true);
        }
        // If this 1-pin sweep had uncovered `non_winners` (even when Phase A was already warm!),
        // check diverse heaviest mixed shapes (anytime count scaling with `budget`, diversifying
        // across the pinned suit's length so e.g. both 4-2 and 3-3 breaks expose their 2-pin
        // refinements like `♣Q(W) ∧ ♣J(W)`!) using ALL winning witnesses.
        // Boolean 2-variable partition completion: whenever a 2-pin cell `(pe, pw)` meaningfully
        // expands `lines[idx]` (`>= pre_lb / 32`), enqueue its remaining 3 truth-table cells over
        // the same 2 cards (E<->W mirror plus same-side/split assignments) for priority promotion.
        let pre_merge_lb = self.lines[idx].lb().saturating_sub(merged_w);
        if swept_n_pins == 2 && merged_w > 0 && merged_w.saturating_mul(32) >= pre_merge_lb.max(1) {
            let mut bits: [(usize, u16); 2] = [(0, 0); 2];
            let mut bi = 0usize;
            for s in 0..4 {
                let mut m = pe[s] | pw[s];
                while m != 0 && bi < 2 {
                    let b = 1u16 << (m.trailing_zeros() as u8);
                    m ^= b;
                    bits[bi] = (s, b);
                    bi += 1;
                }
            }
            if bi == 2 {
                let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
                for mask in 0..4u8 {
                    let mut ce = [0u16; 4];
                    let mut cw = [0u16; 4];
                    for k in 0..2 {
                        let (sk, bk) = bits[k];
                        if (mask & (1 << k)) != 0 {
                            ce[sk] |= bk;
                        } else {
                            cw[sk] |= bk;
                        }
                    }
                    if (ce, cw) != (pe, pw) && !self.lines[idx].swept_pins.contains_key(&(ce, cw)) {
                        let w2 = build_state_with_explicit_pins(
                            &self.root,
                            self.ctx,
                            live_shapes,
                            &ce,
                            &cw,
                        )
                        .map_or(0, |st2| {
                            uncovered_weight_vs_combo(
                                &self.root,
                                self.ctx,
                                &st2,
                                &self.lines[idx].combo,
                            )
                        });
                        if w2 > 0 {
                            let e = self.lines[idx].queued_2pins.entry((ce, cw)).or_insert(0);
                            *e = (*e).max(w2);
                        }
                    }
                }
            }
        }
        // Whenever a 1-pin merges substantial new weight (`>= pre_lb / 64`), bump its recorded
        // `swept_pins` version slightly above any stale cross-suit conjunction `A ∧ B` that was
        // swept before this 1-pin unlocked its core continuation, triggering a fast re-harvest.
        if swept_n_pins == 1 && merged_w > 0 && merged_w.saturating_mul(64) >= pre_merge_lb.max(1) {
            self.bump_parent_1pin_for_conjunctions(idx, pe, pw, budget);
        }
        let is_root_1pin_spawn = self.lines[idx].steps_taken == 0
            && self.lines[idx].forbidden.is_empty()
            && !self.lines[idx].swept_pins.contains_key(&([0; 4], [0; 4]));
        // Only run 2-pin causal refinement discovery when the parent 1-pin merged meaningfully;
        // on initial (`<= 600K`) non-root sweeps, defer 2-pin DD probing to escalated re-sweeps so
        // primary 1-pins complete swiftly across all opening leads.
        let is_unpinned_initial_sweep =
            swept_n_pins == 0 && self.lines[idx].combo.states.len() == 1;
        let max_2pins = 4usize.saturating_add((budget / 500_000) as usize);
        let run_2pin_dd = is_root_1pin_spawn || is_unpinned_initial_sweep || budget > 600_000;
        let mut discovered_pin_suit: Option<usize> = None;
        if swept_n_pins <= 1
            && run_2pin_dd
            && merged_w > 0
            && merged_w.saturating_mul(32) >= self.lines[idx].lb().max(1)
            && discovered_2pins.len() < max_2pins
            && !non_winners_copy_for_2pin.is_empty()
        {
            // Diversify across the pinned suit's length for 1-pin sweeps, or for 0-pin sweeps
            // across the most-concentrated (fewest distinct winning lengths) suit of `newly_merged`
            // so e.g. both `4-2` and `2-4` breaks outside an unpinned `3-3` expose their 1-pin
            // fallback finesses and doubleton honor drops immediately.
            let pin_suit = if swept_n_pins == 1 {
                (0..4).find(|&s| (pe[s] | pw[s]) != 0).unwrap_or(0)
            } else {
                let mut win_lmask = [0u16; 4];
                for mst in &newly_merged {
                    for msi in mst.valid_shapes.iter_ones() {
                        let msh = self.ctx.shapes[msi];
                        for s in 0..4 {
                            win_lmask[s] |= 1u16 << msh[s];
                        }
                    }
                }
                (0..4)
                    .filter(|&s| self.ctx.opp_counts[s] >= 2)
                    .min_by_key(|&s| {
                        (
                            win_lmask[s].count_ones(),
                            std::cmp::Reverse(self.ctx.opp_counts[s]),
                        )
                    })
                    .unwrap_or(0)
            };
            discovered_pin_suit = Some(pin_suit);
            non_winners_copy_for_2pin.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let max_mixed = 2usize.saturating_add((budget / 600_000) as usize);
            let mut mixed_checked = 0usize;
            let mut probes_checked = 0usize;
            let max_probes = max_mixed.saturating_mul(2);
            let mut seen_pin_len_mask = 0u16;
            // Two passes: first pick one heaviest mixed shape per distinct length in `pin_suit`
            // (exposing length-dependent 2-pin chances across 3-3, 4-2, 5-1 breaks), then fill
            // any remaining `max_mixed` budget by weight.
            for diversify in [true, false] {
                if mixed_checked >= max_mixed
                    || probes_checked >= max_probes
                    || discovered_2pins.len() >= max_2pins
                {
                    break;
                }
                for &(_, sh_st, probe) in &non_winners_copy_for_2pin {
                    if mixed_checked >= max_mixed
                        || probes_checked >= max_probes
                        || discovered_2pins.len() >= max_2pins
                    {
                        break;
                    }
                    let Some(sidx) = sh_st.valid_shapes.iter_ones().next() else {
                        continue;
                    };
                    let plen = self.ctx.shapes[sidx][pin_suit];
                    let pbit = 1u16 << plen;
                    if diversify && (seen_pin_len_mask & pbit) != 0 {
                        continue;
                    }
                    if !diversify && (seen_pin_len_mask & pbit) != 0 && mixed_checked >= 2 {
                        // Still allow revisiting lengths not yet saturated.
                    }
                    probes_checked += 1;
                    let pin2_dd_b = (budget / 12).max(60_000);
                    let shared = SharedState::from_state(&probe, self.ctx);
                    let ws = extract_up_to_two_witnesses(&probe, self.ctx);
                    let mut dd_win_ws: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::new();
                    let mut dd_loss_w: Option<([SuitMask; 4], [SuitMask; 4])> = None;
                    for &(ew, ww) in &ws {
                        self.dd_concrete.reset_search_limits(Some(pin2_dd_b));
                        let (ok, _) = self
                            .dd_concrete
                            .can_make(&shared.to_dd_state(ew, ww), self.target);
                        if !self.dd_concrete.aborted() {
                            if ok {
                                dd_win_ws.push((ew, ww));
                            } else if dd_loss_w.is_none() {
                                dd_loss_w = Some((ew, ww));
                            }
                        }
                    }
                    let n_fl_p: u32 = probe.floating.iter().map(|m| m.count_ones()).sum();
                    if dd_win_ws.is_empty() && dd_loss_w.is_some() {
                        if let Some((ew, ww)) = high_to_east_witness(&probe, self.ctx) {
                            if !ws.contains(&(ew, ww)) {
                                self.dd_concrete.reset_search_limits(Some(pin2_dd_b));
                                let (ok, _) = self
                                    .dd_concrete
                                    .can_make(&shared.to_dd_state(ew, ww), self.target);
                                if !self.dd_concrete.aborted() && ok {
                                    dd_win_ws.push((ew, ww));
                                }
                            }
                        }
                    }
                    if dd_loss_w.is_none() && !dd_win_ws.is_empty() && n_fl_p > 16 {
                        for &(ew, ww) in &self.extract_covering_witnesses(&probe) {
                            if ws.contains(&(ew, ww)) {
                                continue;
                            }
                            self.dd_concrete.reset_search_limits(Some(pin2_dd_b));
                            let (ok, _) = self
                                .dd_concrete
                                .can_make(&shared.to_dd_state(ew, ww), self.target);
                            if !self.dd_concrete.aborted() && !ok {
                                dd_loss_w = Some((ew, ww));
                                break;
                            }
                        }
                    }
                    if let Some(lw) = dd_loss_w {
                        // Run causal pin discovery both on mixed shapes (`!dd_win_ws.is_empty()`)
                        // and — via the dual `LOSS -> WIN` single-honor flip pass — on the heaviest
                        // shape of each unseen `plen` whose extreme witnesses both lost (exposing
                        // concentrated 2-pin honor holdings like `y ∧ x` doubleton in one probe!).
                        let try_dual_only =
                            dd_win_ws.is_empty() && (seen_pin_len_mask & pbit) == 0;
                        if !dd_win_ws.is_empty() || try_dual_only {
                            let mut found_here = false;
                            for p2 in self.discover_causal_pins(
                                idx,
                                &sh_st,
                                first_lead,
                                &dd_win_ws,
                                Some(lw),
                                pe,
                                pw,
                                budget,
                            ) {
                                found_here = true;
                                if !discovered_2pins.contains(&p2) {
                                    discovered_2pins.push(p2);
                                }
                            }
                            if found_here {
                                seen_pin_len_mask |= pbit;
                                mixed_checked += 1;
                            } else if try_dual_only {
                                seen_pin_len_mask |= pbit;
                            }
                        }
                    }
                }
            }
        }
        // Enqueue discovered 1-pin/2-pin causal refinements (plus same-suit Boolean completions
        // and symmetric 1-pin mirrors) into `lines[idx].queued_2pins` so individual steps stay
        // sub-second and all primary 1-pins promote in descending uncovered weight order.
        if swept_n_pins <= 1 && !discovered_2pins.is_empty() && !newly_merged.is_empty() {
            let base_len = discovered_2pins.len();
            for di in 0..base_len {
                let (dpe, dpw) = discovered_2pins[di];
                let d_np: u32 = dpe.iter().chain(dpw.iter()).map(|m| m.count_ones()).sum();
                if swept_n_pins == 0 && d_np == 1 {
                    // For a 1-pin honor drop/finesse discovered outside an unpinned break (e.g.
                    // `♥Qx` in West on `4-2`), also queue its symmetric E<->W mirror (`♥Qx` in East
                    // on `2-4`) when it sits in the break suit `pin_suit`.
                    if discovered_pin_suit.is_some_and(|ps| (dpe[ps] | dpw[ps]) != 0)
                        && !discovered_2pins.contains(&(dpw, dpe))
                    {
                        discovered_2pins.push((dpw, dpe));
                    }
                    continue;
                }
                for s in 0..4 {
                    if dpe[s] != 0 && dpw[s] != 0 && (pe[s] | pw[s]) != 0 {
                        let parent_bit = pe[s] | pw[s];
                        let extra_bit = (dpe[s] | dpw[s]) & !parent_bit;
                        if extra_bit.count_ones() == 1 {
                            let mut spe = pe;
                            let mut spw = pw;
                            if pe[s] != 0 {
                                spe[s] |= extra_bit;
                            } else {
                                spw[s] |= extra_bit;
                            }
                            if !discovered_2pins.contains(&(spe, spw)) {
                                discovered_2pins.push((spe, spw));
                            }
                        }
                    }
                }
            }
            let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
            for (dpe, dpw) in discovered_2pins {
                if self.lines[idx].swept_pins.contains_key(&(dpe, dpw)) {
                    continue;
                }
                let w2 = build_state_with_explicit_pins(
                    &self.root,
                    self.ctx,
                    live_shapes,
                    &dpe,
                    &dpw,
                )
                .map_or(0, |st2| {
                    uncovered_weight_vs_combo(
                        &self.root,
                        self.ctx,
                        &st2,
                        &self.lines[idx].combo,
                    )
                });
                if w2 > 0 {
                    let e = self.lines[idx].queued_2pins.entry((dpe, dpw)).or_insert(0);
                    *e = (*e).max(w2);
                }
            }
            if swept_n_pins == 1 && is_root_1pin_spawn && self.lines[idx].combo.states.len() <= 2 {
                let pin_suit = (0..4).find(|&s| (pe[s] | pw[s]) != 0).unwrap_or(0);
                for _ in 0..4 {
                    // Prefer same-suit 2-pin completions (e.g. `♥J9(W)` + `♥J9(E)` under `♥J`)
                    // before cross-suit 2-pins while the root suit's strategy hints are hot.
                    let top2 = self.lines[idx]
                        .queued_2pins
                        .iter()
                        .filter(|(p, &w2)| !self.lines[idx].swept_pins.contains_key(*p) && w2 > 0)
                        .max_by_key(|&(&(qpe, qpw), &w2)| {
                            let same_suit = (qpe[pin_suit] | qpw[pin_suit]).count_ones() == 2;
                            (same_suit, w2)
                        })
                        .map(|(&p, _)| p);
                    let Some((pe2, pw2)) = top2 else {
                        break;
                    };
                    self.lines[idx].queued_2pins.remove(&(pe2, pw2));
                    let pre2 = self.lines[idx].lb();
                    self.sweep_pin_with_hints(
                        idx,
                        pe2,
                        pw2,
                        budget.max(750_000),
                        false,
                        false,
                        true,
                    );
                    if self.lines[idx].lb() == pre2 {
                        break;
                    }
                }
            }
        }
    }

    /// Existential (any-strategy) unmergeability oracle via Lazy Viable-Move Pruning (`V_C`):
    /// returns `false` ONLY when mathematically proven that NO strategy winning `lines[idx].combo`
    /// can win ANY concrete layout in `r_after`. Zero fixed depth or budget caps!
    fn can_line_existentially_win(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        root_after: &State,
        r_after: &State,
        budget: u64,
    ) -> bool {
        let c_after: Vec<State> = self.lines[idx]
            .combo
            .states
            .iter()
            .filter_map(|s| apply_root_lead(s, self.ctx, first_lead))
            .collect();
        let c_comp = compress_states_by_pins(root_after, self.ctx, &c_after);
        let (ce, ab, _) = can_ever_make_fast_with_vc(
            r_after,
            &c_comp,
            self.ctx,
            self.target,
            budget,
            &mut self.solver,
            &mut self.dd_concrete,
            &mut self.dead_tt,
            &mut self.lines[idx].vc_pruned_moves,
        );
        ab || ce
    }

    fn do_line_residual_step(&mut self, idx: usize) {
        self.lines[idx].steps_taken = self.lines[idx].steps_taken.saturating_add(1);
        self.solver.apply_hint_overlay(&self.lines[idx].hint_overlay);
        self.solver.clear_hint_write_log();
        let first_lead = self.lines[idx].root_lead;
        let Some(root_after) = apply_root_lead(&self.root, self.ctx, first_lead) else {
            return;
        };

        // Interleave 1 dead_pending pop/batch every 8 live pops so confirmed LB climbs rapidly
        // while UB still tightens steadily (and drains completely once `pending_live` empties).
        let use_dead = !self.lines[idx].pending_dead.is_empty()
            && (self.lines[idx].pending_live.is_empty() || self.lines[idx].steps_taken % 8 == 7);
        #[cfg(not(target_arch = "wasm32"))]
        if use_dead
            && self.lines[idx].pending_dead.len() >= 4
            && parallel_phase_a::is_parallel()
        {
            let mut popped = Vec::with_capacity(16);
            while popped.len() < 16 {
                let Some(it) = self.lines[idx].pending_dead.pop() else {
                    break;
                };
                self.lines[idx].pending_layouts =
                    self.lines[idx].pending_layouts.saturating_sub(it.weight);
                popped.push(it);
            }
            let mut valid = Vec::with_capacity(popped.len());
            let mut batch = Vec::with_capacity(popped.len());
            for it in popped {
                if let Some(ra) = apply_root_lead(&it.state, self.ctx, first_lead) {
                    let n_fl: u32 = ra.floating.iter().map(|m| m.count_ones()).sum();
                    let eb = if n_fl > 18 {
                        (it.budget / 4).max(20_000)
                    } else {
                        it.budget
                    };
                    batch.push((ra, eb));
                    valid.push(it);
                }
            }
            let outcomes = parallel_phase_a::run_dd_dead_batch(&batch, self.ctx, self.target);
            for (it, out) in valid.into_iter().zip(outcomes) {
                match out {
                    parallel_phase_a::DdDeadOutcome::ProvenDead => {
                        for oi in 0..self.lines.len() {
                            if oi != idx && self.lines[oi].root_lead == first_lead {
                                self.lines[oi]
                                    .subtract_from_pending(&self.root, self.ctx, &it.state);
                            }
                        }
                    }
                    parallel_phase_a::DdDeadOutcome::AllWitnessesLost => {
                        if let Some((_, left, right)) =
                            split_dd_region_guided(&it.state, self.ctx, None)
                        {
                            let wl = count_layouts(&left, self.ctx);
                            let wr = count_layouts(&right, self.ctx);
                            if wl > 0 && wr > 0 && wl + wr == it.weight {
                                self.lines[idx].push_item(0, wl, it.budget, left);
                                self.lines[idx].push_item(0, wr, it.budget, right);
                                continue;
                            }
                        }
                        self.lines[idx].push_item(
                            0,
                            it.weight,
                            it.budget.saturating_mul(2).min(u64::MAX / 2),
                            it.state,
                        );
                    }
                    parallel_phase_a::DdDeadOutcome::HasWinOrAbort => {
                        self.lines[idx].push_item(1, it.weight, it.budget, it.state);
                    }
                }
            }
            return;
        }
        let Some(item) = (if use_dead {
            self.lines[idx].pending_dead.pop()
        } else {
            self.lines[idx].pending_live.pop()
        }) else {
            return;
        };
        self.lines[idx].pending_layouts = self.lines[idx].pending_layouts.saturating_sub(item.weight);

        let r_st = item.state;
        let w = item.weight;
        let Some(r_after) = apply_root_lead(&r_st, self.ctx, first_lead) else {
            return;
        };

        // Concrete witness check after `first_lead`: 2 fast witnesses first, and ONLY if both win
        // on a large single-shape region (`n_fl > 16`), test anti-correlated covering-array
        // witnesses to immediately expose 2-finesse disjunctions (`♦K(E) ∨ ♣Q(W)`) in ~0.6ms!
        let shared = SharedState::from_state(&r_after, self.ctx);
        let witnesses = extract_up_to_two_witnesses(&r_after, self.ctx);
        let mut win_ws: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::new();
        let mut loss_w: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        for &(ew, ww) in &witnesses {
            self.dd_concrete.reset_search_limits(Some(100_000));
            let (ok, _) = self
                .dd_concrete
                .can_make(&shared.to_dd_state(ew, ww), self.target);
            if !self.dd_concrete.aborted() {
                if ok {
                    win_ws.push((ew, ww));
                } else if loss_w.is_none() {
                    loss_w = Some((ew, ww));
                }
            }
        }
        let n_fl_after: u32 = r_after.floating.iter().map(|m| m.count_ones()).sum();
        // If both lowest-to-East witnesses lost on a single-shape region, test the antipodal
        // highest-to-East witness (~0.2ms) before treating the shape as DD-dead: exposes winning
        // East honor holdings immediately on the heaviest shapes instead of sending mixed shapes
        // to `pending_dead` for 15+ steps!
        if win_ws.is_empty() && loss_w.is_some() && n_fl_after > 12 {
            if let Some((ew, ww)) = high_to_east_witness(&r_after, self.ctx) {
                if !witnesses.contains(&(ew, ww)) {
                    self.dd_concrete.reset_search_limits(Some(60_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        win_ws.push((ew, ww));
                    }
                }
            }
        }
        if loss_w.is_none() && !win_ws.is_empty() && n_fl_after > 16 {
            for &(ew, ww) in &self.extract_covering_witnesses(&r_after) {
                if witnesses.contains(&(ew, ww)) {
                    continue;
                }
                self.dd_concrete.reset_search_limits(Some(80_000));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&shared.to_dd_state(ew, ww), self.target);
                if !self.dd_concrete.aborted() {
                    if ok {
                        if win_ws.len() < 3 {
                            win_ws.push((ew, ww));
                        }
                    } else {
                        loss_w = Some((ew, ww));
                        break;
                    }
                }
            }
        }
        let win_w = win_ws.first().copied();

        // Case A: All sampled witnesses failed DD after `first_lead` -> try fast unconstrained
        // DD-dead first (full `dead_tt` + defender equivalence collapsing!). If DD-dead after
        // `first_lead`, broadcast-exclude from EVERY line sharing `first_lead`! Only invoke `V_C`
        // if unconstrained DD proved the region is actually DD-live (`!ab && ce`).
        if win_w.is_none() && loss_w.is_some() {
            let n_fl: u32 = r_after.floating.iter().map(|m| m.count_ones()).sum();
            let eff_dead_b = if n_fl > 18 {
                (item.budget / 4).max(20_000)
            } else {
                item.budget
            };
            let (ce, ab, _) = can_ever_make_fast_with_tt_nodes(
                &r_after,
                self.ctx,
                self.target,
                eff_dead_b,
                &mut self.dd_concrete,
                &mut self.dead_tt,
                None,
            );
            if !ab && !ce {
                for oi in 0..self.lines.len() {
                    if oi != idx && self.lines[oi].root_lead == first_lead {
                        self.lines[oi].subtract_from_pending(&self.root, self.ctx, &r_st);
                    }
                }
                return;
            }
            if !ab
                && ce
                && !self.can_line_existentially_win(idx, first_lead, &root_after, &r_after, eff_dead_b)
            {
                self.lines[idx].has_vc_unmergeable = true;
                if let Some((ew, ww)) = self.find_dd_winning_witness(&r_after, eff_dead_b) {
                    if let Some(conc_st) = self.concrete_root_state(&r_after, ew, ww) {
                        self.offer_incompatible_seed(
                            idx,
                            conc_st,
                            leads_for_root_lead(first_lead),
                        );
                    }
                }
                return;
            }
            if let Some((_, left, right)) = split_dd_region_guided(&r_st, self.ctx, None) {
                let wl = count_layouts(&left, self.ctx);
                let wr = count_layouts(&right, self.ctx);
                if wl > 0 && wr > 0 && wl + wr == w {
                    self.lines[idx].push_item(0, wl, item.budget, left);
                    self.lines[idx].push_item(0, wr, item.budget, right);
                    return;
                }
            }
            self.lines[idx].push_item(0, w, item.budget.saturating_mul(2).min(u64::MAX / 2), r_st);
            return;
        }

        // Case B: All sampled witnesses won DD after `first_lead` -> try merging!
        if loss_w.is_none() && win_w.is_some() {
            // Fast hint-guided union check first (~1ms when `r_after` already follows `line`'s
            // warm `hint_tt` strategy!).
            let mut trial_after: Vec<State> = self.lines[idx]
                .combo
                .states
                .iter()
                .filter_map(|s| apply_root_lead(s, self.ctx, first_lead))
                .collect();
            trial_after.push(r_after);
            let trial_after = compress_states_by_pins(&root_after, self.ctx, &trial_after);

            if can_make_union_following_hints(
                &trial_after,
                self.ctx,
                self.target,
                &mut self.solver,
                item.budget,
            ) {
                let gen_st = generalize_merged_state(
                    &self.root,
                    &root_after,
                    self.ctx,
                    self.target,
                    first_lead,
                    &self.lines[idx].combo,
                    r_st,
                    &mut self.solver,
                    item.budget.min(300_000),
                );
                insert_merged_state_into_combo(
                    &self.root,
                    self.ctx,
                    self.total_layouts,
                    &mut self.lines[idx].combo,
                    gen_st,
                );
                self.solver.drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
                self.lines[idx].subtract_from_pending(&self.root, self.ctx, &gen_st);
                let (pe, pw) = explicit_pins_relative_to_root(&gen_st, &self.root, self.ctx);
                let sib_b =
                    self.stepped_pin_sweep_budget(idx, pe, pw, item.budget.max(400_000), true);
                self.sweep_pin_with_hints(idx, pe, pw, sib_b, true, true, true);
                return;
            }

            // General fallback: check individual SD-winnability first.
            // Mathematical shortcut: `can_make(&r_after)` is strictly necessary for
            // `can_make_union(&[combo, r_after])`. If `r_after` alone aborts, skip all union
            // calls immediately (saves 3x wasted node budget!).
            let single_b = item.budget.max(150_000);
            let solo_tx = self.solver.begin_hint_tx();
            self.solver.reset_search_limits(Some(single_b));
            let (r_ok, _) = self.solver.can_make(&r_after, self.ctx, self.target);
            let r_aborted = self.solver.aborted();
            // Roll back single-region speculative hints; joint `can_make_union` below commits the
            // true unified hints iff `r_after` actually merges into `lines[idx]`!
            self.solver.finish_hint_tx(solo_tx, false);
            if r_aborted {
                // Counterfactual theorem: if flipping a floating card inside `r_st` produces a
                // concrete DD-losing layout (`proved_mixed == true`), `r_st` CANNOT be 100%
                // SD-winnable — split IMMEDIATELY on that causal card (zero wasted escalation!).
                // Otherwise re-queue at `tier = 1` with 2x budget so easier shapes get a fast
                // first shot before hard shapes escalate!
                let n_fl: u32 = r_st.floating.iter().map(|m| m.count_ones()).sum();
                let split_opt =
                    self.split_region_causal(&r_st, first_lead, &win_ws, loss_w);
                if !split_opt.as_ref().is_some_and(|&(_, _, pm)| pm) {
                    let sweep_b = item.budget.max(400_000);
                    if let Some((win_c, lose_c, strat_pins)) = self.split_region_strategy_causal(
                        idx, &r_st, &r_after, &win_ws, sweep_b,
                    ) {
                        let wl = count_layouts(&win_c, self.ctx);
                        let wr = count_layouts(&lose_c, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            let child_b = self.cfg.initial_leaf_budget.max(300_000);
                            self.lines[idx].push_item(2, wl, child_b, win_c);
                            self.lines[idx].push_item(1, wr, child_b, lose_c);
                            self.sweep_pin_list_with_1pin_promotion(
                                idx, first_lead, &r_st, strat_pins, sweep_b,
                            );
                            return;
                        }
                    }
                }
                if let Some((win_child, lose_child, proved_mixed)) = split_opt
                {
                    if proved_mixed
                        || r_st.valid_shapes.iter_ones().count() > 1
                        || (n_fl > 16 && item.budget >= 1_000_000)
                    {
                        let wl = count_layouts(&win_child, self.ctx);
                        let wr = count_layouts(&lose_child, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            self.lines[idx].push_item(
                                2,
                                wl,
                                self.cfg.initial_leaf_budget.max(300_000),
                                win_child,
                            );
                            self.lines[idx].push_item(
                                1,
                                wr,
                                self.cfg.initial_leaf_budget.max(300_000),
                                lose_child,
                            );
                            if proved_mixed {
                                self.sweep_causal_split_pins(
                                    idx,
                                    first_lead,
                                    &r_st,
                                    &win_child,
                                    &win_ws,
                                    loss_w,
                                    item.budget.max(400_000),
                                );
                            }
                            return;
                        }
                    }
                }
                self.lines[idx].push_item(
                    1,
                    w,
                    item.budget.saturating_mul(2).min(u64::MAX / 2),
                    r_st,
                );
                return;
            }
            let r_individually_ok = r_ok;
            if !r_ok {
                let split_opt =
                    self.split_region_causal(&r_st, first_lead, &win_ws, loss_w);
                if !split_opt.as_ref().is_some_and(|&(_, _, pm)| pm) {
                    let sweep_b = item.budget.max(400_000);
                    if let Some((win_c, lose_c, strat_pins)) = self.split_region_strategy_causal(
                        idx, &r_st, &r_after, &win_ws, sweep_b,
                    ) {
                        let wl = count_layouts(&win_c, self.ctx);
                        let wr = count_layouts(&lose_c, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            let child_b = self.cfg.initial_leaf_budget.max(300_000);
                            self.lines[idx].push_item(2, wl, child_b, win_c);
                            self.lines[idx].push_item(1, wr, child_b, lose_c);
                            self.sweep_pin_list_with_1pin_promotion(
                                idx, first_lead, &r_st, strat_pins, sweep_b,
                            );
                            return;
                        }
                    }
                }
                if let Some((win_child, lose_child, proved_mixed)) = split_opt
                {
                    let wl = count_layouts(&win_child, self.ctx);
                    let wr = count_layouts(&lose_child, self.ctx);
                    if wl > 0 && wr > 0 && wl + wr == w {
                        self.lines[idx].push_item(
                            2,
                            wl,
                            self.cfg.initial_leaf_budget.max(300_000),
                            win_child,
                        );
                        self.lines[idx].push_item(
                            1,
                            wr,
                            self.cfg.initial_leaf_budget.max(300_000),
                            lose_child,
                        );
                        if proved_mixed {
                            self.sweep_causal_split_pins(
                                idx,
                                first_lead,
                                &r_st,
                                &win_child,
                                &win_ws,
                                loss_w,
                                item.budget.max(400_000),
                            );
                        }
                        return;
                    }
                }
                self.lines[idx].push_item(
                    1,
                    w,
                    item.budget.saturating_mul(2).min(u64::MAX / 2),
                    r_st,
                );
                return;
            }

            // Fast 2-state pre-check & strategy-upgrade warm (`s0_after ∪ {r_after}`):
            // 1. If `r_after` is already incompatible with `line`'s core `s0_after` alone, it is
            //    mathematically incompatible with the whole line (spawns a clean challenger fast).
            // 2. If `s0_after ∪ {r_after}` succeeds, it warms `hint_tt` with the upgraded joint
            //    move order (e.g. testing a long suit before cashing a side entry so a fallback
            //    finesse stays intact), enabling `can_make_union_following_hints(&trial_after)` to
            //    certify the full multi-state union in milliseconds!
            let pair_b = if item.budget >= 250_000 {
                item.budget.max(350_000)
            } else {
                item.budget
            };
            let pair_tx = self.solver.begin_hint_tx();
            let base_incompat = if self.lines[idx].combo.states.len() >= 2 {
                self.lines[idx]
                    .combo
                    .states
                    .iter()
                    .max_by_key(|s| count_layouts(s, self.ctx))
                    .and_then(|s0| apply_root_lead(s0, self.ctx, first_lead))
                    .map(|s0_after| {
                        let pair =
                            compress_states_by_pins(&root_after, self.ctx, &[s0_after, r_after]);
                        can_make_union(
                            &pair,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            pair_b,
                        ) == Some(false)
                    })
                    .unwrap_or(false)
            } else {
                false
            };

            let union_res = if base_incompat {
                Some(false)
            } else if can_make_union_following_hints(
                &trial_after,
                self.ctx,
                self.target,
                &mut self.solver,
                pair_b.max(300_000),
            ) {
                Some(true)
            } else {
                can_make_union(
                    &trial_after,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    item.budget,
                )
            };
            self.solver.finish_hint_tx(pair_tx, union_res == Some(true));

            match union_res {
                Some(true) => {
                    let gen_st = generalize_merged_state(
                        &self.root,
                        &root_after,
                        self.ctx,
                        self.target,
                        first_lead,
                        &self.lines[idx].combo,
                        r_st,
                        &mut self.solver,
                        item.budget.min(300_000),
                    );
                    insert_merged_state_into_combo(
                        &self.root,
                        self.ctx,
                        self.total_layouts,
                        &mut self.lines[idx].combo,
                        gen_st,
                    );
                    self.solver.drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
                    self.lines[idx].subtract_from_pending(&self.root, self.ctx, &gen_st);
                    let (pe, pw) = explicit_pins_relative_to_root(&gen_st, &self.root, self.ctx);
                    let sib_b =
                        self.stepped_pin_sweep_budget(idx, pe, pw, item.budget.max(400_000), true);
                    self.sweep_pin_with_hints(idx, pe, pw, sib_b, true, true, true);
                    return;
                }
                Some(false) => {
                    // Exact monotone sliver-drop upgrade: if `r_st` was rejected only because a
                    // tiny corner shape in `combo` (`dropped_w < w`) locked an inferior move order,
                    // while `r_st` joins cleanly with the core of `combo` for a strictly higher LB,
                    // upgrade `lines[idx]` in place and sweep `r_st`'s pin family immediately!
                    if r_individually_ok
                        && self.lines[idx].forbidden.is_empty()
                        && self.try_monotone_sliver_upgrade(
                            idx,
                            first_lead,
                            &root_after,
                            r_st,
                            r_after,
                            w,
                            w,
                            pair_b,
                            true,
                        )
                    {
                        return;
                    }
                    // Proven incompatible with this line! If individually SD-winnable, offer as
                    // a new challenger line (depth-independent!).
                    if r_individually_ok {
                        self.offer_incompatible_seed(
                            idx,
                            r_st,
                            leads_for_root_lead(first_lead),
                        );
                    }
                    if w == 1 {
                        self.lines[idx].has_vc_unmergeable = true;
                        return;
                    }
                    if !self.can_line_existentially_win(
                        idx,
                        first_lead,
                        &root_after,
                        &r_after,
                        item.budget,
                    ) {
                        self.lines[idx].has_vc_unmergeable = true;
                        if !r_individually_ok {
                            if let Some((ew, ww)) = win_w {
                                if let Some(conc_st) = self.concrete_root_state(&r_after, ew, ww) {
                                    self.offer_incompatible_seed(
                                        idx,
                                        conc_st,
                                        leads_for_root_lead(first_lead),
                                    );
                                }
                            }
                        }
                        return;
                    }
                    let child_tier = self.probe_witness_merge_tier(idx, first_lead, &root_after, &r_after, win_w, item.budget);
                    let sweep_b = item.budget.max(400_000);
                    if let Some((win_c, lose_c, strat_pins)) = self.split_region_strategy_causal(
                        idx, &r_st, &r_after, &win_ws, sweep_b,
                    ) {
                        let wl = count_layouts(&win_c, self.ctx);
                        let wr = count_layouts(&lose_c, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            self.lines[idx].push_item(2, wl, item.budget, win_c);
                            self.lines[idx].push_item(child_tier, wr, item.budget, lose_c);
                            self.sweep_pin_list_with_1pin_promotion(
                                idx, first_lead, &r_st, strat_pins, sweep_b,
                            );
                            return;
                        }
                    }
                    if let Some((left, right, _)) =
                        self.split_region_causal(&r_st, first_lead, &win_ws, loss_w)
                    {
                        let wl = count_layouts(&left, self.ctx);
                        let wr = count_layouts(&right, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            self.lines[idx].push_item(child_tier, wl, item.budget, left);
                            self.lines[idx].push_item(child_tier, wr, item.budget, right);
                            return;
                        }
                    }
                    self.lines[idx].push_item(
                        child_tier,
                        w,
                        item.budget.saturating_mul(2).min(u64::MAX / 2),
                        r_st,
                    );
                    return;
                }
                None => {
                    let same_family_as_core = r_individually_ok && {
                        let (rpe, rpw) =
                            explicit_pins_relative_to_root(&r_st, &self.root, self.ctx);
                        let rnp: u32 =
                            rpe.iter().chain(rpw.iter()).map(|m| m.count_ones()).sum();
                        rnp <= 1
                            && self.lines[idx].combo.states.iter().any(|s| {
                                s.valid_shapes.count_ones() > 1
                                    && explicit_pins_relative_to_root(s, &self.root, self.ctx)
                                        == (rpe, rpw)
                            })
                    };
                    if r_individually_ok
                        && (same_family_as_core
                            || self.lines[idx].combo.states.len() >= 3
                            || item.budget >= 500_000)
                        && self.lines[idx].forbidden.is_empty()
                        && self.try_monotone_sliver_upgrade(
                            idx,
                            first_lead,
                            &root_after,
                            r_st,
                            r_after,
                            w,
                            w,
                            pair_b,
                            true,
                        )
                    {
                        return;
                    }
                    if !self.can_line_existentially_win(
                        idx,
                        first_lead,
                        &root_after,
                        &r_after,
                        item.budget,
                    ) {
                        if r_individually_ok {
                            self.offer_incompatible_seed(
                                idx,
                                r_st,
                                leads_for_root_lead(first_lead),
                            );
                        } else if let Some((ew, ww)) = win_w {
                            if let Some(conc_st) = self.concrete_root_state(&r_after, ew, ww) {
                                self.offer_incompatible_seed(
                                    idx,
                                    conc_st,
                                    leads_for_root_lead(first_lead),
                                );
                            }
                        }
                        self.lines[idx].has_vc_unmergeable = true;
                        return;
                    }
                    // If `r_st` (0 or 1 explicit pin) is proven individually SD-winnable after
                    // `first_lead` yet failed `line`'s `hint_tt` strategy and aborted full union,
                    // it represents a major alternative continuation (e.g. `♣T → ♣9` vs `♣T → ♣AK`,
                    // or `♥K` on `♥3-3` vs `♥4-2`). Offer it as a contending challenger line!
                    if r_individually_ok && item.budget >= 800_000 {
                        let (r_pe, r_pw) =
                            explicit_pins_relative_to_root(&r_st, &self.root, self.ctx);
                        let n_pins: u32 = r_pe
                            .iter()
                            .chain(r_pw.iter())
                            .map(|m| m.count_ones())
                            .sum();
                        let max_abort_spawn_pins =
                            1u32.saturating_add((item.budget / 2_000_000) as u32);
                        if n_pins <= max_abort_spawn_pins {
                            self.offer_incompatible_seed(idx, r_st, leads_for_root_lead(first_lead));
                        }
                    }
                    // Aborted: split multi-shape regions immediately, and split 1-shape regions
                    // only after escalating past `3M` nodes (~0.4s) so genuine 1-shape double-finesse
                    // regions (which prove in ~1.7M-2.7M nodes) certify whole before shattering!
                    let n_fl: u32 = r_st.floating.iter().map(|m| m.count_ones()).sum();
                    if r_st.valid_shapes.iter_ones().count() > 1
                        || (n_fl > 16 && item.budget >= 1_000_000)
                    {
                        let sweep_b = item.budget.max(400_000);
                        if let Some((win_c, lose_c, strat_pins)) = self
                            .split_region_strategy_causal(idx, &r_st, &r_after, &win_ws, sweep_b)
                        {
                            let wl = count_layouts(&win_c, self.ctx);
                            let wr = count_layouts(&lose_c, self.ctx);
                            if wl > 0 && wr > 0 && wl + wr == w {
                                self.lines[idx].push_item(2, wl, item.budget, win_c);
                                self.lines[idx].push_item(2, wr, item.budget, lose_c);
                                self.sweep_pin_list_with_1pin_promotion(
                                    idx, first_lead, &r_st, strat_pins, sweep_b,
                                );
                                return;
                            }
                        }
                        if let Some((left, right, _)) =
                            self.split_region_causal(&r_st, first_lead, &win_ws, loss_w)
                        {
                            let wl = count_layouts(&left, self.ctx);
                            let wr = count_layouts(&right, self.ctx);
                            if wl > 0 && wr > 0 && wl + wr == w {
                                self.lines[idx].push_item(2, wl, item.budget, left);
                                self.lines[idx].push_item(2, wr, item.budget, right);
                                return;
                            }
                        }
                    }
                    self.lines[idx].push_item(
                        2,
                        w,
                        item.budget.saturating_mul(2).min(u64::MAX / 2),
                        r_st,
                    );
                    return;
                }
            }
        }

        // Case C: Mixed witnesses -> counterfactual causal split!
        // `win_child` contains the winning witness (boost to tier 2 for depth-first drill-down).
        if let Some((win_child, lose_child, proved_mixed)) = self.split_region_causal(&r_st, first_lead, &win_ws, loss_w) {
            let wl = count_layouts(&win_child, self.ctx);
            let wr = count_layouts(&lose_child, self.ctx);
            if wl > 0 && wr > 0 && wl + wr == w {
                self.lines[idx].push_item(2, wl, item.budget, win_child);
                self.lines[idx].push_item(1, wr, item.budget, lose_child);
                if proved_mixed {
                    self.sweep_causal_split_pins(
                        idx,
                        first_lead,
                        &r_st,
                        &win_child,
                        &win_ws,
                        loss_w,
                        item.budget.max(400_000),
                    );
                }
                return;
            }
        }
        self.lines[idx].push_item(1, w, item.budget.saturating_mul(2).min(u64::MAX / 2), r_st);
    }

    /// Sweeps `win_child`'s explicit pin family plus all causally decisive `(r_n_pins + 1)`-pin
    /// extensions discovered on a proven-mixed region `r_st` (with E<->W 1-pin mirror sweeping).
    #[allow(clippy::too_many_arguments)]
    fn sweep_causal_split_pins(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        r_st: &State,
        win_child: &State,
        win_ws: &[([SuitMask; 4], [SuitMask; 4])],
        loss_w: Option<([SuitMask; 4], [SuitMask; 4])>,
        sweep_b: u64,
    ) {
        let max_pin_sweep = 2u32.saturating_add((sweep_b / 1_000_000) as u32);
        let (c_pe, c_pw) = explicit_pins_relative_to_root(win_child, &self.root, self.ctx);
        let c_npins: u32 = c_pe.iter().chain(c_pw.iter()).map(|m| m.count_ones()).sum();
        let mut pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
        if c_npins <= max_pin_sweep {
            pins.push((c_pe, c_pw));
        }
        let (r_pe, r_pw) = explicit_pins_relative_to_root(r_st, &self.root, self.ctx);
        let r_npins: u32 = r_pe.iter().chain(r_pw.iter()).map(|m| m.count_ones()).sum();
        if r_npins < max_pin_sweep {
            for p in self.discover_causal_pins(
                idx,
                r_st,
                first_lead,
                win_ws,
                loss_w,
                r_pe,
                r_pw,
                sweep_b,
            ) {
                if !pins.contains(&p) {
                    pins.push(p);
                }
            }
        }
        self.sweep_pin_list_with_1pin_promotion(idx, first_lead, r_st, pins, sweep_b);
    }

    /// Smoothly escalates per-pin sweep budgets (`init_pin_b -> 2× -> 4× -> ... -> target_b`)
    /// so a single deeply re-queued residual (`item.budget` in the multi-millions) never jumps a
    /// brand-new pin family directly to a multi-million-node multi-shape scan in one step, while
    /// keeping `init_pin_b` strictly unbounded with `steps_taken` for full anytime convergence.
    fn stepped_pin_sweep_budget(
        &self,
        idx: usize,
        pe: [u16; 4],
        pw: [u16; 4],
        target_b: u64,
        direct_merge: bool,
    ) -> u64 {
        let base = if direct_merge { 800_000 } else { 400_000 };
        let init_pin_b = self
            .cfg
            .initial_leaf_budget
            .max(base)
            .saturating_mul(1u64.saturating_add(self.lines[idx].steps_taken / 16));
        let prev_b = self.lines[idx]
            .swept_pins
            .get(&(pe, pw))
            .copied()
            .unwrap_or(0);
        if prev_b == u64::MAX {
            return target_b;
        }
        prev_b.saturating_mul(2).max(init_pin_b).min(target_b)
    }

    fn sweep_pin_list_with_1pin_promotion(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        r_st: &State,
        mut pins: Vec<([u16; 4], [u16; 4])>,
        sweep_b: u64,
    ) {
        let eff_cap_b = self
            .cfg
            .initial_leaf_budget
            .max(400_000)
            .saturating_mul(1u64.saturating_add(self.lines[idx].steps_taken / 16))
            .min(sweep_b);
        let max_pin_sweep = 2u32.saturating_add((eff_cap_b / 1_000_000) as u32);
        pins.retain(|&(pe, pw)| {
            pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum::<u32>() <= max_pin_sweep
        });
        if pins.is_empty() {
            return;
        }
        let pre_spawn_lines = self.lines.len();
        let (r_pe, r_pw) = explicit_pins_relative_to_root(r_st, &self.root, self.ctx);
        let r_npins: u32 = r_pe.iter().chain(r_pw.iter()).map(|m| m.count_ones()).sum();
        // Disjunctive standalone 1-pin promotion: when splitting a residual `r_st` that already
        // carries context pins `(r_pe, r_pw)` (from subtracting prior clauses like `[E:Q]`), test
        // whether each newly discovered single-card delta `(add_pe, add_pw)` is DD-sufficient on
        // `r_st.valid_shapes` WITHOUT `(r_pe, r_pw)` (e.g. `W:♦K` or `E:♦K` in `A ∨ B`). If all
        // OA(8,4,2,3) covering witnesses of `solo_st` win DD, sweep the standalone 1-pin first so
        // it harvests every compatible shape across the whole deal instead of only `¬A ∧ B`.
        if r_npins >= 1 && r_st.valid_shapes.iter_ones().count() == 1 {
            let mut promoted: Vec<([u16; 4], [u16; 4])> = Vec::new();
            for &(p_pe, p_pw) in &pins {
                let add_pe = [
                    p_pe[0] & !r_pe[0],
                    p_pe[1] & !r_pe[1],
                    p_pe[2] & !r_pe[2],
                    p_pe[3] & !r_pe[3],
                ];
                let add_pw = [
                    p_pw[0] & !r_pw[0],
                    p_pw[1] & !r_pw[1],
                    p_pw[2] & !r_pw[2],
                    p_pw[3] & !r_pw[3],
                ];
                let add_n: u32 = add_pe.iter().chain(add_pw.iter()).map(|m| m.count_ones()).sum();
                if add_n != 1
                    || promoted.contains(&(add_pe, add_pw))
                    || pins.contains(&(add_pe, add_pw))
                    || self.lines[idx]
                        .swept_pins
                        .get(&(add_pe, add_pw))
                        .is_some_and(|&prev_b| prev_b >= sweep_b)
                {
                    continue;
                }
                let Some(solo_st) = build_state_with_explicit_pins(
                    &self.root,
                    self.ctx,
                    r_st.valid_shapes,
                    &add_pe,
                    &add_pw,
                ) else {
                    continue;
                };
                let Some(solo_after) = apply_root_lead(&solo_st, self.ctx, first_lead) else {
                    continue;
                };
                let sh = SharedState::from_state(&solo_after, self.ctx);
                let cov = self.extract_covering_witnesses(&solo_after);
                let all_win = !cov.is_empty()
                    && cov.iter().all(|&(ew, ww)| {
                        self.dd_concrete.reset_search_limits(Some(60_000));
                        let (ok, _) = self
                            .dd_concrete
                            .can_make(&sh.to_dd_state(ew, ww), self.target);
                        !self.dd_concrete.aborted() && ok
                    });
                if all_win {
                    promoted.push((add_pe, add_pw));
                }
            }
            if !promoted.is_empty() {
                promoted.extend(pins);
                pins = promoted;
            }
        }
        let mut promoted_merged: Vec<([u16; 4], [u16; 4])> = Vec::new();
        let max_sync_sweeps = 3usize.saturating_add((eff_cap_b / 800_000) as usize);
        let mut sync_sweeps = 0usize;
        for (p_pe, p_pw) in pins {
            let p_npins: u32 = p_pe.iter().chain(p_pw.iter()).map(|m| m.count_ones()).sum();
            // Skip redundant `r ∧ add` once its standalone 1-pin superset `add` already merged.
            if p_npins > 1
                && promoted_merged.iter().any(|&(ae, aw)| {
                    (0..4).all(|s| (p_pe[s] & ae[s]) == ae[s] && (p_pw[s] & aw[s]) == aw[s])
                })
            {
                continue;
            }
            if self.lines[idx]
                .swept_pins
                .get(&(p_pe, p_pw))
                .is_some_and(|&prev_b| prev_b >= sweep_b)
            {
                continue;
            }
            // Keep per-step latency crisp when a split yields many candidate pins: defer overflow
            // 2-pins into `queued_2pins` (and overflow 1-pins at `swept_pins = 0`) for immediate
            // priority promotion on subsequent re-sweep ticks; `max_sync_sweeps` scales unboundedly.
            if sync_sweeps >= max_sync_sweeps {
                if p_npins == 2 && !self.lines[idx].swept_pins.contains_key(&(p_pe, p_pw)) {
                    let live = self.root.valid_shapes.and_not(self.dead_shapes);
                    let w2 = build_state_with_explicit_pins(&self.root, self.ctx, live, &p_pe, &p_pw)
                        .map_or(0, |s2| {
                            uncovered_weight_vs_combo(&self.root, self.ctx, &s2, &self.lines[idx].combo)
                        });
                    if w2 > 0 {
                        let e = self.lines[idx].queued_2pins.entry((p_pe, p_pw)).or_insert(0);
                        *e = (*e).max(w2);
                    }
                }
                continue;
            }
            sync_sweeps += 1;
            let pin_b = self.stepped_pin_sweep_budget(idx, p_pe, p_pw, sweep_b, false);
            let can_spawn = self.lines.len() == pre_spawn_lines;
            let pre_lb = self.lines[idx].lb();
            self.sweep_pin_with_hints(idx, p_pe, p_pw, pin_b, false, can_spawn, true);
            let p_gain = self.lines[idx].lb().saturating_sub(pre_lb);
            if p_npins == 1 && p_gain > 0 {
                if r_npins >= 1 {
                    promoted_merged.push((p_pe, p_pw));
                }
                if p_gain.saturating_mul(32) >= pre_lb.max(1)
                    && !self.lines[idx].swept_pins.contains_key(&(p_pw, p_pe))
                {
                    let mir_b = self.stepped_pin_sweep_budget(idx, p_pw, p_pe, sweep_b, false);
                    self.sweep_pin_with_hints(idx, p_pw, p_pe, mir_b, false, false, true);
                }
            }
        }
    }

    fn bump_parent_1pin_for_conjunctions(
        &mut self,
        idx: usize,
        pe: [u16; 4],
        pw: [u16; 4],
        budget: u64,
    ) {
        let cur_pb = self.lines[idx]
            .swept_pins
            .get(&(pe, pw))
            .copied()
            .unwrap_or(budget);
        if cur_pb == u64::MAX {
            return;
        }
        let mut bump_to = cur_pb;
        for (&(kpe, kpw), &kb) in &self.lines[idx].swept_pins {
            if kb == u64::MAX || (kpe == pe && kpw == pw) {
                continue;
            }
            let knp: u32 = kpe.iter().chain(kpw.iter()).map(|m| m.count_ones()).sum();
            let extends = knp >= 2
                && knp <= 3
                && (0..4).all(|s| (kpe[s] & pe[s]) == pe[s] && (kpw[s] & pw[s]) == pw[s]);
            if extends && kb >= bump_to && kb <= cur_pb.saturating_mul(2) {
                bump_to = kb.saturating_add(1);
            }
        }
        if bump_to > cur_pb {
            self.lines[idx].swept_pins.insert((pe, pw), bump_to);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_sweep_sliver_upgrade(
        &mut self,
        idx: usize,
        pe: [u16; 4],
        pw: [u16; 4],
        swept_n_pins: u32,
        first_lead: Option<Card>,
        root_eff: &State,
        seed: Option<State>,
        merged_w: u128,
        rejected_w: u128,
        budget: u64,
    ) -> bool {
        if swept_n_pins > 2 || !self.lines[idx].forbidden.is_empty() {
            return false;
        }
        let Some(u_seed) = seed else {
            return false;
        };
        let Some((uw, u_piece)) =
            subtract_combo_from_state(&self.root, self.ctx, &u_seed, &self.lines[idx].combo)
                .into_iter()
                .map(|p| (count_layouts(&p, self.ctx), p))
                .filter(|&(w, _)| {
                    w > 1 && w.max(rejected_w) > merged_w.saturating_mul(4)
                })
                .max_by_key(|&(w, _)| w)
        else {
            return false;
        };
        let Some(ua) = apply_root_lead(&u_piece, self.ctx, first_lead) else {
            return false;
        };
        let pre_up = self.lines[idx].lb();
        if !self.try_monotone_sliver_upgrade(
            idx,
            first_lead,
            root_eff,
            u_piece,
            ua,
            uw,
            rejected_w,
            budget,
            false,
        ) {
            return false;
        }
        let gained = self.lines[idx].lb().saturating_sub(pre_up);
        if swept_n_pins == 1 && gained.saturating_mul(64) >= pre_up.max(1) {
            self.bump_parent_1pin_for_conjunctions(idx, pe, pw, budget);
        }
        true
    }

    /// Exact strictly-monotonic sliver-drop strategy upgrade.
    ///
    /// When a candidate region `r_st` (weight `r_w`, disjoint from `lines[idx].combo`) fails joint
    /// union with `combo` only because small corner shapes locked a suboptimal move order, warms
    /// `[core_rep(combo[0]), r_after]`, drops only failing shapes, harvests compatible sibling
    /// shapes of `r_st`'s pin when needed, certifies the entire `(combo \ dropped) ∪ added` union
    /// under a single zero-fusion strategy, and commits iff `new_combo.layouts > old_lb` (returning
    /// dropped shapes to `pending_live` so `UB` stays exact and unchanged).
    #[allow(clippy::too_many_arguments)]
    fn try_monotone_sliver_upgrade(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        root_after: &State,
        r_st: State,
        r_after: State,
        r_w: u128,
        projected_gain: u128,
        budget: u64,
        sweep_after: bool,
    ) -> bool {
        if r_w <= 1 || self.lines[idx].combo.states.is_empty() {
            return false;
        }
        let Some(s0) = self.lines[idx]
            .combo
            .states
            .iter()
            .copied()
            .filter(|s| s.valid_shapes.count_ones() > 1)
            .max_by_key(|s| count_layouts(s, self.ctx))
        else {
            return false;
        };
        let (s0_pe, s0_pw) = explicit_pins_relative_to_root(&s0, &self.root, self.ctx);
        let Some((_, core0_after)) = s0
            .valid_shapes
            .iter_ones()
            .filter_map(|si| {
                let mut one = ShapeSet::EMPTY;
                one.set(si);
                let st =
                    build_state_with_explicit_pins(&self.root, self.ctx, one, &s0_pe, &s0_pw)?;
                let w = count_layouts(&st, self.ctx);
                Some((w, apply_root_lead(&st, self.ctx, first_lead)?))
            })
            .max_by_key(|&(w, _)| w)
        else {
            return false;
        };
        let (pe, pw) = explicit_pins_relative_to_root(&r_st, &self.root, self.ctx);
        let r_npins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
        let tx = self.solver.begin_hint_tx();
        let pair = compress_states_by_pins(root_after, self.ctx, &[core0_after, r_after]);
        let same_fam = pair.len() == 1;
        let warm_b = budget.max(if same_fam { 500_000 } else { 400_000 });
        // Constrained-shape-first safety-play warm: when `core0_after` and `r_after` share the
        // same pin family (`same_fam`, e.g. `3-2` + `4-1` trumps), solve the tighter `r_after`
        // first so its universal safety/ruff line warms `hint_tt` directly and extends onto
        // `core0_after` in milliseconds; fall back to full joint `can_make_union` if needed.
        let mut pair_ok = false;
        if same_fam {
            let sub_tx = self.solver.begin_hint_tx();
            self.solver.reset_search_limits(Some(warm_b));
            let (rok, _) = self.solver.can_make(&r_after, self.ctx, self.target);
            if !self.solver.aborted() && rok {
                pair_ok = can_make_union_following_hints(
                    &pair,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    (warm_b / 2).max(200_000),
                );
            }
            self.solver.finish_hint_tx(sub_tx, pair_ok);
        }
        if !pair_ok {
            pair_ok = can_make_union(&pair, self.ctx, self.target, &mut self.solver, warm_b)
                == Some(true);
        }
        if !pair_ok {
            self.solver.finish_hint_tx(tx, false);
            return false;
        }
        let mut seed_pair_sh = pair[0].valid_shapes;
        let can_chunk_core = same_fam
            && r_npins <= 1
            && !self.lines[idx].has_vc_unmergeable
            && self.lines[idx]
                .combo
                .states
                .iter()
                .all(|s| explicit_pins_relative_to_root(s, &self.root, self.ctx) == (pe, pw));
        let old_states = self.lines[idx].combo.states.clone();
        let old_lb = self.lines[idx].lb();
        // Capture the true pre-upgrade UB: when called from Case B (`sweep_after == true`), `r_st`
        // was already popped from `pending_live` (decrementing `pending_layouts` by `r_w`).
        let old_ub = self.lines[idx]
            .ub()
            .saturating_add(if sweep_after { r_w } else { 0 });
        // If `unmergeable_layouts` already contains `C`-conditional exclusions, only permit
        // zero-drop upgrades (`new_combo ⊇ old_combo`), keeping `unmergeable_layouts` and `UB`
        // 100% sound and strictly monotonic without re-proving prior exclusions. For `<= 1`-pin
        // superset upgrades, allow intermediate drops up to `old_lb / 4` so full compatible sibling
        // gains are weighed before enforcing strict `new_combo.layouts > old_lb`.
        let max_drop = if self.lines[idx].has_vc_unmergeable {
            0
        } else {
            let drop_div = if r_npins <= 1 { 4 } else { 32 };
            (old_lb / drop_div).max(r_w).max(projected_gain)
        };
        let shape_b = (warm_b / 3).max(160_000);
        let keep_node_cap = warm_b.saturating_mul(6);
        let mut tx = tx;
        let mut cegis_tried = !same_fam;
        let (mut kept_root, dropped_root, dropped_w) = 'keep_scan: loop {
            let mut kept: Vec<State> = Vec::with_capacity(old_states.len() + 8);
            let mut dropped: Vec<(u128, State)> = Vec::new();
            let mut dw_sum = 0u128;
            let mut keep_spent = 0u64;
            let mut exceeded = false;
            for st in &old_states {
                if let Some(st_a) = apply_root_lead(st, self.ctx, first_lead) {
                    let sub_tx = self.solver.begin_hint_tx();
                    self.solver.reset_search_limits(Some(shape_b));
                    let whole_ok = self
                        .solver
                        .can_make_following_hints(&st_a, self.ctx, self.target);
                    keep_spent = keep_spent.saturating_add(self.solver.nodes());
                    self.solver.finish_hint_tx(sub_tx, whole_ok);
                    if whole_ok {
                        kept.push(*st);
                        continue;
                    }
                }
                if st.valid_shapes.count_ones() <= 1 || keep_spent >= keep_node_cap {
                    let dw = count_layouts(st, self.ctx);
                    dw_sum = dw_sum.saturating_add(dw);
                    if dw > 0 {
                        dropped.push((dw, *st));
                    }
                    if dw_sum > max_drop {
                        exceeded = true;
                        break;
                    }
                    continue;
                }
                let mut keep_sh = ShapeSet::EMPTY;
                // Order shapes heaviest-first so mainstream breaks lock their continuations before
                // tiny extreme corner shapes and never drop due to `keep_node_cap`.
                let mut ordered_sh: Vec<(u128, usize, State)> = st
                    .valid_shapes
                    .iter_ones()
                    .map(|si| {
                        let mut one_st = *st;
                        one_st.valid_shapes = ShapeSet::EMPTY;
                        one_st.valid_shapes.set(si);
                        one_st.propagate_forced_pins(self.ctx);
                        (count_layouts(&one_st, self.ctx), si, one_st)
                    })
                    .collect();
                ordered_sh.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for (one_w, si, one_st) in ordered_sh {
                    let ok = if keep_spent >= keep_node_cap {
                        false
                    } else {
                        apply_root_lead(&one_st, self.ctx, first_lead).is_some_and(|oa| {
                            if crate::exact_sd::can_make_union_strict_hints_with_hull(
                                std::slice::from_ref(&oa),
                                oa.valid_shapes,
                                self.ctx,
                                self.target,
                                &self.solver,
                                4_096,
                            )
                            .0
                            {
                                return true;
                            }
                            let sub_tx = self.solver.begin_hint_tx();
                            self.solver.reset_search_limits(Some(shape_b));
                            let r = self
                                .solver
                                .can_make_following_hints(&oa, self.ctx, self.target);
                            keep_spent = keep_spent.saturating_add(self.solver.nodes());
                            self.solver.finish_hint_tx(sub_tx, r);
                            r
                        })
                    };
                    if ok {
                        keep_sh.set(si);
                    } else {
                        let dw = one_w;
                        dw_sum = dw_sum.saturating_add(dw);
                        if dw > 0 {
                            dropped.push((dw, one_st));
                        }
                        if dw_sum > max_drop {
                            exceeded = true;
                            break;
                        }
                    }
                }
                if exceeded {
                    break;
                }
                if !keep_sh.is_empty() {
                    let mut kst = *st;
                    kst.valid_shapes = keep_sh;
                    kst.propagate_forced_pins(self.ctx);
                    kept.push(kst);
                }
            }
            if !exceeded { break 'keep_scan (kept, dropped, dw_sum); }
            // Counterexample-guided same-family upgrade: if `{core0, r_after}` picked a shortcut
            // failing on a counterexample shape `cex ∈ old_states`, solve `{core0, cex, r_after}`
            // jointly (a single 3-shape native `State`) to synthesize the universal safety play.
            if !cegis_tried {
                self.solver.finish_hint_tx(tx, false);
                cegis_tried = true;
                let cex_opt = dropped
                    .iter()
                    .filter(|(_, ds)| {
                        ds.valid_shapes.count_ones() == 1
                            && explicit_pins_relative_to_root(ds, &self.root, self.ctx) == (pe, pw)
                    })
                    .max_by_key(|(dw, _)| *dw)
                    .and_then(|(_, ds)| apply_root_lead(ds, self.ctx, first_lead));
                if let Some(cex_after) = cex_opt {
                    tx = self.solver.begin_hint_tx();
                    let triple = compress_states_by_pins(
                        root_after,
                        self.ctx,
                        &[core0_after, cex_after, r_after],
                    );
                    if can_make_union(
                        &triple,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        warm_b.saturating_mul(2),
                    ) == Some(true)
                    {
                        seed_pair_sh = triple[0].valid_shapes;
                        continue 'keep_scan;
                    }
                    if can_chunk_core
                        && self.try_same_family_chunked_core_upgrade(
                            idx,
                            first_lead,
                            pe,
                            pw,
                            seed_pair_sh,
                            &r_st,
                            r_w,
                            warm_b,
                            old_lb,
                            sweep_after,
                            tx,
                        )
                    {
                        return true;
                    }
                    self.solver.finish_hint_tx(tx, false);
                }
                return false;
            }
            if can_chunk_core
                && self.try_same_family_chunked_core_upgrade(
                    idx,
                    first_lead,
                    pe,
                    pw,
                    seed_pair_sh,
                    &r_st,
                    r_w,
                    warm_b,
                    old_lb,
                    sweep_after,
                    tx,
                )
            {
                return true;
            }
            self.solver.finish_hint_tx(tx, false);
            return false;
        };
        kept_root.push(r_st);
        let mut extra_added: Vec<State> = Vec::new();
        let mut added_w = r_w;
        let sib_tx = self.solver.begin_hint_tx();
        // Harvest sibling uncovered shapes of `(pe, pw)` that already pass the upgraded hints
        // whenever `dropped_w >= r_w`, on same-family superset upgrades, or from a pin sweep.
        if added_w <= dropped_w || same_fam || !sweep_after {
            if r_npins <= 2 {
                let live_sh = self.root.valid_shapes.and_not(self.dead_shapes);
                let mut sibs: Vec<(u128, State, State)> = Vec::new();
                for si in live_sh.iter_ones() {
                    if r_st.valid_shapes.contains(si) {
                        continue;
                    }
                    let mut one = ShapeSet::EMPTY;
                    one.set(si);
                    let Some(cand) =
                        build_state_with_explicit_pins(&self.root, self.ctx, one, &pe, &pw)
                    else {
                        continue;
                    };
                    let uncov = uncovered_weight_vs_combo(
                        &self.root,
                        self.ctx,
                        &cand,
                        &self.lines[idx].combo,
                    );
                    if uncov == 0 {
                        continue;
                    }
                    if let Some(ca) = apply_root_lead(&cand, self.ctx, first_lead) {
                        sibs.push((uncov, cand, ca));
                    }
                }
                sibs.sort_by_key(|x| std::cmp::Reverse(x.0));
                let sib_cap = if same_fam { warm_b.saturating_mul(2) } else { warm_b };
                let sib_tot_cap = warm_b.saturating_mul(8);
                let sib_b = if same_fam { shape_b } else { shape_b / 2 };
                let mut sib_fail_nodes = 0u64;
                let mut sib_tot_nodes = 0u64;
                for (uncov, cand, ca) in sibs {
                    let ok = if crate::exact_sd::can_make_union_strict_hints_with_hull(
                        std::slice::from_ref(&ca),
                        ca.valid_shapes,
                        self.ctx,
                        self.target,
                        &self.solver,
                        4_096,
                    )
                    .0
                    {
                        true
                    } else if sib_fail_nodes < sib_cap && sib_tot_nodes < sib_tot_cap {
                        let sub_tx = self.solver.begin_hint_tx();
                        self.solver.reset_search_limits(Some(sib_b));
                        let r = self
                            .solver
                            .can_make_following_hints(&ca, self.ctx, self.target);
                        let sn = self.solver.nodes();
                        sib_tot_nodes = sib_tot_nodes.saturating_add(sn);
                        if !r {
                            sib_fail_nodes = sib_fail_nodes.saturating_add(sn);
                        }
                        self.solver.finish_hint_tx(sub_tx, r);
                        r
                    } else {
                        false
                    };
                    if ok {
                        for piece in subtract_combo_from_state(
                            &self.root,
                            self.ctx,
                            &cand,
                            &self.lines[idx].combo,
                        ) {
                            let pw_c = count_layouts(&piece, self.ctx);
                            if pw_c > 0 {
                                kept_root.push(piece);
                                extra_added.push(piece);
                            }
                        }
                        added_w = added_w.saturating_add(uncov);
                    }
                }
            }
        }
        if added_w <= dropped_w {
            self.solver.finish_hint_tx(sib_tx, false);
            if can_chunk_core
                && self.try_same_family_chunked_core_upgrade(
                    idx,
                    first_lead,
                    pe,
                    pw,
                    seed_pair_sh,
                    &r_st,
                    r_w,
                    warm_b,
                    old_lb,
                    sweep_after,
                    tx,
                )
            {
                return true;
            }
            self.solver.finish_hint_tx(tx, false);
            return false;
        }
        let mut dropped_root = dropped_root;
        let mut dropped_w = dropped_w;
        let certify_roots = |roots: &[State], solver: &mut Solver, vb: u64| -> bool {
            let after: Vec<State> = roots
                .iter()
                .filter_map(|s| apply_root_lead(s, self.ctx, first_lead))
                .collect();
            if after.len() != roots.len() {
                return false;
            }
            let mut tc = compress_states_by_pins(root_after, self.ctx, &after);
            compress_union_states(&mut tc);
            let eff_vb = vb.saturating_mul(if tc.len() == 1 { 3 } else { 2 });
            {
                let mut hull = ShapeSet::EMPTY;
                for s in &tc {
                    hull = hull.or(s.valid_shapes);
                }
                let ext_tx = solver.begin_hint_tx();
                let mut locked = LockedHintSet::new();
                let (e_ok, _) = extend_strict_hints_with_hull(
                    &tc,
                    hull,
                    &mut locked,
                    self.ctx,
                    self.target,
                    solver,
                    eff_vb,
                    (eff_vb / 8).max(80_000),
                    4,
                );
                solver.finish_hint_tx(ext_tx, e_ok);
                if e_ok {
                    return true;
                }
            }
            if can_make_union_following_hints(&tc, self.ctx, self.target, solver, eff_vb) {
                return true;
            }
            // For compact 1-state or 2-state native PartitionTT unions (e.g. a full `3-2 + 4-1 + 1-4`
            // safety-play superset), solve `tc` jointly when an unhinted branch caused `follow_hints`
            // to split across shapes: synthesizes and certifies the unified strategy in one pass!
            tc.len() <= 2 && can_make_union(&tc, self.ctx, self.target, solver, vb) == Some(true)
        };
        if certify_roots(&kept_root, &mut self.solver, warm_b) {
            self.solver.finish_hint_tx(sib_tx, true);
        } else {
            let mut salvaged = false;
            // Secondary-pin sliver salvage: when tiny auxiliary pin states in `old_states` cause a
            // large `<= 1`-pin superset upgrade (e.g. `3-2` -> `3-2 + 4-1 + 1-4`) to fail or abort
            // multi-state verification, return only those tiny auxiliary states to `pending_live`
            // (preserving exact UB) while keeping the unified core + sibling superset!
            let old_kept_len = kept_root.len().saturating_sub(1 + extra_added.len());
            let try_drop_secondary =
                |roots: &[State], old_len: usize, add_w: u128, drop_w: u128| {
                    if self.lines[idx].has_vc_unmergeable || r_npins > 1 {
                        return None;
                    }
                    let mut core = Vec::with_capacity(roots.len());
                    let mut sec_drop = Vec::new();
                    let mut sec_w = 0u128;
                    for (i, &st) in roots.iter().enumerate() {
                        if i < old_len {
                            let kp = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                            if kp != (pe, pw) && kp != (s0_pe, s0_pw) {
                                let sw = count_layouts(&st, self.ctx);
                                sec_w = sec_w.saturating_add(sw);
                                if sw > 0 {
                                    sec_drop.push((sw, st));
                                }
                                continue;
                            }
                        }
                        core.push(st);
                    }
                    if core.len() < roots.len() && add_w > drop_w.saturating_add(sec_w) {
                        Some((core, sec_drop, sec_w))
                    } else {
                        None
                    }
                };
            if let Some((core_kept, sec_dropped, sec_w)) =
                try_drop_secondary(&kept_root, old_kept_len, added_w, dropped_w)
            {
                if certify_roots(&core_kept, &mut self.solver, warm_b) {
                    self.solver.finish_hint_tx(sib_tx, true);
                    kept_root = core_kept;
                    dropped_w = dropped_w.saturating_add(sec_w);
                    dropped_root.extend(sec_dropped);
                    salvaged = true;
                }
            }
            // Heavy-prefix sibling salvage: `extra_added` is sorted heaviest-first, so if a single
            // tail corner shape prevented `certify_roots`, keep the heaviest half before dropping all.
            if !salvaged && extra_added.len() >= 2 {
                let half = extra_added.len() / 2;
                let base_len = kept_root.len() - extra_added.len();
                let pref_w: u128 = extra_added[..half]
                    .iter()
                    .map(|s| count_layouts(s, self.ctx))
                    .sum();
                if r_w.saturating_add(pref_w) > dropped_w
                    && certify_roots(&kept_root[..base_len + half], &mut self.solver, warm_b)
                {
                    self.solver.finish_hint_tx(sib_tx, true);
                    kept_root.truncate(base_len + half);
                    extra_added.truncate(half);
                    salvaged = true;
                }
            }
            if !salvaged {
                self.solver.finish_hint_tx(sib_tx, false);
                if !extra_added.is_empty() {
                    kept_root.truncate(kept_root.len() - extra_added.len());
                    extra_added.clear();
                    if r_w > dropped_w && certify_roots(&kept_root, &mut self.solver, warm_b) {
                        salvaged = true;
                    } else if let Some((core_kept, sec_dropped, _)) =
                        try_drop_secondary(&kept_root, old_kept_len, r_w, dropped_w)
                    {
                        if certify_roots(&core_kept, &mut self.solver, warm_b) {
                            kept_root = core_kept;
                            dropped_root.extend(sec_dropped);
                            salvaged = true;
                        }
                    }
                }
            }
            if !salvaged {
                if can_chunk_core
                    && self.try_same_family_chunked_core_upgrade(
                        idx,
                        first_lead,
                        pe,
                        pw,
                        seed_pair_sh,
                        &r_st,
                        r_w,
                        warm_b,
                        old_lb,
                        sweep_after,
                        tx,
                    )
                {
                    return true;
                }
                self.solver.finish_hint_tx(tx, false);
                return false;
            }
        }
        let mut new_combo = SingleDummyCombination {
            layouts: 0,
            prob_pct: 0.0,
            leads: self.lines[idx].combo.leads.clone(),
            states: Vec::new(),
            clauses: Vec::new(),
        };
        insert_merged_states_into_combo(
            &self.root,
            self.ctx,
            self.total_layouts,
            &mut new_combo,
            &kept_root,
        );
        if new_combo.layouts <= old_lb {
            self.solver.finish_hint_tx(tx, false);
            return false;
        }
        // If a single-state unpinned core upgrade gained only a small slice (`< old_lb / 8`) while
        // substantial uncovered weight remains (e.g. a universal safety play absorbed 1 `4-1` shape
        // instead of the full `3-2 ∪ 4-1 ∪ 1-4` core), try escalating multi-shape core synthesis
        // to harvest all major breaks in one pass; keep the standard `new_combo` if not strictly larger.
        let std_gain = new_combo.layouts.saturating_sub(old_lb);
        if can_chunk_core
            && old_states.len() == 1
            && std_gain.saturating_mul(8) < old_lb
            && self.total_layouts.saturating_sub(new_combo.layouts) > old_lb / 6
            && self.try_same_family_chunked_core_upgrade(
                idx,
                first_lead,
                pe,
                pw,
                seed_pair_sh,
                &r_st,
                r_w,
                warm_b,
                new_combo.layouts,
                sweep_after,
                tx,
            )
        {
            return true;
        }
        self.solver.finish_hint_tx(tx, true);
        self.lines[idx].combo = new_combo;
        self.lines[idx].vc_pruned_moves.clear();
        self.solver
            .drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
        self.lines[idx].subtract_from_pending(&self.root, self.ctx, &r_st);
        for ea in &extra_added {
            self.lines[idx].subtract_from_pending(&self.root, self.ctx, ea);
        }
        let ret_b = self.cfg.initial_leaf_budget.max(300_000);
        for (dw, dst) in dropped_root {
            let (dpe, dpw) = explicit_pins_relative_to_root(&dst, &self.root, self.ctx);
            if let Some(pb) = self.lines[idx].swept_pins.get_mut(&(dpe, dpw)) {
                if *pb == u64::MAX {
                    *pb = warm_b;
                }
            }
            // Every `ea ∈ extra_added` was subtracted from `pending` above and `r_st` was popped
            // on entry (both disjoint from `old_combo`), so returning `dst ⊆ old_combo \ new_combo`
            // keeps `combo.layouts + pending_layouts` (`UB`) exact and unchanged!
            self.lines[idx].push_item(1, dw, ret_b, dst);
        }
        debug_assert_eq!(self.lines[idx].ub(), old_ub);
        if sweep_after {
            self.sweep_pin_with_hints(idx, pe, pw, warm_b, true, true, true);
        }
        true
    }

    /// Escalating single-`State` multi-shape core synthesis and chunked certification for
    /// same-family `<= 1`-pin upgrades. Caller passes an active hint transaction `tx` (already
    /// warmed on `seed_sh ⊇ r_st.valid_shapes`); on `true` the upgraded line and `tx` are
    /// committed (with exact `UB` preservation), and on `false` `tx` is left intact so the caller
    /// can fall back to the general multi-state upgrade path.
    #[allow(clippy::too_many_arguments)]
    fn try_same_family_chunked_core_upgrade(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        pe: [u16; 4],
        pw: [u16; 4],
        seed_sh: ShapeSet,
        r_st: &State,
        r_w: u128,
        warm_b: u64,
        min_beat_lb: u128,
        sweep_after: bool,
        tx: (usize, usize),
    ) -> bool {
        debug_assert!(!self.lines[idx].has_vc_unmergeable);
        let prev_fail = self.lines[idx].core_synth_fail_budget;
        if prev_fail > 0 && warm_b < prev_fail.saturating_mul(2) {
            return false;
        }
        let old_lb = self.lines[idx].lb().max(min_beat_lb);
        let old_ub = self.lines[idx]
            .ub()
            .saturating_add(if sweep_after { r_w } else { 0 });

        // Rank all DD-live shapes of `(pe, pw)` heaviest-first, skipping O(1) cached DD losses.
        let live_sh = self.root.valid_shapes.and_not(self.dead_shapes);
        let lead_key = first_lead;
        let mut ranked: Vec<(bool, u128, usize)> = Vec::new();
        let mut max_possible = 0u128;
        #[cfg(not(target_arch = "wasm32"))]
        let mut par_dd_cands: Vec<(usize, u128, State)> = Vec::new();
        #[cfg(not(target_arch = "wasm32"))]
        let use_par_dd = parallel_phase_a::is_parallel();
        for si in live_sh.iter_ones() {
            let mut one = ShapeSet::EMPTY;
            one.set(si);
            let Some(st) = build_state_with_explicit_pins(&self.root, self.ctx, one, &pe, &pw)
            else {
                continue;
            };
            let Some(probe) = apply_root_lead(&st, self.ctx, first_lead) else {
                continue;
            };
            // On conflict-constrained branches (`!forbidden.is_empty()`), include only shapes
            // completely disjoint from `D` so the single-`State` core preserves `C ∩ D = ∅`.
            let w = count_layouts(&st, self.ctx);
            if w == 0 {
                continue;
            }
            if !self.lines[idx].forbidden.is_empty() {
                let mut rem_f = vec![st];
                for f in &self.lines[idx].forbidden {
                    let mut nxt = Vec::new();
                    for p in rem_f {
                        nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, f));
                    }
                    rem_f = nxt;
                    if rem_f.is_empty() {
                        break;
                    }
                }
                let allowed_w: u128 = rem_f.iter().map(|p| count_layouts(p, self.ctx)).sum();
                if allowed_w < w {
                    continue;
                }
            }
            let cached_dead = !seed_sh.contains(si)
                && self
                    .lead_shape_dd_losses
                    .get(&(lead_key, si))
                    .is_some_and(|losses| {
                        losses.iter().any(|&(ew, ww)| {
                            (0..4).all(|s| {
                                (ew[s] & probe.pinned_e[s]) == probe.pinned_e[s]
                                    && (ww[s] & probe.pinned_w[s]) == probe.pinned_w[s]
                            })
                        })
                    });
            if cached_dead {
                continue;
            }
            // Fast dual-polarity concrete DD filter (~0.02ms/shape): drops shapes with a proven
            // DD-losing witness (caching the witness), and defers DD-aborted shapes behind proven
            // dual-witness DD winners so unverified shapes never poison Stage 1 prefix doubling.
            let mut dd_aborted = false;
            if !seed_sh.contains(si) {
                #[cfg(not(target_arch = "wasm32"))]
                if use_par_dd {
                    par_dd_cands.push((si, w, probe));
                    continue;
                }
                match core_dd_screen(&mut self.dd_concrete, &probe, si, self.ctx, self.target) {
                    CoreDdResult::Clean => {}
                    CoreDdResult::Aborted => dd_aborted = true,
                    CoreDdResult::Failed(lw) => {
                        self.record_dd_loss_witness(lead_key, si, lw);
                        continue;
                    }
                }
            }
            max_possible = max_possible.saturating_add(w);
            ranked.push((dd_aborted, w, si));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if !par_dd_cands.is_empty() {
            let outs = parallel_phase_a::run_core_dd_batch(&par_dd_cands, self.ctx, self.target);
            for ((si, w, _), out) in par_dd_cands.into_iter().zip(outs) {
                match out {
                    CoreDdResult::Clean => {
                        max_possible = max_possible.saturating_add(w);
                        ranked.push((false, w, si));
                    }
                    CoreDdResult::Aborted => {
                        max_possible = max_possible.saturating_add(w);
                        ranked.push((true, w, si));
                    }
                    CoreDdResult::Failed(lw) => {
                        self.record_dd_loss_witness(lead_key, si, lw);
                    }
                }
            }
        }
        if max_possible <= old_lb || ranked.len() <= seed_sh.count_ones() as usize {
            return false;
        }
        ranked.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let n_clean = ranked
            .iter()
            .take_while(|&&(ab, _, _)| !ab)
            .count()
            .max(1);

        let build_after = |shapes: ShapeSet| -> Option<State> {
            let st = build_state_with_explicit_pins(&self.root, self.ctx, shapes, &pe, &pw)?;
            apply_root_lead(&st, self.ctx, first_lead)
        };

        let core_tx = self.solver.begin_hint_tx();
        let synth_b = warm_b.saturating_mul(2).max(1_000_000);
        let mut cert_sh = ShapeSet::EMPTY;
        let mut cert_w: u128 = 0;
        for &(_, w, si) in &ranked {
            if seed_sh.contains(si) {
                cert_sh.set(si);
                cert_w = cert_w.saturating_add(w);
            }
        }
        if cert_sh != seed_sh && !cert_sh.is_empty() {
            // Re-verify `cert_sh` if any seed shape was excluded by `forbidden`.
            if build_after(cert_sh).is_none() {
                self.solver.finish_hint_tx(core_tx, false);
                return false;
            }
        }

        let mut cert_nodes: u64 = 0;
        let try_synth =
            |shapes: ShapeSet, solver: &mut Solver, b: u64, out_nodes: &mut u64| -> bool {
                let Some(cand_a) = build_after(shapes) else {
                    return false;
                };
                let step_tx = solver.begin_hint_tx();
                solver.reset_search_limits(Some(b));
                let (ok, _) = solver.can_make(&cand_a, self.ctx, self.target);
                let won = ok && !solver.aborted();
                if won {
                    *out_nodes = solver.nodes();
                }
                solver.finish_hint_tx(step_tx, won);
                won
            };
        let try_follow = |shapes: ShapeSet, solver: &mut Solver, b: u64| -> (bool, u64, bool) {
            let Some(cand_a) = build_after(shapes) else {
                return (false, 0, false);
            };
            let step_tx = solver.begin_hint_tx();
            solver.reset_search_limits(Some(b));
            let ok = solver.can_make_following_hints(&cand_a, self.ctx, self.target);
            let used = solver.nodes();
            let retryable = solver.last_hint_restricted() || solver.aborted();
            solver.finish_hint_tx(step_tx, ok);
            (ok, used, retryable)
        };

        // Stage 1: Doubling multi-shape core synthesis (`8 -> 16 -> 32 -> 64 -> ...`).
        // Solving the heaviest shapes jointly in one native `State` forces the strategy to handle
        // every mainstream trump and side-suit break simultaneously (guided by `pair`'s hints).
        let prefix_with_cert = |n: usize, base: ShapeSet, base_w: u128| -> (ShapeSet, u128) {
            let mut sh = base;
            let mut w = base_w;
            for &(_, sw, si) in &ranked[..n.min(n_clean)] {
                if !sh.contains(si) {
                    sh.set(si);
                    w = w.saturating_add(sw);
                }
            }
            (sh, w)
        };
        let mut last_ok_k = 0usize;
        let mut k = 8usize;
        loop {
            let kk = k.min(n_clean);
            let (cand_sh, cand_w) = prefix_with_cert(kk, cert_sh, cert_w);
            if cand_sh != cert_sh {
                if !try_synth(cand_sh, &mut self.solver, synth_b, &mut cert_nodes) {
                    // Logarithmic binary search in `(last_ok_k, kk)` (at most 3 probes) to capture
                    // the maximal compatible heavy-shape prefix right up to the first outlier.
                    if last_ok_k >= 8 {
                        let (mut lo, mut hi) = (last_ok_k, kk);
                        while hi > lo + 2 {
                            let mid = (lo + hi) / 2;
                            let (m_sh, m_w) = prefix_with_cert(mid, cert_sh, cert_w);
                            if m_sh == cert_sh
                                || try_synth(m_sh, &mut self.solver, synth_b, &mut cert_nodes)
                            {
                                cert_sh = m_sh;
                                cert_w = m_w;
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                    }
                    break;
                }
                cert_sh = cand_sh;
                cert_w = cand_w;
            }
            last_ok_k = kk;
            if kk >= n_clean {
                break;
            }
            k = k.saturating_mul(2);
        }

        // Stage 2: Heaviest-first decomposable O(1)-per-shape locked-domain extension across all
        // remaining DD-live shapes (with targeted `can_make` adaptation + re-lock when a heavy
        // shape requires revising a locked hint, and full `try_follow` fallback if `cert_sh` used
        // private-pin quick-tricks not lockable via `public_hull_quick_tricks_makes`).
        // By the monotone locked-domain theorem, every accepted `si` freezes all public strategy
        // keys consulted on `cert_sh` and prior shapes while filling only fresh unlocked show-out
        // slots, certifying `cert_sh` under ONE single public strategy (zero strategy fusion) in
        // ~10-100x fewer nodes than re-solving `cert_sh | add` per candidate shape!
        let rem: Vec<(u128, usize)> = ranked
            .into_iter()
            .filter_map(|(_, w, si)| (!cert_sh.contains(si)).then_some((w, si)))
            .collect();
        let mut full_hull = cert_sh;
        for &(_, si) in &rem {
            full_hull.set(si);
        }
        let mut rem_left: u128 = rem.iter().map(|&(w, _)| w).sum();
        let min_ext_b = cert_nodes.saturating_add(cert_nodes / 2).min(synth_b);
        let chunk_b = warm_b.max(400_000).max(min_ext_b);
        let one_b = (warm_b / 2).max(250_000).max(min_ext_b);
        let ext_fill_b = one_b;
        let fail_cap = synth_b.saturating_mul(4);
        let tot_cap = synth_b.saturating_mul(16);
        let resynth_cap = synth_b.saturating_mul(5);
        let mut fail_nodes = 0u64;
        let mut tot_nodes = 0u64;
        let mut resynth_nodes = 0u64;

        let mut core_locked = LockedHintSet::new();
        let mut core_locked_ok = if !rem.is_empty() && !cert_sh.is_empty() {
            if let Some(cert_a) = build_after(cert_sh) {
                let (lok, lused) = extend_strict_hints_with_hull(
                    std::slice::from_ref(&cert_a),
                    full_hull,
                    &mut core_locked,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    synth_b,
                    ext_fill_b,
                    2,
                );
                tot_nodes = tot_nodes.saturating_add(lused);
                lok
            } else {
                false
            }
        } else {
            false
        };

        if core_locked_ok {
            // Strictly heaviest-first locked-domain extension: tries zero-fill -> unlocked-slot
            // fill -> single-shape necessary-condition screen + `try_synth` rewrite in descending
            // weight order, so a tiny tail shape never locks out a heavier multi-break adaptation!
            for (idx_r, &(w, si)) in rem.iter().enumerate() {
                if fail_nodes >= fail_cap
                    || tot_nodes >= tot_cap
                    || cert_w.saturating_add(rem_left) <= old_lb
                {
                    break;
                }
                rem_left = rem_left.saturating_sub(w);
                let mut one = ShapeSet::EMPTY;
                one.set(si);
                let Some(st_a) = build_after(one) else {
                    continue;
                };
                let (ok, used, retryable) = if core_locked_ok {
                    // Single call handles both zero-fill fast path (when all hints already exist)
                    // and monotone unlocked-slot filling (when `si` reveals a new show-out).
                    let (e_ok, e_nodes) = extend_strict_hints_with_hull(
                        std::slice::from_ref(&st_a),
                        full_hull,
                        &mut core_locked,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        ext_fill_b.saturating_mul(2),
                        ext_fill_b,
                        2,
                    );
                    (e_ok, e_nodes, true)
                } else {
                    let mut cand_sh = cert_sh;
                    cand_sh.set(si);
                    try_follow(cand_sh, &mut self.solver, one_b)
                };
                tot_nodes = tot_nodes.saturating_add(used);
                if ok {
                    cert_sh.set(si);
                    cert_w = cert_w.saturating_add(w);
                    continue;
                }
                if retryable
                    && resynth_nodes < resynth_cap
                    && fail_nodes < fail_cap
                    && tot_nodes < tot_cap
                    && w.saturating_mul(160) >= old_lb.max(cert_w)
                {
                    // Necessary-condition screen: if `st_a` alone is unconditionally unwinnable,
                    // `cert_sh | {si}` is impossible — skip multi-shape `try_synth` and preserve
                    // `resynth_cap` for genuinely winnable shapes needing hint adaptation.
                    let solo_tx = self.solver.begin_hint_tx();
                    self.solver.reset_search_limits(Some(one_b));
                    let (solo_ok, _) = self.solver.can_make(&st_a, self.ctx, self.target);
                    let solo_ab = self.solver.aborted();
                    let solo_used = self.solver.nodes();
                    self.solver.finish_hint_tx(solo_tx, false);
                    tot_nodes = tot_nodes.saturating_add(solo_used);
                    if !solo_ok && !solo_ab {
                        fail_nodes = fail_nodes.saturating_add(solo_used);
                        continue;
                    }
                    let mut cand_sh = cert_sh;
                    cand_sh.set(si);
                    let s_ok = try_synth(cand_sh, &mut self.solver, synth_b, &mut cert_nodes);
                    let rnodes = self.solver.nodes();
                    resynth_nodes = resynth_nodes.saturating_add(rnodes);
                    tot_nodes = tot_nodes.saturating_add(rnodes);
                    if s_ok {
                        cert_sh = cand_sh;
                        cert_w = cert_w.saturating_add(w);
                        if idx_r + 1 < rem.len() {
                            core_locked = LockedHintSet::new();
                            core_locked_ok = if let Some(cert_a) = build_after(cert_sh) {
                                let (lok, lused) = extend_strict_hints_with_hull(
                                    std::slice::from_ref(&cert_a),
                                    full_hull,
                                    &mut core_locked,
                                    self.ctx,
                                    self.target,
                                    &mut self.solver,
                                    synth_b,
                                    ext_fill_b,
                                    2,
                                );
                                tot_nodes = tot_nodes.saturating_add(lused);
                                lok
                            } else {
                                false
                            };
                        }
                    } else {
                        fail_nodes = fail_nodes.saturating_add(rnodes);
                    }
                } else {
                    fail_nodes = fail_nodes.saturating_add(used);
                }
            }
        } else {
        'grow: for chunk in rem.chunks(8) {
            if fail_nodes >= fail_cap
                || tot_nodes >= tot_cap
                || cert_w.saturating_add(rem_left) <= old_lb
            {
                break;
            }
            if chunk.len() >= 2 {
                let mut cand_sh = cert_sh;
                let mut add_w = 0u128;
                for &(w, si) in chunk {
                    cand_sh.set(si);
                    add_w = add_w.saturating_add(w);
                }
                let (ok, used, _) = try_follow(cand_sh, &mut self.solver, chunk_b);
                tot_nodes = tot_nodes.saturating_add(used);
                if ok {
                    cert_sh = cand_sh;
                    cert_w = cert_w.saturating_add(add_w);
                    rem_left = rem_left.saturating_sub(add_w);
                    continue;
                }
                // Charge only a fraction of exploratory 8-batch probes against `fail_cap` so
                // one outlier shape per batch doesn't halt per-shape harvesting prematurely.
                fail_nodes = fail_nodes.saturating_add(used / 3);
            }
            for sub in chunk.chunks(4) {
                if sub.len() >= 2
                    && chunk.len() > 4
                    && fail_nodes < fail_cap
                    && tot_nodes < tot_cap
                {
                    let mut sub_sh = cert_sh;
                    let mut sub_w = 0u128;
                    for &(w, si) in sub {
                        sub_sh.set(si);
                        sub_w = sub_w.saturating_add(w);
                    }
                    let (ok, used, _) = try_follow(sub_sh, &mut self.solver, chunk_b);
                    tot_nodes = tot_nodes.saturating_add(used);
                    if ok {
                        cert_sh = sub_sh;
                        cert_w = cert_w.saturating_add(sub_w);
                        rem_left = rem_left.saturating_sub(sub_w);
                        continue;
                    }
                    fail_nodes = fail_nodes.saturating_add(used / 3);
                }
                for &(w, si) in sub {
                    if fail_nodes >= fail_cap
                        || tot_nodes >= tot_cap
                        || cert_w.saturating_add(rem_left) <= old_lb
                    {
                        break 'grow;
                    }
                    rem_left = rem_left.saturating_sub(w);
                    let mut cand_sh = cert_sh;
                    cand_sh.set(si);
                    let (mut ok, used, retryable) = try_follow(cand_sh, &mut self.solver, one_b);
                    tot_nodes = tot_nodes.saturating_add(used);
                    if !ok
                        && retryable
                        && resynth_nodes < resynth_cap
                        && fail_nodes < fail_cap
                        && tot_nodes < tot_cap
                        && w.saturating_mul(160) >= old_lb.max(cert_w)
                    {
                        ok = try_synth(cand_sh, &mut self.solver, synth_b, &mut cert_nodes);
                        let rnodes = self.solver.nodes();
                        resynth_nodes = resynth_nodes.saturating_add(rnodes);
                        tot_nodes = tot_nodes.saturating_add(rnodes);
                        if !ok {
                            fail_nodes = fail_nodes.saturating_add(rnodes);
                        }
                    } else if !ok {
                        fail_nodes = fail_nodes.saturating_add(used);
                    }
                    if ok {
                        cert_sh = cand_sh;
                        cert_w = cert_w.saturating_add(w);
                    }
                }
            }
        }
        }

        if cert_w <= old_lb {
            self.lines[idx].core_synth_fail_budget = warm_b;
            self.solver.finish_hint_tx(core_tx, false);
            return false;
        }
        let Some(core_root) =
            build_state_with_explicit_pins(&self.root, self.ctx, cert_sh, &pe, &pw)
        else {
            self.solver.finish_hint_tx(core_tx, false);
            return false;
        };
        let mut new_combo = SingleDummyCombination {
            layouts: 0,
            prob_pct: 0.0,
            leads: self.lines[idx].combo.leads.clone(),
            states: Vec::new(),
            clauses: Vec::new(),
        };
        insert_merged_states_into_combo(
            &self.root,
            self.ctx,
            self.total_layouts,
            &mut new_combo,
            std::slice::from_ref(&core_root),
        );
        if new_combo.layouts <= old_lb {
            self.lines[idx].core_synth_fail_budget = warm_b;
            self.solver.finish_hint_tx(core_tx, false);
            return false;
        }
        self.lines[idx].core_synth_fail_budget = 0;

        // Exact disjoint redistribution: `old_combo \ new_combo` returns to `pending_live`, while
        // `new_combo` is subtracted from `pending_live` (and any unabsorbed piece of popped `r_st`
        // returns too), keeping `LB + pending == UB` bit-for-bit identical to `old_ub`!
        let mut returned: Vec<(u128, State)> = Vec::new();
        for old_st in &self.lines[idx].combo.states {
            for dst in subtract_combo_from_state(&self.root, self.ctx, old_st, &new_combo) {
                let dw = count_layouts(&dst, self.ctx);
                if dw > 0 {
                    returned.push((dw, dst));
                }
            }
        }
        if sweep_after {
            for rst_rem in subtract_combo_from_state(&self.root, self.ctx, r_st, &new_combo) {
                let rw = count_layouts(&rst_rem, self.ctx);
                if rw > 0 {
                    returned.push((rw, rst_rem));
                }
            }
        }

        self.solver.finish_hint_tx(core_tx, true);
        self.solver.finish_hint_tx(tx, true);
        self.lines[idx].combo = new_combo;
        self.lines[idx].vc_pruned_moves.clear();
        self.solver
            .drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
        self.lines[idx].subtract_from_pending(&self.root, self.ctx, &core_root);
        let ret_b = self.cfg.initial_leaf_budget.max(300_000);
        for (dw, dst) in returned {
            let (dpe, dpw) = explicit_pins_relative_to_root(&dst, &self.root, self.ctx);
            if let Some(pb) = self.lines[idx].swept_pins.get_mut(&(dpe, dpw)) {
                if *pb == u64::MAX {
                    *pb = warm_b;
                }
            }
            self.lines[idx].push_item(1, dw, ret_b, dst);
        }
        debug_assert_eq!(self.lines[idx].ub(), old_ub);
        if sweep_after {
            self.sweep_pin_with_hints(idx, pe, pw, warm_b, true, true, true);
        }
        true
    }

    fn probe_witness_merge_tier(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        root_after: &State,
        r_after: &State,
        win_w: Option<([SuitMask; 4], [SuitMask; 4])>,
        budget: u64,
    ) -> u8 {
        let Some((ew0, ww0)) = win_w else {
            return 0;
        };
        let orig_sh = [
            ew0[0].count_ones() as u8 + r_after.played_e[0],
            ew0[1].count_ones() as u8 + r_after.played_e[1],
            ew0[2].count_ones() as u8 + r_after.played_e[2],
            ew0[3].count_ones() as u8 + r_after.played_e[3],
        ];
        let Ok(sidx) = self.ctx.shapes.binary_search(&orig_sh) else {
            return 0;
        };
        let mut one_sh = ShapeSet::EMPTY;
        one_sh.set(sidx);
        let mut c_pe = [0u16; 4];
        let mut c_pw = [0u16; 4];
        for s in 0..4 {
            c_pe[s] = ew0[s] & root_after.floating[s];
            c_pw[s] = ww0[s] & root_after.floating[s];
        }
        let Some(conc_after) =
            build_state_with_explicit_pins(root_after, self.ctx, one_sh, &c_pe, &c_pw)
        else {
            return 0;
        };
        let mut l_conc: Vec<State> = self.lines[idx]
            .combo
            .states
            .iter()
            .filter_map(|s| apply_root_lead(s, self.ctx, first_lead))
            .collect();
        l_conc.push(conc_after);
        let l_conc_c = compress_states_by_pins(root_after, self.ctx, &l_conc);
        if can_make_union(
            &l_conc_c,
            self.ctx,
            self.target,
            &mut self.solver,
            budget,
        ) == Some(true)
        {
            2
        } else {
            0
        }
    }

    /// Strict-dominance-only root pruning (Principle 8):
    /// Discards root line `B` ONLY if some other root line `A` has `LB(A) > LB(B)` AND
    /// every layout in `Covered(B) ∪ Pending(B)` is already covered by `Covered(A)`.
    fn run_root_strict_dominance_pass(&mut self) {
        if self.lines.len() <= 1 {
            return;
        }
        let n = self.lines.len();
        let mut dominated = vec![false; n];
        for b in 0..n {
            let lb_b = self.lines[b].lb();
            for a in 0..n {
                if a == b || dominated[a] {
                    continue;
                }
                let same_lead = self.lines[b].root_lead == self.lines[a].root_lead;
                if self.lines[b].ub() > self.lines[a].lb() {
                    // Quick necessary condition: if `B` could still exceed `A`'s proven count,
                    // `Covered(B) ∪ Pending(B)` cannot be a subset of `Covered(A)`.
                    continue;
                }
                // Exact branch-and-bound pruning for same-lead `(C, D, U)` conflict branches:
                // if `B` is a conflict-excluded branch (`!B.forbidden.is_empty()`) sharing `A`'s
                // opening lead and `UB(B) <= LB(A)`, `B` can never beat `A` on that opening lead
                // (on exact `LB(A) == LB(B) == UB(B)` ties, keep the unforbidden or earlier line).
                if same_lead
                    && !self.lines[b].forbidden.is_empty()
                    && (self.lines[a].lb() > lb_b
                        || self.lines[a].forbidden.is_empty()
                        || self.lines[a].id < self.lines[b].id)
                {
                    dominated[b] = true;
                    self.strictly_pruned_count += 1;
                    break;
                }
                let same_lead_tie_clone = same_lead
                    && self.lines[a].lb() == lb_b
                    && (self.lines[a].forbidden.len() < self.lines[b].forbidden.len()
                        || (self.lines[a].forbidden.len() == self.lines[b].forbidden.len()
                            && self.lines[a].id < self.lines[b].id));
                if self.lines[a].lb() < lb_b
                    || (self.lines[a].lb() == lb_b && !same_lead_tie_clone)
                {
                    continue;
                }
                // Cross-lead strict dominance (`DD_live(lead_B) ⊆ Covered(A)`) requires that every
                // layout excluded from `Covered(B) ∪ Pending(B)` is unconditionally DD-dead after
                // `lead_B` (no `forbidden` branch exclusions and no `C_B`-conditional `V_C` drops).
                if !same_lead
                    && (!self.lines[b].forbidden.is_empty() || self.lines[b].has_vc_unmergeable)
                {
                    continue;
                }
                let combo_a = &self.lines[a].combo;
                let all_covered_sub = self.lines[b]
                    .combo
                    .states
                    .iter()
                    .all(|st| uncovered_weight_vs_combo(&self.root, self.ctx, st, combo_a) == 0);
                if !all_covered_sub {
                    continue;
                }
                let all_live_sub = self.lines[b]
                    .pending_live
                    .iter()
                    .all(|it| uncovered_weight_vs_combo(&self.root, self.ctx, &it.state, combo_a) == 0);
                if !all_live_sub {
                    continue;
                }
                let all_dead_sub = self.lines[b]
                    .pending_dead
                    .iter()
                    .all(|it| uncovered_weight_vs_combo(&self.root, self.ctx, &it.state, combo_a) == 0);
                if all_dead_sub {
                    dominated[b] = true;
                    self.strictly_pruned_count += 1;
                    break;
                }
            }
        }
        if dominated.iter().any(|&d| d) {
            let mut dom_unforbidden_leads: Vec<Card> = Vec::new();
            for b in 0..n {
                if dominated[b]
                    && self.lines[b].forbidden.is_empty()
                    && !self.lines[b].has_vc_unmergeable
                {
                    if let Some(c) = self.lines[b].root_lead {
                        if !dom_unforbidden_leads.contains(&c) {
                            dom_unforbidden_leads.push(c);
                        }
                    }
                }
            }
            let mut idx = 0usize;
            self.lines.retain(|_| {
                let keep = !dominated[idx];
                idx += 1;
                keep
            });
            for c in dom_unforbidden_leads {
                if !self.lines.iter().any(|l| l.root_lead == Some(c)) {
                    self.retired_root_leads.insert(c);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact_sd::{solve_exact_sd, ExactSdConfig};
    use crate::types::{parse_hand, DealProblem, Player, Suit};

    #[test]
    fn test_worklist_sd_exact_and_monotonic_on_combined_chances() {
        // 4-card NT combined chances: North has ♠AQ ♥AK, South has ♠32 ♥43.
        // Missing: ♠KJ54 ♥QJ52. Making 4 tricks requires ♥3-3 OR ♠K in West (finesse).
        let north = parse_hand("AQ.AK..").unwrap();
        let south = parse_hand("32.43..").unwrap();
        let opp_cards = parse_hand("KJ54.QJ52..").unwrap();
        let prob = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let exact = solve_exact_sd(&root, &ctx, 4, &ExactSdConfig::default());

        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 4, AnytimeSuitPlayConfig::default());
        let mut prev_lb = 0u128;
        let mut steps = 0u32;
        while !wl.is_done() && steps < 400 {
            wl.step();
            steps += 1;
            let snap = wl.snapshot();
            assert!(
                snap.best_combination.layouts >= prev_lb,
                "LB decreased: {} -> {}",
                prev_lb,
                snap.best_combination.layouts
            );
            prev_lb = snap.best_combination.layouts;
        }
        let snap = wl.snapshot();
        assert_eq!(
            snap.best_combination.layouts, exact.best_win_layouts,
            "Worklist SD ({}) must match exact SD oracle ({})",
            snap.best_combination.layouts, exact.best_win_layouts
        );
    }

    #[test]
    fn test_worklist_sd_keeps_non_strictly_dominated_two_way_finesse_lines() {
        // Classic two-way finesse: North ♠AJ2, South ♠KT3, opp ♠Q98765 (6 cards, 3 tricks).
        // Line A (finesse West for ♠Q) wins 50%; Line B (finesse East for ♠Q) wins the OTHER 50%.
        // Neither strictly dominates the other, so both must survive!
        let north = parse_hand("AJ2...").unwrap();
        let south = parse_hand("KT3...").unwrap();
        let opp_cards = parse_hand("Q98765...").unwrap();
        let prob = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 3, AnytimeSuitPlayConfig::default());
        let mut steps = 0u32;
        while !wl.is_done() && steps < 400 {
            wl.step();
            steps += 1;
        }
        let snap = wl.snapshot();
        let total = count_layouts(&root, &ctx);
        assert_eq!(snap.best_combination.layouts * 2, total);
        // Must have kept at least 2 distinct non-strictly-dominated lines!
        assert!(
            wl.lines_summary().len() >= 2,
            "Expected both two-way finesse lines to survive, got {:?}",
            wl.lines_summary()
        );
        let _ = Suit::Spades;
    }

    #[test]
    fn test_worklist_sd_head_to_head_asymmetric_lines_diverging_at_trick_4() {
        // 7-card NT deal (1,716 layouts):
        //   N: ♠A ♥543 ♣AJ2   |   S: ♥AKQ2 ♣KT3
        //   Missing: ♠K (pinned in East -> East has 6 vacant spaces, West has 7),
        //            ♥JT9876 (6 hearts), ♣Q987654 (7 clubs).
        // Both Line A and Line B lead ♥A, ♥K, ♥Q first (identical Tricks 1-3!) and make on
        // ♥3-3 (700/1716 = 40.79%). On ♥ not 3-3 (1016 layouts), they diverge at Trick 4:
        //   - Line A (finesse West for ♣Q): 700 + 524 = 1224/1716 = 71.33%
        //   - Line B (finesse East for ♣Q): 700 + 492 = 1192/1716 = 69.46%
        // Line B has UB(B) < LB(A), yet is NOT strictly dominated (wins 492 layouts A loses),
        // so WorklistSymbolicSuitPlay must find & keep BOTH lines and solve both to exactness!
        let north = parse_hand("A.543..AJ2").unwrap();
        let south = parse_hand(".AKQ2..KT3").unwrap();
        let opp_cards = parse_hand("K.JT9876..Q987654").unwrap();
        let pinned_east = parse_hand("K...").unwrap();
        let prob = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::South,
            pinned_east,
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        assert_eq!(count_layouts(&root, &ctx), 1716);

        let exact = solve_exact_sd(&root, &ctx, 7, &ExactSdConfig::default());

        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 7, AnytimeSuitPlayConfig::default());
        let mut steps = 0u32;
        while !wl.is_done() && steps < 8000 {
            wl.step();
            steps += 1;
        }
        let summary = wl.lines_summary();
        let snap = wl.snapshot();
        assert!(
            wl.is_done(),
            "Expected head-to-head deal to converge to done=true within 8000 steps, got lines={:?}",
            summary
        );
        assert!(
            snap.best_combination.layouts >= 1236
                && snap.best_combination.layouts <= exact.best_win_layouts,
            "Best line must be >= 1236 and <= exact SD optimum ({}/1716), got {}/1716; lines={:?}",
            exact.best_win_layouts,
            snap.best_combination.layouts,
            summary
        );
        // Best line must also prove exact UB == LB (zero unknown remaining)!
        assert!(
            (summary[0].1 - summary[0].2).abs() < 0.05,
            "Expected best line to prove exact LB == UB, got {:?}",
            summary[0]
        );
        // Either the solver reaches the exact SD optimum on `♥A` (1365/1716 = 79.55%, discovering
        // East's ♥ length on Tricks 1–3 and finessing ♣Q against the hand with more vacant spaces,
        // which legitimately B&B-prunes the same-lead `!forbidden.is_empty()` 1230/1716 branch),
        // or both fixed-direction lines (1236/1716 and 1230/1716) survive with exact LB == UB.
        // In all cases, independently certify the best line is 100% zero-fusion.
        let mut verify = Solver::new(SolveConfig {
            tt_mb: 8,
            max_nodes: None,
            use_quick_tricks: false,
            use_dd_upper_bound: false,
        });
        let c0 = snap.best_combination.leads[0];
        let after: Vec<State> = snap
            .best_combination
            .states
            .iter()
            .map(|s| s.apply_move(&ctx, c0).unwrap())
            .collect();
        assert_eq!(
            can_make_union(&after, &ctx, 7, &mut verify, 5_000_000),
            Some(true),
            "best line must be certified zero-fusion by a fresh solver"
        );
        let reached_exact_opt = snap.best_combination.layouts == exact.best_win_layouts;
        let has_line_b = summary.iter().any(|&(_, lb, ub, _, _)| {
            (lb - (1230.0 / 1716.0 * 100.0)).abs() < 0.05
                && (ub - (1230.0 / 1716.0 * 100.0)).abs() < 0.05
        });
        assert!(
            reached_exact_opt || has_line_b,
            "Expected exact SD optimum ({}/1716) or non-dominated Line B (1230/1716) to survive, got {:?}",
            exact.best_win_layouts,
            summary
        );
    }

    #[test]
    fn test_worklist_disjunctive_two_finesse_and_determinism() {
        // Opposite-direction disjunctive 2-finesse deal: South can succeed whenever ♠K(W) OR ♥K(E)
        // (`1 - P(♠K∈E ∧ ♥K∈W)`), testing dual LOSS->WIN causal discovery, monotonicity, and
        // deterministic step-by-step replay.
        let prob = DealProblem {
            north: parse_hand("AQ.54.-.-").unwrap(),
            south: parse_hand("32.AQ.-.-").unwrap(),
            opp_cards: parse_hand("K98.K98.32.-").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let exact = solve_exact_sd(&root, &ctx, 3, &ExactSdConfig::default());
        assert!(!exact.aborted && exact.best_win_layouts > 0);
        let run = || {
            let mut wl =
                WorklistSymbolicSuitPlay::new(&root, &ctx, 3, AnytimeSuitPlayConfig::default());
            let (mut prev_lb, mut prev_dead) = (0u128, 0u128);
            let mut hist = Vec::new();
            for _ in 0..200 {
                if wl.is_done() {
                    break;
                }
                wl.step();
                let s = wl.snapshot();
                assert!(s.best_combination.layouts >= prev_lb);
                assert!(s.dd_dead_layouts >= prev_dead);
                assert!(s.best_combination.layouts + s.dd_dead_layouts <= s.total_layouts);
                prev_lb = s.best_combination.layouts;
                prev_dead = s.dd_dead_layouts;
                hist.push((prev_lb, prev_dead));
            }
            (wl.snapshot().best_combination.layouts, hist)
        };
        let (lb1, h1) = run();
        let (lb2, h2) = run();
        assert_eq!((lb1, h1), (lb2, h2), "WorklistSymbolicSuitPlay must be bit-for-bit deterministic");
        assert_eq!(lb1, exact.best_win_layouts, "must reach exact disjunctive SD optimum");
    }

    #[test]
    fn test_monotone_sliver_upgrade_preserves_zero_fusion_and_exact_ub() {
        // 6-card NT: North ♠AK5 ♥AJ9, South ♠432 ♥KT2, opp ♠QJT9 ♥Q8765 ♦432, target 5.
        // Unpinned `eS=2` (`s0`, 4 shapes) makes 5 unconditionally (3♠ + ♥AK); `[3,3,0,0] ∧ ♥Q(E)`
        // (`sliver`, 24 layouts) and `[3,2,1,0] ∧ ♥Q(W)` (`cand`, 72 layouts) share the exact
        // same 3-1 spade show-out after ♠AK and need opposite ♥Q finesses (♥T vs ♥J).
        let prob = DealProblem {
            north: parse_hand("AK5.AJ9.-.-").unwrap(),
            south: parse_hand("432.KT2.-.-").unwrap(),
            opp_cards: parse_hand("QJT9.Q8765.432.-").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let c0 = Card::new(Suit::Spades, 0); // ♠2
        let root_after = root.apply_move(&ctx, c0).unwrap();
        let hq = 1u16 << 10; // ♥Q

        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 5, AnytimeSuitPlayConfig::default());
        let mut s0_sh = ShapeSet::EMPTY;
        let mut sliver_sh = ShapeSet::EMPTY;
        let mut cand_sh = ShapeSet::EMPTY;
        for (si, sh) in ctx.shapes.iter().enumerate() {
            if sh[0] == 2 {
                s0_sh.set(si);
            } else if *sh == [3, 3, 0, 0] {
                sliver_sh.set(si);
            } else if *sh == [3, 2, 1, 0] {
                cand_sh.set(si);
            }
        }
        assert!(s0_sh.count_ones() >= 2);
        let s0 = build_state_with_explicit_pins(&root, &ctx, s0_sh, &[0; 4], &[0; 4]).unwrap();
        let pe_hq = [0, hq, 0, 0];
        let pw_hq = [0, hq, 0, 0];
        let sliver =
            build_state_with_explicit_pins(&root, &ctx, sliver_sh, &pe_hq, &[0; 4]).unwrap();
        let cand = build_state_with_explicit_pins(&root, &ctx, cand_sh, &[0; 4], &pw_hq).unwrap();
        let sliver_w = count_layouts(&sliver, &ctx);
        let cand_w = count_layouts(&cand, &ctx);
        assert!(sliver_w > 0 && cand_w > sliver_w);

        wl.spawn_line(s0, vec![c0]);
        assert_eq!(wl.lines.len(), 1);
        insert_merged_state_into_combo(
            &root,
            &ctx,
            wl.total_layouts,
            &mut wl.lines[0].combo,
            sliver,
        );
        wl.lines[0].subtract_from_pending(&root, &ctx, &sliver);
        let old_lb = wl.lines[0].lb();
        let old_ub = wl.lines[0].ub();
        assert_eq!(old_ub, wl.total_layouts);

        // When `has_vc_unmergeable` is true, any upgrade requiring a non-zero drop is rejected.
        let cand_after = cand.apply_move(&ctx, c0).unwrap();
        wl.lines[0].has_vc_unmergeable = true;
        assert!(!wl.try_monotone_sliver_upgrade(
            0, Some(c0), &root_after, cand, cand_after, cand_w, cand_w, 400_000, false,
        ));
        assert_eq!(wl.lines[0].lb(), old_lb);
        assert_eq!(wl.lines[0].ub(), old_ub);

        // With no `C`-conditional exclusions, the upgrade drops `sliver` back to `pending_live`,
        // absorbs `cand` (+ compatible `♥Q(W)` siblings), strictly increases `LB`, keeps `UB`
        // exact, and maintains a single universal zero-fusion strategy.
        wl.lines[0].has_vc_unmergeable = false;
        assert!(wl.try_monotone_sliver_upgrade(
            0, Some(c0), &root_after, cand, cand_after, cand_w, cand_w, 400_000, false,
        ));
        assert!(wl.lines[0].lb() > old_lb);
        assert_eq!(wl.lines[0].ub(), old_ub);
        let sum_w: u128 = wl.lines[0]
            .combo
            .states
            .iter()
            .map(|s| count_layouts(s, &ctx))
            .sum();
        assert_eq!(sum_w, wl.lines[0].lb());
        let after_states: Vec<State> = wl.lines[0]
            .combo
            .states
            .iter()
            .map(|s| s.apply_move(&ctx, c0).unwrap())
            .collect();
        let mut fresh = Solver::new(SolveConfig::default());
        assert_eq!(
            can_make_union(&after_states, &ctx, 5, &mut fresh, 2_000_000),
            Some(true),
            "upgraded combination must have a single zero-fusion strategy"
        );

        // Continuing `wl` monotonically preserves strict LB/UB invariants across subsequent steps.
        let mut prev_lb = wl.best_layouts();
        let mut prev_ub = wl.lines[0].ub();
        for _ in 0..32 {
            if wl.is_done() {
                break;
            }
            wl.step();
            assert!(wl.best_layouts() >= prev_lb);
            if let Some(l0) = wl.lines.iter().find(|l| l.id == 0) {
                assert!(l0.ub() <= prev_ub);
                prev_ub = l0.ub();
            }
            prev_lb = wl.best_layouts();
        }
    }

    #[test]
    fn incremental_alt_leads_preserve_all_suits_and_exact_convergence() {
        // 5-card NT deal with 4 distinct winning opening-lead suits (`♠2, ♥2, ♦2, ♣A` all win 5
        // whenever West holds ♦K, with zero strict dominance among them): incremental
        // `pending_alt_leads` must discover all 4 suits and converge to exact `solve_exact_sd`.
        let prob = DealProblem {
            north: parse_hand("A.A.AQ.2").unwrap(),
            south: parse_hand("2.2.32.A").unwrap(),
            opp_cards: parse_hand("KQJ.KQ.KJ9.KQ").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let exact = crate::exact_sd::solve_exact_sd(
            &root,
            &ctx,
            5,
            &crate::exact_sd::ExactSdConfig::default(),
        );
        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 5, AnytimeSuitPlayConfig::default());
        let mut prev_lb = 0u128;
        while !wl.is_done() {
            let progressed = wl.step();
            assert!(progressed || wl.is_done());
            assert!(wl.best_layouts() >= prev_lb);
            prev_lb = wl.best_layouts();
        }
        assert!(wl.pending_alt_leads.is_empty());
        assert!(exact.best_win_layouts > 0);
        assert_eq!(wl.best_layouts(), exact.best_win_layouts);
        let snap = wl.snapshot();
        let mut suit_mask = 0u8;
        for combo in std::iter::once(&snap.best_combination).chain(&snap.alt_combinations) {
            assert_eq!(combo.layouts, exact.best_win_layouts);
            if let Some(&c0) = combo.leads.first() {
                suit_mask |= 1u8 << c0.suit_idx();
            }
        }
        assert_eq!(suit_mask, 0b1111);
    }

    #[test]
    fn strategy_causal_split_and_midtrick_root_exact_zero_fusion() {
        // Mid-trick T1.2 (`trick_len == 1`) deal combining a disjunctive rescue (`E:♣Q ∨ W:♦K`)
        // with multiple legal dummy plays: verify strict LB/UB monotonicity, exact disjoint state
        // sum, and zero strategy fusion against a fresh exact solver + `solve_exact_sd`.
        let n = parse_hand("A.AQ.J6.K").unwrap();
        let s = parse_hand("K.K2.A5.J").unwrap();
        let mut opp = [0u16; 4];
        opp[0] = parse_hand("Q98...").unwrap()[0];
        opp[1] = parse_hand(".J9..").unwrap()[1];
        opp[2] = parse_hand("..KQ8.").unwrap()[2];
        opp[3] = parse_hand("...AQT9").unwrap()[3];
        let (ctx, mut root) = RootContext::build(&DealProblem {
            north: n,
            south: s,
            opp_cards: opp,
            trump: None,
            lead: Player::West,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        })
        .unwrap();
        root = root.apply_move(&ctx, Card::parse("D8").unwrap()).unwrap();
        let mut wl = WorklistSymbolicSuitPlay::new(
            &root,
            &ctx,
            5,
            AnytimeSuitPlayConfig::default(),
        );
        let mut prev_lb = 0u128;
        let mut prev_dead = 0u128;
        for _ in 0..80 {
            if !wl.step() {
                break;
            }
            assert!(wl.best_layouts() >= prev_lb);
            assert!(wl.dd_dead_layouts() >= prev_dead);
            prev_lb = wl.best_layouts();
            prev_dead = wl.dd_dead_layouts();
        }
        assert!(wl.best_layouts() > 0);
        let mut verify = Solver::new(SolveConfig {
            use_quick_tricks: false,
            use_dd_upper_bound: false,
            ..SolveConfig::default()
        });
        for line in &wl.lines {
            let c0 = line.combo.leads[0];
            let sum_w: u128 = line.combo.states.iter().map(|st| count_layouts(st, &ctx)).sum();
            assert_eq!(sum_w, line.lb());
            let after: Vec<State> = line
                .combo
                .states
                .iter()
                .map(|st| st.apply_move(&ctx, c0).unwrap())
                .collect();
            assert_eq!(
                can_make_union(&after, &ctx, 5, &mut verify, 2_000_000),
                Some(true),
                "lead {c0} line must be backed by a single zero-fusion strategy"
            );
        }
        // `extract_line_leads` must also populate a valid winning first lead on 0-node quick-tricks wins.
        let (qt_ctx, qt_root) = RootContext::build(&DealProblem {
            north: parse_hand("AK.2..").unwrap(),
            south: parse_hand("32.A..").unwrap(),
            opp_cards: parse_hand("65.54.32.").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        })
        .unwrap();
        let mut qt_sv = Solver::new(SolveConfig::default());
        let lds = crate::exact_sd::extract_line_leads(&qt_root, &qt_ctx, 3, &mut qt_sv, 50_000);
        assert!(!lds.is_empty(), "0-node quick-tricks win must return a winning lead");
    }

    #[test]
    fn test_same_family_chunked_core_upgrade_preserves_exact_ub_and_zero_fusion() {
        // Multi-break trump safety-play position: leading a low trump caters simultaneously to
        // `2-2`, `3-1`, and `1-3` breaks as a single unpinned `State`, upgrading past a partial
        // `2-2`-only core while keeping `LB + pending == UB` exact and zero-fusion certified.
        let north = parse_hand("A2.A982..").unwrap();
        let south = parse_hand("3.K763.A.").unwrap();
        let opp_cards = parse_hand("KQ54.QJT4.5432.").unwrap();
        let (ctx, root) = RootContext::build(&DealProblem {
            north,
            south,
            opp_cards,
            trump: Some(Suit::Hearts),
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        })
        .unwrap();

        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 5, AnytimeSuitPlayConfig::default());
        wl.step();
        wl.step();
        assert!(!wl.lines.is_empty());

        // Seed the first line covering only two `♥2-2` shapes plus a tiny pinned sliver, then
        // invoke `try_same_family_chunked_core_upgrade` directly with an uncovered `♥3-1` shape.
        let mut s22 = ShapeSet::EMPTY;
        let mut r31 = ShapeSet::EMPTY;
        let mut s_pin = ShapeSet::EMPTY;
        for (si, sh) in ctx.shapes.iter().enumerate() {
            if !root.valid_shapes.contains(si) {
                continue;
            }
            if sh[1] == 2 && s22.count_ones() < 2 {
                s22.set(si);
            } else if sh[1] == 3 && r31.is_empty() {
                r31.set(si);
            } else if sh[1] == 1 && s_pin.is_empty() {
                s_pin.set(si);
            }
        }
        let base_st = build_state_with_explicit_pins(&root, &ctx, s22, &[0; 4], &[0; 4]).unwrap();
        let r_st = build_state_with_explicit_pins(&root, &ctx, r31, &[0; 4], &[0; 4]).unwrap();
        let mut pe_q = [0u16; 4];
        pe_q[1] = 1u16 << 10; // ♥Q in East
        let pin_st = build_state_with_explicit_pins(&root, &ctx, s_pin, &pe_q, &[0; 4]).unwrap();

        let idx = 0;
        let c0 = wl.lines[0].combo.leads[0];
        // Reset line `idx` cleanly to `combo = {base_st, pin_st}` with exact complement pending.
        let mut fresh_pending = vec![root];
        let mut combo = SingleDummyCombination {
            layouts: 0,
            prob_pct: 0.0,
            leads: vec![c0],
            states: Vec::new(),
            clauses: Vec::new(),
        };
        insert_merged_states_into_combo(&root, &ctx, wl.total_layouts, &mut combo, &[base_st, pin_st]);
        fresh_pending = fresh_pending
            .into_iter()
            .flat_map(|p| subtract_combo_from_state(&root, &ctx, &p, &combo))
            .collect();
        wl.lines[idx].combo = combo;
        wl.lines[idx].pending_live.clear();
        wl.lines[idx].pending_dead.clear();
        wl.lines[idx].pending_layouts = 0;
        wl.lines[idx].has_vc_unmergeable = false;
        wl.lines[idx].core_synth_fail_budget = 0;
        for p in fresh_pending {
            let pw = count_layouts(&p, &ctx);
            if pw > 0 {
                wl.lines[idx].push_item(1, pw, 200_000, p);
            }
        }
        let old_lb = wl.lines[idx].lb();
        let old_ub = wl.lines[idx].ub();
        assert_eq!(old_ub, wl.total_layouts);

        let r_w = count_layouts(&r_st, &ctx);
        let mut seed_sh = r31;
        seed_sh.set(s22.iter_ones().next().unwrap());
        let tx = wl.solver.begin_hint_tx();
        let upgraded = wl.try_same_family_chunked_core_upgrade(
            idx, Some(c0), [0; 4], [0; 4], seed_sh, &r_st, r_w, 300_000, old_lb, false, tx,
        );
        assert!(upgraded, "chunked core upgrade must expand across multi-break trump shapes");
        assert!(wl.lines[idx].lb() > old_lb, "LB must strictly increase");
        assert_eq!(wl.lines[idx].ub(), old_ub, "UB must stay bit-for-bit exact (including returned pin_st)");
        assert_eq!(wl.lines[idx].combo.states.len(), 1);
        assert_eq!(
            count_layouts(&wl.lines[idx].combo.states[0], &ctx),
            wl.lines[idx].lb()
        );
        // Verify zero overlap between `combo` and `pending` and exact zero-fusion strategy.
        let pending_sum: u128 = wl.lines[idx]
            .pending_live
            .iter()
            .chain(wl.lines[idx].pending_dead.iter())
            .map(|it| {
                let rem: u128 = subtract_combo_from_state(&root, &ctx, &it.state, &wl.lines[idx].combo)
                    .iter()
                    .map(|s| count_layouts(s, &ctx))
                    .sum();
                let w = count_layouts(&it.state, &ctx);
                assert_eq!(rem, w, "pending item must be disjoint from upgraded combo");
                w
            })
            .sum();
        assert_eq!(pending_sum, wl.lines[idx].pending_layouts);
        assert_eq!(wl.lines[idx].lb() + pending_sum, wl.total_layouts);

        let core_after = wl.lines[idx].combo.states[0].apply_move(&ctx, c0).unwrap();
        let mut fresh = Solver::new(SolveConfig::default());
        let (ok, _) = fresh.can_make(&core_after, &ctx, 5);
        assert!(ok && !fresh.aborted(), "upgraded single-State core must be 100% zero-fusion SD-winnable");
    }

    #[test]
    fn test_phase_b_rewrite_preserves_previously_merged_strict_shapes() {
        // Regression test: when Phase B merges shapes under `base_strict_ok` and a later shape
        // triggers a strategy-rewriting `can_make_union` (or pre-warm fallback), `base_c_cached`
        // must include every previously merged shape so zero strategy fusion can ever enter `combo`.
        let prob = crate::types::DealProblem {
            north: [1024, 4224, 64, 0],       // ♠Q ♥A9 ♦8
            south: [64, 256, 4608, 0],        // ♠8 ♥T ♦AJ
            opp_cards: [6272, 1600, 1152, 0], // ♠AK9 ♥QJ8 ♦Q9
            trump: None,
            lead: crate::types::Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let target = 3;
        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, target, AnytimeSuitPlayConfig::default());
        let mut chk = Solver::new(SolveConfig::default());
        for _ in 0..500 {
            if wl.is_done() {
                break;
            }
            wl.step();
            for line in &wl.lines {
                if line.combo.layouts == 0 {
                    continue;
                }
                let c0 = line.combo.leads[0];
                let after: Vec<State> = line
                    .combo
                    .states
                    .iter()
                    .map(|s| s.apply_move(&ctx, c0).unwrap())
                    .collect();
                assert_eq!(
                    can_make_union(&after, &ctx, target, &mut chk, 500_000),
                    Some(true),
                    "every line must have a valid zero-fusion union strategy at step {}",
                    wl.step_count()
                );
            }
        }
        assert!(wl.step_count() >= 100 || wl.is_done());
        let ex = crate::exact_sd::solve_exact_sd(
            &root,
            &ctx,
            target,
            &crate::exact_sd::ExactSdConfig {
                max_nodes: Some(50_000),
                ..crate::exact_sd::ExactSdConfig::default()
            },
        );
        assert!(!ex.aborted);
        assert_eq!(wl.best_layouts(), ex.best_win_layouts);
    }

    #[test]
    fn test_unpin_seed_breaks_full_suit_forced_pin_lock() {
        // When a single-shape seed pins all East and West cards in a suit (`floating[s] == 0`),
        // dropping one card at a time is undone by `propagate_forced_pins`; `unpin_seed` must
        // collapse the suit to its minimal essential honor pin (or empty).
        let prob = crate::types::DealProblem {
            north: [0b1_0100_0000_0000, 0b1_0000_0000_0000, 0, 0],     // ♠AQ ♥A
            south: [0b0_0000_0000_0101, 0b0_0000_0000_0010, 0, 0],     // ♠42 ♥3
            opp_cards: [0b0_1010_0011_1000, 0b0_0000_0000_0100, 0, 0], // ♠KJ765 ♥4
            trump: None,
            lead: crate::types::Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let sidx = root
            .valid_shapes
            .iter_ones()
            .find(|&si| ctx.shapes[si][0] == 3)
            .unwrap();
        let mut sh = ShapeSet::EMPTY;
        sh.set(sidx);
        let pe = [0b0010_0001_1000, 0, 0, 0]; // E:♠J65
        let pw = [0b1000_0010_0000, 0, 0, 0]; // W:♠K7
        let locked_seed = build_state_with_explicit_pins(&root, &ctx, sh, &pe, &pw).unwrap();
        assert_eq!(locked_seed.floating[0], 0);
        assert_eq!(count_layouts(&locked_seed, &ctx), 1);

        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 3, AnytimeSuitPlayConfig::default());
        let s2 = Card::new(crate::types::Suit::Spades, 0);
        let clean = wl.unpin_seed(locked_seed, Some(s2), 100_000);
        let (cpe, cpw) = explicit_pins_relative_to_root(&clean, &root, &ctx);
        assert_eq!(cpe, [0; 4]);
        assert_eq!(cpw, [0b1000_0000_0000, 0, 0, 0], "should collapse to pure W:♠K");
        assert!(count_layouts(&clean, &ctx) > 1);
    }

    #[test]
    fn test_exact_oracle_blocked_suit_need_all_matches_worklist() {
        // Blocked spades (`N: ♠K`, `S: ♠AJ`, `opp: ♠QT9`) with `target == rem == 4`:
        // only singleton `E: ♠Q` (`[1,0,3,0]`, 1 layout) drops under `♠AK` to establish `♠J`;
        // `E: ♠T` and `E: ♠9` fail, so `solve_exact_sd` must NOT merge `♠Q` with `♠T9`.
        let prob = DealProblem {
            north: [1 << 11, (1 << 12) | (1 << 7), 1 << 11, 0], // ♠K ♥A9 ♦K
            south: [(1 << 12) | (1 << 9), 1 << 11, 1 << 7, 0],  // ♠AJ ♥K ♦9
            opp_cards: [
                (1 << 10) | (1 << 8) | (1 << 7), // ♠QT9
                (1 << 10) | (1 << 6),            // ♥Q8
                (1 << 12) | (1 << 8) | (1 << 6), // ♦AT8
                0,
            ],
            trump: Some(Suit::Hearts),
            lead: Player::West,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let exact = solve_exact_sd(
            &root,
            &ctx,
            4,
            &ExactSdConfig {
                max_nodes: None,
                tt_mb: 2,
            },
        );
        assert!(!exact.aborted);
        assert_eq!(exact.total_layouts, 70);
        assert_eq!(exact.best_win_layouts, 1);

        let mut wl = WorklistSymbolicSuitPlay::new(
            &root,
            &ctx,
            4,
            AnytimeSuitPlayConfig {
                tt_mb: 2,
                ..Default::default()
            },
        );
        while wl.step() {}
        let snap = wl.snapshot();
        assert!(snap.done);
        assert_eq!(snap.best_combination.layouts, 1);
        assert_eq!(snap.dd_dead_layouts, 69);
    }

    #[test]
    fn test_defender_on_lead_root_exact_ub_and_zero_fusion() {
        // Defender-on-lead roots must set `root_lead == None`, preserve monotonically non-increasing
        // `UB` on unforbidden lines without prematurely clearing pending shapes, and converge to the
        // exact zero-fusion `solve_exact_sd` optimum.
        let deals = [
            (
                DealProblem {
                    north: [(1 << 12) | (1 << 11) | (1 << 6), 0, 1 << 7, 0], // ♠AK8 ♦9
                    south: [1 << 7, (1 << 12) | (1 << 10), 1 << 12, 0], // ♠9 ♥AQ ♦A
                    opp_cards: [
                        (1 << 10) | (1 << 9) | (1 << 8),                 // ♠QJT
                        (1 << 11) | (1 << 9) | (1 << 8),                 // ♥KJT
                        (1 << 11) | (1 << 10),                           // ♦KQ
                        0,
                    ],
                    trump: None,
                    lead: Player::East,
                    pinned_east: [0; 4],
                    pinned_west: [0; 4],
                    allowed_east_shapes: None,
                },
                3u8,
            ),
            (
                DealProblem {
                    north: [(1 << 12) | (1 << 10), 1 << 11, 1 << 8, 0], // ♠AQ ♥K ♦T
                    south: [1 << 8, (1 << 12) | (1 << 9), 1 << 12, 0],  // ♠T ♥AJ ♦A
                    opp_cards: [
                        (1 << 11) | (1 << 9) | (1 << 7),                // ♠KJ9
                        (1 << 10) | (1 << 8) | (1 << 7),                // ♥QT9
                        (1 << 11) | (1 << 10),                          // ♦KQ
                        0,
                    ],
                    trump: Some(Suit::Spades),
                    lead: Player::West,
                    pinned_east: [0; 4],
                    pinned_west: [0; 4],
                    allowed_east_shapes: None,
                },
                4u8,
            ),
        ];

        for (di, (prob, target)) in deals.iter().enumerate() {
            let (ctx, root) = RootContext::build(prob).unwrap();
            let exact = solve_exact_sd(
                &root,
                &ctx,
                *target,
                &ExactSdConfig {
                    max_nodes: None,
                    tt_mb: 2,
                },
            );
            assert!(!exact.aborted && exact.best_win_layouts > 0);
            let mut wl = WorklistSymbolicSuitPlay::new(
                &root,
                &ctx,
                *target,
                AnytimeSuitPlayConfig {
                    tt_mb: 2,
                    ..Default::default()
                },
            );
            let mut prev_lb = 0u128;
            let mut line_ubs: FastHashMap<usize, u128> = FastHashMap::default();
            for _ in 0..200 {
                if !wl.step() {
                    break;
                }
                for l in &wl.lines {
                    assert_eq!(l.root_lead, None, "deal {di}: defender root must have None root_lead");
                    let prev_u = line_ubs.insert(l.id, l.ub()).unwrap_or(wl.total_layouts);
                    assert!(
                        l.ub() <= prev_u,
                        "deal {di} line {}: non-monotone UB {} > {}",
                        l.id,
                        l.ub(),
                        prev_u
                    );
                }
                let snap = wl.snapshot();
                assert!(snap.alt_combinations.is_empty());
                assert!(snap.best_combination.layouts >= prev_lb);
                prev_lb = snap.best_combination.layouts;
            }
            let snap = wl.snapshot();
            assert!(snap.done, "deal {di} should converge");
            assert_eq!(
                snap.best_combination.layouts, exact.best_win_layouts,
                "deal {di} exact defender-lead convergence"
            );
            let mut verify = Solver::new(SolveConfig {
                tt_mb: 2,
                max_nodes: None,
                use_quick_tricks: false,
                use_dd_upper_bound: false,
            });
            assert_eq!(
                can_make_union(&snap.best_combination.states, &ctx, *target, &mut verify, u64::MAX),
                Some(true),
                "deal {di} zero-fusion verification"
            );
        }
    }

    #[test]
    fn test_cross_lead_strict_dominance_respects_vc_and_retires_only_true_dd_dominated() {
        let prob = DealProblem {
            north: [1 << 12, 1 << 12, 0, 0], // ♠A ♥A
            south: [1 << 0, 1 << 11, 0, 0],  // ♠2 ♥K
            opp_cards: [(1 << 11) | (1 << 10), (1 << 1) | (1 << 0), 0, 0],
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 2, AnytimeSuitPlayConfig::default());
        let sa = Card::new(Suit::Spades, 12);
        let ha = Card::new(Suit::Hearts, 12);
        let mut sh0 = ShapeSet::EMPTY;
        let s0 = root.valid_shapes.iter_ones().next().unwrap();
        sh0.set(s0);
        let sub = build_state_with_explicit_pins(&root, &ctx, sh0, &[0; 4], &[0; 4]).unwrap();
        let sub_w = count_layouts(&sub, &ctx);

        wl.lines.push(CandidateLine {
            id: 0,
            root_lead: Some(sa),
            combo: SingleDummyCombination {
                layouts: wl.total_layouts,
                prob_pct: 100.0,
                leads: vec![sa],
                states: vec![root],
                clauses: Vec::new(),
            },
            forbidden: Vec::new(),
            pending_live: BinaryHeap::new(),
            pending_dead: BinaryHeap::new(),
            pending_layouts: 0,
            swept_pins: FastHashMap::default(),
            queued_2pins: std::collections::BTreeMap::new(),
            steps_taken: 1,
            seq: 0,
            hint_overlay: FastHashMap::default(),
            vc_pruned_moves: FastHashSet::default(),
            has_vc_unmergeable: false,
            core_synth_fail_budget: 0,
        });
        wl.lines.push(CandidateLine {
            id: 1,
            root_lead: Some(ha),
            combo: SingleDummyCombination {
                layouts: sub_w,
                prob_pct: 0.0,
                leads: vec![ha],
                states: vec![sub],
                clauses: Vec::new(),
            },
            forbidden: Vec::new(),
            pending_live: BinaryHeap::new(),
            pending_dead: BinaryHeap::new(),
            pending_layouts: 0,
            swept_pins: FastHashMap::default(),
            queued_2pins: std::collections::BTreeMap::new(),
            steps_taken: 1,
            seq: 0,
            hint_overlay: FastHashMap::default(),
            vc_pruned_moves: FastHashSet::default(),
            has_vc_unmergeable: true,
            core_synth_fail_budget: 0,
        });

        // With `has_vc_unmergeable == true`, `♥A` may have alternative strategies outside `sub`:
        // cross-lead strict dominance must NOT prune or retire `♥A`.
        wl.run_root_strict_dominance_pass();
        assert_eq!(wl.lines.len(), 2);
        assert!(!wl.retired_root_leads.contains(&ha));

        // With only unconditional DD-dead exclusions (`has_vc_unmergeable == false`), `♠A`
        // genuinely dominates `♥A` across all layouts, pruning and retiring `♥A`.
        wl.lines[1].has_vc_unmergeable = false;
        wl.run_root_strict_dominance_pass();
        assert_eq!(wl.lines.len(), 1);
        assert!(wl.retired_root_leads.contains(&ha));
    }
}
