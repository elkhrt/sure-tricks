//! Deterministic multi-core Phase A / DD batch helpers and witness screening.

use super::*;

#[cfg(not(target_arch = "wasm32"))]
pub(super) mod parallel_phase_a {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU64, Ordering};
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
        loaded_hint_epoch: u64,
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
                loaded_hint_epoch: 0,
            }
        }
    }

    static NEXT_HINT_EPOCH: AtomicU64 = AtomicU64::new(1);

    #[inline]
    pub(in super::super) fn next_hint_epoch() -> u64 {
        NEXT_HINT_EPOCH.fetch_add(1, Ordering::Relaxed)
    }

    /// Fixed chunk and wave sizes independent of thread count so every parallel Phase A scan is
    /// 100% bit-for-bit deterministic across runs and core counts (DESIGN_PRINCIPLES.md #5).
    const DET_CHUNK: usize = 2;
    pub(in super::super) const WAVE_SIZE: usize = 16;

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
    pub(in super::super) fn is_parallel() -> bool {
        pool().current_num_threads() > 1
    }

    thread_local! {
        static WORKER: RefCell<Option<PhaseAWorker>> = const { RefCell::new(None) };
    }

    pub(in super::super) enum PhaseAOutcome {
        DdLoss(([SuitMask; 4], [SuitMask; 4]), u64),
        Win(Vec<HintWrite>),
        NonWin(u64),
    }

    pub(in super::super) fn run_phase_a(
        to_check: &[(u32, u128, State, State)],
        ctx: &RootContext,
        target: u8,
        phase_a_b: u64,
        full_covering: bool,
        active_hints: &[(u64, Card)],
        hint_epoch: u64,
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
                        let dd_abort_cap = 4u32.saturating_add(super::sat_u32(phase_a_b / 200_000));
                        let mut dd_aborts = 0u32;
                        let mut dd_kills = 0u32;
                        for &(n_fl, _, _, probe) in chunk {
                            if dd_kills > 0 || dd_aborts < dd_abort_cap {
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
                                let reload = w.loaded_hint_epoch != hint_epoch;
                                w.solver.reset_worker_with_hints(active_hints, reload);
                                w.loaded_hint_epoch = hint_epoch;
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

    pub(in super::super) fn run_hint_harvest(
        remaining: &[(u32, u128, State, State)],
        ctx: &RootContext,
        target: u8,
        phase_a_b: u64,
        active_hints: &[(u64, Card)],
        hint_epoch: u64,
    ) -> Vec<Result<Vec<HintWrite>, u64>> {
        let chunks: Vec<Vec<Result<Vec<HintWrite>, u64>>> = pool().install(|| {
            remaining
                .par_chunks(DET_CHUNK)
                .map(|chunk| {
                    WORKER.with(|cell| {
                        let mut borrow = cell.borrow_mut();
                        let w = borrow.get_or_insert_with(PhaseAWorker::new);
                        let reload = w.loaded_hint_epoch != hint_epoch;
                        w.solver.reset_worker_with_hints(active_hints, reload);
                        w.loaded_hint_epoch = hint_epoch;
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
    pub(in super::super) fn run_strict_hints_batch(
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
    pub(in super::super) fn run_phase_b_strict_batch(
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
                        out.push(crate::union_solver::strict_hints_with_hull_and_locks(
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
    pub(in super::super) fn run_core_dd_batch(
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
    pub(in super::super) enum DdDeadOutcome {
        ProvenDead,
        AllWitnessesLost,
        HasWinOrAbort,
    }

    /// Deterministic fixed-chunk parallel exact DD-dead certification: tests 2 concrete witnesses
    /// first, and when all tested witnesses lose DD, runs exact `can_ever_make_fast_with_tt_nodes`.
    pub(in super::super) fn run_dd_dead_batch(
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
                            let dd_lim = dead_b.max(100_000);
                            for &(ew, ww) in &ws {
                                w.dd.reset_search_limits(Some(dd_lim));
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
                                        w.dd.reset_search_limits(Some(dd_lim));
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
pub(super) fn swap_floating_card(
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
pub(super) fn high_to_east_witness(st: &State, ctx: &RootContext) -> Option<([SuitMask; 4], [SuitMask; 4])> {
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
pub(super) fn covering_witnesses_for(st: &State, ctx: &RootContext) -> Vec<([SuitMask; 4], [SuitMask; 4])> {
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
pub(super) fn phase_a_dd_loss(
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

pub(super) enum CoreDdResult {
    Clean,
    Aborted,
    Failed(([SuitMask; 4], [SuitMask; 4])),
}

/// Shared 1-core/WASM and deterministic multi-core dual-polarity + covering concrete DD screen for
/// `try_same_family_chunked_core_upgrade`.
pub(super) fn core_dd_screen(
    dd_concrete: &mut DdSolver,
    probe: &State,
    si: usize,
    ctx: &RootContext,
    target: u8,
) -> CoreDdResult {
    let shared = SharedState::from_state(probe, ctx);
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
        dd_concrete.reset_search_limits(Some(6_000));
        let (ok, _) = dd_concrete.can_make(&shared.to_dd_state(ew, ww), target);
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
            dd_concrete.reset_search_limits(Some(5_000));
            let (ok, _) = dd_concrete.can_make(&shared.to_dd_state(ew, ww), target);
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

