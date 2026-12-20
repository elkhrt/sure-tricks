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

use std::collections::{BinaryHeap, HashMap, HashSet};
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
    use crate::solver::{SolveConfig, Solver};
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
                    tt_mb: 2,
                    max_nodes: Some(60_000),
                    use_quick_tricks: true,
                    use_dd_upper_bound: true,
                }),
                dead_tt: TranspositionTable::new_mb(2),
            }
        }
    }

    /// Fixed chunk size independent of thread count so every parallel Phase A scan is 100%
    /// bit-for-bit deterministic across runs and across machines (DESIGN_PRINCIPLES.md #5).
    const DET_CHUNK: usize = 8;

    static PHASE_A_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

    fn pool() -> &'static rayon::ThreadPool {
        PHASE_A_POOL.get_or_init(|| {
            let n = std::thread::available_parallelism()
                .map(|c| c.get())
                .unwrap_or(4)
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
        DdLoss(([SuitMask; 4], [SuitMask; 4])),
        Win(Vec<(u64, Card)>),
        NonWin,
    }

    pub(super) fn run_phase_a(
        to_check: &[(u32, u128, State, State)],
        ctx: &RootContext,
        target: u8,
        phase_a_b: u64,
        full_covering: bool,
        active_hints: &[(usize, u64)],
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
                        for &(n_fl, _, _, probe) in chunk {
                            let shared = SharedState::from_state(&probe, ctx);
                            let ws = extract_up_to_two_witnesses(&probe, ctx);
                            let mut loss = None;
                            let mut saw_win = false;
                            for &(ew, ww) in &ws {
                                w.dd.reset_search_limits(Some(35_000));
                                let (ok, _) = w.dd.can_make(&shared.to_dd_state(ew, ww), target);
                                if !w.dd.aborted() {
                                    if ok {
                                        saw_win = true;
                                    } else {
                                        loss = Some((ew, ww));
                                        break;
                                    }
                                }
                            }
                            if loss.is_none() && saw_win && n_fl > 16 && phase_a_b > 0 {
                                if full_covering {
                                    for (ew, ww) in super::covering_witnesses_for(&probe, ctx) {
                                        if ws.contains(&(ew, ww)) {
                                            continue;
                                        }
                                        w.dd.reset_search_limits(Some(25_000));
                                        let (ok, _) =
                                            w.dd.can_make(&shared.to_dd_state(ew, ww), target);
                                        if !w.dd.aborted() && !ok {
                                            loss = Some((ew, ww));
                                            break;
                                        }
                                    }
                                } else if let Some((ew, ww)) =
                                    super::high_to_east_witness(&probe, ctx)
                                {
                                    if !ws.contains(&(ew, ww)) {
                                        w.dd.reset_search_limits(Some(25_000));
                                        let (ok, _) =
                                            w.dd.can_make(&shared.to_dd_state(ew, ww), target);
                                        if !w.dd.aborted() && !ok {
                                            loss = Some((ew, ww));
                                        }
                                    }
                                }
                            }
                            if let Some(lw) = loss {
                                out.push(PhaseAOutcome::DdLoss(lw));
                                continue;
                            }
                            if phase_a_b == 0 {
                                out.push(PhaseAOutcome::NonWin);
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
                                w.solver.finish_hint_tx(tx, false);
                                out.push(PhaseAOutcome::NonWin);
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
        active_hints: &[(usize, u64)],
    ) -> Vec<Option<Vec<(u64, Card)>>> {
        let chunks: Vec<Vec<Option<Vec<(u64, Card)>>>> = pool().install(|| {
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
                                out.push(Some(writes));
                            } else {
                                w.solver.finish_hint_tx(tx, false);
                                out.push(None);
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

#[derive(Clone, Eq, PartialEq)]
struct GlobalWorkItem {
    /// 2 = all sampled witnesses won DD, 1 = mixed / untested, 0 = all lost DD.
    win_tier: u8,
    weight: u128,
    budget: u64,
    seq: u32,
    state: State,
}

impl Ord for GlobalWorkItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if self.win_tier == 0 && other.win_tier == 0 {
            // Weight-first economic priority on `dead_heap`: certify the heaviest dead shapes and
            // quadrants first (tightening UB rapidly) rather than tiny forced-pin void slivers.
            let su = (self.budget / 100_000).max(1) as u128;
            let ou = (other.budget / 100_000).max(1) as u128;
            return (self.weight / su)
                .cmp(&(other.weight / ou))
                .then_with(|| self.weight.cmp(&other.weight))
                .then_with(|| other.seq.cmp(&self.seq));
        }
        // Economic priority (weighted layouts per 100K node budget): `tier == 2` (causally
        // winning branch) gets a 16x boost over `tier == 1` so we drill depth-first to the
        // winning leaf (e.g. `♦K in East`) in 2-3 steps instead of breadth-first shattering
        // all shapes, while doubling `budget` on abort smoothly lowers priority!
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

struct CandidateLine {
    id: usize,
    combo: SingleDummyCombination,
    /// Explicit branch-excluded regions `D_branch` for `(C, D, U)` conflict-driven branching:
    /// `extend` (`sweep_pin_with_hints` & `pending`) strictly avoids `forbidden`, preventing a
    /// challenger branch from re-absorbing its parent's conflicting local-optimum commitment!
    forbidden: Vec<State>,
    pending_live: BinaryHeap<LineWorkItem>,
    pending_dead: BinaryHeap<LineWorkItem>,
    pending_layouts: u128,
    unmergeable_layouts: u128,
    swept_pins: HashMap<([u16; 4], [u16; 4]), u64>,
    steps_taken: u64,
    seq: u32,
    /// Per-line strategy hint overlay: preserves this line's own proven Trick 2–12 hints across
    /// interleaved steps of other lines without wiping shared endgame hints in `solver.hint_tt`.
    hint_overlay: crate::exact_sd::FastHashMap<u64, Card>,
    /// Monotonic cache of `(public_path_after_first_lead, move)` proven non-viable for this
    /// line's covered set `C` (used by anytime Lazy Viable-Move Pruning `V_C`).
    vc_pruned_moves: HashSet<(Vec<Card>, Card)>,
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
}

/// Unified priority-queue single-dummy solver with the same public API as
/// `AnytimeSymbolicSuitPlay` for direct side-by-side comparison.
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
    fused_peer_pins: HashMap<(usize, [u16; 4], [u16; 4]), u64>,
    /// Sound concrete DD-loss witness cache keyed by `(first_lead, shape_idx)`: a concrete
    /// losing layout `(ew, ww)` consistent with any `(pe, pw)` proves `(first_lead, sidx, pe, pw)`
    /// is NOT 100% SD-winnable in O(1) bitwise ops (~1ns), skipping Phase A symbolic search!
    lead_shape_dd_losses: HashMap<(Option<Card>, usize), Vec<([SuitMask; 4], [SuitMask; 4])>>,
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
            fused_peer_pins: HashMap::new(),
            lead_shape_dd_losses: HashMap::new(),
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
                    l.combo.leads.first().copied(),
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
        let best_lead = best_combo.leads.first().copied();
        let mut seen_leads: Vec<Card> = Vec::new();
        if let Some(bl) = best_lead {
            seen_leads.push(bl);
        }
        let mut alts = Vec::new();
        for l in sorted {
            if let Some(c0) = l.combo.leads.first().copied() {
                if !seen_leads.contains(&c0) && l.lb() > 0 {
                    seen_leads.push(c0);
                    alts.push(l.combo.clone());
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
            rounds_completed: (self.step_count / 16) as u32,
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
                // dominated line (if any); on `step % 8 == 7`, give a second turn to contending
                // challengers so strong alternative leads (`♣T` vs `♥5`) can overtake!
                if self.step_count % 8 == 3 {
                    if let Some(t2) = self.pick_tier2_line(best_idx, best_lb) {
                        self.do_line_residual_step(t2);
                        did_work = true;
                    }
                } else if let Some(ci) = self.pick_contending_challenger(best_idx, best_lb) {
                    self.do_line_residual_step(ci);
                    did_work = true;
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
        if !did_work {
            if let Some(t2) = self.pick_tier2_line(best_idx, best_lb) {
                self.do_line_residual_step(t2);
                did_work = true;
            }
        }

        if self.step_count % 8 == 0 {
            self.run_root_strict_dominance_pass();
            self.try_fuse_same_lead_peer();
            if let Some(bi) = self.best_line_idx() {
                let ready = self.lines[bi].steps_taken >= 6
                    || (self.lines[bi].steps_taken >= 3 && self.lines[bi].combo.states.len() >= 2);
                if ready {
                    self.try_resweep_line_active_pin(bi, false);
                }
            }
        } else if self.step_count % 8 == 4 {
            // Promptly sweep newly unlocked disjoint-suit conjunctions `A ∧ B` on the incumbent
            // (chaining a second iff the first improved LB), plus one on the strongest near-tied
            // distinct-lead challenger (`LB >= 90% * best_LB`) so a superior opening lead waiting
            // on cross-suit conjunctions can overtake immediately.
            if let Some(bi) = self.best_line_idx() {
                if self.lines[bi].steps_taken >= 2 {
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
        } else if self.step_count % 8 == 6 {
            // Fair distinct-lead active-pin re-sweep: once the incumbent has expanded beyond its
            // initial seed, promote the strongest non-incumbent opening lead (rotating fairly by
            // `swept_pins.len()`) so every alternative lead climbs to its full confirmed SD% and
            // any undervalued lead (e.g. `♥K` behind `♣A`) harvests its full pin set early!
            if let Some(bi) = self.best_line_idx() {
                if self.lines[bi].combo.states.len() >= 3 {
                    let best_lead = self.lines[bi].combo.leads.first().copied();
                    let mut best_per_lead: Vec<(Option<Card>, usize, u128)> = Vec::new();
                    for (i, l) in self.lines.iter().enumerate() {
                        let ld = l.combo.leads.first().copied();
                        if i == bi || ld == best_lead || !l.has_work() || l.lb() == 0 {
                            continue;
                        }
                        if let Some(entry) = best_per_lead.iter_mut().find(|e| e.0 == ld) {
                            if l.lb() > entry.2 {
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
                        let pre = self.lines[ai].lb();
                        self.try_resweep_line_active_pin(ai, false);
                        if self.lines[ai].lb() > pre && self.lines[ai].combo.states.len() >= 3 {
                            self.try_resweep_line_active_pin(ai, true);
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
                let bucket = if eff_b == 0 {
                    0
                } else if eff_b <= 2 {
                    eff_b
                } else {
                    2 + (64 - (eff_b / 350_000).max(1).leading_zeros()) as u64
                };
                (t >= 2, bucket, t)
            };
            if best_fam.as_ref().map_or(true, |bf| {
                let sk = eff_key(tier, prev_b);
                let bk = eff_key(bf.0, bf.1);
                sk < bk || (sk == bk && w > bf.2)
            }) {
                best_fam = Some((tier, prev_b, w, pe, pw));
            }
        };
        let mut active_set: HashSet<([u16; 4], [u16; 4])> = HashSet::new();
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
                    consider(0, 0, uncov, pe, pw);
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
        let mut active_small: Vec<(u128, u32, u8, [u16; 4], [u16; 4])> = self.lines[bi]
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
                if w <= 1 || w.saturating_mul(256) < line_lb {
                    return None;
                }
                let mut smask = 0u8;
                for s in 0..4 {
                    if (pe[s] | pw[s]) != 0 {
                        smask |= 1u8 << s;
                    }
                }
                Some((w, np, smask, pe, pw))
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
                    if active_small.iter().any(|x| x.3 == pe && x.4 == pw) {
                        continue;
                    }
                    let mut smask = 0u8;
                    for s in 0..4 {
                        if (pe[s] | pw[s]) != 0 {
                            smask |= 1u8 << s;
                        }
                    }
                    active_small.push((w, 1, smask, pe, pw));
                }
            }
        }
        for i in 0..own_small_len {
            for j in (i + 1)..active_small.len() {
                let (wi, npi, smi, pei, pwi) = active_small[i];
                let (wj, npj, smj, pej, pwj) = active_small[j];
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
                if self.lines[bi].swept_pins.contains_key(&(cpe, cpw)) {
                    continue;
                }
                // Score by product proxy `(wi + wj)` after ranking smaller conjunctions first,
                // and sweep all newly unlocked 2..=3-pin cross-suit conjunctions promptly!
                let score_w = wi.min(wj);
                let conj_tier = if npi + npj <= 3 { 0 } else { 1 };
                let conj_pb = if npi + npj <= 2 { 1 } else { 2 };
                consider(conj_tier, conj_pb, score_w, cpe, cpw);
            }
        }
        if let Some((_, prev_b, _, pe, pw)) = best_fam {
            let base_floor = self.cfg.initial_leaf_budget.max(400_000);
            // Pace deep budget doubling (`2.4M -> 4.8M -> ...`) smoothly with `lines[bi]`'s own
            // residual steps (unbounded as `steps_taken -> ∞`) so an early 1-state incumbent does
            // not burn multi-million-node unpinned re-sweeps before primary causal pins run, while
            // letting all `<= 800K` active 1- and 2-pin families and all conjunctions sweep at once.
            // Defer re-sweeping the initial unpinned seed of a fresh 1-state line until it has
            // taken enough residual steps to discover its primary causal honor pins first (avoids
            // spending 20s on 1.2M-2.4M unpinned re-sweeps on single-core mobile before 1-pins run).
            if self.lines[bi].combo.states.len() <= 1
                && pe == [0; 4]
                && pw == [0; 4]
                && prev_b > 0
                && self.lines[bi].steps_taken < 16
            {
                return;
            }
            let pace_mult = (2u64).saturating_add(self.lines[bi].steps_taken / 8);
            if prev_b > base_floor.saturating_mul(pace_mult) {
                return;
            }
            let next_b = prev_b
                .max(base_floor)
                .saturating_mul(2)
                .min(u64::MAX / 2);
            self.sweep_pin_with_hints(bi, pe, pw, next_b, false, false, true);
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
        let mut target_pair: Option<(u128, u128, usize, State, [u16; 4], [u16; 4], Card)> = None;
        for ai in 0..self.lines.len() {
            let Some(c0) = self.lines[ai].combo.leads.first().copied() else {
                continue;
            };
            let a_id = self.lines[ai].id;
            let a_lb = self.lines[ai].lb();
            for bi in 0..self.lines.len() {
                if bi == ai || self.lines[bi].combo.leads.first().copied() != Some(c0) {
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

        let Some(root_after) = self.root.apply_move(self.ctx, c0) else {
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
                        let after = one_st.apply_move(self.ctx, c0)?;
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
                let after = one_st.apply_move(self.ctx, c0)?;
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
                .filter(|l| l.combo.leads.first().copied() == lead)
                .map(|l| l.steps_taken as u128)
                .sum()
        };
        let best_combo = best_idx.map(|bi| &self.lines[bi].combo);
        let best_lead = best_idx.and_then(|bi| self.lines[bi].combo.leads.first().copied());
        let novelty_bonus = |l: &CandidateLine| -> u128 {
            let Some(bc) = best_combo else {
                return 1;
            };
            if l.combo.leads.first().copied() != best_lead {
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
                    .saturating_add(lead_steps(a.combo.leads.first().copied()))
                    .saturating_add(4);
                let db = (b.steps_taken as u128)
                    .saturating_mul(3)
                    .saturating_add(lead_steps(b.combo.leads.first().copied()))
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
        if global_empty && lines_empty {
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
                    // Flipping `bit` moves it to the OPPOSITE side!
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
                            // Moving `bit` to `!loss_in_e` turned `loss_w` into a win.
                            return Some(if !loss_in_e {
                                (east_st, west_st, true)
                            } else {
                                (west_st, east_st, true)
                            });
                        }
                    }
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

        // Case 2: All sampled witnesses won DD -> try certifying SD-live, else escalate/split.
        if any_win && !any_lose {
            let n_sh = st.valid_shapes.iter_ones().count();
            if n_sh <= 4 {
                self.solver.clear_hint_tt();
                self.solver.reset_search_limits(Some(item.budget));
                let (ok, _) = self.solver.can_make(&st, self.ctx, self.target);
                if !self.solver.aborted() && ok {
                    let leads = extract_line_leads(
                        &st,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        item.budget.min(300_000),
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
                    if let Some((win_c, lose_c, proved_mixed)) =
                        self.split_region_causal(&st, None, &win_ws, first_loss_witness)
                    {
                        if proved_mixed {
                            let wl = count_layouts(&win_c, self.ctx);
                            let wr = count_layouts(&lose_c, self.ctx);
                            if wl > 0 && wr > 0 && wl + wr == w {
                                self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                                self.push_global_item(2, wl, self.cfg.initial_dd_win_budget, win_c);
                                self.push_global_item(1, wr, self.cfg.initial_dd_win_budget, lose_c);
                                return;
                            }
                        }
                    }
                    if item.budget < 3_000_000 {
                        self.push_global_item(
                            1,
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
                    self.push_global_item(2, wl, self.cfg.initial_dd_win_budget, win_c);
                    self.push_global_item(if proved_mixed { 1 } else { 2 }, wr, self.cfg.initial_dd_win_budget, lose_c);
                    return;
                }
            }
            self.push_global_item(2, w, item.budget.saturating_mul(2).min(u64::MAX / 2), st);
            return;
        }

        // Case 3: Mixed witnesses -> counterfactual causal split!
        // `win_child` contains the winning witness (boost to tier 2 for depth-first drill-down).
        if let Some((win_child, lose_child, _)) =
            self.split_region_causal(&st, None, &win_ws, first_loss_witness)
        {
            let wl = count_layouts(&win_child, self.ctx);
            let wr = count_layouts(&lose_child, self.ctx);
            if wl > 0 && wr > 0 && wl + wr == w {
                self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                self.push_global_item(2, wl, self.cfg.initial_dd_win_budget, win_child);
                self.push_global_item(1, wr, self.cfg.initial_dd_win_budget, lose_child);
                return;
            }
        }
        self.push_global_item(1, w, item.budget.saturating_mul(2).min(u64::MAX / 2), st);
    }

    /// Handles a newly proven individually SD-winnable block `seed_st` from `GlobalDdStep`:
    /// - Spawns a `CandidateLine` for `leads[0]` if not yet represented.
    /// - Also probes any other unrepresented legal root play on `seed_st` so alternative opening
    ///   leads (e.g. `♥K` vs `♣A` on `4♠` T2) are never masked by move ordering!
    /// - Promotes any uncovered residual of `seed_st` onto the best existing line at `tier = 2`.
    fn route_global_live_block(&mut self, seed_st: State, leads: Vec<Card>) {
        if let Some(lead0) = leads.first().copied() {
            let lead_exists = self
                .lines
                .iter()
                .any(|l| l.combo.leads.first().copied() == Some(lead0));
            if !lead_exists {
                self.spawn_line(seed_st, leads.clone());
            }
        } else if self.lines.is_empty() {
            self.spawn_line(seed_st, leads.clone());
            return;
        }

        // Probe unrepresented distinct legal root plays on `seed_st` (each distinct lead is
        // spawned at most once).
        if matches!(
            self.root.current_player(),
            crate::types::Player::North | crate::types::Player::South
        ) {
            let mut root_plays: Vec<Card> = Vec::new();
            self.root.legal_moves_equiv(self.ctx, &mut root_plays);
            for c in root_plays {
                if self
                    .lines
                    .iter()
                    .any(|l| l.combo.leads.first().copied() == Some(c))
                {
                    continue;
                }
                let Some(st_after) = seed_st.apply_move(self.ctx, c) else {
                    continue;
                };
                self.solver.clear_hint_tt();
                self.solver.reset_search_limits(Some(150_000));
                let (ok, _) = self.solver.can_make(&st_after, self.ctx, self.target);
                if !self.solver.aborted() && ok {
                    self.spawn_line(seed_st, vec![c]);
                }
            }
        }

        // Re-insert uncovered residual of `seed_st` into the incumbent line at normal `tier = 1`
        // (scored fairly by `weight >> n_pins`) unless the incumbent already has 2+ states, so a
        // small multi-pin global block never preempts a fresh 1-state incumbent's heaviest unpinned
        // shapes before primary causal pin discovery runs.
        if let Some(bi) = self.best_line_idx() {
            let uncov = uncovered_weight_vs_combo(&self.root, self.ctx, &seed_st, &self.lines[bi].combo);
            if uncov > 0 {
                let promo_tier = if self.lines[bi].combo.states.len() >= 2 { 2 } else { 1 };
                let pieces = subtract_combo_from_state(&self.root, self.ctx, &seed_st, &self.lines[bi].combo);
                for p in pieces {
                    let pw = count_layouts(&p, self.ctx);
                    if pw > 0 {
                        self.lines[bi].subtract_from_pending(&self.root, self.ctx, &p);
                        self.lines[bi].push_item(
                            promo_tier,
                            pw,
                            self.cfg.initial_leaf_budget.max(300_000),
                            p,
                        );
                    }
                }
            }
        }
    }

    /// Offers an individually SD-winnable region `seed_st` that was PROVEN INCOMPATIBLE with an
    /// existing line `src_idx` as a new `CandidateLine` if `src_idx` is still contending
    /// (`src_idx == best_idx || UB(src_idx) > best_LB`) AND `seed_st \ ⋃_{same lead} Covered(L_j)`
    /// is non-empty.
    fn offer_incompatible_seed(&mut self, src_idx: usize, seed_st: State, leads: Vec<Card>) {
        if let Some(bi) = self.best_line_idx() {
            if src_idx != bi && self.lines[src_idx].ub() <= self.lines[bi].lb() {
                return;
            }
        }
        let target_lead = leads.first().copied();
        let best_lb = self.best_line_idx().map_or(0, |bi| self.lines[bi].lb());
        let src_forb = &self.lines[src_idx].forbidden;
        let mut rem = vec![seed_st];
        for (li, line) in self.lines.iter().enumerate() {
            if target_lead.is_some() && line.combo.leads.first().copied() != target_lead {
                continue;
            }
            // A conflict-constrained branch `line` (`!line.forbidden.is_empty()`) that has already
            // been pruned/capped at `UB(line) <= best_lb` with forbidden regions outside `src`'s
            // forbidden set must NOT block `src` from branching onto an unconstrained combination
            // containing `seed_st` (e.g. dropping `src`'s 1-layout conflict while keeping regions
            // that `line` had forbidden).
            if li != src_idx
                && !line.forbidden.is_empty()
                && line.ub() <= best_lb
                && line.forbidden.iter().any(|lf| {
                    let mut diff = vec![*lf];
                    for sf in src_forb {
                        let mut nxt = Vec::new();
                        for p in diff {
                            nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, sf));
                        }
                        diff = nxt;
                        if diff.is_empty() {
                            break;
                        }
                    }
                    diff.iter().any(|p| count_layouts(p, self.ctx) > 0)
                })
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
        let first_lead = leads.first().copied();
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
        let cur_best_lb = self.best_line_idx().map_or(0, |bi| self.lines[bi].lb());
        if first_lead.is_some()
            && self.lines.iter().any(|l| {
                l.combo.leads.first().copied() == first_lead
                    && (l.forbidden.is_empty() || l.ub() > cur_best_lb)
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

        if let Some(c0) = first_lead {
            if let Some(clean_after) = clean_seed.apply_move(self.ctx, c0) {
                if let Some(ra) = self.root.apply_move(self.ctx, c0) {
                    // Gather candidate symbolic pin families from `conflict_parent` (if present)
                    // or from the heaviest same-lead peer state otherwise.
                    let mut peer_fams: Vec<(u128, State, [u16; 4], [u16; 4])> = Vec::new();
                    if let Some(p_idx) = conflict_parent.filter(|&p| p < self.lines.len()) {
                        for st in &self.lines[p_idx].combo.states {
                            let (ope, opw) =
                                explicit_pins_relative_to_root(st, &self.root, self.ctx);
                            if ope == pe && opw == pw {
                                continue;
                            }
                            let w = count_layouts(st, self.ctx);
                            if w > 0 {
                                peer_fams.push((w, *st, ope, opw));
                            }
                        }
                        peer_fams.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                    } else {
                        let mut best_peer: Option<(u128, State, [u16; 4], [u16; 4])> = None;
                        for other in &self.lines {
                            if other.combo.leads.first().copied() != Some(c0) {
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
                            let Some(rep_after) = rep_st.apply_move(self.ctx, c0) else {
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
                        if conflict_parent.is_some() && !fam_compat && saw_false {
                            let (anti_pe, anti_pw) = if orig_npins == 2 {
                                (orig_pe, orig_pw)
                            } else {
                                (pe, pw)
                            };
                            let forb_st = if anti_pe != [0; 4] || anti_pw != [0; 4] {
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
                                    peer_st.valid_shapes,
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
                                .unwrap_or(peer_st)
                            } else {
                                peer_st
                            };
                            let fw = count_layouts(&forb_st, self.ctx);
                            forbidden_d.push(forb_st);
                            forbidden_w = forbidden_w.saturating_add(fw);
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
        if first_lead.is_some()
            && self.lines.iter().any(|l| {
                l.combo.leads.first().copied() == first_lead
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
        let mut line = CandidateLine {
            id,
            combo,
            forbidden: clean_forbidden,
            pending_live: BinaryHeap::new(),
            pending_dead: BinaryHeap::new(),
            pending_layouts: 0,
            unmergeable_layouts: 0,
            swept_pins: HashMap::new(),
            steps_taken: 0,
            seq: 0,
            hint_overlay: crate::exact_sd::FastHashMap::default(),
            vc_pruned_moves: HashSet::new(),
        };
        // Initialize exact per-shape disjoint partition of `U = root \ (C ∪ D)` (excluding known
        // `dead_shapes`) so residual steps operate on clean single-shape regions immediately!
        let has_same_lead_peer = first_lead.is_some_and(|c0| {
            self.lines
                .iter()
                .any(|l| l.combo.leads.first().copied() == Some(c0))
        });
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
                            l.combo.leads.first().copied() == first_lead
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
        let sweep_b = self.cfg.initial_leaf_budget.max(600_000);
        self.sweep_pin_with_hints(idx, pe, pw, sweep_b, true, false, true);
        let seed_npins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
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
                    // Conflict spawns already warmed `hint_tt` during `peer_fams` classification,
                    // so harvest all inherited families via fast hint-only sweeps now (escalating
                    // via active-pin re-sweep and peer fusion once scheduled by the worklist).
                    let do_warm = conflict_parent.is_none() && cn <= 1 && warmed_compat < 2;
                    if do_warm {
                        warmed_compat += 1;
                    }
                    self.sweep_pin_with_hints(idx, ope, opw, sweep_b, do_warm, false, do_warm);
                }
            }
        } else if (pe != [0; 4] || pw != [0; 4]) && count_layouts(&clean_seed, self.ctx) > 1 {
            self.sweep_pin_with_hints(idx, [0; 4], [0; 4], sweep_b, false, false, true);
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
                    let probe = match first_lead {
                        Some(c0) => match cand.apply_move(self.ctx, c0) {
                            Some(ca) => ca,
                            None => continue,
                        },
                        None => cand,
                    };
                    self.solver.reset_search_limits(Some(budget));
                    let (ok, _) = self.solver.can_make(&probe, self.ctx, self.target);
                    if !self.solver.aborted() && ok {
                        st = cand;
                        pe = pe2;
                        pw = pw2;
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
        let first_lead = self.lines[idx].combo.leads.first().copied();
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
            (budget / 10).max(35_000)
        };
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
                if swept_n_pins == 1 {
                    mixed_1pin_for_2pin.push((uncov, sh_st, probe));
                }
                continue;
            }
            to_check.push((n_fl, uncov, sh_st, probe));
        }

        #[cfg(not(target_arch = "wasm32"))]
        let mut ran_parallel = false;
        #[cfg(not(target_arch = "wasm32"))]
        if to_check.len() >= 4 && parallel_phase_a::is_parallel() {
            ran_parallel = true;
            let active_hints = self.solver.active_hint_slots();
            let outcomes = parallel_phase_a::run_phase_a(
                &to_check,
                self.ctx,
                self.target,
                phase_a_b,
                swept_n_pins <= 1,
                &active_hints,
            );
            for (&(n_fl, uncov, sh_st, probe), outcome) in to_check.iter().zip(outcomes) {
                match outcome {
                    parallel_phase_a::PhaseAOutcome::DdLoss(lw) => {
                        let sidx = sh_st.valid_shapes.iter_ones().next().unwrap_or(0);
                        let entry = self
                            .lead_shape_dd_losses
                            .entry((first_lead, sidx))
                            .or_default();
                        if entry.len() < 16 && !entry.contains(&lw) {
                            entry.push(lw);
                        }
                        if swept_n_pins == 1 {
                            mixed_1pin_for_2pin.push((uncov, sh_st, probe));
                        }
                    }
                    parallel_phase_a::PhaseAOutcome::Win(writes) => {
                        self.solver.replay_hint_writes(&writes);
                        winners.push(sh_st);
                        win_weight = win_weight.saturating_add(uncov);
                    }
                    parallel_phase_a::PhaseAOutcome::NonWin => {
                        non_winners.push((n_fl, uncov, sh_st, probe));
                    }
                }
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        let run_seq = !ran_parallel;
        #[cfg(target_arch = "wasm32")]
        let run_seq = true;

        if run_seq {
            for &(n_fl, uncov, sh_st, probe) in &to_check {
                let sidx = sh_st.valid_shapes.iter_ones().next().unwrap_or(0);
                // 2. Fast 2-witness concrete DD pre-filter (~0.3ms): skip symbolic Phase A on
                //    any shape where a concrete layout loses DD, and cache the loss in O(1) across
                //    all pin families and lines sharing `first_lead`!
                let shared = SharedState::from_state(&probe, self.ctx);
                let ws = extract_up_to_two_witnesses(&probe, self.ctx);
                let mut dd_loss: Option<([SuitMask; 4], [SuitMask; 4])> = None;
                let mut saw_win = false;
                for &(ew, ww) in &ws {
                    self.dd_concrete.reset_search_limits(Some(35_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() {
                        if ok {
                            saw_win = true;
                        } else {
                            dd_loss = Some((ew, ww));
                            break;
                        }
                    }
                }
                if dd_loss.is_none() && saw_win && n_fl > 16 && phase_a_b > 0 {
                    if swept_n_pins <= 1 {
                        for &(ew, ww) in &self.extract_covering_witnesses(&probe) {
                            if ws.contains(&(ew, ww)) {
                                continue;
                            }
                            self.dd_concrete.reset_search_limits(Some(25_000));
                            let (ok, _) = self
                                .dd_concrete
                                .can_make(&shared.to_dd_state(ew, ww), self.target);
                            if !self.dd_concrete.aborted() && !ok {
                                dd_loss = Some((ew, ww));
                                break;
                            }
                        }
                    } else if let Some((ew, ww)) = high_to_east_witness(&probe, self.ctx) {
                        if !ws.contains(&(ew, ww)) {
                            self.dd_concrete.reset_search_limits(Some(25_000));
                            let (ok, _) = self
                                .dd_concrete
                                .can_make(&shared.to_dd_state(ew, ww), self.target);
                            if !self.dd_concrete.aborted() && !ok {
                                dd_loss = Some((ew, ww));
                            }
                        }
                    }
                }
                if let Some(lw) = dd_loss {
                    let entry = self
                        .lead_shape_dd_losses
                        .entry((first_lead, sidx))
                        .or_default();
                    if entry.len() < 16 && !entry.contains(&lw) {
                        entry.push(lw);
                    }
                    if swept_n_pins == 1 {
                        mixed_1pin_for_2pin.push((uncov, sh_st, probe));
                    }
                    continue;
                }
                if phase_a_b == 0 {
                    non_winners.push((n_fl, uncov, sh_st, probe));
                    continue;
                }
                let pa_tx = self.solver.begin_hint_tx();
                self.solver.reset_search_limits(Some(phase_a_b));
                let pa_ok = self.solver.can_make_following_hints(&probe, self.ctx, self.target);
                self.solver.finish_hint_tx(pa_tx, pa_ok);
                if pa_ok {
                    winners.push(sh_st);
                    win_weight = win_weight.saturating_add(uncov);
                } else {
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
        let warmed_joint = win_weight.saturating_mul(4) >= total_cand_weight;
        let mut found_new_warm = false;
        let mut discovered_2pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
        let mut non_winners_copy_for_2pin: Vec<(u128, State, State)> = if swept_n_pins == 1 {
            let mut v: Vec<(u128, State, State)> = non_winners
                .iter()
                .map(|&(_, u, s, p)| (u, s, p))
                .collect();
            v.extend(mixed_1pin_for_2pin);
            v
        } else {
            Vec::new()
        };
        if warm_if_miss && !warmed_joint && !non_winners.is_empty() {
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
            let warm_mult = if swept_n_pins >= 2 { 2 } else { 3 };
            let total_warm_b = per_probe_b.saturating_mul(warm_mult);
            let mut failed_len_mask = [0u16; 4];
            let mut total_fails = 0usize;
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
                    // Persistent suit-length covering diversification: once 2+ warm probes have
                    // failed in this sweep, keep preferring heavy shapes with suit lengths outside
                    // `failed_len_mask` across subsequent passes as well — leaves single-regime
                    // pins completely untouched while sweeping EVERY compatible suit-break regime
                    // (e.g. multiple 5-1 breaks) of a multi-regime pin in one pass!
                    let pick_i = if total_fails < 2 {
                        0
                    } else {
                        remaining
                            .iter()
                            .enumerate()
                            .max_by_key(|&(_, &(_, uncov_c, ref st_c, _))| {
                                let novel: u32 = st_c
                                    .valid_shapes
                                    .iter_ones()
                                    .next()
                                    .map(|si| {
                                        let sh = self.ctx.shapes[si];
                                        (0..4)
                                            .filter(|&s| {
                                                (failed_len_mask[s] & (1u16 << sh[s])) == 0
                                            })
                                            .count() as u32
                                    })
                                    .unwrap_or(0)
                                    .min(3);
                                let score = uncov_c << (2 * novel);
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
                                continue;
                            }
                            match can_make_union(
                                &pair2,
                                self.ctx,
                                self.target,
                                &mut self.solver,
                                per_probe_b,
                            ) {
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
                                    Some(true)
                                } else {
                                    can_make_union(
                                        &trial_c,
                                        self.ctx,
                                        self.target,
                                        &mut self.solver,
                                        per_probe_b,
                                    )
                                }
                            }
                            other => other,
                        }
                    } else {
                        can_make_union(
                            &trial_c,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            per_probe_b,
                        )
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
                                let active_hints = self.solver.active_hint_slots();
                                let h_res = parallel_phase_a::run_hint_harvest(
                                    tail,
                                    self.ctx,
                                    self.target,
                                    harvest_b,
                                    &active_hints,
                                );
                                for (&rem_item, opt_writes) in tail.iter().zip(h_res) {
                                    if let Some(writes) = opt_writes {
                                        self.solver.replay_hint_writes(&writes);
                                        winners.push(rem_item.2);
                                        win_weight = win_weight.saturating_add(rem_item.1);
                                    } else {
                                        next_remaining.push(rem_item);
                                    }
                                }
                            }
                            if !harvest_par {
                                for &rem_item in tail {
                                    let h_tx = self.solver.begin_hint_tx();
                                    self.solver.reset_search_limits(Some(harvest_b));
                                    let h_ok = self.solver.can_make_following_hints(
                                        &rem_item.3,
                                        self.ctx,
                                        self.target,
                                    );
                                    self.solver.finish_hint_tx(h_tx, h_ok);
                                    if h_ok {
                                        winners.push(rem_item.2);
                                        win_weight = win_weight.saturating_add(rem_item.1);
                                    } else {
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
                            // Fast rejection: charge `1/4` for >=2-pin families (`1/8` for <=1-pin)
                            // so dead 2-pin cells don't run 16 full warm probes, while multi-regime
                            // 1-pins still explore every suit-break regime cleanly.
                            let rej_div = if swept_n_pins >= 2 { 4 } else { 8 };
                            spent = spent.saturating_add((per_probe_b / rej_div).max(20_000));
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
            if let (Some(seed_st), Some(c0)) = (incompat_seed, first_lead) {
                self.offer_incompatible_seed(idx, seed_st, vec![c0]);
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
            budget.saturating_mul(12)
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
        let mut saved_warm_writes: Vec<(u64, Card)> = Vec::new();
        let fill_cap = (budget / 3).max(120_000);
        let all_winners = winners.clone();
        let mut base_c_cached = compress_states_by_pins(&root_eff, self.ctx, &base_eff);
        compress_union_states(&mut base_c_cached);
        let mut base_c_dirty = false;
        let mut tried_lead_rewrite = false;
        // Note: `stack` pops from the back, so push `[mid..]` first and `[..mid]` last so the
        // heaviest half is ALWAYS verified and merged first!
        let mut stack: Vec<Vec<State>> = vec![winners];
        while let Some(chunk) = stack.pop() {
            if phase_b_spent >= phase_b_total {
                break;
            }
            if base_c_dirty {
                base_c_dirty = false;
                base_c_cached = compress_states_by_pins(&root_eff, self.ctx, &base_eff);
                compress_union_states(&mut base_c_cached);
            }
            if base_strict_dirty {
                base_strict_dirty = false;
                base_locked = LockedHintSet::new();
                let base_b = budget
                    .saturating_mul(2)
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
                if !b_ok
                    && (found_new_warm || warmed_joint)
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
                let chunk_fill = if chunk.len() == 1 { fill_cap } else { 0 };
                let chunk_repairs = if chunk.len() == 1 { 2 } else { 0 };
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
            if !ok && !base_strict_ok && phase_b_spent < phase_b_total {
                let mut chunk_c = compress_states_by_pins(&root_eff, self.ctx, &chunk_eff);
                let mut trial_c = Vec::with_capacity(base_c_cached.len() + chunk_c.len());
                trial_c.extend_from_slice(&base_c_cached);
                trial_c.append(&mut chunk_c);
                compress_union_states(&mut trial_c);
                let call_b2 = budget.min(phase_b_total.saturating_sub(phase_b_spent)).max(1);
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
                let worth_rewrite = base_c_cached.len() <= 3
                    || (!base_strict_ok && newly_merged.is_empty() && !tried_lead_rewrite)
                    || count_layouts(&chunk[0], self.ctx).saturating_mul(leaf_scale)
                        >= self.total_layouts;
                if worth_rewrite {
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
                base_c_dirty = !base_strict_ok && !stack.is_empty();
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
            } else if allow_spawn {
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
        if !newly_merged.is_empty() {
            self.solver.drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
            let sub_compressed = compress_states_by_pins(&self.root, self.ctx, &newly_merged);
            for st in &sub_compressed {
                self.lines[idx].subtract_from_pending(&self.root, self.ctx, st);
            }
        }
        let spawn_seed = if newly_merged.is_empty() {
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
        if let (Some(seed_st), Some(c0)) = (spawn_seed, first_lead) {
            self.offer_incompatible_seed(idx, seed_st, vec![c0]);
        }
        // Skip synchronous 2-pin fanout on opportunistic hint-only (`!warm_if_miss`) calls and on
        // freshly spawned conflict branches (they run full 2-pin discovery once scheduled).
        let in_fresh_conflict_spawn = !allow_spawn
            && self.lines[idx].steps_taken == 0
            && !self.lines[idx].forbidden.is_empty();
        if !warm_if_miss || in_fresh_conflict_spawn {
            return;
        }
        // E<->W 1-pin symmetry BEFORE 2-pin refinements: when a 1-pin `(x∈E)` just merged a
        // substantial share (`>= 1/128` of the deal), immediately harvest its warm mirror `(x∈W)`
        // (e.g. symmetric `Qx/QJ` drop on either side) while `(x∈E)`'s strategy hints are hot!
        if swept_n_pins == 1
            && merged_w > 0
            && merged_w.saturating_mul(32) >= self.lines[idx].lb().max(1)
            && !self.lines[idx].swept_pins.contains_key(&(pw, pe))
        {
            // On a fresh root 1-pin line (before any 2-pins enter `combo`), warm the symmetric
            // E<->W 1-pin mirror `(pw, pe)` first so both primary 1-pins join cleanly without
            // interference from one-sided 2-pin hints.
            let warm_mirror = self.lines[idx].steps_taken == 0
                && self.lines[idx].forbidden.is_empty()
                && self.lines[idx].combo.states.len() == 1;
            self.sweep_pin_with_hints(idx, pw, pe, budget, false, false, warm_mirror);
        }
        // If this 1-pin sweep had uncovered `non_winners` (even when Phase A was already warm!),
        // check diverse heaviest mixed shapes (anytime count scaling with `budget`, diversifying
        // across the pinned suit's length so e.g. both 4-2 and 3-3 breaks expose their 2-pin
        // refinements like `♣Q(W) ∧ ♣J(W)`!) using ALL winning witnesses.
        let max_2pins = 4usize.saturating_add((budget / 500_000) as usize);
        if swept_n_pins == 1
            && discovered_2pins.len() < max_2pins
            && !non_winners_copy_for_2pin.is_empty()
        {
            let pin_suit = (0..4).find(|&s| (pe[s] | pw[s]) != 0).unwrap_or(0);
            non_winners_copy_for_2pin.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let max_mixed = 4usize.saturating_add((budget / 500_000) as usize);
            let mut mixed_checked = 0usize;
            let mut probes_checked = 0usize;
            let max_probes = max_mixed.saturating_mul(3);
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
                    let shared = SharedState::from_state(&probe, self.ctx);
                    let ws = extract_up_to_two_witnesses(&probe, self.ctx);
                    let mut dd_win_ws: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::new();
                    let mut dd_loss_w: Option<([SuitMask; 4], [SuitMask; 4])> = None;
                    for &(ew, ww) in &ws {
                        self.dd_concrete.reset_search_limits(Some(35_000));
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
                                self.dd_concrete.reset_search_limits(Some(35_000));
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
                            self.dd_concrete.reset_search_limits(Some(35_000));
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
        // Skip synchronous 2-pin cascade on newly spawned conflict branches (`!allow_spawn &&
        // !allow_generalize` with `lines[idx].steps_taken == 0`): they still harvest all warm
        // 2-pins via fast hint-only sweeps and run full 2-pin warming once scheduled, avoiding
        // 30+s monolithic spawn cascades on non-winning branches!
        let in_fresh_conflict_spawn = !allow_spawn
            && self.lines[idx].steps_taken == 0
            && !self.lines[idx].forbidden.is_empty();
        let warm_2pin = !in_fresh_conflict_spawn
            && !newly_merged.is_empty()
            && merged_w.saturating_mul(64) >= total_cand_weight;
        let mut discovered_2pin_weights: Vec<u128> = Vec::new();
        if warm_2pin && swept_n_pins == 1 && !discovered_2pins.is_empty() {
            // Complete same-suit Boolean splits `{parent ∧ x∈E, parent ∧ x∈W}`: when a split
            // 2-pin `y∈W ∧ x∈E` was discovered from one witness, also include `y∈W ∧ x∈W`, then
            // order all candidate 2-pins by descending uncovered layout weight so the strictly
            // higher-probability branch (e.g. concentrated long-hand honors over split honors) is
            // always evaluated first!
            let base_len = discovered_2pins.len();
            for di in 0..base_len {
                let (dpe, dpw) = discovered_2pins[di];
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
                            if !discovered_2pins.contains(&(spe, spw))
                                && !self
                                    .lines[idx]
                                    .swept_pins
                                    .get(&(spe, spw))
                                    .is_some_and(|&pb| pb >= budget.max(750_000))
                            {
                                discovered_2pins.push((spe, spw));
                            }
                        }
                    }
                }
            }
            let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
            let mut scored_2pins: Vec<(u128, ([u16; 4], [u16; 4]))> = discovered_2pins
                .into_iter()
                .map(|(dpe, dpw)| {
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
                    (w2, (dpe, dpw))
                })
                .collect();
            scored_2pins.sort_by(|a, b| b.0.cmp(&a.0));
            discovered_2pin_weights = scored_2pins.iter().map(|&(w2, _)| w2).collect();
            discovered_2pins = scored_2pins.into_iter().map(|(_, p)| p).collect();
        }
        let two_pin_b = if warm_2pin {
            budget.max(750_000)
        } else {
            (budget / 2).max(300_000)
        };
        let mut sibling_2pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
        for (di, (pe2, pw2)) in discovered_2pins.into_iter().enumerate() {
            let pre_lb = self.lines[idx].lb();
            // Allow conflict-branch spawning on a heavy 2-pin (`uncovered >= pre_lb / 4`) so a
            // strictly superior 2-pin strategy (e.g. a double finesse conflicting with an early
            // unpinned drop seed) branches immediately rather than waiting for residual discovery.
            let spawn_2pin = allow_spawn
                && warm_2pin
                && discovered_2pin_weights
                    .get(di)
                    .is_some_and(|&w2| w2.saturating_mul(4) >= pre_lb.max(1));
            self.sweep_pin_with_hints(idx, pe2, pw2, two_pin_b, false, spawn_2pin, warm_2pin);
            let gain2 = self.lines[idx].lb().saturating_sub(pre_lb);
            // Boolean 2-variable partition completion: when a 2-pin cell `(pe2, pw2)` over cards
            // `{x, y}` meaningfully expands the line (scale-free `>= pre_lb / 16` relative to this
            // line's own LB, working uniformly on 9% and 65% deals!), also test the remaining
            // truth-table cells of `{x, y}` (E<->W mirror `(pw2, pe2)` plus same-side/split cells).
            if warm_2pin && gain2 > 0 && gain2.saturating_mul(32) >= pre_lb.max(1) {
                let mut union_cards = [0u16; 4];
                for s in 0..4 {
                    union_cards[s] = pe2[s] | pw2[s];
                }
                // Enumerate all 4 assignments of the 2 bits in `union_cards` to East vs West.
                let mut bits: [(usize, u16); 2] = [(0, 0); 2];
                let mut bi = 0usize;
                for s in 0..4 {
                    let mut m = union_cards[s];
                    while m != 0 && bi < 2 {
                        let b = 1u16 << (m.trailing_zeros() as u8);
                        m ^= b;
                        bits[bi] = (s, b);
                        bi += 1;
                    }
                }
                if bi == 2 {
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
                        if (ce, cw) != (pe2, pw2)
                            && !sibling_2pins.contains(&(ce, cw))
                            && !self.lines[idx].swept_pins.contains_key(&(ce, cw))
                        {
                            sibling_2pins.push((ce, cw));
                        }
                    }
                }
            }
        }
        if sibling_2pins.len() > 1 {
            let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
            let mut scored_sib: Vec<(u128, ([u16; 4], [u16; 4]))> = sibling_2pins
                .into_iter()
                .map(|(ce, cw)| {
                    let ws = build_state_with_explicit_pins(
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
                    (ws, (ce, cw))
                })
                .collect();
            scored_sib.sort_by(|a, b| b.0.cmp(&a.0));
            sibling_2pins = scored_sib.into_iter().map(|(_, p)| p).collect();
        }
        for (ce, cw) in sibling_2pins {
            if !self.lines[idx].swept_pins.contains_key(&(ce, cw)) {
                self.sweep_pin_with_hints(idx, ce, cw, two_pin_b, false, false, true);
            }
        }
    }

    /// Existential (any-strategy) unmergeability oracle via Lazy Viable-Move Pruning (`V_C`):
    /// returns `false` ONLY when mathematically proven that NO strategy winning `lines[idx].combo`
    /// can win ANY concrete layout in `r_after`. Zero fixed depth or budget caps!
    fn can_line_existentially_win(
        &mut self,
        idx: usize,
        first_lead: Card,
        root_after: &State,
        r_after: &State,
        budget: u64,
    ) -> bool {
        let c_after: Vec<State> = self.lines[idx]
            .combo
            .states
            .iter()
            .filter_map(|s| s.apply_move(self.ctx, first_lead))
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
        let Some(first_lead) = self.lines[idx].combo.leads.first().copied() else {
            self.lines[idx].pending_live.clear();
            self.lines[idx].pending_dead.clear();
            self.lines[idx].pending_layouts = 0;
            return;
        };
        let Some(root_after) = self.root.apply_move(self.ctx, first_lead) else {
            self.lines[idx].pending_live.clear();
            self.lines[idx].pending_dead.clear();
            self.lines[idx].pending_layouts = 0;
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
                if let Some(ra) = it.state.apply_move(self.ctx, first_lead) {
                    let n_fl: u32 = ra.floating.iter().map(|m| m.count_ones()).sum();
                    let eb = if n_fl > 18 {
                        (it.budget / 4).max(20_000)
                    } else {
                        it.budget
                    };
                    batch.push((ra, eb));
                    valid.push(it);
                } else {
                    self.lines[idx].unmergeable_layouts =
                        self.lines[idx].unmergeable_layouts.saturating_add(it.weight);
                }
            }
            let outcomes = parallel_phase_a::run_dd_dead_batch(&batch, self.ctx, self.target);
            for (it, out) in valid.into_iter().zip(outcomes) {
                match out {
                    parallel_phase_a::DdDeadOutcome::ProvenDead => {
                        self.lines[idx].unmergeable_layouts =
                            self.lines[idx].unmergeable_layouts.saturating_add(it.weight);
                        for oi in 0..self.lines.len() {
                            if oi != idx
                                && self.lines[oi].combo.leads.first().copied() == Some(first_lead)
                            {
                                let prev_pend = self.lines[oi].pending_layouts;
                                self.lines[oi].subtract_from_pending(&self.root, self.ctx, &it.state);
                                let removed = prev_pend.saturating_sub(self.lines[oi].pending_layouts);
                                self.lines[oi].unmergeable_layouts =
                                    self.lines[oi].unmergeable_layouts.saturating_add(removed);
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
        let Some(r_after) = r_st.apply_move(self.ctx, first_lead) else {
            self.lines[idx].unmergeable_layouts =
                self.lines[idx].unmergeable_layouts.saturating_add(w);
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
                self.lines[idx].unmergeable_layouts =
                    self.lines[idx].unmergeable_layouts.saturating_add(w);
                for oi in 0..self.lines.len() {
                    if oi != idx && self.lines[oi].combo.leads.first().copied() == Some(first_lead) {
                        let prev_pend = self.lines[oi].pending_layouts;
                        self.lines[oi].subtract_from_pending(&self.root, self.ctx, &r_st);
                        let removed = prev_pend.saturating_sub(self.lines[oi].pending_layouts);
                        self.lines[oi].unmergeable_layouts =
                            self.lines[oi].unmergeable_layouts.saturating_add(removed);
                    }
                }
                return;
            }
            if !ab
                && ce
                && !self.can_line_existentially_win(idx, first_lead, &root_after, &r_after, eff_dead_b)
            {
                self.lines[idx].unmergeable_layouts =
                    self.lines[idx].unmergeable_layouts.saturating_add(w);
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
                .filter_map(|s| s.apply_move(self.ctx, first_lead))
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
                self.sweep_pin_with_hints(idx, pe, pw, item.budget.max(400_000), true, true, true);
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
                if let Some((win_child, lose_child, proved_mixed)) =
                    self.split_region_causal(&r_st, Some(first_lead), &win_ws, loss_w)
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
                if let Some((win_child, lose_child, proved_mixed)) =
                    self.split_region_causal(&r_st, Some(first_lead), &win_ws, loss_w)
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

            // Fast 2-state incompatibility pre-check (`base_st ∪ {r_after}`): if `r_after` is
            // already incompatible with `line`'s core `base_st` alone, it is 100% mathematically
            // incompatible with `line` — avoids multi-state `can_make_union` aborts and spawns
            // genuinely distinct challengers (e.g. `♣7 → ♣9` vs `♣A, ♣K`) immediately!
            let base_incompat = if self.lines[idx].combo.states.len() >= 2 {
                self.lines[idx]
                    .combo
                    .states
                    .first()
                    .and_then(|s0| s0.apply_move(self.ctx, first_lead))
                    .map(|s0_after| {
                        let pair = compress_states_by_pins(&root_after, self.ctx, &[s0_after, r_after]);
                        can_make_union(&pair, self.ctx, self.target, &mut self.solver, item.budget)
                            == Some(false)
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
                item.budget,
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
                    self.sweep_pin_with_hints(idx, pe, pw, item.budget.max(400_000), true, true, true);
                    return;
                }
                Some(false) => {
                    // Proven incompatible with this line! If individually SD-winnable, offer as
                    // a new challenger line (depth-independent!).
                    if r_individually_ok {
                        self.offer_incompatible_seed(idx, r_st, vec![first_lead]);
                    }
                    // Base case: a concrete 1-layout region (`w == 1`) proven incompatible with
                    // `line` is 100% mathematically unmergeable (`Unm`) immediately!
                    if w == 1 {
                        self.lines[idx].unmergeable_layouts =
                            self.lines[idx].unmergeable_layouts.saturating_add(1);
                        return;
                    }
                    if !self.can_line_existentially_win(
                        idx,
                        first_lead,
                        &root_after,
                        &r_after,
                        item.budget,
                    ) {
                        self.lines[idx].unmergeable_layouts =
                            self.lines[idx].unmergeable_layouts.saturating_add(w);
                        return;
                    }
                    let child_tier = self.probe_witness_merge_tier(idx, first_lead, &root_after, &r_after, win_w, item.budget);
                    if let Some((left, right, _)) = self.split_region_causal(&r_st, Some(first_lead), &win_ws, loss_w) {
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
                    if !self.can_line_existentially_win(
                        idx,
                        first_lead,
                        &root_after,
                        &r_after,
                        item.budget,
                    ) {
                        if r_individually_ok {
                            self.offer_incompatible_seed(idx, r_st, vec![first_lead]);
                        }
                        self.lines[idx].unmergeable_layouts =
                            self.lines[idx].unmergeable_layouts.saturating_add(w);
                        return;
                    }
                    // If `r_st` (0 or 1 explicit pin) is proven individually SD-winnable after
                    // `first_lead` yet failed `line`'s `hint_tt` strategy and aborted full union,
                    // it represents a major alternative continuation (e.g. `♣T → ♣9` vs `♣T → ♣AK`,
                    // or `♥K` on `♥3-3` vs `♥4-2`). Offer it as a contending challenger line!
                    if r_individually_ok && item.budget >= 2_000_000 {
                        let (r_pe, r_pw) =
                            explicit_pins_relative_to_root(&r_st, &self.root, self.ctx);
                        let n_pins: u32 = r_pe
                            .iter()
                            .chain(r_pw.iter())
                            .map(|m| m.count_ones())
                            .sum();
                        let max_abort_spawn_pins = (item.budget / 1_000_000) as u32;
                        if n_pins <= max_abort_spawn_pins {
                            self.offer_incompatible_seed(idx, r_st, vec![first_lead]);
                        }
                    }
                    // Aborted: split multi-shape regions immediately, and split 1-shape regions
                    // only after escalating past `3M` nodes (~0.4s) so genuine 1-shape double-finesse
                    // regions (which prove in ~1.7M-2.7M nodes) certify whole before shattering!
                    let n_fl: u32 = r_st.floating.iter().map(|m| m.count_ones()).sum();
                    if r_st.valid_shapes.iter_ones().count() > 1
                        || (n_fl > 16 && item.budget >= 1_000_000)
                    {
                        if let Some((left, right, _)) = self.split_region_causal(&r_st, Some(first_lead), &win_ws, loss_w)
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
        if let Some((win_child, lose_child, proved_mixed)) = self.split_region_causal(&r_st, Some(first_lead), &win_ws, loss_w) {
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
        first_lead: Card,
        r_st: &State,
        win_child: &State,
        win_ws: &[([SuitMask; 4], [SuitMask; 4])],
        loss_w: Option<([SuitMask; 4], [SuitMask; 4])>,
        sweep_b: u64,
    ) {
        let max_pin_sweep = 2u32.saturating_add((sweep_b / 1_000_000) as u32);
        let pre_spawn_lines = self.lines.len();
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
                Some(first_lead),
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
        for (p_pe, p_pw) in pins {
            let p_npins: u32 = p_pe.iter().chain(p_pw.iter()).map(|m| m.count_ones()).sum();
            let can_spawn = self.lines.len() == pre_spawn_lines;
            let pre_lb = self.lines[idx].lb();
            self.sweep_pin_with_hints(idx, p_pe, p_pw, sweep_b, false, can_spawn, true);
            let p_gain = self.lines[idx].lb().saturating_sub(pre_lb);
            if p_npins == 1
                && p_gain > 0
                && p_gain.saturating_mul(32) >= pre_lb.max(1)
                && !self.lines[idx].swept_pins.contains_key(&(p_pw, p_pe))
            {
                self.sweep_pin_with_hints(idx, p_pw, p_pe, sweep_b, false, false, true);
            }
        }
    }

    fn probe_witness_merge_tier(
        &mut self,
        idx: usize,
        first_lead: Card,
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
            .filter_map(|s| s.apply_move(self.ctx, first_lead))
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
                if self.lines[a].lb() <= lb_b {
                    continue;
                }
                if self.lines[b].ub() > self.lines[a].lb() {
                    // Quick necessary condition: if `B` could still exceed `A`'s proven count,
                    // `Covered(B) ∪ Pending(B)` cannot be a subset of `Covered(A)`.
                    continue;
                }
                // Exact branch-and-bound pruning for same-lead `(C, D, U)` conflict branches:
                // if `B` is a conflict-excluded branch (`!B.forbidden.is_empty()`) sharing `A`'s
                // opening lead and `UB(B) <= LB(A)`, `B` can never beat `A` on that opening lead!
                if !self.lines[b].forbidden.is_empty()
                    && self.lines[b].combo.leads.first() == self.lines[a].combo.leads.first()
                {
                    dominated[b] = true;
                    self.strictly_pruned_count += 1;
                    break;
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
            let mut idx = 0usize;
            self.lines.retain(|_| {
                let keep = !dominated[idx];
                idx += 1;
                keep
            });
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
        // Both fixed-direction finesse lines (1236/1716 = 72.03% and 1230/1716 = 71.68%) are
        // non-strictly-dominated and must survive with exact LB == UB!
        let has_line_b = summary.iter().any(|&(_, lb, ub, _, _)| {
            (lb - (1230.0 / 1716.0 * 100.0)).abs() < 0.05
                && (ub - (1230.0 / 1716.0 * 100.0)).abs() < 0.05
        });
        assert!(
            has_line_b,
            "Expected non-strictly-dominated Line B (1230/1716 = 71.68% exact LB == UB) to survive, got {:?}",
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
}
