//! Unified priority-queue (worklist) single-dummy solver (`WorklistSymbolicSuitPlay`).
//!
//! Parallel alternative to the 6-phase `AnytimeSymbolicSuitPlay` pipeline in `exact_sd.rs`,
//! built around our design principles (`DESIGN_PRINCIPLES.md`):
//! - 100% exact symbolic proofs (zero Monte Carlo, zero strategy fusion).
//! - Unified `CandidateLine` model: every root line (incumbent, alternative opening lead, or
//!   later-trick challenger) tracks its own exact `[LB(L), UB(L)]` interval and persistent
//!   residual worklist (`pending_live` / `pending_dead`).
//! - Per-item iterative deepening: aborted items re-queue at `2×` node budget.
//! - Fast `hint_tt` batch sweeping preserved as a first-class work action (`LineBatchSweep`).
//! - Strict-dominance-only pruning at the root: a root line `B` is discarded ONLY when another
//!   root line `A` is proven to win all layouts `B` wins or could still win
//!   (`Covered(B) ∪ Pending(B) ⊆ Covered(A)` and `LB(A) > LB(B)`).

use std::collections::BinaryHeap;
use std::time::{Duration, Instant};

use crate::count::count_layouts;
use crate::dd::DdSolver;
use crate::dominance::{can_ever_make_fast_with_tt_nodes, split_dd_region_guided};
use crate::exact_sd::{
    build_explicit_strategy_for_states, build_state_with_explicit_pins, can_make_union,
    can_strategy_extension_ever_win, compress_states_by_pins, explicit_pins_relative_to_root,
    extend_combination_fixed_lead, extend_combination_over_uncovered_with_dead,
    extend_strategy_for_region, extract_line_leads, extract_up_to_two_witnesses,
    generalize_merged_state, insert_merged_state_into_combo, subtract_combo_from_state,
    subtract_state_from_region, uncovered_weight_vs_combo, AnytimeSuitPlayConfig,
    AnytimeSuitPlayPhase, AnytimeSuitPlaySnapshot, SharedState, SingleDummyCombination, Strategy,
};
use crate::solver::{SolveConfig, Solver};
use crate::state::{RootContext, State};
use crate::tt::TranspositionTable;
use crate::types::{Card, ShapeSet, SuitMask};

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
            // Depth-first on `dead_heap`: fewest floating cards first to certify DD-dead fast.
            let sf: u32 = self.state.floating.iter().map(|m| m.count_ones()).sum();
            let of: u32 = other.state.floating.iter().map(|m| m.count_ones()).sum();
            return of
                .cmp(&sf)
                .then_with(|| other.budget.cmp(&self.budget))
                .then_with(|| self.weight.cmp(&other.weight))
                .then_with(|| other.seq.cmp(&self.seq));
        }
        // Prefer lower budget tier first (resolve cheap fresh items before expensive retries),
        // then higher win_tier, then larger weight, then FIFO.
        other
            .budget
            .cmp(&self.budget)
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
            let sf: u32 = self.state.floating.iter().map(|m| m.count_ones()).sum();
            let of: u32 = other.state.floating.iter().map(|m| m.count_ones()).sum();
            return of
                .cmp(&sf)
                .then_with(|| other.budget.cmp(&self.budget))
                .then_with(|| self.weight.cmp(&other.weight))
                .then_with(|| other.seq.cmp(&self.seq));
        }
        other
            .budget
            .cmp(&self.budget)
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
    strategy: Option<Strategy>,
    strategy_complete: bool,
    strategy_tried_layouts: u128,
    pending_live: BinaryHeap<LineWorkItem>,
    pending_dead: BinaryHeap<LineWorkItem>,
    pending_layouts: u128,
    unmergeable_layouts: u128,
    sweep_pending: bool,
    sweep_count: u32,
    steps_since_sweep: u64,
    steps_taken: u64,
    seq: u32,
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
        self.sweep_pending || !self.pending_live.is_empty() || !self.pending_dead.is_empty()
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

    /// Subtracts an entire `SingleDummyCombination`'s states from all pending regions.
    fn subtract_combo_from_pending(
        &mut self,
        root: &State,
        ctx: &RootContext,
        combo: &SingleDummyCombination,
    ) {
        for st in &combo.states {
            if self.pending_live.is_empty() && self.pending_dead.is_empty() {
                self.pending_layouts = 0;
                break;
            }
            self.subtract_from_pending(root, ctx, st);
        }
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
    dd_live_states: Vec<State>,
    uncovered_live_witnesses: Vec<(usize, [SuitMask; 4], [SuitMask; 4])>,

    // Unified root-level CandidateLine pool (strict-dominance-only pruning!)
    lines: Vec<CandidateLine>,
    next_line_id: usize,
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
            dd_live_states: Vec::new(),
            uncovered_live_witnesses: Vec::new(),
            lines: Vec::new(),
            next_line_id: 0,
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
        alts.truncate(4);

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
            regions_count: self.dd_live_states.len(),
            residual_unmergeable_layouts: res_unm,
            residual_unknown_layouts: res_unk,
            residual_unmergeable_pct: pct(res_unm),
            residual_unknown_pct: pct(res_unk),
            best_combination: best_combo,
            alt_combinations: alts,
        }
    }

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

        // 2. Priority: any Tier-1 line (`UB > best_LB`, or the incumbent itself) with `sweep_pending`.
        let best_idx = self.best_line_idx();
        let best_lb = best_idx.map_or(0, |i| self.lines[i].lb());
        if let Some(sweep_idx) = self
            .lines
            .iter()
            .enumerate()
            .filter(|&(i, l)| l.sweep_pending && (Some(i) == best_idx || l.ub() > best_lb))
            .min_by_key(|&(_, l)| (l.steps_taken, l.id))
            .map(|(i, _)| i)
        {
            self.do_line_batch_sweep(sweep_idx);
            self.run_root_strict_dominance_pass();
            self.check_done();
            return true;
        }

        // 3. Steady-state deterministic 4-slot scheduler:
        //    Slot 0: GlobalDdStep (tightens UB of ALL lines & discovers new live seeds)
        //    Slot 1: Incumbent L* (highest LB)
        //    Slot 2: Optimistic contending challenger (highest UB > best_LB, fair round-robin)
        //    Slot 3: Incumbent/challenger OR periodic Tier-2 non-strictly-dominated line
        let slot = self.step_count % 4;
        let global_has_work = !self.dd_heap.is_empty() || !self.dead_heap.is_empty();
        let mut did_work = false;

        match slot {
            0 if global_has_work => {
                self.do_global_dd_step();
                did_work = true;
            }
            1 => {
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
                // Every 8th step, give a turn to a Tier-2 non-strictly-dominated line (if any);
                // otherwise work on incumbent / challenger / global.
                if self.step_count % 8 == 3 {
                    if let Some(t2) = self.pick_tier2_line(best_idx, best_lb) {
                        if self.lines[t2].sweep_pending {
                            self.do_line_batch_sweep(t2);
                        } else {
                            self.do_line_residual_step(t2);
                        }
                        did_work = true;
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
        if !did_work {
            if let Some(t2) = self.pick_tier2_line(best_idx, best_lb) {
                if self.lines[t2].sweep_pending {
                    self.do_line_batch_sweep(t2);
                } else {
                    self.do_line_residual_step(t2);
                }
                did_work = true;
            }
        }

        if self.step_count % 8 == 0 {
            self.run_root_strict_dominance_pass();
        }
        self.check_done();
        did_work
    }

    fn pick_contending_challenger(&self, best_idx: Option<usize>, best_lb: u128) -> Option<usize> {
        self.lines
            .iter()
            .enumerate()
            .filter(|&(i, l)| Some(i) != best_idx && l.ub() > best_lb && l.has_work())
            .min_by(|(_, a), (_, b)| {
                // Fair round-robin weighted by optimism: fewest steps first, ties by highest UB.
                a.steps_taken
                    .cmp(&b.steps_taken)
                    .then_with(|| b.ub().cmp(&a.ub()))
                    .then_with(|| a.id.cmp(&b.id))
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
                    l.sweep_pending = false;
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
        let mut seeded_any = false;
        for sidx in self.root.valid_shapes.iter_ones() {
            let mut sh_st = self.root;
            sh_st.valid_shapes = ShapeSet::EMPTY;
            sh_st.valid_shapes.set(sidx);
            sh_st.propagate_forced_pins(self.ctx);
            let w = count_layouts(&sh_st, self.ctx);
            if w > 0 {
                seeded_any = true;
                self.push_global_item(1, w, self.cfg.initial_dd_win_budget, sh_st);
            }
        }
        if !seeded_any {
            self.done = true;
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

    fn do_global_dd_step(&mut self) {
        // Interleave 1 dead_heap pop every 4 global steps so both DD_dead and DD_win advance.
        let use_dead = !self.dead_heap.is_empty()
            && (self.dd_heap.is_empty() || (self.step_count / 4) % 4 == 3);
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
        let mut first_win_witness: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        for &(ew, ww) in &witnesses {
            self.dd_concrete.reset_search_limits(Some(100_000));
            let (ok, _) = self
                .dd_concrete
                .can_make(&shared.to_dd_state(ew, ww), self.target);
            if !self.dd_concrete.aborted() {
                if ok {
                    any_win = true;
                    if first_win_witness.is_none() {
                        first_win_witness = Some((ew, ww));
                    }
                } else {
                    any_lose = true;
                }
            }
        }

        // Record winning witness for causal pin extraction in Pass 5b.
        if let Some((ew, ww)) = first_win_witness {
            let orig_sh = [
                ew[0].count_ones() as u8 + st.played_e[0],
                ew[1].count_ones() as u8 + st.played_e[1],
                ew[2].count_ones() as u8 + st.played_e[2],
                ew[3].count_ones() as u8 + st.played_e[3],
            ];
            if let Ok(sidx) = self.ctx.shapes.binary_search(&orig_sh) {
                if self.uncovered_live_witnesses.len() < 32 {
                    self.uncovered_live_witnesses.push((sidx, ew, ww));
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

        // Case 2: All sampled witnesses won DD -> try certifying SD-live, else split/escalate.
        if any_win && !any_lose {
            let n_sh = st.valid_shapes.iter_ones().count();
            // Only attempt full `can_make` directly when shape count is small (or after splits);
            // huge multi-shape regions split cleanly first so 1-shape regions certify fast!
            if n_sh <= 4 {
                self.solver.reset_search_limits(Some(item.budget));
                let (ok, _) = self.solver.can_make(&st, self.ctx, self.target);
                if !self.solver.aborted() && ok {
                    let leads = extract_line_leads(
                        &st,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        item.budget.min(150_000),
                    );
                    self.dd_win_layouts = self.dd_win_layouts.saturating_add(w);
                    self.dd_unknown_layouts = self.dd_unknown_layouts.saturating_sub(w);
                    self.dd_live_states.push(st);
                    self.route_global_live_block(st, leads);
                    return;
                }
            }
            if let Some((_, left, right)) = split_dd_region_guided(&st, self.ctx, None) {
                let wl = count_layouts(&left, self.ctx);
                let wr = count_layouts(&right, self.ctx);
                if wl > 0 && wr > 0 && wl + wr == w {
                    self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                    self.push_global_item(2, wl, self.cfg.initial_dd_win_budget, left);
                    self.push_global_item(2, wr, self.cfg.initial_dd_win_budget, right);
                    return;
                }
            }
            self.push_global_item(2, w, item.budget.saturating_mul(2).min(u64::MAX / 2), st);
            return;
        }

        // Case 3: Mixed witnesses -> split immediately.
        if let Some((_, left, right)) = split_dd_region_guided(&st, self.ctx, None) {
            let wl = count_layouts(&left, self.ctx);
            let wr = count_layouts(&right, self.ctx);
            if wl > 0 && wr > 0 && wl + wr == w {
                self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                self.push_global_item(1, wl, self.cfg.initial_dd_win_budget, left);
                self.push_global_item(1, wr, self.cfg.initial_dd_win_budget, right);
                return;
            }
        }
        self.push_global_item(1, w, item.budget.saturating_mul(2).min(u64::MAX / 2), st);
    }

    /// Handles a newly proven individually SD-winnable block `seed_st` from `GlobalDdStep`:
    /// - If no lines exist yet, or `seed_st`'s opening lead isn't represented yet, spawns a new
    ///   `CandidateLine` immediately.
    /// - Otherwise, pushes any uncovered residual of `seed_st` at high priority (`tier = 2`) onto
    ///   existing lines' `pending_live` queues so compatible blocks merge cleanly — and genuinely
    ///   incompatible blocks spawn a new challenger line inside `do_line_residual_step`!
    fn route_global_live_block(&mut self, seed_st: State, leads: Vec<Card>) {
        if self.lines.is_empty() {
            self.spawn_line(seed_st, leads);
            return;
        }
        // If this block uses a distinct opening lead not yet in `self.lines`, spawn a line for it
        // (preserving all non-strictly-dominated root opening plays!).
        if let Some(lead0) = leads.first().copied() {
            let lead_exists = self
                .lines
                .iter()
                .any(|l| l.combo.leads.first().copied() == Some(lead0));
            if !lead_exists {
                self.spawn_line(seed_st, leads);
                return;
            }
        }
        // Otherwise, promote `seed_st` to `tier = 2` on the best line that doesn't already cover it,
        // so it either merges or proves incompatible (which then spawns a genuinely distinct line!).
        if let Some(bi) = self.best_line_idx() {
            let uncov = uncovered_weight_vs_combo(&self.root, self.ctx, &seed_st, &self.lines[bi].combo);
            if uncov > 0 {
                // Subtract `seed_st` from existing `pending` to keep the disjoint invariant, then
                // re-insert its exact uncovered pieces at high priority (`tier = 2`).
                let pieces = subtract_combo_from_state(&self.root, self.ctx, &seed_st, &self.lines[bi].combo);
                for p in pieces {
                    let pw = count_layouts(&p, self.ctx);
                    if pw > 0 {
                        self.lines[bi].subtract_from_pending(&self.root, self.ctx, &p);
                        self.lines[bi].push_item(2, pw, self.cfg.initial_leaf_budget.max(300_000), p);
                    }
                }
            }
        }
    }

    /// Offers an individually SD-winnable region `seed_st` that was PROVEN INCOMPATIBLE with an
    /// existing line as a new `CandidateLine` if `seed_st \ ⋃_j Covered(L_j)` is non-empty.
    fn offer_incompatible_seed(&mut self, seed_st: State, leads: Vec<Card>) {
        let mut rem = vec![seed_st];
        for line in &self.lines {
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
        self.spawn_line(u_st, leads);
    }

    fn spawn_line(&mut self, seed_st: State, leads: Vec<Card>) {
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
            seed_st,
        );
        if combo.layouts == 0 {
            return;
        }
        let id = self.next_line_id;
        self.next_line_id += 1;
        let mut line = CandidateLine {
            id,
            combo,
            strategy: None,
            strategy_complete: false,
            strategy_tried_layouts: 0,
            pending_live: BinaryHeap::new(),
            pending_dead: BinaryHeap::new(),
            pending_layouts: 0,
            unmergeable_layouts: 0,
            sweep_pending: true,
            sweep_count: 0,
            steps_since_sweep: 0,
            steps_taken: 0,
            seq: 0,
        };
        // Initialize exact per-shape disjoint partition of `root \ seed_st` (excluding known
        // `dead_shapes`) so residual steps operate on clean single-shape regions immediately!
        for sidx in self.root.valid_shapes.iter_ones() {
            if self.dead_shapes.contains(sidx) {
                continue;
            }
            let mut sh_st = self.root;
            sh_st.valid_shapes = ShapeSet::EMPTY;
            sh_st.valid_shapes.set(sidx);
            sh_st.propagate_forced_pins(self.ctx);
            for rem in subtract_combo_from_state(&self.root, self.ctx, &sh_st, &line.combo) {
                let w = count_layouts(&rem, self.ctx);
                if w > 0 {
                    line.push_item(1, w, self.cfg.initial_leaf_budget.max(300_000), rem);
                }
            }
        }
        self.lines.push(line);
    }

    fn do_line_batch_sweep(&mut self, idx: usize) {
        let scale = 1.25_f64.powi(self.lines[idx].sweep_count.min(20) as i32);
        let time_budget = Some(Duration::from_secs((4.0 * scale).round() as u64));
        let node_budget = ((self.cfg.initial_leaf_budget.max(300_000)) as f64 * scale) as u64;

        // Prune uncovered witnesses already covered by best line.
        if let Some(bi) = self.best_line_idx() {
            let clauses = &self.lines[bi].combo.clauses;
            let shapes = &self.ctx.shapes;
            self.uncovered_live_witnesses.retain(|&(sidx, ew, _)| {
                !clauses.iter().any(|cl| cl.eval(&shapes[sidx], &ew))
            });
        }

        let prev_l = self.lines[idx].combo.layouts;
        let ext_opt = if self.lines[idx].sweep_count >= 1
            && self.lines[idx].combo.leads.first().is_some()
        {
            extend_combination_fixed_lead(
                &self.root,
                self.ctx,
                self.target,
                self.total_layouts,
                &self.lines[idx].combo,
                time_budget,
                node_budget,
                self.cfg.tt_mb,
                self.dead_shapes,
                &self.dd_live_states,
                &self.uncovered_live_witnesses,
            )
        } else {
            extend_combination_over_uncovered_with_dead(
                &self.root,
                self.ctx,
                self.target,
                self.total_layouts,
                &self.lines[idx].combo,
                time_budget,
                node_budget,
                self.cfg.tt_mb,
                self.dead_shapes,
                &self.dd_live_states,
                &self.uncovered_live_witnesses,
            )
        };
        if let Some(ext) = ext_opt {
            if ext.layouts > prev_l {
                self.lines[idx].combo = ext;
                self.lines[idx].strategy = None;
                self.lines[idx].strategy_complete = false;
                let combo_clone = self.lines[idx].combo.clone();
                self.lines[idx].subtract_combo_from_pending(&self.root, self.ctx, &combo_clone);
            }
        }
        self.lines[idx].sweep_count = self.lines[idx].sweep_count.saturating_add(1);
        self.lines[idx].sweep_pending = false;
        self.lines[idx].steps_since_sweep = 0;
        self.lines[idx].steps_taken = self.lines[idx].steps_taken.saturating_add(1);
    }

    fn ensure_line_strategy(&mut self, idx: usize) {
        if self.lines[idx].strategy.is_some()
            || self.lines[idx].strategy_tried_layouts == self.lines[idx].combo.layouts
        {
            return;
        }
        self.lines[idx].strategy_tried_layouts = self.lines[idx].combo.layouts;
        let Some(first_lead) = self.lines[idx].combo.leads.first().copied() else {
            return;
        };
        let states_root = self.lines[idx].combo.states.clone();
        if states_root.is_empty() {
            return;
        }
        let comp = compress_states_by_pins(&self.root, self.ctx, &states_root);
        let scale = 1.25_f64.powi(self.lines[idx].sweep_count.min(20) as i32);
        let full_cap = (800_000.0 * scale) as u64;
        let full_tree_cap = (8_192.0 * scale) as usize;
        if let Some(strat) = build_explicit_strategy_for_states(
            &comp,
            self.ctx,
            self.target,
            Some(first_lead),
            &mut self.solver,
            full_cap,
            full_tree_cap,
            u8::MAX,
        ) {
            self.lines[idx].strategy = Some(strat);
            self.lines[idx].strategy_complete = true;
            return;
        }
        let partial_cap = (400_000.0 * scale) as u64;
        let partial_tree_cap = (4_096.0 * scale) as usize;
        let base_plies = 16u8.saturating_add(self.lines[idx].sweep_count.min(8) as u8 * 2);
        for cap_plies in [base_plies, 12, 8, 4] {
            if let Some(strat) = build_explicit_strategy_for_states(
                &comp[..1],
                self.ctx,
                self.target,
                Some(first_lead),
                &mut self.solver,
                partial_cap,
                partial_tree_cap,
                cap_plies,
            ) {
                self.lines[idx].strategy = Some(strat);
                self.lines[idx].strategy_complete = false;
                return;
            }
        }
    }

    fn do_line_residual_step(&mut self, idx: usize) {
        self.lines[idx].steps_taken = self.lines[idx].steps_taken.saturating_add(1);
        self.lines[idx].steps_since_sweep = self.lines[idx].steps_since_sweep.saturating_add(1);
        // Exponentially spaced escalating `LineBatchSweep` (`4, 8, 16, 32, 64` steps since last
        // sweep) so newly spawned challengers quickly get follow-up sweeps at higher budgets
        // without exploding sweep frequency!
        let next_gap = 4u64 << self.lines[idx].sweep_count.min(4);
        if self.lines[idx].steps_since_sweep >= next_gap
            && !self.lines[idx].pending_live.is_empty()
        {
            self.lines[idx].sweep_pending = true;
        }
        let Some(first_lead) = self.lines[idx].combo.leads.first().copied() else {
            self.lines[idx].sweep_pending = true;
            return;
        };
        let Some(root_after) = self.root.apply_move(self.ctx, first_lead) else {
            self.lines[idx].pending_live.clear();
            self.lines[idx].pending_dead.clear();
            self.lines[idx].pending_layouts = 0;
            return;
        };

        self.ensure_line_strategy(idx);

        // Interleave 1 dead_pending pop every 3 live pops so both LB and UB tighten.
        let use_dead = !self.lines[idx].pending_dead.is_empty()
            && (self.lines[idx].pending_live.is_empty() || self.lines[idx].steps_taken % 3 == 0);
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

        // Concrete witness check after `first_lead`.
        let shared = SharedState::from_state(&r_after, self.ctx);
        let witnesses = extract_up_to_two_witnesses(&r_after, self.ctx);
        let mut win_w: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        let mut loss_w: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        for &(ew, ww) in &witnesses {
            self.dd_concrete.reset_search_limits(Some(100_000));
            let (ok, _) = self
                .dd_concrete
                .can_make(&shared.to_dd_state(ew, ww), self.target);
            if !self.dd_concrete.aborted() {
                if ok && win_w.is_none() {
                    win_w = Some((ew, ww));
                } else if !ok && loss_w.is_none() {
                    loss_w = Some((ew, ww));
                }
            }
        }

        // Case A: All sampled witnesses failed DD after `first_lead` -> try certifying Unm, else split.
        if win_w.is_none() && loss_w.is_some() {
            let n_fl: u32 = r_after.floating.iter().map(|m| m.count_ones()).sum();
            let eff_dead_b = if n_fl > 18 {
                (item.budget / 4).max(20_000)
            } else {
                item.budget
            };
            let ever_win = if let Some(ref strat) = self.lines[idx].strategy {
                can_strategy_extension_ever_win(
                    strat,
                    &r_st,
                    self.ctx,
                    self.target,
                    eff_dead_b,
                    &mut self.dd_concrete,
                    &mut self.dead_tt,
                )
            } else {
                let (ce, ab, _) = can_ever_make_fast_with_tt_nodes(
                    &r_after,
                    self.ctx,
                    self.target,
                    eff_dead_b,
                    &mut self.dd_concrete,
                    &mut self.dead_tt,
                    None,
                );
                ab || ce
            };
            if !ever_win {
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
            // Fast O(|R|) path if explicit Strategy tree is complete!
            if self.lines[idx].strategy_complete {
                let scale = 1.25_f64.powi(self.lines[idx].sweep_count.min(20) as i32);
                let ext_tree_cap = (120_000.0 * scale) as usize;
                if let Some(ref strat) = self.lines[idx].strategy {
                    if let Ok(Some(ext_strat)) = extend_strategy_for_region(
                        strat,
                        &r_st,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        item.budget,
                        ext_tree_cap,
                    ) {
                        self.lines[idx].strategy = Some(ext_strat);
                        let gen_st = generalize_merged_state(
                            &self.root,
                            &root_after,
                            self.ctx,
                            self.target,
                            first_lead,
                            &self.lines[idx].combo,
                            r_st,
                            &mut self.solver,
                            item.budget.min(100_000),
                        );
                        let prev_states = self.lines[idx].combo.states.len();
                        insert_merged_state_into_combo(
                            &self.root,
                            self.ctx,
                            self.total_layouts,
                            &mut self.lines[idx].combo,
                            gen_st,
                        );
                        self.lines[idx].subtract_from_pending(&self.root, self.ctx, &gen_st);
                        if self.lines[idx].combo.states.len() > prev_states {
                            self.lines[idx].sweep_pending = true;
                        }
                        return;
                    }
                }
            }

            // General fallback: check individual SD-winnability first, then `can_make_union`.
            let single_b = (item.budget / 2).max(100_000);
            self.solver.reset_search_limits(Some(single_b));
            let (r_ok, _) = self.solver.can_make(&r_after, self.ctx, self.target);
            let r_individually_ok = !self.solver.aborted() && r_ok;
            if !self.solver.aborted() && !r_ok {
                if let Some((_, left, right)) = split_dd_region_guided(&r_st, self.ctx, None) {
                    let wl = count_layouts(&left, self.ctx);
                    let wr = count_layouts(&right, self.ctx);
                    if wl > 0 && wr > 0 && wl + wr == w {
                        self.lines[idx].push_item(2, wl, item.budget, left);
                        self.lines[idx].push_item(2, wr, item.budget, right);
                        return;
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

            let mut trial_after: Vec<State> = self.lines[idx]
                .combo
                .states
                .iter()
                .filter_map(|s| s.apply_move(self.ctx, first_lead))
                .collect();
            trial_after.push(r_after);
            let trial_after = compress_states_by_pins(&root_after, self.ctx, &trial_after);

            match can_make_union(
                &trial_after,
                self.ctx,
                self.target,
                &mut self.solver,
                item.budget,
            ) {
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
                        item.budget.min(100_000),
                    );
                    let prev_states = self.lines[idx].combo.states.len();
                    insert_merged_state_into_combo(
                        &self.root,
                        self.ctx,
                        self.total_layouts,
                        &mut self.lines[idx].combo,
                        gen_st,
                    );
                    self.lines[idx].strategy = None;
                    self.lines[idx].strategy_complete = false;
                    self.lines[idx].subtract_from_pending(&self.root, self.ctx, &gen_st);
                    if self.lines[idx].combo.states.len() > prev_states {
                        self.lines[idx].sweep_pending = true;
                    }
                    return;
                }
                Some(false) => {
                    // Proven incompatible with this line! If individually SD-winnable, offer as
                    // a new challenger line (depth-independent!).
                    if r_individually_ok {
                        self.offer_incompatible_seed(r_st, vec![first_lead]);
                    }
                    // Base case: a concrete 1-layout region (`w == 1`) proven incompatible with
                    // `line` is 100% mathematically unmergeable (`Unm`) immediately!
                    if w == 1 {
                        self.lines[idx].unmergeable_layouts =
                            self.lines[idx].unmergeable_layouts.saturating_add(1);
                        return;
                    }
                    if let Some(ref strat) = self.lines[idx].strategy {
                        if !can_strategy_extension_ever_win(
                            strat,
                            &r_st,
                            self.ctx,
                            self.target,
                            item.budget,
                            &mut self.dd_concrete,
                            &mut self.dead_tt,
                        ) {
                            self.lines[idx].unmergeable_layouts =
                                self.lines[idx].unmergeable_layouts.saturating_add(w);
                            return;
                        }
                    }
                    let child_tier = self.probe_witness_merge_tier(idx, first_lead, &root_after, &r_after, win_w, item.budget);
                    if let Some((_, left, right)) = split_dd_region_guided(&r_st, self.ctx, None) {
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
                    // Aborted: split multi-shape regions immediately, else double budget.
                    if r_st.valid_shapes.iter_ones().count() > 1 {
                        if let Some((_, left, right)) = split_dd_region_guided(&r_st, self.ctx, None)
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

        // Case C: Mixed witnesses -> split immediately.
        if let Some((_, left, right)) = split_dd_region_guided(&r_st, self.ctx, None) {
            let wl = count_layouts(&left, self.ctx);
            let wr = count_layouts(&right, self.ctx);
            if wl > 0 && wr > 0 && wl + wr == w {
                self.lines[idx].push_item(1, wl, item.budget, left);
                self.lines[idx].push_item(1, wr, item.budget, right);
                return;
            }
        }
        self.lines[idx].push_item(1, w, item.budget.saturating_mul(2).min(u64::MAX / 2), r_st);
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
            budget.min(300_000),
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

        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 7, AnytimeSuitPlayConfig::default());
        let mut steps = 0u32;
        while !wl.is_done() && steps < 4000 {
            wl.step();
            steps += 1;
        }
        let summary = wl.lines_summary();
        let snap = wl.snapshot();
        assert!(
            wl.is_done(),
            "Expected head-to-head deal to converge to done=true within 4000 steps, got lines={:?}",
            summary
        );
        assert_eq!(
            snap.best_combination.layouts, 1236,
            "Line A (♥3-3 or ♣Q in W + singleton drops) must be exactly 1236/1716 (72.03%), got {}/1716; lines={:?}",
            snap.best_combination.layouts, summary
        );
        // Line A must also prove exact UB == LB (zero unknown remaining)!
        assert!(
            (summary[0].1 - summary[0].2).abs() < 0.05,
            "Expected Line A to prove exact LB == UB, got {:?}",
            summary[0]
        );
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
}
