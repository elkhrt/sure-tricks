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
use std::time::{Duration, Instant};

use crate::count::count_layouts;
use crate::dd::DdSolver;
use crate::dominance::{
    can_ever_make_fast_with_tt_nodes, can_ever_make_fast_with_vc, split_dd_region_guided,
};
use crate::exact_sd::{
    build_state_with_explicit_pins, can_make_union, can_make_union_following_hints,
    can_make_union_following_hints_nodes, can_make_union_strict_hints_with_hull,
    compress_states_by_pins, explicit_pins_relative_to_root, extract_line_leads,
    extract_up_to_two_witnesses, generalize_merged_state, insert_merged_state_into_combo,
    subtract_combo_from_state, subtract_state_from_region, uncovered_weight_vs_combo,
    AnytimeSuitPlayConfig, AnytimeSuitPlayPhase, AnytimeSuitPlaySnapshot, SharedState,
    SingleDummyCombination,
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
            let sf: u32 = self.state.floating.iter().map(|m| m.count_ones()).sum();
            let of: u32 = other.state.floating.iter().map(|m| m.count_ones()).sum();
            return of
                .cmp(&sf)
                .then_with(|| other.budget.cmp(&self.budget))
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
    hint_overlay: HashMap<usize, Card>,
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
            regions_count: self.live_regions_count,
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
            if self.step_count % 32 == 0 {
                if let Some(bi) = self.best_line_idx() {
                    self.try_resweep_line_active_pin(bi);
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
    fn try_resweep_line_active_pin(&mut self, bi: usize) {
        if !self.lines[bi].has_work() {
            return;
        }
        // Pick the active pin family in `lines[bi].combo.states` with the LOWEST previously swept
        // budget (excluding `u64::MAX`, i.e. 100%-covered families, and skipping fully-pinned
        // concrete single layouts which have no other shapes to sweep). Prioritize compact
        // symbolic families (`n_pins <= 2`) before deep split states!
        let mut best_fam: Option<(bool, u64, u128, [u16; 4], [u16; 4])> = None;
        for st in &self.lines[bi].combo.states {
            let n_fl: u32 = st.floating.iter().map(|m| m.count_ones()).sum();
            if n_fl == 0 {
                continue;
            }
            let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
            let prev_b = self.lines[bi]
                .swept_pins
                .get(&(pe, pw))
                .copied()
                .unwrap_or(0);
            if prev_b == u64::MAX {
                continue;
            }
            let n_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
            let deep = n_pins > 2;
            let w = count_layouts(st, self.ctx);
            if best_fam.as_ref().map_or(true, |bf| {
                (deep, prev_b) < (bf.0, bf.1) || ((deep, prev_b) == (bf.0, bf.1) && w > bf.2)
            }) {
                best_fam = Some((deep, prev_b, w, pe, pw));
            }
        }
        // Also always include the unpinned family `([0; 4], [0; 4])` as an anytime re-sweep
        // candidate so any small unpinned shapes (e.g. void-minor shapes) get a fast
        // `can_make_following_hints` pass regardless of weight!
        let unpinned_prev_b = self.lines[bi]
            .swept_pins
            .get(&([0; 4], [0; 4]))
            .copied()
            .unwrap_or(0);
        if unpinned_prev_b != u64::MAX
            && best_fam
                .as_ref()
                .map_or(true, |bf| (false, unpinned_prev_b) < (bf.0, bf.1))
        {
            best_fam = Some((false, unpinned_prev_b, 0, [0; 4], [0; 4]));
        }
        // Also consider any 1-pin honor family `(pe, pw)` already proven on ANY other line that
        // `bi` has not yet swept with `warm_if_miss = true` (`prev_b == 0`): 1-pin honor
        // locations (e.g. `♦K(E)`, `♣Q(W)`, `♥J(E)`) are properties of the deal, not just one
        // opening lead!
        for (oi, other) in self.lines.iter().enumerate() {
            if oi == bi {
                continue;
            }
            for st in &other.combo.states {
                let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                let n_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                if n_pins != 1 {
                    continue;
                }
                if self.lines[bi].swept_pins.contains_key(&(pe, pw)) {
                    continue;
                }
                let uncov = uncovered_weight_vs_combo(&self.root, self.ctx, st, &self.lines[bi].combo);
                if uncov == 0 {
                    continue;
                }
                if best_fam.as_ref().map_or(true, |bf| {
                    (false, 0u64) < (bf.0, bf.1)
                        || ((false, 0u64) == (bf.0, bf.1) && uncov > bf.2)
                }) {
                    best_fam = Some((false, 0, uncov, pe, pw));
                }
            }
        }
        if let Some((_, prev_b, _, pe, pw)) = best_fam {
            let next_b = prev_b
                .max(self.cfg.initial_leaf_budget.max(400_000))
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
        // `LB(A) + uncov(B \ A)` (breaking ties by `uncov` descending) so the fusion most likely
        // to produce a new global `#1` line always fires first!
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
                    let opp_fl = if in_e {
                        w_ww[s] & state.floating[s]
                    } else {
                        w_ew[s] & state.floating[s]
                    };
                    if opp_fl == 0 {
                        continue;
                    }
                    let swap_bit = 1u16 << (opp_fl.trailing_zeros() as u8);
                    let mut e2 = w_ew;
                    let mut w2 = w_ww;
                    if in_e {
                        e2[s] = (e2[s] & !bit) | swap_bit;
                        w2[s] = (w2[s] & !swap_bit) | bit;
                    } else {
                        w2[s] = (w2[s] & !bit) | swap_bit;
                        e2[s] = (e2[s] & !swap_bit) | bit;
                    }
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
                    let opp_fl = if currently_in_e {
                        l_ww[s] & state.floating[s]
                    } else {
                        l_ew[s] & state.floating[s]
                    };
                    if opp_fl == 0 {
                        continue;
                    }
                    let swap_bit = 1u16 << (opp_fl.trailing_zeros() as u8);
                    let mut e2 = l_ew;
                    let mut w2 = l_ww;
                    if currently_in_e {
                        e2[s] = (e2[s] & !bit) | swap_bit;
                        w2[s] = (w2[s] & !swap_bit) | bit;
                    } else {
                        w2[s] = (w2[s] & !bit) | swap_bit;
                        e2[s] = (e2[s] & !swap_bit) | bit;
                    }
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
                    let opp_fl = if in_e {
                        w_ww[s] & state.floating[s]
                    } else {
                        w_ew[s] & state.floating[s]
                    };
                    if opp_fl == 0 {
                        continue;
                    }
                    let swap_bit = 1u16 << (opp_fl.trailing_zeros() as u8);
                    let mut e2 = w_ew;
                    let mut w2 = w_ww;
                    if in_e {
                        e2[s] = (e2[s] & !bit) | swap_bit;
                        w2[s] = (w2[s] & !swap_bit) | bit;
                    } else {
                        w2[s] = (w2[s] & !bit) | swap_bit;
                        e2[s] = (e2[s] & !swap_bit) | bit;
                    }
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
        let mut out = Vec::with_capacity(6);
        let mut first_sidx = None;
        let mut count_sh = 0usize;
        for si in st.valid_shapes.iter_ones() {
            if first_sidx.is_none() {
                first_sidx = Some(si);
            }
            count_sh += 1;
            if count_sh > 1 {
                break;
            }
        }
        if count_sh != 1 {
            return extract_up_to_two_witnesses(st, self.ctx);
        }
        let sidx = first_sidx.unwrap();
        let sh = self.ctx.shapes[sidx];
        const PATTERNS: [[bool; 4]; 6] = [
            [true, true, true, true],
            [false, false, false, false],
            [true, false, true, false],
            [false, true, false, true],
            [true, true, false, false],
            [false, false, true, true],
        ];
        for pat in PATTERNS {
            let mut ew = st.pinned_e;
            let mut ww = st.pinned_w;
            let mut valid = true;
            for s in 0..4 {
                let already_e = st.played_e[s] + st.pinned_e[s].count_ones() as u8;
                if sh[s] < already_e {
                    valid = false;
                    break;
                }
                let need_e = (sh[s] - already_e) as u32;
                let fl = st.floating[s];
                if need_e > fl.count_ones() {
                    valid = false;
                    break;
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
            if valid && !out.contains(&(ew, ww)) {
                out.push((ew, ww));
            }
        }
        if out.is_empty() {
            extract_up_to_two_witnesses(st, self.ctx)
        } else {
            out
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
                self.solver.reset_search_limits(Some(150_000));
                let (ok, _) = self.solver.can_make(&st_after, self.ctx, self.target);
                if !self.solver.aborted() && ok {
                    self.spawn_line(seed_st, vec![c]);
                }
            }
        }

        // Always promote `seed_st` to `tier = 2` on the best existing line that doesn't already
        // cover it, so it either merges or proves incompatible (even if another lead just spawned).
        if let Some(bi) = self.best_line_idx() {
            let uncov = uncovered_weight_vs_combo(&self.root, self.ctx, &seed_st, &self.lines[bi].combo);
            if uncov > 0 {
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
        let mut rem = vec![seed_st];
        for line in &self.lines {
            if target_lead.is_some() && line.combo.leads.first().copied() != target_lead {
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
        self.spawn_line_inner(u_st, leads, Some(src_idx));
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
        let clean_seed = self.unpin_seed(
            seed_st,
            first_lead,
            self.cfg.initial_leaf_budget.max(300_000),
        );
        // Suppress duplicate same-lead clones: if `unpin_seed` generalized a tiny sliver back
        // into a region already 100% covered by an existing line with the same opening lead,
        // skip spawning a redundant copy!
        if first_lead.is_some()
            && self.lines.iter().any(|l| {
                l.combo.leads.first().copied() == first_lead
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
                            if w > 1 {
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

                    let pair_b = self.cfg.initial_leaf_budget.max(600_000);
                    let mut active_reps_after: Vec<State> = vec![clean_after];
                    for (_, peer_st, ope, opw) in peer_fams {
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
                        for _ in 0..3 {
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
                                    break;
                                }
                            }
                        }
                        // If this parent pin family conflicted with `clean_seed` (never compatible
                        // across diverse reps), add it to `D_new` (`forbidden_d`) so this branch
                        // never re-absorbs the parent's conflicting local commitment!
                        if conflict_parent.is_some() && !fam_compat && saw_false {
                            forbidden_d.push(peer_st);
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
            hint_overlay: HashMap::new(),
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
        // Immediately sweep `clean_seed`'s pin family (and all compatible parent families!) across
        // all remaining shapes in `U = Ω \ (C ∪ D)` using the freshly warmed joint `hint_tt`!
        let sweep_b = self.cfg.initial_leaf_budget.max(600_000);
        self.sweep_pin_with_hints(idx, pe, pw, sweep_b, true, false, true);
        if !compat_reps.is_empty() {
            for (_, ope, opw) in compat_reps {
                self.sweep_pin_with_hints(idx, ope, opw, sweep_b, true, false, true);
            }
        } else if (pe != [0; 4] || pw != [0; 4]) && count_layouts(&clean_seed, self.ctx) > 1 {
            self.sweep_pin_with_hints(idx, [0; 4], [0; 4], sweep_b, false, false, true);
        }
        // Cross-pollinate 1-pin families already discovered on ANY existing line (1-pin honor
        // locations like `♦K(E)`, `♣Q(W)`, `♥J(E)` are properties of the deal, not just one lead!).
        // Uses `warm_if_miss = false` so it runs in ~10ms using the freshly warmed `hint_tt`!
        // Only run on multi-layout symbolic seeds (`w > 1`) so 1-layout concrete challengers on
        // small endplays don't prematurely absorb a conflicting sibling pin before exploring
        // sibling-uncovered layouts!
        if count_layouts(&clean_seed, self.ctx) > 1 {
            let mut peer_pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
            for (j, other) in self.lines.iter().enumerate() {
                if j == idx {
                    continue;
                }
                for st in &other.combo.states {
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
        let max_spawn_pins = 1u32.saturating_add((budget / 1_000_000) as u32);
        let allow_spawn = allow_spawn && swept_n_pins <= max_spawn_pins;

        // Phase A: fast concrete DD pre-filter (with O(1) cached loss lookup across all pin
        // families!) BEFORE running 1-shape `can_make_following_hints`. Any shape with a proven
        // concrete DD-losing layout can NEVER be 100% SD-winnable, saving millions of wasted
        // symbolic nodes on dead/mixed shapes!
        let phase_a_b = 60_000u64.saturating_add(budget.saturating_sub(600_000) / 8);
        let mut winners: Vec<State> = Vec::new();
        let mut non_winners: Vec<(u32, u128, State, State)> = Vec::new();
        let mut mixed_1pin_for_2pin: Vec<(u128, State, State)> = Vec::new();
        let mut win_weight = 0u128;
        let mut total_cand_weight = 0u128;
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
            // 2. Fast 2-witness concrete DD pre-filter (~0.3ms): skip symbolic Phase A on
            //    any shape where a concrete layout loses DD, and cache the loss in O(1) across
            //    all pin families and lines sharing `first_lead`!
            let shared = SharedState::from_state(&probe, self.ctx);
            let ws = extract_up_to_two_witnesses(&probe, self.ctx);
            let mut dd_loss: Option<([SuitMask; 4], [SuitMask; 4])> = None;
            for &(ew, ww) in &ws {
                self.dd_concrete.reset_search_limits(Some(60_000));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&shared.to_dd_state(ew, ww), self.target);
                if !self.dd_concrete.aborted() && !ok {
                    dd_loss = Some((ew, ww));
                    break;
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
            self.solver.reset_search_limits(Some(phase_a_b));
            if self.solver.can_make_following_hints(&probe, self.ctx, self.target) {
                winners.push(sh_st);
                win_weight = win_weight.saturating_add(uncov);
            } else {
                non_winners.push((n_fl, uncov, sh_st, probe));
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
            // Helper: collect all shapes already proven for `(pe, pw)` (in `combo` or `winners`)
            // so `remaining` can be ordered by L1 distance in the 4D shape lattice — visiting
            // adjacent shapes (e.g. `[2,4,3,4]` next to `[2,4,4,3]`) BEFORE distant dead shapes!
            let mut win_shapes: Vec<[u8; 4]> = Vec::new();
            for st in &self.lines[idx].combo.states {
                let (spe, spw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                if spe == pe && spw == pw {
                    for si in st.valid_shapes.iter_ones() {
                        win_shapes.push(self.ctx.shapes[si]);
                    }
                }
            }
            for st in &winners {
                for si in st.valid_shapes.iter_ones() {
                    win_shapes.push(self.ctx.shapes[si]);
                }
            }
            let min_l1_to_winners = |st: &State, ws: &[[u8; 4]]| -> u32 {
                if ws.is_empty() {
                    return 0;
                }
                let Some(si) = st.valid_shapes.iter_ones().next() else {
                    return u32::MAX;
                };
                let sh = self.ctx.shapes[si];
                ws.iter()
                    .map(|wsh| {
                        (0..4)
                            .map(|s| (sh[s] as i32 - wsh[s] as i32).unsigned_abs())
                            .sum::<u32>()
                    })
                    .min()
                    .unwrap_or(u32::MAX)
            };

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
            let total_warm_b = per_probe_b.saturating_mul(3);
            let mut remaining = non_winners;
            while !remaining.is_empty()
                && spent < total_warm_b
                && win_weight.saturating_mul(4) < total_cand_weight
            {
                remaining.sort_unstable_by(|a, b| {
                    let da = min_l1_to_winners(&a.2, &win_shapes);
                    let db = min_l1_to_winners(&b.2, &win_shapes);
                    da.cmp(&db).then_with(|| b.1.cmp(&a.1)).then_with(|| a.0.cmp(&b.0))
                });
                let mut warmed_this_pass = false;
                let mut next_remaining: Vec<(u32, u128, State, State)> = Vec::new();
                let mut idx_r = 0usize;
                while idx_r < remaining.len() {
                    let item_r = remaining[idx_r];
                    idx_r += 1;
                    if spent >= total_warm_b {
                        next_remaining.push(item_r);
                        next_remaining.extend_from_slice(&remaining[idx_r..]);
                        break;
                    }
                    let (_, uncov_r, sh_st, probe) = item_r;
                    // Fast concrete DD pre-filter (2 witnesses, ~0.5ms): skip any shape with a DD loss!
                    // If a 1-pin shape is MIXED (1 DD winner + 1 DD loser), extract its causal 2-pin
                    // refinement (e.g. `♣Q(W) ∧ ♣J(W)` double finesse from `♣Q(W)`) for a 10ms
                    // hint-only sweep after this 1-pin sweep finishes!
                    let shared = SharedState::from_state(&probe, self.ctx);
                    let ws = extract_up_to_two_witnesses(&probe, self.ctx);
                    let mut dd_win_w: Option<([SuitMask; 4], [SuitMask; 4])> = None;
                    let mut dd_loss_w: Option<([SuitMask; 4], [SuitMask; 4])> = None;
                    for &(ew, ww) in &ws {
                        self.dd_concrete.reset_search_limits(Some(60_000));
                        let (ok, _) = self
                            .dd_concrete
                            .can_make(&shared.to_dd_state(ew, ww), self.target);
                        if !self.dd_concrete.aborted() {
                            if ok {
                                if dd_win_w.is_none() {
                                    dd_win_w = Some((ew, ww));
                                }
                            } else if dd_loss_w.is_none() {
                                dd_loss_w = Some((ew, ww));
                            }
                        }
                    }
                    let n_fl_p: u32 = probe.floating.iter().map(|m| m.count_ones()).sum();
                    if dd_loss_w.is_none() && dd_win_w.is_some() && n_fl_p > 16 {
                        for &(ew, ww) in &self.extract_covering_witnesses(&probe) {
                            if ws.contains(&(ew, ww)) {
                                continue;
                            }
                            self.dd_concrete.reset_search_limits(Some(60_000));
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
                        if let Some(sidx) = sh_st.valid_shapes.iter_ones().next() {
                            let entry = self
                                .lead_shape_dd_losses
                                .entry((first_lead, sidx))
                                .or_default();
                            if entry.len() < 16 && !entry.contains(&lw) {
                                entry.push(lw);
                            }
                        }
                        if swept_n_pins == 1 && discovered_2pins.len() < 4 {
                            if let Some(ww0) = dd_win_w {
                                for p2 in self.discover_causal_pins(
                                    idx, &sh_st, first_lead, &[ww0], Some(lw), pe, pw, budget,
                                ) {
                                    if !discovered_2pins.contains(&p2) {
                                        discovered_2pins.push(p2);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    let mut trial = if core_reps.is_empty() {
                        base_eff.clone()
                    } else {
                        core_reps.clone()
                    };
                    trial.push(probe);
                    let trial_c = compress_states_by_pins(&root_eff, self.ctx, &trial);
                    // Two-stage Core-Rep warm: when `core_reps` has 2+ symbolic pin families,
                    // `trial_c` has 3+ states and cannot use 1-state `try_build_native_cond_union`.
                    // First warm `hint_tt` on `[core_reps[0], probe]` at full `per_probe_b`:
                    // - `Some(false)` is a 100%-sound proof that `trial_c` is also impossible.
                    // - `Some(true)` warms `hint_tt`, then `can_make_union_following_hints`
                    //   verifies the full `trial_c` in O(k) via sound public-hull `strict_hints`!
                    let warm_res = if core_reps.len() >= 2 {
                        let pair2 = compress_states_by_pins(
                            &root_eff,
                            self.ctx,
                            &[core_reps[0], probe],
                        );
                        match can_make_union(
                            &pair2,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            per_probe_b,
                        ) {
                            Some(false) => Some(false),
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
                            None => None,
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
                    match warm_res {
                        Some(true) => {
                            found_new_warm = true;
                            warmed_this_pass = true;
                            spent = spent.saturating_add((per_probe_b / 8).max(20_000));
                            winners.push(sh_st);
                            for si in sh_st.valid_shapes.iter_ones() {
                                win_shapes.push(self.ctx.shapes[si]);
                            }
                            win_weight = win_weight.saturating_add(uncov_r);
                            // Immediately harvest ALL remaining shapes that now pass `hint_tt`!
                            for &rem_item in &remaining[idx_r..] {
                                self.solver.reset_search_limits(Some(phase_a_b));
                                if self.solver.can_make_following_hints(
                                    &rem_item.3,
                                    self.ctx,
                                    self.target,
                                ) {
                                    winners.push(rem_item.2);
                                    for si in rem_item.2.valid_shapes.iter_ones() {
                                        win_shapes.push(self.ctx.shapes[si]);
                                    }
                                    win_weight = win_weight.saturating_add(rem_item.1);
                                } else {
                                    next_remaining.push(rem_item);
                                }
                            }
                            break;
                        }
                        Some(false) => {
                            // Fast rejection: charge a small fraction so dead shapes don't kill
                            // the warming loop before reaching true winning shapes!
                            spent = spent.saturating_add((per_probe_b / 8).max(15_000));
                            if allow_spawn && incompat_seed.is_none() {
                                self.solver.reset_search_limits(Some(per_probe_b));
                                let (ok, _) = self.solver.can_make(&probe, self.ctx, self.target);
                                if !self.solver.aborted() && ok {
                                    incompat_seed = Some(sh_st);
                                }
                            }
                        }
                        None => {
                            spent = spent.saturating_add(per_probe_b);
                            if allow_spawn && incompat_seed.is_none() {
                                self.solver.reset_search_limits(Some(per_probe_b));
                                let (ok, _) = self.solver.can_make(&probe, self.ctx, self.target);
                                if !self.solver.aborted() && ok {
                                    incompat_seed = Some(sh_st);
                                }
                            }
                        }
                    }
                }
                if !warmed_this_pass {
                    break;
                }
                remaining = next_remaining;
            }
        }
        // Record `budget` (not `u64::MAX`) when `any_aborted` is false so higher anytime budgets
        // can still re-sweep `(pe, pw)` if uncovered shapes remain!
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
        // Decomposable O(|chunk|) fast path: verify `base_eff` ONCE under immutable `hint_tt`
        // (with public `root_eff.valid_shapes` hull); while `hint_tt` is unmodified, every
        // subsequent chunk only needs `strict_hints(&chunk_eff)` instead of re-verifying all
        // existing states in `base_eff`!
        let mut newly_merged: Vec<State> = Vec::new();
        let mut rejected_winners: Vec<State> = Vec::new();
        let phase_b_total = budget.saturating_mul(12);
        let mut phase_b_spent = 0u64;
        let mut base_strict_ok = if base_eff.len() >= 2 {
            let base_c = compress_states_by_pins(&root_eff, self.ctx, &base_eff);
            let (b_ok, b_nodes) = can_make_union_strict_hints_with_hull(
                &base_c,
                root_eff.valid_shapes,
                self.ctx,
                self.target,
                &self.solver,
                (budget / 2).max(50_000),
            );
            phase_b_spent = phase_b_spent.saturating_add(b_nodes.max(1));
            b_ok
        } else {
            false
        };
        let mut stack: Vec<Vec<State>> = vec![winners];
        while let Some(chunk) = stack.pop() {
            if phase_b_spent >= phase_b_total {
                break;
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
            let call_b = budget.min(phase_b_total.saturating_sub(phase_b_spent)).max(1);
            let mut ok = false;
            if base_strict_ok {
                let chunk_c = compress_states_by_pins(&root_eff, self.ctx, &chunk_eff);
                let (c_ok, c_nodes) = can_make_union_strict_hints_with_hull(
                    &chunk_c,
                    root_eff.valid_shapes,
                    self.ctx,
                    self.target,
                    &self.solver,
                    call_b,
                );
                phase_b_spent = phase_b_spent.saturating_add(c_nodes.max(1));
                if c_ok {
                    ok = true;
                }
            }
            if !ok && phase_b_spent < phase_b_total {
                let mut trial = base_eff.clone();
                trial.extend_from_slice(&chunk_eff);
                let trial_c = compress_states_by_pins(&root_eff, self.ctx, &trial);
                let call_b2 = budget.min(phase_b_total.saturating_sub(phase_b_spent)).max(1);
                let (hint_ok, hint_nodes) = can_make_union_following_hints_nodes(
                    &trial_c,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    call_b2,
                );
                phase_b_spent = phase_b_spent.saturating_add(hint_nodes.max(1));
                if hint_ok {
                    ok = true;
                    // `can_make_union_following_hints_nodes` may have committed new hints.
                    base_strict_ok = false;
                } else if chunk.len() == 1 && phase_b_spent < phase_b_total {
                    let rem_b = (budget / 2)
                        .min(phase_b_total.saturating_sub(phase_b_spent))
                        .max(1);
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
                        base_strict_ok = false;
                    }
                }
            }
            if ok {
                base_eff.extend_from_slice(&chunk_eff);
                for st in chunk {
                    // Subtract existing `combo` first so `combo.states` remains 100% pairwise
                    // disjoint (never double-counting partially overlapping shapes!).
                    let pieces =
                        subtract_combo_from_state(&self.root, self.ctx, &st, &self.lines[idx].combo);
                    for piece in pieces {
                        if count_layouts(&piece, self.ctx) > 0 {
                            insert_merged_state_into_combo(
                                &self.root,
                                self.ctx,
                                self.total_layouts,
                                &mut self.lines[idx].combo,
                                piece,
                            );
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
        }
        let merged_w: u128 = newly_merged.iter().map(|s| count_layouts(s, self.ctx)).sum();
        let rejected_w: u128 = rejected_winners.iter().map(|s| count_layouts(s, self.ctx)).sum();
        if !newly_merged.is_empty() {
            self.solver.drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
            for st in &newly_merged {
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
        // If this 1-pin sweep had uncovered `non_winners` (even when Phase A was already warm!),
        // check the heaviest non-winners (~1ms) for ALL causally mixed 2-pin refinements (e.g.
        // `♣Q(W) ∧ ♣J(W)` double finesse from `♣Q(W)`) and run a ~10ms hint-only sweep on each!
        if swept_n_pins == 1 && discovered_2pins.is_empty() && !non_winners_copy_for_2pin.is_empty()
        {
            non_winners_copy_for_2pin.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for &(_, sh_st, probe) in non_winners_copy_for_2pin.iter().take(4) {
                let shared = SharedState::from_state(&probe, self.ctx);
                let ws = extract_up_to_two_witnesses(&probe, self.ctx);
                let mut dd_win_w: Option<([SuitMask; 4], [SuitMask; 4])> = None;
                let mut dd_loss_w: Option<([SuitMask; 4], [SuitMask; 4])> = None;
                for &(ew, ww) in &ws {
                    self.dd_concrete.reset_search_limits(Some(60_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() {
                        if ok {
                            if dd_win_w.is_none() {
                                dd_win_w = Some((ew, ww));
                            }
                        } else if dd_loss_w.is_none() {
                            dd_loss_w = Some((ew, ww));
                        }
                    }
                }
                let n_fl_p: u32 = probe.floating.iter().map(|m| m.count_ones()).sum();
                if dd_loss_w.is_none() && dd_win_w.is_some() && n_fl_p > 16 {
                    for &(ew, ww) in &self.extract_covering_witnesses(&probe) {
                        if ws.contains(&(ew, ww)) {
                            continue;
                        }
                        self.dd_concrete.reset_search_limits(Some(60_000));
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
                    if let Some(ww0) = dd_win_w {
                        for p2 in self.discover_causal_pins(
                            idx, &sh_st, first_lead, &[ww0], Some(lw), pe, pw, budget,
                        ) {
                            if !discovered_2pins.contains(&p2) {
                                discovered_2pins.push(p2);
                            }
                        }
                        if discovered_2pins.len() >= 4 {
                            break;
                        }
                    }
                }
            }
        }
        let two_pin_b = (budget / 2).max(300_000);
        let warm_2pin = !newly_merged.is_empty();
        for (pe2, pw2) in discovered_2pins {
            self.sweep_pin_with_hints(idx, pe2, pw2, two_pin_b, false, false, warm_2pin);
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
            self.solver.reset_search_limits(Some(single_b));
            let (r_ok, _) = self.solver.can_make(&r_after, self.ctx, self.target);
            if self.solver.aborted() {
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
                        || (n_fl > 16 && item.budget >= 3_000_000)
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
                                let (c_pe, c_pw) = explicit_pins_relative_to_root(
                                    &win_child,
                                    &self.root,
                                    self.ctx,
                                );
                                let n_pins: u32 = c_pe
                                    .iter()
                                    .chain(c_pw.iter())
                                    .map(|m| m.count_ones())
                                    .sum();
                                let sweep_b = item.budget.max(400_000);
                                let max_pin_sweep = 2u32.saturating_add((item.budget / 1_000_000) as u32);
                                if n_pins <= max_pin_sweep {
                                    self.sweep_pin_with_hints(idx, c_pe, c_pw, sweep_b, false, true, true);
                                }
                                // Also sweep any OTHER causally decisive 1-pin honors from `win_ws`
                                // (e.g. `♣Q in West` alongside `♦K in East`, or `♥J in West`
                                // alongside `♥A`) — each 1-pin is swept at most once per budget!
                                for (p_pe, p_pw) in self.discover_causal_pins(
                                    idx,
                                    &r_st,
                                    Some(first_lead),
                                    &win_ws,
                                    loss_w,
                                    [0; 4],
                                    [0; 4],
                                    sweep_b,
                                ) {
                                    self.sweep_pin_with_hints(idx, p_pe, p_pw, sweep_b, false, true, true);
                                }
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
                if let Some((win_child, lose_child, _)) =
                    self.split_region_causal(&r_st, Some(first_lead), &win_ws, loss_w)
                {
                    let wl = count_layouts(&win_child, self.ctx);
                    let wr = count_layouts(&lose_child, self.ctx);
                    if wl > 0 && wr > 0 && wl + wr == w {
                        self.lines[idx].push_item(2, wl, self.cfg.initial_leaf_budget.max(300_000), win_child);
                        self.lines[idx].push_item(1, wr, self.cfg.initial_leaf_budget.max(300_000), lose_child);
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
                    if r_individually_ok {
                        let (r_pe, r_pw) =
                            explicit_pins_relative_to_root(&r_st, &self.root, self.ctx);
                        let n_pins: u32 = r_pe
                            .iter()
                            .chain(r_pw.iter())
                            .map(|m| m.count_ones())
                            .sum();
                        let max_abort_spawn_pins = 1u32.saturating_add((item.budget / 1_000_000) as u32);
                        if n_pins <= max_abort_spawn_pins {
                            self.offer_incompatible_seed(idx, r_st, vec![first_lead]);
                        }
                    }
                    // Aborted: split multi-shape regions immediately, and split 1-shape regions
                    // only after escalating past `3M` nodes (~0.4s) so genuine 1-shape double-finesse
                    // regions (which prove in ~1.7M-2.7M nodes) certify whole before shattering!
                    let n_fl: u32 = r_st.floating.iter().map(|m| m.count_ones()).sum();
                    if r_st.valid_shapes.iter_ones().count() > 1
                        || (n_fl > 16 && item.budget >= 3_000_000)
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
                    let (c_pe, c_pw) =
                        explicit_pins_relative_to_root(&win_child, &self.root, self.ctx);
                    let n_pins: u32 = c_pe
                        .iter()
                        .chain(c_pw.iter())
                        .map(|m| m.count_ones())
                        .sum();
                    let sweep_b = item.budget.max(400_000);
                    let max_pin_sweep = 2u32.saturating_add((item.budget / 1_000_000) as u32);
                    if n_pins <= max_pin_sweep {
                        self.sweep_pin_with_hints(idx, c_pe, c_pw, sweep_b, false, true, true);
                    }
                    for (p_pe, p_pw) in self.discover_causal_pins(
                        idx,
                        &r_st,
                        Some(first_lead),
                        &win_ws,
                        loss_w,
                        [0; 4],
                        [0; 4],
                        sweep_b,
                    ) {
                        self.sweep_pin_with_hints(idx, p_pe, p_pw, sweep_b, false, true, true);
                    }
                }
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
}
