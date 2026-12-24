//! Unified anytime exact single-dummy solver (`WorklistSymbolicSuitPlay`).
//!
//! Built around `DESIGN_PRINCIPLES.md`:
//! - 100% exact symbolic proofs (zero Monte Carlo, zero strategy fusion).
//! - Unified `CandidateLine` `(C, D, U)` model: every root branch tracks its own certified
//!   covered set `C`, conflict-excluded set `D`, residual worklist `U = pending_live ∪ pending_dead`,
//!   exact `[LB(L), UB(L)]` bounds, and public-information strategy hint overlay.
//! - Smooth deterministic weighted-deficit scheduling across incumbent, contending challengers,
//!   incremental root-lead discovery, same-lead conflict branches, global DD bounds, and Tier-2 lines.
//! - Per-item iterative deepening: aborted probes and pin-family sweeps re-queue at `2×` budget.
//! - Strict-dominance-only pruning across distinct opening leads at the root (`DD_live(B) ⊆ Covered(A)`
//!   and `LB(A) > LB(B)`), with exact branch-and-bound scoped solely to same-lead conflict branches.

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


mod global_dd;
mod line_step;
pub(crate) mod parallel;
mod pin_sweep;
mod upgrade;
#[cfg(test)]
mod tests;

#[cfg(not(target_arch = "wasm32"))]
use parallel::parallel_phase_a;
use parallel::{
    core_dd_screen, covering_witnesses_for, high_to_east_witness, phase_a_dd_loss, swap_floating_card, CoreDdResult,
};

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

/// Saturating `u64 -> u32` conversion for escalating anytime budgets (never wraps to 0).
#[inline]
pub(super) fn sat_u32(v: u64) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// Saturating `u64 -> usize` conversion for escalating anytime budgets (safe on 32-bit `wasm32`).
#[inline]
pub(super) fn sat_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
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

#[inline]
pub(super) fn escalate_budget(budget: u64) -> u64 {
    if budget >= u64::MAX / 2 {
        u64::MAX
    } else {
        budget.saturating_mul(2).max(1)
    }
}

#[inline]
pub(super) fn count_pins(pe: &[u16; 4], pw: &[u16; 4]) -> u32 {
    pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum()
}

#[inline]
pub(super) fn pin_suit_mask(pe: &[u16; 4], pw: &[u16; 4]) -> u8 {
    let mut mask = 0u8;
    for s in 0..4 {
        if (pe[s] | pw[s]) != 0 {
            mask |= 1u8 << s;
        }
    }
    mask
}

/// Picks the heaviest candidate when `failed_shapes` is empty, otherwise the candidate maximizing
/// minimum L1 suit-length distance from `failed_shapes` (ties broken by weight descending).
pub(super) fn pick_farthest_shape_idx<T>(
    cands: &[(u128, [u8; 4], T)],
    failed_shapes: &[[u8; 4]],
) -> Option<usize> {
    if failed_shapes.is_empty() {
        cands
            .iter()
            .enumerate()
            .max_by_key(|&(_, (w, _, _))| *w)
            .map(|(i, _)| i)
    } else {
        cands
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
    }
}

/// Work classes scheduled by deterministic Smooth Weighted Round-Robin (`SchedulerState`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum WorkClass {
    AltLead = 0,
    Incumbent = 1,
    Challenger = 2,
    GlobalDd = 3,
    ConflictSpawn = 4,
    Tier2 = 5,
}

const NUM_WORK_CLASSES: usize = 6;

/// Pin-family expansion roles rotated across consecutive post-step expansion passes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ExpansionRole {
    /// Transfer unswept core 1-pins discovered on peer lines (lightweight `prev_b == 0` only).
    PeerCoreTransfer,
    /// Sweep disjoint-suit conjunctions `A ∧ B` on incumbent and near-tied challengers.
    Conjunctions,
    /// Full active-pin + escalation re-sweep on the most under-swept challenger line.
    ChallengerResweep,
    /// Full active-pin + escalation re-sweep on the global incumbent (paired with peer fusion).
    IncumbentResweep,
}

/// Deterministic deficit state for primary step dispatch and periodic maintenance.
#[derive(Default)]
pub(super) struct SchedulerState {
    credits: [i64; NUM_WORK_CLASSES],
    pub(super) global_live_steps: u64,
    pub(super) global_dead_steps: u64,
    conflict_spawn_turns: u64,
    steps_since_expansion: u64,
    expansion_ticks: u64,
    challenger_resweep_ticks: u64,
    fusion_ticks: u64,
    next_unspawned_scan_step: u64,
    last_dom_sig: (usize, u128, u128),
}

impl SchedulerState {
    /// Selects the highest-credit ready work class under Smooth Weighted Round-Robin (ties broken
    /// by `WorkClass` declaration order) and deducts total active weight from the winner.
    fn next_class(&mut self, weights: [i64; NUM_WORK_CLASSES]) -> Option<WorkClass> {
        let mut total = 0i64;
        let mut best: Option<(usize, i64)> = None;
        for (i, &w) in weights.iter().enumerate() {
            if w <= 0 {
                self.credits[i] = 0;
                continue;
            }
            total += w;
            self.credits[i] += w;
            if best.is_none_or(|(_, bw)| self.credits[i] > bw) {
                best = Some((i, self.credits[i]));
            }
        }
        let (idx, _) = best?;
        self.credits[idx] -= total;
        Some(match idx {
            0 => WorkClass::AltLead,
            1 => WorkClass::Incumbent,
            2 => WorkClass::Challenger,
            3 => WorkClass::GlobalDd,
            4 => WorkClass::ConflictSpawn,
            _ => WorkClass::Tier2,
        })
    }

    fn next_expansion_role(&mut self) -> ExpansionRole {
        let role = match self.expansion_ticks & 3 {
            0 => ExpansionRole::PeerCoreTransfer,
            1 => ExpansionRole::Conjunctions,
            2 => ExpansionRole::ChallengerResweep,
            _ => ExpansionRole::IncumbentResweep,
        };
        self.expansion_ticks = self.expansion_ticks.saturating_add(1);
        role
    }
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
    live_steps: u64,
    dead_steps: u64,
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
    /// Bitmask / parallel flags of `forbidden` entries already split down to pointwise `V_C`
    /// conflicts (`R(L)`); `false` entries are coarse anti-cells (`U_f(L)`) refined lazily only if
    /// same-lead B&B `ub(L) <= lb(peer)` is reached. Every spawn strictly increases `|R ∪ U_f|`
    /// and every refinement strictly increases `|R|`, guaranteeing finite termination.
    forb_refined: Vec<bool>,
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
    xor_solver: Option<Box<Solver>>,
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
    sched: SchedulerState,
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
            sched: SchedulerState::default(),
            xor_solver: None,
        }
    }

    #[inline]
    pub(super) fn base_leaf_budget(&self) -> u64 {
        self.cfg.initial_leaf_budget.max(400_000)
    }

    /// Subtracts every forbidden state in `forbidden` from `st`, keeping only positive-weight pieces.
    pub(super) fn subtract_forbidden(&self, st: &State, forbidden: &[State]) -> Vec<State> {
        if forbidden.is_empty() {
            return if count_layouts(st, self.ctx) > 0 {
                vec![*st]
            } else {
                Vec::new()
            };
        }
        let mut rem = vec![*st];
        for f in forbidden {
            let mut next = Vec::new();
            for p in rem {
                next.extend(subtract_state_from_region(&self.root, self.ctx, &p, f));
            }
            rem = next;
            if rem.is_empty() {
                break;
            }
        }
        rem.retain(|p| count_layouts(p, self.ctx) > 0);
        rem
    }

    /// Returns `true` if a cached concrete DD-losing layout for `(lead, shape_idx)` is consistent
    /// with `probe`'s pinned East/West masks (certifying `probe` not 100% winnable in `O(1)`).
    #[inline]
    pub(super) fn has_cached_dd_loss(
        &self,
        lead: Option<Card>,
        shape_idx: usize,
        probe: &State,
    ) -> bool {
        self.lead_shape_dd_losses
            .get(&(lead, shape_idx))
            .is_some_and(|losses| {
                losses.iter().any(|&(ew, ww)| {
                    (0..4).all(|s| {
                        (ew[s] & probe.pinned_e[s]) == probe.pinned_e[s]
                            && (ww[s] & probe.pinned_w[s]) == probe.pinned_w[s]
                    })
                })
            })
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

    /// Returns the certified public-strategy hint map `(public_strategy_key -> Card)` for `line_id`.
    #[inline]
    pub fn line_hint_overlay(&self, line_id: usize) -> Option<&FastHashMap<u64, Card>> {
        self.lines
            .iter()
            .find(|l| l.id == line_id)
            .map(|l| &l.hint_overlay)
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

    /// When declarer acts mid-trick at `root` (`trick_len > 0`) and `c` is a non-unblocking higher
    /// card with the exact same immediate trick outcome as a strictly lower legal card `c_lo` in
    /// the same suit (either `!beats`, e.g. playing a high card under an opponent's winner, or
    /// `trick_len == 3 && beats`, e.g. over-ruffing/winning unnecessarily high in 4th seat),
    /// returns `Some(c_lo)` so `c_lo` is prioritized first while `c` remains eligible for anytime
    /// exploration after primary root plays (never pruned and strictly rank-relabeling invariant).
    pub(super) fn preferred_lower_mid_trick_root_play(&self, c: Card) -> Option<Card> {
        let player = self.root.current_player();
        if !player.is_declarer_side() || self.root.trick_len == 0 {
            return None;
        }
        let c = self.root.canonicalize_touching_card(c);
        let led_suit = self.root.trick_cards[0].suit();
        let mut best_card = self.root.trick_cards[0];
        for i in 1..(self.root.trick_len as usize) {
            let tc = self.root.trick_cards[i];
            if crate::solver::card_beats(tc, best_card, led_suit, self.ctx.trump) {
                best_card = tc;
            }
        }
        let beats = crate::solver::card_beats(c, best_card, led_suit, self.ctx.trump);
        if beats && self.root.trick_len < 3 {
            return None;
        }
        let cs = c.suit_idx();
        let cr = c.rank();
        let hand_s = self.root.ns_cards[player.ns_index()][cs];
        let same_cat_mask = if !beats {
            hand_s
        } else if cs == best_card.suit_idx() {
            hand_s & !(((1u16 << best_card.rank()) << 1) - 1)
        } else {
            hand_s
        };
        if same_cat_mask == 0 {
            return None;
        }
        let r_lo = same_cat_mask.trailing_zeros() as u8;
        let c_lo = self
            .root
            .canonicalize_touching_card(Card::new(c.suit(), r_lo));
        if c_lo.rank() >= cr {
            return None;
        }
        // Keep genuine short-suit unblocks (top of singleton/doubleton facing partner's strictly
        // longer suit with cards below `c`) as primary root candidates.
        let ph_s = self.root.ns_cards[1 - player.ns_index()][cs];
        let p_len = hand_s.count_ones();
        let is_short_unblock = p_len <= 2
            && ph_s.count_ones() > p_len
            && (ph_s & ((1u16 << cr) - 1)) != 0
            && (hand_s & !(((1u16 << cr) << 1) - 1)) == 0;
        (!is_short_unblock).then_some(c_lo)
    }

    /// Returns `true` if any primary (non-deprioritized) legal root play is neither active/retired
    /// nor yet probed by `try_seed_unspawned_root_play` (e.g. a ducking lead that lost on the first
    /// seed's specific pins and still awaits its own seed discovery).
    fn has_unprobed_primary_root_play(&self) -> bool {
        if !self.root.current_player().is_declarer_side() || self.lines.is_empty() {
            return false;
        }
        let mut root_plays: Vec<Card> = Vec::new();
        self.root.legal_moves_equiv(self.ctx, &mut root_plays);
        root_plays.into_iter().any(|c| {
            let c = self.root.canonicalize_touching_card(c);
            !self.is_root_lead_active_or_retired(c)
                && !self.unspawned_lead_budgets.contains_key(&c)
                && self.preferred_lower_mid_trick_root_play(c).is_none()
        })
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

    /// Executes one atomic unit of work from the deterministic weighted-deficit scheduler.
    pub fn step(&mut self) -> bool {
        if self.done {
            return false;
        }
        self.step_count = self.step_count.saturating_add(1);

        if !self.root_checked {
            self.root_checked = true;
            return self.do_root_check();
        }

        if self.lines.is_empty() {
            if self.dd_heap.is_empty() && self.dead_heap.is_empty() {
                self.done = true;
                return false;
            }
            self.do_global_dd_step();
            if self.lines.is_empty() {
                self.check_done();
            }
            return true;
        }

        let did_work = self.dispatch_primary_work();
        self.run_post_step_maintenance();
        self.check_done();
        debug_assert!(did_work || self.done || !self.lines.is_empty());
        did_work || !self.done
    }

    /// Dispatches one primary work item using Smooth Weighted Round-Robin across all ready queues.
    ///
    /// Steady-state share ratios (among active queues):
    /// - `AltLead`       : 8 during initial lead bootstrap (`< 4` lines), then 4
    /// - `Incumbent`     : 6 (deepen highest-LB line `L*`)
    /// - `Challenger`    : 5 (deepen UCB-best contending challenger with `UB > LB(L*)`)
    /// - `GlobalDd`      : 2 (tighten global DD bounds and uncover fresh live seeds)
    /// - `ConflictSpawn` : 1 (materialize queued same-lead `(C, D, U)` conflict branches)
    /// - `Tier2`         : 1 (refine non-strictly-dominated sub-incumbent lines to exactness)
    ///
    /// Cheap non-consuming probes (e.g. a fast DD-refuted alt lead or already-subsumed conflict
    /// seed) disable that class for the current step and fall through cleanly to the next ready class.
    /// Returns `true` when the front queued alt-lead is a first-pass probe of a suit with no
    /// active or retired root line yet (ensuring all legal suits get one fast initial check before
    /// multi-second Stage-2 upgrades run on whichever suit happened to solve first).
    fn has_fresh_unrepresented_suit_alt(&self) -> bool {
        let base_alt_b = self.cfg.initial_leaf_budget.max(250_000);
        let Some(&(_, _, c, item_b)) = self.pending_alt_leads.front() else {
            return false;
        };
        if item_b > base_alt_b {
            return false;
        }
        let s = c.suit_idx();
        !self
            .lines
            .iter()
            .any(|l| l.root_lead.is_some_and(|rl| rl.suit_idx() == s))
            && !self.retired_root_leads.iter().any(|rl| rl.suit_idx() == s)
    }

    fn dispatch_primary_work(&mut self) -> bool {
        let mut skip = [false; NUM_WORK_CLASSES];
        if self.has_fresh_unrepresented_suit_alt() {
            if self.pop_pending_alt_lead() {
                return true;
            }
            skip[WorkClass::AltLead as usize] = true;
        }
        loop {
            let best_idx = self.best_line_idx();
            let best_lb = best_idx.map_or(0, |i| self.lines[i].lb());
            let global_ready = !self.dd_heap.is_empty() || !self.dead_heap.is_empty();
            let incumbent_ready = best_idx.is_some_and(|bi| self.lines[bi].has_work());
            let challenger_idx = self.pick_contending_challenger(best_idx, best_lb);
            let tier2_idx = self.pick_tier2_line(best_idx, best_lb);
            let alt_lead_b = self.cfg.initial_leaf_budget.max(250_000);
            let alt_w = if !skip[WorkClass::AltLead as usize] && !self.pending_alt_leads.is_empty()
            {
                // Fresh unprobed root plays get immediate exploration; leads that already aborted
                // on the initial seed escalate in the background so a single slow unmakeable seed
                // probe never starves the incumbent and active challengers.
                let has_fresh_alt = self
                    .pending_alt_leads
                    .iter()
                    .any(|&(_, _, _, b)| b <= alt_lead_b);
                if !has_fresh_alt {
                    1
                } else if self.lines.len() < 4 {
                    8
                } else {
                    4
                }
            } else {
                0
            };
            let weights = [
                alt_w,
                if !skip[WorkClass::Incumbent as usize] && incumbent_ready { 6 } else { 0 },
                if !skip[WorkClass::Challenger as usize] && challenger_idx.is_some() { 5 } else { 0 },
                if !skip[WorkClass::GlobalDd as usize] && global_ready { 2 } else { 0 },
                if !skip[WorkClass::ConflictSpawn as usize] && !self.deferred_spawns.is_empty() {
                    // Ready contending `<= 1`-pin strategic forks (e.g. a primary finesse line
                    // proven incompatible with an initial unpinned drop line) get prompt turns so
                    // 40-60% alternatives spawn early instead of waiting behind deep tail splits;
                    // multi-pin sub-branches stay at low background weight.
                    if self.has_ready_primary_conflict_spawn(best_idx, best_lb) {
                        5
                    } else {
                        1
                    }
                } else {
                    0
                },
                if !skip[WorkClass::Tier2 as usize] && tier2_idx.is_some() { 1 } else { 0 },
            ];
            let Some(class) = self.sched.next_class(weights) else {
                // If only deferred multi-pin spawns remain, drain one unconditionally.
                if !self.deferred_spawns.is_empty() && self.pop_deferred_spawn(None) {
                    return true;
                }
                // Non-empty `pending_alt_leads` here means `pop_pending_alt_lead` already ran and
                // re-queued an escalated retry this step.
                return !self.pending_alt_leads.is_empty();
            };
            match class {
                WorkClass::AltLead => {
                    if self.pop_pending_alt_lead() {
                        return true;
                    }
                    skip[WorkClass::AltLead as usize] = true;
                }
                WorkClass::Incumbent => {
                    if let Some(bi) = best_idx {
                        self.do_line_residual_step(bi);
                        return true;
                    }
                    skip[WorkClass::Incumbent as usize] = true;
                }
                WorkClass::Challenger => {
                    if let Some(ci) = challenger_idx {
                        self.do_line_residual_step(ci);
                        return true;
                    }
                    skip[WorkClass::Challenger as usize] = true;
                }
                WorkClass::GlobalDd => {
                    self.do_global_dd_step();
                    return true;
                }
                WorkClass::ConflictSpawn => {
                    self.sched.conflict_spawn_turns =
                        self.sched.conflict_spawn_turns.saturating_add(1);
                    let no_other_primary =
                        !incumbent_ready && challenger_idx.is_none() && !global_ready;
                    let primaries_matured = self.lines.iter().all(|l| {
                        !l.forbidden.is_empty()
                            || l.combo.states.len() >= 2
                            || (self.lines.len() < 8 && l.steps_taken >= 2)
                            || !l.has_work()
                    });
                    let allow_any_pins = no_other_primary
                        || (self.sched.conflict_spawn_turns.is_multiple_of(2) && primaries_matured);
                    let max_pins = if allow_any_pins { None } else { Some(1) };
                    if self.pop_deferred_spawn(max_pins) {
                        return true;
                    }
                    skip[WorkClass::ConflictSpawn as usize] = true;
                }
                WorkClass::Tier2 => {
                    if let Some(t2) = tier2_idx {
                        self.do_line_residual_step(t2);
                        return true;
                    }
                    skip[WorkClass::Tier2 as usize] = true;
                }
            }
        }
    }

    /// Runs event-driven strict-dominance pruning, scheduled unspawned-lead discovery, and the
    /// two-step pin-family expansion rotation.
    fn run_post_step_maintenance(&mut self) {
        // 1. Unspawned legal root-play scan: prompt when a primary root play has never been probed
        //    yet or when incumbent coverage is < 1/16, then steady anytime cadence across all plays.
        let can_scan_unspawned = self.pending_alt_leads.is_empty() || {
            // Do not let stalled retry entries in `pending_alt_leads` starve a completely
            // unrepresented legal suit from `try_seed_unspawned_root_play` (while leaving
            // single-suit follow-suit roots undisturbed until retries drain).
            let alt_lead_b = self.cfg.initial_leaf_budget.max(250_000);
            !self
                .pending_alt_leads
                .iter()
                .any(|&(_, _, _, b)| b <= alt_lead_b)
                && {
                    let mut plays = Vec::new();
                    self.root.legal_moves_equiv(self.ctx, &mut plays);
                    plays.into_iter().any(|c| {
                        let c = self.root.canonicalize_touching_card(c);
                        let s = c.suit_idx();
                        !self.is_root_lead_active_or_retired(c)
                            && !self
                                .lines
                                .iter()
                                .any(|l| l.root_lead.is_some_and(|rl| rl.suit_idx() == s))
                            && !self.retired_root_leads.iter().any(|rl| rl.suit_idx() == s)
                    })
                }
        };
        if can_scan_unspawned {
            let unprobed_primary = self.has_unprobed_primary_root_play();
            let low_cov = self.best_layouts().saturating_mul(16) < self.total_layouts;
            let (period, first_due) = if unprobed_primary {
                (6u64, 6u64)
            } else if low_cov {
                (8u64, 10u64)
            } else {
                (24u64, 24u64)
            };
            let due = if unprobed_primary {
                self.sched
                    .next_unspawned_scan_step
                    .min(self.step_count.saturating_add(period))
                    .max(first_due)
            } else {
                self.sched.next_unspawned_scan_step.max(first_due)
            };
            if self.step_count >= due {
                self.sched.next_unspawned_scan_step = self.step_count.saturating_add(period);
                self.try_seed_unspawned_root_play();
            }
        }

        // 2. Event-driven strict dominance & same-lead conflict B&B: run immediately whenever the
        //    line set, sum of proven LBs, or count of sub-incumbent UBs changed.
        self.maybe_run_dominance_pass();

        // 3. Pin-family expansion rotation (one focused pass every 2 steps).
        self.sched.steps_since_expansion = self.sched.steps_since_expansion.saturating_add(1);
        if self.sched.steps_since_expansion >= 2 {
            self.sched.steps_since_expansion = 0;
            let role = self.sched.next_expansion_role();
            self.run_pin_expansion_pass(role);
            self.maybe_run_dominance_pass();
        }
    }

    fn maybe_run_dominance_pass(&mut self) {
        if self.lines.len() <= 1 {
            self.sched.last_dom_sig = (self.lines.len(), 0, 0);
            return;
        }
        let best_lb = self.best_layouts();
        let lb_sum: u128 = self.lines.iter().fold(0u128, |acc, l| acc.saturating_add(l.lb()));
        let capped_cnt: u128 = self.lines.iter().filter(|l| l.ub() <= best_lb).count() as u128;
        let sig = (self.lines.len(), lb_sum, capped_cnt);
        if sig != self.sched.last_dom_sig {
            self.run_root_strict_dominance_pass();
            let post_best = self.best_layouts();
            let post_sum = self.lines.iter().fold(0u128, |acc, l| acc.saturating_add(l.lb()));
            let post_cap = self.lines.iter().filter(|l| l.ub() <= post_best).count() as u128;
            self.sched.last_dom_sig = (self.lines.len(), post_sum, post_cap);
        }
    }

    fn run_pin_expansion_pass(&mut self, role: ExpansionRole) {
        match role {
            ExpansionRole::IncumbentResweep => {
                self.sched.fusion_ticks = self.sched.fusion_ticks.saturating_add(1);
                let allow_sub = self.sched.fusion_ticks.is_multiple_of(4);
                self.try_fuse_same_lead_peer(allow_sub);
                if let Some(bi) = self.best_line_idx() {
                    let l = &self.lines[bi];
                    if l.steps_taken >= 6
                        || (l.steps_taken >= 3 && l.combo.states.len() >= 2)
                        || (l.steps_taken >= 1 && !l.queued_2pins.is_empty())
                        || (l.steps_taken >= 2
                            && l.combo.states.len() == 1
                            && l.lb().saturating_mul(8) < self.total_layouts)
                    {
                        let prev = l.lb();
                        self.try_resweep_line_active_pin(bi, false);
                        if self.lines[bi].lb().saturating_sub(prev).saturating_mul(32)
                            >= prev.max(1)
                        {
                            self.try_resweep_line_active_pin(bi, false);
                        }
                    }
                }
            }
            ExpansionRole::Conjunctions => {
                let Some(bi) = self.best_line_idx() else {
                    return;
                };
                if self.lines[bi].steps_taken >= 2 || !self.lines[bi].queued_2pins.is_empty() {
                    let prev = self.lines[bi].lb();
                    self.try_resweep_line_active_pin(bi, true);
                    if self.lines[bi].lb() > prev {
                        self.try_resweep_line_active_pin(bi, true);
                    }
                }
                let best_lb = self.lines[bi].lb();
                let near_ci = self
                    .lines
                    .iter()
                    .enumerate()
                    .filter(|&(i, l)| {
                        i != bi
                            && l.has_work()
                            && (l.steps_taken >= 1 || !l.forbidden.is_empty())
                            && l.lb().saturating_mul(4) >= best_lb.saturating_mul(3)
                    })
                    .max_by_key(|&(_, l)| {
                        (l.lb() / (l.swept_pins.len() as u128 + 1), l.lb())
                    })
                    .map(|(i, _)| i);
                if let Some(ci) = near_ci {
                    let prev = self.lines[ci].lb();
                    self.try_resweep_line_active_pin(ci, true);
                    if self.lines[ci].lb() > prev {
                        self.try_resweep_line_active_pin(ci, true);
                    }
                }
            }
            ExpansionRole::PeerCoreTransfer | ExpansionRole::ChallengerResweep => {
                let full_resweep = role == ExpansionRole::ChallengerResweep;
                if full_resweep {
                    self.sched.challenger_resweep_ticks =
                        self.sched.challenger_resweep_ticks.saturating_add(1);
                }
                let Some((target, is_distinct_lead)) =
                    self.pick_challenger_for_expansion(full_resweep)
                else {
                    return;
                };
                let pre_lb = self.lines[target].lb();
                let pre_swept = self.lines[target].swept_pins.len();
                self.try_resweep_line_active_pin(target, false);
                let chain_conj = full_resweep
                    && is_distinct_lead
                    && self.lines[target].lb() > pre_lb
                    && self.lines[target].combo.states.len() >= 3;
                let chain_full = if !full_resweep {
                    self.lines[target].swept_pins.len() > pre_swept
                        && self.has_unswept_core_1pin(target, !is_distinct_lead)
                } else {
                    !is_distinct_lead
                        && self.lines[target].lb() > pre_lb
                        && self.lines[target].combo.states.len() >= 2
                };
                if chain_conj {
                    self.try_resweep_line_active_pin(target, true);
                } else if chain_full {
                    self.try_resweep_line_active_pin(target, false);
                }
            }
        }
    }

    /// Picks `(line_idx, is_distinct_lead)` for a challenger pin-expansion pass, preferring the
    /// most under-swept distinct opening lead (`lb / (|swept_pins| + 1)`) and interleaving strong
    /// same-lead conflict branches on alternating full challenger ticks.
    fn pick_challenger_for_expansion(&self, full_resweep: bool) -> Option<(usize, bool)> {
        let bi = self.best_line_idx()?;
        let best_lb = self.lines[bi].lb();
        let best_lead = self.lines[bi].root_lead;
        let fresh_cap = self.base_leaf_budget().saturating_mul(2);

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
                    && (full_resweep
                        || (l.lb().saturating_mul(4) >= best_lb
                            && self.has_unswept_core_1pin(i, true)))
            })
            .max_by_key(|&(_, l)| l.lb() / (l.swept_pins.len() as u128 + 1))
            .map(|(i, _)| i);

        let has_fresh_core = |ll: &CandidateLine| -> bool {
            ll.combo.states.iter().any(|st| {
                let (spe, spw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                count_pins(&spe, &spw) <= 1
                    && ll.swept_pins.get(&(spe, spw)).copied().unwrap_or(0) <= fresh_cap
            })
        };
        let prefer_same = full_resweep
            && self.sched.challenger_resweep_ticks.is_multiple_of(2)
            && same_pick.is_some_and(|si| {
                let sl = &self.lines[si];
                let photo_finish_distinct = self.lines.iter().enumerate().any(|(i, dl)| {
                    i != bi
                        && dl.root_lead != best_lead
                        && dl.has_work()
                        && dl.lb() > sl.lb()
                        && dl.lb().saturating_mul(8) >= best_lb.saturating_mul(7)
                        && has_fresh_core(dl)
                });
                !photo_finish_distinct
                    && (sl.lb().saturating_mul(5) >= best_lb.saturating_mul(2)
                        || (sl.swept_pins.len() <= 3 && sl.lb().saturating_mul(4) >= best_lb))
            });

        let allow_distinct = !prefer_same
            && (self.lines[bi].combo.states.len() >= 3
                || (full_resweep && self.lines[bi].steps_taken >= 2));
        if allow_distinct {
            let score = |li: usize| -> u128 {
                let ll = &self.lines[li];
                let mult = if full_resweep && has_fresh_core(ll) {
                    2u128
                } else {
                    1u128
                };
                ll.lb().saturating_mul(mult) / (ll.swept_pins.len() as u128 + 1)
            };
            let mut best_per_lead: Vec<(Option<Card>, usize, u128)> = Vec::new();
            for (i, l) in self.lines.iter().enumerate() {
                if i == bi || l.root_lead == best_lead || !l.has_work() || l.lb() == 0 {
                    continue;
                }
                if !full_resweep
                    && (l.lb().saturating_mul(4) < best_lb
                        || !self.has_unswept_core_1pin(i, true))
                {
                    continue;
                }
                let sc = if full_resweep { score(i) } else { l.lb() };
                if let Some(entry) = best_per_lead.iter_mut().find(|e| e.0 == l.root_lead) {
                    if sc > entry.2 {
                        *entry = (l.root_lead, i, sc);
                    }
                } else {
                    best_per_lead.push((l.root_lead, i, sc));
                }
            }
            if let Some(ai) = best_per_lead
                .into_iter()
                .max_by_key(|&(_, i, _)| {
                    self.lines[i].lb() / (self.lines[i].swept_pins.len() as u128 + 1)
                })
                .map(|(_, i, _)| i)
            {
                return Some((ai, true));
            }
        }

        if full_resweep || self.lines[bi].combo.states.len() >= 2 {
            return same_pick.map(|si| (si, false));
        }
        None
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

}
