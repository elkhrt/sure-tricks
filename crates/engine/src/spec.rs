use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::count::count_layouts;
use crate::dd::{DdSolver, DdState};
use crate::dominance::can_ever_make;
use crate::solver::{SolveConfig, Solver};
use crate::state::{RootContext, State};
use crate::types::{top_rank, Card, Suit, SuitMask};

/// Default per-witness node cap for fast concrete `DdSolver` pre-screening.
const WITNESS_DD_NODE_CAP: u64 = 100_000;

/// Configuration for exact winning-region specification (`specify_play_regions`).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SpecConfig {
    /// Maximum number of splits (card or suit-length) to perform (default: 32).
    pub max_splits: u32,
    /// Optional per-check node cap for `Solver::can_make` and `can_ever_make`
    /// (default: `Some(300_000)`).
    pub max_nodes_per_check: Option<u64>,
    /// Transposition table size in MB for the internal `Solver` and `DdSolver` (default: 4).
    pub tt_mb: usize,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            max_splits: 32,
            max_nodes_per_check: Some(300_000),
            tt_mb: 4,
        }
    }
}

/// A single branching condition along a path in the winning-region decision tree.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum SplitCondition {
    /// Card `card` is held by East (`is_east = true`) or West (`is_east = false`).
    CardHolder { card: Card, is_east: bool },
    /// East's original length in `suit` is in `min..=max`.
    EastSuitLenRange { suit: Suit, min: u8, max: u8 },
}

/// Exact summary of a pairwise-disjoint leaf region in the decision tree.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RegionSummary {
    /// Path of split conditions leading to this leaf (e.g. `[♠Q in East, ♥K in West]`).
    pub conditions: Vec<SplitCondition>,
    /// Exact combinatorial count of concrete layouts in this leaf.
    pub layouts: u128,
    /// Exact percentage of root layouts (`0.0..=100.0`).
    pub probability_pct: f64,
    /// Number of valid shapes remaining in this leaf.
    pub shapes_count: u32,
}

/// Complete exact winning-region specification for a declarer play and target trick count.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LineSpecification {
    pub play: Card,
    pub target: u8,
    pub total_layouts: u128,
    pub win_layouts: u128,
    pub lose_layouts: u128,
    pub unknown_layouts: u128,
    /// Exact lower bound on win probability: `win_layouts / total_layouts * 100.0`.
    pub win_prob_min_pct: f64,
    /// Exact upper bound on win probability: `(win_layouts + unknown_layouts) / total_layouts * 100.0`.
    pub win_prob_max_pct: f64,
    pub win_regions: Vec<RegionSummary>,
    pub lose_regions: Vec<RegionSummary>,
    pub unknown_regions: Vec<RegionSummary>,
    pub splits_used: u32,
}

/// Simplifies a slice of `SplitCondition`s by intersecting multiple `EastSuitLenRange`
/// bounds on the same suit while preserving card-holder conditions and first-seen order.
fn simplify_conditions(conditions: &[SplitCondition]) -> Vec<SplitCondition> {
    let mut suit_bounds: [Option<(u8, u8)>; 4] = [None; 4];
    let mut order: Vec<Result<SplitCondition, usize>> = Vec::with_capacity(conditions.len());
    for cond in conditions {
        match *cond {
            SplitCondition::CardHolder { .. } => order.push(Ok(cond.clone())),
            SplitCondition::EastSuitLenRange { suit, min, max } => {
                let s = suit.index();
                match suit_bounds[s] {
                    None => {
                        suit_bounds[s] = Some((min, max));
                        order.push(Err(s));
                    }
                    Some((cur_min, cur_max)) => {
                        suit_bounds[s] = Some((cur_min.max(min), cur_max.min(max)));
                    }
                }
            }
        }
    }
    let mut out = Vec::with_capacity(order.len());
    for item in order {
        match item {
            Ok(c) => out.push(c),
            Err(s) => {
                if let Some((min, max)) = suit_bounds[s] {
                    out.push(SplitCondition::EastSuitLenRange {
                        suit: Suit::from_usize(s),
                        min,
                        max,
                    });
                }
            }
        }
    }
    out
}

/// Formats a list of `SplitCondition`s into a clean human-readable string,
/// e.g. `"♠Q in East, ♥K in West"`, `"East has 0 ♠"`, or `"All layouts"` if empty.
pub fn format_conditions(conditions: &[SplitCondition]) -> String {
    if conditions.is_empty() {
        return "All layouts".to_string();
    }
    let simplified = simplify_conditions(conditions);
    let mut parts = Vec::with_capacity(simplified.len());
    for cond in &simplified {
        match cond {
            SplitCondition::CardHolder { card, is_east } => {
                let side = if *is_east { "East" } else { "West" };
                parts.push(format!("{} in {}", card, side));
            }
            SplitCondition::EastSuitLenRange { suit, min, max } => {
                let sym = suit.symbol();
                if min == max {
                    parts.push(format!("East has {} {}", min, sym));
                } else if *min == 0 {
                    parts.push(format!("East has ≤{} {}", max, sym));
                } else if *max == 13 {
                    parts.push(format!("East has ≥{} {}", min, sym));
                } else {
                    parts.push(format!("East has {}–{} {}", min, max, sym));
                }
            }
        }
    }
    parts.join(", ")
}

/// Context-aware bridge formatter for `SplitCondition`s relative to `(root_state, ctx)`.
///
/// Intersects redundant bounds on the same suit and phrases conditions in natural bridge
/// terminology:
/// - Exact suit lengths as splits: `"♠ split 2–1 (East 2)"`, `"♠ split 3–0 (East void)"`,
///   `"♦ split 2–2"`.
/// - Lower-bounded ranges reaching the root maximum: `"East not void in ♣"` (for `1+`),
///   `"East 2+ ♣"`.
/// - Upper-bounded ranges reaching the root minimum: `"West not void in ♥"`, `"West 3+ ♥"`.
pub fn format_conditions_for_state(
    conditions: &[SplitCondition],
    root_state: &State,
    ctx: &RootContext,
) -> String {
    if conditions.is_empty() {
        return "All layouts".to_string();
    }

    // Compute exact [root_lo, root_hi] for East's length in each suit at `root_state`.
    let mut root_lo = [u8::MAX; 4];
    let mut root_hi = [0u8; 4];
    for idx in root_state.valid_shapes.iter_ones() {
        let sh = ctx.shapes[idx];
        for s in 0..4 {
            root_lo[s] = root_lo[s].min(sh[s]);
            root_hi[s] = root_hi[s].max(sh[s]);
        }
    }

    let simplified = simplify_conditions(conditions);
    let mut parts = Vec::with_capacity(simplified.len());
    for cond in &simplified {
        match *cond {
            SplitCondition::CardHolder { card, is_east } => {
                let side = if is_east { "East" } else { "West" };
                parts.push(format!("{} in {}", card, side));
            }
            SplitCondition::EastSuitLenRange { suit, min, max } => {
                let s = suit.index();
                let sym = suit.symbol();
                let opp = ctx.opp_counts[s];
                let rlo = root_lo[s];
                let rhi = root_hi[s];

                if min == max {
                    let e = min;
                    let w = opp.saturating_sub(e);
                    if e == 0 {
                        parts.push(format!("{} split {}–0 (East void)", sym, w));
                    } else if w == 0 {
                        parts.push(format!("{} split {}–0 (West void)", sym, e));
                    } else if e == w {
                        parts.push(format!("{} split {}–{}", sym, e, w));
                    } else {
                        let (hi, lo) = if e > w { (e, w) } else { (w, e) };
                        parts.push(format!("{} split {}–{} (East {})", sym, hi, lo, e));
                    }
                } else if min <= rlo && max >= rhi {
                    // Redundant with root bounds; omit.
                    continue;
                } else if max >= rhi {
                    if min == 1 {
                        parts.push(format!("East not void in {}", sym));
                    } else {
                        parts.push(format!("East {}+ {}", min, sym));
                    }
                } else if min <= rlo {
                    let w_min = opp.saturating_sub(max);
                    if w_min == 1 {
                        parts.push(format!("West not void in {}", sym));
                    } else if w_min >= 2 {
                        parts.push(format!("West {}+ {}", w_min, sym));
                    } else {
                        parts.push(format!("East ≤{} {}", max, sym));
                    }
                } else {
                    parts.push(format!("East {}–{} {}", min, max, sym));
                }
            }
        }
    }
    if parts.is_empty() {
        "All layouts".to_string()
    } else {
        parts.join(", ")
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum SplitChoice {
    Card(Card),
    EastSuitLen { suit: Suit, threshold: u8 },
}

struct MixedRegion {
    layouts: u128,
    seq: u64,
    state: State,
    conditions: Vec<SplitCondition>,
    win_witness: Option<([SuitMask; 4], [SuitMask; 4])>,
    lose_witness: Option<([SuitMask; 4], [SuitMask; 4])>,
}

impl Eq for MixedRegion {}

impl PartialEq for MixedRegion {
    fn eq(&self, other: &Self) -> bool {
        self.layouts == other.layouts && self.seq == other.seq
    }
}

impl Ord for MixedRegion {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by `layouts`; break ties deterministically by earlier `seq`.
        self.layouts
            .cmp(&other.layouts)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for MixedRegion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Stateful incremental world-splitting runner for a single declarer play.
///
/// Maintains exact pairwise-disjoint `win_regions`, `lose_regions`, and a max-heap of
/// `MIXED` regions (plus any unsplittable `unknown_regions`). Regions are classified on
/// insertion using fast concrete `DdSolver` witness pre-screening followed by exact
/// `Solver::can_make` / `dominance::can_ever_make` only when witnesses do not already
/// settle the classification.
struct SpecRunner {
    play: Card,
    target: u8,
    total_layouts: u128,
    win_layouts: u128,
    lose_layouts: u128,
    unknown_layouts: u128,
    win_regions: Vec<RegionSummary>,
    lose_regions: Vec<RegionSummary>,
    unknown_regions: Vec<RegionSummary>,
    mixed_heap: BinaryHeap<MixedRegion>,
    next_seq: u64,
    splits_used: u32,
}

impl SpecRunner {
    fn new(
        state: &State,
        ctx: &RootContext,
        play: Card,
        target: u8,
        total_layouts: u128,
        solver: &mut Solver,
        dd_solver: &mut DdSolver,
        cfg: &SpecConfig,
    ) -> Self {
        let mut runner = Self {
            play,
            target,
            total_layouts,
            win_layouts: 0,
            lose_layouts: 0,
            unknown_layouts: 0,
            win_regions: Vec::new(),
            lose_regions: Vec::new(),
            unknown_regions: Vec::new(),
            mixed_heap: BinaryHeap::new(),
            next_seq: 0,
            splits_used: 0,
        };

        if total_layouts == 0 {
            return runner;
        }

        if !state.current_player().is_declarer_side() || state.apply_move(ctx, play).is_none() {
            runner.unknown_layouts = total_layouts;
            runner.unknown_regions.push(RegionSummary {
                conditions: Vec::new(),
                layouts: total_layouts,
                probability_pct: 100.0,
                shapes_count: state.valid_shapes.count_ones(),
            });
            return runner;
        }

        runner.classify_and_insert(
            *state,
            total_layouts,
            Vec::new(),
            ctx,
            solver,
            dd_solver,
            cfg,
        );
        runner
    }

    #[inline]
    fn pct(&self, n: u128) -> f64 {
        if self.total_layouts == 0 {
            0.0
        } else {
            (n as f64 / self.total_layouts as f64) * 100.0
        }
    }

    #[inline]
    fn can_split(&self) -> bool {
        !self.mixed_heap.is_empty()
    }

    #[allow(clippy::too_many_arguments)]
    fn classify_and_insert(
        &mut self,
        sub_state: State,
        layouts: u128,
        conditions: Vec<SplitCondition>,
        ctx: &RootContext,
        solver: &mut Solver,
        dd_solver: &mut DdSolver,
        cfg: &SpecConfig,
    ) {
        let Some(sa) = sub_state.apply_move(ctx, self.play) else {
            self.unknown_layouts += layouts;
            self.unknown_regions.push(RegionSummary {
                conditions,
                layouts,
                probability_pct: self.pct(layouts),
                shapes_count: sub_state.valid_shapes.count_ones(),
            });
            return;
        };

        let witness_cap = cfg
            .max_nodes_per_check
            .map_or(WITNESS_DD_NODE_CAP, |c| c.min(WITNESS_DD_NODE_CAP));
        let is_concrete_leaf = sub_state.floating == [0; 4];

        // Fast concrete-leaf path: a single `DdSolver::can_make` settles WIN vs LOSE directly.
        if is_concrete_leaf {
            let dd_sa = DdState::from_concrete(&sa, ctx, sub_state.pinned_e, sub_state.pinned_w);
            dd_solver.reset_search_limits(Some(witness_cap));
            let (ok, _) = dd_solver.can_make(&dd_sa, self.target);
            if !dd_solver.aborted() {
                if ok {
                    self.win_layouts += layouts;
                    self.win_regions.push(RegionSummary {
                        conditions,
                        layouts,
                        probability_pct: self.pct(layouts),
                        shapes_count: sub_state.valid_shapes.count_ones(),
                    });
                } else {
                    self.lose_layouts += layouts;
                    self.lose_regions.push(RegionSummary {
                        conditions,
                        layouts,
                        probability_pct: self.pct(layouts),
                        shapes_count: sub_state.valid_shapes.count_ones(),
                    });
                }
                return;
            }
        }

        // 0. Fast `DdSolver` witness pre-screening on up to 2 diverse concrete layouts.
        let mut win_witness: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        let mut lose_witness: Option<([SuitMask; 4], [SuitMask; 4])> = None;

        if !is_concrete_leaf {
            let witnesses = extract_up_to_two_witnesses(&sub_state, ctx);
            for (e_rem, w_rem) in witnesses {
                let dd_sa = DdState::from_concrete(&sa, ctx, e_rem, w_rem);
                dd_solver.reset_search_limits(Some(witness_cap));
                let (ok, _) = dd_solver.can_make(&dd_sa, self.target);
                if !dd_solver.aborted() {
                    if ok {
                        if win_witness.is_none() {
                            win_witness = Some((e_rem, w_rem));
                        }
                    } else if lose_witness.is_none() {
                        lose_witness = Some((e_rem, w_rem));
                    }
                    if win_witness.is_some() && lose_witness.is_some() {
                        break;
                    }
                }
            }
        }

        // Shortcut 3: both a winning witness and a losing witness found -> definitely MIXED
        // without calling either `Solver::can_make` or `dominance::can_ever_make`!
        if !(win_witness.is_some() && lose_witness.is_some()) {
            // 1. Check WIN (Shortcut 1: skip completely if `lose_witness.is_some()`).
            if lose_witness.is_none() {
                let can_make_res = run_can_make_bounded(
                    solver,
                    &sa,
                    ctx,
                    self.target,
                    cfg.max_nodes_per_check,
                );
                if can_make_res == Some(true) {
                    self.win_layouts += layouts;
                    self.win_regions.push(RegionSummary {
                        conditions,
                        layouts,
                        probability_pct: self.pct(layouts),
                        shapes_count: sub_state.valid_shapes.count_ones(),
                    });
                    return;
                }
                if is_concrete_leaf && can_make_res == Some(false) {
                    self.lose_layouts += layouts;
                    self.lose_regions.push(RegionSummary {
                        conditions,
                        layouts,
                        probability_pct: self.pct(layouts),
                        shapes_count: sub_state.valid_shapes.count_ones(),
                    });
                    return;
                }
            }

            // 2. Check LOSE (Shortcut 2: skip completely if `win_witness.is_some()`).
            if win_witness.is_none() {
                let opt_budget = cfg.max_nodes_per_check.unwrap_or(300_000);
                if !can_ever_make(&sa, ctx, self.target, opt_budget) {
                    self.lose_layouts += layouts;
                    self.lose_regions.push(RegionSummary {
                        conditions,
                        layouts,
                        probability_pct: self.pct(layouts),
                        shapes_count: sub_state.valid_shapes.count_ones(),
                    });
                    return;
                }
            }
        }

        // 3. MIXED: enqueue in the max-heap for potential future splitting.
        self.unknown_layouts += layouts;
        let seq = self.next_seq;
        self.next_seq += 1;
        self.mixed_heap.push(MixedRegion {
            layouts,
            seq,
            state: sub_state,
            conditions,
            win_witness,
            lose_witness,
        });
    }

    /// Performs 1 split on the largest `MIXED` region in `self.mixed_heap`.
    /// Returns `true` if a split was performed, or `false` if no splittable regions remain.
    fn split_one_step(
        &mut self,
        ctx: &RootContext,
        solver: &mut Solver,
        dd_solver: &mut DdSolver,
        cfg: &SpecConfig,
    ) -> bool {
        while let Some(region) = self.mixed_heap.pop() {
            let MixedRegion {
                layouts,
                state: sub_state,
                conditions,
                win_witness,
                lose_witness,
                ..
            } = region;

            self.unknown_layouts -= layouts;

            let Some(choice) = pick_split_choice(&sub_state, ctx, win_witness, lose_witness) else {
                self.unknown_layouts += layouts;
                self.unknown_regions.push(RegionSummary {
                    conditions,
                    layouts,
                    probability_pct: self.pct(layouts),
                    shapes_count: sub_state.valid_shapes.count_ones(),
                });
                continue;
            };

            self.splits_used += 1;
            let mut children_layouts = 0u128;

            match choice {
                SplitChoice::Card(split_card) => {
                    let sub_e = pin_card_to_east(&sub_state, ctx, split_card);
                    let sub_w = pin_card_to_west(&sub_state, ctx, split_card);

                    if let Some(se) = sub_e {
                        let cnt_e = count_layouts(&se, ctx);
                        if cnt_e > 0 {
                            children_layouts += cnt_e;
                            let mut cond_e = conditions.clone();
                            cond_e.push(SplitCondition::CardHolder {
                                card: split_card,
                                is_east: true,
                            });
                            self.classify_and_insert(
                                se, cnt_e, cond_e, ctx, solver, dd_solver, cfg,
                            );
                        }
                    }

                    if let Some(sw) = sub_w {
                        let cnt_w = count_layouts(&sw, ctx);
                        if cnt_w > 0 {
                            children_layouts += cnt_w;
                            let mut cond_w = conditions;
                            cond_w.push(SplitCondition::CardHolder {
                                card: split_card,
                                is_east: false,
                            });
                            self.classify_and_insert(
                                sw, cnt_w, cond_w, ctx, solver, dd_solver, cfg,
                            );
                        }
                    }
                }
                SplitChoice::EastSuitLen { suit, threshold } => {
                    let (sub_le, sub_gt) = split_by_east_suit_len(&sub_state, ctx, suit, threshold);
                    let s = suit.index();

                    if let Some(sle) = sub_le {
                        let cnt_le = count_layouts(&sle, ctx);
                        if cnt_le > 0 {
                            children_layouts += cnt_le;
                            let (min_len, max_len) =
                                east_suit_len_bounds(&sle, ctx, s).unwrap_or((0, threshold));
                            let mut cond_le = conditions.clone();
                            cond_le.push(SplitCondition::EastSuitLenRange {
                                suit,
                                min: min_len,
                                max: max_len,
                            });
                            self.classify_and_insert(
                                sle, cnt_le, cond_le, ctx, solver, dd_solver, cfg,
                            );
                        }
                    }

                    if let Some(sgt) = sub_gt {
                        let cnt_gt = count_layouts(&sgt, ctx);
                        if cnt_gt > 0 {
                            children_layouts += cnt_gt;
                            let (min_len, max_len) = east_suit_len_bounds(&sgt, ctx, s)
                                .unwrap_or((threshold + 1, 13));
                            let mut cond_gt = conditions;
                            cond_gt.push(SplitCondition::EastSuitLenRange {
                                suit,
                                min: min_len,
                                max: max_len,
                            });
                            self.classify_and_insert(
                                sgt, cnt_gt, cond_gt, ctx, solver, dd_solver, cfg,
                            );
                        }
                    }
                }
            }

            debug_assert_eq!(children_layouts, layouts);
            return true;
        }
        false
    }

    fn finalize(mut self) -> LineSpecification {
        while let Some(region) = self.mixed_heap.pop() {
            let pct = self.pct(region.layouts);
            self.unknown_regions.push(RegionSummary {
                conditions: region.conditions,
                layouts: region.layouts,
                probability_pct: pct,
                shapes_count: region.state.valid_shapes.count_ones(),
            });
        }

        debug_assert_eq!(
            self.win_layouts + self.lose_layouts + self.unknown_layouts,
            self.total_layouts
        );

        self.win_regions.sort_by(|a, b| b.layouts.cmp(&a.layouts));
        self.lose_regions.sort_by(|a, b| b.layouts.cmp(&a.layouts));
        self.unknown_regions
            .sort_by(|a, b| b.layouts.cmp(&a.layouts));

        let win_prob_min_pct = self.pct(self.win_layouts);
        let win_prob_max_pct = self.pct(self.win_layouts + self.unknown_layouts);

        LineSpecification {
            play: self.play,
            target: self.target,
            total_layouts: self.total_layouts,
            win_layouts: self.win_layouts,
            lose_layouts: self.lose_layouts,
            unknown_layouts: self.unknown_layouts,
            win_prob_min_pct,
            win_prob_max_pct,
            win_regions: self.win_regions,
            lose_regions: self.lose_regions,
            unknown_regions: self.unknown_regions,
            splits_used: self.splits_used,
        }
    }
}

/// Computes an exact, pairwise-disjoint decision tree of symbolic `State` regions specifying
/// exactly which concrete layouts allow `play` to guarantee `>= target` tricks (and which
/// layouts cannot reach `target`), together with exact combinatorial probabilities.
pub fn specify_play_regions(
    state: &State,
    ctx: &RootContext,
    play: Card,
    target: u8,
    cfg: &SpecConfig,
) -> LineSpecification {
    let total_layouts = count_layouts(state, ctx);
    let mut solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb,
        max_nodes: cfg.max_nodes_per_check,
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let mut dd_solver = DdSolver::new(cfg.tt_mb);

    let mut runner = SpecRunner::new(
        state,
        ctx,
        play,
        target,
        total_layouts,
        &mut solver,
        &mut dd_solver,
        cfg,
    );

    while runner.splits_used < cfg.max_splits && runner.can_split() {
        if !runner.split_one_step(ctx, &mut solver, &mut dd_solver, cfg) {
            break;
        }
    }

    runner.finalize()
}

/// Ranks all non-equivalent legal declarer plays at `state` for `target` tricks using
/// best-first incremental world-splitting with exact branch-and-bound pruning.
///
/// Extracts up to 2 diverse concrete `(east_remaining, west_remaining)` witnesses from `sub_state`.
/// Uses the first and last active shapes when multiple shapes remain; if only one witness is
/// found and floating cards exist, pins the highest-priority floating card to the opposite
/// defender to produce a second witness.
fn extract_up_to_two_witnesses(
    sub_state: &State,
    ctx: &RootContext,
) -> Vec<([SuitMask; 4], [SuitMask; 4])> {
    let mut first_idx = None;
    let mut last_idx = None;
    for idx in sub_state.valid_shapes.iter_ones() {
        if first_idx.is_none() {
            first_idx = Some(idx);
        }
        last_idx = Some(idx);
    }

    let mut out = Vec::with_capacity(2);
    if let Some(i1) = first_idx {
        if let Some(w1) = sub_state.extract_witness_for_shape(ctx, i1) {
            out.push(w1);
        }
    }
    if let Some(i2) = last_idx {
        if Some(i2) != first_idx {
            if let Some(w2) = sub_state.extract_witness_for_shape(ctx, i2) {
                out.push(w2);
            }
        }
    }
    if out.is_empty() {
        if let Some(w) = sub_state.extract_witness_layout(ctx) {
            out.push(w);
        }
    }
    if out.len() == 1 {
        if let Some(c) = pick_split_card(sub_state, ctx) {
            let (e1, _) = out[0];
            let alt_state = if (e1[c.suit_idx()] & c.bit()) != 0 {
                pin_card_to_west(sub_state, ctx, c)
            } else {
                pin_card_to_east(sub_state, ctx, c)
            };
            if let Some(w2) = alt_state.and_then(|s| s.extract_witness_layout(ctx)) {
                out.push(w2);
            }
        }
    }
    out
}

/// Runs `solver.can_make(state, ctx, target)` with a per-call node cap while keeping the
/// transposition table warm across non-aborted calls.
/// Returns `Some(ok)` if completed within budget, or `None` if aborted.
fn run_can_make_bounded(
    solver: &mut Solver,
    state: &State,
    ctx: &RootContext,
    target: u8,
    per_check_cap: Option<u64>,
) -> Option<bool> {
    if let Some(cap) = per_check_cap {
        let limit = solver.nodes().saturating_add(cap);
        solver.set_max_nodes(Some(limit));
        let (ok, _) = solver.can_make(state, ctx, target);
        if solver.nodes() > limit {
            solver.clear();
            return None;
        }
        Some(ok)
    } else {
        solver.set_max_nodes(None);
        let (ok, _) = solver.can_make(state, ctx, target);
        Some(ok)
    }
}

/// Returns `(min_orig_len, max_orig_len)` of East's original length in suit `s`
/// across all active shapes in `state.valid_shapes`.
fn east_suit_len_bounds(state: &State, ctx: &RootContext, s: usize) -> Option<(u8, u8)> {
    let mut lo = u8::MAX;
    let mut hi = 0u8;
    for idx in state.valid_shapes.iter_ones() {
        let len = ctx.shapes[idx][s];
        if len < lo {
            lo = len;
        }
        if len > hi {
            hi = len;
        }
    }
    if lo <= hi {
        Some((lo, hi))
    } else {
        None
    }
}

/// Splits `state` into two pairwise-disjoint, exhaustive sub-states according to whether
/// East's original length in `suit` is `<= threshold` or `>= threshold + 1`.
fn split_by_east_suit_len(
    state: &State,
    ctx: &RootContext,
    suit: Suit,
    threshold: u8,
) -> (Option<State>, Option<State>) {
    let s = suit.index();

    let sub_le = {
        let mut next = *state;
        let t = (threshold as usize).min(13);
        next.valid_shapes = next.valid_shapes.and(ctx.mask_le[s][t]);
        if next.valid_shapes.is_empty() {
            None
        } else {
            next.propagate_forced_pins(ctx);
            Some(next)
        }
    };

    let sub_gt = if threshold >= 13 {
        None
    } else {
        let mut next = *state;
        let t = (threshold as usize) + 1;
        next.valid_shapes = next.valid_shapes.and(ctx.mask_ge[s][t]);
        if next.valid_shapes.is_empty() {
            None
        } else {
            next.propagate_forced_pins(ctx);
            Some(next)
        }
    };

    (sub_le, sub_gt)
}

/// Returns true iff `card` is barrier-isolated in `state.floating[s]` (i.e. its touching
/// equivalence run has size 1 relative to NS + current-trick cards).
fn is_isolated_floating_card(state: &State, card: Card) -> bool {
    let s = card.suit_idx();
    let r = card.rank();
    let fl = state.floating[s];
    if (fl & (1u16 << r)) == 0 {
        return false;
    }
    let mut barriers = state.ns_cards[0][s] | state.ns_cards[1][s];
    for i in 0..state.trick_len as usize {
        let tc = state.trick_cards[i];
        if tc.suit_idx() == s {
            barriers |= tc.bit();
        }
    }
    for nr in (r + 1)..13 {
        let bit = 1u16 << nr;
        if (barriers & bit) != 0 {
            break;
        }
        if (fl & bit) != 0 {
            return false;
        }
    }
    for nr in (0..r).rev() {
        let bit = 1u16 << nr;
        if (barriers & bit) != 0 {
            break;
        }
        if (fl & bit) != 0 {
            return false;
        }
    }
    true
}

/// Refutation-guided split selection for a `MIXED` region.
///
/// When both a winning witness `win_witness` and a losing witness `lose_witness` are known:
/// 1. Highest-priority barrier-isolated disagreeing floating card (trump first, then highest rank).
/// 2. Disagreeing East suit length -> `EastSuitLen { suit, threshold: len_w.min(len_l) }`
///    (separating `win_witness` and `lose_witness` in a single split!).
/// 3. Any remaining disagreeing floating card.
///
/// Fallback when fewer than two contrasting witnesses are available:
/// - If `valid_shapes.count_ones() > 1` and there is a trump suit with varying East length
///   (or any suit with varying East length and no barrier-isolated floating card left), split on
///   `EastSuitLenRange` at the midpoint.
/// - Otherwise split on the highest-priority floating card (`pick_split_card`).
fn pick_split_choice(
    state: &State,
    ctx: &RootContext,
    win_witness: Option<([SuitMask; 4], [SuitMask; 4])>,
    lose_witness: Option<([SuitMask; 4], [SuitMask; 4])>,
) -> Option<SplitChoice> {
    if let (Some((we, _)), Some((le, _))) = (win_witness, lose_witness) {
        // 1. Barrier-isolated disagreeing floating cards: trump first, then highest rank.
        if let Some(trump) = ctx.trump {
            let ts = trump.index();
            let mut diff = (we[ts] ^ le[ts]) & state.floating[ts];
            while diff != 0 {
                let r = top_rank(diff);
                diff &= !(1u16 << r);
                let c = Card::new(trump, r);
                if is_isolated_floating_card(state, c) {
                    return Some(SplitChoice::Card(c));
                }
            }
        }
        let mut best_iso: Option<(u8, usize)> = None;
        for s in 0..4 {
            let mut diff = (we[s] ^ le[s]) & state.floating[s];
            while diff != 0 {
                let r = top_rank(diff);
                diff &= !(1u16 << r);
                let c = Card::new(Suit::from_usize(s), r);
                if is_isolated_floating_card(state, c)
                    && best_iso.map_or(true, |(br, _)| r > br)
                {
                    best_iso = Some((r, s));
                }
            }
        }
        if let Some((r, s)) = best_iso {
            return Some(SplitChoice::Card(Card::new(Suit::from_usize(s), r)));
        }

        // 2. Disagreeing East suit length: trump suit first, then largest length difference.
        if let Some(trump) = ctx.trump {
            let ts = trump.index();
            let len_w = state.played_e[ts] + we[ts].count_ones() as u8;
            let len_l = state.played_e[ts] + le[ts].count_ones() as u8;
            if len_w != len_l {
                return Some(SplitChoice::EastSuitLen {
                    suit: trump,
                    threshold: len_w.min(len_l),
                });
            }
        }
        let mut best_len_diff: Option<(u8, usize, u8)> = None;
        for s in 0..4 {
            let len_w = state.played_e[s] + we[s].count_ones() as u8;
            let len_l = state.played_e[s] + le[s].count_ones() as u8;
            if len_w != len_l {
                let gap = len_w.abs_diff(len_l);
                let thr = len_w.min(len_l);
                if best_len_diff.map_or(true, |(bg, _, _)| gap > bg) {
                    best_len_diff = Some((gap, s, thr));
                }
            }
        }
        if let Some((_, s, thr)) = best_len_diff {
            return Some(SplitChoice::EastSuitLen {
                suit: Suit::from_usize(s),
                threshold: thr,
            });
        }

        // 3. Any disagreeing floating card: trump suit first, then highest rank.
        if let Some(trump) = ctx.trump {
            let ts = trump.index();
            let diff = (we[ts] ^ le[ts]) & state.floating[ts];
            if diff != 0 {
                return Some(SplitChoice::Card(Card::new(trump, top_rank(diff))));
            }
        }
        let mut best_card: Option<(u8, usize)> = None;
        for s in 0..4 {
            let diff = (we[s] ^ le[s]) & state.floating[s];
            if diff != 0 {
                let r = top_rank(diff);
                if best_card.map_or(true, |(br, _)| r > br) {
                    best_card = Some((r, s));
                }
            }
        }
        if let Some((r, s)) = best_card {
            return Some(SplitChoice::Card(Card::new(Suit::from_usize(s), r)));
        }
    }

    // Fallback when fewer than 2 contrasting witnesses were found.
    if state.valid_shapes.count_ones() > 1 {
        if let Some(trump) = ctx.trump {
            if let Some((lo, hi)) = east_suit_len_bounds(state, ctx, trump.index()) {
                if lo < hi {
                    return Some(SplitChoice::EastSuitLen {
                        suit: trump,
                        threshold: lo + (hi - lo) / 2,
                    });
                }
            }
        }

        let any_isolated = (0..4).any(|s| {
            let mut m = state.floating[s];
            while m != 0 {
                let r = top_rank(m);
                m &= !(1u16 << r);
                if is_isolated_floating_card(state, Card::new(Suit::from_usize(s), r)) {
                    return true;
                }
            }
            false
        });
        if !any_isolated {
            let mut best_spread: Option<(u8, usize, u8)> = None;
            for s in 0..4 {
                if let Some((lo, hi)) = east_suit_len_bounds(state, ctx, s) {
                    if lo < hi {
                        let spread = hi - lo;
                        let mid = lo + spread / 2;
                        if best_spread.map_or(true, |(bs, _, _)| spread > bs) {
                            best_spread = Some((spread, s, mid));
                        }
                    }
                }
            }
            if let Some((_, s, mid)) = best_spread {
                return Some(SplitChoice::EastSuitLen {
                    suit: Suit::from_usize(s),
                    threshold: mid,
                });
            }
        }
    }

    pick_split_card(state, ctx).map(SplitChoice::Card)
}

/// Picks the best floating card to branch on:
/// 1. Highest floating trump card
/// 2. Highest remaining floating card across all suits
fn pick_split_card(state: &State, ctx: &RootContext) -> Option<Card> {
    if let Some(trump) = ctx.trump {
        let ts = trump.index();
        if state.floating[ts] != 0 {
            return Some(Card::new(trump, top_rank(state.floating[ts])));
        }
    }

    let mut best_card: Option<(u8, usize)> = None;
    for s in 0..4 {
        let m = state.floating[s];
        if m != 0 {
            let r = top_rank(m);
            if best_card.map_or(true, |(br, _)| r > br) {
                best_card = Some((r, s));
            }
        }
    }
    best_card.map(|(r, s)| Card::new(Suit::from_usize(s), r))
}

fn pin_card_to_east(state: &State, ctx: &RootContext, card: Card) -> Option<State> {
    let s = card.suit_idx();
    let bit = card.bit();
    if (state.floating[s] & bit) == 0 {
        return None;
    }
    let mut next = *state;
    next.floating[s] &= !bit;
    next.pinned_e[s] |= bit;
    let min_e = (next.played_e[s] + next.pinned_e[s].count_ones() as u8) as usize;
    if min_e > 13 {
        return None;
    }
    next.valid_shapes = next.valid_shapes.and(ctx.mask_ge[s][min_e]);
    if next.valid_shapes.is_empty() {
        return None;
    }
    next.propagate_forced_pins(ctx);
    Some(next)
}

fn pin_card_to_west(state: &State, ctx: &RootContext, card: Card) -> Option<State> {
    let s = card.suit_idx();
    let bit = card.bit();
    if (state.floating[s] & bit) == 0 {
        return None;
    }
    let mut next = *state;
    next.floating[s] &= !bit;
    next.pinned_w[s] |= bit;
    let min_w = next.played_w[s] + next.pinned_w[s].count_ones() as u8;
    if min_w > ctx.opp_counts[s] {
        return None;
    }
    let max_e = (ctx.opp_counts[s] - min_w) as usize;
    next.valid_shapes = next.valid_shapes.and(ctx.mask_le[s][max_e]);
    if next.valid_shapes.is_empty() {
        return None;
    }
    next.propagate_forced_pins(ctx);
    Some(next)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{parse_hand, DealProblem, Player, SuitMask};

    /// Brute-force enumeration of all valid concrete layouts consistent with `(state, ctx)`,
    /// returning `(total_layouts, dd_win_layouts, dd_lose_layouts)` for `play` and `target`.
    fn brute_force_dd_counts(
        state: &State,
        ctx: &RootContext,
        play: Card,
        target: u8,
    ) -> (u128, u128, u128) {
        let mut floating_cards = Vec::new();
        for s in 0..4 {
            for r in 0..13u8 {
                if (state.floating[s] & (1u16 << r)) != 0 {
                    floating_cards.push(Card::new(Suit::from_usize(s), r));
                }
            }
        }

        let mut dd_solver = Solver::new(SolveConfig {
            tt_mb: 1,
            max_nodes: None,
            use_quick_tricks: true,
            use_dd_upper_bound: false,
        });

        let mut total = 0u128;
        let mut wins = 0u128;
        let mut losses = 0u128;

        for mask in 0usize..(1usize << floating_cards.len()) {
            let mut east = state.pinned_e;
            let mut west = state.pinned_w;
            for (i, &c) in floating_cards.iter().enumerate() {
                if (mask & (1 << i)) != 0 {
                    east[c.suit_idx()] |= c.bit();
                } else {
                    west[c.suit_idx()] |= c.bit();
                }
            }
            let orig_shape = [
                state.played_e[0] + east[0].count_ones() as u8,
                state.played_e[1] + east[1].count_ones() as u8,
                state.played_e[2] + east[2].count_ones() as u8,
                state.played_e[3] + east[3].count_ones() as u8,
            ];
            let shape_idx = ctx.shapes.iter().position(|&sh| {
                sh == orig_shape
                    && state
                        .valid_shapes
                        .contains(ctx.shapes.iter().position(|&x| x == sh).unwrap())
            });
            let Some(idx) = shape_idx else {
                continue;
            };

            let mut concrete = *state;
            concrete.pinned_e = east;
            concrete.pinned_w = west;
            concrete.floating = [0; 4];
            concrete.valid_shapes = crate::types::ShapeSet::EMPTY;
            concrete.valid_shapes.set(idx);

            let sa = concrete.apply_move(ctx, play).unwrap();
            let (ok, _) = dd_solver.can_make(&sa, ctx, target);
            total += 1;
            if ok {
                wins += 1;
            } else {
                losses += 1;
            }
        }

        (total, wins, losses)
    }

    #[test]
    fn test_format_conditions() {
        assert_eq!(format_conditions(&[]), "All layouts");
        let sq = Card::parse("SQ").unwrap();
        let hk = Card::parse("HK").unwrap();
        assert_eq!(
            format_conditions(&[SplitCondition::CardHolder {
                card: sq,
                is_east: true,
            }]),
            "♠Q in East"
        );
        assert_eq!(
            format_conditions(&[
                SplitCondition::CardHolder {
                    card: sq,
                    is_east: true,
                },
                SplitCondition::CardHolder {
                    card: hk,
                    is_east: false,
                },
            ]),
            "♠Q in East, ♥K in West"
        );
        assert_eq!(
            format_conditions(&[SplitCondition::EastSuitLenRange {
                suit: Suit::Spades,
                min: 0,
                max: 0,
            }]),
            "East has 0 ♠"
        );
        assert_eq!(
            format_conditions(&[SplitCondition::EastSuitLenRange {
                suit: Suit::Hearts,
                min: 3,
                max: 3,
            }]),
            "East has 3 ♥"
        );
        assert_eq!(
            format_conditions(&[SplitCondition::EastSuitLenRange {
                suit: Suit::Spades,
                min: 0,
                max: 2,
            }]),
            "East has ≤2 ♠"
        );
        assert_eq!(
            format_conditions(&[SplitCondition::EastSuitLenRange {
                suit: Suit::Spades,
                min: 3,
                max: 4,
            }]),
            "East has 3–4 ♠"
        );
        assert_eq!(
            format_conditions(&[SplitCondition::EastSuitLenRange {
                suit: Suit::Diamonds,
                min: 3,
                max: 13,
            }]),
            "East has ≥3 ♦"
        );
    }

    #[test]
    fn test_format_conditions_for_state() {
        let hn = parse_hand("A9743.K8763.A6.7").unwrap();
        let hs = parse_hand("KJT65.A.K7.A6543").unwrap();
        let mut hp = DealProblem::full_deal(hn, hs, Some(Suit::Spades), Player::West);
        hp.pinned_west = parse_hand("...K").unwrap();
        let (ctx, s0) = RootContext::build(&hp).unwrap();
        let s1 = s0.apply_move(&ctx, Card::parse("CK").unwrap()).unwrap();

        // Intersects redundant same-suit conditions, formats 1..=6 ♣ as "East not void in ♣",
        // 0..=6 ♥ as "West not void in ♥", and exact ♠ length as "♠ split 2–1 (East 2)".
        let conds = vec![
            SplitCondition::EastSuitLenRange {
                suit: Suit::Clubs,
                min: 1,
                max: 6,
            },
            SplitCondition::EastSuitLenRange {
                suit: Suit::Hearts,
                min: 0,
                max: 6,
            },
            SplitCondition::EastSuitLenRange {
                suit: Suit::Spades,
                min: 0,
                max: 2,
            },
            SplitCondition::EastSuitLenRange {
                suit: Suit::Spades,
                min: 2,
                max: 2,
            },
        ];
        assert_eq!(
            format_conditions_for_state(&conds, &s1, &ctx),
            "East not void in ♣, West not void in ♥, ♠ split 2–1 (East 2)"
        );

        let conds_void = vec![
            SplitCondition::EastSuitLenRange {
                suit: Suit::Clubs,
                min: 2,
                max: 6,
            },
            SplitCondition::EastSuitLenRange {
                suit: Suit::Hearts,
                min: 0,
                max: 4,
            },
            SplitCondition::EastSuitLenRange {
                suit: Suit::Spades,
                min: 0,
                max: 0,
            },
        ];
        assert_eq!(
            format_conditions_for_state(&conds_void, &s1, &ctx),
            "East 2+ ♣, West 3+ ♥, ♠ split 3–0 (East void)"
        );
    }

    #[test]
    fn test_safety_play_100_percent() {
        // 3-card NT endgame: North holds ♠AKQ, South holds ♠432, opponents hold ♠JT9876.
        // Leading ♠2 guarantees all 3 tricks across all C(6,3) = 20 layouts with 0 splits.
        let north = parse_hand("AKQ.-.-.-").unwrap();
        let south = parse_hand("432.-.-.-").unwrap();
        let opp = parse_hand("JT9876.-.-.-").unwrap();
        let problem = DealProblem {
            north,
            south,
            opp_cards: opp,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let play = Card::parse("S2").unwrap();
        let spec = specify_play_regions(&state, &ctx, play, 3, &SpecConfig::default());

        assert_eq!(spec.total_layouts, 20);
        assert_eq!(spec.win_layouts, 20);
        assert_eq!(spec.lose_layouts, 0);
        assert_eq!(spec.unknown_layouts, 0);
        assert_eq!(spec.splits_used, 0);
        assert_eq!(spec.win_prob_min_pct, 100.0);
        assert_eq!(spec.win_prob_max_pct, 100.0);
        assert_eq!(spec.win_regions.len(), 1);
        assert!(spec.lose_regions.is_empty());
        assert!(spec.unknown_regions.is_empty());
        assert_eq!(
            format_conditions(&spec.win_regions[0].conditions),
            "All layouts"
        );
    }

    #[test]
    fn test_finesse_exact_50_percent() {
        // Pure 50% finesse resolved in a single split on ♠K:
        // North: ♠AQ, ♥32; South: ♠32, ♥54; Opp: ♠K4, ♥QJT987.
        // Shapes [2,2,0,0] (15 layouts) and [0,4,0,0] (15 layouts) -> 30 total layouts.
        // South leads ♠2 for target = 2:
        // - ♠K in West (15/30 = 50%): WIN
        // - ♠K in East (15/30 = 50%): LOSE
        let north = parse_hand("AQ.32.-.-").unwrap();
        let south = parse_hand("32.54.-.-").unwrap();
        let opp = parse_hand("K4.QJT987.-.-").unwrap();
        let problem = DealProblem {
            north,
            south,
            opp_cards: opp,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[2, 2, 0, 0], [0, 4, 0, 0]]),
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let play = Card::parse("S2").unwrap();
        let sk = Card::parse("SK").unwrap();
        let spec = specify_play_regions(&state, &ctx, play, 2, &SpecConfig::default());

        assert_eq!(spec.total_layouts, 30);
        assert_eq!(spec.win_layouts, 15);
        assert_eq!(spec.lose_layouts, 15);
        assert_eq!(spec.unknown_layouts, 0);
        assert_eq!(spec.splits_used, 1);
        assert_eq!(spec.win_prob_min_pct, 50.0);
        assert_eq!(spec.win_prob_max_pct, 50.0);
        assert_eq!(spec.win_regions.len(), 1);
        assert_eq!(spec.lose_regions.len(), 1);
        assert_eq!(
            spec.win_regions[0].conditions,
            vec![SplitCondition::CardHolder {
                card: sk,
                is_east: false,
            }]
        );
        assert_eq!(
            spec.lose_regions[0].conditions,
            vec![SplitCondition::CardHolder {
                card: sk,
                is_east: true,
            }]
        );
    }

    #[test]
    fn test_finesse_unconstrained_50_percent() {
        // Unconstrained 50% finesse: North ♠AQ, South ♠32, Opp ♠K654 (C(4,2) = 6 layouts).
        // South leads ♠2 for target = 2: 3/6 = 50% WIN, 3/6 = 50% LOSE.
        let north = parse_hand("AQ.-.-.-").unwrap();
        let south = parse_hand("32.-.-.-").unwrap();
        let opp = parse_hand("K654.-.-.-").unwrap();
        let problem = DealProblem {
            north,
            south,
            opp_cards: opp,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let play = Card::parse("S2").unwrap();
        let spec = specify_play_regions(&state, &ctx, play, 2, &SpecConfig::default());

        assert_eq!(spec.total_layouts, 6);
        assert_eq!(spec.win_layouts, 3);
        assert_eq!(spec.lose_layouts, 3);
        assert_eq!(spec.unknown_layouts, 0);
        assert_eq!(spec.win_prob_min_pct, 50.0);
        assert_eq!(spec.win_prob_max_pct, 50.0);
    }

    #[test]
    fn test_combined_chances_matches_brute_force() {
        // 3-card NT endgame with combined chances (finesse OR bare King drop):
        // North: ♠AQ, ♥A
        // South: ♠32, ♥2
        // Opp:   ♠K654, ♥K3 (C(6,3) = 20 layouts)
        // South leads ♠2 for target = 3:
        // - ♠K in West (10 layouts): WIN (finesse works!)
        // - ♠K singleton in East (1 layout: East = ♠K ♥K3): WIN (♠A drops bare ♠K!)
        // - ♠K guarded in East (9 layouts): LOSE
        // Exact win probability = 11/20 = 55.0%.
        let north = parse_hand("AQ.A.-.-").unwrap();
        let south = parse_hand("32.2.-.-").unwrap();
        let opp = parse_hand("K654.K3.-.-").unwrap();
        let problem = DealProblem {
            north,
            south,
            opp_cards: opp,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let play = Card::parse("S2").unwrap();

        let (bf_total, bf_win, bf_lose) = brute_force_dd_counts(&state, &ctx, play, 3);
        assert_eq!(bf_total, 20);
        assert_eq!(bf_win, 11);
        assert_eq!(bf_lose, 9);

        let spec = specify_play_regions(&state, &ctx, play, 3, &SpecConfig::default());
        assert_eq!(
            spec.win_layouts + spec.lose_layouts + spec.unknown_layouts,
            spec.total_layouts
        );
        assert_eq!(spec.total_layouts, bf_total);
        assert_eq!(spec.unknown_layouts, 0);
        assert_eq!(spec.win_layouts, bf_win);
        assert_eq!(spec.lose_layouts, bf_lose);
        assert!((spec.win_prob_min_pct - 55.0).abs() < 1e-9);
        assert!((spec.win_prob_max_pct - 55.0).abs() < 1e-9);

        // Also verify tight split budget (`max_splits = 1`) preserves exact bounds and invariants.
        let cfg_1 = SpecConfig {
            max_splits: 1,
            ..SpecConfig::default()
        };
        let spec_1 = specify_play_regions(&state, &ctx, play, 3, &cfg_1);
        assert_eq!(
            spec_1.win_layouts + spec_1.lose_layouts + spec_1.unknown_layouts,
            spec_1.total_layouts
        );
        assert_eq!(spec_1.splits_used, 1);
        assert_eq!(spec_1.win_layouts, 10);
        assert_eq!(spec_1.unknown_layouts, 10);
        assert_eq!(spec_1.lose_layouts, 0);
        assert!((spec_1.win_prob_min_pct - 50.0).abs() < 1e-9);
        assert!((spec_1.win_prob_max_pct - 100.0).abs() < 1e-9);
        assert!(spec_1.win_prob_min_pct <= 55.0 && 55.0 <= spec_1.win_prob_max_pct);
    }

    #[test]
    fn test_two_finesses_combined_chances_4card_matches_brute_force() {
        // 4-card NT endgame with two finesses (♠AQ and ♥AQ), target = 3, South leads ♠2:
        // North: ♠AQ, ♥AQ
        // South: ♠32, ♥32
        // Opp:   ♠K654, ♥K654 (C(8,4) = 70 layouts)
        // With `max_splits = 64`, verifies exact partition invariant and sound bounds vs brute force.
        let north: [SuitMask; 4] = parse_hand("AQ.AQ.-.-").unwrap();
        let south: [SuitMask; 4] = parse_hand("32.32.-.-").unwrap();
        let opp: [SuitMask; 4] = parse_hand("K654.K654.-.-").unwrap();
        let problem = DealProblem {
            north,
            south,
            opp_cards: opp,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let play = Card::parse("S2").unwrap();

        let (bf_total, bf_win, bf_lose) = brute_force_dd_counts(&state, &ctx, play, 3);
        assert_eq!(bf_total, 70);
        assert_eq!(bf_win + bf_lose, 70);

        let cfg = SpecConfig {
            max_splits: 64,
            ..SpecConfig::default()
        };
        let spec = specify_play_regions(&state, &ctx, play, 3, &cfg);
        assert_eq!(
            spec.win_layouts + spec.lose_layouts + spec.unknown_layouts,
            spec.total_layouts
        );
        assert_eq!(spec.total_layouts, 70);
        // Soundness: every WIN leaf is a DD win, and no LOSE leaf is a DD win.
        assert!(spec.win_layouts <= bf_win);
        assert!(bf_win <= spec.win_layouts + spec.unknown_layouts);
        assert!(spec.lose_layouts <= bf_lose);
        assert!(spec.unknown_layouts == 0);
        assert_eq!(spec.win_layouts, bf_win);
        assert_eq!(spec.lose_layouts, bf_lose);
    }

    #[test]
    fn test_shape_split_separates_4_0_trump_break() {
        // 5-card trump endgame (Spades trump, target = 5):
        // North: ♠AK654
        // South: ♠Q732, ♥A
        // Opp:   ♠JT98, ♥987654 (C(10,5) = 252 layouts)
        // South leads ♠Q:
        // - 3-1 or 2-2 trump break (East has 1..=3 ♠): 240/252 layouts -> WIN
        // - 4-0 trump break (East has 0 ♠ or East has 4 ♠): 12/252 layouts -> LOSE (♠J scores!)
        // Shape splitting (`EastSuitLenRange`) separates 4-0 breaks in minimal splits!
        let north = parse_hand("AK654.-.-.-").unwrap();
        let south = parse_hand("Q732.A.-.-").unwrap();
        let opp = parse_hand("JT98.987654.-.-").unwrap();
        let problem = DealProblem {
            north,
            south,
            opp_cards: opp,
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let play = Card::parse("SQ").unwrap();

        let spec = specify_play_regions(&state, &ctx, play, 5, &SpecConfig::default());
        assert_eq!(spec.total_layouts, 252);
        assert_eq!(
            spec.win_layouts + spec.lose_layouts + spec.unknown_layouts,
            spec.total_layouts
        );
        assert_eq!(spec.win_layouts, 240);
        assert_eq!(spec.lose_layouts, 12);
        assert_eq!(spec.unknown_layouts, 0);
        // Must resolve all 252 layouts in minimal splits (<= 5 splits).
        assert!(
            spec.splits_used <= 5,
            "expected minimal splits (<= 5), got {}",
            spec.splits_used
        );
        // Verify that `EastSuitLenRange` conditions were actually used.
        let used_shape_split = spec
            .win_regions
            .iter()
            .chain(spec.lose_regions.iter())
            .any(|r| {
                r.conditions
                    .iter()
                    .any(|c| matches!(c, SplitCondition::EastSuitLenRange { suit: Suit::Spades, .. }))
            });
        assert!(used_shape_split, "expected EastSuitLenRange split on Spades");
    }
}
