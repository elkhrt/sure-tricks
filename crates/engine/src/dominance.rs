use std::collections::{BinaryHeap, HashMap};
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::count::count_layouts;
use crate::dd::{DdSolver, DdState};
use crate::quick_tricks::quick_tricks_ns_with_ranks;
use crate::solver::{SolveConfig, Solver};
use crate::state::{RootContext, State};
use crate::tt::{
    compute_bucket_hash, encode_rel_owners, min_rank_to_rel_k, rel_k_to_min_rank,
    TranspositionTable,
};
use crate::types::{top_rank, Card, Player, ShapeSet, Suit, SuitMask};

/// Configuration for Branch-and-Bound double-dummy dominance checking.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DominanceConfig {
    /// Maximum number of floating-card splits before aborting (default: 128).
    pub max_splits: u32,
    /// Optional per-check node cap for `can_make` / `can_ever_make` / concrete DD solves
    /// (default: `Some(500_000)`).
    pub max_nodes_per_check: Option<u64>,
    /// Transposition table size in MB for the internal `Solver` (default: 4).
    pub tt_mb: usize,
}

impl Default for DominanceConfig {
    fn default() -> Self {
        Self {
            max_splits: 128,
            max_nodes_per_check: Some(500_000),
            tt_mb: 4,
        }
    }
}

/// Result of checking whether `play_a` double-dummy dominates `play_b` for `target` tricks
/// (i.e., whether NO valid concrete layout `L` has `DD(play_b, L) >= target && DD(play_a, L) < target`).
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum DominanceResult {
    /// 100% mathematically proved that NO valid layout `L` has
    /// `DD(play_b, L) >= target && DD(play_a, L) < target`.
    Dominated { splits: u32 },
    /// Exact concrete remaining layout `(east, west)` where `play_b` makes `dd_b >= target`
    /// and `play_a` makes `dd_a < target`.
    Counterexample {
        east: [SuitMask; 4],
        west: [SuitMask; 4],
        dd_a: u8,
        dd_b: u8,
        splits: u32,
    },
    /// Split or node budget exceeded without completing the proof or finding a counterexample.
    Aborted { splits: u32 },
}

/// Witness layout tuple `(east_remaining, west_remaining, dd_play_a, dd_play_b)`.
pub type WitnessLayout = ([SuitMask; 4], [SuitMask; 4], u8, u8);

/// Pairwise double-dummy dominance comparison between two legal declarer plays `play_a` and `play_b`.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum PlayComparison {
    /// `play_a` never loses to `play_b` for `target`, and beats `play_b` on `witness_a_beats_b`.
    AStrictlyDominatesB {
        witness_a_beats_b: Option<WitnessLayout>,
    },
    /// `play_b` never loses to `play_a` for `target`, and beats `play_a` on `witness_b_beats_a`.
    BStrictlyDominatesA {
        witness_b_beats_a: Option<WitnessLayout>,
    },
    /// Neither play dominates the other: each beats the other on a valid concrete layout.
    Incomparable {
        a_beats_b: WitnessLayout,
        b_beats_a: WitnessLayout,
    },
    /// Neither play ever beats the other double-dummy for `target`.
    /// Note: `CompareReport` also includes `sure_a` and `sure_b` so single-dummy discovery
    /// plays (such as Kelsey Deal 9) remain clearly distinguished by `sure_a > sure_b`.
    DdEquivalent,
}

/// Full comparison report for two legal declarer plays `play_a` and `play_b`.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CompareReport {
    pub play_a: Card,
    pub play_b: Card,
    pub target: u8,
    pub sure_a: u8,
    pub sure_b: u8,
    pub comparison: Option<PlayComparison>,
    pub a_dom_b: DominanceResult,
    pub b_dom_a: DominanceResult,
}

/// Exact memoization key for `can_ever_make` at trick starts (`trick_len == 0`).
#[derive(Copy, Clone, Eq, PartialEq, Hash)]
struct OptimisticKey {
    lead: Player,
    ns_cards: [[SuitMask; 4]; 2],
    pinned_e: [SuitMask; 4],
    pinned_w: [SuitMask; 4],
    floating: [SuitMask; 4],
    played_e: [u8; 4],
    valid_shapes: ShapeSet,
    need_rem: u8,
}

const OPTIMISTIC_MEMO_LIMIT: usize = 65_536;

/// Sound optimistic upper bound on `max_{L in S(state)} DD(state, L) >= target`.
///
/// Guarantees:
/// - **100% sound**: NEVER returns `false` if ANY concrete layout `L` consistent with `state`
///   makes `>= target` double-dummy tricks.
/// - **Exact on concrete layouts**: when `state.floating == [0; 4]` (and `node_budget` is not
///   exceeded), this is 100% identical to exact double-dummy search.
/// - If `node_budget` is exceeded, conservatively returns `true` (never false-prunes).
pub fn can_ever_make(state: &State, ctx: &RootContext, target: u8, node_budget: u64) -> bool {
    let mut nodes = 0u64;
    let mut memo: HashMap<OptimisticKey, bool> = HashMap::new();
    let (res, _aborted) = can_ever_make_inner(state, ctx, target, node_budget, &mut nodes, &mut memo);
    res
}

/// Returns `(can_ever_make_result, budget_exceeded)`.
/// Whenever `budget_exceeded` is `true`, `can_ever_make_result` is conservatively `true`.
fn can_ever_make_inner(
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
    nodes: &mut u64,
    memo: &mut HashMap<OptimisticKey, bool>,
) -> (bool, bool) {
    if state.tricks_ns >= target {
        return (true, false);
    }
    let rem = state.remaining_tricks();
    if state.tricks_ns + rem < target {
        return (false, false);
    }
    if *nodes >= node_budget {
        return (true, true);
    }
    *nodes += 1;

    let mut memo_key: Option<OptimisticKey> = None;
    if state.trick_len == 0 && rem >= 2 {
        let key = OptimisticKey {
            lead: state.lead,
            ns_cards: state.ns_cards,
            pinned_e: state.pinned_e,
            pinned_w: state.pinned_w,
            floating: state.floating,
            played_e: state.played_e,
            valid_shapes: state.valid_shapes,
            need_rem: target - state.tricks_ns,
        };
        if let Some(&cached) = memo.get(&key) {
            return (cached, false);
        }
        memo_key = Some(key);
    }

    let player = state.current_player();
    let (result, aborted) = if player.is_declarer_side() {
        // Declarer turn (OR node): returns true iff ANY legal move returns true.
        let mut moves = Vec::with_capacity(16);
        state.legal_moves_equiv(ctx, &mut moves);
        order_moves_optimistic(state, ctx, &mut moves, true);

        let mut any_aborted = false;
        let mut found = false;
        for &c in &moves {
            let Some(next) = state.apply_move(ctx, c) else {
                continue;
            };
            let (ok, ab) = can_ever_make_inner(&next, ctx, target, node_budget, nodes, memo);
            if ab {
                any_aborted = true;
                found = true;
                break;
            }
            if ok {
                found = true;
                break;
            }
        }
        (found, any_aborted)
    } else {
        // Defender turn:
        // 1. Identify `guaranteed_pinned`: cards in `pinned` guaranteed legal in EVERY L in S.
        let pinned = if player == Player::East {
            state.pinned_e
        } else {
            state.pinned_w
        };
        let mut gp_masks = [0u16; 4];
        if let Some(led_s) = state.led_suit() {
            let ls = led_s.index();
            if pinned[ls] != 0 {
                gp_masks[ls] = pinned[ls];
            } else if state.floating[ls] == 0 {
                gp_masks = pinned;
            }
        } else {
            gp_masks = pinned;
        }

        let mut gp_moves = Vec::with_capacity(16);
        for s in 0..4 {
            if gp_masks[s] != 0 {
                push_pinned_equiv(state, s, gp_masks[s], &mut gp_moves);
            }
        }

        if !gp_moves.is_empty() {
            // MIN over guaranteed_pinned: if ANY card in guaranteed_pinned holds declarer to
            // `< target`, return `false` immediately!
            // If all return `true` (or budget exceeded), return `true`.
            order_moves_optimistic(state, ctx, &mut gp_moves, true);
            let mut any_aborted = false;
            let mut refuted = false;
            for &c in &gp_moves {
                let Some(next) = state.apply_move(ctx, c) else {
                    continue;
                };
                let (ok, ab) = can_ever_make_inner(&next, ctx, target, node_budget, nodes, memo);
                if ab {
                    any_aborted = true;
                    break;
                }
                if !ok {
                    refuted = true;
                    break;
                }
            }
            (!refuted, any_aborted)
        } else {
            // No card is guaranteed legal in every L in S:
            // Nature picks which floating card / void the defender holds to help declarer (OR).
            // Use `legal_moves_all` (not `legal_moves_equiv`) because `legal_moves_equiv` omits
            // `run_top` from floating runs, which can falsely prune endplays where Nature deals
            // the top card of a touching run to a defender so partner cannot overtake.
            let mut moves = Vec::with_capacity(16);
            state.legal_moves_all(ctx, &mut moves);
            order_moves_optimistic(state, ctx, &mut moves, false);

            let mut any_aborted = false;
            let mut found = false;
            for &c in &moves {
                let Some(next) = state.apply_move(ctx, c) else {
                    continue;
                };
                let (ok, ab) = can_ever_make_inner(&next, ctx, target, node_budget, nodes, memo);
                if ab {
                    any_aborted = true;
                    found = true;
                    break;
                }
                if ok {
                    found = true;
                    break;
                }
            }
            (found, any_aborted)
        }
    };

    if !aborted {
        if let Some(key) = memo_key {
            if memo.len() < OPTIMISTIC_MEMO_LIMIT {
                memo.insert(key, result);
            }
        }
    }

    (result, aborted)
}

/// Pushes one representative (top rank) per touching run of `bucket` (pinned cards in suit `s`)
/// relative to all live cards in suit `s`.
fn push_pinned_equiv(state: &State, s: usize, bucket: SuitMask, out: &mut Vec<Card>) {
    let suit = Suit::from_usize(s);
    let mut live = state.live_cards_in_suit(s);
    let mut in_run = false;
    while live != 0 {
        let r = top_rank(live);
        let bit = 1u16 << r;
        live &= !bit;
        if (bucket & bit) != 0 {
            if !in_run {
                out.push(Card::new(suit, r));
                in_run = true;
            }
        } else {
            in_run = false;
        }
    }
}

/// Lightweight move ordering for `can_ever_make`.
/// `prefer_strong == true`: try winning/high cards first (good for declarer OR and defender MIN).
/// `prefer_strong == false`: try losing/low cards first (good for defender optimistic OR).
fn order_moves_optimistic(
    state: &State,
    ctx: &RootContext,
    moves: &mut [Card],
    prefer_strong: bool,
) {
    let n = moves.len();
    if n <= 1 {
        return;
    }
    let led_suit = state.led_suit();
    let mut scores = [0i32; 52];
    for (i, &c) in moves.iter().enumerate() {
        let base = if let Some(ls) = led_suit {
            if c.suit() == ls {
                200 + c.rank() as i32
            } else if Some(c.suit()) == ctx.trump {
                300 + c.rank() as i32
            } else {
                // Non-trump discards: when defending (`prefer_strong`), prefer pitching LOW cards!
                if prefer_strong {
                    100 - c.rank() as i32
                } else {
                    c.rank() as i32
                }
            }
        } else {
            c.rank() as i32 * 4
        };
        scores[i] = if prefer_strong { base } else { -base };
    }
    for i in 1..n {
        let kc = moves[i];
        let ks = scores[i];
        let mut j = i;
        while j > 0 && scores[j - 1] < ks {
            moves[j] = moves[j - 1];
            scores[j] = scores[j - 1];
            j -= 1;
        }
        moves[j] = kc;
        scores[j] = ks;
    }
}

/// Checks whether `play_a` double-dummy dominates `play_b` for `target` tricks across all
/// valid layouts consistent with `(state, ctx)`.
///
/// - Returns `DominanceResult::Dominated` when it is 100% mathematically proved that NO valid
///   layout `L` has `DD(play_b, L) >= target && DD(play_a, L) < target`.
/// - Returns `DominanceResult::Counterexample` with an exact concrete remaining layout `(east, west)`
///   and exact double-dummy trick counts `dd_a < target <= dd_b` if such a layout exists.
/// - Returns `DominanceResult::Aborted` if `cfg.max_splits` or node budgets prevent completion.
pub fn check_dd_dominance(
    state: &State,
    ctx: &RootContext,
    play_a: Card,
    play_b: Card,
    target: u8,
    cfg: &DominanceConfig,
) -> DominanceResult {
    if play_a == play_b {
        return DominanceResult::Dominated { splits: 0 };
    }
    if state.valid_shapes.is_empty() {
        return DominanceResult::Dominated { splits: 0 };
    }
    if !state.current_player().is_declarer_side() {
        return DominanceResult::Aborted { splits: 0 };
    }
    if state.apply_move(ctx, play_a).is_none() || state.apply_move(ctx, play_b).is_none() {
        return DominanceResult::Aborted { splits: 0 };
    }

    let mut st_solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb,
        max_nodes: cfg.max_nodes_per_check,
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let mut dd_solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb.min(2).max(1),
        max_nodes: cfg.max_nodes_per_check,
        use_quick_tricks: true,
        use_dd_upper_bound: false,
    });

    let mut splits = 0u32;
    search_dominance(
        state,
        ctx,
        play_a,
        play_b,
        target,
        cfg,
        &mut st_solver,
        &mut dd_solver,
        &mut splits,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_dominance(
    sub_state: &State,
    ctx: &RootContext,
    play_a: Card,
    play_b: Card,
    target: u8,
    cfg: &DominanceConfig,
    st_solver: &mut Solver,
    dd_solver: &mut Solver,
    splits: &mut u32,
) -> DominanceResult {
    if sub_state.valid_shapes.is_empty() {
        return DominanceResult::Dominated { splits: *splits };
    }

    let sa = match sub_state.apply_move(ctx, play_a) {
        Some(s) => s,
        None => return DominanceResult::Aborted { splits: *splits },
    };
    let sb = match sub_state.apply_move(ctx, play_b) {
        Some(s) => s,
        None => return DominanceResult::Aborted { splits: *splits },
    };

    // Prune 1: if `play_a` already guarantees `>= target` across ALL layouts in `sub_state`,
    // then no layout in `sub_state` can have `DD(play_a, L) < target`.
    if run_can_make_bounded(st_solver, &sa, ctx, target, cfg.max_nodes_per_check) == Some(true) {
        return DominanceResult::Dominated { splits: *splits };
    }

    // Prune 2: if `play_b` can NEVER reach `target` in ANY layout in `sub_state`,
    // then no layout in `sub_state` can have `DD(play_b, L) >= target`.
    let opt_budget = cfg.max_nodes_per_check.unwrap_or(500_000);
    if !can_ever_make(&sb, ctx, target, opt_budget) {
        return DominanceResult::Dominated { splits: *splits };
    }

    // Witness check: test up to 2 diverse concrete layouts from `sub_state`.
    let witnesses = extract_up_to_two_witnesses(sub_state, ctx);
    let is_concrete_leaf = sub_state.floating == [0; 4];

    for (e_rem, w_rem) in witnesses {
        let concrete_sub = pin_concrete_layout(sub_state, ctx, e_rem, w_rem);
        let c_sa = match concrete_sub.apply_move(ctx, play_a) {
            Some(s) => s,
            None => continue,
        };
        let c_sb = match concrete_sub.apply_move(ctx, play_b) {
            Some(s) => s,
            None => continue,
        };

        let b_makes = run_can_make_bounded(dd_solver, &c_sb, ctx, target, cfg.max_nodes_per_check);
        if b_makes == Some(true) {
            let a_makes =
                run_can_make_bounded(dd_solver, &c_sa, ctx, target, cfg.max_nodes_per_check);
            if a_makes == Some(false) {
                // Confirmed counterexample! Compute exact dd_a and dd_b.
                dd_solver.set_max_nodes(cfg.max_nodes_per_check);
                let res_a = dd_solver.solve(&c_sa, ctx);
                let res_b = dd_solver.solve(&c_sb, ctx);
                if !res_a.aborted
                    && !res_b.aborted
                    && res_b.sure_tricks >= target
                    && res_a.sure_tricks < target
                {
                    return DominanceResult::Counterexample {
                        east: e_rem,
                        west: w_rem,
                        dd_a: res_a.sure_tricks,
                        dd_b: res_b.sure_tricks,
                        splits: *splits,
                    };
                }
            } else if is_concrete_leaf && a_makes == Some(true) {
                return DominanceResult::Dominated { splits: *splits };
            }
        } else if is_concrete_leaf && b_makes == Some(false) {
            return DominanceResult::Dominated { splits: *splits };
        }
    }

    if is_concrete_leaf {
        // Only reachable if `dd_solver` aborted on the single concrete layout.
        return DominanceResult::Aborted { splits: *splits };
    }

    // Split on the best floating card.
    if *splits >= cfg.max_splits {
        return DominanceResult::Aborted { splits: *splits };
    }
    let Some(split_card) = pick_split_card(sub_state, ctx) else {
        return DominanceResult::Aborted { splits: *splits };
    };
    *splits += 1;

    let sub_e = pin_card_to_east(sub_state, ctx, split_card);
    let sub_w = pin_card_to_west(sub_state, ctx, split_card);

    if let Some(se) = sub_e {
        match search_dominance(
            &se, ctx, play_a, play_b, target, cfg, st_solver, dd_solver, splits,
        ) {
            DominanceResult::Dominated { .. } => {}
            other => return other,
        }
    }

    if let Some(sw) = sub_w {
        match search_dominance(
            &sw, ctx, play_a, play_b, target, cfg, st_solver, dd_solver, splits,
        ) {
            DominanceResult::Dominated { .. } => {}
            other => return other,
        }
    }

    DominanceResult::Dominated { splits: *splits }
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

/// Extracts up to 2 diverse concrete witness layouts from `sub_state`
/// (from the first and last active shapes when multiple shapes remain).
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
    out
}

/// Builds a concrete `State` (with `floating == [0; 4]`) from `sub_state` and a valid
/// `(east_remaining, west_remaining)` layout.
fn pin_concrete_layout(
    sub_state: &State,
    ctx: &RootContext,
    east: [SuitMask; 4],
    west: [SuitMask; 4],
) -> State {
    let mut s = *sub_state;
    s.pinned_e = east;
    s.pinned_w = west;
    s.floating = [0; 4];
    let mut shapes = s.valid_shapes;
    for suit in 0..4 {
        let e_orig = (s.played_e[suit] + east[suit].count_ones() as u8) as usize;
        shapes = shapes.and(ctx.mask_eq[suit][e_orig]);
    }
    s.valid_shapes = shapes;
    s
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

/// Compares two legal declarer plays `play_a` and `play_b` for `target` tricks, returning
/// both their exact single-dummy Sure Tricks (`sure_a`, `sure_b`) and their bidirectional
/// double-dummy dominance relationship (`PlayComparison`).
pub fn compare_two_plays(
    state: &State,
    ctx: &RootContext,
    play_a: Card,
    play_b: Card,
    target: u8,
    cfg: &DominanceConfig,
) -> CompareReport {
    let mut solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb,
        max_nodes: cfg.max_nodes_per_check,
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });

    let sure_a = state
        .apply_move(ctx, play_a)
        .map(|sa| solver.solve(&sa, ctx).sure_tricks)
        .unwrap_or(0);
    let sure_b = state
        .apply_move(ctx, play_b)
        .map(|sb| solver.solve(&sb, ctx).sure_tricks)
        .unwrap_or(0);

    // Check if B ever beats A (Counterexample => B beats A).
    let a_dom_b = check_dd_dominance(state, ctx, play_a, play_b, target, cfg);
    // Check if A ever beats B (Counterexample => A beats B; note dd_a/dd_b are swapped!).
    let b_dom_a = check_dd_dominance(state, ctx, play_b, play_a, target, cfg);

    let comparison = match (&a_dom_b, &b_dom_a) {
        (DominanceResult::Dominated { .. }, DominanceResult::Dominated { .. }) => {
            Some(PlayComparison::DdEquivalent)
        }
        (
            DominanceResult::Dominated { .. },
            DominanceResult::Counterexample {
                east,
                west,
                dd_a: dd_of_b,
                dd_b: dd_of_a,
                ..
            },
        ) => Some(PlayComparison::AStrictlyDominatesB {
            witness_a_beats_b: Some((*east, *west, *dd_of_a, *dd_of_b)),
        }),
        (
            DominanceResult::Counterexample {
                east,
                west,
                dd_a,
                dd_b,
                ..
            },
            DominanceResult::Dominated { .. },
        ) => Some(PlayComparison::BStrictlyDominatesA {
            witness_b_beats_a: Some((*east, *west, *dd_a, *dd_b)),
        }),
        (
            DominanceResult::Counterexample {
                east: e_b,
                west: w_b,
                dd_a: dd_a_2,
                dd_b: dd_b_2,
                ..
            },
            DominanceResult::Counterexample {
                east: e_a,
                west: w_a,
                dd_a: dd_b_1,
                dd_b: dd_a_1,
                ..
            },
        ) => Some(PlayComparison::Incomparable {
            a_beats_b: (*e_a, *w_a, *dd_a_1, *dd_b_1),
            b_beats_a: (*e_b, *w_b, *dd_a_2, *dd_b_2),
        }),
        _ => None,
    };

    CompareReport {
        play_a,
        play_b,
        target,
        sure_a,
        sure_b,
        comparison,
        a_dom_b,
        b_dom_a,
    }
}

/// Sound optimistic upper bound on `max_{L in S(state)} DD(state, L) >= target` with fast
/// `DdSolver` concrete-leaf handoff and `quick_tricks` pruning.
/// Returns `(can_ever_make, budget_exceeded)`.
/// Persistent context for `can_ever_make_fast_with_tt`: carries a reusable winning-ranks
/// `TranspositionTable`, per-ply killer tables for both sides, and an optional witness
/// defensive refutation hint.
struct VcContext<'a> {
    solver: &'a mut crate::solver::Solver,
    /// Monotonic per-line cache of `(public_path, move)` proven non-viable for `C`.
    /// Because `C ⊆ C' ⇒ V_{C'}(p) ⊆ V_C(p)`, pruned moves remain 100% sound forever as `C` grows.
    pruned_moves: &'a mut std::collections::HashSet<(Vec<Card>, Card)>,
    /// Current public play path from the root of this `can_ever_make_fast_with_vc` call.
    path: Vec<Card>,
    /// Anytime node budget remaining for lazy `V_C` viability checks (zero fixed depth cap).
    vc_nodes_left: u64,
}

struct FastDeadCtx<'a> {
    ctx: &'a RootContext,
    target: u8,
    node_budget: u64,
    nodes: u64,
    tt: &'a mut TranspositionTable,
    dd_solver: &'a mut DdSolver,
    decl_killers: [[Option<Card>; 2]; 52],
    def_killers: [[Option<Card>; 2]; 52],
    witness_def_move: Option<Card>,
    root_ply: usize,
    vc: Option<VcContext<'a>>,
}

impl<'a> FastDeadCtx<'a> {
    #[inline]
    fn record_decl_killer(&mut self, ply: usize, c: Card) {
        let slot = &mut self.decl_killers[ply.min(51)];
        if slot[0] != Some(c) {
            slot[1] = slot[0];
            slot[0] = Some(c);
        }
    }

    #[inline]
    fn record_def_killer(&mut self, ply: usize, c: Card) {
        let slot = &mut self.def_killers[ply.min(51)];
        if slot[0] != Some(c) {
            slot[1] = slot[0];
            slot[0] = Some(c);
        }
    }
}

#[inline]
fn update_trick_min_rank_fast(trick_lead: Player, next: &State, min_rank: &mut [u8; 4]) {
    let win_offset = (next.lead.index() + 4 - trick_lead.index()) & 3;
    let winner_card = next.trick_cards[win_offset];
    let ws = winner_card.suit_idx();
    let mut count = 0u8;
    for tc in &next.trick_cards {
        if tc.suit_idx() == ws {
            count += 1;
        }
    }
    if count >= 2 {
        min_rank[ws] = min_rank[ws].min(winner_card.rank());
    }
}

/// Conservatively pin `mr[s]` down to the bottom of `c`'s live touching run inside `src_mask`
/// whenever `mr[s] < 13`, preserving 100% PartitionTT soundness across collapsed defender reps.
#[inline]
fn pin_collapsed_rep_min_rank(state: &State, src_mask: u16, c: Card, mr: &mut [u8; 4]) {
    let s = c.suit_idx();
    if mr[s] >= 13 {
        return;
    }
    let live = state.live_cards_in_suit(s);
    let r = c.rank();
    // Walk down from `r` through `live` while every live card is also in `src_mask`.
    let mut lowest = r;
    let mut bit_r = r;
    while bit_r > 0 {
        bit_r -= 1;
        let bit = 1u16 << bit_r;
        if (live & bit) != 0 {
            if (src_mask & bit) != 0 {
                lowest = bit_r;
            } else {
                break;
            }
        }
    }
    // Also walk up to find run_top; if `mr[s] <= run_top`, pin down to `lowest`.
    let mut top = r;
    let mut up_r = r;
    while up_r < 12 {
        up_r += 1;
        let bit = 1u16 << up_r;
        if (live & bit) != 0 {
            if (src_mask & bit) != 0 {
                top = up_r;
            } else {
                break;
            }
        }
    }
    if mr[s] <= top {
        mr[s] = mr[s].min(lowest);
    }
}

#[inline]
fn promote_priority_moves(moves: &mut [Card], priority: &[Option<Card>]) {
    let mut dst = 0usize;
    for &p_opt in priority {
        let Some(p) = p_opt else {
            continue;
        };
        if let Some(pos) = moves[dst..].iter().position(|&c| c == p) {
            let idx = dst + pos;
            moves[dst..=idx].rotate_right(1);
            dst += 1;
        }
    }
}

#[inline]
fn ordered_suit_list(ctx: &RootContext, hint_cards: &[Option<Card>]) -> [usize; 4] {
    let mut order = [0usize; 4];
    let mut len = 0usize;
    let mut used = [false; 4];
    for &c_opt in hint_cards {
        if let Some(c) = c_opt {
            let s = c.suit_idx();
            if !used[s] {
                used[s] = true;
                order[len] = s;
                len += 1;
            }
        }
    }
    // In trump contracts, try trump suit next (leading trumps is the #1 defensive killer!).
    if let Some(tr) = ctx.trump {
        let ti = tr.index();
        if !used[ti] {
            used[ti] = true;
            order[len] = ti;
            len += 1;
        }
    }
    for s in 0..4 {
        if !used[s] {
            order[len] = s;
            len += 1;
        }
    }
    order
}

/// 100%-universal (for ALL `L ∈ S`) quick-tricks lower bound for the defender on lead:
/// 100%-universal (for ALL `L ∈ S`) quick-tricks lower bound for the defender on lead:
/// combines:
/// 1. `pinned_leader` top cashers (strictly above `ns | pinned_partner | floating`, capped by `safe[s]`),
/// 2. 1-step partner entry transfer: if `leader` has `min_rem_leader[u] >= 1` in a suit `u` where
///    `pinned_partner[u]` has a top casher (`k_partner[u] >= 1`), leader cashes `total_leader`
///    (no trump-holding NS hand can discard since each `k <= safe[s]`), transfers in `u`, and
///    partner cashes `total_partner`, AND
/// 3. Universal single-suit lead-through tricks `lt_k[s]` (valid even when EW cards are floating!)
///    added on top of `total_leader` (excluding suit `s`) or `total_leader + total_partner`
///    (when partner has `min_rem_partner[s] >= 1` in an uncashed suit `s`).
#[inline]
pub(crate) fn universal_quick_tricks_ew(state: &State, ctx: &RootContext) -> (u8, [u8; 4]) {
    let leader_is_e = state.lead == Player::East;
    let (pinned_leader, pinned_partner) = if leader_is_e {
        (&state.pinned_e, &state.pinned_w)
    } else {
        (&state.pinned_w, &state.pinned_e)
    };
    let ti = ctx.trump.map(|t| t.index());
    let n_has_t = ti.is_some_and(|t| state.ns_cards[0][t] != 0);
    let s_has_t = ti.is_some_and(|t| state.ns_cards[1][t] != 0);

    let mut safe_arr = [0u8; 4];
    let mut k_leader = [0u8; 4];
    let mut mr_leader = [13u8; 4];
    let mut k_partner = [0u8; 4];
    let mut mr_partner = [13u8; 4];
    let mut min_rem_leader = [0u8; 4];
    let mut min_rem_partner = [0u8; 4];
    let mut lt_arr = [0u8; 4];
    let mut lt_from_partner = [0u8; 4];

    let mut opp_top_arr = [0u8; 4];
    let mut total_leader = 0u8;
    let mut total_partner = 0u8;

    for s in 0..4 {
        let safe = if ti == Some(s) || (!n_has_t && !s_has_t) {
            13u8
        } else {
            let ln = state.ns_cards[0][s].count_ones() as u8;
            let ls = state.ns_cards[1][s].count_ones() as u8;
            match (n_has_t, s_has_t) {
                (true, true) => ln.min(ls),
                (true, false) => ln,
                (false, true) => ls,
                (false, false) => 13,
            }
        };
        safe_arr[s] = safe;
        if safe == 0 {
            continue;
        }

        // Compute `(min_rem_e, min_rem_w)` across all shapes in `state.valid_shapes`.
        let (min_re, min_rw) = if !state.valid_shapes.is_empty() {
            let lo_e = state.played_e[s] as usize;
            let hi_e = (ctx.opp_counts[s] - state.played_w[s]) as usize;
            let mut min_e = hi_e;
            for k in lo_e..=hi_e {
                if !state.valid_shapes.and(ctx.mask_eq[s][k]).is_empty() {
                    min_e = k;
                    break;
                }
            }
            let mut max_e = lo_e;
            for k in (lo_e..=hi_e).rev() {
                if !state.valid_shapes.and(ctx.mask_eq[s][k]).is_empty() {
                    max_e = k;
                    break;
                }
            }
            (
                (min_e as u8).saturating_sub(state.played_e[s]),
                (ctx.opp_counts[s].saturating_sub(max_e as u8)).saturating_sub(state.played_w[s]),
            )
        } else {
            (0, 0)
        };
        let (min_rl, min_rp) = if leader_is_e {
            (min_re, min_rw)
        } else {
            (min_rw, min_re)
        };
        min_rem_leader[s] = min_rl;
        min_rem_partner[s] = min_rp;

        // 1a. Pinned leader top cashers.
        let pl = pinned_leader[s];
        if pl != 0 {
            let others =
                state.ns_cards[0][s] | state.ns_cards[1][s] | pinned_partner[s] | state.floating[s];
            let k = if others == 0 {
                (pl.count_ones() as u8).min(safe)
            } else {
                let thr = top_rank(others);
                ((pl >> (thr + 1)).count_ones() as u8).min(safe)
            };
            if k > 0 {
                k_leader[s] = k;
                total_leader = total_leader.saturating_add(k);
                let mut m = pl;
                let mut rem_k = k;
                let mut r = 13u8;
                while rem_k > 0 && m != 0 {
                    r = top_rank(m);
                    m &= !(1u16 << r);
                    rem_k -= 1;
                }
                mr_leader[s] = r;
            }
        }

        // 1b. Pinned partner top cashers (reachable via 1-step entry transfer).
        let pp = pinned_partner[s];
        if pp != 0 {
            let others =
                state.ns_cards[0][s] | state.ns_cards[1][s] | pinned_leader[s] | state.floating[s];
            let k = if others == 0 {
                (pp.count_ones() as u8).min(safe)
            } else {
                let thr = top_rank(others);
                ((pp >> (thr + 1)).count_ones() as u8).min(safe)
            };
            if k > 0 {
                k_partner[s] = k;
                total_partner = total_partner.saturating_add(k);
                let mut m = pp;
                let mut rem_k = k;
                let mut r = 13u8;
                while rem_k > 0 && m != 0 {
                    r = top_rank(m);
                    m &= !(1u16 << r);
                    rem_k -= 1;
                }
                mr_partner[s] = r;
            }
        }

        // 2. Universal single-suit lead-through quick tricks (independent of EW card split!).
        let opp_s = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
        if opp_s != 0 && !state.valid_shapes.is_empty() {
            let ns_s = state.ns_cards[0][s] | state.ns_cards[1][s];
            let opp_top = if ns_s == 0 {
                opp_s.count_ones() as u8
            } else {
                let thr = top_rank(ns_s);
                (opp_s >> (thr + 1)).count_ones() as u8
            };
            opp_top_arr[s] = opp_top;
            if opp_top > 0 {
                let base_lt = opp_top.min(safe).min(min_re).min(min_rw);
                lt_arr[s] = if base_lt == 0 && min_rl >= 1 { 1 } else { base_lt };
                lt_from_partner[s] = if base_lt == 0 && min_rp >= 1 { 1 } else { base_lt };
            }
        }
    }

    // Best bound among:
    // (a) `total_leader` alone
    let mut best_qt = total_leader;
    let mut best_mr = mr_leader;

    // (b) `total_leader` + lead-through in one suit `s` (replacing `k_leader[s]` with `eff_lt`).
    //     During `other_l = total_leader - k_leader[s]` cashers, leader never discards from `s`,
    //     while partner's guaranteed length in `s` can drop by at most `other_l`.
    for s in 0..4 {
        if opp_top_arr[s] > 0 && safe_arr[s] > 0 {
            let other_l = total_leader.saturating_sub(k_leader[s]);
            let rem_p_after = min_rem_partner[s].saturating_sub(other_l);
            let base = opp_top_arr[s]
                .min(safe_arr[s])
                .min(min_rem_leader[s])
                .min(rem_p_after);
            let eff_lt = if base == 0 && min_rem_leader[s] >= 1 {
                1
            } else {
                base
            };
            let cand = other_l.saturating_add(eff_lt);
            if cand > best_qt {
                best_qt = cand;
                let mut mr = mr_leader;
                mr[s] = 13; // lead-through in `s` is independent of EW card split!
                best_mr = mr;
            }
        }
        // Also check single-suit `lt_arr[s]` alone (with `other_l = 0`).
        if lt_arr[s] > best_qt {
            best_qt = lt_arr[s];
            best_mr = [13; 4];
        }
    }

    // (c) 1-step partner transfer: leader cashes `total_leader`, transfers via a suit `u` where
    //     `k_partner[u] >= 1` and `min_rem_leader[u] >= 1` (note `k_leader[u] == 0` automatically
    //     since `k_partner[u] >= 1` requires `pinned_partner[u]` strictly above `pinned_leader[u]`),
    //     then partner cashes `total_partner` (plus optional lead-through in an uncashed suit `s`).
    let can_transfer = total_partner > 0
        && (0..4).any(|u| k_partner[u] >= 1 && min_rem_leader[u] >= 1);
    if can_transfer {
        let mut combined_mr = [13u8; 4];
        for s in 0..4 {
            combined_mr[s] = mr_leader[s].min(mr_partner[s]);
        }
        let xfer_base = total_leader.saturating_add(total_partner);
        if xfer_base > best_qt {
            best_qt = xfer_base;
            best_mr = combined_mr;
        }
        for s in 0..4 {
            if k_leader[s] == 0 && opp_top_arr[s] > 0 && safe_arr[s] > 0 {
                let other_p = total_partner.saturating_sub(k_partner[s]);
                let rem_p_after = min_rem_partner[s].saturating_sub(total_leader);
                let rem_l_after = min_rem_leader[s].saturating_sub(other_p);
                let base = opp_top_arr[s]
                    .min(safe_arr[s])
                    .min(rem_p_after)
                    .min(rem_l_after);
                let eff_lt = if base == 0 && rem_p_after >= 1 {
                    1
                } else {
                    base
                };
                let cand = total_leader
                    .saturating_add(other_p)
                    .saturating_add(eff_lt);
                if cand > best_qt && lt_from_partner[s] >= eff_lt {
                    best_qt = cand;
                    let mut mr = combined_mr;
                    mr[s] = 13;
                    best_mr = mr;
                }
            }
        }
    }

    // Cap by total remaining tricks so the bound never exceeds `state.remaining_tricks()`.
    let rem = state.remaining_tricks();
    if best_qt > rem {
        best_qt = rem;
    }
    (best_qt, best_mr)
}

pub fn can_ever_make_fast(
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
    dd_solver: &mut DdSolver,
) -> (bool, bool) {
    let mut tt = TranspositionTable::new_mb(4);
    can_ever_make_fast_with_tt(state, ctx, target, node_budget, dd_solver, &mut tt, None)
}

/// Fast, 100%-sound DD-dead check with a reusable winning-ranks `TranspositionTable`
/// and optional witness defender refutation hint `witness_def_move`.
pub fn can_ever_make_fast_with_tt(
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
    dd_solver: &mut DdSolver,
    tt: &mut TranspositionTable,
    witness_def_move: Option<Card>,
) -> (bool, bool) {
    let (ok, ab, _) = can_ever_make_fast_with_tt_nodes(
        state,
        ctx,
        target,
        node_budget,
        dd_solver,
        tt,
        witness_def_move,
    );
    (ok, ab)
}

/// Same as `can_ever_make_fast_with_tt`, also returning the exact number of search nodes spent.
pub fn can_ever_make_fast_with_tt_nodes(
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
    dd_solver: &mut DdSolver,
    tt: &mut TranspositionTable,
    witness_def_move: Option<Card>,
) -> (bool, bool, u64) {
    let root_ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
    let mut fctx = FastDeadCtx {
        ctx,
        target,
        node_budget,
        nodes: 0,
        tt,
        dd_solver,
        decl_killers: [[None; 2]; 52],
        def_killers: [[None; 2]; 52],
        witness_def_move,
        root_ply,
        vc: None,
    };
    let (ok, ab, _) = can_ever_make_fast_inner(state, &[], &mut fctx);
    (ok, ab, fctx.nodes)
}

/// Existential (any-strategy) Lazy Viable-Move Pruning (`V_C`) covering-set check:
/// - At declarer nodes while `c_states` is non-empty and `vc_nodes_left > 0`, lazily checks
///   whether each candidate move `c` is viable for the already-covered set `C` (`c_states`).
///   Any move proven non-viable for `C` (`Some(false)` or DD-witness failure on `C`) is cached
///   monotonically in `pruned_moves` and skipped forever for this line.
/// - When `c_states` becomes empty (defenders eliminated all layouts in `C`) or `vc_nodes_left`
///   reaches 0, seamlessly falls back to unconstrained symbolic DD search with 8-way `PartitionTT`!
/// - Zero fixed depth cap: scales purely with the anytime `node_budget`.
///
/// **100% Soundness:** Returns `(false, false, nodes)` ONLY when mathematically proven that NO
/// strategy winning `C` can win ANY concrete layout in `state`.
#[allow(clippy::too_many_arguments)]
pub fn can_ever_make_fast_with_vc(
    state: &State,
    c_states: &[State],
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
    solver: &mut crate::solver::Solver,
    dd_solver: &mut DdSolver,
    tt: &mut TranspositionTable,
    pruned_moves: &mut std::collections::HashSet<(Vec<Card>, Card)>,
) -> (bool, bool, u64) {
    let root_ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
    let mut fctx = FastDeadCtx {
        ctx,
        target,
        node_budget,
        nodes: 0,
        tt,
        dd_solver,
        decl_killers: [[None; 2]; 52],
        def_killers: [[None; 2]; 52],
        witness_def_move: None,
        root_ply,
        vc: Some(VcContext {
            solver,
            pruned_moves,
            path: Vec::with_capacity(32),
            vc_nodes_left: node_budget,
        }),
    };
    let (ok, ab, _) = can_ever_make_fast_inner(state, c_states, &mut fctx);
    (ok, ab, fctx.nodes)
}

/// Exact universal lower bound on EW's unavoidable trump tricks across ALL `L ∈ S(state)`.
/// 100% sound for existential `can_ever_make_fast`: returns `k` only if EVERY concrete layout
/// in `state` gives EW at least `k` tricks.
#[inline]
fn universal_min_ew_trump_tricks(state: &State, ctx: &RootContext) -> u8 {
    let Some(tr) = ctx.trump else {
        return 0;
    };
    let ti = tr.index();
    let opp_t = state.pinned_e[ti] | state.pinned_w[ti] | state.floating[ti];
    if opp_t == 0 {
        return 0;
    }
    let total_opp_t = opp_t.count_ones() as u8;
    let ns_t = state.ns_cards[0][ti] | state.ns_cards[1][ti];

    // Minimum over active shapes of max(east_rem_trumps, west_rem_trumps).
    let mut min_max_def_t = u8::MAX;
    for k in 0..=ctx.opp_counts[ti] {
        if !state.valid_shapes.and(ctx.mask_eq[ti][k as usize]).is_empty() {
            let e_rem = k.saturating_sub(state.played_e[ti]);
            let w_rem = (ctx.opp_counts[ti] - k).saturating_sub(state.played_w[ti]);
            let mx = e_rem.max(w_rem);
            if mx < min_max_def_t {
                min_max_def_t = mx;
            }
        }
    }
    if min_max_def_t == u8::MAX {
        return 0;
    }

    let mut min_ew = 0u8;
    let mut tmp = opp_t;
    while tmp != 0 {
        let r = tmp.trailing_zeros() as u8;
        tmp &= tmp - 1;
        let ge_mask = (!((1u16 << r) - 1)) & 0x1FFF;
        let gt_mask = if r >= 12 {
            0
        } else {
            (!((1u16 << (r + 1)) - 1)) & 0x1FFF
        };
        let opp_ge = (opp_t & ge_mask).count_ones() as u8;
        let ns_gt = (ns_t & gt_mask).count_ones() as u8;
        let p_ge = opp_ge
            .saturating_sub(total_opp_t.saturating_sub(min_max_def_t))
            .max((state.pinned_e[ti] & ge_mask).count_ones() as u8)
            .max((state.pinned_w[ti] & ge_mask).count_ones() as u8);
        min_ew = min_ew.max(p_ge.saturating_sub(ns_gt));
    }

    // Top opponent trumps strictly above all NS trumps: at least ceil(h/2) sit in one hand.
    let h = if ns_t == 0 {
        total_opp_t
    } else {
        let top_ns = 15 - ns_t.leading_zeros() as u8;
        let gt_mask = if top_ns >= 12 {
            0
        } else {
            (!((1u16 << (top_ns + 1)) - 1)) & 0x1FFF
        };
        (opp_t & gt_mask).count_ones() as u8
    };
    min_ew = min_ew.max((h + 1) / 2);
    min_ew
}

/// Exact universal 100%-sound side-suit guarded-winner lower bound (valid for ANY `need_rem`!).
///
/// Theorem: For any non-trump suit `s`, let `H, P` be `{North, South}` with `h_s >= p_s_cnt >= 1`.
/// If `∀ u != s: h_u <= p_u`, then `P` can never discard suit `s` on a non-`s` trick while still
/// holding `s`, so NS must lead suit `s` at least `p_s_cnt` times and neither N nor S can ruff
/// the first `p_s_cnt` leads of `s`. If a single defender `d` holds `k_p` pinned cards in `s`
/// with `k_p > ns_higher` (cards of NS strictly above `top_rank(pinned_d[s])`) and
/// `p_s_cnt > ns_higher`, then `d` keeps `g = ns_higher + 1 <= p_s_cnt` guards untouched across
/// all non-`s` tricks and is 100% guaranteed to win at least 1 trick in suit `s`.
///
/// Returns `(min_ew_side_tricks, max_guards_in_one_hand, min_rank)`.
#[inline]
fn universal_min_ew_sidesuit_tricks(
    state: &State,
    ctx: &RootContext,
    rem: u8,
    need_rem: u8,
) -> (u8, u8, [u8; 4]) {
    // Only sound when `need_rem == rem` (EW never gets on lead to lead a suit both N and S are
    // void in, which would let P discard suit `s` while H ruffs!).
    if need_rem < rem || rem == 0 {
        return (0, 0, [13; 4]);
    }
    let mut side_tricks = 0u8;
    let mut guards_e = 0u8;
    let mut guards_w = 0u8;
    let mut mr = [13u8; 4];

    for s in 0..4 {
        if ctx.trump.map_or(false, |t| t.index() == s) {
            continue;
        }
        let n_s = state.ns_cards[0][s].count_ones() as u8;
        let s_s = state.ns_cards[1][s].count_ones() as u8;
        let (h_idx, p_idx, p_s_cnt) = if n_s >= s_s {
            (0usize, 1usize, s_s)
        } else {
            (1usize, 0usize, n_s)
        };
        if p_s_cnt == 0 {
            continue;
        }
        // Check `∀ u != s: h_u <= p_u` so `P` can never discard suit `s` before `s` is exhausted.
        let mut h_le_p_other = true;
        for u in 0..4 {
            if u == s {
                continue;
            }
            if state.ns_cards[h_idx][u].count_ones() > state.ns_cards[p_idx][u].count_ones() {
                h_le_p_other = false;
                break;
            }
        }
        if !h_le_p_other {
            continue;
        }
        let ns_s_mask = state.ns_cards[0][s] | state.ns_cards[1][s];
        let mut best_g = u8::MAX;
        let mut best_is_e = false;
        for (is_e, def_pinned) in [(true, state.pinned_e[s]), (false, state.pinned_w[s])] {
            if def_pinned == 0 {
                continue;
            }
            let k_p = def_pinned.count_ones() as u8;
            let top_p = 15 - def_pinned.leading_zeros() as u8;
            let gt_mask = if top_p >= 12 {
                0
            } else {
                (!((1u16 << (top_p + 1)) - 1)) & 0x1FFF
            };
            let ns_higher = (ns_s_mask & gt_mask).count_ones() as u8;
            let g = ns_higher + 1;
            if k_p >= g && p_s_cnt >= g && g < best_g {
                best_g = g;
                best_is_e = is_e;
            }
        }
        if best_g < u8::MAX {
            side_tricks += 1;
            mr[s] = 0;
            if best_is_e {
                guards_e = guards_e.saturating_add(best_g);
            } else {
                guards_w = guards_w.saturating_add(best_g);
            }
        }
    }
    (side_tricks, guards_e.max(guards_w), mr)
}

/// Backward-compatible wrapper used by existing unit tests.
#[inline]
#[allow(dead_code)]
fn universal_ew_wins_sidesuit_on_runout(state: &State, ctx: &RootContext, rem: u8, need_rem: u8) -> bool {
    if need_rem < rem || rem == 0 {
        return false;
    }
    universal_min_ew_sidesuit_tricks(state, ctx, rem, need_rem).0 >= 1
}

/// Minimum remaining cards `player` (East or West) holds in suit `s` across all `shapes`.
#[inline]
fn min_rem_len_for_shapes(
    state: &State,
    ctx: &RootContext,
    shapes: ShapeSet,
    player: Player,
    s: usize,
) -> u8 {
    let mut mn = u8::MAX;
    for k in 0..=ctx.opp_counts[s] {
        if !shapes.and(ctx.mask_eq[s][k as usize]).is_empty() {
            let rem_s = if player == Player::East {
                k.saturating_sub(state.played_e[s])
            } else {
                (ctx.opp_counts[s] - k).saturating_sub(state.played_w[s])
            };
            if rem_s < mn {
                mn = rem_s;
            }
        }
    }
    if mn == u8::MAX { 0 } else { mn }
}

/// Keeps the lowest `n` set bits of `mask`.
#[inline]
fn lowest_n_bits(mut mask: u16, n: u8) -> u16 {
    let mut out = 0u16;
    for _ in 0..n {
        if mask == 0 {
            break;
        }
        let lsb = mask & mask.wrapping_neg();
        out |= lsb;
        mask ^= lsb;
    }
    out
}

/// Keeps the highest `n` set bits of `mask`.
#[inline]
fn highest_n_bits(mut mask: u16, n: u8) -> u16 {
    let mut out = 0u16;
    for _ in 0..n {
        if mask == 0 {
            break;
        }
        let r = 15 - mask.leading_zeros() as u8;
        let bit = 1u16 << r;
        out |= bit;
        mask ^= bit;
    }
    out
}

fn can_ever_make_fast_inner(
    state: &State,
    vc_states: &[State],
    fctx: &mut FastDeadCtx<'_>,
) -> (bool, bool, [u8; 4]) {
    let ctx = fctx.ctx;
    let target = fctx.target;
    if state.tricks_ns >= target {
        return (true, false, [13; 4]);
    }
    let rem = state.remaining_tricks();
    if state.tricks_ns + rem < target {
        return (false, false, [13; 4]);
    }
    if fctx.nodes >= fctx.node_budget {
        return (true, true, [0; 4]);
    }
    let vc_active =
        !vc_states.is_empty() && fctx.vc.as_ref().is_some_and(|v| v.vc_nodes_left > 0);
    if state.floating == [0; 4] && !vc_active {
        let dd = DdState::from_concrete(state, ctx, state.pinned_e, state.pinned_w);
        let rem_b = fctx.node_budget.saturating_sub(fctx.nodes).max(1);
        fctx.dd_solver.reset_search_limits(Some(rem_b));
        let (ok, _, dd_mr) = fctx.dd_solver.can_make_full(&dd, target);
        fctx.nodes = fctx.nodes.saturating_add(fctx.dd_solver.nodes());
        if fctx.dd_solver.aborted() {
            return (true, true, [0; 4]);
        }
        return (ok, false, dd_mr);
    }
    fctx.nodes += 1;

    let need_rem = target - state.tricks_ns;
    let mut tt_info: Option<(u64, [u64; 4], [SuitMask; 4])> = None;
    let mut tt_best: Option<Card> = None;

    if state.trick_len == 0 && rem >= 2 {
        // 1. PartitionTT probe (only when `!vc_active` so TT stays 100% strategy-independent!).
        if !state.has_cond() && !vc_active {
            let mut ns_len = [[0u8; 4]; 2];
            let mut pe_len = [0u8; 4];
            let mut pw_len = [0u8; 4];
            let mut fl_len = [0u8; 4];
            for s in 0..4 {
                ns_len[0][s] = state.ns_cards[0][s].count_ones() as u8;
                ns_len[1][s] = state.ns_cards[1][s].count_ones() as u8;
                pe_len[s] = state.pinned_e[s].count_ones() as u8;
                pw_len[s] = state.pinned_w[s].count_ones() as u8;
                fl_len[s] = state.floating[s].count_ones() as u8;
            }
            let key = compute_bucket_hash(
                state.lead,
                &ns_len,
                &pe_len,
                &pw_len,
                &fl_len,
                &state.played_e,
                &state.valid_shapes,
            );
            let (rel_owners, live) = encode_rel_owners(
                &state.ns_cards,
                &state.pinned_e,
                &state.pinned_w,
                &state.floating,
            );
            let probe = fctx.tt.probe(key, &rel_owners, need_rem);
            if let Some((can, _, hit_rel_k)) = probe.cutoff {
                let hit_mr = rel_k_to_min_rank(&hit_rel_k, &live);
                return (can, false, hit_mr);
            }
            tt_best = probe.best_move;
            tt_info = Some((key, rel_owners, live));
        }

        // 2. O(1) 100%-sound quick tricks for BOTH sides (universal EW cashers only!).
        if state.lead.is_declarer_side() {
            if need_rem == rem {
                if let Some(mr_loss) =
                    crate::solver::declarer_must_lose_first_trick(state, ctx)
                {
                    return (false, false, mr_loss);
                }
            }
            if !vc_active {
                let (qt, mr) = quick_tricks_ns_with_ranks(state, ctx);
                if qt >= need_rem {
                    return (true, false, mr);
                }
            }
        } else {
            let (qt_ew, mr_ew) = universal_quick_tricks_ew(state, ctx);
            if rem.saturating_sub(qt_ew) < need_rem {
                return (false, false, mr_ew);
            }
        }

        // 3. O(1) 100%-universal unavoidable trump + side-suit guarded-winner lower bounds
        //    (valid for ANY `need_rem`, not just `need_rem == rem`!).
        let min_ew_t = universal_min_ew_trump_tricks(state, ctx);
        let (min_ew_side, max_side_guards, side_mr) =
            universal_min_ew_sidesuit_tricks(state, ctx, rem, need_rem);
        let combined_ew = if min_ew_t > 0 && min_ew_side > 0 {
            if min_ew_t.saturating_add(max_side_guards) <= rem {
                min_ew_t.saturating_add(min_ew_side)
            } else {
                min_ew_t.max(min_ew_side)
            }
        } else {
            min_ew_t.max(min_ew_side)
        };
        if rem.saturating_sub(combined_ew) < need_rem {
            let mut mr = side_mr;
            if min_ew_t > 0 {
                if let Some(tr) = ctx.trump {
                    mr[tr.index()] = 0;
                }
            }
            return (false, false, mr);
        }
    }

    let player = state.current_player();
    let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);

    let (result, aborted, res_mr, best_mv) = if player.is_declarer_side() {
        let mut moves = Vec::with_capacity(16);
        let mut run_bounds = [(0u8, 0u8); 52];
        state.legal_moves_equiv_with_runs(ctx, &mut moves, &mut run_bounds);
        order_moves_optimistic(state, ctx, &mut moves, true);
        let dk = fctx.decl_killers[ply];
        promote_priority_moves(&mut moves, &[tt_best, dk[0], dk[1]]);

        let mut any_aborted = false;
        let mut found = false;
        let mut win_mv: Option<Card> = None;
        let mut acc_mr = [13u8; 4];

        for &c in &moves {
            let Some(next) = state.apply_move(ctx, c) else {
                continue;
            };
            let (ok, ab, mut child_mr) = if vc_active {
                let mut skip_move = false;
                let mut next_c: Vec<State> = Vec::with_capacity(vc_states.len());
                if let Some(ref mut vc) = fctx.vc {
                    if vc.pruned_moves.contains(&(vc.path.clone(), c)) {
                        skip_move = true;
                    } else {
                        for sc in vc_states {
                            if let Some(nsc) = sc.apply_move(ctx, c) {
                                next_c.push(nsc);
                            } else {
                                skip_move = true;
                                break;
                            }
                        }
                        if skip_move {
                            vc.pruned_moves.insert((vc.path.clone(), c));
                        } else if vc.vc_nodes_left > 0 {
                            // 1. Fast concrete DD-witness refutation on `C` (~0.2ms).
                            let w_cap = (vc.vc_nodes_left / 8).clamp(1, 20_000);
                            let (dead0, n0) =
                                vc.solver.dd_witness_fails(&next_c[0], ctx, target, w_cap);
                            vc.vc_nodes_left = vc.vc_nodes_left.saturating_sub(n0);
                            if dead0 {
                                vc.pruned_moves.insert((vc.path.clone(), c));
                                skip_move = true;
                            } else if next_c.len() >= 2 && vc.vc_nodes_left > 0 {
                                let last = &next_c[next_c.len() - 1];
                                let w_cap2 = (vc.vc_nodes_left / 8).clamp(1, 20_000);
                                let (dead1, n1) =
                                    vc.solver.dd_witness_fails(last, ctx, target, w_cap2);
                                vc.vc_nodes_left = vc.vc_nodes_left.saturating_sub(n1);
                                if dead1 {
                                    vc.pruned_moves.insert((vc.path.clone(), c));
                                    skip_move = true;
                                }
                            }
                            // 2. Hint check + union refutation on `C` (anytime budget, zero fixed depth).
                            if !skip_move && vc.vc_nodes_left > 0 {
                                let h_cap = (vc.vc_nodes_left / 8).max(1);
                                let (h_ok, h_nodes) =
                                    crate::exact_sd::can_make_union_following_hints_nodes(
                                        &next_c,
                                        ctx,
                                        target,
                                        vc.solver,
                                        h_cap,
                                    );
                                vc.vc_nodes_left = vc.vc_nodes_left.saturating_sub(h_nodes.max(1));
                                if !h_ok && vc.vc_nodes_left > 0 {
                                    let probe_b = (vc.vc_nodes_left / 4).max(1);
                                    let res = crate::exact_sd::can_make_union(
                                        &next_c,
                                        ctx,
                                        target,
                                        vc.solver,
                                        probe_b,
                                    );
                                    vc.vc_nodes_left = vc.vc_nodes_left.saturating_sub(
                                        if res.is_some() {
                                            (probe_b / 4).max(1)
                                        } else {
                                            probe_b
                                        },
                                    );
                                    if res == Some(false) {
                                        vc.pruned_moves.insert((vc.path.clone(), c));
                                        skip_move = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if skip_move {
                    continue;
                }
                if let Some(ref mut vc) = fctx.vc {
                    vc.path.push(c);
                }
                let r = can_ever_make_fast_inner(&next, &next_c, fctx);
                if let Some(ref mut vc) = fctx.vc {
                    vc.path.pop();
                }
                r
            } else {
                can_ever_make_fast_inner(&next, &[], fctx)
            };
            if ab {
                any_aborted = true;
                found = true;
                break;
            }
            if state.trick_len == 3 {
                update_trick_min_rank_fast(state.lead, &next, &mut child_mr);
            }
            if ok {
                fctx.record_decl_killer(ply, c);
                found = true;
                win_mv = Some(c);
                acc_mr = child_mr;
                break;
            }
            // All-moves node refutation: apply touching-run pin-down for PartitionTT soundness!
            let (run_last, run_top) = run_bounds[c.0 as usize];
            let cs = c.suit_idx();
            if child_mr[cs] <= run_top {
                child_mr[cs] = child_mr[cs].min(run_last);
            }
            for s in 0..4 {
                acc_mr[s] = acc_mr[s].min(child_mr[s]);
            }
        }
        (found, any_aborted, acc_mr, win_mv)
    } else {
        // ---- Covering-Set Defender Search (100% Sound!) ----
        let pinned = if player == Player::East {
            state.pinned_e
        } else {
            state.pinned_w
        };
        let pinned_cnt: u8 = pinned.iter().map(|m| m.count_ones() as u8).sum();
        let need_float = rem.saturating_sub(pinned_cnt);

        // Memoize per-move outcomes + min_rank at this node so no card is searched twice across covers.
        let mut known_true = [0u16; 4];
        let mut known_false = [0u16; 4];
        let mut known_false_mr = [[13u8; 4]; 52];
        let mut any_aborted = false;

        let def_pri = [
            tt_best,
            if ply == fctx.root_ply {
                fctx.witness_def_move
            } else {
                None
            },
            fctx.def_killers[ply][0],
            fctx.def_killers[ply][1],
        ];

        let eval_cover = |cover: &[Card],
                          src_masks: &[u16; 4],
                          known_true: &mut [u16; 4],
                          known_false: &mut [u16; 4],
                          known_false_mr: &mut [[u8; 4]; 52],
                          any_aborted: &mut bool,
                          fctx: &mut FastDeadCtx<'_>|
         -> Option<[u8; 4]> {
            if cover.is_empty() {
                return None;
            }
            for &c in cover {
                if (known_true[c.suit_idx()] & c.bit()) != 0 {
                    return None;
                }
            }
            let mut cov_mr = [13u8; 4];
            for &c in cover {
                let mut child_mr = if (known_false[c.suit_idx()] & c.bit()) != 0 {
                    known_false_mr[c.0 as usize]
                } else {
                    if fctx.nodes >= fctx.node_budget {
                        *any_aborted = true;
                        return None;
                    }
                    let Some(next) = state.apply_move(ctx, c) else {
                        known_false[c.suit_idx()] |= c.bit();
                        known_false_mr[c.0 as usize] = [13; 4];
                        continue;
                    };
                    let (ok, ab, mut mr) = if vc_active {
                        let next_c: Vec<State> =
                            vc_states.iter().filter_map(|s| s.apply_move(ctx, c)).collect();
                        if let Some(ref mut vc) = fctx.vc {
                            vc.path.push(c);
                        }
                        let r = can_ever_make_fast_inner(&next, &next_c, fctx);
                        if let Some(ref mut vc) = fctx.vc {
                            vc.path.pop();
                        }
                        r
                    } else {
                        can_ever_make_fast_inner(&next, &[], fctx)
                    };
                    if ab {
                        *any_aborted = true;
                        return None;
                    }
                    if state.trick_len == 3 {
                        update_trick_min_rank_fast(state.lead, &next, &mut mr);
                    }
                    if ok {
                        known_true[c.suit_idx()] |= c.bit();
                        return None;
                    }
                    fctx.record_def_killer(ply, c);
                    known_false[c.suit_idx()] |= c.bit();
                    known_false_mr[c.0 as usize] = mr;
                    mr
                };
                pin_collapsed_rep_min_rank(state, src_masks[c.suit_idx()], c, &mut child_mr);
                // Because a covering set only tests a subset of cards (not all legal cards),
                // the ownership of each played cover card `c` itself mattered to the proof!
                child_mr[c.suit_idx()] = child_mr[c.suit_idx()].min(c.rank());
                for s in 0..4 {
                    cov_mr[s] = cov_mr[s].min(child_mr[s]);
                }
            }
            Some(cov_mr)
        };

        let push_pin_reps = |s: usize, mask: u16, out: &mut Vec<Card>| {
            if mask == 0 {
                return;
            }
            if !state.has_cond() && !vc_active {
                push_pinned_equiv(state, s, mask, out);
            } else {
                let mut m = mask;
                while m != 0 {
                    let r = m.trailing_zeros() as u8;
                    m &= m - 1;
                    out.push(Card::new(Suit::from_usize(s), r));
                }
            }
        };

        let push_subset_reps = |s: usize, mask: u16, out: &mut Vec<Card>| {
            if mask == 0 {
                return;
            }
            if state.has_cond() || vc_active {
                let mut m = mask;
                while m != 0 {
                    let r = m.trailing_zeros() as u8;
                    m &= m - 1;
                    out.push(Card::new(Suit::from_usize(s), r));
                }
                return;
            }
            if state.trick_len >= 2 {
                push_pinned_equiv(state, s, mask, out);
                return;
            }
            let suit = Suit::from_usize(s);
            let mut live = state.live_cards_in_suit(s);
            let mut run_len = 0u8;
            let mut run_top = 0u8;
            let mut run_second_low = 0u8;
            let mut run_last = 0u8;
            let flush = |run_len: u8,
                         run_top: u8,
                         run_second_low: u8,
                         run_last: u8,
                         out: &mut Vec<Card>| {
                if run_len == 0 {
                    return;
                }
                out.push(Card::new(suit, run_last));
                if run_len >= 2 {
                    out.push(Card::new(suit, run_top));
                }
                if run_len >= 3 && run_second_low != run_top && run_second_low != run_last {
                    out.push(Card::new(suit, run_second_low));
                }
            };
            while live != 0 {
                let r = top_rank(live);
                let bit = 1u16 << r;
                live &= !bit;
                if (mask & bit) != 0 {
                    if run_len == 0 {
                        run_top = r;
                    } else {
                        run_second_low = run_last;
                    }
                    run_last = r;
                    run_len += 1;
                } else {
                    flush(run_len, run_top, run_second_low, run_last, out);
                    run_len = 0;
                }
            }
            flush(run_len, run_top, run_second_low, run_last, out);
        };

        let mut refuted_mr: Option<[u8; 4]> = None;
        let mut refuting_mv: Option<Card> = None;
        let led_suit = state.led_suit();
        let suit_order = ordered_suit_list(ctx, &def_pri);

        if let Some(ls_enum) = led_suit {
            let ls = ls_enum.index();
            let min_ls = min_rem_len_for_shapes(state, ctx, state.valid_shapes, player, ls);
            let must_follow = pinned[ls] != 0 || min_ls >= 1;
            let guaranteed_void = pinned[ls] == 0 && state.floating[ls] == 0;

            if must_follow {
                // Case 1: Following suit guaranteed!
                let mut pin_moves = Vec::with_capacity(8);
                push_pin_reps(ls, pinned[ls], &mut pin_moves);
                order_moves_optimistic(state, ctx, &mut pin_moves, true);
                promote_priority_moves(&mut pin_moves, &def_pri);
                for &c in &pin_moves {
                    if let Some(mr) = eval_cover(
                        &[c],
                        &pinned,
                        &mut known_true,
                        &mut known_false,
                        &mut known_false_mr,
                        &mut any_aborted,
                        fctx,
                    ) {
                        refuted_mr = Some(mr);
                        refuting_mv = Some(c);
                        break;
                    }
                }
                if refuted_mr.is_none() && state.floating[ls] != 0 {
                    let k_fl = min_ls.saturating_sub(pinned[ls].count_ones() as u8);
                    let m_fl = state.floating[ls].count_ones() as u8;
                    if k_fl >= 1 && m_fl >= k_fl {
                        let cov_sz = m_fl - k_fl + 1;
                        let low_m = lowest_n_bits(state.floating[ls], cov_sz);
                        let mut c_low = Vec::with_capacity(8);
                        push_subset_reps(ls, low_m, &mut c_low);
                        let mut sm = [0u16; 4];
                        sm[ls] = low_m;
                        if let Some(mr) = eval_cover(
                            &c_low,
                            &sm,
                            &mut known_true,
                            &mut known_false,
                            &mut known_false_mr,
                            &mut any_aborted,
                            fctx,
                        ) {
                            refuted_mr = Some(mr);
                            refuting_mv = c_low.first().copied();
                        } else if k_fl >= 2 {
                            let hi_m = highest_n_bits(state.floating[ls], cov_sz);
                            let mut c_high = Vec::with_capacity(8);
                            push_subset_reps(ls, hi_m, &mut c_high);
                            sm[ls] = hi_m;
                            if let Some(mr) = eval_cover(
                                &c_high,
                                &sm,
                                &mut known_true,
                                &mut known_false,
                                &mut known_false_mr,
                                &mut any_aborted,
                                fctx,
                            ) {
                                refuted_mr = Some(mr);
                                refuting_mv = c_high.first().copied();
                            }
                        }
                    }
                }
            } else if guaranteed_void {
                // Case 2b: Guaranteed void in `ls` (discard or ruff).
                let mut pin_moves = Vec::with_capacity(12);
                for &s in &suit_order {
                    push_pin_reps(s, pinned[s], &mut pin_moves);
                }
                order_moves_optimistic(state, ctx, &mut pin_moves, true);
                promote_priority_moves(&mut pin_moves, &def_pri);
                for &c in &pin_moves {
                    if let Some(mr) = eval_cover(
                        &[c],
                        &pinned,
                        &mut known_true,
                        &mut known_false,
                        &mut known_false_mr,
                        &mut any_aborted,
                        fctx,
                    ) {
                        refuted_mr = Some(mr);
                        refuting_mv = Some(c);
                        break;
                    }
                }
                if refuted_mr.is_none() {
                    for &s in &suit_order {
                        if state.floating[s] == 0 {
                            continue;
                        }
                        let min_s =
                            min_rem_len_for_shapes(state, ctx, state.valid_shapes, player, s);
                        let k_fl = min_s.saturating_sub(pinned[s].count_ones() as u8);
                        let m_fl = state.floating[s].count_ones() as u8;
                        if k_fl >= 1 && m_fl >= k_fl {
                            let cov_sz = m_fl - k_fl + 1;
                            let low_m = lowest_n_bits(state.floating[s], cov_sz);
                            let mut c_low = Vec::with_capacity(8);
                            push_subset_reps(s, low_m, &mut c_low);
                            let mut sm = [0u16; 4];
                            sm[s] = low_m;
                            if let Some(mr) = eval_cover(
                                &c_low,
                                &sm,
                                &mut known_true,
                                &mut known_false,
                                &mut known_false_mr,
                                &mut any_aborted,
                                fctx,
                            ) {
                                refuted_mr = Some(mr);
                                refuting_mv = c_low.first().copied();
                                break;
                            }
                        }
                    }
                }
                if refuted_mr.is_none() && need_float >= 1 {
                    let mut all_fl: Vec<(bool, u8, usize)> = Vec::with_capacity(26);
                    for s in 0..4 {
                        let is_tr = ctx.trump.map_or(false, |t| t.index() == s);
                        let mut m = state.floating[s];
                        while m != 0 {
                            let r = m.trailing_zeros() as u8;
                            m &= m - 1;
                            all_fl.push((is_tr, r, s));
                        }
                    }
                    if all_fl.len() >= need_float as usize {
                        all_fl.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
                        let skip = (need_float as usize).saturating_sub(1);
                        let mut safe_masks = [0u16; 4];
                        for &(_, r, s) in all_fl.iter().skip(skip) {
                            safe_masks[s] |= 1u16 << r;
                        }
                        let mut c_safe = Vec::with_capacity(16);
                        for &s in &suit_order {
                            push_subset_reps(s, safe_masks[s], &mut c_safe);
                        }
                        if let Some(mr) = eval_cover(
                            &c_safe,
                            &safe_masks,
                            &mut known_true,
                            &mut known_false,
                            &mut known_false_mr,
                            &mut any_aborted,
                            fctx,
                        ) {
                            refuted_mr = Some(mr);
                            refuting_mv = c_safe.first().copied();
                        }
                    }
                }
            } else {
                // Case 3: Uncertain void (`pinned[ls] == 0`, `floating[ls] != 0`, `min_ls == 0`).
                let mut fl_ls = Vec::with_capacity(8);
                push_subset_reps(ls, state.floating[ls], &mut fl_ls);
                let mut sm_ls = [0u16; 4];
                sm_ls[ls] = state.floating[ls];
                if let Some(follow_mr) = eval_cover(
                    &fl_ls,
                    &sm_ls,
                    &mut known_true,
                    &mut known_false,
                    &mut known_false_mr,
                    &mut any_aborted,
                    fctx,
                ) {
                    let void_k = if player == Player::East {
                        state.played_e[ls] as usize
                    } else {
                        ctx.opp_counts[ls].saturating_sub(state.played_w[ls]) as usize
                    };
                    let void_shapes = if void_k <= ctx.opp_counts[ls] as usize {
                        state.valid_shapes.and(ctx.mask_eq[ls][void_k])
                    } else {
                        ShapeSet::EMPTY
                    };
                    if void_shapes.is_empty() {
                        refuted_mr = Some(follow_mr);
                        refuting_mv = fl_ls.first().copied();
                    } else {
                        let merge_void = |f_mr: [u8; 4], v_mr: [u8; 4]| -> [u8; 4] {
                            [
                                f_mr[0].min(v_mr[0]),
                                f_mr[1].min(v_mr[1]),
                                f_mr[2].min(v_mr[2]),
                                f_mr[3].min(v_mr[3]),
                            ]
                        };
                        let mut pin_moves = Vec::with_capacity(12);
                        for &s in &suit_order {
                            if s != ls {
                                push_pin_reps(s, pinned[s], &mut pin_moves);
                            }
                        }
                        order_moves_optimistic(state, ctx, &mut pin_moves, true);
                        promote_priority_moves(&mut pin_moves, &def_pri);
                        for &c in &pin_moves {
                            if let Some(v_mr) = eval_cover(
                                &[c],
                                &pinned,
                                &mut known_true,
                                &mut known_false,
                                &mut known_false_mr,
                                &mut any_aborted,
                                fctx,
                            ) {
                                refuted_mr = Some(merge_void(follow_mr, v_mr));
                                refuting_mv = Some(c);
                                break;
                            }
                        }
                        if refuted_mr.is_none() {
                            for &s in &suit_order {
                                if s == ls || state.floating[s] == 0 {
                                    continue;
                                }
                                let min_s =
                                    min_rem_len_for_shapes(state, ctx, void_shapes, player, s);
                                let k_fl = min_s.saturating_sub(pinned[s].count_ones() as u8);
                                let m_fl = state.floating[s].count_ones() as u8;
                                if k_fl >= 1 && m_fl >= k_fl {
                                    let cov_sz = m_fl - k_fl + 1;
                                    let low_m = lowest_n_bits(state.floating[s], cov_sz);
                                    let mut c_low = Vec::with_capacity(8);
                                    push_subset_reps(s, low_m, &mut c_low);
                                    let mut sm = [0u16; 4];
                                    sm[s] = low_m;
                                    if let Some(v_mr) = eval_cover(
                                        &c_low,
                                        &sm,
                                        &mut known_true,
                                        &mut known_false,
                                        &mut known_false_mr,
                                        &mut any_aborted,
                                        fctx,
                                    ) {
                                        refuted_mr = Some(merge_void(follow_mr, v_mr));
                                        refuting_mv = c_low.first().copied();
                                        break;
                                    }
                                }
                            }
                        }
                        if refuted_mr.is_none() && need_float >= 1 {
                            let mut other_fl: Vec<(bool, u8, usize)> = Vec::with_capacity(26);
                            for s in 0..4 {
                                if s == ls {
                                    continue;
                                }
                                let is_tr = ctx.trump.map_or(false, |t| t.index() == s);
                                let mut m = state.floating[s];
                                while m != 0 {
                                    let r = m.trailing_zeros() as u8;
                                    m &= m - 1;
                                    other_fl.push((is_tr, r, s));
                                }
                            }
                            if other_fl.len() >= need_float as usize {
                                other_fl.sort_unstable_by(|a, b| {
                                    b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1))
                                });
                                let skip = (need_float as usize).saturating_sub(1);
                                let mut safe_masks = [0u16; 4];
                                for &(_, r, s) in other_fl.iter().skip(skip) {
                                    safe_masks[s] |= 1u16 << r;
                                }
                                let mut c_safe = Vec::with_capacity(16);
                                for &s in &suit_order {
                                    if s != ls {
                                        push_subset_reps(s, safe_masks[s], &mut c_safe);
                                    }
                                }
                                if let Some(v_mr) = eval_cover(
                                    &c_safe,
                                    &safe_masks,
                                    &mut known_true,
                                    &mut known_false,
                                    &mut known_false_mr,
                                    &mut any_aborted,
                                    fctx,
                                ) {
                                    refuted_mr = Some(merge_void(follow_mr, v_mr));
                                    refuting_mv = c_safe.first().copied();
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // Case 2a: Defender on lead (`led_suit == None`).
            let mut pin_moves = Vec::with_capacity(12);
            for &s in &suit_order {
                push_pin_reps(s, pinned[s], &mut pin_moves);
            }
            order_moves_optimistic(state, ctx, &mut pin_moves, true);
            promote_priority_moves(&mut pin_moves, &def_pri);
            for &c in &pin_moves {
                if let Some(mr) = eval_cover(
                    &[c],
                    &pinned,
                    &mut known_true,
                    &mut known_false,
                    &mut known_false_mr,
                    &mut any_aborted,
                    fctx,
                ) {
                    refuted_mr = Some(mr);
                    refuting_mv = Some(c);
                    break;
                }
            }
            // Per-suit pigeonhole covers when leading (killer/trump suit FIRST!)
            if refuted_mr.is_none() {
                for &s in &suit_order {
                    if state.floating[s] == 0 {
                        continue;
                    }
                    let min_s = min_rem_len_for_shapes(state, ctx, state.valid_shapes, player, s);
                    let k_fl = min_s.saturating_sub(pinned[s].count_ones() as u8);
                    let m_fl = state.floating[s].count_ones() as u8;
                    if k_fl >= 1 && m_fl >= k_fl {
                        let cov_sz = m_fl - k_fl + 1;
                        let low_m = lowest_n_bits(state.floating[s], cov_sz);
                        let mut c_low = Vec::with_capacity(8);
                        push_subset_reps(s, low_m, &mut c_low);
                        let mut sm = [0u16; 4];
                        sm[s] = low_m;
                        if let Some(mr) = eval_cover(
                            &c_low,
                            &sm,
                            &mut known_true,
                            &mut known_false,
                            &mut known_false_mr,
                            &mut any_aborted,
                            fctx,
                        ) {
                            refuted_mr = Some(mr);
                            refuting_mv = c_low.first().copied();
                            break;
                        }
                        if k_fl >= 2 {
                            let hi_m = highest_n_bits(state.floating[s], cov_sz);
                            let mut c_high = Vec::with_capacity(8);
                            push_subset_reps(s, hi_m, &mut c_high);
                            sm[s] = hi_m;
                            if let Some(mr) = eval_cover(
                                &c_high,
                                &sm,
                                &mut known_true,
                                &mut known_false,
                                &mut known_false_mr,
                                &mut any_aborted,
                                fctx,
                            ) {
                                refuted_mr = Some(mr);
                                refuting_mv = c_high.first().copied();
                                break;
                            }
                        }
                    }
                }
            }
            // Cross-suit cover over all floating cards when `need_float >= 1`
            if refuted_mr.is_none() && need_float >= 1 {
                let mut all_fl: Vec<(bool, u8, usize)> = Vec::with_capacity(26);
                for s in 0..4 {
                    let is_tr = ctx.trump.map_or(false, |t| t.index() == s);
                    let mut m = state.floating[s];
                    while m != 0 {
                        let r = m.trailing_zeros() as u8;
                        m &= m - 1;
                        all_fl.push((is_tr, r, s));
                    }
                }
                if all_fl.len() >= need_float as usize {
                    all_fl.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
                    let skip = (need_float as usize).saturating_sub(1);
                    let mut safe_masks = [0u16; 4];
                    for &(_, r, s) in all_fl.iter().skip(skip) {
                        safe_masks[s] |= 1u16 << r;
                    }
                    let mut c_safe = Vec::with_capacity(16);
                    for &s in &suit_order {
                        push_subset_reps(s, safe_masks[s], &mut c_safe);
                    }
                    if let Some(mr) = eval_cover(
                        &c_safe,
                        &safe_masks,
                        &mut known_true,
                        &mut known_false,
                        &mut known_false_mr,
                        &mut any_aborted,
                        fctx,
                    ) {
                        refuted_mr = Some(mr);
                        refuting_mv = c_safe.first().copied();
                    }
                }
            }
        }

        if let Some(mr) = refuted_mr {
            (false, false, mr, refuting_mv)
        } else {
            (true, any_aborted, [0; 4], None)
        }
    };

    if !aborted {
        if let Some((key, rel_owners, live)) = tt_info {
            let rel_k = min_rank_to_rel_k(&res_mr, &live);
            let (lower, upper) = if result {
                (need_rem, rem)
            } else {
                (0, need_rem.saturating_sub(1))
            };
            fctx.tt
                .store(key, &rel_owners, rel_k, lower, upper, best_mv, rem);
        }
    }
    (result, aborted, res_mr)
}

/// Configuration for symbolic partitioning of the complete DD-solvable layout set.
#[derive(Clone, Debug)]
pub struct SymbolicDdConfig {
    /// Maximum number of symbolic splits (default: 4096).
    pub max_splits: u32,
    /// Per-check node budget for `Solver::can_make` win certification (default: 150_000).
    pub win_node_budget: u64,
    /// Per-check node budget for `can_ever_make_fast` dead certification (default: 100_000).
    pub dead_node_budget: u64,
    /// Optional wall-clock time budget.
    pub time_budget: Option<Duration>,
    /// TT size in MB for the internal `Solver` (default: 16).
    pub tt_mb: usize,
}

impl Default for SymbolicDdConfig {
    fn default() -> Self {
        Self {
            max_splits: 4_096,
            win_node_budget: 150_000,
            dead_node_budget: 100_000,
            time_budget: None,
            tt_mb: 16,
        }
    }
}

/// A clean, human-readable predicate over opponent hands used for symbolic DD splitting
/// and exact Boolean formula simplification.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum DdSplitPred {
    /// East's original length in `suit` belongs to bitmask `east_lengths` (bit `k` = East has `k`).
    SuitLength { suit: Suit, east_lengths: u16 },
    /// `card` belongs to East (`true`) or West (`false` when negated).
    CardInEast(Card),
}

impl DdSplitPred {
    /// Evaluate this predicate on a concrete deal `(east_orig_lens, east_rem)`.
    pub fn eval(&self, east_orig_lens: &[u8; 4], east_rem: &[SuitMask; 4]) -> bool {
        match *self {
            DdSplitPred::SuitLength { suit, east_lengths } => {
                (east_lengths & (1u16 << east_orig_lens[suit.index()])) != 0
            }
            DdSplitPred::CardInEast(c) => (east_rem[c.suit_idx()] & c.bit()) != 0,
        }
    }

    /// Format this predicate (or its negation) in concise bridge notation.
    pub fn format(&self, ctx: &RootContext, negated: bool) -> String {
        match *self {
            DdSplitPred::CardInEast(c) => {
                if negated {
                    format!("{} in West", c)
                } else {
                    format!("{} in East", c)
                }
            }
            DdSplitPred::SuitLength { suit, east_lengths } => {
                let opp = ctx.opp_counts[suit.index()];
                let all_mask = ((1u32 << (opp + 1)) - 1) as u16;
                let mask = if negated {
                    all_mask & !east_lengths
                } else {
                    east_lengths & all_mask
                };
                if mask == 0 {
                    return "false".to_string();
                }
                if mask == all_mask {
                    return "always".to_string();
                }
                // Use complement notation (`not (♦ 6-1)`) when it's strictly shorter!
                let comp = all_mask & !mask;
                if comp.count_ones() < mask.count_ones() {
                    let mut splits = Vec::new();
                    for k in 0..=opp {
                        if (comp & (1u16 << k)) != 0 {
                            splits.push(format!("{}-{}", k, opp - k));
                        }
                    }
                    return format!("not ({} {})", suit.symbol(), splits.join(" or "));
                }
                let mut splits = Vec::new();
                for k in 0..=opp {
                    if (mask & (1u16 << k)) != 0 {
                        splits.push(format!("{}-{}", k, opp - k));
                    }
                }
                format!("{} {}", suit.symbol(), splits.join(" or "))
            }
        }
    }
}

/// Exact simplified Boolean formula over `DdSplitPred` representing the DD-solvable layout set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DdFormula {
    True,
    False,
    Atom { pred: DdSplitPred, negated: bool },
    And(Vec<DdFormula>),
    Or(Vec<DdFormula>),
    /// `base AND NOT (exc_1) AND NOT (exc_2) ...`
    AndNot {
        base: Box<DdFormula>,
        exceptions: Vec<DdFormula>,
    },
}

impl DdFormula {
    /// Evaluate this formula on a concrete deal `(east_orig_lens, east_rem)`.
    pub fn eval(&self, east_orig_lens: &[u8; 4], east_rem: &[SuitMask; 4]) -> bool {
        match self {
            DdFormula::True => true,
            DdFormula::False => false,
            DdFormula::Atom { pred, negated } => {
                let v = pred.eval(east_orig_lens, east_rem);
                if *negated { !v } else { v }
            }
            DdFormula::And(parts) => parts.iter().all(|p| p.eval(east_orig_lens, east_rem)),
            DdFormula::Or(parts) => parts.iter().any(|p| p.eval(east_orig_lens, east_rem)),
            DdFormula::AndNot { base, exceptions } => {
                base.eval(east_orig_lens, east_rem)
                    && exceptions.iter().all(|e| !e.eval(east_orig_lens, east_rem))
            }
        }
    }

    /// Format this formula concisely in human-readable bridge notation.
    pub fn format(&self, ctx: &RootContext) -> String {
        match self {
            DdFormula::True => "always".to_string(),
            DdFormula::False => "never".to_string(),
            DdFormula::Atom { pred, negated } => pred.format(ctx, *negated),
            DdFormula::And(parts) => {
                let strs: Vec<String> = parts
                    .iter()
                    .map(|p| match p {
                        DdFormula::Or(_) | DdFormula::AndNot { .. } => {
                            format!("({})", p.format(ctx))
                        }
                        _ => p.format(ctx),
                    })
                    .collect();
                strs.join(" and ")
            }
            DdFormula::Or(parts) => {
                let strs: Vec<String> = parts
                    .iter()
                    .map(|p| match p {
                        DdFormula::And(_) | DdFormula::AndNot { .. } => {
                            format!("({})", p.format(ctx))
                        }
                        _ => p.format(ctx),
                    })
                    .collect();
                strs.join(" or ")
            }
            DdFormula::AndNot { base, exceptions } => {
                let mut out = match base.as_ref() {
                    DdFormula::True => String::new(),
                    DdFormula::Or(_) => format!("({})", base.format(ctx)),
                    other => other.format(ctx),
                };
                for exc in exceptions {
                    let e_str = match exc {
                        DdFormula::Atom { pred, negated } => pred.format(ctx, !*negated),
                        other => format!("not ({})", other.format(ctx)),
                    };
                    if out.is_empty() {
                        out = e_str;
                    } else {
                        out.push_str(" and ");
                        out.push_str(&e_str);
                    }
                }
                if out.is_empty() {
                    "always".to_string()
                } else {
                    out
                }
            }
        }
    }

    /// Format top-level branches as concise bullet points (one bullet per top-level disjunct).
    pub fn format_bullets(&self, ctx: &RootContext) -> Vec<String> {
        match self {
            DdFormula::Or(parts) => parts.iter().map(|p| format!("- {}", p.format(ctx))).collect(),
            other => vec![format!("- {}", other.format(ctx))],
        }
    }

    fn make_and(mut parts: Vec<DdFormula>) -> DdFormula {
        let mut flat = Vec::new();
        // Combine multiple `SuitLength` atoms on the same suit by intersecting their bitmasks!
        let mut suit_masks: [Option<u16>; 4] = [None; 4];
        const FULL_LEN_MASK: u16 = (1u16 << 14) - 1;

        for p in parts.drain(..) {
            match p {
                DdFormula::False => return DdFormula::False,
                DdFormula::True => {}
                DdFormula::And(inner) => {
                    for sub in inner {
                        match sub {
                            DdFormula::Atom {
                                pred: DdSplitPred::SuitLength { suit, east_lengths },
                                negated,
                            } => {
                                let m = if negated {
                                    FULL_LEN_MASK & !east_lengths
                                } else {
                                    east_lengths
                                };
                                let slot = &mut suit_masks[suit.index()];
                                *slot = Some(slot.map_or(m, |old| old & m));
                            }
                            other => flat.push(other),
                        }
                    }
                }
                DdFormula::Atom {
                    pred: DdSplitPred::SuitLength { suit, east_lengths },
                    negated,
                } => {
                    let m = if negated {
                        FULL_LEN_MASK & !east_lengths
                    } else {
                        east_lengths
                    };
                    let slot = &mut suit_masks[suit.index()];
                    *slot = Some(slot.map_or(m, |old| old & m));
                }
                other => flat.push(other),
            }
        }
        // Emit intersected suit-length atoms first (cleanest reading order: ♠, ♥, ♦, ♣)
        let mut merged = Vec::with_capacity(flat.len() + 4);
        for (s, slot) in suit_masks.iter().enumerate() {
            if let Some(m) = *slot {
                if m == 0 {
                    return DdFormula::False;
                }
                merged.push(DdFormula::Atom {
                    pred: DdSplitPred::SuitLength {
                        suit: Suit::from_usize(s),
                        east_lengths: m,
                    },
                    negated: false,
                });
            }
        }
        merged.extend(flat);
        match merged.len() {
            0 => DdFormula::True,
            1 => merged.pop().unwrap(),
            _ => DdFormula::And(merged),
        }
    }

    fn make_or(mut parts: Vec<DdFormula>) -> DdFormula {
        let mut flat = Vec::new();
        for p in parts.drain(..) {
            match p {
                DdFormula::True => return DdFormula::True,
                DdFormula::False => {}
                DdFormula::Or(inner) => flat.extend(inner),
                other => flat.push(other),
            }
        }
        match flat.len() {
            0 => DdFormula::False,
            1 => flat.pop().unwrap(),
            _ => DdFormula::Or(flat),
        }
    }

    fn make_and_not(base: DdFormula, mut exceptions: Vec<DdFormula>) -> DdFormula {
        exceptions.retain(|e| !matches!(e, DdFormula::False));
        if exceptions.iter().any(|e| matches!(e, DdFormula::True)) {
            return DdFormula::False;
        }
        if exceptions.is_empty() {
            return base;
        }
        match base {
            DdFormula::False => DdFormula::False,
            DdFormula::AndNot {
                base: inner_base,
                exceptions: mut inner_exc,
            } => {
                inner_exc.extend(exceptions);
                DdFormula::AndNot {
                    base: inner_base,
                    exceptions: inner_exc,
                }
            }
            other => DdFormula::AndNot {
                base: Box::new(other),
                exceptions,
            },
        }
    }
}

/// A single un-nested conjunction of suit-length and card-location constraints:
/// e.g. `♠ 2-3 and not (♥ 5-0) and ♥Q in East`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct FlatClause {
    /// Allowed East original lengths per suit (bit `k` set = East has `k` cards in suit `s`).
    pub suit_masks: [u16; 4],
    /// Cards required to be in East.
    pub card_east: [SuitMask; 4],
    /// Cards required to be in West.
    pub card_west: [SuitMask; 4],
}

impl FlatClause {
    pub(crate) fn unconstrained(ctx: &RootContext) -> Self {
        let mut suit_masks = [0u16; 4];
        for s in 0..4 {
            suit_masks[s] = ((1u32 << (ctx.opp_counts[s] + 1)) - 1) as u16;
        }
        Self {
            suit_masks,
            card_east: [0; 4],
            card_west: [0; 4],
        }
    }

    pub(crate) fn with_pred(&self, pred: DdSplitPred, holds: bool, ctx: &RootContext) -> Self {
        let mut next = self.clone();
        match pred {
            DdSplitPred::SuitLength { suit, east_lengths } => {
                let s = suit.index();
                let all_m = ((1u32 << (ctx.opp_counts[s] + 1)) - 1) as u16;
                let m = if holds {
                    east_lengths & all_m
                } else {
                    all_m & !east_lengths
                };
                next.suit_masks[s] &= m;
            }
            DdSplitPred::CardInEast(c) => {
                let s = c.suit_idx();
                if holds {
                    next.card_east[s] |= c.bit();
                } else {
                    next.card_west[s] |= c.bit();
                }
            }
        }
        next
    }

    /// Number of explicitly pinned cards in this clause.
    pub fn pin_count(&self) -> u32 {
        (0..4)
            .map(|s| self.card_east[s].count_ones() + self.card_west[s].count_ones())
            .sum()
    }

    /// If this clause explicitly pins exactly one card, returns `Some((card, is_east))`.
    pub fn single_pin(&self) -> Option<(Card, bool)> {
        if self.pin_count() != 1 {
            return None;
        }
        for s in 0..4 {
            if self.card_east[s] != 0 {
                return Some((Card::new(Suit::from_usize(s), self.card_east[s].trailing_zeros() as u8), true));
            }
            if self.card_west[s] != 0 {
                return Some((Card::new(Suit::from_usize(s), self.card_west[s].trailing_zeros() as u8), false));
            }
        }
        None
    }

    /// Evaluate this flat conjunction on a concrete deal `(east_orig_lens, east_rem)`.
    pub fn eval(&self, east_orig_lens: &[u8; 4], east_rem: &[SuitMask; 4]) -> bool {
        for s in 0..4 {
            if (self.suit_masks[s] & (1u16 << east_orig_lens[s])) == 0 {
                return false;
            }
            if (east_rem[s] & self.card_east[s]) != self.card_east[s] {
                return false;
            }
            if (east_rem[s] & self.card_west[s]) != 0 {
                return false;
            }
        }
        true
    }

    /// Try to merge two adjacent `FlatClause`s into a single 100%-equivalent `FlatClause`
    /// (either differing in a single opposite card pin, or differing in a single suit's length mask).
    fn try_merge(&self, other: &Self) -> Option<Self> {
        if self.card_east == other.card_east && self.card_west == other.card_west {
            let mut diff_suit = None;
            for s in 0..4 {
                if self.suit_masks[s] != other.suit_masks[s] {
                    if diff_suit.is_some() {
                        return None;
                    }
                    diff_suit = Some(s);
                }
            }
            if let Some(s) = diff_suit {
                let mut merged = self.clone();
                merged.suit_masks[s] = self.suit_masks[s] | other.suit_masks[s];
                return Some(merged);
            }
            return Some(self.clone());
        }
        if self.suit_masks == other.suit_masks {
            let mut diff_card: Option<(usize, u16)> = None;
            for s in 0..4 {
                let de = self.card_east[s] ^ other.card_east[s];
                let dw = self.card_west[s] ^ other.card_west[s];
                if de == 0 && dw == 0 {
                    continue;
                }
                // Must be the exact same single card flipped between East and West!
                if de != dw || de.count_ones() != 1 {
                    return None;
                }
                if diff_card.is_some() {
                    return None;
                }
                diff_card = Some((s, de));
            }
            if let Some((s, bit)) = diff_card {
                let mut merged = self.clone();
                merged.card_east[s] &= !bit;
                merged.card_west[s] &= !bit;
                return Some(merged);
            }
        }
        None
    }

    /// Format this flat conjunction on a single line with zero nested parentheses.
    pub fn format(&self, ctx: &RootContext) -> String {
        let mut parts = Vec::new();
        for s in 0..4 {
            let opp = ctx.opp_counts[s];
            let all_m = ((1u32 << (opp + 1)) - 1) as u16;
            let m = self.suit_masks[s] & all_m;
            if m != all_m {
                parts.push(
                    DdSplitPred::SuitLength {
                        suit: Suit::from_usize(s),
                        east_lengths: m,
                    }
                    .format(ctx, false),
                );
            }
        }
        for s in 0..4 {
            let suit = Suit::from_usize(s);
            let mut pe = self.card_east[s];
            while pe != 0 {
                let r = top_rank(pe);
                pe &= !(1u16 << r);
                parts.push(format!("{} in East", Card::new(suit, r)));
            }
            let mut pw = self.card_west[s];
            while pw != 0 {
                let r = top_rank(pw);
                pw &= !(1u16 << r);
                parts.push(format!("{} in West", Card::new(suit, r)));
            }
        }
        if parts.is_empty() {
            "always".to_string()
        } else {
            parts.join(" and ")
        }
    }
}

/// Exact fixed-point coalescing of `FlatClause`s (Quine-McCluskey style):
/// merges any pair of clauses differing in one suit's length mask or one flipped card pin.
pub fn coalesce_flat_clauses(mut clauses: Vec<FlatClause>) -> Vec<FlatClause> {
    if clauses.len() <= 1 {
        return clauses;
    }
    loop {
        let mut changed = false;
        let mut i = 0;
        while i < clauses.len() {
            let mut j = i + 1;
            let mut merged_i = false;
            while j < clauses.len() {
                if let Some(m) = clauses[i].try_merge(&clauses[j]) {
                    clauses[i] = m;
                    clauses.swap_remove(j);
                    changed = true;
                    merged_i = true;
                    break;
                }
                j += 1;
            }
            if !merged_i {
                i += 1;
            }
        }
        if !changed {
            break;
        }
    }
    clauses
}

#[derive(Clone, Debug)]
enum DdArenaNode {
    Win { weight: u128 },
    Dead { weight: u128 },
    Unknown { weight: u128 },
    Split {
        pred: DdSplitPred,
        left: usize,
        right: usize,
        weight: u128,
    },
}

/// Exact simplified binary decision tree of DD-solvable vs DD-unsolvable regions.
#[derive(Clone, Debug)]
pub struct DdDecisionTree {
    nodes: Vec<DdArenaNode>,
    root: usize,
}

impl DdDecisionTree {
    fn weights(&self, id: usize) -> (u128, u128, u128) {
        match self.nodes[id] {
            DdArenaNode::Win { weight } => (weight, 0, 0),
            DdArenaNode::Dead { weight } => (0, weight, 0),
            DdArenaNode::Unknown { weight } => (0, 0, weight),
            DdArenaNode::Split { left, right, .. } => {
                let (wl, dl, ul) = self.weights(left);
                let (wr, dr, ur) = self.weights(right);
                (wl + wr, dl + dr, ul + ur)
            }
        }
    }

    /// Bottom-up sibling merge: collapses any split where both children are pure `Win`,
    /// pure `Dead`, or pure `Unknown` into a single leaf!
    fn simplify(&mut self) {
        fn rec(nodes: &mut [DdArenaNode], id: usize) {
            if let DdArenaNode::Split { left, right, weight, .. } = nodes[id] {
                rec(nodes, left);
                rec(nodes, right);
                match (&nodes[left], &nodes[right]) {
                    (DdArenaNode::Win { .. }, DdArenaNode::Win { .. }) => {
                        nodes[id] = DdArenaNode::Win { weight };
                    }
                    (DdArenaNode::Dead { .. }, DdArenaNode::Dead { .. }) => {
                        nodes[id] = DdArenaNode::Dead { weight };
                    }
                    (DdArenaNode::Unknown { .. }, DdArenaNode::Unknown { .. }) => {
                        nodes[id] = DdArenaNode::Unknown { weight };
                    }
                    _ => {}
                }
            }
        }
        if !self.nodes.is_empty() {
            rec(&mut self.nodes, self.root);
        }
    }

    /// Count how many simplified leaf nodes remain in the tree.
    pub fn leaf_count(&self) -> usize {
        fn rec(nodes: &[DdArenaNode], id: usize) -> usize {
            match nodes[id] {
                DdArenaNode::Split { left, right, .. } => rec(nodes, left) + rec(nodes, right),
                _ => 1,
            }
        }
        if self.nodes.is_empty() { 0 } else { rec(&self.nodes, self.root) }
    }

    /// Extract a flat, coalesced list of positive winning conjunctions (DNF).
    /// Every clause is a single un-nested line like `♠ 2-3 and not (♥ 5-0) and ♥Q in East`.
    pub fn to_flat_win_clauses(&self, ctx: &RootContext, treat_unknown_as_win: bool) -> Vec<FlatClause> {
        self.collect_flat_clauses(ctx, true, treat_unknown_as_win)
    }

    /// Extract a flat, coalesced list of exception (non-winning) conjunctions.
    /// Useful when >50% of layouts make ("always makes EXCEPT: ...").
    pub fn to_flat_exception_clauses(
        &self,
        ctx: &RootContext,
        treat_unknown_as_win: bool,
    ) -> Vec<FlatClause> {
        self.collect_flat_clauses(ctx, false, treat_unknown_as_win)
    }

    fn collect_flat_clauses(
        &self,
        ctx: &RootContext,
        want_win: bool,
        unk_is_win: bool,
    ) -> Vec<FlatClause> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        fn rec(
            nodes: &[DdArenaNode],
            id: usize,
            cur: &FlatClause,
            ctx: &RootContext,
            want_win: bool,
            unk_is_win: bool,
            out: &mut Vec<FlatClause>,
        ) {
            match nodes[id] {
                DdArenaNode::Win { .. } => {
                    if want_win {
                        out.push(cur.clone());
                    }
                }
                DdArenaNode::Dead { .. } => {
                    if !want_win {
                        out.push(cur.clone());
                    }
                }
                DdArenaNode::Unknown { .. } => {
                    if unk_is_win == want_win {
                        out.push(cur.clone());
                    }
                }
                DdArenaNode::Split { pred, left, right, .. } => {
                    let l_cl = cur.with_pred(pred, true, ctx);
                    let r_cl = cur.with_pred(pred, false, ctx);
                    rec(nodes, left, &l_cl, ctx, want_win, unk_is_win, out);
                    rec(nodes, right, &r_cl, ctx, want_win, unk_is_win, out);
                }
            }
        }
        let base = FlatClause::unconstrained(ctx);
        rec(&self.nodes, self.root, &base, ctx, want_win, unk_is_win, &mut out);
        coalesce_flat_clauses(out)
    }

    /// Format a concise flat summary with zero nested parentheses: automatically picks
    /// whichever is shorter — positive clauses (`Makes when:`) or exception clauses (`Makes except:`).
    pub fn format_flat_summary(&self, ctx: &RootContext, treat_unknown_as_win: bool) -> (bool, Vec<String>) {
        let wins = self.to_flat_win_clauses(ctx, treat_unknown_as_win);
        let excs = self.to_flat_exception_clauses(ctx, treat_unknown_as_win);
        if excs.is_empty() {
            return (true, vec!["always".to_string()]);
        }
        if wins.is_empty() {
            return (true, vec!["never".to_string()]);
        }
        if excs.len() < wins.len() {
            (false, excs.iter().map(|c| c.format(ctx)).collect())
        } else {
            (true, wins.iter().map(|c| c.format(ctx)).collect())
        }
    }

    /// Extract a concise, 100%-exact `DdFormula` for all proven `Win` leaves.
    /// When `treat_unknown_as_win == false` (default), represents the exact proven DD-makeable set.
    /// Uses majority-polarity ("`base and not (exception)`") whenever `win_weight > non_win_weight`!
    pub fn to_win_formula(&self, treat_unknown_as_win: bool) -> DdFormula {
        if self.nodes.is_empty() {
            return DdFormula::False;
        }
        self.extract_formula(self.root, true, treat_unknown_as_win)
    }

    fn extract_formula(&self, id: usize, want_win: bool, unk_is_win: bool) -> DdFormula {
        match self.nodes[id] {
            DdArenaNode::Win { .. } => {
                if want_win { DdFormula::True } else { DdFormula::False }
            }
            DdArenaNode::Dead { .. } => {
                if want_win { DdFormula::False } else { DdFormula::True }
            }
            DdArenaNode::Unknown { .. } => {
                let is_win = unk_is_win;
                if is_win == want_win { DdFormula::True } else { DdFormula::False }
            }
            DdArenaNode::Split { pred, left, right, .. } => {
                let (wl, dl, ul) = self.weights(left);
                let (wr, dr, ur) = self.weights(right);
                let l_pos = if unk_is_win { wl + ul } else { wl };
                let l_neg = if unk_is_win { dl } else { dl + ul };
                let r_pos = if unk_is_win { wr + ur } else { wr };
                let r_neg = if unk_is_win { dr } else { dr + ur };

                let pos_w = if want_win { l_pos + r_pos } else { l_neg + r_neg };
                let neg_w = if want_win { l_neg + r_neg } else { l_pos + r_pos };

                if pos_w == 0 {
                    return DdFormula::False;
                }
                if neg_w == 0 {
                    return DdFormula::True;
                }

                let p_true = DdFormula::Atom { pred, negated: false };
                let p_false = DdFormula::Atom { pred, negated: true };

                // If `pos_w > neg_w`, express concisely as `not (exceptions)`!
                if pos_w > neg_w {
                    let l_exc = self.extract_formula(left, !want_win, unk_is_win);
                    let r_exc = self.extract_formula(right, !want_win, unk_is_win);
                    if l_exc == r_exc {
                        return DdFormula::make_and_not(DdFormula::True, vec![l_exc]);
                    }
                    let mut excs = Vec::new();
                    if !matches!(l_exc, DdFormula::False) {
                        excs.push(DdFormula::make_and(vec![p_true.clone(), l_exc]));
                    }
                    if !matches!(r_exc, DdFormula::False) {
                        excs.push(DdFormula::make_and(vec![p_false.clone(), r_exc]));
                    }
                    DdFormula::make_and_not(DdFormula::True, excs)
                } else {
                    let l_ok = self.extract_formula(left, want_win, unk_is_win);
                    let r_ok = self.extract_formula(right, want_win, unk_is_win);
                    if l_ok == r_ok {
                        return l_ok;
                    }
                    let mut disj = Vec::new();
                    if !matches!(l_ok, DdFormula::False) {
                        let clause = match l_ok {
                            DdFormula::AndNot { base, exceptions } => {
                                DdFormula::make_and_not(
                                    DdFormula::make_and(vec![p_true.clone(), *base]),
                                    exceptions,
                                )
                            }
                            other => DdFormula::make_and(vec![p_true.clone(), other]),
                        };
                        disj.push(clause);
                    }
                    if !matches!(r_ok, DdFormula::False) {
                        let clause = match r_ok {
                            DdFormula::AndNot { base, exceptions } => {
                                DdFormula::make_and_not(
                                    DdFormula::make_and(vec![p_false.clone(), *base]),
                                    exceptions,
                                )
                            }
                            other => DdFormula::make_and(vec![p_false.clone(), other]),
                        };
                        disj.push(clause);
                    }
                    DdFormula::make_or(disj)
                }
            }
        }
    }
}

/// Complete (or anytime partial) 100%-sound symbolic partition of `Layouts(root)` into:
/// - `dd_win_regions`: proven `∀ L ∈ R, DD(L) >= target`
/// - `dd_dead_regions`: proven `∀ L ∈ R, DD(L) < target`
/// - `unknown_regions`: remaining unclassified regions (empty when exact!)
#[derive(Clone, Debug)]
pub struct SymbolicDdPartition {
    pub total_layouts: u128,
    pub dd_win_layouts: u128,
    pub dd_dead_layouts: u128,
    pub unknown_layouts: u128,
    pub dd_win_regions: Vec<State>,
    pub dd_dead_regions: Vec<State>,
    pub unknown_regions: Vec<State>,
    /// Simplified exact decision tree of the partition (supports `.to_win_formula()`).
    pub tree: DdDecisionTree,
    pub splits: u32,
}

#[derive(Clone)]
struct DdQueueItem {
    weight: u128,
    seq: u32,
    node_id: usize,
    state: State,
}

impl Eq for DdQueueItem {}
impl PartialEq for DdQueueItem {
    fn eq(&self, other: &Self) -> bool {
        self.weight == other.weight && self.seq == other.seq
    }
}
impl Ord for DdQueueItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.weight.cmp(&other.weight).then_with(|| other.seq.cmp(&self.seq))
    }
}
impl PartialOrd for DdQueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn pin_card_side(state: &State, ctx: &RootContext, c: Card, to_east: bool) -> Option<State> {
    let s = c.suit_idx();
    let bit = c.bit();
    if (state.floating[s] & bit) == 0 {
        return None;
    }
    let mut next = *state;
    next.floating[s] &= !bit;
    if to_east {
        next.pinned_e[s] |= bit;
        let min_e = (next.played_e[s] + next.pinned_e[s].count_ones() as u8) as usize;
        if min_e > 13 {
            return None;
        }
        next.valid_shapes = next.valid_shapes.and(ctx.mask_ge[s][min_e]);
    } else {
        next.pinned_w[s] |= bit;
        let min_w = next.played_w[s] + next.pinned_w[s].count_ones() as u8;
        if min_w > ctx.opp_counts[s] {
            return None;
        }
        let max_e = (ctx.opp_counts[s] - min_w) as usize;
        next.valid_shapes = next.valid_shapes.and(ctx.mask_le[s][max_e]);
    }
    if next.valid_shapes.is_empty() {
        return None;
    }
    next.propagate_forced_pins(ctx);
    Some(next)
}

/// Returns `true` if floating card `c` is barrier-isolated (its touching run in `state.floating`
/// relative to all live cards has size 1).
fn is_isolated_floating(state: &State, c: Card) -> bool {
    let s = c.suit_idx();
    let fl = state.floating[s];
    let live = state.live_cards_in_suit(s);
    let r = c.rank();
    // Check immediate higher live card
    let above = live & !((1u16 << (r + 1)) - 1);
    if above != 0 {
        let next_up = above.trailing_zeros() as u8;
        if (fl & (1u16 << next_up)) != 0 {
            return false;
        }
    }
    // Check immediate lower live card
    let below = live & ((1u16 << r) - 1);
    if below != 0 {
        let next_dn = top_rank(below);
        if (fl & (1u16 << next_dn)) != 0 {
            return false;
        }
    }
    true
}

/// Splits `state` into `(pred, left, right)` where `left` satisfies `pred`, `right` satisfies `!pred`,
/// and `count_layouts(left) + count_layouts(right) == count_layouts(state)`.
pub(crate) fn split_dd_region(state: &State, ctx: &RootContext) -> Option<(DdSplitPred, State, State)> {
    split_dd_region_guided(state, ctx, None)
}

#[cfg(test)]
fn enumerate_concrete_layouts_exact(
    state: &State,
    ctx: &RootContext,
    cap: usize,
) -> Vec<([SuitMask; 4], [SuitMask; 4])> {
    fn gen_suit_masks(cards: &[u8], choose: usize, start: usize, cur: u16, out: &mut Vec<u16>, cap: usize) {
        if out.len() >= cap {
            return;
        }
        if choose == 0 {
            out.push(cur);
            return;
        }
        if start + choose > cards.len() {
            return;
        }
        for i in start..=(cards.len() - choose) {
            gen_suit_masks(cards, choose - 1, i + 1, cur | (1u16 << cards[i]), out, cap);
            if out.len() >= cap {
                return;
            }
        }
    }

    let mut fl_ranks: [Vec<u8>; 4] = Default::default();
    for s in 0..4 {
        let mut fl = state.floating[s];
        while fl != 0 {
            let r = fl.trailing_zeros() as u8;
            fl &= fl - 1;
            fl_ranks[s].push(r);
        }
    }

    let mut out = Vec::new();
    for s_idx in state.valid_shapes.iter_ones() {
        let sh = ctx.shapes[s_idx];
        let mut need = [0usize; 4];
        let mut feasible = true;
        for s in 0..4 {
            let have_e = state.played_e[s] + state.pinned_e[s].count_ones() as u8;
            if sh[s] < have_e {
                feasible = false;
                break;
            }
            let n = (sh[s] - have_e) as usize;
            if n > fl_ranks[s].len() {
                feasible = false;
                break;
            }
            need[s] = n;
        }
        if !feasible {
            continue;
        }
        let mut suit_choices: [Vec<u16>; 4] = Default::default();
        for s in 0..4 {
            gen_suit_masks(&fl_ranks[s], need[s], 0, 0, &mut suit_choices[s], cap);
        }
        for &m0 in &suit_choices[0] {
            for &m1 in &suit_choices[1] {
                for &m2 in &suit_choices[2] {
                    for &m3 in &suit_choices[3] {
                        let e_add = [m0, m1, m2, m3];
                        let mut east = state.pinned_e;
                        let mut west = state.pinned_w;
                        for s in 0..4 {
                            east[s] |= e_add[s];
                            west[s] |= state.floating[s] & !e_add[s];
                        }
                        out.push((east, west));
                        if out.len() >= cap {
                            return out;
                        }
                    }
                }
            }
        }
    }
    out
}

/// Counterexample-guided symbolic DD region splitter.
/// When `sep_pair = Some((w_win_east, w_dead_east))` is provided, prefers a predicate that
/// strictly separates the winning witness from the losing witness, and never prefers a low
/// isolated spot card (`rank < 8`) over a touching honor (`rank >= 8`).
pub(crate) fn split_dd_region_guided(
    state: &State,
    ctx: &RootContext,
    sep_pair: Option<(&[SuitMask; 4], &[SuitMask; 4])>,
) -> Option<(DdSplitPred, State, State)> {
    let shape_ids: Vec<usize> = state.valid_shapes.iter_ones().collect();
    let n_shapes = shape_ids.len();

    // Helper: try splitting `state` by a clean `SuitLength` predicate on `suit` (`s`).
    let try_split_suit_len = |s: usize| -> Option<(DdSplitPred, State, State)> {
        let mut group_w = [0u128; 14];
        let mut group_sh = [ShapeSet::EMPTY; 14];
        let mut active_groups = Vec::new();
        for &idx in &shape_ids {
            let len = ctx.shapes[idx][s] as usize;
            let mut one = *state;
            one.valid_shapes = ShapeSet::EMPTY;
            one.valid_shapes.set(idx);
            let w = count_layouts(&one, ctx);
            if w > 0 {
                if group_w[len] == 0 {
                    active_groups.push(len);
                }
                group_w[len] += w;
                group_sh[len].set(idx);
            }
        }
        if active_groups.len() < 2 {
            return None;
        }
        let opp_s = ctx.opp_counts[s] as usize;
        // Separate balanced splits (min(e, w) >= 2) from unbalanced (<= 1) first!
        let mut bal_mask = 0u16;
        let mut bal = ShapeSet::EMPTY;
        let mut unbal = ShapeSet::EMPTY;
        for &len in &active_groups {
            if len.min(opp_s - len) >= 2 {
                bal_mask |= 1u16 << len;
                bal = bal.or(group_sh[len]);
            } else {
                unbal = unbal.or(group_sh[len]);
            }
        }
        let (mask_a, s_a, s_b) = if !bal.is_empty() && !unbal.is_empty() {
            (bal_mask, bal, unbal)
        } else {
            active_groups.sort_unstable_by(|&a, &b| group_w[b].cmp(&group_w[a]));
            let mut m_a = 0u16;
            let mut a_set = ShapeSet::EMPTY;
            let mut b_set = ShapeSet::EMPTY;
            let mut wa = 0u128;
            let mut wb = 0u128;
            for &len in &active_groups {
                if wa <= wb {
                    m_a |= 1u16 << len;
                    a_set = a_set.or(group_sh[len]);
                    wa += group_w[len];
                } else {
                    b_set = b_set.or(group_sh[len]);
                    wb += group_w[len];
                }
            }
            (m_a, a_set, b_set)
        };
        let mut left = *state;
        left.valid_shapes = s_a;
        left.propagate_forced_pins(ctx);
        let mut right = *state;
        right.valid_shapes = s_b;
        right.propagate_forced_pins(ctx);
        if count_layouts(&left, ctx) > 0 && count_layouts(&right, ctx) > 0 {
            Some((
                DdSplitPred::SuitLength {
                    suit: Suit::from_usize(s),
                    east_lengths: mask_a,
                },
                left,
                right,
            ))
        } else {
            None
        }
    };

    // 0. Counterexample-guided split when both a DD-win witness and DD-dead witness are known!
    if let Some((w_win_e, w_dead_e)) = sep_pair {
        // 0a. If `n_shapes <= 24`, prefer the highest-rank isolated floating honor (`rank >= 8`)
        //     that differs between `w_win_e` and `w_dead_e`.
        if n_shapes <= 24 {
            let mut best_sep_iso: Option<Card> = None;
            for s in 0..4 {
                let mut diff = (w_win_e[s] ^ w_dead_e[s]) & state.floating[s];
                while diff != 0 {
                    let r = top_rank(diff);
                    diff &= !(1u16 << r);
                    if r >= 8 {
                        let c = Card::new(Suit::from_usize(s), r);
                        if is_isolated_floating(state, c)
                            && best_sep_iso.map_or(true, |b| r > b.rank())
                        {
                            best_sep_iso = Some(c);
                        }
                    }
                }
            }
            if let Some(c) = best_sep_iso {
                if let (Some(e), Some(w)) = (
                    pin_card_side(state, ctx, c, true),
                    pin_card_side(state, ctx, c, false),
                ) {
                    if count_layouts(&e, ctx) > 0 && count_layouts(&w, ctx) > 0 {
                        return Some((DdSplitPred::CardInEast(c), e, w));
                    }
                }
            }
        }
        // 0b. If `n_shapes > 1` and the two witnesses differ in East's length in some suit,
        //     split on that suit (preferring trump, then most balanced split separating them).
        if n_shapes > 1 {
            let mut best_sep_suit: Option<(bool, u128, DdSplitPred, State, State)> = None;
            for s in 0..4 {
                let lw = w_win_e[s].count_ones();
                let ld = w_dead_e[s].count_ones();
                if lw != ld {
                    if let Some((pred, left, right)) = try_split_suit_len(s) {
                        let is_tr = ctx.trump.map_or(false, |t| t.index() == s);
                        let min_side = count_layouts(&left, ctx).min(count_layouts(&right, ctx));
                        if best_sep_suit
                            .as_ref()
                            .map_or(true, |b| (is_tr, min_side) > (b.0, b.1))
                        {
                            best_sep_suit = Some((is_tr, min_side, pred, left, right));
                        }
                    }
                }
            }
            if let Some((_, _, pred, left, right)) = best_sep_suit {
                return Some((pred, left, right));
            }
        }
        // 0c. Otherwise split on the highest-scoring floating card differing between `w_win_e`
        //     and `w_dead_e` by `(rank >= 8, is_isolated, rank)`.
        let mut best_sep_card: Option<((bool, bool, u8), Card)> = None;
        for s in 0..4 {
            let mut diff = (w_win_e[s] ^ w_dead_e[s]) & state.floating[s];
            while diff != 0 {
                let r = top_rank(diff);
                diff &= !(1u16 << r);
                let c = Card::new(Suit::from_usize(s), r);
                let score = (r >= 8, is_isolated_floating(state, c), r);
                if best_sep_card.map_or(true, |b| score > b.0) {
                    best_sep_card = Some((score, c));
                }
            }
        }
        if let Some((_, c)) = best_sep_card {
            if let (Some(e), Some(w)) = (
                pin_card_side(state, ctx, c, true),
                pin_card_side(state, ctx, c, false),
            ) {
                if count_layouts(&e, ctx) > 0 && count_layouts(&w, ctx) > 0 {
                    return Some((DdSplitPred::CardInEast(c), e, w));
                }
            }
        }
    }

    // 1. If `state` spans multiple trump-split counts, split by trump count first!
    if n_shapes > 1 {
        if let Some(tr) = ctx.trump {
            if let Some(res) = try_split_suit_len(tr.index()) {
                return Some(res);
            }
        }
    }

    // 2. Score all floating cards by `(rank >= 8, is_isolated_floating, rank)` so we NEVER
    //    prefer a low isolated spot card (`rank < 8`) over a touching honor (`rank >= 8`)!
    let mut best_iso_honor: Option<Card> = None;
    let mut best_scored_card: Option<((bool, bool, u8), Card)> = None;
    for s in 0..4 {
        let mut fl = state.floating[s];
        while fl != 0 {
            let r = top_rank(fl);
            fl &= !(1u16 << r);
            let c = Card::new(Suit::from_usize(s), r);
            let iso = is_isolated_floating(state, c);
            let score = (r >= 8, iso, r);
            if best_scored_card.map_or(true, |b| score > b.0) {
                best_scored_card = Some((score, c));
            }
            if iso && r >= 8 && best_iso_honor.map_or(true, |b| r > b.rank()) {
                best_iso_honor = Some(c);
            }
        }
    }

    if n_shapes <= 24 {
        if let Some(c) = best_iso_honor {
            if let (Some(e), Some(w)) = (
                pin_card_side(state, ctx, c, true),
                pin_card_side(state, ctx, c, false),
            ) {
                if count_layouts(&e, ctx) > 0 && count_layouts(&w, ctx) > 0 {
                    return Some((DdSplitPred::CardInEast(c), e, w));
                }
            }
        }
    }

    // 3. If `n_shapes > 1`, split on the suit with the most balanced named `SuitLength` split!
    if n_shapes > 1 {
        let mut best_suit_split: Option<(u128, DdSplitPred, State, State)> = None;
        for s in 0..4 {
            if let Some((pred, left, right)) = try_split_suit_len(s) {
                let min_side = count_layouts(&left, ctx).min(count_layouts(&right, ctx));
                if best_suit_split.as_ref().map_or(true, |b| min_side > b.0) {
                    best_suit_split = Some((min_side, pred, left, right));
                }
            }
        }
        if let Some((_, pred, left, right)) = best_suit_split {
            return Some((pred, left, right));
        }
    }

    // 4. Fallback: split on highest-scoring floating card `(rank >= 8, is_isolated, rank)`.
    if let Some((_, cand)) = best_scored_card {
        if let (Some(e), Some(w)) = (
            pin_card_side(state, ctx, cand, true),
            pin_card_side(state, ctx, cand, false),
        ) {
            if count_layouts(&e, ctx) > 0 && count_layouts(&w, ctx) > 0 {
                return Some((DdSplitPred::CardInEast(cand), e, w));
            }
        }
    }
    for s in 0..4 {
        let mut fl = state.floating[s];
        while fl != 0 {
            let r = top_rank(fl);
            fl &= !(1u16 << r);
            let c = Card::new(Suit::from_usize(s), r);
            if let (Some(e), Some(w)) = (
                pin_card_side(state, ctx, c, true),
                pin_card_side(state, ctx, c, false),
            ) {
                if count_layouts(&e, ctx) > 0 && count_layouts(&w, ctx) > 0 {
                    return Some((DdSplitPred::CardInEast(c), e, w));
                }
            }
        }
    }

    None
}

/// Anytime 100%-sound symbolic partition of `Layouts(root)` into DD-solvable (`DD >= target`)
/// and DD-unsolvable (`DD < target`) regions, along with a simplified exact `DdDecisionTree`.
pub fn solve_symbolic_dd_partition(
    root: &State,
    ctx: &RootContext,
    target: u8,
    config: &SymbolicDdConfig,
) -> SymbolicDdPartition {
    let total_layouts = count_layouts(root, ctx);
    let mut part = SymbolicDdPartition {
        total_layouts,
        dd_win_layouts: 0,
        dd_dead_layouts: 0,
        unknown_layouts: 0,
        dd_win_regions: Vec::new(),
        dd_dead_regions: Vec::new(),
        unknown_regions: Vec::new(),
        tree: DdDecisionTree {
            nodes: Vec::new(),
            root: 0,
        },
        splits: 0,
    };
    if total_layouts == 0 {
        return part;
    }

    #[cfg(not(target_arch = "wasm32"))]
    let deadline = config.time_budget.map(|d| Instant::now() + d);
    #[cfg(not(target_arch = "wasm32"))]
    let expired = || deadline.is_some_and(|d| Instant::now() >= d);
    #[cfg(target_arch = "wasm32")]
    let expired = || false;

    let mut solver = Solver::new(SolveConfig {
        tt_mb: config.tt_mb,
        max_nodes: Some(config.win_node_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: false,
    });
    let mut dd_solver = DdSolver::new(config.tt_mb.clamp(4, 16));

    part.tree.nodes.push(DdArenaNode::Unknown { weight: total_layouts });
    let mut heap: BinaryHeap<DdQueueItem> = BinaryHeap::new();
    let mut seq = 0u32;
    heap.push(DdQueueItem {
        weight: total_layouts,
        seq,
        node_id: 0,
        state: *root,
    });
    seq += 1;

    while let Some(item) = heap.pop() {
        let st = item.state;
        let w = item.weight;
        let node_id = item.node_id;

        // Concrete leaf: classify immediately with unlimited exact `DdSolver` (100% exact, never aborts)!
        if st.floating == [0; 4] {
            let dd = DdState::from_concrete(&st, ctx, st.pinned_e, st.pinned_w);
            dd_solver.reset_search_limits(None);
            let (ok, _, _) = dd_solver.can_make_full(&dd, target);
            if ok {
                part.dd_win_layouts += w;
                part.dd_win_regions.push(st);
                part.tree.nodes[node_id] = DdArenaNode::Win { weight: w };
            } else {
                part.dd_dead_layouts += w;
                part.dd_dead_regions.push(st);
                part.tree.nodes[node_id] = DdArenaNode::Dead { weight: w };
            }
            continue;
        }

        if expired() || part.splits >= config.max_splits {
            part.unknown_layouts += w;
            part.unknown_regions.push(st);
            part.tree.nodes[node_id] = DdArenaNode::Unknown { weight: w };
            continue;
        }

        // 1. Try certifying ALL of `st` as DD-winnable via `Solver::can_make`!
        let n_sh = st.valid_shapes.0.iter().map(|w| w.count_ones()).sum::<u32>();
        let eff_win_budget = if n_sh > 32 {
            (config.win_node_budget / 5).max(20_000)
        } else if n_sh > 8 {
            (config.win_node_budget / 2).max(50_000)
        } else {
            config.win_node_budget
        };
        solver.reset_search_limits(Some(eff_win_budget));
        let (ok, _) = solver.can_make(&st, ctx, target);
        if !solver.aborted() && ok {
            part.dd_win_layouts += w;
            part.dd_win_regions.push(st);
            part.tree.nodes[node_id] = DdArenaNode::Win { weight: w };
            continue;
        }

        // 2. Fast concrete witness check: if a concrete layout `L ∈ st` is DD-winnable,
        //    `st` CANNOT be DD-dead, so skip `can_ever_make_fast` and split immediately!
        let mut witness_dead = false;
        if let Some((ew, ww)) = st.extract_witness_layout(ctx) {
            let dd = DdState::from_concrete(&st, ctx, ew, ww);
            dd_solver.reset_search_limits(Some(100_000));
            let (w_ok, _, _) = dd_solver.can_make_full(&dd, target);
            if !dd_solver.aborted() && !w_ok {
                witness_dead = true;
            }
        }

        // 3. Only if witness was DD-dead, try certifying ALL of `st` as DD-dead!
        if witness_dead {
            let (ever_ok, ever_ab) =
                can_ever_make_fast(&st, ctx, target, config.dead_node_budget, &mut dd_solver);
            if !ever_ab && !ever_ok {
                part.dd_dead_layouts += w;
                part.dd_dead_regions.push(st);
                part.tree.nodes[node_id] = DdArenaNode::Dead { weight: w };
                continue;
            }
        }

        // 4. Split `st` into two disjoint children with a named bridge predicate!
        if let Some((pred, left, right)) = split_dd_region(&st, ctx) {
            part.splits += 1;
            let wl = count_layouts(&left, ctx);
            let wr = count_layouts(&right, ctx);
            debug_assert_eq!(wl + wr, w);
            let left_id = part.tree.nodes.len();
            part.tree.nodes.push(DdArenaNode::Unknown { weight: wl });
            let right_id = part.tree.nodes.len();
            part.tree.nodes.push(DdArenaNode::Unknown { weight: wr });
            part.tree.nodes[node_id] = DdArenaNode::Split {
                pred,
                left: left_id,
                right: right_id,
                weight: w,
            };
            heap.push(DdQueueItem {
                weight: wl,
                seq,
                node_id: left_id,
                state: left,
            });
            seq += 1;
            heap.push(DdQueueItem {
                weight: wr,
                seq,
                node_id: right_id,
                state: right,
            });
            seq += 1;
        } else {
            part.unknown_layouts += w;
            part.unknown_regions.push(st);
            part.tree.nodes[node_id] = DdArenaNode::Unknown { weight: w };
        }
    }

    part.tree.simplify();
    part
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{parse_hand, DealProblem};

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn gen_range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
    }

    fn card(s: &str) -> Card {
        Card::parse(s).unwrap_or_else(|| panic!("invalid card '{}'", s))
    }

    fn hand(s: &str) -> [SuitMask; 4] {
        parse_hand(s).unwrap_or_else(|e| panic!("invalid hand '{}': {}", s, e))
    }

    fn enumerate_valid_layouts(state: &State, ctx: &RootContext) -> Vec<([SuitMask; 4], [SuitMask; 4])> {
        let mut floating_cards = Vec::new();
        for s in 0..4 {
            for r in 0..13u8 {
                if (state.floating[s] & (1u16 << r)) != 0 {
                    floating_cards.push(Card::new(Suit::from_usize(s), r));
                }
            }
        }
        let n = floating_cards.len();
        let mut out = Vec::new();
        for mask in 0usize..(1usize << n) {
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
            let shape_ok = ctx
                .shapes
                .iter()
                .enumerate()
                .any(|(idx, &sh)| sh == orig_shape && state.valid_shapes.contains(idx));
            if !shape_ok {
                continue;
            }
            out.push((east, west));
        }
        out
    }

    fn verify_layout_satisfies_constraints(
        state: &State,
        ctx: &RootContext,
        east: &[SuitMask; 4],
        west: &[SuitMask; 4],
    ) {
        for s in 0..4 {
            assert_eq!(east[s] & west[s], 0, "east and west overlap in suit {}", s);
            assert_eq!(
                east[s] | west[s],
                state.pinned_e[s] | state.pinned_w[s] | state.floating[s],
                "east | west must match remaining opp cards in suit {}",
                s
            );
            assert_eq!(
                east[s] & state.pinned_e[s],
                state.pinned_e[s],
                "east must contain pinned_e in suit {}",
                s
            );
            assert_eq!(
                west[s] & state.pinned_w[s],
                state.pinned_w[s],
                "west must contain pinned_w in suit {}",
                s
            );
        }
        let orig_shape = [
            state.played_e[0] + east[0].count_ones() as u8,
            state.played_e[1] + east[1].count_ones() as u8,
            state.played_e[2] + east[2].count_ones() as u8,
            state.played_e[3] + east[3].count_ones() as u8,
        ];
        let shape_ok = ctx
            .shapes
            .iter()
            .enumerate()
            .any(|(idx, &sh)| sh == orig_shape && state.valid_shapes.contains(idx));
        assert!(shape_ok, "counterexample shape {:?} not in valid_shapes", orig_shape);
    }

    fn exact_dd_on_concrete(
        state: &State,
        ctx: &RootContext,
        east: [SuitMask; 4],
        west: [SuitMask; 4],
        mv: Card,
    ) -> u8 {
        let concrete = pin_concrete_layout(state, ctx, east, west);
        let next = concrete.apply_move(ctx, mv).expect("legal move on concrete");
        let mut solver = Solver::new(SolveConfig {
            tt_mb: 1,
            max_nodes: None,
            use_quick_tricks: true,
            use_dd_upper_bound: false,
        });
        let res = solver.solve(&next, ctx);
        assert!(!res.aborted);
        res.sure_tricks
    }

    #[test]
    fn test_brute_force_verification_50_random_deals() {
        let mut rng = Rng(0xD0A1_B00B_1234_5678);
        let mut verified_deals = 0usize;
        let cfg = DominanceConfig {
            max_splits: 256,
            max_nodes_per_check: Some(500_000),
            tt_mb: 2,
        };

        for trial in 0..300 {
            if verified_deals >= 50 {
                break;
            }
            let cards_per_hand = 3 + (trial % 2); // 3-card and 4-card deals
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }

            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            let mut opp_list = Vec::with_capacity(2 * cards_per_hand);

            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
                opp_list.push(Card(id));
            }

            let mut pinned_east = [0u16; 4];
            let mut pinned_west = [0u16; 4];
            let mut ref_east = [0u16; 4];
            for (i, &c) in opp_list.iter().enumerate() {
                if i < cards_per_hand {
                    ref_east[c.suit_idx()] |= c.bit();
                    if rng.gen_range(5) == 0 {
                        pinned_east[c.suit_idx()] |= c.bit();
                    }
                } else if rng.gen_range(5) == 0 {
                    pinned_west[c.suit_idx()] |= c.bit();
                }
            }

            let ref_shape = [
                ref_east[0].count_ones() as u8,
                ref_east[1].count_ones() as u8,
                ref_east[2].count_ones() as u8,
                ref_east[3].count_ones() as u8,
            ];
            let allowed_east_shapes = if trial % 4 == 0 {
                let mut shapes = vec![ref_shape];
                for s0 in 0..=cards_per_hand as u8 {
                    for s1 in 0..=(cards_per_hand as u8 - s0) {
                        for s2 in 0..=(cards_per_hand as u8 - s0 - s1) {
                            let s3 = cards_per_hand as u8 - s0 - s1 - s2;
                            if rng.gen_range(3) == 0 {
                                let sh = [s0, s1, s2, s3];
                                if !shapes.contains(&sh) {
                                    shapes.push(sh);
                                }
                            }
                        }
                    }
                }
                Some(shapes)
            } else {
                None
            };

            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 {
                    Some(Suit::Spades)
                } else {
                    None
                },
                lead: if trial % 2 == 0 {
                    Player::South
                } else {
                    Player::North
                },
                pinned_east,
                pinned_west,
                allowed_east_shapes,
            };

            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };

            let mut moves = Vec::new();
            state.legal_moves_equiv(&ctx, &mut moves);
            if moves.len() < 2 {
                continue;
            }
            let play_a = moves[0];
            let play_b = moves[1];

            let layouts = enumerate_valid_layouts(&state, &ctx);
            if layouts.is_empty() {
                continue;
            }

            // Compute exact DD for both plays across all concrete layouts.
            let mut dd_pairs = Vec::with_capacity(layouts.len());
            let mut max_dd = 0u8;
            for &(e, w) in &layouts {
                let da = exact_dd_on_concrete(&state, &ctx, e, w, play_a);
                let db = exact_dd_on_concrete(&state, &ctx, e, w, play_b);
                max_dd = max_dd.max(da).max(db);
                dd_pairs.push((e, w, da, db));
            }

            // Verify `can_ever_make` soundness on `sa` and `sb` for all targets.
            let sa = state.apply_move(&ctx, play_a).unwrap();
            let sb = state.apply_move(&ctx, play_b).unwrap();
            for t in 1..=(cards_per_hand as u8) {
                let any_a = dd_pairs.iter().any(|&(_, _, da, _)| da >= t);
                let any_b = dd_pairs.iter().any(|&(_, _, _, db)| db >= t);
                if any_a {
                    assert!(
                        can_ever_make(&sa, &ctx, t, 500_000),
                        "can_ever_make falsely returned false on sa (trial {}, t={})",
                        trial,
                        t
                    );
                }
                if any_b {
                    assert!(
                        can_ever_make(&sb, &ctx, t, 500_000),
                        "can_ever_make falsely returned false on sb (trial {}, t={})",
                        trial,
                        t
                    );
                }
            }

            // Test dominance for a meaningful target (1..=max_dd).
            let target = if max_dd >= 2 { max_dd } else { 1 };
            let brute_has_ce = dd_pairs
                .iter()
                .any(|&(_, _, da, db)| db >= target && da < target);

            let res = check_dd_dominance(&state, &ctx, play_a, play_b, target, &cfg);
            match res {
                DominanceResult::Dominated { .. } => {
                    assert!(
                        !brute_has_ce,
                        "trial {}: check_dd_dominance claimed Dominated but brute force found counterexample!",
                        trial
                    );
                }
                DominanceResult::Counterexample {
                    east,
                    west,
                    dd_a,
                    dd_b,
                    ..
                } => {
                    assert!(
                        brute_has_ce,
                        "trial {}: check_dd_dominance returned Counterexample but brute force found none!",
                        trial
                    );
                    verify_layout_satisfies_constraints(&state, &ctx, &east, &west);
                    assert!(dd_b >= target && dd_a < target);
                    assert_eq!(exact_dd_on_concrete(&state, &ctx, east, west, play_a), dd_a);
                    assert_eq!(exact_dd_on_concrete(&state, &ctx, east, west, play_b), dd_b);
                }
                DominanceResult::Aborted { .. } => {
                    panic!("trial {}: unexpected Aborted on small deal", trial);
                }
            }

            verified_deals += 1;
        }

        assert_eq!(verified_deals, 50);
    }

    #[test]
    fn test_kelsey_safety_play_strict_dominance_and_counterexample() {
        // Kelsey Deal 1: AK9x opposite QTxxx (6-card Spades, South on lead, target = 6).
        // Leading low spade (♠2) to North's ♠A strictly dominates careless ♠Q,
        // with exact 4-0 split counterexample (East holds ♠J874) where ♠2 makes 6 and ♠Q makes 5.
        let problem = DealProblem {
            north: hand("AK95.32.."),
            south: hand("QT632.A.."),
            opp_cards: hand("J874.KQJT9876.."),
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let cfg = DominanceConfig::default();

        let report = compare_two_plays(&state, &ctx, card("S2"), card("SQ"), 6, &cfg);
        assert_eq!(report.sure_a, 6);
        assert_eq!(report.sure_b, 5);
        assert!(matches!(report.a_dom_b, DominanceResult::Dominated { .. }));

        match report.comparison {
            Some(PlayComparison::AStrictlyDominatesB {
                witness_a_beats_b: Some((east, west, dd_a, dd_b)),
            }) => {
                verify_layout_satisfies_constraints(&state, &ctx, &east, &west);
                assert_eq!(dd_a, 6);
                assert_eq!(dd_b, 5);
                // East must hold all 4 missing spades (J874)!
                assert_eq!(east[Suit::Spades.index()], hand("J874...")[0]);
                assert_eq!(west[Suit::Spades.index()], 0);
            }
            other => panic!("expected AStrictlyDominatesB with 4-0 witness, got {:?}", other),
        }
    }

    #[test]
    fn test_elimination_and_throw_in_strict_dominance() {
        // Classic Elimination & Throw-In (6-card Spades, target = 5):
        // Stripping Clubs (♣K) strictly dominates premature throw-in (♥K).
        let problem = DealProblem {
            north: hand("5.2.AQ.A3"),
            south: hand("A.K.32.K2"),
            opp_cards: hand(".AQT9876.KJ9.QJ"),
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: hand(".A.."),
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let cfg = DominanceConfig::default();

        let report = compare_two_plays(&state, &ctx, card("CK"), card("HK"), 5, &cfg);
        assert_eq!(report.sure_a, 5);
        assert_eq!(report.sure_b, 4);

        match report.comparison {
            Some(PlayComparison::AStrictlyDominatesB {
                witness_a_beats_b: Some((east, west, dd_a, dd_b)),
            }) => {
                verify_layout_satisfies_constraints(&state, &ctx, &east, &west);
                assert_eq!(dd_a, 5);
                assert_eq!(dd_b, 4);
                assert_eq!(exact_dd_on_concrete(&state, &ctx, east, west, card("CK")), 5);
                assert_eq!(exact_dd_on_concrete(&state, &ctx, east, west, card("HK")), 4);
            }
            other => panic!("expected AStrictlyDominatesB with witness, got {:?}", other),
        }
    }

    #[test]
    fn test_incomparable_two_way_finesse_both_witnesses() {
        // 4-card NT endgame, South on lead, target = 3:
        // N: ♠AQ ♥AQ   S: ♠2 ♥2 ♦32   Opp: ♠K4 ♥K4 ♦AKQJ
        // NS has 2 top Aces (♠A, ♥A) and South has only one lead to choose between the
        // Spade finesse (♠2) and the Heart finesse (♥2) for the 3rd trick:
        // - When West holds ♠K4 and East holds ♥K4: ♠2 makes 3 tricks, ♥2 makes 2.
        // - When West holds ♥K4 and East holds ♠K4: ♥2 makes 3 tricks, ♠2 makes 2.
        // Therefore ♠2 and ♥2 are strictly Incomparable with BOTH constructed witnesses!
        let problem = DealProblem {
            north: hand("AQ.AQ.."),
            south: hand("2.2.32."),
            opp_cards: hand("K4.K4.AKQJ."),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let cfg = DominanceConfig::default();

        let report = compare_two_plays(&state, &ctx, card("S2"), card("H2"), 3, &cfg);
        match report.comparison {
            Some(PlayComparison::Incomparable {
                a_beats_b: (ea, wa, da1, db1),
                b_beats_a: (eb, wb, da2, db2),
            }) => {
                verify_layout_satisfies_constraints(&state, &ctx, &ea, &wa);
                verify_layout_satisfies_constraints(&state, &ctx, &eb, &wb);
                assert!(da1 >= 3 && db1 < 3, "a_beats_b invalid: da={}, db={}", da1, db1);
                assert!(db2 >= 3 && da2 < 3, "b_beats_a invalid: da={}, db={}", da2, db2);
                assert_eq!(exact_dd_on_concrete(&state, &ctx, ea, wa, card("S2")), da1);
                assert_eq!(exact_dd_on_concrete(&state, &ctx, ea, wa, card("H2")), db1);
                assert_eq!(exact_dd_on_concrete(&state, &ctx, eb, wb, card("S2")), da2);
                assert_eq!(exact_dd_on_concrete(&state, &ctx, eb, wb, card("H2")), db2);
            }
            other => panic!("expected Incomparable with both witnesses, got {:?}", other),
        }
    }

    #[test]
    fn test_solve_symbolic_dd_partition_exact_on_40_random_deals() {
        let mut rng = Rng(0x5555_AAAA_1234_9876);
        let mut dd_solver = DdSolver::new(2);
        let mut exact_count = 0usize;

        for deal_idx in 0..40 {
            let n_cards = if deal_idx < 25 { 3 } else { 4 };
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }
            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..n_cards] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[n_cards..2 * n_cards] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * n_cards..4 * n_cards] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }
            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if deal_idx % 2 == 0 { Some(Suit::Spades) } else { None },
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let (ctx, state) = RootContext::build(&problem).unwrap();
            let target = if n_cards == 3 { 2 } else { 3 };

            // Ground truth via exact enumeration of weighted equivalence classes!
            let worlds = crate::exact_sd::enumerate_weighted_worlds(&state, &ctx);
            let mut true_dd_win = 0u128;
            let mut true_dd_dead = 0u128;
            for w in &worlds {
                let dd = DdState::from_concrete(&state, &ctx, w.east, w.west);
                dd_solver.reset_search_limits(None);
                let (ok, _, _) = dd_solver.can_make_full(&dd, target);
                if ok {
                    true_dd_win += w.weight;
                } else {
                    true_dd_dead += w.weight;
                }
            }

            let part = solve_symbolic_dd_partition(
                &state,
                &ctx,
                target,
                &SymbolicDdConfig {
                    max_splits: 2_048,
                    win_node_budget: 200_000,
                    dead_node_budget: 200_000,
                    time_budget: None,
                    tt_mb: 2,
                },
            );
            assert_eq!(
                part.dd_win_layouts + part.dd_dead_layouts + part.unknown_layouts,
                part.total_layouts
            );
            assert!(
                part.dd_win_layouts <= true_dd_win,
                "deal {}: dd_win {} > true {}",
                deal_idx,
                part.dd_win_layouts,
                true_dd_win
            );
            assert!(
                part.dd_dead_layouts <= true_dd_dead,
                "deal {}: dd_dead {} > true {}",
                deal_idx,
                part.dd_dead_layouts,
                true_dd_dead
            );
            if part.unknown_layouts == 0 {
                assert_eq!(part.dd_win_layouts, true_dd_win);
                assert_eq!(part.dd_dead_layouts, true_dd_dead);
                // Exhaustively verify that the simplified `DdFormula` AND the coalesced `FlatClause`s
                // match exact `DD >= target` on EVERY SINGLE concrete layout in `worlds`!
                let formula = part.tree.to_win_formula(false);
                let flat_wins = part.tree.to_flat_win_clauses(&ctx, false);
                let flat_excs = part.tree.to_flat_exception_clauses(&ctx, false);
                for w in &worlds {
                    let east_lens = [
                        w.east[0].count_ones() as u8,
                        w.east[1].count_ones() as u8,
                        w.east[2].count_ones() as u8,
                        w.east[3].count_ones() as u8,
                    ];
                    let dd = DdState::from_concrete(&state, &ctx, w.east, w.west);
                    dd_solver.reset_search_limits(None);
                    let (true_ok, _, _) = dd_solver.can_make_full(&dd, target);
                    assert_eq!(
                        formula.eval(&east_lens, &w.east),
                        true_ok,
                        "deal {}: formula '{}' disagreed with exact DD on E={:?}",
                        deal_idx,
                        formula.format(&ctx),
                        w.east
                    );
                    let flat_win_ok = flat_wins.iter().any(|c| c.eval(&east_lens, &w.east));
                    let flat_exc_ok = !flat_excs.iter().any(|c| c.eval(&east_lens, &w.east));
                    assert_eq!(flat_win_ok, true_ok, "deal {}: flat_wins disagreed", deal_idx);
                    assert_eq!(flat_exc_ok, true_ok, "deal {}: flat_excs disagreed", deal_idx);
                }
                exact_count += 1;
            }
        }
        assert_eq!(exact_count, 40, "all 40 small deals should partition exactly");
    }

    /// Regression test (Bug #6): On a single-shape region (`n_shapes == 1`), `split_dd_region`
    /// previously preferred ANY barrier-isolated low spot card (`rank < 8`) over touching honors
    /// (`rank >= 8`). It must split on an honor (`rank >= 8`) first.
    #[test]
    fn test_regression_split_dd_region_prefers_honors_over_isolated_spot_on_single_shape() {
        // 4-card NT, single shape [2, 1, 1, 0]:
        // Spades: N=A2, S=34, Opp=KQ (touching honors, rank >= 8)
        // Hearts: N=5,  S=6,  Opp=87 (spots)
        // Diamonds: N=A, S=K, Opp=53 (isolated spot ♦5 separated by ♦4? Make ♦4 isolated between N=♦5 and S=♦3)
        let prob = DealProblem {
            north: hand("A2.A.5."),
            south: hand("34.K.3."),
            opp_cards: hand("KQ.76.42.98"),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[1, 1, 1, 1]]),
        };
        let (ctx, state) = RootContext::build(&prob).unwrap();
        assert_eq!(state.valid_shapes.iter_ones().count(), 1);
        let (pred, left, right) = split_dd_region(&state, &ctx).expect("should split");
        assert!(count_layouts(&left, &ctx) > 0 && count_layouts(&right, &ctx) > 0);
        match pred {
            DdSplitPred::CardInEast(c) => {
                assert!(
                    c.rank() >= 8,
                    "expected honor split (rank >= 8), got spot card {:?}",
                    c
                );
            }
            other => panic!("expected CardInEast honor split on single shape, got {:?}", other),
        }
    }

    /// Regression test (Bug #3): Covering-Set defender search must respect `partner_can_compare`
    /// on touching floating runs when `trick_len <= 1` (never falsely certifying a DD-makeable
    /// region as DD-dead by collapsing `{top, bottom}` of a floating run).
    #[test]
    fn test_regression_covering_set_partner_can_compare_soundness() {
        // 4-card NT where NS leads a low spade and EW holds a 3-card touching floating run `♠QJT`.
        // Depending on whether 2nd hand plays high or low from `♠QJT`, partner can overtake or duck.
        let prob = DealProblem {
            north: hand("A2.A2.."),
            south: hand("K3.K3.."),
            opp_cards: hand("QJT4.QJT4.."),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[2, 2, 0, 0]]),
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        // Play South's ♠3 so `trick_len == 1` and West (defender) is on play with `partner_can_compare == true`.
        let mid = root.apply_move(&ctx, Card::parse("S3").unwrap()).unwrap();
        let mut dd_solver = DdSolver::new(2);
        let layouts = enumerate_concrete_layouts_exact(&mid, &ctx, 200);
        for target in 1..=4u8 {
            let any_dd_win = layouts.iter().any(|&(e, w)| {
                let dd = DdState::from_concrete(&mid, &ctx, e, w);
                dd_solver.reset_search_limits(None);
                dd_solver.can_make_full(&dd, target).0
            });
            let (can_ever, ab) = can_ever_make_fast(&mid, &ctx, target, 50_000, &mut dd_solver);
            if any_dd_win {
                assert!(
                    can_ever || ab,
                    "soundness violation at target {}: true DD win exists but can_ever_make_fast returned (false, false)",
                    target
                );
            }
        }
    }

    /// Regression test (Bug #4): O(1) universal side-suit guarded-winner loser bound
    /// (`universal_ew_wins_sidesuit_on_runout`) must certify runout dead regions in O(1)
    /// and must NOT fire when `need_rem < rem` or when partner can discard the suit.
    #[test]
    fn test_regression_universal_sidesuit_guarded_winner_positive_and_negative() {
        // Positive case (mirrors Deal #2 ♦ 0-3): 4-card club contract, need ALL 4 tricks.
        // N: ♦J87 ♣3, S: ♦AKT ♣A, West pinned ♦Q65 (all 3 diamonds), East void in diamonds.
        let prob_pos = DealProblem {
            north: hand("..J87.3"),
            south: hand("..AKT.A"),
            opp_cards: hand("AK.AK.Q65.K"),
            trump: Some(Suit::Clubs),
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: hand("..Q65."),
            allowed_east_shapes: Some(vec![[2, 2, 0, 0], [2, 1, 0, 1], [1, 2, 0, 1]]),
        };
        let (ctx_pos, st_pos) = RootContext::build(&prob_pos).unwrap();
        assert!(
            universal_ew_wins_sidesuit_on_runout(&st_pos, &ctx_pos, 4, 4),
            "expected O(1) side-suit bound to certify ♦Q65 guarded winner on 4/4 runout"
        );
        // Must NOT fire when `need_rem < rem` (3/4 tricks allowed to lose 1 diamond)
        assert!(
            !universal_ew_wins_sidesuit_on_runout(&st_pos, &ctx_pos, 4, 3),
            "side-suit runout bound must not fire when need_rem < rem"
        );
        let mut dd_solver = DdSolver::new(2);
        let (can_ever, ab) = can_ever_make_fast(&st_pos, &ctx_pos, 4, 1_000, &mut dd_solver);
        assert!(!ab && !can_ever, "can_ever_make_fast must prove 4/4 dead in O(1)");

        // Negative soundness case: H (South) has a longer non-diamond suit than P (North),
        // so North could discard diamonds on South's spades and ruff West's ♦Q!
        let prob_neg = DealProblem {
            north: hand("..J87.3"),
            south: hand("A..AKT."),
            opp_cards: hand("KJ.AK.Q65.K"),
            trump: Some(Suit::Clubs),
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: hand("..Q65."),
            allowed_east_shapes: Some(vec![[1, 2, 0, 1]]),
        };
        let (ctx_neg, st_neg) = RootContext::build(&prob_neg).unwrap();
        assert!(
            !universal_ew_wins_sidesuit_on_runout(&st_neg, &ctx_neg, 4, 4),
            "must NOT fire when H has a longer non-♦ suit than P (P can pitch ♦ and ruff)"
        );
    }

    /// Regression test (Bug #5): Covering-Set defender search + universal trump-loser bound
    /// must certify a 100%-DD-dead region with pinned high cards + floating spots as dead
    /// (previously returned false-positive `(true, false)` by forcing defenders to pitch Aces).
    #[test]
    fn test_regression_covering_set_certifies_dead_region_with_pinned_aces_and_floating_spots() {
        // 5-card trump (♠) endgame, target = 5 (need all 5).
        // West has pinned ♦A + ♣A and 3 floating heart spots; NS has no diamonds/clubs to ruff
        // West's ♦A when East leads or NS has to surrender a trump/side trick.
        // Simpler: 4-card trump (♠), NS has ♠AK, ♥AK; EW has pinned ♠Q, ♠J in East (2 trumps)
        // plus floating spots -> East's ♠QJ vs NS's ♠AK still loses 0 trumps, so give East ♠QJ9
        // (3 trumps vs NS ♠AK = 1 unavoidable trump loser!).
        let prob = DealProblem {
            north: hand("A2.AK.."),
            south: hand("K3.Q2.."),
            opp_cards: hand("QJ9.J9876.."),
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: hand("QJ9..."),
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[3, 1, 0, 0]]),
        };
        let (ctx, state) = RootContext::build(&prob).unwrap();
        let mut dd_solver = DdSolver::new(2);
        let (can_ever, ab) = can_ever_make_fast(&state, &ctx, 4, 5_000, &mut dd_solver);
        assert!(
            !ab && !can_ever,
            "expected universal trump-loser + covering-set to certify 4/4 dead"
        );
    }
}
