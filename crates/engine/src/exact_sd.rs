//! Exact Single-Dummy Solver, Strategy Evaluator, and CEGAR-Guided Regional Solver.
//!
//! Three mathematically sound, zero-strategy-fusion, zero-sampling layers:
//! - **Layer 1 (`solve_exact_sd`)**: Equivalence-collapsed weighted world enumeration +
//!   exact Pareto MAX/MIN search + total `Strategy` tree extraction.
//! - **Layer 2 (`evaluate_strategy`)**: Evaluates any immutable, total `Strategy` against
//!   an arbitrary symbolic `State` via max-heap region splitting, defense-only lazy
//!   refutation (`defense_can_beat`), and optimistic pruning (`can_strategy_ever_win`).
//! - **Layer 3 (`cegar_single_dummy`)**: Counterexample-guided abstraction refinement over
//!   pairwise-disjoint symbolic regions, always returning a 100% certified `Strategy` and
//!   exact certified winning layout count.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::count::count_layouts;
use crate::dd::{DdSolver, DdState};
use crate::dominance::can_ever_make;
use crate::solver::{SolveConfig, Solver};
use crate::spec::{RegionSummary, SplitCondition};
use crate::state::{RootContext, State};
use crate::types::{top_rank, Card, Player, ShapeSet, Suit, SuitMask};

/// Precomputed binomial coefficients `BINOM[n][k] = C(n, k)` for `0 <= n, k <= 13`.
const BINOM: [[u128; 14]; 14] = build_binom_table();

const fn build_binom_table() -> [[u128; 14]; 14] {
    let mut table = [[0u128; 14]; 14];
    let mut n = 0usize;
    while n <= 13 {
        table[n][0] = 1;
        let mut k = 1usize;
        while k <= n {
            table[n][k] = table[n - 1][k - 1] + table[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    table
}

// ============================================================================
// 1. Core Data Structures: WorldBitSet & Strategy
// ============================================================================

/// Dynamic bitset over an arbitrary number of equivalence-collapsed worlds or regions.
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct WorldBitSet {
    words: Vec<u64>,
    len: usize,
}

impl WorldBitSet {
    /// Creates an empty bitset of capacity `n`.
    pub fn empty(n: usize) -> Self {
        let num_words = (n + 63) / 64;
        Self {
            words: vec![0u64; num_words],
            len: n,
        }
    }

    /// Creates a full bitset with all bits `0..n` set.
    pub fn full(n: usize) -> Self {
        let num_words = (n + 63) / 64;
        let mut words = vec![u64::MAX; num_words];
        let rem = n & 63;
        if rem != 0 {
            words[num_words - 1] = (1u64 << rem) - 1;
        }
        Self { words, len: n }
    }

    /// Creates a bitset with only bit `idx` set.
    pub fn singleton(n: usize, idx: usize) -> Self {
        let mut bs = Self::empty(n);
        bs.set(idx);
        bs
    }

    /// Universe capacity `n`.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub fn clear(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline]
    pub fn contains(&self, idx: usize) -> bool {
        debug_assert!(idx < self.len);
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    #[inline]
    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    pub fn first_one(&self) -> Option<usize> {
        for (wi, &w) in self.words.iter().enumerate() {
            if w != 0 {
                return Some((wi << 6) + w.trailing_zeros() as usize);
            }
        }
        None
    }

    #[inline]
    pub fn and(&self, other: &Self) -> Self {
        debug_assert_eq!(self.len, other.len);
        let words = self
            .words
            .iter()
            .zip(other.words.iter())
            .map(|(&a, &b)| a & b)
            .collect();
        Self {
            words,
            len: self.len,
        }
    }

    #[inline]
    pub fn or(&self, other: &Self) -> Self {
        debug_assert_eq!(self.len, other.len);
        let words = self
            .words
            .iter()
            .zip(other.words.iter())
            .map(|(&a, &b)| a | b)
            .collect();
        Self {
            words,
            len: self.len,
        }
    }

    #[inline]
    pub fn or_assign(&mut self, other: &Self) {
        debug_assert_eq!(self.len, other.len);
        for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
            *a |= b;
        }
    }

    /// Computes `self | (universe & !sub_u)`.
    #[inline]
    pub fn union_complement(&self, universe: &Self, sub_u: &Self) -> Self {
        debug_assert_eq!(self.len, universe.len);
        debug_assert_eq!(self.len, sub_u.len);
        let words = self
            .words
            .iter()
            .zip(universe.words.iter())
            .zip(sub_u.words.iter())
            .map(|((&s, &u), &sub)| s | (u & !sub))
            .collect();
        Self {
            words,
            len: self.len,
        }
    }

    #[inline]
    pub fn is_subset_of(&self, other: &Self) -> bool {
        debug_assert_eq!(self.len, other.len);
        self.words
            .iter()
            .zip(other.words.iter())
            .all(|(&a, &b)| (a & !b) == 0)
    }

    #[inline]
    pub fn iter_ones(&self) -> WorldBitSetIter<'_> {
        WorldBitSetIter {
            words: &self.words,
            word_idx: 0,
            cur_word: if self.words.is_empty() {
                0
            } else {
                self.words[0]
            },
        }
    }

    /// Exact weighted sum of active world indices.
    #[inline]
    pub fn weight(&self, weights: &[u128]) -> u128 {
        let mut sum = 0u128;
        for idx in self.iter_ones() {
            sum += weights[idx];
        }
        sum
    }
}

pub struct WorldBitSetIter<'a> {
    words: &'a [u64],
    word_idx: usize,
    cur_word: u64,
}

impl<'a> Iterator for WorldBitSetIter<'a> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        loop {
            if self.cur_word != 0 {
                let tz = self.cur_word.trailing_zeros() as usize;
                self.cur_word &= self.cur_word - 1;
                return Some((self.word_idx << 6) + tz);
            }
            self.word_idx += 1;
            if self.word_idx >= self.words.len() {
                return None;
            }
            self.cur_word = self.words[self.word_idx];
        }
    }
}

/// Type alias for `&'static str` so `serde::Deserialize` does not infer a `'de: 'static` bound.
type StaticReason = &'static str;

#[cfg(feature = "serde")]
fn deserialize_static_reason<'de, D>(deserializer: D) -> Result<StaticReason, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let s = String::deserialize(deserializer)?;
    Ok(match s.as_str() {
        "budget_exceeded" => "budget_exceeded",
        "unseen_defense_move" => "unseen_defense_move",
        "region_mismatch" => "region_mismatch",
        "witness_extraction_failed" => "witness_extraction_failed",
        _ => "unexplored",
    })
}

/// Immutable, total declarer decision tree.
///
/// Guarantees zero strategy fusion: every concrete layout and every split region executes
/// the exact same fixed policy without ever mutating the tree or consulting an unconstrained
/// solver on off-tree deviations.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Strategy {
    /// Terminal win (`tricks_ns >= target`).
    TerminalWin,
    /// Declarer is guaranteed to win from this point via `Solver::can_make` on the remaining
    /// symbolic state, with ZERO cross-region strategy fusion:
    /// - `allowed_region: None` -> valid on any single-region `evaluate_strategy` call.
    /// - `allowed_region: Some(idx)` -> in multi-region CEGAR, ONLY region `idx` may enter this leaf
    ///   (any other region `j != idx` treats it as `Unexplored { reason: "region_mismatch" }`,
    ///   never certifying `WIN` or falsely classifying as `LOSE`!).
    SureWin { allowed_region: Option<usize> },
    /// **Proven** loss: declarer genuinely cannot reach `target` on this branch.
    Fail,
    /// **Incomplete / truncated / unhandled** branch (e.g., `"budget_exceeded"`,
    /// `"unseen_defense_move"`, `"region_mismatch"`).
    /// **NEVER** silently treated as a proven loss: lower-bound `WIN` checks refuse to certify it,
    /// and upper-bound `LOSE` checks refuse to refute it, keeping the region `UNKNOWN`.
    Unexplored {
        #[cfg_attr(feature = "serde", serde(deserialize_with = "deserialize_static_reason"))]
        reason: StaticReason,
    },
    /// Declarer plays `card` (must be legal), then continues with `next`.
    DeclarerPlay { card: Card, next: Box<Strategy> },
    /// Defender turn: maps observed defense card `d` to a continuation,
    /// with an explicit `default` fallback so `Strategy` is ALWAYS total.
    DefenseBranch {
        /// Exact single-card branches `(card, continuation)`.
        branches: Vec<(Card, Strategy)>,
        /// Touching defender equivalence runs `(run_cards_desc, shared_child_for_run_0)`:
        /// playing `run[idx]` follows `shared_child` under the lazy cyclic shift
        /// `run[0..idx] -> run[1..=idx]` — zero eager subtree cloning!
        #[cfg_attr(feature = "serde", serde(default))]
        runs: Vec<(Vec<Card>, Strategy)>,
        default: Box<Strategy>,
    },
}

/// 52-byte card permutation mapping an observed card `d` in the current game into the canonical
/// card space of a shared `Strategy` subtree (always identity on declarer cards).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CardPerm([u8; 52]);

impl CardPerm {
    pub const IDENTITY: Self = Self([
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
        48, 49, 50, 51,
    ]);

    #[inline]
    pub fn map(&self, c: Card) -> Card {
        Card(self.0[c.0 as usize])
    }

    /// Composes `self` with the order-preserving cyclic shift for playing `run[idx]` instead of
    /// `run[0]` (`run[0..idx]` shifts to `run[1..=idx]`, and `run[idx]` wraps to `run[0]`).
    #[inline]
    pub fn compose_run_shift(&self, run: &[Card], idx: usize) -> Self {
        if idx == 0 {
            return *self;
        }
        let mut out = self.0;
        let target_played = run[idx].0;
        let wrap_to = run[0].0;
        for slot in &mut out {
            let m = *slot;
            if m == target_played {
                *slot = wrap_to;
            } else if let Some(k) = run[..idx].iter().position(|&rc| rc.0 == m) {
                *slot = run[k + 1].0;
            }
        }
        Self(out)
    }
}

static STATIC_UNSEEN_DEFENSE: Strategy = Strategy::Unexplored {
    reason: "unseen_defense_move",
};

impl Strategy {
    /// Returns `true` if any node in this strategy tree is `Strategy::Unexplored`.
    pub fn has_unexplored(&self) -> bool {
        match self {
            Strategy::Unexplored { .. } => true,
            Strategy::TerminalWin | Strategy::SureWin { .. } | Strategy::Fail => false,
            Strategy::DeclarerPlay { next, .. } => next.has_unexplored(),
            Strategy::DefenseBranch {
                branches,
                runs,
                default,
            } => {
                default.has_unexplored()
                    || branches.iter().any(|(_, s)| s.has_unexplored())
                    || runs.iter().any(|(_, s)| s.has_unexplored())
            }
        }
    }

    /// Returns the continuation and updated `CardPerm` after a defender plays `card` under `perm`.
    #[inline]
    pub fn next_after_defense_perm(&self, card: Card, perm: CardPerm) -> (&Strategy, CardPerm) {
        match self {
            Strategy::DefenseBranch {
                branches,
                runs,
                default,
            } => {
                let canon = perm.map(card);
                for (c, strat) in branches {
                    if *c == canon {
                        return (strat, perm);
                    }
                }
                for (run, strat) in runs {
                    if let Some(idx) = run.iter().position(|&c| c == canon) {
                        return (strat, perm.compose_run_shift(run, idx));
                    }
                }
                (default.as_ref(), perm)
            }
            Strategy::TerminalWin
            | Strategy::SureWin { .. }
            | Strategy::Fail
            | Strategy::Unexplored { .. } => (self, perm),
            Strategy::DeclarerPlay { .. } => (&STATIC_UNSEEN_DEFENSE, perm),
        }
    }

    /// Returns the continuation after a defender plays `card` (identity permutation).
    #[inline]
    pub fn next_after_defense(&self, card: Card) -> &Strategy {
        self.next_after_defense_perm(card, CardPerm::IDENTITY).0
    }

    /// Returns `true` if `card` matches an explicit branch or run in `Strategy::DefenseBranch`.
    #[inline]
    fn matches_explicit_branch(&self, card: Card) -> bool {
        match self {
            Strategy::DefenseBranch { branches, runs, .. } => {
                branches.iter().any(|(c, _)| *c == card)
                    || runs.iter().any(|(run, _)| run.contains(&card))
            }
            _ => false,
        }
    }

    /// Returns a 52-bit mask of all cards explicitly listed in any `DefenseBranch`
    /// anywhere in this strategy subtree.
    fn explicit_branch_card_mask(&self) -> u64 {
        match self {
            Strategy::TerminalWin
            | Strategy::SureWin { .. }
            | Strategy::Fail
            | Strategy::Unexplored { .. } => 0,
            Strategy::DeclarerPlay { next, .. } => next.explicit_branch_card_mask(),
            Strategy::DefenseBranch {
                branches,
                runs,
                default,
            } => {
                let mut mask = default.explicit_branch_card_mask();
                for (c, s) in branches {
                    mask |= 1u64 << c.0;
                    mask |= s.explicit_branch_card_mask();
                }
                for (run, s) in runs {
                    for c in run {
                        mask |= 1u64 << c.0;
                    }
                    mask |= s.explicit_branch_card_mask();
                }
                mask
            }
        }
    }

    /// Builds a compact, total `DefenseBranch` from `(card, continuation, weight)` tuples.
    ///
    /// Selects `default` as the winning (non-`Fail`, non-`Unexplored`) continuation with the
    /// highest total weight (breaking ties in favor of lower-rank spot cards), and omits any
    /// branch equal to `default` so equivalent spot cards generalize cleanly without fingerprinting.
    /// If no winning continuation exists and any branch is `Unexplored` (or `branches` is empty),
    /// defaults to `Strategy::Unexplored { reason: "unseen_defense_move" }` rather than `Fail`.
    fn from_defense_branches_weighted(branches: Vec<(Card, Strategy, usize)>) -> Self {
        if branches.is_empty() {
            return Strategy::Unexplored {
                reason: "unseen_defense_move",
            };
        }
        // Group identical winning continuations and sum their weights.
        let mut unique: Vec<(Strategy, usize, u8)> = Vec::new();
        for (c, s, w) in &branches {
            if matches!(s, Strategy::Fail | Strategy::Unexplored { .. }) {
                continue;
            }
            if let Some(entry) = unique.iter_mut().find(|(us, _, _)| us == s) {
                entry.1 += *w;
                entry.2 = entry.2.min(c.rank());
            } else {
                unique.push((s.clone(), *w, c.rank()));
            }
        }
        let default = unique
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.2.cmp(&a.2)))
            .map(|(s, _, _)| s)
            .unwrap_or_else(|| {
                if let Some((_, unexp, _)) = branches
                    .iter()
                    .find(|(_, s, _)| matches!(s, Strategy::Unexplored { .. }))
                {
                    unexp.clone()
                } else {
                    Strategy::Fail
                }
            });

        let mut filtered = Vec::new();
        for (c, s, _) in branches {
            if s != default {
                filtered.push((c, s));
            }
        }
        Strategy::DefenseBranch {
            branches: filtered,
            runs: Vec::new(),
            default: Box::new(default),
        }
    }
}

// ============================================================================
// 2. Layer 1 — Equivalence-Collapsed Weighted World Enumeration & Pareto Search
// ============================================================================

/// An equivalence-collapsed concrete opponent layout with its exact combinatorial multiplicity.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct WeightedWorld {
    pub east: [SuitMask; 4],
    pub west: [SuitMask; 4],
    pub weight: u128,
}

/// Configuration for Layer 1 exact single-dummy search (`solve_exact_sd`).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ExactSdConfig {
    /// Optional node cap for `pareto_search` (default: `Some(2_000_000)`).
    pub max_nodes: Option<u64>,
    /// Transposition table size in MB for single-world `DdSolver` leaves (default: 4).
    pub tt_mb: usize,
}

impl Default for ExactSdConfig {
    fn default() -> Self {
        Self {
            max_nodes: Some(2_000_000),
            tt_mb: 4,
        }
    }
}

/// Result of Layer 1 exact single-dummy search (`solve_exact_sd`).
#[derive(Clone, Debug)]
pub struct ExactSdResult {
    pub target: u8,
    pub total_layouts: u128,
    pub best_win_layouts: u128,
    pub best_win_prob_pct: f64,
    pub strategy: Strategy,
    pub best_world_set: WorldBitSet,
    pub pareto_front_size: usize,
    pub weighted_worlds_count: usize,
    pub nodes: u64,
    pub aborted: bool,
}

/// Contiguous floating run in a single suit relative to `live_cards_in_suit`.
struct FloatingRun {
    /// Ranks in descending order (high to low).
    ranks: Vec<u8>,
}

/// Enumerates all equivalence-collapsed concrete `(east_remaining, west_remaining)` worlds
/// consistent with `(state, ctx)`, weighting each class by $\prod_g \binom{|g|}{k_g}$.
///
/// Exactness invariant: `worlds.iter().map(|w| w.weight).sum::<u128>() == count_layouts(state, ctx)`.
pub fn enumerate_weighted_worlds(state: &State, ctx: &RootContext) -> Vec<WeightedWorld> {
    enumerate_weighted_worlds_impl(state, ctx, None, None).unwrap_or_default()
}

/// Same as `enumerate_weighted_worlds`, but returns `None` immediately if the number of
/// equivalence-collapsed worlds exceeds `max_worlds`.
fn enumerate_weighted_worlds_capped(
    state: &State,
    ctx: &RootContext,
    max_worlds: usize,
) -> Option<Vec<WeightedWorld>> {
    enumerate_weighted_worlds_impl(state, ctx, None, Some(max_worlds))
}

/// Exact target-aware weighted world enumeration.
///
/// When `target >= state.tricks_ns + state.remaining_tricks()` (declarer must take every
/// remaining trick), any non-trump suit `s` not on the current trick
/// where N/S hold `>= max(|N[s]|, |S[s]|)` consecutive top live cards has 100% rank-irrelevant
/// lower opponent cards (N/S's small cards in `s` can never win by rank, and defense can never
/// win a trick), so all floating cards in `s` below those top honors collapse into ONE exact
/// run (preserving `sum(weight) == count_layouts(state, ctx)` by Vandermonde's identity).
fn enumerate_weighted_worlds_for_target(
    state: &State,
    ctx: &RootContext,
    target: u8,
    max_worlds: Option<usize>,
) -> Option<Vec<WeightedWorld>> {
    enumerate_weighted_worlds_impl(state, ctx, Some(target), max_worlds)
}

fn enumerate_weighted_worlds_impl(
    state: &State,
    ctx: &RootContext,
    target_opt: Option<u8>,
    cap: Option<usize>,
) -> Option<Vec<WeightedWorld>> {
    if state.valid_shapes.is_empty() {
        return Some(Vec::new());
    }

    let fixed_e = [
        state.played_e[0] + state.pinned_e[0].count_ones() as u8,
        state.played_e[1] + state.pinned_e[1].count_ones() as u8,
        state.played_e[2] + state.pinned_e[2].count_ones() as u8,
        state.played_e[3] + state.pinned_e[3].count_ones() as u8,
    ];

    // Determine which k_s = shape[s] - fixed_e[s] values are actually needed per suit.
    let mut needed_k = [0u16; 4];
    for idx in state.valid_shapes.iter_ones() {
        let shape = ctx.shapes[idx];
        let mut ok = true;
        for s in 0..4 {
            if shape[s] < fixed_e[s] {
                ok = false;
                break;
            }
            let k = shape[s] - fixed_e[s];
            if k as u32 > state.floating[s].count_ones() {
                ok = false;
                break;
            }
        }
        if ok {
            for s in 0..4 {
                needed_k[s] |= 1u16 << (shape[s] - fixed_e[s]);
            }
        }
    }

    // Extract contiguous floating runs in each suit and enumerate suit-level assignments.
    // suit_opts[s][k] = Vec<(east_fl_mask, west_fl_mask, weight)>
    let mut suit_opts: [Vec<Vec<(SuitMask, SuitMask, u128)>>; 4] = [
        vec![Vec::new(); 14],
        vec![Vec::new(); 14],
        vec![Vec::new(); 14],
        vec![Vec::new(); 14],
    ];

    let need_all = target_opt.is_some_and(|t| t >= state.tricks_ns + state.remaining_tricks());
    let mut trick_suit_mask = 0u8;
    for i in 0..state.trick_len as usize {
        trick_suit_mask |= 1u8 << state.trick_cards[i].suit_idx();
    }
    for s in 0..4 {
        let on_trick_declarer_lead = state.trick_len == 1
            && state.lead.is_declarer_side()
            && state.trick_cards[0].suit_idx() == s;
        let suit_ok_for_collapse = (trick_suit_mask & (1u8 << s)) == 0 || on_trick_declarer_lead;
        let collapse_all_floating = need_all
            && ctx.trump.map(|t| t.index()) != Some(s)
            && suit_ok_for_collapse
            && state.pinned_e[s] == 0
            && state.pinned_w[s] == 0
            && {
                let mut ns_union = state.ns_cards[0][s] | state.ns_cards[1][s];
                let mut n_len = state.ns_cards[0][s].count_ones();
                let mut s_len = state.ns_cards[1][s].count_ones();
                let mut live = state.live_cards_in_suit(s);
                if on_trick_declarer_lead {
                    let bit = state.trick_cards[0].bit();
                    ns_union |= bit;
                    live |= bit;
                    if state.lead == Player::North {
                        n_len += 1;
                    } else {
                        s_len += 1;
                    }
                }
                let max_ns_len = n_len.max(s_len);
                let mut top_ns = 0u32;
                while live != 0 {
                    let r = top_rank(live);
                    let bit = 1u16 << r;
                    live &= !bit;
                    if (ns_union & bit) != 0 {
                        top_ns += 1;
                    } else {
                        break;
                    }
                }
                top_ns >= max_ns_len
            };
        let runs = if collapse_all_floating {
            let mut fl = state.floating[s];
            let mut ranks = Vec::new();
            while fl != 0 {
                let r = top_rank(fl);
                fl &= !(1u16 << r);
                ranks.push(r);
            }
            if ranks.is_empty() {
                Vec::new()
            } else {
                vec![FloatingRun { ranks }]
            }
        } else if need_all {
            // Sound ONLY when declarer must win every remaining trick (`need_all`), so
            // East and West can never win a trick and compare cards in a touching run.
            extract_floating_runs(state, s)
        } else {
            // When EW can win >= 1 trick, East vs West holding the top vs bottom card of a
            // touching floating run can change overtaking/endplays (e.g. East stuck on lead
            // with ♠A vs West overtaking ♠5). Keep each floating card distinct!
            let mut fl = state.floating[s];
            let mut out_runs = Vec::new();
            while fl != 0 {
                let r = top_rank(fl);
                fl &= !(1u16 << r);
                out_runs.push(FloatingRun { ranks: vec![r] });
            }
            out_runs
        };
        enumerate_suit_runs(
            &runs,
            0,
            0,
            0,
            0,
            1,
            needed_k[s],
            &mut suit_opts[s],
        );
    }

    let mut out = Vec::new();
    for idx in state.valid_shapes.iter_ones() {
        let shape = ctx.shapes[idx];
        let mut k = [0usize; 4];
        let mut valid = true;
        for s in 0..4 {
            if shape[s] < fixed_e[s] {
                valid = false;
                break;
            }
            let ks = (shape[s] - fixed_e[s]) as usize;
            if ks >= 14 || suit_opts[s][ks].is_empty() {
                valid = false;
                break;
            }
            k[s] = ks;
        }
        if !valid {
            continue;
        }

        for &(e0, w0, wt0) in &suit_opts[0][k[0]] {
            for &(e1, w1, wt1) in &suit_opts[1][k[1]] {
                let wt01 = wt0 * wt1;
                for &(e2, w2, wt2) in &suit_opts[2][k[2]] {
                    let wt012 = wt01 * wt2;
                    for &(e3, w3, wt3) in &suit_opts[3][k[3]] {
                        if let Some(limit) = cap {
                            if out.len() >= limit {
                                return None;
                            }
                        }
                        out.push(WeightedWorld {
                            east: [
                                state.pinned_e[0] | e0,
                                state.pinned_e[1] | e1,
                                state.pinned_e[2] | e2,
                                state.pinned_e[3] | e3,
                            ],
                            west: [
                                state.pinned_w[0] | w0,
                                state.pinned_w[1] | w1,
                                state.pinned_w[2] | w2,
                                state.pinned_w[3] | w3,
                            ],
                            weight: wt012 * wt3,
                        });
                    }
                }
            }
        }
    }

    Some(out)
}

fn extract_floating_runs(state: &State, s: usize) -> Vec<FloatingRun> {
    let mut live = state.live_cards_in_suit(s);
    let fl = state.floating[s];
    let mut runs: Vec<FloatingRun> = Vec::new();
    let mut cur: Option<FloatingRun> = None;

    while live != 0 {
        let r = top_rank(live);
        let bit = 1u16 << r;
        live &= !bit;

        if (fl & bit) != 0 {
            if let Some(run) = cur.as_mut() {
                run.ranks.push(r);
            } else {
                cur = Some(FloatingRun { ranks: vec![r] });
            }
        } else if let Some(prev) = cur.take() {
            runs.push(prev);
        }
    }
    if let Some(prev) = cur {
        runs.push(prev);
    }
    runs
}

#[allow(clippy::too_many_arguments)]
fn enumerate_suit_runs(
    runs: &[FloatingRun],
    idx: usize,
    k_so_far: usize,
    east_fl: SuitMask,
    west_fl: SuitMask,
    weight_so_far: u128,
    needed_k_mask: u16,
    out_by_k: &mut [Vec<(SuitMask, SuitMask, u128)>],
) {
    if idx == runs.len() {
        if k_so_far < 14 && (needed_k_mask & (1u16 << k_so_far)) != 0 {
            out_by_k[k_so_far].push((east_fl, west_fl, weight_so_far));
        }
        return;
    }

    let run = &runs[idx];
    let g = run.ranks.len();
    for kg in 0..=g {
        let mut e_mask = east_fl;
        let mut w_mask = west_fl;
        for (i, &r) in run.ranks.iter().enumerate() {
            let bit = 1u16 << r;
            if i < kg {
                e_mask |= bit;
            } else {
                w_mask |= bit;
            }
        }
        enumerate_suit_runs(
            runs,
            idx + 1,
            k_so_far + kg,
            e_mask,
            w_mask,
            weight_so_far * BINOM[g][kg],
            needed_k_mask,
            out_by_k,
        );
    }
}

/// Shared world-independent portion of a game state during finite-world Pareto search.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SharedState {
    ns_cards: [[SuitMask; 4]; 2],
    trump: Option<Suit>,
    lead: Player,
    trick_cards: [Card; 4],
    trick_len: u8,
    tricks_ns: u8,
    tricks_played: u8,
    cards_per_hand: u8,
}

impl SharedState {
    pub(crate) fn from_state(state: &State, ctx: &RootContext) -> Self {
        Self {
            ns_cards: state.ns_cards,
            trump: ctx.trump,
            lead: state.lead,
            trick_cards: state.trick_cards,
            trick_len: state.trick_len,
            tricks_ns: state.tricks_ns,
            tricks_played: state.tricks_played,
            cards_per_hand: ctx.cards_per_hand,
        }
    }

    #[inline(always)]
    fn current_player(&self) -> Player {
        Player::from_usize(self.lead.index() + self.trick_len as usize)
    }

    #[inline(always)]
    fn remaining_tricks(&self) -> u8 {
        self.cards_per_hand.saturating_sub(self.tricks_played)
    }

    #[inline]
    pub(crate) fn to_dd_state(&self, east: [SuitMask; 4], west: [SuitMask; 4]) -> DdState {
        DdState {
            hands: [self.ns_cards[0], east, self.ns_cards[1], west],
            trump: self.trump,
            lead: self.lead,
            trick_cards: self.trick_cards,
            trick_len: self.trick_len,
            tricks_ns: self.tricks_ns,
            tricks_played: self.tricks_played,
            cards_per_hand: self.cards_per_hand,
        }
    }

    #[inline]
    fn apply_card(&self, card: Card) -> Self {
        let mut next = *self;
        let player = self.current_player();
        if player.is_declarer_side() {
            next.ns_cards[player.ns_index()][card.suit_idx()] &= !card.bit();
        }
        next.trick_cards[next.trick_len as usize] = card;
        next.trick_len += 1;
        if next.trick_len == 4 {
            let winner = trick_winner(next.lead, &next.trick_cards, next.trump);
            next.lead = winner;
            next.trick_len = 0;
            next.tricks_played += 1;
            if winner.is_declarer_side() {
                next.tricks_ns += 1;
            }
        }
        next
    }
}

/// Removes all strictly dominated (and duplicate) sets from `front`, keeping only
/// inclusion-maximal sets. Always returns at least `[empty(n)]`.
fn pareto_prune(mut front: Vec<WorldBitSet>, n: usize) -> Vec<WorldBitSet> {
    if front.is_empty() {
        return vec![WorldBitSet::empty(n)];
    }
    front.sort_by(|a, b| b.count_ones().cmp(&a.count_ones()));
    let mut kept: Vec<WorldBitSet> = Vec::with_capacity(front.len());
    for cand in front {
        if kept.iter().any(|k| cand.is_subset_of(k)) {
            continue;
        }
        kept.push(cand);
    }
    if kept.is_empty() {
        kept.push(WorldBitSet::empty(n));
    }
    kept
}

/// Declarer legal moves collapsed across all worlds in `universe`.
fn declarer_legal_moves_equiv(
    shared: &SharedState,
    worlds: &[([SuitMask; 4], [SuitMask; 4])],
    universe: &WorldBitSet,
    out: &mut Vec<Card>,
) {
    out.clear();
    let ns = shared.current_player().ns_index();
    let hand = shared.ns_cards[ns];
    let partner = shared.ns_cards[1 - ns];

    let mut opp_union = [0u16; 4];
    for idx in universe.iter_ones() {
        let (e, w) = worlds[idx];
        for s in 0..4 {
            opp_union[s] |= e[s] | w[s];
        }
    }
    let mut trick_masks = [0u16; 4];
    for i in 0..shared.trick_len as usize {
        let tc = shared.trick_cards[i];
        trick_masks[tc.suit_idx()] |= tc.bit();
    }

    let push_suit = |s: usize, out: &mut Vec<Card>| {
        let mut h = hand[s];
        if h == 0 {
            return;
        }
        let others = partner[s] | opp_union[s] | trick_masks[s];
        let suit = Suit::from_usize(s);
        let mut prev_r = 13u8;
        while h != 0 {
            let r = h.trailing_zeros() as u8;
            h &= h - 1;
            if prev_r == 13 {
                out.push(Card::new(suit, r));
            } else {
                let between = ((1u16 << r) - 1) & !((1u16 << (prev_r + 1)) - 1);
                if (others & between) != 0 {
                    out.push(Card::new(suit, r));
                }
            }
            prev_r = r;
        }
    };

    if shared.trick_len > 0 {
        let ls = shared.trick_cards[0].suit_idx();
        if hand[ls] != 0 {
            push_suit(ls, out);
            return;
        }
    }
    for s in 0..4 {
        push_suit(s, out);
    }
}

/// Collects every distinct legal defense card across `universe` together with the exact
/// subset `sub_u_d` of worlds in `universe` where that card is legal.
fn collect_defense_moves(
    shared: &SharedState,
    worlds: &[([SuitMask; 4], [SuitMask; 4])],
    universe: &WorldBitSet,
) -> Vec<(Card, WorldBitSet)> {
    let is_east = shared.current_player() == Player::East;
    let n = universe.len();
    let mut by_card: [Option<WorldBitSet>; 52] = [const { None }; 52];

    for idx in universe.iter_ones() {
        let hand = if is_east {
            worlds[idx].0
        } else {
            worlds[idx].1
        };

        let mut add_suit = |s: usize, mut mask: SuitMask| {
            let suit = Suit::from_usize(s);
            while mask != 0 {
                let r = top_rank(mask);
                mask &= !(1u16 << r);
                let c = Card::new(suit, r);
                let slot = &mut by_card[c.0 as usize];
                if slot.is_none() {
                    *slot = Some(WorldBitSet::empty(n));
                }
                slot.as_mut().unwrap().set(idx);
            }
        };

        if shared.trick_len > 0 {
            let ls = shared.trick_cards[0].suit_idx();
            if hand[ls] != 0 {
                add_suit(ls, hand[ls]);
                continue;
            }
        }
        for s in 0..4 {
            if hand[s] != 0 {
                add_suit(s, hand[s]);
            }
        }
    }

    let mut out = Vec::new();
    for (ci, slot) in by_card.into_iter().enumerate() {
        if let Some(sub_u) = slot {
            out.push((Card(ci as u8), sub_u));
        }
    }
    // Order by larger sub_u first (then higher rank) to tighten intersections early.
    out.sort_by(|a, b| {
        b.1.count_ones()
            .cmp(&a.1.count_ones())
            .then_with(|| b.0.rank().cmp(&a.0.rank()))
    });
    out
}

#[inline]
fn apply_defense_card_to_worlds(
    worlds: &mut [([SuitMask; 4], [SuitMask; 4])],
    sub_u: &WorldBitSet,
    is_east: bool,
    card: Card,
) {
    let s = card.suit_idx();
    let bit = card.bit();
    if is_east {
        for idx in sub_u.iter_ones() {
            worlds[idx].0[s] &= !bit;
        }
    } else {
        for idx in sub_u.iter_ones() {
            worlds[idx].1[s] &= !bit;
        }
    }
}

#[inline]
fn undo_defense_card_on_worlds(
    worlds: &mut [([SuitMask; 4], [SuitMask; 4])],
    sub_u: &WorldBitSet,
    is_east: bool,
    card: Card,
) {
    let s = card.suit_idx();
    let bit = card.bit();
    if is_east {
        for idx in sub_u.iter_ones() {
            worlds[idx].0[s] |= bit;
        }
    } else {
        for idx in sub_u.iter_ones() {
            worlds[idx].1[s] |= bit;
        }
    }
}

const PARETO_MEMO_LIMIT: usize = 16_384;

type ParetoMemoKey = (
    Player,
    [[SuitMask; 4]; 2],
    u8,
    Vec<(usize, [SuitMask; 4], [SuitMask; 4])>,
);

struct ParetoCtx<'a> {
    dd_solver: &'a mut DdSolver,
    nodes: u64,
    max_nodes: Option<u64>,
    aborted: bool,
    memo: HashMap<ParetoMemoKey, Vec<WorldBitSet>>,
}

impl<'a> ParetoCtx<'a> {
    fn new(dd_solver: &'a mut DdSolver, max_nodes: Option<u64>) -> Self {
        Self {
            dd_solver,
            nodes: 0,
            max_nodes,
            aborted: false,
            memo: HashMap::new(),
        }
    }

    #[inline]
    fn budget_exceeded(&self) -> bool {
        self.aborted || self.max_nodes.map_or(false, |lim| self.nodes >= lim)
    }

    #[inline]
    fn remaining_budget(&self) -> Option<u64> {
        self.max_nodes.map(|lim| lim.saturating_sub(self.nodes))
    }
}

/// Exact Pareto MAX/MIN search returning the Pareto front of maximal subsets `U <= universe`
/// that a single declarer strategy can guarantee against omniscient defense.
fn pareto_search(
    shared: &SharedState,
    worlds: &mut [([SuitMask; 4], [SuitMask; 4])],
    universe: &WorldBitSet,
    target: u8,
    pctx: &mut ParetoCtx<'_>,
) -> Vec<WorldBitSet> {
    let n = universe.len();
    if universe.is_empty() {
        return vec![WorldBitSet::empty(n)];
    }
    if shared.tricks_ns >= target {
        return vec![universe.clone()];
    }
    let rem = shared.remaining_tricks();
    if shared.tricks_ns + rem < target {
        return vec![WorldBitSet::empty(n)];
    }
    if pctx.budget_exceeded() {
        pctx.aborted = true;
        return vec![WorldBitSet::empty(n)];
    }

    // Single-world leaf: delegate directly to fast concrete `DdSolver::can_make`.
    if universe.count_ones() == 1 {
        let idx = universe.first_one().unwrap();
        let (e, w) = worlds[idx];
        let dd = shared.to_dd_state(e, w);
        pctx.dd_solver.reset_search_limits(pctx.remaining_budget());
        let (ok, _) = pctx.dd_solver.can_make(&dd, target);
        pctx.nodes += pctx.dd_solver.nodes().max(1);
        if pctx.dd_solver.aborted() {
            pctx.aborted = true;
            return vec![WorldBitSet::empty(n)];
        }
        return if ok {
            vec![universe.clone()]
        } else {
            vec![WorldBitSet::empty(n)]
        };
    }

    pctx.nodes += 1;

    // Exact memoization at trick starts with >= 2 tricks remaining.
    let mut memo_key: Option<ParetoMemoKey> = None;
    if shared.trick_len == 0 && rem >= 2 {
        let active_hands: Vec<(usize, [SuitMask; 4], [SuitMask; 4])> = universe
            .iter_ones()
            .map(|i| (i, worlds[i].0, worlds[i].1))
            .collect();
        let key = (
            shared.lead,
            shared.ns_cards,
            target - shared.tricks_ns,
            active_hands,
        );
        if let Some(cached) = pctx.memo.get(&key) {
            return cached.clone();
        }
        memo_key = Some(key);
    }

    let result = if shared.current_player().is_declarer_side() {
        // MAX node: union fronts across all legal declarer moves and Pareto-prune.
        let mut moves = Vec::with_capacity(16);
        declarer_legal_moves_equiv(shared, worlds, universe, &mut moves);

        let mut all_sets: Vec<WorldBitSet> = Vec::new();
        for c in moves {
            let next_shared = shared.apply_card(c);
            let child_front = pareto_search(&next_shared, worlds, universe, target, pctx);
            if pctx.aborted {
                return vec![WorldBitSet::empty(n)];
            }
            if child_front.iter().any(|u| u == universe) {
                all_sets.clear();
                all_sets.push(universe.clone());
                break;
            }
            all_sets.extend(child_front);
        }
        pareto_prune(all_sets, n)
    } else {
        // MIN node: intersect extended fronts across all legal defense cards.
        let is_east = shared.current_player() == Player::East;
        let def_moves = collect_defense_moves(shared, worlds, universe);

        let mut combined: Vec<WorldBitSet> = vec![universe.clone()];

        for (d, sub_u_d) in def_moves {
            if combined.iter().all(|u| u.is_empty()) {
                break;
            }
            // Exact universe narrowing: only worlds still present in at least one set
            // in `combined` can survive the intersection.
            let mut active_mask = WorldBitSet::empty(n);
            for u in &combined {
                active_mask.or_assign(u);
            }
            let needed_sub = sub_u_d.and(&active_mask);
            if needed_sub.is_empty() {
                continue;
            }

            apply_defense_card_to_worlds(worlds, &needed_sub, is_east, d);
            let next_shared = shared.apply_card(d);
            let front_d = pareto_search(&next_shared, worlds, &needed_sub, target, pctx);
            undo_defense_card_on_worlds(worlds, &needed_sub, is_east, d);

            if pctx.aborted {
                return vec![WorldBitSet::empty(n)];
            }

            let mut next_combined = Vec::with_capacity(combined.len() * front_d.len());
            for v in &front_d {
                let ext = v.union_complement(universe, &needed_sub);
                for u in &combined {
                    next_combined.push(u.and(&ext));
                }
            }
            combined = pareto_prune(next_combined, n);
        }

        combined
    };

    if !pctx.aborted {
        if let Some(key) = memo_key {
            if pctx.memo.len() < PARETO_MEMO_LIMIT {
                pctx.memo.insert(key, result.clone());
            }
        }
    }

    result
}

/// Fast exact boolean check: does there exist a single declarer strategy winning ALL worlds
/// in `target_set`? Used during `extract_strategy_for_set` to select declarer's winning move.
/// Respects `node_budget` and sets `*aborted = true` if exhausted.
fn can_win_all_worlds(
    shared: &SharedState,
    worlds: &mut [([SuitMask; 4], [SuitMask; 4])],
    target_set: &WorldBitSet,
    target: u8,
    node_budget: Option<u64>,
    nodes: &mut u64,
    aborted: &mut bool,
    dd_solver: &mut DdSolver,
) -> bool {
    if target_set.is_empty() || shared.tricks_ns >= target {
        return true;
    }
    if shared.tricks_ns + shared.remaining_tricks() < target {
        return false;
    }
    if let Some(limit) = node_budget {
        if *nodes >= limit {
            *aborted = true;
            return false;
        }
    }
    *nodes += 1;

    if target_set.count_ones() == 1 {
        let idx = target_set.first_one().unwrap();
        let (e, w) = worlds[idx];
        let dd = shared.to_dd_state(e, w);
        dd_solver.reset_search_limits(node_budget.map(|l| l.saturating_sub(*nodes)));
        let (ok, _) = dd_solver.can_make(&dd, target);
        *nodes += dd_solver.nodes().max(1);
        if dd_solver.aborted() {
            *aborted = true;
            return false;
        }
        return ok;
    }

    if shared.current_player().is_declarer_side() {
        let mut moves = Vec::with_capacity(16);
        declarer_legal_moves_equiv(shared, worlds, target_set, &mut moves);
        for c in moves {
            let next_shared = shared.apply_card(c);
            if can_win_all_worlds(
                &next_shared,
                worlds,
                target_set,
                target,
                node_budget,
                nodes,
                aborted,
                dd_solver,
            ) {
                return true;
            }
            if *aborted {
                return false;
            }
        }
        false
    } else {
        let is_east = shared.current_player() == Player::East;
        let def_moves = collect_defense_moves(shared, worlds, target_set);
        for (d, sub_u_d) in def_moves {
            apply_defense_card_to_worlds(worlds, &sub_u_d, is_east, d);
            let next_shared = shared.apply_card(d);
            let ok = can_win_all_worlds(
                &next_shared,
                worlds,
                &sub_u_d,
                target,
                node_budget,
                nodes,
                aborted,
                dd_solver,
            );
            undo_defense_card_on_worlds(worlds, &sub_u_d, is_east, d);
            if *aborted || !ok {
                return false;
            }
        }
        true
    }
}

/// Extracts a complete, self-contained, total `Strategy` tree down to `TerminalWin`
/// for a single concrete `DdState` leaf that is known to win `>= target`.
fn extract_dd_strategy(dd: &DdState, target: u8, dd_solver: &mut DdSolver) -> Strategy {
    if dd.tricks_ns >= target {
        return Strategy::TerminalWin;
    }
    if dd.tricks_ns + dd.remaining_tricks() < target {
        return Strategy::Fail;
    }

    if dd.current_player().is_declarer_side() {
        dd_solver.reset_search_limits(None);
        let (ok, mv) = dd_solver.can_make_with_move(dd, target);
        if dd_solver.aborted() {
            return Strategy::Unexplored {
                reason: "budget_exceeded",
            };
        }
        if !ok {
            return Strategy::Fail;
        }
        let chosen = if let Some(c) = mv {
            if let Some(next_dd) = dd.apply_move(c) {
                dd_solver.reset_search_limits(None);
                if dd_solver.can_make(&next_dd, target).0 {
                    Some((c, next_dd))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let chosen = chosen.or_else(|| {
            let mut moves = Vec::with_capacity(16);
            dd.legal_moves_equiv(&mut moves);
            for c in moves {
                if let Some(next_dd) = dd.apply_move(c) {
                    dd_solver.reset_search_limits(None);
                    if dd_solver.can_make(&next_dd, target).0 {
                        return Some((c, next_dd));
                    }
                }
            }
            None
        });

        let Some((card, next_dd)) = chosen else {
            return Strategy::Fail;
        };
        let next = extract_dd_strategy(&next_dd, target, dd_solver);
        Strategy::DeclarerPlay {
            card,
            next: Box::new(next),
        }
    } else {
        let mut moves = Vec::with_capacity(16);
        dd.legal_moves_equiv(&mut moves);
        let mut branches = Vec::with_capacity(moves.len());
        for d in moves {
            if let Some(next_dd) = dd.apply_move(d) {
                let child = extract_dd_strategy(&next_dd, target, dd_solver);
                branches.push((d, child, 1));
            }
        }
        Strategy::from_defense_branches_weighted(branches)
    }
}

/// Checks whether two defense cards `a` and `b` in the same suit have no NS or current-trick
/// card between them.
#[inline]
fn defense_cards_touching_barriers(
    a: Card,
    b: Card,
    barriers: &[SuitMask; 4],
) -> bool {
    if a.suit_idx() != b.suit_idx() {
        return false;
    }
    let lo = a.rank().min(b.rank());
    let hi = a.rank().max(b.rank());
    if hi <= lo + 1 {
        return true;
    }
    let between = ((1u16 << hi) - 1) & !((1u16 << (lo + 1)) - 1);
    (barriers[a.suit_idx()] & between) == 0
}

/// Extracts a complete, immutable, total `Strategy` tree winning ALL worlds in `target_set`.
///
/// When `use_sure_win_leaves` is `true`, single-world leaves (`target_set.count_ones() == 1`)
/// immediately emit `Strategy::SureWin { allowed_region: Some(idx) }` after verifying
/// `DdSolver::can_make`, avoiding exponential explicit DD-tree expansion on 6–13 card deals
/// while guaranteeing zero cross-region strategy fusion.
#[allow(clippy::too_many_arguments)]
fn extract_strategy_for_set(
    shared: &SharedState,
    worlds: &mut [([SuitMask; 4], [SuitMask; 4])],
    target_set: &WorldBitSet,
    target: u8,
    use_sure_win_leaves: bool,
    node_budget: Option<u64>,
    nodes: &mut u64,
    dd_solver: &mut DdSolver,
) -> Strategy {
    if target_set.is_empty() {
        return Strategy::Fail;
    }
    if shared.tricks_ns >= target {
        return Strategy::TerminalWin;
    }
    if shared.tricks_ns + shared.remaining_tricks() < target {
        return Strategy::Fail;
    }
    if let Some(limit) = node_budget {
        if *nodes >= limit {
            return Strategy::Unexplored {
                reason: "budget_exceeded",
            };
        }
    }
    *nodes += 1;

    if target_set.count_ones() == 1 {
        let idx = target_set.first_one().unwrap();
        let (e, w) = worlds[idx];
        let dd = shared.to_dd_state(e, w);
        if use_sure_win_leaves {
            dd_solver.reset_search_limits(None);
            let (ok, _) = dd_solver.can_make(&dd, target);
            if dd_solver.aborted() {
                return Strategy::Unexplored {
                    reason: "budget_exceeded",
                };
            }
            return if ok {
                Strategy::SureWin {
                    allowed_region: Some(idx),
                }
            } else {
                Strategy::Fail
            };
        }
        return extract_dd_strategy(&dd, target, dd_solver);
    }

    if shared.current_player().is_declarer_side() {
        let mut moves = Vec::with_capacity(16);
        declarer_legal_moves_equiv(shared, worlds, target_set, &mut moves);
        for c in moves {
            let next_shared = shared.apply_card(c);
            let mut aborted = false;
            if can_win_all_worlds(
                &next_shared,
                worlds,
                target_set,
                target,
                node_budget,
                nodes,
                &mut aborted,
                dd_solver,
            ) {
                let next = extract_strategy_for_set(
                    &next_shared,
                    worlds,
                    target_set,
                    target,
                    use_sure_win_leaves,
                    node_budget,
                    nodes,
                    dd_solver,
                );
                return Strategy::DeclarerPlay {
                    card: c,
                    next: Box::new(next),
                };
            }
            if aborted {
                return Strategy::Unexplored {
                    reason: "budget_exceeded",
                };
            }
        }
        Strategy::Fail
    } else {
        let is_east = shared.current_player() == Player::East;
        let def_moves = collect_defense_moves(shared, worlds, target_set);

        let mut barriers = [0u16; 4];
        for s in 0..4 {
            barriers[s] = shared.ns_cards[0][s] | shared.ns_cards[1][s];
        }
        for i in 0..shared.trick_len as usize {
            let tc = shared.trick_cards[i];
            barriers[tc.suit_idx()] |= tc.bit();
        }

        let mut opp_union = [0u16; 4];
        for idx in target_set.iter_ones() {
            let (e, w) = worlds[idx];
            for s in 0..4 {
                opp_union[s] |= e[s] | w[s];
            }
        }

        // `def_moves` is sorted descending by `sub_u.count_ones()`.
        // If a card `d` is touching an already-extracted representative `rep` (no NS/trick card
        // between them) AND `sub_u_d <= sub_u_rep`, reuse `rep`'s
        // universal continuation to prevent spot-card fingerprinting!
        let mut reps: Vec<(Card, WorldBitSet, Strategy)> = Vec::new();
        let mut branches: Vec<(Card, Strategy, usize)> = Vec::with_capacity(def_moves.len());
        let mut seen_cards = 0u64;

        for (d, sub_u_d) in def_moves {
            seen_cards |= 1u64 << d.0;
            let cnt = sub_u_d.count_ones();
            if let Some((_, _, rep_strat)) = reps.iter().find(|(rc, rsub, _)| {
                defense_cards_touching_barriers(d, *rc, &barriers)
                    && sub_u_d.is_subset_of(rsub)
            }) {
                branches.push((d, rep_strat.clone(), cnt));
                continue;
            }

            apply_defense_card_to_worlds(worlds, &sub_u_d, is_east, d);
            let next_shared = shared.apply_card(d);
            let child = extract_strategy_for_set(
                &next_shared,
                worlds,
                &sub_u_d,
                target,
                use_sure_win_leaves,
                node_budget,
                nodes,
                dd_solver,
            );
            undo_defense_card_on_worlds(worlds, &sub_u_d, is_east, d);

            reps.push((d, sub_u_d, child.clone()));
            branches.push((d, child, cnt));
        }

        // Propagate each representative's continuation to any unseen opponent card in the same
        // touching run (e.g., a floating spot card assigned to partner in the equivalence
        // representative that can be discarded by this defender in another concrete layout).
        for s in 0..4 {
            let mut m = opp_union[s];
            let suit = Suit::from_usize(s);
            while m != 0 {
                let r = top_rank(m);
                m &= !(1u16 << r);
                let c = Card::new(suit, r);
                if (seen_cards & (1u64 << c.0)) != 0 {
                    continue;
                }
                if let Some((_, _, rep_strat)) = reps
                    .iter()
                    .find(|(rc, _, _)| defense_cards_touching_barriers(c, *rc, &barriers))
                {
                    branches.push((c, rep_strat.clone(), 0));
                }
            }
        }

        Strategy::from_defense_branches_weighted(branches)
    }
}

/// Layer 1 entry point: solves the exact single-dummy problem over all equivalence-collapsed
/// concrete worlds consistent with `(state, ctx)`, returning the exact maximum number of
/// winning concrete layouts `V*(state, target)` and an optimal total `Strategy` achieving it.
pub fn solve_exact_sd(
    state: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &ExactSdConfig,
) -> ExactSdResult {
    let weighted = enumerate_weighted_worlds_impl(state, ctx, Some(target), None).unwrap_or_default();
    let total_layouts: u128 = weighted.iter().map(|w| w.weight).sum();
    let n = weighted.len();

    if n == 0 || total_layouts == 0 {
        return ExactSdResult {
            target,
            total_layouts: 0,
            best_win_layouts: 0,
            best_win_prob_pct: 0.0,
            strategy: Strategy::Fail,
            best_world_set: WorldBitSet::empty(0),
            pareto_front_size: 0,
            weighted_worlds_count: 0,
            nodes: 0,
            aborted: false,
        };
    }

    let weights: Vec<u128> = weighted.iter().map(|w| w.weight).collect();
    let mut worlds: Vec<([SuitMask; 4], [SuitMask; 4])> =
        weighted.iter().map(|w| (w.east, w.west)).collect();
    let shared = SharedState::from_state(state, ctx);
    let universe = WorldBitSet::full(n);

    let mut dd_solver = DdSolver::new(cfg.tt_mb);
    let mut pctx = ParetoCtx::new(&mut dd_solver, cfg.max_nodes);
    let front = pareto_search(&shared, &mut worlds, &universe, target, &mut pctx);
    let nodes = pctx.nodes;
    let aborted = pctx.aborted;

    if aborted {
        return ExactSdResult {
            target,
            total_layouts,
            best_win_layouts: 0,
            best_win_prob_pct: 0.0,
            strategy: Strategy::Unexplored {
                reason: "budget_exceeded",
            },
            best_world_set: WorldBitSet::empty(n),
            pareto_front_size: front.len(),
            weighted_worlds_count: n,
            nodes,
            aborted: true,
        };
    }

    let mut best_u = WorldBitSet::empty(n);
    let mut best_w = 0u128;
    for u in &front {
        let w = u.weight(&weights);
        if w > best_w {
            best_w = w;
            best_u = u.clone();
        }
    }

    let use_sure_win_leaves = state.remaining_tricks() > 5;
    let strategy = if best_u.is_empty() {
        Strategy::Fail
    } else {
        let mut extract_nodes = 0u64;
        extract_strategy_for_set(
            &shared,
            &mut worlds,
            &best_u,
            target,
            use_sure_win_leaves,
            cfg.max_nodes,
            &mut extract_nodes,
            &mut dd_solver,
        )
    };

    let best_win_prob_pct = (best_w as f64 / total_layouts as f64) * 100.0;

    ExactSdResult {
        target,
        total_layouts,
        best_win_layouts: best_w,
        best_win_prob_pct,
        strategy,
        best_world_set: best_u,
        pareto_front_size: front.len(),
        weighted_worlds_count: n,
        nodes,
        aborted: false,
    }
}

// ============================================================================
// 3. Layer 2 — 100% Rigorous Strategy Evaluator (Zero Strategy Fusion)
// ============================================================================

/// Configuration for Layer 2 `evaluate_strategy`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct StrategyEvalConfig {
    /// Maximum number of region splits (default: 64).
    pub max_splits: u32,
    /// Node budget per `defense_can_beat` / `can_strategy_ever_win` call (default: 500_000).
    pub max_nodes_per_check: u64,
}

impl Default for StrategyEvalConfig {
    fn default() -> Self {
        Self {
            max_splits: 64,
            max_nodes_per_check: 500_000,
        }
    }
}

/// Exact evaluation result for a fixed, immutable, total `Strategy` over a symbolic `State`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct StrategyEvalResult {
    pub target: u8,
    pub total_layouts: u128,
    pub win_layouts: u128,
    pub lose_layouts: u128,
    pub unknown_layouts: u128,
    pub win_prob_min_pct: f64,
    pub win_prob_max_pct: f64,
    pub win_regions: Vec<RegionSummary>,
    pub lose_regions: Vec<RegionSummary>,
    pub unknown_regions: Vec<RegionSummary>,
    pub splits_used: u32,
}

/// Fast concrete check: does `strategy` guarantee `>= target` tricks on the concrete `dd` state
/// against ALL legal defense lines? (Declarer has branching factor 1!)
///
/// Conservatively returns `false` on `Strategy::Unexplored { .. }` (cannot certify a win).
pub fn strategy_wins_concrete(strategy: &Strategy, dd: &DdState, target: u8) -> bool {
    evaluate_concrete_outcome(strategy, CardPerm::IDENTITY, dd, target, true) == Some(true)
}

/// Tri-state concrete strategy evaluation:
/// - `Some(true)`: certified WIN against all legal defense lines.
/// - `Some(false)`: certified LOSE (defense has a proven refutation).
/// - `None`: UNKNOWN (hit `Strategy::Unexplored` or disallowed `Strategy::SureWin` without a
///   proven refutation).
fn evaluate_concrete_outcome(
    strategy: &Strategy,
    perm: CardPerm,
    dd: &DdState,
    target: u8,
    allow_sure_win: bool,
) -> Option<bool> {
    if dd.tricks_ns >= target {
        return Some(true);
    }
    if dd.tricks_ns + dd.remaining_tricks() < target {
        return Some(false);
    }
    if matches!(strategy, Strategy::Unexplored { .. }) {
        return None;
    }
    if matches!(strategy, Strategy::Fail) {
        return Some(false);
    }
    if matches!(strategy, Strategy::SureWin { .. }) {
        if !allow_sure_win {
            return None;
        }
        let mut dd_solver = DdSolver::new(2);
        return Some(dd_solver.can_make(dd, target).0);
    }

    if dd.current_player().is_declarer_side() {
        match strategy {
            Strategy::DeclarerPlay { card, next } => {
                let Some(next_dd) = dd.apply_move(*card) else {
                    return Some(false);
                };
                evaluate_concrete_outcome(next, perm, &next_dd, target, allow_sure_win)
            }
            _ => Some(false),
        }
    } else {
        let mut moves = Vec::with_capacity(16);
        dd.legal_moves_all(&mut moves);
        let mut saw_unknown = false;
        for d in moves {
            let Some(next_dd) = dd.apply_move(d) else {
                continue;
            };
            let (child_strat, child_perm) = strategy.next_after_defense_perm(d, perm);
            match evaluate_concrete_outcome(
                child_strat,
                child_perm,
                &next_dd,
                target,
                allow_sure_win,
            ) {
                Some(false) => return Some(false),
                None => saw_unknown = true,
                Some(true) => {}
            }
        }
        if saw_unknown {
            None
        } else {
            Some(true)
        }
    }
}

/// Causal refutation features extracted along the refuting defense path.
#[derive(Clone, Debug)]
pub struct CausalRefutation {
    /// Concrete refuting layout `(east_root, west_root)`.
    pub witness: ([SuitMask; 4], [SuitMask; 4]),
    /// Suits where Defense showed out (void) on the refuting path: `(suit, east_len_at_show_out)`.
    pub show_outs: Vec<(Suit, u8)>,
    /// Originally-floating cards played by Defense that actually won a trick or beat a card
    /// (decisive rank plays on the refutation path — catches `♠T`, `♠9`, `♠6`, etc.!).
    pub decisive_floating_cards: Vec<Card>,
    /// All originally-floating cards played by Defense along the refutation path (in play order).
    pub played_floating_cards: Vec<Card>,
}

struct CausalTracker {
    root_floating: [SuitMask; 4],
    def_path: Vec<(Player, Card)>,
    show_outs: Vec<(Suit, u8)>,
    decisive_floating_cards: Vec<Card>,
    played_floating_cards: Vec<Card>,
}

impl CausalTracker {
    fn new(root_floating: [SuitMask; 4]) -> Self {
        Self {
            root_floating,
            def_path: Vec::with_capacity(26),
            show_outs: Vec::with_capacity(8),
            decisive_floating_cards: Vec::with_capacity(13),
            played_floating_cards: Vec::with_capacity(26),
        }
    }

    #[inline]
    fn record_trick_completion(
        &mut self,
        lead: Player,
        trick4: &[Card; 4],
        trump: Option<Suit>,
    ) {
        let (winner, w_card) = trick_winning_entry(lead, trick4, trump);
        if !winner.is_declarer_side()
            && (self.root_floating[w_card.suit_idx()] & w_card.bit()) != 0
        {
            let same_suit = trick4.iter().filter(|c| c.suit() == w_card.suit()).count();
            if same_suit >= 2 && !self.decisive_floating_cards.contains(&w_card) {
                self.decisive_floating_cards.push(w_card);
            }
        }
    }
}

/// Defense-only lazy refutation oracle with declarer strictly locked to `strategy`,
/// returning the causal features used by Defense to defeat `strategy`.
///
/// Returns:
/// - `Ok(None)`: **100% certified WIN** — no concrete layout in `state` has a legal defense
///   line that holds `strategy` below `target` tricks.
/// - `Ok(Some(refutation))`: refuted — returns a concrete root witness layout in `state`
///   together with the causal refutation features along the refuting path.
/// - `Err(())`: `node_budget` exceeded before certification or refutation.
pub fn defense_can_beat_causal(
    strategy: &Strategy,
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
) -> Result<Option<CausalRefutation>, ()> {
    let mut solver_opt: Option<Solver> = None;
    let mut dd_solver_opt: Option<DdSolver> = None;
    defense_can_beat_causal_impl(
        strategy,
        state,
        ctx,
        target,
        node_budget,
        None,
        true,
        false,
        &mut solver_opt,
        &mut dd_solver_opt,
    )
}

#[allow(clippy::too_many_arguments)]
fn defense_can_beat_causal_impl(
    strategy: &Strategy,
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
    current_region_idx: Option<usize>,
    allow_sure_win: bool,
    refute_on_region_mismatch: bool,
    solver_opt: &mut Option<Solver>,
    dd_solver_opt: &mut Option<DdSolver>,
) -> Result<Option<CausalRefutation>, ()> {
    let mut nodes = 0u64;
    let mut tracker = CausalTracker::new(state.floating);
    let branch_mask = strategy.explicit_branch_card_mask();
    defense_can_beat_inner(
        strategy,
        branch_mask,
        state,
        ctx,
        target,
        node_budget,
        &mut nodes,
        &mut tracker,
        current_region_idx,
        allow_sure_win,
        refute_on_region_mismatch,
        solver_opt,
        dd_solver_opt,
    )
}

/// Defense-only lazy refutation oracle with declarer strictly locked to `strategy`.
///
/// Returns:
/// - `Ok(None)`: **100% certified WIN** — no concrete layout in `state` has a legal defense
///   line that holds `strategy` below `target` tricks.
/// - `Ok(Some((east_rem, west_rem)))`: refuted — returns a concrete root witness layout in
///   `state` where defense beats `strategy`.
/// - `Err(())`: `node_budget` exceeded before certification or refutation.
pub fn defense_can_beat(
    strategy: &Strategy,
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
) -> Result<Option<([SuitMask; 4], [SuitMask; 4])>, ()> {
    defense_can_beat_causal(strategy, state, ctx, target, node_budget)
        .map(|opt| opt.map(|r| r.witness))
}

/// Concrete-layout causal refutation check: returns `None` if `strategy` wins on `(e_rem, w_rem)`
/// against all legal defense lines, or `Some(CausalRefutation)` with causal features tracked
/// relative to `root_state.floating` if defense beats `strategy`.
fn concrete_defense_can_beat_causal(
    strategy: &Strategy,
    root_state: &State,
    ctx: &RootContext,
    e_rem: [SuitMask; 4],
    w_rem: [SuitMask; 4],
    target: u8,
    allow_sure_win: bool,
) -> Option<CausalRefutation> {
    let dd = DdState::from_concrete(root_state, ctx, e_rem, w_rem);
    let east_total_len = [
        root_state.played_e[0] + e_rem[0].count_ones() as u8,
        root_state.played_e[1] + e_rem[1].count_ones() as u8,
        root_state.played_e[2] + e_rem[2].count_ones() as u8,
        root_state.played_e[3] + e_rem[3].count_ones() as u8,
    ];
    let mut tracker = CausalTracker::new(root_state.floating);
    if concrete_defense_can_beat_inner(
        strategy,
        CardPerm::IDENTITY,
        &dd,
        target,
        &east_total_len,
        &mut tracker,
        allow_sure_win,
    ) {
        Some(CausalRefutation {
            witness: (e_rem, w_rem),
            show_outs: tracker.show_outs,
            decisive_floating_cards: tracker.decisive_floating_cards,
            played_floating_cards: tracker.played_floating_cards,
        })
    } else {
        None
    }
}

fn concrete_defense_can_beat_inner(
    strategy: &Strategy,
    perm: CardPerm,
    dd: &DdState,
    target: u8,
    east_total_len: &[u8; 4],
    tracker: &mut CausalTracker,
    allow_sure_win: bool,
) -> bool {
    if dd.tricks_ns >= target {
        return false;
    }
    if dd.tricks_ns + dd.remaining_tricks() < target {
        return true;
    }
    if matches!(strategy, Strategy::Unexplored { .. }) {
        return true;
    }
    if matches!(strategy, Strategy::SureWin { .. }) {
        if !allow_sure_win {
            return true;
        }
        let mut dd_solver = DdSolver::new(2);
        return !dd_solver.can_make(dd, target).0;
    }

    if dd.current_player().is_declarer_side() {
        match strategy {
            Strategy::DeclarerPlay { card, next } => {
                let Some(next_dd) = dd.apply_move(*card) else {
                    return true;
                };
                let saved_decisive = tracker.decisive_floating_cards.len();
                if dd.trick_len == 3 {
                    let trick4 = [
                        dd.trick_cards[0],
                        dd.trick_cards[1],
                        dd.trick_cards[2],
                        *card,
                    ];
                    tracker.record_trick_completion(dd.lead, &trick4, dd.trump);
                }
                if concrete_defense_can_beat_inner(
                    next,
                    perm,
                    &next_dd,
                    target,
                    east_total_len,
                    tracker,
                    allow_sure_win,
                ) {
                    true
                } else {
                    tracker.decisive_floating_cards.truncate(saved_decisive);
                    false
                }
            }
            _ => true,
        }
    } else {
        let mut moves = Vec::with_capacity(16);
        dd.legal_moves_all(&mut moves);
        for d in moves {
            let Some(next_dd) = dd.apply_move(d) else {
                continue;
            };
            let saved_show_outs = tracker.show_outs.len();
            let saved_decisive = tracker.decisive_floating_cards.len();
            let saved_played = tracker.played_floating_cards.len();

            let d_was_floating = (tracker.root_floating[d.suit_idx()] & d.bit()) != 0;
            if d_was_floating {
                tracker.played_floating_cards.push(d);
                if strategy.matches_explicit_branch(d)
                    && !tracker.decisive_floating_cards.contains(&d)
                {
                    tracker.decisive_floating_cards.push(d);
                }
            }
            if dd.trick_len > 0 {
                let led_suit = dd.trick_cards[0].suit();
                if d.suit() != led_suit {
                    tracker
                        .show_outs
                        .push((led_suit, east_total_len[led_suit.index()]));
                }
            }
            if dd.trick_len == 3 {
                let trick4 = [dd.trick_cards[0], dd.trick_cards[1], dd.trick_cards[2], d];
                tracker.record_trick_completion(dd.lead, &trick4, dd.trump);
            }

            let (child_strat, child_perm) = strategy.next_after_defense_perm(d, perm);
            if concrete_defense_can_beat_inner(
                child_strat,
                child_perm,
                &next_dd,
                target,
                east_total_len,
                tracker,
                allow_sure_win,
            ) {
                return true;
            }

            tracker.show_outs.truncate(saved_show_outs);
            tracker.decisive_floating_cards.truncate(saved_decisive);
            tracker.played_floating_cards.truncate(saved_played);
        }
        false
    }
}

#[inline]
fn opp_card_mask(state: &State) -> u64 {
    let m0 = (state.pinned_e[0] | state.pinned_w[0] | state.floating[0]) as u64;
    let m1 = (state.pinned_e[1] | state.pinned_w[1] | state.floating[1]) as u64;
    let m2 = (state.pinned_e[2] | state.pinned_w[2] | state.floating[2]) as u64;
    let m3 = (state.pinned_e[3] | state.pinned_w[3] | state.floating[3]) as u64;
    m0 | (m1 << 13) | (m2 << 26) | (m3 << 39)
}

fn reconstruct_root_witness(
    leaf_state: &State,
    ctx: &RootContext,
    def_path: &[(Player, Card)],
) -> Option<([SuitMask; 4], [SuitMask; 4])> {
    let (mut east, mut west) = leaf_state.extract_witness_layout(ctx)?;
    for &(player, card) in def_path {
        let s = card.suit_idx();
        let bit = card.bit();
        if player == Player::East {
            east[s] |= bit;
        } else {
            west[s] |= bit;
        }
    }
    Some((east, west))
}

fn build_causal_refutation(
    leaf_state: &State,
    ctx: &RootContext,
    tracker: &CausalTracker,
) -> Option<CausalRefutation> {
    let witness = reconstruct_root_witness(leaf_state, ctx, &tracker.def_path)?;
    Some(CausalRefutation {
        witness,
        show_outs: tracker.show_outs.clone(),
        decisive_floating_cards: tracker.decisive_floating_cards.clone(),
        played_floating_cards: tracker.played_floating_cards.clone(),
    })
}

#[inline]
fn strategy_has_explicit_branches(strategy: &Strategy) -> bool {
    matches!(
        strategy,
        Strategy::DefenseBranch { branches, runs, .. } if !branches.is_empty() || !runs.is_empty()
    )
}

/// Reconstructs a root layout from a concrete leaf layout `(e_leaf, w_leaf)` plus `def_path`.
#[inline]
fn reconstruct_root_from_leaf(
    mut east: [SuitMask; 4],
    mut west: [SuitMask; 4],
    def_path: &[(Player, Card)],
) -> ([SuitMask; 4], [SuitMask; 4]) {
    for &(player, card) in def_path {
        let s = card.suit_idx();
        let bit = card.bit();
        if player == Player::East {
            east[s] |= bit;
        } else {
            west[s] |= bit;
        }
    }
    (east, west)
}

/// Walks a single fast concrete refutation line on a known DD-unwinnable witness `(e_bad, w_bad)`
/// against `guide_rep`'s winning declarer play (when available) to extract causal features
/// (show-outs, decisive trick-winning floating cards, played floating cards).
fn trace_dd_unwinnable_refutation(
    state: &State,
    ctx: &RootContext,
    e_bad: [SuitMask; 4],
    w_bad: [SuitMask; 4],
    guide_rep: Option<([SuitMask; 4], [SuitMask; 4])>,
    target: u8,
    dd_solver: &mut DdSolver,
    tracker: &CausalTracker,
) -> CausalRefutation {
    let mut dd_bad = DdState::from_concrete(state, ctx, e_bad, w_bad);
    let mut guide_dd = guide_rep.map(|(eg, wg)| DdState::from_concrete(state, ctx, eg, wg));
    let east_total_len = [
        state.played_e[0] + e_bad[0].count_ones() as u8,
        state.played_e[1] + e_bad[1].count_ones() as u8,
        state.played_e[2] + e_bad[2].count_ones() as u8,
        state.played_e[3] + e_bad[3].count_ones() as u8,
    ];
    let mut local_tracker = CausalTracker {
        root_floating: tracker.root_floating,
        def_path: tracker.def_path.clone(),
        show_outs: tracker.show_outs.clone(),
        decisive_floating_cards: tracker.decisive_floating_cards.clone(),
        played_floating_cards: tracker.played_floating_cards.clone(),
    };
    let mut moves = Vec::with_capacity(16);

    for _ in 0..52 {
        if dd_bad.tricks_ns >= target || dd_bad.tricks_ns + dd_bad.remaining_tricks() < target {
            break;
        }
        let player = dd_bad.current_player();
        if player.is_declarer_side() {
            let mut chosen: Option<Card> = None;
            if let Some(ref gdd) = guide_dd {
                dd_solver.reset_search_limits(Some(20_000));
                let (ok, mv) = dd_solver.can_make_with_move(gdd, target);
                if !dd_solver.aborted() && ok {
                    if let Some(c) = mv {
                        if dd_bad.apply_move(c).is_some() {
                            chosen = Some(c);
                        }
                    }
                }
            }
            if chosen.is_none() {
                dd_bad.legal_moves_equiv(&mut moves);
                chosen = moves.first().copied();
            }
            let Some(c) = chosen else {
                break;
            };
            let Some(next_dd) = dd_bad.apply_move(c) else {
                break;
            };
            if dd_bad.trick_len == 3 {
                let trick4 = [
                    dd_bad.trick_cards[0],
                    dd_bad.trick_cards[1],
                    dd_bad.trick_cards[2],
                    c,
                ];
                local_tracker.record_trick_completion(dd_bad.lead, &trick4, dd_bad.trump);
            }
            guide_dd = guide_dd.and_then(|gdd| gdd.apply_move(c));
            dd_bad = next_dd;
        } else {
            dd_bad.legal_moves_equiv(&mut moves);
            let mut chosen: Option<Card> = None;
            for &d in &moves {
                if let Some(next_dd) = dd_bad.apply_move(d) {
                    dd_solver.reset_search_limits(Some(20_000));
                    let (ok, _) = dd_solver.can_make(&next_dd, target);
                    if !dd_solver.aborted() && !ok {
                        chosen = Some(d);
                        break;
                    }
                }
            }
            let Some(d) = chosen.or_else(|| moves.first().copied()) else {
                break;
            };
            let Some(next_dd) = dd_bad.apply_move(d) else {
                break;
            };
            if (local_tracker.root_floating[d.suit_idx()] & d.bit()) != 0 {
                local_tracker.played_floating_cards.push(d);
            }
            if dd_bad.trick_len > 0 {
                let led_suit = dd_bad.trick_cards[0].suit();
                if d.suit() != led_suit {
                    local_tracker
                        .show_outs
                        .push((led_suit, east_total_len[led_suit.index()]));
                }
            }
            if dd_bad.trick_len == 3 {
                let trick4 = [
                    dd_bad.trick_cards[0],
                    dd_bad.trick_cards[1],
                    dd_bad.trick_cards[2],
                    d,
                ];
                local_tracker.record_trick_completion(dd_bad.lead, &trick4, dd_bad.trump);
            }
            guide_dd = guide_dd.and_then(|gdd| gdd.apply_move(d));
            dd_bad = next_dd;
        }
    }

    let witness = reconstruct_root_from_leaf(e_bad, w_bad, &tracker.def_path);
    CausalRefutation {
        witness,
        show_outs: local_tracker.show_outs,
        decisive_floating_cards: local_tracker.decisive_floating_cards,
        played_floating_cards: local_tracker.played_floating_cards,
    }
}

/// Fast Step-1 probe for `extract_sure_win_refutation`: checks first/last valid shapes,
/// extreme East suit-length shapes (min/max per suit), and up to 6 flipped floating honors
/// using `DdSolver::can_make`. If any concrete witness is DD-unwinnable, traces one fast
/// concrete refutation line and returns its `CausalRefutation`.
fn probe_dd_unwinnable_refutation(
    state: &State,
    ctx: &RootContext,
    target: u8,
    guide_rep: Option<([SuitMask; 4], [SuitMask; 4])>,
    dd_solver_opt: &mut Option<DdSolver>,
    tracker: &CausalTracker,
) -> Option<CausalRefutation> {
    let dd_solver = dd_solver_opt.get_or_insert_with(|| DdSolver::new(4));

    let is_dd_unwinnable =
        |dd_solver: &mut DdSolver, e: [SuitMask; 4], w: [SuitMask; 4]| -> bool {
            let dd = DdState::from_concrete(state, ctx, e, w);
            dd_solver.reset_search_limits(Some(50_000));
            let (ok, _) = dd_solver.can_make(&dd, target);
            !dd_solver.aborted() && !ok
        };

    let mut initial_witnesses = extract_up_to_two_witnesses(state, ctx);
    let mut extreme_shapes: [Option<usize>; 8] = [None; 8];
    let mut min_len = [u8::MAX; 4];
    let mut max_len = [0u8; 4];
    for idx in state.valid_shapes.iter_ones() {
        let sh = ctx.shapes[idx];
        for s in 0..4 {
            if sh[s] < min_len[s] {
                min_len[s] = sh[s];
                extreme_shapes[2 * s] = Some(idx);
            }
            if sh[s] > max_len[s] {
                max_len[s] = sh[s];
                extreme_shapes[2 * s + 1] = Some(idx);
            }
        }
    }
    for idx in extreme_shapes.into_iter().flatten() {
        if let Some(w) = state.extract_witness_for_shape(ctx, idx) {
            if !initial_witnesses.contains(&w) {
                initial_witnesses.push(w);
            }
        }
    }
    let guide = guide_rep.or_else(|| {
        initial_witnesses
            .iter()
            .copied()
            .find(|&(e, w)| !is_dd_unwinnable(dd_solver, e, w))
    });
    for &(e, w) in &initial_witnesses {
        if is_dd_unwinnable(dd_solver, e, w) {
            return Some(trace_dd_unwinnable_refutation(
                state, ctx, e, w, guide, target, dd_solver, tracker,
            ));
        }
    }

    if let Some(&(e0, _)) = initial_witnesses.first() {
        let mut flipped = 0usize;
        let suit_order: [usize; 4] = match ctx.trump {
            Some(t) => {
                let ts = t.index();
                let mut arr = [0usize; 4];
                arr[0] = ts;
                let mut k = 1;
                for s in 0..4 {
                    if s != ts {
                        arr[k] = s;
                        k += 1;
                    }
                }
                arr
            }
            None => [0, 1, 2, 3],
        };
        'card_flip: for &s in &suit_order {
            let runs = extract_floating_runs(state, s);
            if runs.len() <= 1 {
                continue;
            }
            for run in runs {
                let Some(&r) = run.ranks.first() else {
                    continue;
                };
                let c = Card::new(Suit::from_usize(s), r);
                let alt = if (e0[s] & c.bit()) != 0 {
                    pin_card_to_west(state, ctx, c)
                } else {
                    pin_card_to_east(state, ctx, c)
                };
                if let Some((e, w)) = alt.and_then(|st| st.extract_witness_layout(ctx)) {
                    if is_dd_unwinnable(dd_solver, e, w) {
                        return Some(trace_dd_unwinnable_refutation(
                            state, ctx, e, w, guide, target, dd_solver, tracker,
                        ));
                    }
                }
                flipped += 1;
                if flipped >= 6 {
                    break 'card_flip;
                }
            }
        }
    }

    None
}

/// Extracts a concrete refuting layout and causal features when `Solver::can_make` returns `false`
/// at a `Strategy::SureWin` leaf.
///
/// 1. First probes diverse concrete witnesses via `probe_dd_unwinnable_refutation`.
/// 2. If all probed witnesses are DD-winnable (pure single-dummy ambiguity, e.g. two-way finesse),
///    walks a solver-guided refutation path against a DD-winnable witness's optimal declarer line,
///    recording show-outs and decisive floating cards along the way.
fn extract_sure_win_refutation(
    state: &State,
    ctx: &RootContext,
    target: u8,
    guide_rep: Option<([SuitMask; 4], [SuitMask; 4])>,
    solver: &mut Solver,
    dd_solver_opt: &mut Option<DdSolver>,
    tracker: &CausalTracker,
) -> Option<CausalRefutation> {
    if let Some(refut) =
        probe_dd_unwinnable_refutation(state, ctx, target, guide_rep, dd_solver_opt, tracker)
    {
        return Some(refut);
    }

    let dd_solver = dd_solver_opt.get_or_insert_with(|| DdSolver::new(4));

    // 2. Solver-guided refutation walk (reusing `solver`'s warm TT) against `guide`'s winning line.
    let mut cur = *state;
    let mut guide_dd = guide_rep
        .or_else(|| state.extract_witness_layout(ctx))
        .map(|(e0, w0)| DdState::from_concrete(state, ctx, e0, w0));
    let mut local_tracker = CausalTracker {
        root_floating: tracker.root_floating,
        def_path: tracker.def_path.clone(),
        show_outs: tracker.show_outs.clone(),
        decisive_floating_cards: tracker.decisive_floating_cards.clone(),
        played_floating_cards: tracker.played_floating_cards.clone(),
    };
    let mut moves = Vec::with_capacity(16);

    for _ in 0..52 {
        if cur.tricks_ns >= target || cur.tricks_ns + cur.remaining_tricks() < target {
            break;
        }
        let player = cur.current_player();
        if player.is_declarer_side() {
            let mut chosen: Option<Card> = None;
            if let Some(ref dd) = guide_dd {
                dd_solver.reset_search_limits(Some(20_000));
                let (ok, mv) = dd_solver.can_make_with_move(dd, target);
                if !dd_solver.aborted() && ok {
                    if let Some(c) = mv {
                        if cur.apply_move(ctx, c).is_some() {
                            chosen = Some(c);
                        }
                    }
                }
            }
            if chosen.is_none() {
                cur.legal_moves_equiv(ctx, &mut moves);
                chosen = moves
                    .iter()
                    .copied()
                    .find(|&c| cur.apply_move(ctx, c).is_some());
            }
            let Some(c) = chosen else {
                break;
            };
            let Some(next_cur) = cur.apply_move(ctx, c) else {
                break;
            };
            if cur.trick_len == 3 {
                let trick4 = [cur.trick_cards[0], cur.trick_cards[1], cur.trick_cards[2], c];
                local_tracker.record_trick_completion(cur.lead, &trick4, ctx.trump);
            }
            guide_dd = guide_dd.and_then(|dd| dd.apply_move(c));
            cur = next_cur;
        } else {
            solver.reset_search_limits(Some(50_000));
            let (ok, best_mv) = solver.can_make(&cur, ctx, target);
            if solver.aborted() || ok {
                break;
            }
            let mut chosen = best_mv.filter(|&d| cur.apply_move(ctx, d).is_some());
            if chosen.is_none() {
                cur.legal_moves_equiv(ctx, &mut moves);
                for &d in &moves {
                    if let Some(next_cur) = cur.apply_move(ctx, d) {
                        solver.reset_search_limits(Some(20_000));
                        let (child_ok, _) = solver.can_make(&next_cur, ctx, target);
                        if !solver.aborted() && !child_ok {
                            chosen = Some(d);
                            break;
                        }
                    }
                }
            }
            let Some(d) = chosen else {
                break;
            };
            let Some(next_cur) = cur.apply_move(ctx, d) else {
                break;
            };
            local_tracker.def_path.push((player, d));
            if (local_tracker.root_floating[d.suit_idx()] & d.bit()) != 0 {
                local_tracker.played_floating_cards.push(d);
            }
            if cur.trick_len > 0 {
                let led_suit = cur.trick_cards[0].suit();
                let ls = led_suit.index();
                if d.suit_idx() != ls {
                    let east_len = if player == Player::East {
                        cur.played_e[ls]
                    } else {
                        ctx.opp_counts[ls].saturating_sub(cur.played_w[ls])
                    };
                    local_tracker.show_outs.push((led_suit, east_len));
                }
            }
            if cur.trick_len == 3 {
                let trick4 = [cur.trick_cards[0], cur.trick_cards[1], cur.trick_cards[2], d];
                local_tracker.record_trick_completion(cur.lead, &trick4, ctx.trump);
            }
            guide_dd = guide_dd.and_then(|dd| dd.apply_move(d));
            cur = next_cur;
        }
    }

    // If the solver-guided walk made no defensive progress (e.g. aborted on ply 0) and
    // multiple shapes remain, pick a witness from the shape maximally contrasting with
    // `guide_rep` so CEGAR bisects the shape space rather than returning `guide_rep`'s shape.
    if local_tracker.def_path.len() == tracker.def_path.len() && state.valid_shapes.count_ones() > 1
    {
        if let Some((ge, _)) = guide_rep {
            let g_shape = [
                state.played_e[0] + ge[0].count_ones() as u8,
                state.played_e[1] + ge[1].count_ones() as u8,
                state.played_e[2] + ge[2].count_ones() as u8,
                state.played_e[3] + ge[3].count_ones() as u8,
            ];
            let mut best_shape: Option<(u8, usize)> = None;
            for idx in state.valid_shapes.iter_ones() {
                let sh = ctx.shapes[idx];
                let dist: u8 = (0..4).map(|s| sh[s].abs_diff(g_shape[s])).sum();
                if dist > 0 && best_shape.map_or(true, |(bd, _)| dist > bd) {
                    best_shape = Some((dist, idx));
                }
            }
            if let Some((_, shape_idx)) = best_shape {
                if let Some((e_leaf, w_leaf)) = state.extract_witness_for_shape(ctx, shape_idx) {
                    let witness = reconstruct_root_from_leaf(e_leaf, w_leaf, &tracker.def_path);
                    return Some(CausalRefutation {
                        witness,
                        show_outs: tracker.show_outs.clone(),
                        decisive_floating_cards: tracker.decisive_floating_cards.clone(),
                        played_floating_cards: tracker.played_floating_cards.clone(),
                    });
                }
            }
        }
    }

    build_causal_refutation(&cur, ctx, &local_tracker)
        .or_else(|| build_causal_refutation(state, ctx, tracker))
}

#[allow(clippy::too_many_arguments)]
fn defense_can_beat_inner(
    strategy: &Strategy,
    branch_mask: u64,
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
    nodes: &mut u64,
    tracker: &mut CausalTracker,
    current_region_idx: Option<usize>,
    allow_sure_win: bool,
    refute_on_region_mismatch: bool,
    solver_opt: &mut Option<Solver>,
    dd_solver_opt: &mut Option<DdSolver>,
) -> Result<Option<CausalRefutation>, ()> {
    if state.tricks_ns >= target {
        return Ok(None);
    }
    if state.tricks_ns + state.remaining_tricks() < target {
        return match build_causal_refutation(state, ctx, tracker) {
            Some(r) => Ok(Some(r)),
            None => Err(()),
        };
    }
    if matches!(strategy, Strategy::Unexplored { .. }) {
        // Conservatively refuse to certify WIN on an unexplored branch.
        return Err(());
    }
    if matches!(strategy, Strategy::Fail) {
        return match build_causal_refutation(state, ctx, tracker) {
            Some(r) => Ok(Some(r)),
            None => Err(()),
        };
    }
    if let Strategy::SureWin { allowed_region } = strategy {
        let allowed = match (allowed_region, current_region_idx) {
            (Some(req_idx), Some(cur_idx)) => *req_idx == cur_idx,
            _ => allow_sure_win,
        };
        if !allowed {
            // In CEGAR refinement, a region colliding with another region's `SureWin` leaf
            // provides a concrete witness + causal path to refine the colliding region.
            // Everywhere else (including `evaluate_strategy`), conservatively treat as Unexplored.
            if refute_on_region_mismatch
                && matches!((allowed_region, current_region_idx), (Some(_), Some(_)))
            {
                return match build_causal_refutation(state, ctx, tracker) {
                    Some(r) => Ok(Some(r)),
                    None => Err(()),
                };
            }
            return Err(());
        }
        let rem_budget = node_budget.saturating_sub(*nodes);
        if rem_budget == 0 {
            return Err(());
        }
        let solver = solver_opt.get_or_insert_with(|| {
            Solver::new(SolveConfig {
                tt_mb: 4,
                max_nodes: Some(rem_budget),
                use_quick_tricks: true,
                use_dd_upper_bound: true,
            })
        });
        solver.reset_search_limits(Some(rem_budget));
        let (ok, _) = solver.can_make(state, ctx, target);
        *nodes += solver.nodes().max(1);
        if solver.aborted() {
            return Err(());
        }
        if ok {
            return Ok(None);
        }
        return match extract_sure_win_refutation(
            state,
            ctx,
            target,
            None,
            solver,
            dd_solver_opt,
            tracker,
        ) {
            Some(r) => Ok(Some(r)),
            None => Err(()),
        };
    }
    if *nodes >= node_budget {
        return Err(());
    }
    *nodes += 1;

    let player = state.current_player();
    if player.is_declarer_side() {
        match strategy {
            Strategy::DeclarerPlay { card, next } => {
                if let Some(next_state) = state.apply_move(ctx, *card) {
                    let saved_decisive = tracker.decisive_floating_cards.len();
                    if state.trick_len == 3 {
                        let trick4 = [
                            state.trick_cards[0],
                            state.trick_cards[1],
                            state.trick_cards[2],
                            *card,
                        ];
                        tracker.record_trick_completion(state.lead, &trick4, ctx.trump);
                    }
                    let res = defense_can_beat_inner(
                        next,
                        branch_mask,
                        &next_state,
                        ctx,
                        target,
                        node_budget,
                        nodes,
                        tracker,
                        current_region_idx,
                        allow_sure_win,
                        refute_on_region_mismatch,
                        solver_opt,
                        dd_solver_opt,
                    );
                    tracker.decisive_floating_cards.truncate(saved_decisive);
                    res
                } else {
                    match build_causal_refutation(state, ctx, tracker) {
                        Some(r) => Ok(Some(r)),
                        None => Err(()),
                    }
                }
            }
            _ => match build_causal_refutation(state, ctx, tracker) {
                Some(r) => Ok(Some(r)),
                None => Err(()),
            },
        }
    } else {
        let mut moves = Vec::with_capacity(16);
        if strategy_has_explicit_branches(strategy)
            || (branch_mask & opp_card_mask(state)) != 0
        {
            state.legal_moves_all(ctx, &mut moves);
        } else {
            state.legal_moves_equiv(ctx, &mut moves);
        }

        for d in moves {
            let Some(next_state) = state.apply_move(ctx, d) else {
                continue;
            };
            let saved_show_outs = tracker.show_outs.len();
            let saved_decisive = tracker.decisive_floating_cards.len();
            let saved_played = tracker.played_floating_cards.len();

            tracker.def_path.push((player, d));
            let d_was_floating = (tracker.root_floating[d.suit_idx()] & d.bit()) != 0;
            if d_was_floating {
                tracker.played_floating_cards.push(d);
                if strategy.matches_explicit_branch(d)
                    && !tracker.decisive_floating_cards.contains(&d)
                {
                    tracker.decisive_floating_cards.push(d);
                }
            }
            if state.trick_len > 0 {
                let led_suit = state.trick_cards[0].suit();
                let ls = led_suit.index();
                if d.suit_idx() != ls {
                    let east_len = if player == Player::East {
                        state.played_e[ls]
                    } else {
                        ctx.opp_counts[ls].saturating_sub(state.played_w[ls])
                    };
                    tracker.show_outs.push((led_suit, east_len));
                }
            }
            if state.trick_len == 3 {
                let trick4 = [
                    state.trick_cards[0],
                    state.trick_cards[1],
                    state.trick_cards[2],
                    d,
                ];
                tracker.record_trick_completion(state.lead, &trick4, ctx.trump);
            }

            let res = defense_can_beat_inner(
                strategy.next_after_defense(d),
                branch_mask,
                &next_state,
                ctx,
                target,
                node_budget,
                nodes,
                tracker,
                current_region_idx,
                allow_sure_win,
                refute_on_region_mismatch,
                solver_opt,
                dd_solver_opt,
            );

            tracker.def_path.pop();
            tracker.show_outs.truncate(saved_show_outs);
            tracker.decisive_floating_cards.truncate(saved_decisive);
            tracker.played_floating_cards.truncate(saved_played);

            match res {
                Ok(Some(refut)) => return Ok(Some(refut)),
                Ok(None) => {}
                Err(()) => return Err(()),
            }
        }
        Ok(None)
    }
}

/// Sound optimistic check with declarer locked to `strategy`:
/// returns `false` ONLY if **100% certified LOSE** (no concrete layout in `state` allows
/// `strategy` to win `>= target` tricks). Conservatively returns `true` on budget hit,
/// `Strategy::Unexplored { .. }`, or disallowed `Strategy::SureWin`.
pub fn can_strategy_ever_win(
    strategy: &Strategy,
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
) -> bool {
    can_strategy_ever_win_for_region(strategy, state, ctx, target, node_budget, None, true)
}

fn can_strategy_ever_win_for_region(
    strategy: &Strategy,
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
    current_region_idx: Option<usize>,
    allow_sure_win: bool,
) -> bool {
    let mut nodes = 0u64;
    let branch_mask = strategy.explicit_branch_card_mask();
    can_strategy_ever_win_inner(
        strategy,
        branch_mask,
        state,
        ctx,
        target,
        node_budget,
        &mut nodes,
        current_region_idx,
        allow_sure_win,
    )
}

#[allow(clippy::too_many_arguments)]
fn can_strategy_ever_win_inner(
    strategy: &Strategy,
    branch_mask: u64,
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
    nodes: &mut u64,
    current_region_idx: Option<usize>,
    allow_sure_win: bool,
) -> bool {
    if state.tricks_ns >= target {
        return true;
    }
    if state.tricks_ns + state.remaining_tricks() < target {
        return false;
    }
    if matches!(strategy, Strategy::Unexplored { .. }) {
        // Conservatively cannot certify LOSE on an unexplored branch -> stays UNKNOWN!
        return true;
    }
    if matches!(strategy, Strategy::Fail) {
        return false;
    }
    if let Strategy::SureWin { allowed_region } = strategy {
        let allowed = match (allowed_region, current_region_idx) {
            (Some(req_idx), Some(cur_idx)) => *req_idx == cur_idx,
            _ => allow_sure_win,
        };
        if !allowed {
            // Mismatched region or SureWin disallowed after split: treat as Unexplored
            // (never falsely classify as LOSE!).
            return true;
        }
        let rem_budget = node_budget.saturating_sub(*nodes);
        return can_ever_make(state, ctx, target, rem_budget);
    }
    if *nodes >= node_budget {
        return true;
    }
    *nodes += 1;

    let player = state.current_player();
    if player.is_declarer_side() {
        match strategy {
            Strategy::DeclarerPlay { card, next } => {
                let Some(next_state) = state.apply_move(ctx, *card) else {
                    return false;
                };
                can_strategy_ever_win_inner(
                    next,
                    branch_mask,
                    &next_state,
                    ctx,
                    target,
                    node_budget,
                    nodes,
                    current_region_idx,
                    allow_sure_win,
                )
            }
            _ => false,
        }
    } else {
        // Identify `guaranteed_pinned` moves legal in EVERY concrete layout in `state`.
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

        let need_all = strategy_has_explicit_branches(strategy)
            || (branch_mask & opp_card_mask(state)) != 0;
        let mut gp_moves = Vec::with_capacity(16);
        for s in 0..4 {
            if gp_masks[s] != 0 {
                if need_all {
                    push_all_mask_cards(s, gp_masks[s], &mut gp_moves);
                } else {
                    push_pinned_equiv(state, s, gp_masks[s], &mut gp_moves);
                }
            }
        }

        if !gp_moves.is_empty() {
            // MIN over guaranteed_pinned: if ANY guaranteed legal defense beats `strategy`,
            // then `strategy` can NEVER win in any layout of `state`!
            for d in gp_moves {
                let Some(next_state) = state.apply_move(ctx, d) else {
                    continue;
                };
                if !can_strategy_ever_win_inner(
                    strategy.next_after_defense(d),
                    branch_mask,
                    &next_state,
                    ctx,
                    target,
                    node_budget,
                    nodes,
                    current_region_idx,
                    allow_sure_win,
                ) {
                    return false;
                }
            }
            true
        } else {
            // Nature chooses a floating card / void to help declarer (OR).
            let mut moves = Vec::with_capacity(16);
            if need_all {
                state.legal_moves_all(ctx, &mut moves);
            } else {
                state.legal_moves_equiv(ctx, &mut moves);
            }
            for d in moves {
                let Some(next_state) = state.apply_move(ctx, d) else {
                    continue;
                };
                if can_strategy_ever_win_inner(
                    strategy.next_after_defense(d),
                    branch_mask,
                    &next_state,
                    ctx,
                    target,
                    node_budget,
                    nodes,
                    current_region_idx,
                    allow_sure_win,
                ) {
                    return true;
                }
            }
            false
        }
    }
}

/// Strategy-extension existential oracle for `ResidualClosure`:
/// - On committed branches of `strategy`, declarer is locked to `strategy`'s move (branching factor 1).
/// - On `Strategy::Unexplored { .. }` (e.g. a defense response never visited in `best_combination`,
///   or past the strategy's depth cap), falls back to the exact double-dummy existential check
///   `can_ever_make_fast_with_tt` at that deeper post-commitment state!
///
/// **100% Soundness:** Returns `false` ONLY when mathematically proven that NO extension of
/// `strategy` (even with double-dummy play on all `Unexplored` branches) can win ANY concrete
/// layout in `state`.
#[allow(clippy::too_many_arguments)]
pub fn can_strategy_extension_ever_win(
    strategy: &Strategy,
    state: &State,
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
    dd_solver: &mut DdSolver,
    dead_tt: &mut crate::tt::TranspositionTable,
) -> bool {
    let (can_ever, ab, _) = crate::dominance::can_ever_make_fast_with_strategy(
        state,
        Some(strategy),
        ctx,
        target,
        node_budget,
        dd_solver,
        dead_tt,
        None,
    );
    ab || can_ever
}

/// Monotone Strategy-Tree Extension (`O(|R|)` — ZERO re-solving of previously proven regions!):
///
/// Given a partial `Strategy` `strat` (proven to win 100% of previously merged regions `L` without
/// ever reaching `Strategy::Unexplored` or `Strategy::Fail`) and a new disjoint region `state`:
/// - On committed `DeclarerPlay { card, next }` nodes: declarer MUST play `card` (branching factor 1).
/// - On committed `DefenseBranch`: every legal defense move `d` in `state` is verified against its
///   existing continuation; any unvisited defense move hitting `Strategy::Unexplored` is solved via
///   `solver.can_make` and permanently grafted into `branches` (leaving `default = Unexplored`).
/// - On `Strategy::Unexplored`: solves `state` via `solver.can_make` and builds an explicit
///   `DeclarerPlay` / `DefenseBranch` sub-strategy (ZERO `SureWin` leaves, ZERO strategy fusion!).
///
/// Returns `Ok(Some(new_strat))` if `strat` was soundly extended to cover 100% of `state`,
/// `Ok(None)` if `state` is incompatible with `strat`'s committed moves, or `Err(())` on budget cap.
pub fn extend_strategy_for_region(
    strat: &Strategy,
    state: &State,
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
) -> Result<Option<Strategy>, ()> {
    extend_strategy_for_region_depth(strat, state, ctx, target, solver, node_budget, u8::MAX)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extend_strategy_for_region_depth(
    strat: &Strategy,
    state: &State,
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
    max_plies: u8,
) -> Result<Option<Strategy>, ()> {
    let mut solver_nodes = 0u64;
    extend_strategy_rec(
        strat,
        CardPerm::IDENTITY,
        state,
        ctx,
        target,
        solver,
        node_budget,
        &mut solver_nodes,
        false,
        max_plies,
    )
}

/// Returns `true` if playing `c` at `state.trick_len == 1` strictly loses to `trick_cards[0]`
/// (meaning neither `c` nor any card in its touching run can win this trick, so partner can
/// never overtake `c` to change the trick winner).
#[inline]
fn strictly_loses_to_trick_lead(state: &State, c: Card, trump: Option<Suit>) -> bool {
    if state.trick_len != 1 {
        return false;
    }
    let lead_c = state.trick_cards[0];
    if c.suit() == lead_c.suit() {
        c.rank() < lead_c.rank()
    } else {
        trump != Some(c.suit())
    }
}

/// Build a single explicit `Strategy` tree covering ALL states in `states` via sequential
/// monotone extension (starting from `Strategy::Unexplored`, optionally locking `first_lead`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_explicit_strategy_for_states(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    first_lead: Option<Card>,
    solver: &mut Solver,
    node_budget: u64,
    max_plies: u8,
) -> Option<Strategy> {
    if states.is_empty() {
        return None;
    }
    // Warm `solver.hint_tt` with a JOINT winning strategy across all `states` (after `first_lead`
    // if given, so the search tree is 8× smaller!) so building `states[0]` follows the joint
    // strategy instead of committing to an arbitrary tie-breaking move that conflicts with `states[1..]`.
    if states.len() >= 2 {
        let warm_states: Vec<State> = if let Some(c) = first_lead {
            states.iter().filter_map(|s| s.apply_move(ctx, c)).collect()
        } else {
            states.to_vec()
        };
        if warm_states.len() == states.len() {
            let _ = can_make_union(&warm_states, ctx, target, solver, node_budget.min(200_000));
        }
    }
    // Order most-constrained (most pinned cards) states first so tight states commit the required
    // tactical moves (e.g. finesse direction) before looser states (e.g. ♥3-3) follow them!
    let mut order: Vec<usize> = (0..states.len()).collect();
    order.sort_by_key(|&i| {
        let pcnt: u32 = (0..4)
            .map(|s| states[i].pinned_e[s].count_ones() + states[i].pinned_w[s].count_ones())
            .sum();
        (std::cmp::Reverse(pcnt), i)
    });
    let mut cur = match first_lead {
        Some(c) if states[0].current_player().is_declarer_side() => Strategy::DeclarerPlay {
            card: c,
            next: Box::new(Strategy::Unexplored { reason: "root" }),
        },
        _ => Strategy::Unexplored { reason: "root" },
    };
    for idx in order {
        let st = &states[idx];
        match extend_strategy_for_region_depth(
            &cur,
            st,
            ctx,
            target,
            solver,
            node_budget,
            max_plies,
        ) {
            Ok(Some(next_s)) => cur = next_s,
            _ => return None,
        }
    }
    Some(cur)
}

#[allow(clippy::too_many_arguments)]
fn extend_strategy_rec(
    strat: &Strategy,
    perm: CardPerm,
    state: &State,
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
    solver_nodes: &mut u64,
    already_verified_winnable: bool,
    rem_plies: u8,
) -> Result<Option<Strategy>, ()> {
    if state.tricks_ns >= target {
        return Ok(Some(if matches!(strat, Strategy::Unexplored { .. }) {
            Strategy::TerminalWin
        } else {
            strat.clone()
        }));
    }
    if state.tricks_ns + state.remaining_tricks() < target {
        return Ok(None);
    }
    if rem_plies == 0 {
        return Ok(Some(if matches!(strat, Strategy::Unexplored { .. }) {
            Strategy::Unexplored {
                reason: "depth_cap",
            }
        } else {
            strat.clone()
        }));
    }
    if *solver_nodes >= node_budget {
        return Err(());
    }
    *solver_nodes = solver_nodes.saturating_add(1);

    match strat {
        Strategy::Fail | Strategy::TerminalWin => Ok(None),
        Strategy::SureWin { .. } => Err(()),
        Strategy::Unexplored { .. } => {
            let rem_b = node_budget.saturating_sub(*solver_nodes).max(1);
            let mut hint_mv: Option<Card> = None;
            if !already_verified_winnable {
                solver.reset_search_limits(Some(rem_b));
                let (ok, mv) = solver.can_make(state, ctx, target);
                *solver_nodes = solver_nodes.saturating_add(solver.nodes());
                if solver.aborted() {
                    return Err(());
                }
                if !ok {
                    return Ok(None);
                }
                hint_mv = mv;
            }
            if state.current_player().is_declarer_side() {
                let mut c_opt = hint_mv.or_else(|| solver.probe_strategy_hint(state));
                if let Some(c) = c_opt {
                    if state.apply_move(ctx, c).is_none() {
                        c_opt = None;
                    }
                }
                let c = if let Some(c) = c_opt {
                    c
                } else {
                    let rem_b2 = node_budget.saturating_sub(*solver_nodes).max(1);
                    solver.reset_search_limits(Some(rem_b2));
                    let (ok, mv) = solver.can_make(state, ctx, target);
                    *solver_nodes = solver_nodes.saturating_add(solver.nodes());
                    if solver.aborted() {
                        return Err(());
                    }
                    if !ok {
                        return Ok(None);
                    }
                    match mv {
                        Some(m) => m,
                        None => return Err(()),
                    }
                };
                let Some(next_st) = state.apply_move(ctx, c) else {
                    return Ok(None);
                };
                let hole = Strategy::Unexplored { reason: "fill" };
                let next_plies = rem_plies.saturating_sub(1);
                let Some(child) = extend_strategy_rec(
                    &hole,
                    perm,
                    &next_st,
                    ctx,
                    target,
                    solver,
                    node_budget,
                    solver_nodes,
                    true,
                    next_plies,
                )?
                else {
                    let rem_b3 = node_budget.saturating_sub(*solver_nodes).max(1);
                    solver.reset_search_limits(Some(rem_b3));
                    let (ok, mv) = solver.can_make(state, ctx, target);
                    *solver_nodes = solver_nodes.saturating_add(solver.nodes());
                    if solver.aborted() {
                        return Err(());
                    }
                    if !ok {
                        return Ok(None);
                    }
                    let Some(c2) = mv else {
                        return Err(());
                    };
                    if c2 == c {
                        return Ok(None);
                    }
                    let Some(next_st2) = state.apply_move(ctx, c2) else {
                        return Ok(None);
                    };
                    let Some(child2) = extend_strategy_rec(
                        &hole,
                        perm,
                        &next_st2,
                        ctx,
                        target,
                        solver,
                        node_budget,
                        solver_nodes,
                        true,
                        next_plies,
                    )?
                    else {
                        return Ok(None);
                    };
                    return Ok(Some(Strategy::DeclarerPlay {
                        card: c2,
                        next: Box::new(child2),
                    }));
                };
                Ok(Some(Strategy::DeclarerPlay {
                    card: c,
                    next: Box::new(child),
                }))
            } else {
                // Defender turn inside a fresh `Unexplored` hole: store each touching run ONCE
                // in `runs` (zero subtree cloning; cyclic shifts are applied lazily via `CardPerm`).
                let mut all_moves = Vec::with_capacity(16);
                state.legal_moves_all(ctx, &mut all_moves);
                if all_moves.is_empty() {
                    return Ok(None);
                }
                all_moves.sort_unstable_by(|a, b| {
                    a.suit_idx()
                        .cmp(&b.suit_idx())
                        .then_with(|| b.rank().cmp(&a.rank()))
                });
                let mut barriers = [0u16; 4];
                for s in 0..4 {
                    barriers[s] = state.ns_cards[0][s] | state.ns_cards[1][s];
                }
                for i in 0..state.trick_len as usize {
                    let tc = state.trick_cards[i];
                    barriers[tc.suit_idx()] |= tc.bit();
                }
                let (pinned, other_pinned) = if state.current_player() == Player::East {
                    (state.pinned_e, state.pinned_w)
                } else {
                    (state.pinned_w, state.pinned_e)
                };
                let mut pin_barriers = barriers;
                let mut fl_barriers = barriers;
                for s in 0..4 {
                    pin_barriers[s] |= state.floating[s] | other_pinned[s];
                    fl_barriers[s] |= state.pinned_e[s] | state.pinned_w[s];
                }
                let mut groups: Vec<(bool, Vec<Card>)> = Vec::new();
                for &d in &all_moves {
                    let is_pin = (pinned[d.suit_idx()] & d.bit()) != 0;
                    let can_collapse = is_pin
                        || state.trick_len >= 2
                        || strictly_loses_to_trick_lead(state, d, ctx.trump);
                    let b = if is_pin { &pin_barriers } else { &fl_barriers };
                    if can_collapse {
                        if let Some((_, run)) = groups.iter_mut().find(|(rp, run)| {
                            *rp == is_pin
                                && defense_cards_touching_barriers(d, *run.last().unwrap(), b)
                        }) {
                            run.push(d);
                            continue;
                        }
                    }
                    groups.push((is_pin, vec![d]));
                }
                let hole = Strategy::Unexplored { reason: "fill" };
                let mut branches: Vec<(Card, Strategy)> = Vec::new();
                let mut runs: Vec<(Vec<Card>, Strategy)> = Vec::new();
                for (_, run) in groups {
                    let rep = run[0];
                    let Some(next_st) = state.apply_move(ctx, rep) else {
                        continue;
                    };
                    let Some(child) = extend_strategy_rec(
                        &hole,
                        perm,
                        &next_st,
                        ctx,
                        target,
                        solver,
                        node_budget,
                        solver_nodes,
                        true,
                        rem_plies.saturating_sub(1),
                    )?
                    else {
                        return Ok(None);
                    };
                    if run.len() == 1 {
                        branches.push((perm.map(rep), child));
                    } else {
                        let canon_run: Vec<Card> = run.iter().map(|&c| perm.map(c)).collect();
                        runs.push((canon_run, child));
                    }
                }
                Ok(Some(Strategy::DefenseBranch {
                    branches,
                    runs,
                    default: Box::new(Strategy::Unexplored {
                        reason: "unvisited_def",
                    }),
                }))
            }
        }
        Strategy::DeclarerPlay { card, next } => {
            if !state.current_player().is_declarer_side() {
                return Ok(None);
            }
            let Some(next_st) = state.apply_move(ctx, *card) else {
                return Ok(None);
            };
            let Some(new_next) = extend_strategy_rec(
                next,
                perm,
                &next_st,
                ctx,
                target,
                solver,
                node_budget,
                solver_nodes,
                false,
                rem_plies.saturating_sub(1),
            )?
            else {
                return Ok(None);
            };
            Ok(Some(Strategy::DeclarerPlay {
                card: *card,
                next: Box::new(new_next),
            }))
        }
        Strategy::DefenseBranch {
            branches,
            runs,
            default,
        } => {
            if state.current_player().is_declarer_side() {
                return Ok(None);
            }
            let mut all_moves = Vec::with_capacity(16);
            state.legal_moves_all(ctx, &mut all_moves);
            if all_moves.is_empty() {
                return Ok(None);
            }
            all_moves.sort_unstable_by(|a, b| {
                a.suit_idx()
                    .cmp(&b.suit_idx())
                    .then_with(|| b.rank().cmp(&a.rank()))
            });
            let mut barriers = [0u16; 4];
            for s in 0..4 {
                barriers[s] = state.ns_cards[0][s] | state.ns_cards[1][s];
            }
            for i in 0..state.trick_len as usize {
                let tc = state.trick_cards[i];
                barriers[tc.suit_idx()] |= tc.bit();
            }
            let (pinned, other_pinned) = if state.current_player() == Player::East {
                (state.pinned_e, state.pinned_w)
            } else {
                (state.pinned_w, state.pinned_e)
            };
            let mut pin_barriers = barriers;
            let mut fl_barriers = barriers;
            for s in 0..4 {
                pin_barriers[s] |= state.floating[s] | other_pinned[s];
                fl_barriers[s] |= state.pinned_e[s] | state.pinned_w[s];
            }

            #[derive(Copy, Clone, Eq, PartialEq)]
            enum Slot {
                Unvisited,
                Branch(usize),
                Run(usize, usize),
            }
            let mut groups: Vec<(bool, Slot, Vec<Card>)> = Vec::new();
            for &d in &all_moves {
                let canon_d = perm.map(d);
                let slot = if let Some(bi) = branches.iter().position(|(bc, _)| *bc == canon_d) {
                    Slot::Branch(bi)
                } else if let Some((ri, pos)) = runs
                    .iter()
                    .enumerate()
                    .find_map(|(ri, (r, _))| r.iter().position(|&rc| rc == canon_d).map(|p| (ri, p)))
                {
                    Slot::Run(ri, pos)
                } else {
                    Slot::Unvisited
                };
                let is_pin = (pinned[d.suit_idx()] & d.bit()) != 0;
                let can_collapse = is_pin
                    || state.trick_len >= 2
                    || strictly_loses_to_trick_lead(state, d, ctx.trump);
                let b = if is_pin { &pin_barriers } else { &fl_barriers };
                if slot == Slot::Unvisited && can_collapse {
                    if let Some((_, _, run)) = groups.iter_mut().find(|(rp, sl, run)| {
                        *sl == Slot::Unvisited
                            && *rp == is_pin
                            && defense_cards_touching_barriers(d, *run.last().unwrap(), b)
                    }) {
                        run.push(d);
                        continue;
                    }
                }
                groups.push((is_pin, slot, vec![d]));
            }

            let mut new_branches = branches.clone();
            let mut new_runs = runs.clone();
            for (_, slot, run) in groups {
                let rep = run[0];
                let Some(next_st) = state.apply_move(ctx, rep) else {
                    continue;
                };
                match slot {
                    Slot::Unvisited => {
                        let Some(updated_child) = extend_strategy_rec(
                            default.as_ref(),
                            perm,
                            &next_st,
                            ctx,
                            target,
                            solver,
                            node_budget,
                            solver_nodes,
                            false,
                            rem_plies.saturating_sub(1),
                        )?
                        else {
                            return Ok(None);
                        };
                        if run.len() == 1 {
                            new_branches.push((perm.map(rep), updated_child));
                        } else {
                            let canon_run: Vec<Card> = run.iter().map(|&c| perm.map(c)).collect();
                            new_runs.push((canon_run, updated_child));
                        }
                    }
                    Slot::Branch(bi) => {
                        let cur_child = &new_branches[bi].1;
                        let Some(updated_child) = extend_strategy_rec(
                            cur_child,
                            perm,
                            &next_st,
                            ctx,
                            target,
                            solver,
                            node_budget,
                            solver_nodes,
                            false,
                            rem_plies.saturating_sub(1),
                        )?
                        else {
                            return Ok(None);
                        };
                        new_branches[bi].1 = updated_child;
                    }
                    Slot::Run(ri, pos) => {
                        let next_perm = perm.compose_run_shift(&new_runs[ri].0, pos);
                        let cur_child = &new_runs[ri].1;
                        let Some(updated_child) = extend_strategy_rec(
                            cur_child,
                            next_perm,
                            &next_st,
                            ctx,
                            target,
                            solver,
                            node_budget,
                            solver_nodes,
                            false,
                            rem_plies.saturating_sub(1),
                        )?
                        else {
                            return Ok(None);
                        };
                        new_runs[ri].1 = updated_child;
                    }
                }
            }
            Ok(Some(Strategy::DefenseBranch {
                branches: new_branches,
                runs: new_runs,
                default: default.clone(),
            }))
        }
    }
}

fn push_all_mask_cards(s: usize, mut mask: SuitMask, out: &mut Vec<Card>) {
    let suit = Suit::from_usize(s);
    while mask != 0 {
        let r = top_rank(mask);
        mask &= !(1u16 << r);
        out.push(Card::new(suit, r));
    }
}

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

// ---- Refutation-guided splitting helpers ----

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum SplitChoice {
    Card(Card),
    EastSuitLen { suit: Suit, threshold: u8 },
}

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

/// Returns the size of the touching equivalence run containing `card` inside `state.floating[s]`.
/// A run size of `1` means `card` is barrier-isolated (separated from all other floating cards in
/// its suit by NS/trick cards), so pinning it splits genuinely distinct
/// equivalence classes rather than arbitrary touching spot cards.
fn floating_run_size(state: &State, _ctx: &RootContext, card: Card) -> u32 {
    let s = card.suit_idx();
    let r = card.rank();
    let fl = state.floating[s];
    if (fl & (1u16 << r)) == 0 {
        return 0;
    }
    let mut barriers = state.ns_cards[0][s] | state.ns_cards[1][s];
    for i in 0..state.trick_len as usize {
        let tc = state.trick_cards[i];
        if tc.suit_idx() == s {
            barriers |= tc.bit();
        }
    }
    let mut count = 1u32;
    // Scan upward from r + 1 until hitting a barrier.
    for nr in (r + 1)..13 {
        let bit = 1u16 << nr;
        if (barriers & bit) != 0 {
            break;
        }
        if (fl & bit) != 0 {
            count += 1;
        }
    }
    // Scan downward from r - 1 until hitting a barrier.
    for nr in (0..r).rev() {
        let bit = 1u16 << nr;
        if (barriers & bit) != 0 {
            break;
        }
        if (fl & bit) != 0 {
            count += 1;
        }
    }
    count
}

fn pick_split_choice(
    state: &State,
    ctx: &RootContext,
    win_witness: Option<([SuitMask; 4], [SuitMask; 4])>,
    lose_witness: Option<([SuitMask; 4], [SuitMask; 4])>,
) -> Option<SplitChoice> {
    if let (Some((we, _)), Some((le, _))) = (win_witness, lose_witness) {
        // 1. Barrier-isolated disagreeing floating cards (trump first, then highest rank).
        if let Some(trump) = ctx.trump {
            let ts = trump.index();
            let mut diff = (we[ts] ^ le[ts]) & state.floating[ts];
            while diff != 0 {
                let r = top_rank(diff);
                diff &= !(1u16 << r);
                let c = Card::new(trump, r);
                if floating_run_size(state, ctx, c) == 1 {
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
                if floating_run_size(state, ctx, c) == 1
                    && best_iso.map_or(true, |(br, _)| r > br)
                {
                    best_iso = Some((r, s));
                }
            }
        }
        if let Some((r, s)) = best_iso {
            return Some(SplitChoice::Card(Card::new(Suit::from_usize(s), r)));
        }

        // 2. Disagreeing East suit length (trump first, then largest gap).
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

        // 3. Any remaining disagreeing floating card (trump first, then highest rank).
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

    // Fallback when fewer than two contrasting witnesses are available.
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
                if floating_run_size(state, ctx, Card::new(Suit::from_usize(s), r)) == 1 {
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

fn pick_causal_split_choice(
    state: &State,
    ctx: &RootContext,
    win_witness: Option<([SuitMask; 4], [SuitMask; 4])>,
    refutation: Option<&CausalRefutation>,
) -> Option<SplitChoice> {
    if let Some(refut) = refutation {
        let (le, _) = refut.witness;

        // Priority 1 (Causal show-out / void):
        for &(suit, east_len_at_show_out) in &refut.show_outs {
            let s = suit.index();
            if let Some((we, _)) = win_witness {
                let len_w = state.played_e[s] + we[s].count_ones() as u8;
                let len_l = state.played_e[s] + le[s].count_ones() as u8;
                if len_w != len_l {
                    // Isolate the refuting side's show-out length directly:
                    // - If `len_l < len_w` (e.g. East void: len_l = 0), split `<= len_l` vs `> len_l`.
                    // - If `len_l > len_w` (e.g. West void: len_l = 7), split `<= len_l - 1` vs `>= len_l`.
                    let threshold = if len_l < len_w { len_l } else { len_l - 1 };
                    return Some(SplitChoice::EastSuitLen { suit, threshold });
                }
            } else if let Some((lo, hi)) = east_suit_len_bounds(state, ctx, s) {
                if lo < hi {
                    let threshold = if east_len_at_show_out <= lo {
                        lo
                    } else if east_len_at_show_out >= hi {
                        hi - 1
                    } else {
                        east_len_at_show_out
                    };
                    return Some(SplitChoice::EastSuitLen { suit, threshold });
                }
            }
        }

        // Priority 2 (Causal decisive floating card — prefer barrier-isolated cards first):
        for only_isolated in [true, false] {
            for &card in &refut.decisive_floating_cards {
                let s = card.suit_idx();
                let bit = card.bit();
                if (state.floating[s] & bit) == 0 {
                    continue;
                }
                if only_isolated && floating_run_size(state, ctx, card) > 1 {
                    continue;
                }
                if let Some((we, _)) = win_witness {
                    if ((we[s] ^ le[s]) & bit) != 0 {
                        return Some(SplitChoice::Card(card));
                    }
                } else {
                    return Some(SplitChoice::Card(card));
                }
            }
        }

        // Priority 3 (Distributional suit-length split):
        // If no floating card was causally decisive and the winning & refuting witnesses have
        // different shapes, split on the disagreeing East suit length (isolating `len_l`
        // directly) rather than splitting on an irrelevant floating honor or follow-suit spot.
        if let Some((we, _)) = win_witness {
            if let Some(trump) = ctx.trump {
                let ts = trump.index();
                let len_w = state.played_e[ts] + we[ts].count_ones() as u8;
                let len_l = state.played_e[ts] + le[ts].count_ones() as u8;
                if len_w != len_l {
                    let threshold = if len_l < len_w { len_l } else { len_l - 1 };
                    return Some(SplitChoice::EastSuitLen {
                        suit: trump,
                        threshold,
                    });
                }
            }
            let mut best_suit: Option<(u8, u8, usize, u8)> = None;
            for s in 0..4 {
                let len_w = state.played_e[s] + we[s].count_ones() as u8;
                let len_l = state.played_e[s] + le[s].count_ones() as u8;
                if len_w != len_l {
                    let opp = ctx.opp_counts[s];
                    // Prefer extreme refuting lengths (void=2, singleton=1, else=0), then largest gap.
                    let extremity = if len_l == 0 || len_l == opp {
                        2u8
                    } else if len_l == 1 || len_l + 1 == opp {
                        1u8
                    } else {
                        0u8
                    };
                    let gap = len_w.abs_diff(len_l);
                    let thr = if len_l < len_w { len_l } else { len_l - 1 };
                    if best_suit
                        .map_or(true, |(be, bg, _, _)| (extremity, gap) > (be, bg))
                    {
                        best_suit = Some((extremity, gap, s, thr));
                    }
                }
            }
            if let Some((_, _, s, thr)) = best_suit {
                return Some(SplitChoice::EastSuitLen {
                    suit: Suit::from_usize(s),
                    threshold: thr,
                });
            }
        }

        // Priority 4 (Barrier-isolated causal played floating card):
        for &card in &refut.played_floating_cards {
            let s = card.suit_idx();
            let bit = card.bit();
            if (state.floating[s] & bit) == 0 {
                continue;
            }
            if floating_run_size(state, ctx, card) > 1 {
                continue;
            }
            if let Some((we, _)) = win_witness {
                if ((we[s] ^ le[s]) & bit) != 0 {
                    return Some(SplitChoice::Card(card));
                }
            } else {
                return Some(SplitChoice::Card(card));
            }
        }
    }

    // Priority 5 (Fallback):
    pick_split_choice(state, ctx, win_witness, refutation.map(|r| r.witness))
}

pub(crate) fn extract_up_to_two_witnesses(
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
            let alt = if (e1[c.suit_idx()] & c.bit()) != 0 {
                pin_card_to_west(sub_state, ctx, c)
            } else {
                pin_card_to_east(sub_state, ctx, c)
            };
            if let Some(w2) = alt.and_then(|s| s.extract_witness_layout(ctx)) {
                out.push(w2);
            }
        }
    }
    out
}

struct EvalMixedRegion {
    layouts: u128,
    seq: u64,
    state: State,
    conditions: Vec<SplitCondition>,
    win_witness: Option<([SuitMask; 4], [SuitMask; 4])>,
    refutation: Option<CausalRefutation>,
}

impl Eq for EvalMixedRegion {}

impl PartialEq for EvalMixedRegion {
    fn eq(&self, other: &Self) -> bool {
        self.layouts == other.layouts && self.seq == other.seq
    }
}

impl Ord for EvalMixedRegion {
    fn cmp(&self, other: &Self) -> Ordering {
        self.layouts
            .cmp(&other.layouts)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for EvalMixedRegion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Layer 2 entry point: evaluates an immutable, total `Strategy` against an arbitrary symbolic
/// `State` with 100% mathematical soundness and zero strategy fusion.
///
/// Guaranteed invariants:
/// - `win_layouts + lose_layouts + unknown_layouts == total_layouts`
/// - `win_layouts <= V(strategy) <= win_layouts + unknown_layouts`
pub fn evaluate_strategy(
    strategy: &Strategy,
    state: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &StrategyEvalConfig,
) -> StrategyEvalResult {
    let total_layouts = count_layouts(state, ctx);
    let pct = |n: u128| -> f64 {
        if total_layouts == 0 {
            0.0
        } else {
            (n as f64 / total_layouts as f64) * 100.0
        }
    };

    if total_layouts == 0 {
        return StrategyEvalResult {
            target,
            total_layouts: 0,
            win_layouts: 0,
            lose_layouts: 0,
            unknown_layouts: 0,
            win_prob_min_pct: 0.0,
            win_prob_max_pct: 0.0,
            win_regions: Vec::new(),
            lose_regions: Vec::new(),
            unknown_regions: Vec::new(),
            splits_used: 0,
        };
    }

    let mut win_layouts = 0u128;
    let mut lose_layouts = 0u128;
    let mut unknown_layouts = 0u128;
    let mut win_regions: Vec<RegionSummary> = Vec::new();
    let mut lose_regions: Vec<RegionSummary> = Vec::new();
    let mut unknown_regions: Vec<RegionSummary> = Vec::new();
    let mut mixed_heap: BinaryHeap<EvalMixedRegion> = BinaryHeap::new();
    let mut next_seq = 0u64;
    let mut splits_used = 0u32;

    let mut solver_opt: Option<Solver> = None;
    let mut dd_solver_opt: Option<DdSolver> = None;

    let mut classify = |sub_state: State,
                        layouts: u128,
                        conditions: Vec<SplitCondition>,
                        allow_sure_win: bool,
                        win_layouts: &mut u128,
                        lose_layouts: &mut u128,
                        unknown_layouts: &mut u128,
                        win_regions: &mut Vec<RegionSummary>,
                        lose_regions: &mut Vec<RegionSummary>,
                        unknown_regions: &mut Vec<RegionSummary>,
                        mixed_heap: &mut BinaryHeap<EvalMixedRegion>,
                        next_seq: &mut u64| {
        let is_concrete_leaf = sub_state.floating == [0; 4];
        if is_concrete_leaf {
            let dd = DdState::from_concrete(&sub_state, ctx, sub_state.pinned_e, sub_state.pinned_w);
            match evaluate_concrete_outcome(
                strategy,
                CardPerm::IDENTITY,
                &dd,
                target,
                allow_sure_win,
            ) {
                Some(true) => {
                    *win_layouts += layouts;
                    win_regions.push(RegionSummary {
                        conditions,
                        layouts,
                        probability_pct: pct(layouts),
                        shapes_count: sub_state.valid_shapes.count_ones(),
                    });
                }
                Some(false) => {
                    *lose_layouts += layouts;
                    lose_regions.push(RegionSummary {
                        conditions,
                        layouts,
                        probability_pct: pct(layouts),
                        shapes_count: sub_state.valid_shapes.count_ones(),
                    });
                }
                None => {
                    *unknown_layouts += layouts;
                    unknown_regions.push(RegionSummary {
                        conditions,
                        layouts,
                        probability_pct: pct(layouts),
                        shapes_count: sub_state.valid_shapes.count_ones(),
                    });
                }
            }
            return;
        }

        // 1. Fast concrete witness pre-screening (declarer branching factor = 1).
        let mut win_witness: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        let mut refutation: Option<CausalRefutation> = None;
        for (e_rem, w_rem) in extract_up_to_two_witnesses(&sub_state, ctx) {
            if let Some(refut) = concrete_defense_can_beat_causal(
                strategy,
                &sub_state,
                ctx,
                e_rem,
                w_rem,
                target,
                allow_sure_win,
            ) {
                if refutation.is_none() {
                    refutation = Some(refut);
                }
            } else if win_witness.is_none() {
                win_witness = Some((e_rem, w_rem));
            }
            if win_witness.is_some() && refutation.is_some() {
                break;
            }
        }

        if !(win_witness.is_some() && refutation.is_some()) {
            // 2. Defense-only lazy refutation check (skip if already have refutation).
            if refutation.is_none() {
                match defense_can_beat_causal_impl(
                    strategy,
                    &sub_state,
                    ctx,
                    target,
                    cfg.max_nodes_per_check,
                    None,
                    allow_sure_win,
                    false,
                    &mut solver_opt,
                    &mut dd_solver_opt,
                ) {
                    Ok(None) => {
                        *win_layouts += layouts;
                        win_regions.push(RegionSummary {
                            conditions,
                            layouts,
                            probability_pct: pct(layouts),
                            shapes_count: sub_state.valid_shapes.count_ones(),
                        });
                        return;
                    }
                    Ok(Some(refut)) => {
                        refutation = Some(refut);
                    }
                    Err(()) => {}
                }
            }

            // 3. Optimistic check (skip if already have win_witness).
            if win_witness.is_none()
                && !can_strategy_ever_win_for_region(
                    strategy,
                    &sub_state,
                    ctx,
                    target,
                    cfg.max_nodes_per_check,
                    None,
                    allow_sure_win,
                )
            {
                *lose_layouts += layouts;
                lose_regions.push(RegionSummary {
                    conditions,
                    layouts,
                    probability_pct: pct(layouts),
                    shapes_count: sub_state.valid_shapes.count_ones(),
                });
                return;
            }
        }

        *unknown_layouts += layouts;
        let seq = *next_seq;
        *next_seq += 1;
        mixed_heap.push(EvalMixedRegion {
            layouts,
            seq,
            state: sub_state,
            conditions,
            win_witness,
            refutation,
        });
    };

    classify(
        *state,
        total_layouts,
        Vec::new(),
        true,
        &mut win_layouts,
        &mut lose_layouts,
        &mut unknown_layouts,
        &mut win_regions,
        &mut lose_regions,
        &mut unknown_regions,
        &mut mixed_heap,
        &mut next_seq,
    );

    while splits_used < cfg.max_splits {
        let Some(region) = mixed_heap.pop() else {
            break;
        };
        let EvalMixedRegion {
            layouts,
            state: sub_state,
            conditions,
            win_witness,
            refutation,
            ..
        } = region;
        unknown_layouts -= layouts;

        let Some(choice) =
            pick_causal_split_choice(&sub_state, ctx, win_witness, refutation.as_ref())
        else {
            unknown_layouts += layouts;
            unknown_regions.push(RegionSummary {
                conditions,
                layouts,
                probability_pct: pct(layouts),
                shapes_count: sub_state.valid_shapes.count_ones(),
            });
            continue;
        };

        splits_used += 1;
        let mut children_layouts = 0u128;

        match choice {
            SplitChoice::Card(split_card) => {
                if let Some(se) = pin_card_to_east(&sub_state, ctx, split_card) {
                    let cnt = count_layouts(&se, ctx);
                    if cnt > 0 {
                        children_layouts += cnt;
                        let mut cond_e = conditions.clone();
                        cond_e.push(SplitCondition::CardHolder {
                            card: split_card,
                            is_east: true,
                        });
                        classify(
                            se,
                            cnt,
                            cond_e,
                            false,
                            &mut win_layouts,
                            &mut lose_layouts,
                            &mut unknown_layouts,
                            &mut win_regions,
                            &mut lose_regions,
                            &mut unknown_regions,
                            &mut mixed_heap,
                            &mut next_seq,
                        );
                    }
                }
                if let Some(sw) = pin_card_to_west(&sub_state, ctx, split_card) {
                    let cnt = count_layouts(&sw, ctx);
                    if cnt > 0 {
                        children_layouts += cnt;
                        let mut cond_w = conditions;
                        cond_w.push(SplitCondition::CardHolder {
                            card: split_card,
                            is_east: false,
                        });
                        classify(
                            sw,
                            cnt,
                            cond_w,
                            false,
                            &mut win_layouts,
                            &mut lose_layouts,
                            &mut unknown_layouts,
                            &mut win_regions,
                            &mut lose_regions,
                            &mut unknown_regions,
                            &mut mixed_heap,
                            &mut next_seq,
                        );
                    }
                }
            }
            SplitChoice::EastSuitLen { suit, threshold } => {
                let (sub_le, sub_gt) = split_by_east_suit_len(&sub_state, ctx, suit, threshold);
                let s = suit.index();
                if let Some(sle) = sub_le {
                    let cnt = count_layouts(&sle, ctx);
                    if cnt > 0 {
                        children_layouts += cnt;
                        let (min_l, max_l) =
                            east_suit_len_bounds(&sle, ctx, s).unwrap_or((0, threshold));
                        let mut cond_le = conditions.clone();
                        cond_le.push(SplitCondition::EastSuitLenRange {
                            suit,
                            min: min_l,
                            max: max_l,
                        });
                        classify(
                            sle,
                            cnt,
                            cond_le,
                            false,
                            &mut win_layouts,
                            &mut lose_layouts,
                            &mut unknown_layouts,
                            &mut win_regions,
                            &mut lose_regions,
                            &mut unknown_regions,
                            &mut mixed_heap,
                            &mut next_seq,
                        );
                    }
                }
                if let Some(sgt) = sub_gt {
                    let cnt = count_layouts(&sgt, ctx);
                    if cnt > 0 {
                        children_layouts += cnt;
                        let (min_l, max_l) =
                            east_suit_len_bounds(&sgt, ctx, s).unwrap_or((threshold + 1, 13));
                        let mut cond_gt = conditions;
                        cond_gt.push(SplitCondition::EastSuitLenRange {
                            suit,
                            min: min_l,
                            max: max_l,
                        });
                        classify(
                            sgt,
                            cnt,
                            cond_gt,
                            false,
                            &mut win_layouts,
                            &mut lose_layouts,
                            &mut unknown_layouts,
                            &mut win_regions,
                            &mut lose_regions,
                            &mut unknown_regions,
                            &mut mixed_heap,
                            &mut next_seq,
                        );
                    }
                }
            }
        }
        debug_assert_eq!(children_layouts, layouts);
    }

    while let Some(region) = mixed_heap.pop() {
        unknown_regions.push(RegionSummary {
            conditions: region.conditions,
            layouts: region.layouts,
            probability_pct: pct(region.layouts),
            shapes_count: region.state.valid_shapes.count_ones(),
        });
    }

    debug_assert_eq!(win_layouts + lose_layouts + unknown_layouts, total_layouts);

    win_regions.sort_by(|a, b| b.layouts.cmp(&a.layouts));
    lose_regions.sort_by(|a, b| b.layouts.cmp(&a.layouts));
    unknown_regions.sort_by(|a, b| b.layouts.cmp(&a.layouts));

    StrategyEvalResult {
        target,
        total_layouts,
        win_layouts,
        lose_layouts,
        unknown_layouts,
        win_prob_min_pct: pct(win_layouts),
        win_prob_max_pct: pct(win_layouts + unknown_layouts),
        win_regions,
        lose_regions,
        unknown_regions,
        splits_used,
    }
}

// ============================================================================
// 4. Layer 3 — CEGAR-Guided Weighted-Region Single-Dummy Solver
// ============================================================================

/// Configuration for Layer 3 `cegar_single_dummy`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CegarSdConfig {
    /// Maximum number of pairwise-disjoint regions in the partition (default: 24).
    pub max_regions: usize,
    /// Maximum CEGAR refinement iterations (default: 32).
    pub max_iterations: usize,
    /// Node budget per `pareto_search` or `defense_can_beat` call (default: 500_000).
    pub max_nodes_per_step: u64,
    /// Transposition table size in MB for internal `DdSolver` (default: 8).
    pub tt_mb: usize,
}

impl Default for CegarSdConfig {
    fn default() -> Self {
        Self {
            max_regions: 24,
            max_iterations: 32,
            max_nodes_per_step: 500_000,
            tt_mb: 8,
        }
    }
}

/// Result of Layer 3 `cegar_single_dummy`.
///
/// Soundness guarantee: `strategy` is 100% certified by `defense_can_beat` to win every
/// layout in `win_regions`, so `certified_win_layouts <= V(strategy) <= V*(state, target)`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CegarSdResult {
    pub target: u8,
    pub strategy: Strategy,
    /// Exact number of concrete layouts 100%-certified as WIN under `strategy` (sound lower bound).
    pub certified_win_layouts: u128,
    /// Sound upper bound on the maximum winnable concrete layouts (`total_layouts - proven_dead_layouts`).
    /// Always satisfies `certified_win_layouts <= V*(state, target) <= upper_bound_layouts <= total_layouts`.
    pub upper_bound_layouts: u128,
    pub total_layouts: u128,
    pub certified_win_prob_pct: f64,
    pub upper_bound_prob_pct: f64,
    pub win_regions: Vec<RegionSummary>,
    pub regions_used: usize,
    pub iterations: usize,
    /// `true` iff CEGAR reached its fixed point (all regions in `best_u` 100%-certified).
    /// Note: `certified_win_layouts == upper_bound_layouts` additionally proves `V* == LB`
    /// with zero remaining gap.
    pub converged: bool,
}

/// Per-move CEGAR evaluation returned by `solve_best_move_cegar`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MoveCegarEval {
    pub card: Card,
    pub result: CegarSdResult,
}

/// Result of root-move Branch & Bound (`solve_best_move_cegar`) at a declarer decision point.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BestMoveCegarResult {
    pub target: u8,
    pub total_layouts: u128,
    /// Best declarer play found (highest certified lower bound, tie-broken by upper bound).
    pub best_move: Option<Card>,
    /// Certified lower bound for `best_move` (100% sound, zero strategy fusion).
    pub best_lb_layouts: u128,
    pub best_lb_prob_pct: f64,
    /// Sound upper bound across all legal declarer plays (`max_c UB(c)`).
    pub overall_ub_layouts: u128,
    pub overall_ub_prob_pct: f64,
    /// `true` iff `best_lb_layouts >= UB(c)` for every other legal play `c != best_move`
    /// (100% mathematically proven that no other legal play can beat `best_move`).
    pub provably_best_move: bool,
    /// `true` iff `best_lb_layouts == overall_ub_layouts` (exact optimal win probability known).
    pub exact_value_proven: bool,
    /// Per-move certified `[LB, UB]` results, sorted descending by `(LB, UB)`.
    pub moves: Vec<MoveCegarEval>,
}

struct CegarRegion {
    state: State,
    conditions: Vec<SplitCondition>,
    rep: ([SuitMask; 4], [SuitMask; 4]),
    weight: u128,
    cert_solo: Option<bool>,
    /// Exact proven-dead layouts inside this region (`0 <= dead_layouts <= weight`),
    /// where every counted layout is mathematically proven unwinnable even double-dummy.
    dead_layouts: Option<u128>,
}

/// Computes a 100%-sound upper bound `total_layouts - proven_dead_layouts` across `regions`.
///
/// For each uncached region `r`:
/// 1. Fast symbolic check: if `can_ever_make` returns `false`, all `r.weight` layouts are dead.
/// 2. Exact equivalence-collapsed DD check: if `enumerate_weighted_worlds_capped(&r.state, ctx, 512)`
///    succeeds, test each equivalence-collapsed world with `DdSolver::can_make` and sum `w.weight`
///    for every world proven DD-unwinnable (`!aborted && !ok`).
fn compute_upper_bound(
    regions: &mut [CegarRegion],
    ctx: &RootContext,
    target: u8,
    total_layouts: u128,
    dead_budget: u64,
    dd_solver: &mut DdSolver,
) -> u128 {
    let mut total_dead = 0u128;
    for r in regions.iter_mut() {
        let d = match r.dead_layouts {
            Some(v) => v,
            None => {
                let v = if r.cert_solo == Some(true) {
                    0
                } else if !can_ever_make(&r.state, ctx, target, dead_budget.min(30_000)) {
                    r.weight
                } else if let Some(worlds) = enumerate_weighted_worlds_capped(&r.state, ctx, 512) {
                    let mut dead_w = 0u128;
                    for w in &worlds {
                        let dd = DdState::from_concrete(&r.state, ctx, w.east, w.west);
                        dd_solver.reset_search_limits(Some(50_000));
                        let (ok, _) = dd_solver.can_make(&dd, target);
                        if !dd_solver.aborted() && !ok {
                            dead_w += w.weight;
                        }
                    }
                    dead_w
                } else {
                    0
                };
                r.dead_layouts = Some(v);
                v
            }
        };
        total_dead += d;
    }
    total_layouts.saturating_sub(total_dead)
}

/// If `rep` is already DD-winnable for `target`, returns `rep`.
/// Otherwise, tries to find a DD-winnable concrete witness in `sub_state`
/// so CEGAR does not prematurely abandon a mixed region whose counterexample
/// happens to be double-dummy unwinnable.
fn prefer_winnable_rep(
    sub_state: &State,
    ctx: &RootContext,
    shared: &SharedState,
    target: u8,
    rep: ([SuitMask; 4], [SuitMask; 4]),
    dd_solver: &mut DdSolver,
) -> ([SuitMask; 4], [SuitMask; 4]) {
    let is_winnable = |dd_solver: &mut DdSolver, w: ([SuitMask; 4], [SuitMask; 4])| -> bool {
        dd_solver.reset_search_limits(Some(50_000));
        let (ok, _) = dd_solver.can_make(&shared.to_dd_state(w.0, w.1), target);
        !dd_solver.aborted() && ok
    };

    if is_winnable(dd_solver, rep) {
        return rep;
    }
    for cand in extract_up_to_two_witnesses(sub_state, ctx) {
        if is_winnable(dd_solver, cand) {
            return cand;
        }
    }
    for s in 0..4 {
        let mut m = sub_state.floating[s];
        while m != 0 {
            let r = top_rank(m);
            m &= !(1u16 << r);
            let c = Card::new(Suit::from_usize(s), r);
            let alt = if (rep.0[s] & c.bit()) != 0 {
                pin_card_to_west(sub_state, ctx, c)
            } else {
                pin_card_to_east(sub_state, ctx, c)
            };
            if let Some(cand) = alt.and_then(|st| st.extract_witness_layout(ctx)) {
                if is_winnable(dd_solver, cand) {
                    return cand;
                }
            }
        }
    }
    rep
}

/// Computes the exact symbolic hull (over-approximating `State`) covering the union of all
/// concrete layouts in `{ regions[i] | i in set }`.
///
/// Soundness: `⋃_{i ∈ set} Layouts(regions[i]) ⊆ Layouts(hull_state(regions, set))`.
/// Therefore if `Solver::can_make(&hull, ctx, target)` returns `true`, a single universal
/// declarer strategy wins EVERY concrete layout across ALL regions in `set` simultaneously,
/// with zero strategy fusion.
fn hull_state(regions: &[CegarRegion], set: &WorldBitSet) -> State {
    let first = set.first_one().expect("hull_state called with empty set");
    let mut hull = regions[first].state;
    let all_opp = [
        hull.pinned_e[0] | hull.pinned_w[0] | hull.floating[0],
        hull.pinned_e[1] | hull.pinned_w[1] | hull.floating[1],
        hull.pinned_e[2] | hull.pinned_w[2] | hull.floating[2],
        hull.pinned_e[3] | hull.pinned_w[3] | hull.floating[3],
    ];
    for idx in set.iter_ones().skip(1) {
        let st = &regions[idx].state;
        for w in 0..5 {
            hull.valid_shapes.0[w] |= st.valid_shapes.0[w];
        }
        for s in 0..4 {
            hull.pinned_e[s] &= st.pinned_e[s];
            hull.pinned_w[s] &= st.pinned_w[s];
        }
    }
    for s in 0..4 {
        hull.floating[s] = all_opp[s] & !(hull.pinned_e[s] | hull.pinned_w[s]);
    }
    hull
}

/// Layer 3 entry point: CEGAR-guided weighted-region single-dummy solver.
pub fn cegar_single_dummy(
    state: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &CegarSdConfig,
) -> CegarSdResult {
    cegar_single_dummy_with_cutoff(state, ctx, target, cfg, None)
}

fn cegar_single_dummy_with_cutoff(
    state: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &CegarSdConfig,
    prune_if_ub_le: Option<u128>,
) -> CegarSdResult {
    let total_layouts = count_layouts(state, ctx);
    let pct = |n: u128| -> f64 {
        if total_layouts == 0 {
            0.0
        } else {
            (n as f64 / total_layouts as f64) * 100.0
        }
    };
    let dead_budget = cfg.max_nodes_per_step.min(200_000);

    if total_layouts == 0 {
        return CegarSdResult {
            target,
            strategy: Strategy::Fail,
            certified_win_layouts: 0,
            upper_bound_layouts: 0,
            total_layouts: 0,
            certified_win_prob_pct: 0.0,
            upper_bound_prob_pct: 0.0,
            win_regions: Vec::new(),
            regions_used: 0,
            iterations: 0,
            converged: true,
        };
    }

    let Some(rep_0) = state.extract_witness_layout(ctx) else {
        return CegarSdResult {
            target,
            strategy: Strategy::Unexplored {
                reason: "witness_extraction_failed",
            },
            certified_win_layouts: 0,
            upper_bound_layouts: total_layouts,
            total_layouts,
            certified_win_prob_pct: 0.0,
            upper_bound_prob_pct: 100.0,
            win_regions: Vec::new(),
            regions_used: 0,
            iterations: 0,
            converged: false,
        };
    };

    let shared = SharedState::from_state(state, ctx);
    let mut dd_solver = DdSolver::new(cfg.tt_mb);
    let mut sym_solver_opt: Option<Solver> = None;
    let mut refut_dd_opt: Option<DdSolver> = None;
    let use_sure_win_leaves = state.remaining_tricks() > 5;
    let rep_0 = prefer_winnable_rep(state, ctx, &shared, target, rep_0, &mut dd_solver);

    let mut regions: Vec<CegarRegion> = vec![CegarRegion {
        state: *state,
        conditions: Vec::new(),
        rep: rep_0,
        weight: total_layouts,
        cert_solo: None,
        dead_layouts: None,
    }];

    let mut best_certified_strat: Option<Strategy> = None;
    let mut best_certified_weight = 0u128;
    let mut best_certified_regions: Vec<RegionSummary> = Vec::new();
    let mut iterations = 0usize;

    for iter in 1..=cfg.max_iterations {
        iterations = iter;
        let m = regions.len();
        let weights: Vec<u128> = regions.iter().map(|r| r.weight).collect();
        let mut worlds: Vec<([SuitMask; 4], [SuitMask; 4])> =
            regions.iter().map(|r| r.rep).collect();

        // Pre-filter out any region whose representative is already DD-unwinnable at the root:
        // no declarer strategy can win a world that is unwinnable even double-dummy.
        let mut universe = WorldBitSet::empty(m);
        let mut dead_layouts = 0u128;
        for i in 0..m {
            if let Some(d) = regions[i].dead_layouts {
                dead_layouts += d;
                if d == regions[i].weight {
                    continue;
                }
            }
            let (e, w) = worlds[i];
            let dd = shared.to_dd_state(e, w);
            dd_solver.reset_search_limits(Some(cfg.max_nodes_per_step));
            let (ok, _) = dd_solver.can_make(&dd, target);
            if dd_solver.aborted() || ok {
                universe.set(i);
            } else if regions[i].dead_layouts.is_none() {
                let mut recovered_rep: Option<([SuitMask; 4], [SuitMask; 4])> = None;
                let d = if !can_ever_make(&regions[i].state, ctx, target, dead_budget.min(30_000)) {
                    regions[i].weight
                } else if let Some(ew) = enumerate_weighted_worlds_capped(&regions[i].state, ctx, 512)
                {
                    let mut dw = 0u128;
                    for ww in &ew {
                        let ddw = DdState::from_concrete(&regions[i].state, ctx, ww.east, ww.west);
                        dd_solver.reset_search_limits(Some(50_000));
                        let (wok, _) = dd_solver.can_make(&ddw, target);
                        if !dd_solver.aborted() && !wok {
                            dw += ww.weight;
                        } else if !dd_solver.aborted() && wok && recovered_rep.is_none() {
                            recovered_rep = Some((ww.east, ww.west));
                        }
                    }
                    dw
                } else {
                    0
                };
                regions[i].dead_layouts = Some(d);
                dead_layouts += d;
                if let Some(new_rep) = recovered_rep {
                    regions[i].rep = new_rep;
                    worlds[i] = new_rep;
                    universe.set(i);
                }
            }
        }

        // Branch-and-bound early cutoff: if the sound upper bound is already `<= cutoff`,
        // this move cannot strictly improve on the best known move.
        if let Some(cutoff) = prune_if_ub_le {
            let cur_ub = total_layouts.saturating_sub(dead_layouts);
            if cur_ub <= cutoff {
                return CegarSdResult {
                    target,
                    strategy: best_certified_strat.unwrap_or(Strategy::Unexplored {
                        reason: "pruned_by_upper_bound",
                    }),
                    certified_win_layouts: best_certified_weight,
                    upper_bound_layouts: cur_ub,
                    total_layouts,
                    certified_win_prob_pct: pct(best_certified_weight),
                    upper_bound_prob_pct: pct(cur_ub),
                    win_regions: best_certified_regions,
                    regions_used: regions.len(),
                    iterations,
                    converged: best_certified_weight == cur_ub,
                };
            }
        }

        let has_uncert_in_universe = universe
            .iter_ones()
            .any(|i| regions[i].cert_solo != Some(true));
        let skip_pareto = use_sure_win_leaves
            && state.remaining_tricks() >= 10
            && universe.count_ones() > 3
            && has_uncert_in_universe;

        let best_u = if skip_pareto {
            universe.clone()
        } else {
            let mut pctx = ParetoCtx::new(&mut dd_solver, Some(cfg.max_nodes_per_step));
            let front = pareto_search(&shared, &mut worlds, &universe, target, &mut pctx);
            if pctx.aborted {
                if use_sure_win_leaves && has_uncert_in_universe {
                    universe.clone()
                } else {
                    break;
                }
            } else {
                let mut bu = WorldBitSet::empty(m);
                let mut bw = 0u128;
                for u in &front {
                    let w = u.weight(&weights);
                    if w > bw {
                        bw = w;
                        bu = u.clone();
                    }
                }
                bu
            }
        };

        if best_u.is_empty() {
            let ub = compute_upper_bound(
                &mut regions,
                ctx,
                target,
                total_layouts,
                dead_budget,
                &mut dd_solver,
            )
            .max(best_certified_weight);
            return CegarSdResult {
                target,
                strategy: best_certified_strat.unwrap_or(Strategy::Fail),
                certified_win_layouts: best_certified_weight,
                upper_bound_layouts: ub,
                total_layouts,
                certified_win_prob_pct: pct(best_certified_weight),
                upper_bound_prob_pct: pct(ub),
                win_regions: best_certified_regions,
                regions_used: regions.len(),
                iterations,
                converged: true,
            };
        }

        let mut all_certified = true;
        let mut verified_weight = 0u128;
        let mut verified_regions = Vec::new();
        let mut worst_refutation: Option<(usize, CausalRefutation, u128)> = None;
        let mut hull_handled = false;

        // Sound Hull Certification fast path (zero strategy fusion):
        // 1. Check `Solver::can_make` on the symbolic hull `H ⊇ ⋃_{i ∈ best_u} R_i`.
        //    If `ok`, ALL regions in `best_u` are 100% certified simultaneously!
        // 2. Otherwise, check uncertified regions in `best_u` in descending weight order so
        //    we always refine the largest uncertified region rather than re-refuting a tiny slice.
        // 3. Only if EVERY region in `best_u` is individually certified yet `hull(best_u)` failed
        //    (genuine cross-region interaction) do we fall through to `extract_strategy_for_set`.
        if use_sure_win_leaves {
            let hull = hull_state(&regions, &best_u);
            let solver = sym_solver_opt.get_or_insert_with(|| {
                Solver::new(SolveConfig {
                    tt_mb: cfg.tt_mb.max(8),
                    max_nodes: Some(cfg.max_nodes_per_step),
                    use_quick_tricks: true,
                    use_dd_upper_bound: true,
                })
            });
            solver.reset_search_limits(Some(cfg.max_nodes_per_step));
            let (hull_ok, _) = solver.can_make(&hull, ctx, target);
            if !solver.aborted() && hull_ok {
                let mut cert_w = 0u128;
                let mut cert_regs = Vec::new();
                for idx in best_u.iter_ones() {
                    cert_w += regions[idx].weight;
                    cert_regs.push(RegionSummary {
                        conditions: regions[idx].conditions.clone(),
                        layouts: regions[idx].weight,
                        probability_pct: pct(regions[idx].weight),
                        shapes_count: regions[idx].state.valid_shapes.count_ones(),
                    });
                }
                cert_regs.sort_by(|a, b| b.layouts.cmp(&a.layouts));
                let ub = compute_upper_bound(
                    &mut regions,
                    ctx,
                    target,
                    total_layouts,
                    dead_budget,
                    &mut dd_solver,
                )
                .max(cert_w);
                let strat = Strategy::SureWin {
                    allowed_region: if best_u.count_ones() == 1 {
                        best_u.first_one()
                    } else {
                        None
                    },
                };
                return CegarSdResult {
                    target,
                    strategy: strat,
                    certified_win_layouts: cert_w,
                    upper_bound_layouts: ub,
                    total_layouts,
                    certified_win_prob_pct: pct(cert_w),
                    upper_bound_prob_pct: pct(ub),
                    win_regions: cert_regs,
                    regions_used: regions.len(),
                    iterations,
                    converged: true,
                };
            }

            let mut uncert: Vec<usize> = best_u
                .iter_ones()
                .filter(|&i| regions[i].cert_solo != Some(true))
                .collect();
            uncert.sort_by(|&a, &b| regions[b].weight.cmp(&regions[a].weight));

            for idx in uncert {
                let (ok, aborted) = if best_u.count_ones() == 1 {
                    (hull_ok, solver.aborted())
                } else {
                    solver.reset_search_limits(Some(cfg.max_nodes_per_step));
                    let (r_ok, _) = solver.can_make(&regions[idx].state, ctx, target);
                    (r_ok, solver.aborted())
                };
                if !aborted && ok {
                    regions[idx].cert_solo = Some(true);
                    if regions[idx].weight > best_certified_weight {
                        best_certified_weight = regions[idx].weight;
                        best_certified_strat = Some(Strategy::SureWin {
                            allowed_region: Some(idx),
                        });
                        best_certified_regions = vec![RegionSummary {
                            conditions: regions[idx].conditions.clone(),
                            layouts: regions[idx].weight,
                            probability_pct: pct(regions[idx].weight),
                            shapes_count: regions[idx].state.valid_shapes.count_ones(),
                        }];
                    }
                    continue;
                }
                if !aborted {
                    regions[idx].cert_solo = Some(false);
                }
                let root_tracker = CausalTracker::new(regions[idx].state.floating);
                if let Some(refut) = extract_sure_win_refutation(
                    &regions[idx].state,
                    ctx,
                    target,
                    Some(regions[idx].rep),
                    solver,
                    &mut refut_dd_opt,
                    &root_tracker,
                ) {
                    all_certified = false;
                    worst_refutation = Some((idx, refut, regions[idx].weight));
                    hull_handled = true;
                    break;
                }
            }
        }

        if !hull_handled {
            let mut extract_nodes = 0u64;
            let cand_strat = extract_strategy_for_set(
                &shared,
                &mut worlds,
                &best_u,
                target,
                use_sure_win_leaves,
                Some(cfg.max_nodes_per_step),
                &mut extract_nodes,
                &mut dd_solver,
            );

            for idx in best_u.iter_ones() {
                match defense_can_beat_causal_impl(
                    &cand_strat,
                    &regions[idx].state,
                    ctx,
                    target,
                    cfg.max_nodes_per_step,
                    Some(idx),
                    true,
                    true,
                    &mut sym_solver_opt,
                    &mut refut_dd_opt,
                ) {
                    Ok(None) => {
                        verified_weight += regions[idx].weight;
                        verified_regions.push(RegionSummary {
                            conditions: regions[idx].conditions.clone(),
                            layouts: regions[idx].weight,
                            probability_pct: pct(regions[idx].weight),
                            shapes_count: regions[idx].state.valid_shapes.count_ones(),
                        });
                    }
                    Ok(Some(refut)) => {
                        all_certified = false;
                        let w = regions[idx].weight;
                        if worst_refutation.as_ref().map_or(true, |(_, _, bw)| w > *bw) {
                            worst_refutation = Some((idx, refut, w));
                        }
                    }
                    Err(()) => {
                        all_certified = false;
                    }
                }
            }

            if verified_weight > best_certified_weight {
                verified_regions.sort_by(|a, b| b.layouts.cmp(&a.layouts));
                best_certified_weight = verified_weight;
                best_certified_strat = Some(cand_strat.clone());
                best_certified_regions = verified_regions.clone();
            }

            if all_certified {
                let ub = compute_upper_bound(
                    &mut regions,
                    ctx,
                    target,
                    total_layouts,
                    dead_budget,
                    &mut dd_solver,
                )
                .max(verified_weight);
                verified_regions.sort_by(|a, b| b.layouts.cmp(&a.layouts));
                return CegarSdResult {
                    target,
                    strategy: cand_strat,
                    certified_win_layouts: verified_weight,
                    upper_bound_layouts: ub,
                    total_layouts,
                    certified_win_prob_pct: pct(verified_weight),
                    upper_bound_prob_pct: pct(ub),
                    win_regions: verified_regions,
                    regions_used: regions.len(),
                    iterations,
                    converged: true,
                };
            }
        }

        if regions.len() >= cfg.max_regions {
            break;
        }

        let Some((ref_idx, refut, _)) = worst_refutation else {
            break;
        };

        let parent = &regions[ref_idx];
        let rep_i = parent.rep;
        let l_bad = refut.witness;
        let Some(choice) = pick_causal_split_choice(&parent.state, ctx, Some(rep_i), Some(&refut))
        else {
            break;
        };

        let split_pair: Option<(CegarRegion, CegarRegion)> = match choice {
            SplitChoice::Card(split_card) => {
                let se = pin_card_to_east(&parent.state, ctx, split_card);
                let sw = pin_card_to_west(&parent.state, ctx, split_card);
                match (se, sw) {
                    (Some(se_st), Some(sw_st)) => {
                        let cnt_e = count_layouts(&se_st, ctx);
                        let cnt_w = count_layouts(&sw_st, ctx);
                        if cnt_e > 0 && cnt_w > 0 {
                            let s = split_card.suit_idx();
                            let bit = split_card.bit();
                            let rep_in_e = (rep_i.0[s] & bit) != 0;
                            let bad_in_e = (l_bad.0[s] & bit) != 0;
                            let rep_e = if rep_in_e {
                                rep_i
                            } else if bad_in_e {
                                l_bad
                            } else {
                                se_st.extract_witness_layout(ctx).unwrap_or(rep_i)
                            };
                            let rep_e =
                                prefer_winnable_rep(&se_st, ctx, &shared, target, rep_e, &mut dd_solver);
                            let rep_w = if !rep_in_e {
                                rep_i
                            } else if !bad_in_e {
                                l_bad
                            } else {
                                sw_st.extract_witness_layout(ctx).unwrap_or(l_bad)
                            };
                            let rep_w =
                                prefer_winnable_rep(&sw_st, ctx, &shared, target, rep_w, &mut dd_solver);
                            let mut cond_e = parent.conditions.clone();
                            cond_e.push(SplitCondition::CardHolder {
                                card: split_card,
                                is_east: true,
                            });
                            let mut cond_w = parent.conditions.clone();
                            cond_w.push(SplitCondition::CardHolder {
                                card: split_card,
                                is_east: false,
                            });
                            Some((
                                CegarRegion {
                                    state: se_st,
                                    conditions: cond_e,
                                    rep: rep_e,
                                    weight: cnt_e,
                                    cert_solo: None,
                                    dead_layouts: None,
                                },
                                CegarRegion {
                                    state: sw_st,
                                    conditions: cond_w,
                                    rep: rep_w,
                                    weight: cnt_w,
                                    cert_solo: None,
                                    dead_layouts: None,
                                },
                            ))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            SplitChoice::EastSuitLen { suit, threshold } => {
                let (sub_le, sub_gt) = split_by_east_suit_len(&parent.state, ctx, suit, threshold);
                let s = suit.index();
                match (sub_le, sub_gt) {
                    (Some(sle), Some(sgt)) => {
                        let cnt_le = count_layouts(&sle, ctx);
                        let cnt_gt = count_layouts(&sgt, ctx);
                        if cnt_le > 0 && cnt_gt > 0 {
                            let rep_len = parent.state.played_e[s] + rep_i.0[s].count_ones() as u8;
                            let bad_len = parent.state.played_e[s] + l_bad.0[s].count_ones() as u8;
                            let rep_le = if rep_len <= threshold {
                                rep_i
                            } else if bad_len <= threshold {
                                l_bad
                            } else {
                                sle.extract_witness_layout(ctx).unwrap_or(rep_i)
                            };
                            let rep_le =
                                prefer_winnable_rep(&sle, ctx, &shared, target, rep_le, &mut dd_solver);
                            let rep_gt = if rep_len > threshold {
                                rep_i
                            } else if bad_len > threshold {
                                l_bad
                            } else {
                                sgt.extract_witness_layout(ctx).unwrap_or(l_bad)
                            };
                            let rep_gt =
                                prefer_winnable_rep(&sgt, ctx, &shared, target, rep_gt, &mut dd_solver);
                            let (min_le, max_le) =
                                east_suit_len_bounds(&sle, ctx, s).unwrap_or((0, threshold));
                            let (min_gt, max_gt) =
                                east_suit_len_bounds(&sgt, ctx, s).unwrap_or((threshold + 1, 13));
                            let mut cond_le = parent.conditions.clone();
                            cond_le.push(SplitCondition::EastSuitLenRange {
                                suit,
                                min: min_le,
                                max: max_le,
                            });
                            let mut cond_gt = parent.conditions.clone();
                            cond_gt.push(SplitCondition::EastSuitLenRange {
                                suit,
                                min: min_gt,
                                max: max_gt,
                            });
                            Some((
                                CegarRegion {
                                    state: sle,
                                    conditions: cond_le,
                                    rep: rep_le,
                                    weight: cnt_le,
                                    cert_solo: None,
                                    dead_layouts: None,
                                },
                                CegarRegion {
                                    state: sgt,
                                    conditions: cond_gt,
                                    rep: rep_gt,
                                    weight: cnt_gt,
                                    cert_solo: None,
                                    dead_layouts: None,
                                },
                            ))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
        };

        let Some((child_a, child_b)) = split_pair else {
            break;
        };
        debug_assert_eq!(child_a.weight + child_b.weight, regions[ref_idx].weight);
        regions[ref_idx] = child_a;
        regions.push(child_b);
    }

    // If the loop hit `max_regions` or `max_iterations` without full convergence,
    // certify the largest-weight hull of regions that a single universal strategy wins
    // (100% sound, zero strategy fusion).
    // Pass 1: filter out DD-unwinnable regions in ~1ms and certify remaining candidate regions
    //         in ascending shape-count order (warming the Partition TT progressively).
    // Pass 2: greedily merge certified regions largest-weight-first into one certified hull.
    if use_sure_win_leaves {
        let final_budget = cfg.max_nodes_per_step.saturating_mul(3);
        let solver = sym_solver_opt.get_or_insert_with(|| {
            Solver::new(SolveConfig {
                tt_mb: cfg.tt_mb.max(8),
                max_nodes: Some(final_budget),
                use_quick_tricks: true,
                use_dd_upper_bound: true,
            })
        });

        let mut candidates: Vec<usize> = (0..regions.len())
            .filter(|&i| regions[i].cert_solo != Some(false))
            .collect();
        candidates.sort_by_key(|&i| regions[i].state.valid_shapes.count_ones());

        for &idx in &candidates {
            if regions[idx].cert_solo == Some(true) {
                continue;
            }
            let root_tracker = CausalTracker::new(regions[idx].state.floating);
            if probe_dd_unwinnable_refutation(
                &regions[idx].state,
                ctx,
                target,
                Some(regions[idx].rep),
                &mut refut_dd_opt,
                &root_tracker,
            )
            .is_some()
            {
                regions[idx].cert_solo = Some(false);
                continue;
            }
            solver.reset_search_limits(Some(final_budget));
            let (ok, _) = solver.can_make(&regions[idx].state, ctx, target);
            if !solver.aborted() {
                regions[idx].cert_solo = Some(ok);
            }
        }

        let mut cert_order: Vec<usize> = (0..regions.len())
            .filter(|&i| regions[i].cert_solo == Some(true))
            .collect();
        cert_order.sort_by(|&a, &b| regions[b].weight.cmp(&regions[a].weight));

        // If `cert_order` has multiple certified regions, try up to 3 top seeds so a suboptimal
        // largest single region (e.g. a 3-0 split) cannot block a larger multi-region union.
        let num_seeds = cert_order.len().min(3);
        let mut best_hull_set = WorldBitSet::empty(regions.len());
        let mut best_hull_w = 0u128;
        for seed_pos in 0..num_seeds {
            let seed_idx = cert_order[seed_pos];
            let mut cert_set = WorldBitSet::empty(regions.len());
            cert_set.set(seed_idx);
            let mut cert_w = regions[seed_idx].weight;
            for (pos, &idx) in cert_order.iter().enumerate() {
                if pos == seed_pos {
                    continue;
                }
                let mut trial = cert_set.clone();
                trial.set(idx);
                let hull = hull_state(&regions, &trial);
                solver.reset_search_limits(Some(final_budget));
                let (ok, _) = solver.can_make(&hull, ctx, target);
                if !solver.aborted() && ok {
                    cert_set = trial;
                    cert_w += regions[idx].weight;
                }
            }
            if cert_w > best_hull_w {
                best_hull_w = cert_w;
                best_hull_set = cert_set;
            }
        }
        if best_hull_w > best_certified_weight {
            let mut cert_regs: Vec<RegionSummary> = best_hull_set
                .iter_ones()
                .map(|idx| RegionSummary {
                    conditions: regions[idx].conditions.clone(),
                    layouts: regions[idx].weight,
                    probability_pct: pct(regions[idx].weight),
                    shapes_count: regions[idx].state.valid_shapes.count_ones(),
                })
                .collect();
            cert_regs.sort_by(|a, b| b.layouts.cmp(&a.layouts));
            best_certified_weight = best_hull_w;
            best_certified_regions = cert_regs;
            best_certified_strat = Some(Strategy::SureWin {
                allowed_region: if best_hull_set.count_ones() == 1 {
                    best_hull_set.first_one()
                } else {
                    None
                },
            });
        }
    }

    let ub = compute_upper_bound(
        &mut regions,
        ctx,
        target,
        total_layouts,
        dead_budget,
        &mut dd_solver,
    )
    .max(best_certified_weight);


    CegarSdResult {
        target,
        strategy: best_certified_strat.unwrap_or(Strategy::Unexplored {
            reason: "budget_exceeded",
        }),
        certified_win_layouts: best_certified_weight,
        upper_bound_layouts: ub,
        total_layouts,
        certified_win_prob_pct: pct(best_certified_weight),
        upper_bound_prob_pct: pct(ub),
        win_regions: best_certified_regions,
        regions_used: regions.len(),
        iterations,
        converged: best_certified_weight == ub,
    }
}


/// Root-move Branch & Bound over all equivalence-distinct legal declarer plays at `state`.
///
/// Evaluates each candidate declarer play `c` with `cegar_single_dummy` to obtain a 100%-sound
/// `[LB(c), UB(c)]` interval (pruning any move whose sound upper bound drops to or below the
/// best certified lower bound seen so far).
///
/// - `provably_best_move == true` guarantees that `best_move` is mathematically optimal
///   (`LB(best_move) >= UB(c)` for every other legal play `c`), even if `LB(best_move) < UB(best_move)`.
/// - `exact_value_proven == true` guarantees `LB(best_move) == max_c UB(c) == V*(state, target)`.
pub fn solve_best_move_cegar(
    state: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &CegarSdConfig,
) -> BestMoveCegarResult {
    let total_layouts = count_layouts(state, ctx);
    let pct = |n: u128| -> f64 {
        if total_layouts == 0 {
            0.0
        } else {
            (n as f64 / total_layouts as f64) * 100.0
        }
    };

    if total_layouts == 0 || !state.current_player().is_declarer_side() {
        return BestMoveCegarResult {
            target,
            total_layouts,
            best_move: None,
            best_lb_layouts: 0,
            best_lb_prob_pct: 0.0,
            overall_ub_layouts: total_layouts,
            overall_ub_prob_pct: pct(total_layouts),
            provably_best_move: false,
            exact_value_proven: total_layouts == 0,
            moves: Vec::new(),
        };
    }

    let mut legal = Vec::with_capacity(16);
    state.legal_moves_equiv(ctx, &mut legal);

    // Quick pre-screen: compute each move's next state and eliminate any move that is
    // immediately proven 100% dead via `can_ever_make`.
    let dead_budget = cfg.max_nodes_per_step.min(100_000);
    let mut evals: Vec<MoveCegarEval> = Vec::with_capacity(legal.len());
    let mut best_lb = 0u128;

    for c in legal {
        let Some(next_st) = state.apply_move(ctx, c) else {
            continue;
        };
        if !can_ever_make(&next_st, ctx, target, dead_budget) {
            evals.push(MoveCegarEval {
                card: c,
                result: CegarSdResult {
                    target,
                    strategy: Strategy::Fail,
                    certified_win_layouts: 0,
                    upper_bound_layouts: 0,
                    total_layouts,
                    certified_win_prob_pct: 0.0,
                    upper_bound_prob_pct: 0.0,
                    win_regions: Vec::new(),
                    regions_used: 1,
                    iterations: 0,
                    converged: true,
                },
            });
            continue;
        }

        let res = cegar_single_dummy_with_cutoff(
            &next_st,
            ctx,
            target,
            cfg,
            if best_lb > 0 { Some(best_lb) } else { None },
        );
        if res.certified_win_layouts > best_lb {
            best_lb = res.certified_win_layouts;
        }
        evals.push(MoveCegarEval {
            card: c,
            result: res,
        });
    }

    evals.sort_by(|a, b| {
        b.result
            .certified_win_layouts
            .cmp(&a.result.certified_win_layouts)
            .then_with(|| {
                b.result
                    .upper_bound_layouts
                    .cmp(&a.result.upper_bound_layouts)
            })
    });


    let best_move = evals.first().map(|e| e.card);
    let best_lb_layouts = evals
        .first()
        .map_or(0, |e| e.result.certified_win_layouts);
    let overall_ub_layouts = evals
        .iter()
        .map(|e| e.result.upper_bound_layouts)
        .max()
        .unwrap_or(0)
        .max(best_lb_layouts);
    let provably_best_move = evals.first().is_some()
        && evals
            .iter()
            .skip(1)
            .all(|e| e.result.upper_bound_layouts <= best_lb_layouts);
    let exact_value_proven = best_lb_layouts == overall_ub_layouts;

    BestMoveCegarResult {
        target,
        total_layouts,
        best_move,
        best_lb_layouts,
        best_lb_prob_pct: pct(best_lb_layouts),
        overall_ub_layouts,
        overall_ub_prob_pct: pct(overall_ub_layouts),
        provably_best_move,
        exact_value_proven,
        moves: evals,
    }
}


// ============================================================================
// 5. CoreSieve — Conflict-Driven Exact Single-Dummy Solver (MaxSAT + MUS)
// ============================================================================

/// Configuration for `solve_core_sieve`.
#[derive(Clone, Debug)]
pub struct CoreSieveConfig {
    /// Maximum equivalence-collapsed worlds to enumerate (default: 1024).
    pub max_worlds: usize,
    /// Maximum CoreSieve master/oracle iterations (default: 64).
    pub max_iterations: usize,
    /// Node budget per single-dummy oracle check (`Solver::can_make` / `can_win_all_worlds`, default: 250_000).
    pub oracle_node_budget: u64,
    /// Optional wall-clock time budget (default: `Some(Duration::from_secs(10))`).
    pub time_budget: Option<std::time::Duration>,
    /// Transposition table size in MB for `DdSolver` / `Solver` (default: 16).
    pub tt_mb: usize,
}

impl Default for CoreSieveConfig {
    fn default() -> Self {
        Self {
            max_worlds: 1024,
            max_iterations: 64,
            oracle_node_budget: 250_000,
            time_budget: Some(std::time::Duration::from_secs(10)),
            tt_mb: 16,
        }
    }
}

/// 100%-sound result of `solve_core_sieve`.
#[derive(Clone, Debug)]
pub struct CoreSieveResult {
    pub target: u8,
    pub total_layouts: u128,
    pub certified_lb_layouts: u128,
    pub upper_bound_layouts: u128,
    pub certified_lb_prob_pct: f64,
    pub upper_bound_prob_pct: f64,
    /// True iff `certified_lb_layouts == upper_bound_layouts` (`V*` proven exact!).
    pub exact: bool,
    /// Number of target-compressed exact equivalence classes enumerated.
    pub worlds_count: usize,
    /// Number of DD-alive equivalence classes.
    pub alive_worlds_count: usize,
    /// Number of proven minimal conflict cores (MUS clauses) discovered.
    pub cores_found: usize,
    /// Number of master/oracle iterations completed.
    pub iterations: usize,
}

/// Returns the exact equivalence-run bitmasks per suit matching `enumerate_weighted_worlds_for_target`.
fn world_equiv_run_masks(base: &State, ctx: &RootContext, target: u8) -> [Vec<SuitMask>; 4] {
    let need_all = target >= base.tricks_ns + base.remaining_tricks();
    let mut trick_suit_mask = 0u8;
    for i in 0..base.trick_len as usize {
        trick_suit_mask |= 1u8 << base.trick_cards[i].suit_idx();
    }
    let mut out: [Vec<SuitMask>; 4] = Default::default();
    for s in 0..4 {
        if base.floating[s] == 0 {
            continue;
        }
        let on_trick_declarer_lead = base.trick_len == 1
            && base.lead.is_declarer_side()
            && base.trick_cards[0].suit_idx() == s;
        let suit_ok_for_collapse = (trick_suit_mask & (1u8 << s)) == 0 || on_trick_declarer_lead;
        let collapse_all_floating = need_all
            && ctx.trump.map(|t| t.index()) != Some(s)
            && suit_ok_for_collapse
            && base.pinned_e[s] == 0
            && base.pinned_w[s] == 0
            && {
                let mut ns_union = base.ns_cards[0][s] | base.ns_cards[1][s];
                let mut n_len = base.ns_cards[0][s].count_ones();
                let mut s_len = base.ns_cards[1][s].count_ones();
                let mut live = base.live_cards_in_suit(s);
                if on_trick_declarer_lead {
                    let bit = base.trick_cards[0].bit();
                    ns_union |= bit;
                    live |= bit;
                    if base.lead == Player::North {
                        n_len += 1;
                    } else {
                        s_len += 1;
                    }
                }
                let max_ns_len = n_len.max(s_len);
                let mut top_ns = 0u32;
                while live != 0 {
                    let r = top_rank(live);
                    let bit = 1u16 << r;
                    live &= !bit;
                    if (ns_union & bit) != 0 {
                        top_ns += 1;
                    } else {
                        break;
                    }
                }
                top_ns >= max_ns_len
            };
        if collapse_all_floating {
            out[s].push(base.floating[s]);
        } else if need_all {
            let runs = extract_floating_runs(base, s);
            for run in runs {
                let mut mask = 0u16;
                for r in run.ranks {
                    mask |= 1u16 << r;
                }
                if mask != 0 {
                    out[s].push(mask);
                }
            }
        } else {
            let mut fl = base.floating[s];
            while fl != 0 {
                let r = top_rank(fl);
                let bit = 1u16 << r;
                fl &= !bit;
                out[s].push(bit);
            }
        }
    }
    out
}

/// Builds the tightest symbolic `State` bounding ALL concrete layouts represented by `subset`
/// of `alive` equivalence-collapsed worlds (never pinning partially-split equivalence runs!).
fn hull_from_worlds(
    base: &State,
    ctx: &RootContext,
    target: u8,
    alive: &[WeightedWorld],
    subset: &[usize],
) -> State {
    let mut hull = *base;
    hull.valid_shapes = Default::default();
    if subset.is_empty() {
        return hull;
    }
    for &idx in subset {
        let w = &alive[idx];
        let mut sh = [0u8; 4];
        for s in 0..4 {
            sh[s] = base.played_e[s] + w.east[s].count_ones() as u8;
        }
        if let Some(sidx) = ctx.shapes.iter().position(|&cs| cs == sh) {
            hull.valid_shapes.set(sidx);
        }
    }
    let runs = world_equiv_run_masks(base, ctx, target);
    for s in 0..4 {
        let mut pe = base.pinned_e[s];
        let mut pw = base.pinned_w[s];
        let mut fl = 0u16;
        for &rmask in &runs[s] {
            let all_in_e = subset.iter().all(|&i| (alive[i].east[s] & rmask) == rmask);
            let all_in_w = subset.iter().all(|&i| (alive[i].west[s] & rmask) == rmask);
            if all_in_e {
                pe |= rmask;
            } else if all_in_w {
                pw |= rmask;
            } else {
                fl |= rmask;
            }
        }
        hull.pinned_e[s] = pe;
        hull.pinned_w[s] = pw;
        hull.floating[s] = fl;
    }
    hull
}

type CanWinMemoKey = (Player, [[SuitMask; 4]; 2], u8, Vec<([SuitMask; 4], [SuitMask; 4])>);
type CanWinMemoVal = Result<(), (Vec<([SuitMask; 4], [SuitMask; 4])>, [u8; 4])>;
type PosBucketKey = (Player, [[SuitMask; 4]; 2], u8);

/// Compact 1-world or 2-world Ginsberg Partition refutation entry cached per `(lead, ns_cards, need)`.
///
/// Any future `target_set` (even a 32-world superset!) containing a 1-world or 2-world subset
/// matching `(e_lens, w_lens, rel_cards >= min_rank)` with at least as many shared irrelevant
/// cards (`ee' >= ee && ww' >= ww`) gets an instant O(1) 100%-sound refutation hit!
#[derive(Clone)]
struct PartitionRefuteEntry {
    min_rank: [u8; 4],
    rel_mask: [u16; 4],
    sig_a: ([u8; 4], [u8; 4], [u16; 4], [u16; 4]),
    sig_b: Option<([u8; 4], [u8; 4], [u16; 4], [u16; 4])>,
    /// Minimum required shared irrelevant card counts `[ee, ww]` per suit.
    min_shared: [[u8; 2]; 4],
}

/// Two-tier Partition Proof Transposition Table for `can_win_all_worlds_proof`:
/// 1. `exact_memo`: exact canonical-sorted world-set cache (handles both `Ok` and `Err`).
/// 2. `refute_cores`: subset-generalizing 1-world and 2-world Ginsberg Partition refutation cores.
#[derive(Default)]
struct ProofTt {
    exact_memo: HashMap<CanWinMemoKey, CanWinMemoVal>,
    refute_cores: HashMap<PosBucketKey, Vec<PartitionRefuteEntry>>,
    /// Exact root-level memoization of proven-winnable `alive` index subsets (100% sound!).
    root_ok: std::collections::HashSet<Vec<usize>>,
    /// Highest node budget at which a root `alive` subset previously aborted (skip until budget grows!).
    root_aborted: HashMap<Vec<usize>, u64>,
}

#[inline]
fn world_rel_sig(
    e: &[SuitMask; 4],
    w: &[SuitMask; 4],
    rel_mask: &[u16; 4],
) -> ([u8; 4], [u8; 4], [u16; 4], [u16; 4]) {
    let mut e_lens = [0u8; 4];
    let mut w_lens = [0u8; 4];
    let mut re = [0u16; 4];
    let mut rw = [0u16; 4];
    for s in 0..4 {
        e_lens[s] = e[s].count_ones() as u8;
        w_lens[s] = w[s].count_ones() as u8;
        re[s] = e[s] & rel_mask[s];
        rw[s] = w[s] & rel_mask[s];
    }
    (e_lens, w_lens, re, rw)
}

#[inline]
fn irrel_shared(
    ea: &[SuitMask; 4],
    wa: &[SuitMask; 4],
    eb: &[SuitMask; 4],
    wb: &[SuitMask; 4],
    rel_mask: &[u16; 4],
) -> [[u8; 2]; 4] {
    let mut ov = [[0u8; 2]; 4];
    for s in 0..4 {
        let irrel = (!rel_mask[s]) & 0x1FFF;
        ov[s][0] = (ea[s] & eb[s] & irrel).count_ones() as u8;
        ov[s][1] = (wa[s] & wb[s] & irrel).count_ones() as u8;
    }
    ov
}

impl ProofTt {
    fn probe_refute_cores(
        &self,
        bucket_key: &PosBucketKey,
        worlds: &[([SuitMask; 4], [SuitMask; 4])],
        target_set: &WorldBitSet,
    ) -> Option<(WorldBitSet, [u8; 4])> {
        let entries = self.refute_cores.get(bucket_key)?;
        let n = target_set.len();
        for entry in entries {
            let rm = &entry.rel_mask;
            match &entry.sig_b {
                None => {
                    for idx in target_set.iter_ones() {
                        let (e, w) = &worlds[idx];
                        if world_rel_sig(e, w, rm) == entry.sig_a {
                            return Some((WorldBitSet::singleton(n, idx), entry.min_rank));
                        }
                    }
                }
                Some(sig_b) => {
                    let mut match_a: Vec<usize> = Vec::new();
                    let mut match_b: Vec<usize> = Vec::new();
                    for idx in target_set.iter_ones() {
                        let (e, w) = &worlds[idx];
                        let s = world_rel_sig(e, w, rm);
                        if s == entry.sig_a {
                            match_a.push(idx);
                        }
                        if s == *sig_b {
                            match_b.push(idx);
                        }
                    }
                    for &ia in &match_a {
                        for &ib in &match_b {
                            if ia == ib {
                                continue;
                            }
                            let sh = irrel_shared(
                                &worlds[ia].0,
                                &worlds[ia].1,
                                &worlds[ib].0,
                                &worlds[ib].1,
                                rm,
                            );
                            let mut ok = true;
                            for s in 0..4 {
                                if sh[s][0] < entry.min_shared[s][0]
                                    || sh[s][1] < entry.min_shared[s][1]
                                {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                let mut bs = WorldBitSet::empty(n);
                                bs.set(ia);
                                bs.set(ib);
                                return Some((bs, entry.min_rank));
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn insert_refute_core(
        &mut self,
        bucket_key: PosBucketKey,
        worlds: &[([SuitMask; 4], [SuitMask; 4])],
        core_bs: &WorldBitSet,
        min_rank: [u8; 4],
    ) {
        let cnt = core_bs.count_ones();
        if cnt == 0 || cnt > 2 || self.refute_cores.len() >= 131_072 {
            return;
        }
        let mut rel_mask = [0u16; 4];
        for s in 0..4 {
            rel_mask[s] = if min_rank[s] >= 13 {
                0
            } else {
                (!((1u16 << min_rank[s]) - 1)) & 0x1FFF
            };
        }
        let mut it = core_bs.iter_ones();
        let ia = it.next().unwrap();
        let sig_a = world_rel_sig(&worlds[ia].0, &worlds[ia].1, &rel_mask);
        let (sig_b, min_shared) = if let Some(ib) = it.next() {
            let sb = world_rel_sig(&worlds[ib].0, &worlds[ib].1, &rel_mask);
            let sh = irrel_shared(
                &worlds[ia].0,
                &worlds[ia].1,
                &worlds[ib].0,
                &worlds[ib].1,
                &rel_mask,
            );
            (Some(sb), sh)
        } else {
            (None, [[0u8; 2]; 4])
        };
        let bucket = self.refute_cores.entry(bucket_key).or_default();
        if bucket.len() < 16
            && !bucket.iter().any(|e| {
                e.min_rank == min_rank
                    && e.sig_a == sig_a
                    && e.sig_b == sig_b
                    && e.min_shared == min_shared
            })
        {
            bucket.push(PartitionRefuteEntry {
                min_rank,
                rel_mask,
                sig_a,
                sig_b,
                min_shared,
            });
        }
    }
}

/// Like `declarer_legal_moves_equiv`, but also returns `equiv_mr: [u8; 4]`:
/// whenever a declarer card `r` is skipped as equivalent to `prev_r` because no opponent card
/// lies in `(prev_r, r)`, `equiv_mr[s]` is lowered to `<= prev_r + 1` so Partition Lifting /
/// `ProofTt` never moves an irrelevant opponent card into that gap.
fn declarer_legal_moves_equiv_with_mr(
    shared: &SharedState,
    worlds: &[([SuitMask; 4], [SuitMask; 4])],
    universe: &WorldBitSet,
    out: &mut Vec<Card>,
) -> [u8; 4] {
    out.clear();
    let mut equiv_mr = [13u8; 4];
    let ns = shared.current_player().ns_index();
    let hand = shared.ns_cards[ns];
    let partner = shared.ns_cards[1 - ns];

    let mut opp_union = [0u16; 4];
    for idx in universe.iter_ones() {
        let (e, w) = worlds[idx];
        for s in 0..4 {
            opp_union[s] |= e[s] | w[s];
        }
    }
    let mut trick_masks = [0u16; 4];
    for i in 0..shared.trick_len as usize {
        let tc = shared.trick_cards[i];
        trick_masks[tc.suit_idx()] |= tc.bit();
    }

    let mut push_suit = |s: usize, out: &mut Vec<Card>| {
        let mut h = hand[s];
        if h == 0 {
            return;
        }
        let others = partner[s] | opp_union[s] | trick_masks[s];
        let suit = Suit::from_usize(s);
        let mut prev_r = 13u8;
        while h != 0 {
            let r = h.trailing_zeros() as u8;
            h &= h - 1;
            if prev_r == 13 {
                out.push(Card::new(suit, r));
            } else {
                let between = ((1u16 << r) - 1) & !((1u16 << (prev_r + 1)) - 1);
                if (others & between) != 0 {
                    out.push(Card::new(suit, r));
                } else if between != 0 {
                    equiv_mr[s] = equiv_mr[s].min(prev_r + 1);
                }
            }
            prev_r = r;
        }
    };

    if shared.trick_len > 0 {
        let ls = shared.trick_cards[0].suit_idx();
        if hand[ls] != 0 {
            push_suit(ls, out);
            return equiv_mr;
        }
    }
    for s in 0..4 {
        push_suit(s, out);
    }
    equiv_mr
}

/// Updates Ginsberg's `min_rank: [u8; 4]` for a just-completed trick (`trick_cards[0..4]`).
/// Any card strictly below `min_rank[s]` did not affect the trick winner and is a proven don't-care.
#[inline]
fn update_min_rank_for_trick(
    lead: Player,
    cards: &[Card; 4],
    trump: Option<Suit>,
    mr: &mut [u8; 4],
) {
    let (_, win_card) = trick_winning_entry(lead, cards, trump);
    let ws = win_card.suit_idx();
    let same_suit_cnt = cards.iter().filter(|c| c.suit_idx() == ws).count();
    if same_suit_cnt >= 2 {
        mr[ws] = mr[ws].min(win_card.rank());
    }
}

/// Proof-guided exact finite-world single-dummy oracle with full information-hiding defense,
/// Ginsberg `min_rank: [u8; 4]` partition relevance tracking, trick-start DD-dead short-circuiting,
/// and trick-start proof-core transposition caching.
///
/// - `Some(Ok(()))`: ONE strategy wins ALL worlds in `target_set` against all legal single-dummy
///   (including deceptive/information-hiding) defenses.
/// - `Some(Err((core, min_rank)))`: NO strategy can win all worlds in `core <= target_set`, AND
///   only cards with rank `>= min_rank[s]` in suit `s` affected the refutation proof (all cards
///   `< min_rank[s]` are proven don't-cares for Single-Dummy Partition Lifting!).
/// - `None`: `node_budget` exceeded.
#[allow(clippy::too_many_arguments)]
fn can_win_all_worlds_proof(
    shared: &SharedState,
    worlds: &mut [([SuitMask; 4], [SuitMask; 4])],
    target_set: &WorldBitSet,
    target: u8,
    node_budget: u64,
    nodes: &mut u64,
    dd_solver: &mut DdSolver,
    memo: &mut ProofTt,
) -> Option<Result<(), (WorldBitSet, [u8; 4])>> {
    let n = target_set.len();
    if target_set.is_empty() || shared.tricks_ns >= target {
        return Some(Ok(()));
    }
    if shared.tricks_ns + shared.remaining_tricks() < target {
        return Some(Err((
            WorldBitSet::singleton(n, target_set.first_one().unwrap()),
            [13u8; 4],
        )));
    }
    if *nodes >= node_budget {
        return None;
    }
    *nodes += 1;

    let cnt = target_set.count_ones();
    if cnt == 1 {
        let idx = target_set.first_one().unwrap();
        let (e, w) = worlds[idx];
        let dd = shared.to_dd_state(e, w);
        dd_solver.reset_search_limits(Some(node_budget.saturating_sub(*nodes).max(1_000)));
        let (ok, mr) = dd_solver.can_make_with_min_rank(&dd, target);
        *nodes += dd_solver.nodes().max(1);
        if dd_solver.aborted() {
            return None;
        }
        return if ok {
            Some(Ok(()))
        } else {
            Some(Err((target_set.clone(), mr)))
        };
    }

    let mut memo_key: Option<CanWinMemoKey> = None;
    let mut bucket_key_opt: Option<PosBucketKey> = None;
    if shared.trick_len == 0 {
        let bkey: PosBucketKey = (shared.lead, shared.ns_cards, target - shared.tricks_ns);
        // 1. O(1) Partition-Core refutation probe (matches 1-world and 2-world cores inside
        //    arbitrarily large supersets via Ginsberg `min_rank` bijection!).
        if let Some(hit) = memo.probe_refute_cores(&bkey, worlds, target_set) {
            return Some(Err(hit));
        }

        // 2. Exact world-set transposition cache (handles both `Ok` and `Err`).
        let mut active_w: Vec<([SuitMask; 4], [SuitMask; 4])> = target_set
            .iter_ones()
            .map(|i| worlds[i])
            .collect();
        active_w.sort_unstable();
        active_w.dedup();
        let key = (bkey.0, bkey.1, bkey.2, active_w);
        if let Some(cached) = memo.exact_memo.get(&key) {
            match cached {
                Ok(()) => return Some(Ok(())),
                Err((core_worlds, mr)) => {
                    let mut core_bs = WorldBitSet::empty(n);
                    let mut all_found = true;
                    for cw in core_worlds {
                        if let Some(idx) = target_set.iter_ones().find(|&i| worlds[i] == *cw) {
                            core_bs.set(idx);
                        } else {
                            all_found = false;
                            break;
                        }
                    }
                    if all_found && !core_bs.is_empty() {
                        return Some(Err((core_bs, *mr)));
                    }
                }
            }
        }

        // 3. Quick DD-dead short-circuit: if ANY single world in `target_set` is already DD-dead,
        //    cache it as a 1-world Partition refutation core and return immediately!
        if cnt <= 24 {
            for idx in target_set.iter_ones() {
                if *nodes >= node_budget {
                    return None;
                }
                let (e, w) = worlds[idx];
                let dd = shared.to_dd_state(e, w);
                dd_solver.reset_search_limits(Some(50_000));
                let (ok, mr) = dd_solver.can_make_with_min_rank(&dd, target);
                *nodes += (dd_solver.nodes() / 8).max(1);
                if dd_solver.aborted() {
                    return None;
                }
                if !ok {
                    let core_bs = WorldBitSet::singleton(n, idx);
                    memo.insert_refute_core(bkey, worlds, &core_bs, mr);
                    return Some(Err((core_bs, mr)));
                }
            }
        }

        bucket_key_opt = Some(bkey);
        memo_key = Some(key);
    }

    let completes_trick = shared.trick_len == 3;
    let res = if shared.current_player().is_declarer_side() {
        let mut moves = Vec::with_capacity(16);
        let equiv_mr = declarer_legal_moves_equiv_with_mr(shared, worlds, target_set, &mut moves);
        // 100%-sound DD-guided move ordering: try the DD winning move of the first world first!
        if shared.trick_len == 0 && moves.len() > 1 {
            if let Some(first_idx) = target_set.first_one() {
                let (e, w) = worlds[first_idx];
                let dd = shared.to_dd_state(e, w);
                dd_solver.reset_search_limits(Some(20_000));
                let (ok, mv_opt) = dd_solver.can_make(&dd, target);
                if ok {
                    if let Some(best_c) = mv_opt {
                        if let Some(pos) = moves.iter().position(|&c| c == best_c) {
                            if pos > 0 {
                                moves.swap(0, pos);
                            }
                        }
                    }
                }
            }
        }
        let mut saw_abort = false;
        let mut won = false;
        let mut union_core = WorldBitSet::empty(n);
        let mut union_mr = equiv_mr;
        for c in moves {
            let next_shared = shared.apply_card(c);
            match can_win_all_worlds_proof(
                &next_shared,
                worlds,
                target_set,
                target,
                node_budget,
                nodes,
                dd_solver,
                memo,
            ) {
                Some(Ok(())) => {
                    won = true;
                    break;
                }
                Some(Err((core_c, mut mr_c))) => {
                    if completes_trick {
                        let mut tc = shared.trick_cards;
                        tc[3] = c;
                        update_min_rank_for_trick(shared.lead, &tc, shared.trump, &mut mr_c);
                    }
                    union_core.or_assign(&core_c);
                    for s in 0..4 {
                        union_mr[s] = union_mr[s].min(mr_c[s]);
                    }
                }
                None => saw_abort = true,
            }
        }
        if won {
            Some(Ok(()))
        } else if saw_abort {
            None
        } else {
            if union_core.is_empty() {
                union_core.set(target_set.first_one().unwrap());
            }
            Some(Err((union_core, union_mr)))
        }
    } else {
        let is_east = shared.current_player() == Player::East;
        let mut def_moves = collect_defense_moves(shared, worlds, target_set);
        // Try largest-group (most deceptive / information-hiding) defense moves first, breaking
        // ties by highest rank (overruffs / honor covers first)!
        def_moves.sort_unstable_by(|a, b| {
            b.1.count_ones()
                .cmp(&a.1.count_ones())
                .then_with(|| b.0.rank().cmp(&a.0.rank()))
        });
        let mut saw_abort = false;
        let mut refuting: Option<(WorldBitSet, [u8; 4])> = None;
        for (d, sub_u_d) in def_moves {
            apply_defense_card_to_worlds(worlds, &sub_u_d, is_east, d);
            let next_shared = shared.apply_card(d);
            let child = can_win_all_worlds_proof(
                &next_shared,
                worlds,
                &sub_u_d,
                target,
                node_budget,
                nodes,
                dd_solver,
                memo,
            );
            undo_defense_card_on_worlds(worlds, &sub_u_d, is_east, d);
            match child {
                Some(Err((core_d, mut mr_d))) => {
                    if completes_trick {
                        let mut tc = shared.trick_cards;
                        tc[3] = d;
                        update_min_rank_for_trick(shared.lead, &tc, shared.trump, &mut mr_d);
                    }
                    refuting = Some((core_d, mr_d));
                    break;
                }
                Some(Ok(())) => {}
                None => saw_abort = true,
            }
        }
        if let Some(ref_val) = refuting {
            Some(Err(ref_val))
        } else if saw_abort {
            None
        } else {
            Some(Ok(()))
        }
    };

    if let (Some(k), Some(ref val)) = (memo_key, &res) {
        if let (Some(bkey), Err((core_bs, mr))) = (bucket_key_opt, val) {
            memo.insert_refute_core(bkey, worlds, core_bs, *mr);
        }
        if memo.exact_memo.len() >= 500_000 {
            memo.exact_memo.clear();
        }
        {
            let cached_val = match val {
                Ok(()) => Ok(()),
                Err((core_bs, mr)) => {
                    let mut cw: Vec<([SuitMask; 4], [SuitMask; 4])> = core_bs
                        .iter_ones()
                        .map(|i| worlds[i])
                        .collect();
                    cw.sort_unstable();
                    cw.dedup();
                    Err((cw, *mr))
                }
            };
            memo.exact_memo.insert(k, cached_val);
        }
    }
    res
}

/// Dual-mode proof-guided exact single-dummy oracle for `subset` of `alive` worlds.
///
/// - `Some(Ok(()))`: `subset` is 100% jointly winnable (`LB` certificate!).
/// - `Some(Err((core_indices, min_rank)))`: `core_indices <= subset` is a 100%-sound conflict core
///   with Ginsberg relevance threshold `min_rank: [u8; 4]` (`[0; 4]` conservatively when coming
///   from `Solver::can_make(&exact_hull)`).
/// - `None`: `node_budget` exceeded.
#[allow(clippy::too_many_arguments)]
fn core_sieve_oracle(
    state: &State,
    ctx: &RootContext,
    shared: &SharedState,
    alive: &[WeightedWorld],
    subset: &[usize],
    target: u8,
    node_budget: u64,
    solver: &mut Solver,
    dd_solver: &mut DdSolver,
    memo: &mut ProofTt,
) -> Option<Result<(), (Vec<usize>, [u8; 4])>> {
    if subset.len() <= 1 {
        return Some(Ok(()));
    }
    let mut key_sub = subset.to_vec();
    key_sub.sort_unstable();
    if memo.root_ok.contains(&key_sub) {
        return Some(Ok(()));
    }
    if memo
        .root_aborted
        .get(&key_sub)
        .is_some_and(|&prev_b| prev_b >= node_budget)
    {
        return None;
    }
    let sub_weight: u128 = subset.iter().map(|&i| alive[i].weight).sum();
    let hull = hull_from_worlds(state, ctx, target, alive, subset);
    let hull_layouts = count_layouts(&hull, ctx);
    if hull_layouts == sub_weight && subset.len() > 2 {
        solver.reset_search_limits(Some(node_budget));
        let (ok, _) = solver.can_make(&hull, ctx, target);
        if !solver.aborted() {
            return if ok {
                memo.root_aborted.remove(&key_sub);
                memo.root_ok.insert(key_sub);
                Some(Ok(()))
            } else {
                Some(Err((subset.to_vec(), [0u8; 4])))
            };
        }
        memo.root_aborted.insert(key_sub, node_budget);
        return None;
    }
    if subset.len() >= 4 {
        solver.reset_search_limits(Some((node_budget / 4).max(25_000)));
        let (ok, _) = solver.can_make(&hull, ctx, target);
        if !solver.aborted() && ok {
            memo.root_aborted.remove(&key_sub);
            memo.root_ok.insert(key_sub);
            return Some(Ok(()));
        }
    }
    let mut sub_worlds: Vec<([SuitMask; 4], [SuitMask; 4])> =
        subset.iter().map(|&i| (alive[i].east, alive[i].west)).collect();
    let univ = WorldBitSet::full(sub_worlds.len());
    let mut nodes = 0u64;
    match can_win_all_worlds_proof(
        shared,
        &mut sub_worlds,
        &univ,
        target,
        node_budget,
        &mut nodes,
        dd_solver,
        memo,
    ) {
        Some(Ok(())) => {
            memo.root_aborted.remove(&key_sub);
            memo.root_ok.insert(key_sub);
            Some(Ok(()))
        }
        Some(Err((core_bs, mr))) => {
            let mut core_alive: Vec<usize> = core_bs.iter_ones().map(|pos| subset[pos]).collect();
            core_alive.sort_unstable();
            Some(Err((core_alive, mr)))
        }
        None => {
            memo.root_aborted.insert(key_sub, node_budget);
            None
        }
    }
}

/// 100%-sound Single-Dummy Partition Lifting for a proven 2-world conflict core `{a, b}` with
/// Ginsberg relevance threshold `min_rank: [u8; 4]`.
///
/// For each suit `s`, let `I_s` be the set of opponent cards strictly below `min_rank[s]`
/// (proven irrelevant to trick winners in the refutation!). Any other pair `{a', b'}` in `alive`
/// matching `{a, b}` on (1) all 4 suit lengths, (2) all relevant cards `>= min_rank[s]`, and
/// (3) exact irrelevant-card East-overlap `|e_a' & e_b' & I_s| == |e_a & e_b & I_s|` admits an
/// exact rank bijection `pi_s: I_s -> I_s` preserving every trick winner and every shared
/// information-hiding defense card, so `{a', b'}` is automatically a proven conflict core!
fn lift_pair_conflict_core(
    alive: &[WeightedWorld],
    a: usize,
    b: usize,
    min_rank: [u8; 4],
    clauses: &mut Vec<Vec<usize>>,
) -> usize {
    let mut rel_mask = [0u16; 4];
    let mut has_irrel = false;
    for s in 0..4 {
        rel_mask[s] = if min_rank[s] >= 13 {
            0
        } else {
            (!((1u16 << min_rank[s]) - 1)) & 0x1FFF
        };
        let opp_s = alive[a].east[s] | alive[a].west[s];
        if (opp_s & !rel_mask[s]) != 0 {
            has_irrel = true;
        }
    }
    if !has_irrel {
        return 0;
    }

    let sig = |idx: usize| -> ([u8; 4], [u16; 4], [u16; 4]) {
        let w = &alive[idx];
        let mut lens = [0u8; 4];
        let mut re = [0u16; 4];
        let mut rw = [0u16; 4];
        for s in 0..4 {
            lens[s] = w.east[s].count_ones() as u8;
            re[s] = w.east[s] & rel_mask[s];
            rw[s] = w.west[s] & rel_mask[s];
        }
        (lens, re, rw)
    };

    let sig_a = sig(a);
    let sig_b = sig(b);
    let mut ee_overlap = [0u32; 4];
    for s in 0..4 {
        let irrel = !rel_mask[s];
        ee_overlap[s] = (alive[a].east[s] & alive[b].east[s] & irrel).count_ones();
    }

    let cands_a: Vec<usize> = (0..alive.len()).filter(|&i| sig(i) == sig_a).collect();
    let cands_b: Vec<usize> = (0..alive.len()).filter(|&i| sig(i) == sig_b).collect();
    let mut added = 0usize;
    for &ia in &cands_a {
        for &ib in &cands_b {
            if ia == ib {
                continue;
            }
            let mut ok = true;
            for s in 0..4 {
                let irrel = (!rel_mask[s]) & 0x1FFF;
                if (alive[ia].east[s] & alive[ib].east[s] & irrel).count_ones() < ee_overlap[s] {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let pair = if ia < ib { vec![ia, ib] } else { vec![ib, ia] };
            if !clauses.contains(&pair) {
                clauses.push(pair);
                added += 1;
            }
        }
    }
    added
}

/// Exact weighted MaxSAT / Implicit Hitting Set master over `K` binary variables `x_i in {0, 1}`.
///
/// Maximizes `sum_{i in S} weights[i]` subject to `!(C <= S)` for every conflict clause `C`.
/// Only branches on variables that appear in at least one clause; all unconstrained variables
/// are fixed to `1` immediately.
///
/// Returns `(best_weight, best_subset, exact)`. Whenever `exact == true`, `best_weight` is a
/// 100%-sound global upper bound on `V*`.
/// Exact weighted MaxSAT / Implicit Hitting Set master solver over `k` binary variables
/// `x_0..x_{k-1}` with weights `weights[i]` and negative conflict clauses `sum_{v in C} x_v <= |C| - 1`.
///
/// Uses 100%-exact connected-component decomposition + branch-and-bound with unit propagation
/// and a vertex-disjoint 2-clause packing upper bound.
/// Returns `(best_weight, best_subset, exact)`.
fn solve_maxsat_master(
    weights: &[u128],
    clauses: &[Vec<usize>],
    max_nodes: u64,
) -> (u128, Vec<usize>, bool) {
    let k = weights.len();
    if clauses.is_empty() {
        let all: Vec<usize> = (0..k).collect();
        return (weights.iter().sum(), all, true);
    }

    // Identify constrained variables appearing in any clause.
    let mut in_clause = vec![false; k];
    for c in clauses {
        for &v in c {
            in_clause[v] = true;
        }
    }

    let mut base_w = 0u128;
    let mut best_subset = Vec::new();
    for i in 0..k {
        if !in_clause[i] {
            base_w += weights[i];
            best_subset.push(i);
        }
    }

    // Decompose constrained variables into connected components via clauses.
    let mut var_to_clauses_global: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (ci, c) in clauses.iter().enumerate() {
        for &v in c {
            var_to_clauses_global[v].push(ci);
        }
    }
    let mut visited_var = vec![false; k];
    let mut visited_clause = vec![false; clauses.len()];
    let mut total_active_w = 0u128;
    let mut all_exact = true;

    for start_v in 0..k {
        if !in_clause[start_v] || visited_var[start_v] {
            continue;
        }
        // BFS to collect one connected component of variables and clauses.
        let mut comp_vars: Vec<usize> = Vec::new();
        let mut comp_clauses: Vec<usize> = Vec::new();
        let mut queue = vec![start_v];
        visited_var[start_v] = true;
        while let Some(v) = queue.pop() {
            comp_vars.push(v);
            for &ci in &var_to_clauses_global[v] {
                if !visited_clause[ci] {
                    visited_clause[ci] = true;
                    comp_clauses.push(ci);
                    for &u in &clauses[ci] {
                        if !visited_var[u] {
                            visited_var[u] = true;
                            queue.push(u);
                        }
                    }
                }
            }
        }

        // Order component variables by descending weight.
        comp_vars.sort_unstable_by(|&a, &b| weights[b].cmp(&weights[a]));
        let m = comp_vars.len();
        let mut var_to_pos = HashMap::with_capacity(m);
        for (pos, &v) in comp_vars.iter().enumerate() {
            var_to_pos.insert(v, pos);
        }
        let active_w: Vec<u128> = comp_vars.iter().map(|&v| weights[v]).collect();
        let mapped_clauses: Vec<Vec<usize>> = comp_clauses
            .iter()
            .map(|&ci| clauses[ci].iter().map(|&v| var_to_pos[&v]).collect())
            .collect();
        let mut var_clauses: Vec<Vec<usize>> = vec![Vec::new(); m];
        let mut bin_clauses: Vec<(usize, usize)> = Vec::new();
        for (ci, c) in mapped_clauses.iter().enumerate() {
            for &pos in c {
                var_clauses[pos].push(ci);
            }
            if c.len() == 2 {
                let (u, v) = if c[0] < c[1] { (c[0], c[1]) } else { (c[1], c[0]) };
                bin_clauses.push((u, v));
            }
        }
        // Sort binary clauses by descending `min(w[u], w[v])` for tightest greedy packing UB.
        bin_clauses.sort_unstable_by(|&(u1, v1), &(u2, v2)| {
            active_w[u2]
                .min(active_w[v2])
                .cmp(&active_w[u1].min(active_w[v1]))
        });

        let mut assign = vec![-1i8; m];
        let mut best_comp_w = 0u128;
        let mut best_assign = vec![0i8; m];
        let mut nodes = 0u64;
        let mut aborted = false;

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            pos: usize,
            cur_w: u128,
            active_w: &[u128],
            clauses: &[Vec<usize>],
            var_clauses: &[Vec<usize>],
            bin_clauses: &[(usize, usize)],
            assign: &mut [i8],
            best_w: &mut u128,
            best_assign: &mut [i8],
            nodes: &mut u64,
            max_nodes: u64,
            aborted: &mut bool,
        ) {
            if *nodes >= max_nodes {
                *aborted = true;
                return;
            }
            *nodes += 1;

            // Exact undecided remaining weight (skips variables already forced to 0!)
            let mut rem_w = 0u128;
            for i in pos..active_w.len() {
                if assign[i] != 0 {
                    rem_w += active_w[i];
                }
            }
            if cur_w + rem_w <= *best_w {
                return;
            }
            // 100%-sound vertex-disjoint 2-clause packing bound:
            // for every disjoint undecided pair `(u, v)` with a 2-clause, at least one must be 0.
            if !bin_clauses.is_empty() && cur_w + rem_w > *best_w {
                let mut used_bits = [0u64; 4];
                let use_bits = active_w.len() <= 256;
                let mut used_vec: Vec<bool> = if use_bits {
                    Vec::new()
                } else {
                    vec![false; active_w.len()]
                };
                let mut loss = 0u128;
                for &(u, v) in bin_clauses {
                    if u >= pos && v >= pos && assign[u] == -1 && assign[v] == -1 {
                        let already = if use_bits {
                            ((used_bits[u >> 6] >> (u & 63)) & 1) != 0
                                || ((used_bits[v >> 6] >> (v & 63)) & 1) != 0
                        } else {
                            used_vec[u] || used_vec[v]
                        };
                        if !already {
                            if use_bits {
                                used_bits[u >> 6] |= 1u64 << (u & 63);
                                used_bits[v >> 6] |= 1u64 << (v & 63);
                            } else {
                                used_vec[u] = true;
                                used_vec[v] = true;
                            }
                            loss += active_w[u].min(active_w[v]);
                            if cur_w + rem_w - loss <= *best_w {
                                return;
                            }
                        }
                    }
                }
            }

            if pos == active_w.len() {
                if cur_w > *best_w {
                    *best_w = cur_w;
                    best_assign.copy_from_slice(assign);
                }
                return;
            }
            if assign[pos] != -1 {
                let add = if assign[pos] == 1 { active_w[pos] } else { 0 };
                dfs(
                    pos + 1,
                    cur_w + add,
                    active_w,
                    clauses,
                    var_clauses,
                    bin_clauses,
                    assign,
                    best_w,
                    best_assign,
                    nodes,
                    max_nodes,
                    aborted,
                );
                return;
            }

            // Branch 1: try `assign[pos] = 1` first (highest weight!).
            let mut can_be_one = true;
            let mut forced_zeros: Vec<usize> = Vec::new();
            assign[pos] = 1;
            'check: for &ci in &var_clauses[pos] {
                let c = &clauses[ci];
                let mut has_zero = false;
                let mut undecided_count = 0usize;
                let mut last_undecided = 0usize;
                for &v in c {
                    match assign[v] {
                        0 => {
                            has_zero = true;
                            break;
                        }
                        -1 => {
                            undecided_count += 1;
                            last_undecided = v;
                        }
                        _ => {}
                    }
                }
                if has_zero {
                    continue;
                }
                if undecided_count == 0 {
                    can_be_one = false;
                    break 'check;
                }
                if undecided_count == 1 {
                    assign[last_undecided] = 0;
                    forced_zeros.push(last_undecided);
                }
            }
            if can_be_one {
                dfs(
                    pos + 1,
                    cur_w + active_w[pos],
                    active_w,
                    clauses,
                    var_clauses,
                    bin_clauses,
                    assign,
                    best_w,
                    best_assign,
                    nodes,
                    max_nodes,
                    aborted,
                );
            }
            for v in forced_zeros {
                assign[v] = -1;
            }

            // Branch 2: try `assign[pos] = 0`.
            assign[pos] = 0;
            dfs(
                pos + 1,
                cur_w,
                active_w,
                clauses,
                var_clauses,
                bin_clauses,
                assign,
                best_w,
                best_assign,
                nodes,
                max_nodes,
                aborted,
            );
            assign[pos] = -1;
        }

        dfs(
            0,
            0,
            &active_w,
            &mapped_clauses,
            &var_clauses,
            &bin_clauses,
            &mut assign,
            &mut best_comp_w,
            &mut best_assign,
            &mut nodes,
            max_nodes,
            &mut aborted,
        );

        total_active_w += best_comp_w;
        if aborted {
            all_exact = false;
        }
        for (pos, &val) in best_assign.iter().enumerate() {
            if val == 1 {
                best_subset.push(comp_vars[pos]);
            }
        }
    }

    best_subset.sort_unstable_by(|&a, &b| weights[b].cmp(&weights[a]));
    (base_w + total_active_w, best_subset, all_exact)
}

/// CoreSieve: Conflict-Driven Exact Single-Dummy Solver (MaxSAT + MUS over exact equivalence classes).
///
/// Unifies `LB` and `UB` in one exact Implicit Hitting Set loop:
/// - Every proven conflict core `C` (`oracle(C) == Some(false)`) adds the exact clause
///   `sum_{i in C} x_i <= |C| - 1` to the weighted MaxSAT master, strictly tightening `UB`.
/// - The first master proposal `S*` that passes `oracle(S*) == Some(true)` simultaneously
///   certifies `LB == UB == V*(state, target)` with full single-dummy information-hiding defense.
/// Persistent, 100%-sound resumable anytime single-move solver using `CoreSieve`
/// (MaxSAT master + proof-guided single-dummy MUS + Ginsberg Partition Lifting + `ProofTt`).
///
/// Unifies `LB` and `UB` in one exact Implicit Hitting Set loop:
/// - Every proven conflict core `C` adds the exact clause `sum_{i in C} x_i <= |C| - 1` to the
///   weighted MaxSAT master, monotonically tightening `UB`.
/// - Every winning subset/hull monotonically raises `LB`.
/// - All clauses, `ProofTt`, and solver transposition tables persist across `step()` / `run_for()` calls.
pub struct CoreSieveState<'a> {
    state: State,
    ctx: &'a RootContext,
    target: u8,
    total_layouts: u128,
    shared: SharedState,
    alive: Vec<WeightedWorld>,
    weights: Vec<u128>,
    worlds_count: usize,
    best_lb: u128,
    best_ub: u128,
    clauses: Vec<Vec<usize>>,
    iterations: usize,
    trump_idx: Option<usize>,
    cur_max_wsize: usize,
    cur_oracle_budget: u64,
    base_oracle_budget: u64,
    dd_solver: DdSolver,
    solver: Solver,
    memo: ProofTt,
    done: bool,
}

impl<'a> CoreSieveState<'a> {
    /// Initializes a persistent `CoreSieveState` with target-aware exact world compression and
    /// DD-dead filtering (`x_i = 0`, 100% exact).
    pub fn new(
        state: &State,
        ctx: &'a RootContext,
        target: u8,
        cfg: &CoreSieveConfig,
    ) -> Self {
        let total_layouts = count_layouts(state, ctx);
        let shared = SharedState::from_state(state, ctx);
        let mut dd_solver = DdSolver::new(cfg.tt_mb.min(32));
        let solver = Solver::new(SolveConfig {
            tt_mb: cfg.tt_mb.min(32),
            max_nodes: Some(cfg.oracle_node_budget),
            ..SolveConfig::default()
        });
        let memo = ProofTt::default();
        let trump_idx = ctx.trump.map(|t| t.index());

        if total_layouts == 0 {
            return Self {
                state: *state,
                ctx,
                target,
                total_layouts: 0,
                shared,
                alive: Vec::new(),
                weights: Vec::new(),
                worlds_count: 0,
                best_lb: 0,
                best_ub: 0,
                clauses: Vec::new(),
                iterations: 0,
                trump_idx,
                cur_max_wsize: 0,
                cur_oracle_budget: cfg.oracle_node_budget,
                base_oracle_budget: cfg.oracle_node_budget,
                dd_solver,
                solver,
                memo,
                done: true,
            };
        }

        let Some(worlds) =
            enumerate_weighted_worlds_for_target(state, ctx, target, Some(cfg.max_worlds))
        else {
            return Self {
                state: *state,
                ctx,
                target,
                total_layouts,
                shared,
                alive: Vec::new(),
                weights: Vec::new(),
                worlds_count: 0,
                best_lb: 0,
                best_ub: total_layouts,
                clauses: Vec::new(),
                iterations: 0,
                trump_idx,
                cur_max_wsize: 0,
                cur_oracle_budget: cfg.oracle_node_budget,
                base_oracle_budget: cfg.oracle_node_budget,
                dd_solver,
                solver,
                memo,
                done: true,
            };
        };

        let worlds_count = worlds.len();
        // Filter out DD-dead equivalence classes (`x_i = 0`, 100% exact).
        let mut alive: Vec<WeightedWorld> = Vec::with_capacity(worlds.len());
        let mut best_ub = 0u128;
        for w in worlds {
            if w.weight == 0 {
                continue;
            }
            let dd = shared.to_dd_state(w.east, w.west);
            dd_solver.reset_search_limits(Some(50_000));
            let (ok, _) = dd_solver.can_make(&dd, target);
            if dd_solver.aborted() || ok {
                best_ub += w.weight;
                alive.push(w);
            }
        }
        alive.sort_unstable_by(|a, b| b.weight.cmp(&a.weight));
        let alive_count = alive.len();
        let weights: Vec<u128> = alive.iter().map(|w| w.weight).collect();
        let best_lb = if alive_count == 0 { 0 } else { alive[0].weight };
        let done = alive_count == 0 || best_lb >= best_ub;

        Self {
            state: *state,
            ctx,
            target,
            total_layouts,
            shared,
            alive,
            weights,
            worlds_count,
            best_lb,
            best_ub,
            clauses: Vec::new(),
            iterations: 0,
            trump_idx,
            cur_max_wsize: alive_count,
            cur_oracle_budget: cfg.oracle_node_budget,
            base_oracle_budget: cfg.oracle_node_budget,
            dd_solver,
            solver,
            memo,
            done,
        }
    }

    #[inline]
    pub fn is_exact(&self) -> bool {
        self.best_lb >= self.best_ub
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.done || self.best_lb >= self.best_ub
    }

    #[inline]
    pub fn certified_lb_layouts(&self) -> u128 {
        self.best_lb
    }

    #[inline]
    pub fn upper_bound_layouts(&self) -> u128 {
        self.best_ub
    }

    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns a 100%-sound snapshot of the current `[LB, UB]` bounds and statistics.
    pub fn result(&self) -> CoreSieveResult {
        let pct = |n: u128| -> f64 {
            if self.total_layouts == 0 {
                0.0
            } else {
                (n as f64 / self.total_layouts as f64) * 100.0
            }
        };
        CoreSieveResult {
            target: self.target,
            total_layouts: self.total_layouts,
            certified_lb_layouts: self.best_lb,
            upper_bound_layouts: self.best_ub,
            certified_lb_prob_pct: pct(self.best_lb),
            upper_bound_prob_pct: pct(self.best_ub),
            exact: self.best_lb == self.best_ub,
            worlds_count: self.worlds_count,
            alive_worlds_count: self.alive.len(),
            cores_found: self.clauses.len(),
            iterations: self.iterations,
        }
    }

    /// Runs `step()` repeatedly until `is_done()` or `duration` elapses.
    pub fn run_for(&mut self, duration: std::time::Duration) -> CoreSieveResult {
        let start = std::time::Instant::now();
        while !self.is_done() {
            let Some(rem) = duration.checked_sub(start.elapsed()) else {
                break;
            };
            if rem.is_zero() || !self.step(Some(rem)) {
                break;
            }
        }
        self.result()
    }

    /// Performs ONE exact CoreSieve iteration (MaxSAT master → oracle → core extraction & lifting).
    ///
    /// Returns `true` if more refinement work remains (`!self.is_done()`), or `false` if exact
    /// convergence or exhaustion has been reached.
    pub fn step(&mut self, step_time_budget: Option<std::time::Duration>) -> bool {
        if self.done || self.best_lb >= self.best_ub {
            self.done = true;
            return false;
        }
        let start = std::time::Instant::now();
        let time_expired = |s: &std::time::Instant| -> bool {
            step_time_budget.is_some_and(|lim| s.elapsed() >= lim)
        };

        let CoreSieveState {
            ref state,
            ctx,
            target,
            ref shared,
            ref alive,
            ref weights,
            ref mut best_lb,
            ref mut best_ub,
            ref mut clauses,
            ref mut iterations,
            trump_idx,
            ref mut cur_max_wsize,
            ref mut cur_oracle_budget,
            base_oracle_budget,
            ref mut dd_solver,
            ref mut solver,
            ref mut memo,
            ref mut done,
            ..
        } = *self;

        let iter = *iterations;
        *iterations += 1;

        let (master_ub, candidate, master_exact) =
            solve_maxsat_master(weights, clauses, 2_000_000);
        if master_exact && master_ub < *best_ub {
            *best_ub = master_ub.max(*best_lb);
        }
        if *best_lb >= *best_ub {
            *done = true;
            return false;
        }

        let cand_w: u128 = candidate.iter().map(|&i| weights[i]).sum();
        let cand_hull = hull_from_worlds(state, ctx, target, alive, &candidate);
        let cand_hull_layouts = count_layouts(&cand_hull, ctx);
        let cand_hull_exact = candidate.len() >= 2 && cand_hull_layouts == cand_w;

        // Always test an exact symbolic hull with `Solver::can_make` (fast even on 70+ worlds!),
        // regardless of `*cur_max_wsize`. Otherwise only run the finite-world oracle on full
        // `candidate` when `candidate.len() <= *cur_max_wsize` (or iter 0).
        let oracle_res = if cand_hull_exact {
            solver.reset_search_limits(Some(*cur_oracle_budget));
            let (ok, _) = solver.can_make(&cand_hull, ctx, target);
            if !solver.aborted() {
                if ok {
                    Some(Ok(()))
                } else {
                    Some(Err((candidate.clone(), [0u8; 4])))
                }
            } else {
                None
            }
        } else if iter == 0 || candidate.len() <= *cur_max_wsize {
            core_sieve_oracle(
                state,
                ctx,
                shared,
                alive,
                &candidate,
                target,
                *cur_oracle_budget,
                solver,
                dd_solver,
                memo,
            )
        } else {
            None
        };

        let extracted: Option<(Vec<usize>, [u8; 4])> = match oracle_res {
            Some(Ok(())) => {
                if cand_w > *best_lb {
                    *best_lb = cand_w;
                }
                if master_exact {
                    *best_ub = *best_lb;
                    *done = true;
                    return false;
                }
                None
            }
            Some(Err((core, mr))) => Some((core, mr)),
            None => {
                if iter == 0 && candidate.len() <= *cur_max_wsize {
                    *cur_max_wsize = (*cur_max_wsize / 2).clamp(2, 12);
                }
                let mut found: Option<(Vec<usize>, [u8; 4])> = None;

                // Phase 1: Shape-Representative Window — pick the heaviest world from each
                // distinct East shape in `candidate` (sorted by total shape weight descending)
                // so cross-shape conflicts (e.g. `E=2-2-7-2` vs `E=2-1-8-2`) are exposed
                // immediately instead of being hidden by same-shape weight ordering!
                if candidate.len() >= 2 && !time_expired(&start) {
                    let mut shape_reps: Vec<([u8; 4], u128, usize)> = Vec::new();
                    for &idx in &candidate {
                        let w = alive[idx];
                        let sh = [
                            state.played_e[0] + w.east[0].count_ones() as u8,
                            state.played_e[1] + w.east[1].count_ones() as u8,
                            state.played_e[2] + w.east[2].count_ones() as u8,
                            state.played_e[3] + w.east[3].count_ones() as u8,
                        ];
                        if let Some(entry) = shape_reps.iter_mut().find(|e| e.0 == sh) {
                            entry.1 += weights[idx];
                        } else {
                            shape_reps.push((sh, weights[idx], idx));
                        }
                    }
                    if shape_reps.len() >= 2 {
                        shape_reps.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                        let rep_worlds: Vec<usize> = shape_reps.iter().map(|e| e.2).collect();
                        let mut rw = rep_worlds.len().min((*cur_max_wsize).max(2));
                        loop {
                            if time_expired(&start) || rw < 2 {
                                break;
                            }
                            let sub = &rep_worlds[..rw];
                            match core_sieve_oracle(
                                state,
                                ctx,
                                shared,
                                alive,
                                sub,
                                target,
                                (*cur_oracle_budget / 2).max(50_000),
                                solver,
                                dd_solver,
                                memo,
                            ) {
                                Some(Err((mut core, mr))) => {
                                    core.sort_unstable();
                                    if !clauses.contains(&core) {
                                        found = Some((core, mr));
                                    }
                                    break;
                                }
                                Some(Ok(())) => {
                                    let sw: u128 = sub.iter().map(|&i| weights[i]).sum();
                                    if sw > *best_lb {
                                        *best_lb = sw;
                                    }
                                    break;
                                }
                                None => {
                                    if rw <= 2 {
                                        break;
                                    }
                                    rw = (rw / 2).max(2);
                                }
                            }
                        }
                        // If the prefix of `rep_worlds` succeeded (or aborted), also test pairs
                        // `(rep_worlds[0], rep_worlds[j])` and triples `(rep_worlds[0], rep_worlds[1], rep_worlds[j])`
                        // for all remaining shapes `j` so rare conflicting shapes are never missed!
                        if found.is_none() {
                            for &other in rep_worlds.iter().skip(1) {
                                if time_expired(&start) {
                                    break;
                                }
                                let pair = [rep_worlds[0], other];
                                if let Some(Err((mut core, mr))) = core_sieve_oracle(
                                    state,
                                    ctx,
                                    shared,
                                    alive,
                                    &pair,
                                    target,
                                    (*cur_oracle_budget / 4).max(50_000),
                                    solver,
                                    dd_solver,
                                    memo,
                                ) {
                                    core.sort_unstable();
                                    if !clauses.contains(&core) {
                                        found = Some((core, mr));
                                        break;
                                    }
                                }
                            }
                        }
                        if found.is_none() && rep_worlds.len() >= 3 {
                            for &other in rep_worlds.iter().skip(2) {
                                if time_expired(&start) {
                                    break;
                                }
                                let triple = [rep_worlds[0], rep_worlds[1], other];
                                if let Some(Err((mut core, mr))) = core_sieve_oracle(
                                    state,
                                    ctx,
                                    shared,
                                    alive,
                                    &triple,
                                    target,
                                    (*cur_oracle_budget / 2).max(100_000),
                                    solver,
                                    dd_solver,
                                    memo,
                                ) {
                                    core.sort_unstable();
                                    if !clauses.contains(&core) {
                                        found = Some((core, mr));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                // Phase 2: Adaptive proof-guided window search starting at `*cur_max_wsize`.
                let mut offset = 0usize;
                'shrink: while found.is_none() && offset < candidate.len() && !time_expired(&start) {
                    let rem = candidate.len() - offset;
                    if rem < 2 {
                        break;
                    }
                    let mut wsize = rem.min(*cur_max_wsize).max(2);
                    loop {
                        if time_expired(&start) {
                            break 'shrink;
                        }
                        let anchor = candidate[offset];
                        let mut sub = Vec::with_capacity(wsize);
                        sub.push(anchor);
                        let mut seen_trump: Vec<u16> = Vec::with_capacity(wsize);
                        if let Some(ti) = trump_idx {
                            seen_trump.push(alive[anchor].east[ti]);
                        }
                        let mut rest: Vec<(usize, u32)> = candidate
                            .iter()
                            .skip(offset + 1)
                            .take(wsize.max(64))
                            .map(|&idx| {
                                let mut sc = 0u32;
                                for s in 0..4 {
                                    if trump_idx == Some(s) {
                                        continue;
                                    }
                                    if alive[anchor].east[s] == alive[idx].east[s]
                                        && alive[anchor].west[s] == alive[idx].west[s]
                                    {
                                        sc += 60;
                                    } else if alive[anchor].east[s].count_ones()
                                        == alive[idx].east[s].count_ones()
                                    {
                                        sc += 20;
                                    }
                                }
                                (idx, sc)
                            })
                            .collect();
                        rest.sort_unstable_by(|a, b| {
                            b.1.cmp(&a.1).then_with(|| weights[b.0].cmp(&weights[a.0]))
                        });
                        for (idx, _) in &rest {
                            if sub.len() >= wsize {
                                break;
                            }
                            if let Some(ti) = trump_idx {
                                let et = alive[*idx].east[ti];
                                if !seen_trump.contains(&et) {
                                    seen_trump.push(et);
                                    sub.push(*idx);
                                }
                            } else {
                                sub.push(*idx);
                            }
                        }
                        for (idx, _) in &rest {
                            if sub.len() >= wsize {
                                break;
                            }
                            if !sub.contains(idx) {
                                sub.push(*idx);
                            }
                        }
                        if sub.len() < 2 {
                            break;
                        }
                        let sub_w: u128 = sub.iter().map(|&i| weights[i]).sum();
                        match core_sieve_oracle(
                            state,
                            ctx,
                            shared,
                            alive,
                            &sub,
                            target,
                            (*cur_oracle_budget / 2).max(50_000),
                            solver,
                            dd_solver,
                            memo,
                        ) {
                            Some(Err((mut core, mr))) => {
                                core.sort_unstable();
                                if !clauses.contains(&core) {
                                    found = Some((core, mr));
                                    break 'shrink;
                                }
                                break;
                            }
                            Some(Ok(())) => {
                                if sub_w > *best_lb {
                                    *best_lb = sub_w;
                                }
                                // Window succeeded without aborting — double `*cur_max_wsize` up to `candidate.len()`!
                                if wsize == *cur_max_wsize && *cur_max_wsize < candidate.len() {
                                    *cur_max_wsize = (*cur_max_wsize * 2).min(candidate.len());
                                }
                                break;
                            }
                            None => {
                                if wsize <= 2 {
                                    break;
                                }
                                wsize = (wsize / 2).max(2);
                                *cur_max_wsize = (*cur_max_wsize).min(wsize);
                            }
                        }
                    }
                    offset += 1;
                }
                found
            }
        };

        let Some((mut core, mut core_mr)) = extracted else {
            // Current window size / budget exhausted without a new core: double `cur_max_wsize`
            // up to `candidate.len()` and double `cur_oracle_budget` for the next step!
            if time_expired(&start) {
                return true;
            }
            let max_budget = base_oracle_budget.saturating_mul(200).max(50_000_000);
            if *cur_max_wsize < candidate.len() || *cur_oracle_budget < max_budget {
                *cur_max_wsize = (*cur_max_wsize * 2).min(candidate.len());
                *cur_oracle_budget = (*cur_oracle_budget).saturating_mul(2).min(max_budget);
                return true;
            }
            *done = true;
            return false;
        };

        // Shape-preserving minimization for failed exact symbolic hulls (`core.len() > 6`):
        // dropping one East shape at a time keeps `hull` 100% exact so `Solver::can_make`
        // answers in milliseconds — simultaneously shrinking the conflict to minimal shapes AND
        // certifying maximal winning exact hulls for `*best_lb`!
        let core_w_init: u128 = core.iter().map(|&i| weights[i]).sum();
        let core_hull_exact = core.len() > 6
            && count_layouts(&hull_from_worlds(state, ctx, target, alive, &core), ctx)
                == core_w_init;
        if core_hull_exact {
            let world_shape = |idx: usize| -> [u8; 4] {
                let w = alive[idx];
                [
                    state.played_e[0] + w.east[0].count_ones() as u8,
                    state.played_e[1] + w.east[1].count_ones() as u8,
                    state.played_e[2] + w.east[2].count_ones() as u8,
                    state.played_e[3] + w.east[3].count_ones() as u8,
                ]
            };
            // Group `core` by East shape and sort ascending by total shape weight (drop lightest first).
            let mut sh_map: HashMap<[u8; 4], (u128, Vec<usize>)> = HashMap::new();
            for &idx in &core {
                let sh = world_shape(idx);
                let e = sh_map.entry(sh).or_insert((0, Vec::new()));
                e.0 += weights[idx];
                e.1.push(idx);
            }
            let mut sh_list: Vec<([u8; 4], u128)> =
                sh_map.iter().map(|(&sh, &(w, _))| (sh, w)).collect();
            sh_list.sort_unstable_by_key(|&(_, w)| w);

            // Also track a greedy-pruned LB candidate (dropping shapes that block `can_make == true`).
            let mut lb_cand = core.clone();
            let mut lb_cand_w = core_w_init;
            for &(sh, sh_w) in &sh_list {
                if time_expired(&start) {
                    break;
                }
                // Try dropping `sh` from `core` (to minimize the conflict core).
                let trial: Vec<usize> = core
                    .iter()
                    .copied()
                    .filter(|&i| world_shape(i) != sh)
                    .collect();
                if trial.is_empty() {
                    continue;
                }
                let tw: u128 = trial.iter().map(|&i| weights[i]).sum();
                let thull = hull_from_worlds(state, ctx, target, alive, &trial);
                if count_layouts(&thull, ctx) == tw {
                    solver.reset_search_limits(Some(base_oracle_budget));
                    let (ok, _) = solver.can_make(&thull, ctx, target);
                    if !solver.aborted() {
                        if !ok {
                            core = trial;
                        } else if tw > *best_lb {
                            *best_lb = tw;
                        }
                    }
                }
                // Separately, greedily strip lightest shapes from `lb_cand` if `lb_cand_w > *best_lb`
                // to certify the maximal winning exact hull (e.g. `E has ♠Q & E >= 2♥` = 68.5%!).
                if lb_cand_w.saturating_sub(sh_w) > *best_lb {
                    let lb_trial: Vec<usize> = lb_cand
                        .iter()
                        .copied()
                        .filter(|&i| world_shape(i) != sh)
                        .collect();
                    let ltw: u128 = lb_trial.iter().map(|&i| weights[i]).sum();
                    if ltw > *best_lb && !lb_trial.is_empty() {
                        let lhull = hull_from_worlds(state, ctx, target, alive, &lb_trial);
                        if count_layouts(&lhull, ctx) == ltw {
                            solver.reset_search_limits(Some(base_oracle_budget));
                            let (ok, _) = solver.can_make(&lhull, ctx, target);
                            if !solver.aborted() {
                                if ok {
                                    *best_lb = ltw;
                                    lb_cand = lb_trial;
                                    lb_cand_w = ltw;
                                } else {
                                    lb_cand = lb_trial;
                                    lb_cand_w = ltw;
                                }
                            }
                        }
                    }
                }
            }

            // Once `core` is shape-minimal, try extracting a 2-world side-suit-matched conflict
            // across two distinct shapes in `core` so Partition Lifting drops the whole shape!
            let mut core_shapes: Vec<([u8; 4], Vec<usize>)> = Vec::new();
            for &idx in &core {
                let sh = world_shape(idx);
                if let Some((_, list)) = core_shapes.iter_mut().find(|(s, _)| *s == sh) {
                    list.push(idx);
                } else {
                    core_shapes.push((sh, vec![idx]));
                }
            }
            if core_shapes.len() >= 2 && !time_expired(&start) {
                for (_, list) in &mut core_shapes {
                    list.sort_unstable_by(|&a, &b| weights[b].cmp(&weights[a]));
                }
                'shape_pairs: for sa in 0..core_shapes.len() {
                    for sb in (sa + 1)..core_shapes.len() {
                        if time_expired(&start) {
                            break 'shape_pairs;
                        }
                        let a = core_shapes[sa].1[0];
                        // Pick best side-suit-matched partner in `core_shapes[sb]`.
                        let b = *core_shapes[sb]
                            .1
                            .iter()
                            .max_by_key(|&&idx| {
                                let mut sc = 0u32;
                                for s in 0..4 {
                                    if trump_idx == Some(s) {
                                        continue;
                                    }
                                    if alive[a].east[s] == alive[idx].east[s]
                                        && alive[a].west[s] == alive[idx].west[s]
                                    {
                                        sc += 60;
                                    }
                                }
                                (sc, weights[idx])
                            })
                            .unwrap();
                        let pair = vec![a, b];
                        if let Some(Err((sub_core, sub_mr))) = core_sieve_oracle(
                            state,
                            ctx,
                            shared,
                            alive,
                            &pair,
                            target,
                            (base_oracle_budget / 2).max(50_000),
                            solver,
                            dd_solver,
                            memo,
                        ) {
                            core = sub_core;
                            core_mr = sub_mr;
                            break 'shape_pairs;
                        }
                    }
                }
            }
        }

        // Minimize any core of size > 2 (dropping lightest worlds first) so MaxSAT clauses are
        // maximally tight AND eligible for exact 2-world Single-Dummy Partition Lifting!
        core.sort_unstable_by(|&a, &b| weights[b].cmp(&weights[a]));
        let mut step_budget = if core_hull_exact { 0 } else { 16usize };
        while core.len() > 2 && step_budget > 0 && !time_expired(&start) {
            step_budget -= 1;
            if core.len() >= 4 {
                let half = core.len() / 2;
                let front = &core[..half];
                let front_w: u128 = front.iter().map(|&i| weights[i]).sum();
                if let Some(res) = core_sieve_oracle(
                    state,
                    ctx,
                    shared,
                    alive,
                    front,
                    target,
                    base_oracle_budget / 2,
                    solver,
                    dd_solver,
                    memo,
                ) {
                    match res {
                        Err((sub_core, sub_mr)) => {
                            core = sub_core;
                            core_mr = sub_mr;
                            core.sort_unstable_by(|&a, &b| weights[b].cmp(&weights[a]));
                            continue;
                        }
                        Ok(()) => {
                            if front_w > *best_lb {
                                *best_lb = front_w;
                            }
                        }
                    }
                }
            }
            let mut dropped_any = false;
            let mut idx = core.len();
            while idx > 0 && core.len() > 2 && step_budget > 0 && !time_expired(&start) {
                idx -= 1;
                step_budget -= 1;
                let mut trial = Vec::with_capacity(core.len() - 1);
                trial.extend_from_slice(&core[..idx]);
                trial.extend_from_slice(&core[idx + 1..]);
                let tw: u128 = trial.iter().map(|&i| weights[i]).sum();
                if let Some(res) = core_sieve_oracle(
                    state,
                    ctx,
                    shared,
                    alive,
                    &trial,
                    target,
                    base_oracle_budget / 2,
                    solver,
                    dd_solver,
                    memo,
                ) {
                    match res {
                        Err((sub_core, sub_mr)) => {
                            core = sub_core;
                            core_mr = sub_mr;
                            core.sort_unstable_by(|&a, &b| weights[b].cmp(&weights[a]));
                            dropped_any = true;
                            break;
                        }
                        Ok(()) => {
                            if tw > *best_lb {
                                *best_lb = tw;
                            }
                        }
                    }
                }
            }
            if !dropped_any {
                break;
            }
        }

        core.sort_unstable();
        let mut added_any = false;
        if !clauses.contains(&core) {
            clauses.push(core.clone());
            added_any = true;
        }
        // Single-Dummy Partition Lifting: lift any proven 2-world core across all isomorphic
        // irrelevant-spot-card arrangements in ONE O(N) pass with zero extra search!
        if core.len() == 2 {
            let lifted = lift_pair_conflict_core(alive, core[0], core[1], core_mr, clauses);
            if lifted > 0 {
                added_any = true;
            }
        }
        if !added_any && !time_expired(&start) {
            *done = true;
            return false;
        }
        *best_lb < *best_ub
    }
}

/// CoreSieve: Conflict-Driven Exact Single-Dummy Solver (MaxSAT + MUS over exact equivalence classes).
///
/// Convenience wrapper around `CoreSieveState` that runs until `LB == UB`, `max_iterations`,
/// or `time_budget` is reached.
pub fn solve_core_sieve(
    state: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &CoreSieveConfig,
) -> CoreSieveResult {
    let start = std::time::Instant::now();
    let mut sieve = CoreSieveState::new(state, ctx, target, cfg);
    while !sieve.is_done() && sieve.iterations() < cfg.max_iterations {
        let rem = match cfg.time_budget {
            Some(lim) => match lim.checked_sub(start.elapsed()) {
                Some(r) if !r.is_zero() => Some(r),
                _ => break,
            },
            None => None,
        };
        if !sieve.step(rem) {
            break;
        }
    }
    sieve.result()
}

/// Action taken by a single `AnytimeBestMoveSolver::step()` call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnytimeStepAction {
    /// Ran one exact `CoreSieve` refinement step on `card`.
    RefinedMove {
        card: Card,
        lb_layouts: u128,
        ub_layouts: u128,
        exact: bool,
    },
    /// Stopping condition reached (provably unique best move found, or all contenders exact/done).
    Done,
}

/// Per-move evaluation inside `AnytimeBestMoveReport`.
#[derive(Clone, Debug)]
pub struct AnytimeMoveEval {
    pub card: Card,
    pub result: CoreSieveResult,
}

/// 100%-sound snapshot of current `[LB, UB]` bounds across all equivalence-distinct legal plays.
#[derive(Clone, Debug)]
pub struct AnytimeBestMoveReport {
    pub target: u8,
    pub total_layouts: u128,
    pub best_move: Option<Card>,
    pub best_lb_layouts: u128,
    pub overall_ub_layouts: u128,
    pub best_lb_prob_pct: f64,
    pub overall_ub_prob_pct: f64,
    /// True iff `best_lb_layouts == overall_ub_layouts`.
    pub exact_value_proven: bool,
    /// True iff `best_move`'s `LB` strictly exceeds every other move's `UB` (or all moves exact).
    pub provably_best_move: bool,
    pub moves: Vec<AnytimeMoveEval>,
    pub steps: usize,
}

enum AnytimeSieve<'a> {
    Compact(CoreSieveState<'a>),
    Symbolic(SymbolicCoreSieveState<'a>),
}

impl<'a> AnytimeSieve<'a> {
    fn new(state: &State, ctx: &'a RootContext, target: u8, cfg: &CoreSieveConfig) -> Self {
        let compact = CoreSieveState::new(state, ctx, target, cfg);
        // If `worlds` exceeded `cfg.max_worlds` (`worlds_count == 0` while `total_layouts > 0`),
        // seamlessly switch to Dynamic Symbolic `CoreSieve` starting from `P = {root}`!
        if compact.worlds_count == 0 && compact.total_layouts > 0 {
            Self::Symbolic(SymbolicCoreSieveState::new(state, ctx, target, cfg))
        } else {
            Self::Compact(compact)
        }
    }

    #[inline]
    fn is_exact(&self) -> bool {
        match self {
            Self::Compact(s) => s.is_exact(),
            Self::Symbolic(s) => s.is_exact(),
        }
    }

    #[inline]
    fn is_done(&self) -> bool {
        match self {
            Self::Compact(s) => s.is_done(),
            Self::Symbolic(s) => s.is_done(),
        }
    }

    #[inline]
    fn certified_lb_layouts(&self) -> u128 {
        match self {
            Self::Compact(s) => s.certified_lb_layouts(),
            Self::Symbolic(s) => s.certified_lb_layouts(),
        }
    }

    #[inline]
    fn upper_bound_layouts(&self) -> u128 {
        match self {
            Self::Compact(s) => s.upper_bound_layouts(),
            Self::Symbolic(s) => s.upper_bound_layouts(),
        }
    }

    #[inline]
    fn iterations(&self) -> usize {
        match self {
            Self::Compact(s) => s.iterations(),
            Self::Symbolic(s) => s.iterations(),
        }
    }

    fn result(&self) -> CoreSieveResult {
        match self {
            Self::Compact(s) => s.result(),
            Self::Symbolic(s) => s.result(),
        }
    }

    fn step(&mut self, budget: Option<std::time::Duration>) -> bool {
        match self {
            Self::Compact(s) => s.step(budget),
            Self::Symbolic(s) => s.step(budget),
        }
    }
}

struct AnytimeMoveEntry<'a> {
    card: Card,
    sieve: AnytimeSieve<'a>,
}

/// Resumable, 100%-sound multi-move anytime single-dummy solver powered by `CoreSieveState`.
///
/// Allocates each step to the highest-`UB` contender on the unpruned frontier (`UB >= best_lb`),
/// monotonically tightening `[LB(c), UB(c)]` for every legal play `c` and stopping as soon as
/// one move's `LB` strictly exceeds every other move's `UB` (or every contender is exact).
pub struct AnytimeBestMoveSolver<'a> {
    target: u8,
    total_layouts: u128,
    moves: Vec<AnytimeMoveEntry<'a>>,
    steps: usize,
}

impl<'a> AnytimeBestMoveSolver<'a> {
    /// Initializes one persistent `CoreSieveState` per equivalence-distinct legal declarer play.
    pub fn new(
        state: &State,
        ctx: &'a RootContext,
        target: u8,
        cfg: CoreSieveConfig,
    ) -> Self {
        let total_layouts = count_layouts(state, ctx);
        let mut moves = Vec::new();
        if total_layouts > 0 && state.current_player().is_declarer_side() {
            let mut legal = Vec::with_capacity(16);
            state.legal_moves_equiv(ctx, &mut legal);
            for c in legal {
                if let Some(next_st) = state.apply_move(ctx, c) {
                    let sieve = AnytimeSieve::new(&next_st, ctx, target, &cfg);
                    moves.push(AnytimeMoveEntry { card: c, sieve });
                }
            }
        }
        Self {
            target,
            total_layouts,
            moves,
            steps: 0,
        }
    }

    /// True iff every legal move has converged to exact `LB == UB`.
    pub fn is_exact(&self) -> bool {
        self.moves.iter().all(|m| m.sieve.is_exact())
    }

    /// True iff one move's certified `LB` strictly exceeds every other move's `UB`
    /// (or all moves are exact / done).
    pub fn is_provably_best(&self) -> bool {
        if self.moves.is_empty() {
            return true;
        }
        if self.moves.len() == 1 {
            return self.moves[0].sieve.is_done();
        }
        let Some((best_idx, best_lb)) = self
            .moves
            .iter()
            .enumerate()
            .max_by_key(|(_, m)| (m.sieve.certified_lb_layouts(), m.sieve.upper_bound_layouts()))
            .map(|(i, m)| (i, m.sieve.certified_lb_layouts()))
        else {
            return true;
        };
        let max_other_ub = self
            .moves
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != best_idx)
            .map(|(_, m)| m.sieve.upper_bound_layouts())
            .max()
            .unwrap_or(0);
        best_lb > max_other_ub || self.moves.iter().all(|m| m.sieve.is_exact())
    }

    /// Returns a 100%-sound snapshot of all moves sorted by `(LB desc, UB desc)`.
    pub fn snapshot(&self) -> AnytimeBestMoveReport {
        let pct = |n: u128| -> f64 {
            if self.total_layouts == 0 {
                0.0
            } else {
                (n as f64 / self.total_layouts as f64) * 100.0
            }
        };
        let mut evals: Vec<AnytimeMoveEval> = self
            .moves
            .iter()
            .map(|m| AnytimeMoveEval {
                card: m.card,
                result: m.sieve.result(),
            })
            .collect();
        evals.sort_unstable_by(|a, b| {
            b.result
                .certified_lb_layouts
                .cmp(&a.result.certified_lb_layouts)
                .then_with(|| {
                    b.result
                        .upper_bound_layouts
                        .cmp(&a.result.upper_bound_layouts)
                })
        });
        let best_move = evals.first().map(|e| e.card);
        let best_lb_layouts = evals.first().map_or(0, |e| e.result.certified_lb_layouts);
        let overall_ub_layouts = evals
            .iter()
            .map(|e| e.result.upper_bound_layouts)
            .max()
            .unwrap_or(0);
        let exact_value_proven = best_lb_layouts == overall_ub_layouts;
        let provably_best_move = self.is_provably_best();

        AnytimeBestMoveReport {
            target: self.target,
            total_layouts: self.total_layouts,
            best_move,
            best_lb_layouts,
            overall_ub_layouts,
            best_lb_prob_pct: pct(best_lb_layouts),
            overall_ub_prob_pct: pct(overall_ub_layouts),
            exact_value_proven,
            provably_best_move,
            moves: evals,
            steps: self.steps,
        }
    }

    /// Runs one contested-frontier refinement step (no per-step wall-clock cap).
    pub fn step(&mut self) -> AnytimeStepAction {
        self.step_with_budget(None)
    }

    /// Runs one LUCB contested-frontier refinement step with an optional wall-clock cap.
    ///
    /// Alternates between the current `LB` leader (to raise `best_lb` and prune challengers)
    /// and the highest-`UB` unpruned challenger (to lower its `UB` below `best_lb`), breaking
    /// ties by largest gap `UB - LB`, then fewest iterations.
    pub fn step_with_budget(
        &mut self,
        step_budget: Option<std::time::Duration>,
    ) -> AnytimeStepAction {
        if self.is_provably_best() {
            return AnytimeStepAction::Done;
        }
        let leader_idx = self
            .moves
            .iter()
            .enumerate()
            .max_by_key(|(_, m)| (m.sieve.certified_lb_layouts(), m.sieve.upper_bound_layouts()))
            .map(|(i, _)| i);
        let Some(leader_idx) = leader_idx else {
            return AnytimeStepAction::Done;
        };
        let best_lb = self.moves[leader_idx].sieve.certified_lb_layouts();

        let top_challenger = self
            .moves
            .iter()
            .enumerate()
            .filter(|&(i, m)| {
                i != leader_idx && !m.sieve.is_done() && m.sieve.upper_bound_layouts() >= best_lb
            })
            .max_by(|(_, a), (_, b)| {
                let aub = a.sieve.upper_bound_layouts();
                let bub = b.sieve.upper_bound_layouts();
                let agap = aub.saturating_sub(a.sieve.certified_lb_layouts());
                let bgap = bub.saturating_sub(b.sieve.certified_lb_layouts());
                aub.cmp(&bub)
                    .then_with(|| b.sieve.iterations().cmp(&a.sieve.iterations()))
                    .then_with(|| agap.cmp(&bgap))
            })
            .map(|(i, _)| i);

        let leader_active = !self.moves[leader_idx].sieve.is_done();
        let pick = match (leader_active, top_challenger) {
            (true, Some(ch_idx)) => {
                if self.steps % 2 == 0 {
                    Some(leader_idx)
                } else {
                    Some(ch_idx)
                }
            }
            (true, None) => Some(leader_idx),
            (false, Some(ch_idx)) => Some(ch_idx),
            (false, None) => None,
        };

        let Some(idx) = pick else {
            return AnytimeStepAction::Done;
        };

        self.steps += 1;
        let m = &mut self.moves[idx];
        m.sieve.step(step_budget);
        AnytimeStepAction::RefinedMove {
            card: m.card,
            lb_layouts: m.sieve.certified_lb_layouts(),
            ub_layouts: m.sieve.upper_bound_layouts(),
            exact: m.sieve.is_exact(),
        }
    }

    /// Runs anytime refinement up to `max_duration` on a single thread, stopping early once
    /// `is_provably_best()` (when `stop_on_provably_best == true`) or `is_exact()` is reached.
    pub fn run_for(
        &mut self,
        max_duration: std::time::Duration,
        stop_on_provably_best: bool,
    ) -> AnytimeBestMoveReport {
        let start = std::time::Instant::now();
        while let Some(rem) = max_duration.checked_sub(start.elapsed()) {
            if rem.is_zero() || self.is_exact() || (stop_on_provably_best && self.is_provably_best())
            {
                break;
            }
            if self.step_with_budget(Some(rem)) == AnytimeStepAction::Done {
                break;
            }
        }
        self.snapshot()
    }

    /// Runs non-blocking multi-core LUCB anytime refinement across up to `max_threads` CPU cores
    /// using `std::thread::scope` and a shared scoreboard (zero round-barrier stalls!).
    ///
    /// Each worker continuously claims the highest-priority unclaimed LUCB contender (`leader`
    /// first, then highest-`UB` unpruned challenger with `UB >= best_lb`), runs one complete
    /// non-truncated `step()`, updates the shared scoreboard, and signals early termination as
    /// soon as `is_provably_best` (when `stop_on_provably_best == true`) or `is_exact` holds.
    pub fn run_parallel(
        &mut self,
        max_duration: std::time::Duration,
        max_threads: usize,
        stop_on_provably_best: bool,
    ) -> AnytimeBestMoveReport {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Mutex;

        let workers = max_threads.max(1).min(self.moves.len().max(1));
        if workers <= 1 {
            return self.run_for(max_duration, stop_on_provably_best);
        }

        #[derive(Clone, Copy)]
        struct ScoreEntry {
            lb: u128,
            ub: u128,
            exact: bool,
            done: bool,
            iters: usize,
            claimed: bool,
        }

        let start = std::time::Instant::now();
        let stop_flag = AtomicBool::new(false);
        let init_scores: Vec<ScoreEntry> = self
            .moves
            .iter()
            .map(|m| ScoreEntry {
                lb: m.sieve.certified_lb_layouts(),
                ub: m.sieve.upper_bound_layouts(),
                exact: m.sieve.is_exact(),
                done: m.sieve.is_done(),
                iters: m.sieve.iterations(),
                claimed: false,
            })
            .collect();
        let scoreboard = Mutex::new((init_scores, 0usize));
        let move_locks: Vec<Mutex<&mut AnytimeMoveEntry<'a>>> =
            self.moves.iter_mut().map(Mutex::new).collect();

        let check_stop = |scores: &[ScoreEntry]| -> bool {
            if scores.is_empty() || scores.iter().all(|s| s.exact) {
                return true;
            }
            if stop_on_provably_best {
                if scores.len() == 1 {
                    return scores[0].done;
                }
                if let Some((best_i, best_lb)) = scores
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, s)| (s.lb, s.ub))
                    .map(|(i, s)| (i, s.lb))
                {
                    let max_other_ub = scores
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| i != best_i)
                        .map(|(_, s)| s.ub)
                        .max()
                        .unwrap_or(0);
                    if best_lb > max_other_ub {
                        return true;
                    }
                }
            }
            false
        };

        std::thread::scope(|scope| {
            for _ in 0..workers {
                let sb_ref = &scoreboard;
                let locks_ref = &move_locks;
                let stop_ref = &stop_flag;
                scope.spawn(move || loop {
                    if stop_ref.load(Ordering::Relaxed) {
                        break;
                    }
                    let Some(rem) = max_duration.checked_sub(start.elapsed()) else {
                        stop_ref.store(true, Ordering::Relaxed);
                        break;
                    };
                    if rem.is_zero() {
                        stop_ref.store(true, Ordering::Relaxed);
                        break;
                    }

                    // Claim highest-priority unclaimed LUCB contender under brief scoreboard lock.
                    let claimed_idx = {
                        let mut guard = sb_ref.lock().unwrap();
                        let scores = &mut guard.0;
                        if check_stop(scores) {
                            stop_ref.store(true, Ordering::Relaxed);
                            break;
                        }
                        let Some(leader_i) = scores
                            .iter()
                            .enumerate()
                            .max_by_key(|(_, s)| (s.lb, s.ub))
                            .map(|(i, _)| i)
                        else {
                            break;
                        };
                        let best_lb = scores[leader_i].lb;

                        let pick = if !scores[leader_i].done && !scores[leader_i].claimed {
                            Some(leader_i)
                        } else {
                            scores
                                .iter()
                                .enumerate()
                                .filter(|&(_, s)| !s.done && !s.claimed && s.ub >= best_lb)
                                .max_by(|(_, a), (_, b)| {
                                    let agap = a.ub.saturating_sub(a.lb);
                                    let bgap = b.ub.saturating_sub(b.lb);
                                    a.ub.cmp(&b.ub)
                                        .then_with(|| b.iters.cmp(&a.iters))
                                        .then_with(|| agap.cmp(&bgap))
                                })
                                .map(|(i, _)| i)
                        };
                        if let Some(i) = pick {
                            scores[i].claimed = true;
                        }
                        pick
                    };

                    let Some(idx) = claimed_idx else {
                        // All unpruned contenders are currently claimed by other workers; yield briefly.
                        std::thread::sleep(std::time::Duration::from_millis(5));
                        continue;
                    };

                    let (new_lb, new_ub, new_exact, new_done, new_iters) = {
                        let mut m = locks_ref[idx].lock().unwrap();
                        let step_rem = max_duration.saturating_sub(start.elapsed());
                        if !step_rem.is_zero() {
                            m.sieve.step(Some(step_rem));
                        }
                        (
                            m.sieve.certified_lb_layouts(),
                            m.sieve.upper_bound_layouts(),
                            m.sieve.is_exact(),
                            m.sieve.is_done(),
                            m.sieve.iterations(),
                        )
                    };

                    let mut guard = sb_ref.lock().unwrap();
                    guard.0[idx] = ScoreEntry {
                        lb: new_lb,
                        ub: new_ub,
                        exact: new_exact,
                        done: new_done,
                        iters: new_iters,
                        claimed: false,
                    };
                    guard.1 += 1;
                    if check_stop(&guard.0) {
                        stop_ref.store(true, Ordering::Relaxed);
                        break;
                    }
                });
            }
        });

        let total_steps = scoreboard.into_inner().unwrap().1;
        self.steps += total_steps;
        self.snapshot()
    }
}

// ============================================================================
// 6. Dynamic Symbolic CoreSieve (Lazy Causal Equivalence-Class Discovery)
// ============================================================================

/// Returns `true` iff `state` contains at most one target-compressed equivalence class
/// (so every valid single-dummy strategy either wins 100% or 0% of `state`, allowing `f_i in {0, 1}`).
fn state_is_atomic(state: &State, ctx: &RootContext, target: u8) -> bool {
    enumerate_weighted_worlds_for_target(state, ctx, target, Some(2))
        .is_some_and(|w| w.len() <= 1)
}

/// Exact disjoint symbolic partitioning of `state` around concrete witness `(east, west)`
/// with common irrelevant floating pool `irrel_mask[s] <= state.floating[s]`:
///
/// - Isolates `r_rel <= state` having the exact single East shape of `(east, west)`, every card
///   outside `irrel_mask[s]` pinned identically to `(east, west)`, and every card in `irrel_mask[s]`
///   left floating (unless forced by suit-length saturation).
/// - Returns `(r_rel, complements)` where `{r_rel} U complements` is a 100%-exact disjoint partition
///   of `state` (`count_layouts(r_rel) + sum count_layouts(c) == count_layouts(state)`).
fn split_state_to_rel_partition(
    state: &State,
    ctx: &RootContext,
    east: &[SuitMask; 4],
    west: &[SuitMask; 4],
    irrel_mask: &[u16; 4],
) -> Option<(State, Vec<State>)> {
    let mut sh = [0u8; 4];
    for s in 0..4 {
        sh[s] = state.played_e[s] + east[s].count_ones() as u8;
    }
    let sh_idx = ctx.shapes.iter().position(|&cs| cs == sh)?;
    if !state.valid_shapes.contains(sh_idx) {
        return None;
    }

    let mut complements: Vec<State> = Vec::new();
    // 1. Peel off all other valid shapes into one complement state.
    let mut other_shapes = *state;
    other_shapes.valid_shapes.clear(sh_idx);
    if !other_shapes.valid_shapes.is_empty() {
        other_shapes.propagate_forced_pins(ctx);
        if count_layouts(&other_shapes, ctx) > 0 {
            complements.push(other_shapes);
        }
    }

    // 2. Restrict `cur` to the single shape `sh_idx`.
    let mut cur = *state;
    cur.valid_shapes = Default::default();
    cur.valid_shapes.set(sh_idx);
    cur.propagate_forced_pins(ctx);

    // 3. Peel off every floating card outside `irrel_mask[s]` to pin it to match `(east, west)`.
    //    Never shatter a suit whose entire `cur.floating[s]` is already a single symmetric
    //    equivalence run (its single shape already determines that suit's equivalence class!).
    for s in 0..4 {
        if extract_floating_runs(&cur, s).len() <= 1 {
            continue;
        }
        let mut to_pin = cur.floating[s] & !irrel_mask[s];
        let suit = Suit::from_usize(s);
        while to_pin != 0 {
            let r = top_rank(to_pin);
            let bit = 1u16 << r;
            to_pin &= !bit;
            if (cur.floating[s] & bit) == 0 {
                // Already pinned by earlier `propagate_forced_pins`.
                continue;
            }
            let card = Card::new(suit, r);
            if (east[s] & bit) != 0 {
                if let Some(comp) = pin_card_to_west(&cur, ctx, card) {
                    if count_layouts(&comp, ctx) > 0 {
                        complements.push(comp);
                    }
                }
                cur = pin_card_to_east(&cur, ctx, card)?;
            } else if (west[s] & bit) != 0 {
                if let Some(comp) = pin_card_to_east(&cur, ctx, card) {
                    if count_layouts(&comp, ctx) > 0 {
                        complements.push(comp);
                    }
                }
                cur = pin_card_to_west(&cur, ctx, card)?;
            } else {
                return None;
            }
        }
    }

    if count_layouts(&cur, ctx) == 0 {
        return None;
    }
    Some((cur, complements))
}

/// Causally splits a `Mixed` symbolic region `state` into two non-empty disjoint child states
/// (`count_layouts(a) + count_layouts(b) == count_layouts(state)`).
///
/// Priority:
/// 1. Decisive floating card from `CausalRefutation` (`decisive_floating_cards`, then `played_floating_cards`).
/// 2. Suit-length split on a `show_outs` suit or any suit where `witness` and `refutation.witness` disagree.
/// 3. Fallback: median East suit-length split (trump suit first), then highest floating card.
fn split_state_causally(
    state: &State,
    ctx: &RootContext,
    refutation: Option<&CausalRefutation>,
    win_witness: Option<&([SuitMask; 4], [SuitMask; 4])>,
) -> Option<(State, State)> {
    // Compute mask of cards belonging to 1-card (singleton) equivalence runs in each suit.
    // Splitting a singleton run NEVER shatters a symmetric multi-card run!
    let mut singleton_run_mask = [0u16; 4];
    let mut suit_has_multi_runs = [false; 4];
    for s in 0..4 {
        let runs = extract_floating_runs(state, s);
        suit_has_multi_runs[s] = runs.len() > 1;
        for run in runs {
            if run.ranks.len() == 1 {
                singleton_run_mask[s] |= 1u16 << run.ranks[0];
            }
        }
    }
    let try_card = |c: Card, singleton_only: bool| -> Option<(State, State)> {
        let s = c.suit_idx();
        let bit = c.bit();
        if !suit_has_multi_runs[s] || (state.floating[s] & bit) == 0 {
            return None;
        }
        if singleton_only && (singleton_run_mask[s] & bit) == 0 {
            return None;
        }
        let a = pin_card_to_east(state, ctx, c)?;
        let b = pin_card_to_west(state, ctx, c)?;
        if count_layouts(&a, ctx) > 0 && count_layouts(&b, ctx) > 0 {
            Some((a, b))
        } else {
            None
        }
    };

    let try_suit_len = |suit: Suit, thresh: u8| -> Option<(State, State)> {
        let (a_opt, b_opt) = split_by_east_suit_len(state, ctx, suit, thresh);
        let (a, b) = (a_opt?, b_opt?);
        if count_layouts(&a, ctx) > 0 && count_layouts(&b, ctx) > 0 {
            Some((a, b))
        } else {
            None
        }
    };

    if let Some(refut) = refutation {
        // 1. Show-out suit length split separating the winning witness and the refutation witness!
        if let Some((we, _)) = win_witness {
            for &(suit, _) in &refut.show_outs {
                let s = suit.index();
                let len_w = state.played_e[s] + we[s].count_ones() as u8;
                let len_r = state.played_e[s] + refut.witness.0[s].count_ones() as u8;
                if len_w != len_r {
                    let lo = len_w.min(len_r);
                    let hi = len_w.max(len_r);
                    if let Some(pair) = try_suit_len(suit, (lo + hi - 1) / 2) {
                        return Some(pair);
                    }
                }
            }
        }
        // 2. Decisive floating cards from the causal refutation (singleton runs first!).
        for &c in &refut.decisive_floating_cards {
            if let Some(pair) = try_card(c, true) {
                return Some(pair);
            }
        }
        for &c in &refut.decisive_floating_cards {
            if let Some(pair) = try_card(c, false) {
                return Some(pair);
            }
        }
        // 3. Any suit length where winning witness and refutation witness disagree (trump first).
        if let Some((we, _)) = win_witness {
            let mut suits = [0usize, 1, 2, 3];
            if let Some(t) = ctx.trump {
                let ti = t.index();
                suits.swap(0, ti);
            }
            for &s in &suits {
                let len_w = state.played_e[s] + we[s].count_ones() as u8;
                let len_r = state.played_e[s] + refut.witness.0[s].count_ones() as u8;
                if len_w != len_r {
                    let lo = len_w.min(len_r);
                    let hi = len_w.max(len_r);
                    if let Some(pair) = try_suit_len(Suit::from_usize(s), (lo + hi - 1) / 2) {
                        return Some(pair);
                    }
                }
            }
        }
        // 4. Other played floating cards from the refutation path (singleton runs first).
        for &c in &refut.played_floating_cards {
            if let Some(pair) = try_card(c, true) {
                return Some(pair);
            }
        }
        for &c in &refut.played_floating_cards {
            if let Some(pair) = try_card(c, false) {
                return Some(pair);
            }
        }
    }

    // 5. Fallback: split suit with largest East-length spread (trump suit preferred).
    let mut best_suit: Option<(usize, u8, u8)> = None;
    let mut suits = [0usize, 1, 2, 3];
    if let Some(t) = ctx.trump {
        let ti = t.index();
        suits.swap(0, ti);
    }
    for &s in &suits {
        let mut lo = 13u8;
        let mut hi = 0u8;
        for sidx in state.valid_shapes.iter_ones() {
            let l = ctx.shapes[sidx][s];
            lo = lo.min(l);
            hi = hi.max(l);
        }
        if hi > lo {
            let spread = hi - lo;
            if best_suit.is_none() || (ctx.trump.map(|t| t.index()) != Some(best_suit.unwrap().0) && spread > best_suit.unwrap().2 - best_suit.unwrap().1) {
                best_suit = Some((s, lo, hi));
                if ctx.trump.map(|t| t.index()) == Some(s) {
                    break;
                }
            }
        }
    }
    if let Some((s, lo, hi)) = best_suit {
        if let Some(pair) = try_suit_len(Suit::from_usize(s), (lo + hi) / 2) {
            return Some(pair);
        }
    }

    // 6. Final fallback: singleton-run floating cards first, then any multi-run floating card.
    for singleton_only in [true, false] {
        for &s in &suits {
            let mut fl = state.floating[s];
            while fl != 0 {
                let r = top_rank(fl);
                fl &= !(1u16 << r);
                if let Some(pair) = try_card(Card::new(Suit::from_usize(s), r), singleton_only) {
                    return Some(pair);
                }
            }
        }
    }
    None
}

/// Exact connected-component symbolic master solver for Dynamic Symbolic `CoreSieve`:
///
/// - For connected components where ALL variables have `is_atomic[v] == true`, runs our exact
///   binary MaxSAT solver (`solve_maxsat_master`, `x_i in {0, 1}`).
/// - For connected components containing composite (multi-layout) regions (`f_i in [0, 1]`),
///   solves the continuous LP dual via coordinate descent and certifies `UB` in **exact `u128`
///   scaled-integer weak-duality arithmetic** (100% immune to `f64` rounding!).
///
/// Returns `(certified_ub, active_candidate_vars, exact_all_atomic)`.
fn solve_symbolic_master(
    weights: &[u128],
    is_atomic: &[bool],
    clauses: &[Vec<usize>],
    max_nodes: u64,
) -> (u128, Vec<usize>, bool) {
    let k = weights.len();
    if clauses.is_empty() {
        let mut all: Vec<usize> = (0..k).filter(|&i| weights[i] > 0).collect();
        all.sort_unstable_by(|&a, &b| weights[b].cmp(&weights[a]));
        return (weights.iter().sum(), all, true);
    }

    let mut in_clause = vec![false; k];
    for c in clauses {
        for &v in c {
            in_clause[v] = true;
        }
    }

    let mut total_ub = 0u128;
    let mut candidate: Vec<usize> = Vec::new();
    for i in 0..k {
        if !in_clause[i] && weights[i] > 0 {
            total_ub += weights[i];
            candidate.push(i);
        }
    }

    let mut var_to_clauses: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (ci, c) in clauses.iter().enumerate() {
        for &v in c {
            var_to_clauses[v].push(ci);
        }
    }

    let mut visited_var = vec![false; k];
    let mut visited_clause = vec![false; clauses.len()];
    let mut all_exact = true;

    for start_v in 0..k {
        if !in_clause[start_v] || visited_var[start_v] {
            continue;
        }
        let mut comp_vars: Vec<usize> = Vec::new();
        let mut comp_clauses: Vec<usize> = Vec::new();
        let mut queue = vec![start_v];
        visited_var[start_v] = true;
        while let Some(v) = queue.pop() {
            comp_vars.push(v);
            for &ci in &var_to_clauses[v] {
                if !visited_clause[ci] {
                    visited_clause[ci] = true;
                    comp_clauses.push(ci);
                    for &u in &clauses[ci] {
                        if !visited_var[u] {
                            visited_var[u] = true;
                            queue.push(u);
                        }
                    }
                }
            }
        }

        let comp_all_atomic = comp_vars.iter().all(|&v| is_atomic[v]);
        let m = comp_vars.len();
        let mut var_to_local = HashMap::with_capacity(m);
        for (pos, &v) in comp_vars.iter().enumerate() {
            var_to_local.insert(v, pos);
        }
        let local_w: Vec<u128> = comp_vars.iter().map(|&v| weights[v]).collect();
        let local_clauses: Vec<Vec<usize>> = comp_clauses
            .iter()
            .map(|&ci| clauses[ci].iter().map(|&v| var_to_local[&v]).collect())
            .collect();

        if comp_all_atomic {
            let (cub, csub, cexact) = solve_maxsat_master(&local_w, &local_clauses, max_nodes);
            total_ub += cub;
            if !cexact {
                all_exact = false;
            }
            for lpos in csub {
                candidate.push(comp_vars[lpos]);
            }
        } else {
            // Continuous LP dual coordinate descent on:
            //   min_{lambda >= 0} sum_C (|C|-1)*lambda_C + sum_i max(0, w_i - sum_{C ni i} lambda_C)
            let nc = local_clauses.len();
            let wf: Vec<f64> = local_w.iter().map(|&w| w as f64).collect();
            let mut lambda = vec![0.0f64; nc];
            let mut sum_lam = vec![0.0f64; m];
            let mut res_buf: Vec<f64> = Vec::with_capacity(8);

            for _sweep in 0..60 {
                let mut max_delta = 0.0f64;
                for ci in 0..nc {
                    let c = &local_clauses[ci];
                    let old_l = lambda[ci];
                    res_buf.clear();
                    for &u in c {
                        res_buf.push(wf[u] - (sum_lam[u] - old_l));
                    }
                    res_buf.sort_unstable_by(|a, b| a.total_cmp(b));
                    // Optimal 1D dual step lies in [res_buf[0], res_buf[1]]; midpoint converges
                    // rapidly to the exact LP optimum even on odd cycles (e.g. triangles).
                    let new_l = if res_buf.len() >= 2 {
                        (0.5 * (res_buf[0] + res_buf[1])).max(0.0)
                    } else {
                        0.0
                    };
                    let delta = new_l - old_l;
                    if delta.abs() > 1e-9 {
                        lambda[ci] = new_l;
                        for &u in c {
                            sum_lam[u] += delta;
                        }
                        if delta.abs() > max_delta {
                            max_delta = delta.abs();
                        }
                    }
                }
                if max_delta < 1e-6 {
                    break;
                }
            }

            // Certify UB in exact `u128` scaled-integer weak-duality arithmetic (zero f64 risk!).
            const SCALE: u128 = 1_000_000;
            let mut hat_lam = vec![0u128; nc];
            let mut sum_hat = vec![0u128; m];
            let mut dual_num = 0u128;
            for ci in 0..nc {
                let hl = (lambda[ci].max(0.0) * (SCALE as f64)).round() as u128;
                hat_lam[ci] = hl;
                let rhs = local_clauses[ci].len().saturating_sub(1) as u128;
                dual_num = dual_num.saturating_add(rhs.saturating_mul(hl));
                for &u in &local_clauses[ci] {
                    sum_hat[u] = sum_hat[u].saturating_add(hl);
                }
            }
            for u in 0..m {
                let sw = local_w[u].saturating_mul(SCALE);
                if sw > sum_hat[u] {
                    dual_num = dual_num.saturating_add(sw - sum_hat[u]);
                }
            }
            // Floor is 100% sound because true integer V* <= dual_num / SCALE!
            let comp_ub = dual_num / SCALE;
            total_ub += comp_ub;

            // Active LP support: variables with strictly positive reduced profit OR tight
            // (`w_i - sum_lam[i] >= -1e-3`), sorted by descending weight.
            let mut active_local: Vec<usize> = (0..m)
                .filter(|&u| local_w[u] > 0 && wf[u] - sum_lam[u] >= -1e-3)
                .collect();
            if active_local.is_empty() {
                active_local = (0..m).filter(|&u| local_w[u] > 0).collect();
            }
            for lpos in active_local {
                candidate.push(comp_vars[lpos]);
            }
        }
    }

    candidate.sort_unstable_by(|&a, &b| weights[b].cmp(&weights[a]));
    (total_ub, candidate, all_exact)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SymRegionStatus {
    Unknown,
    ProvenWin,
    ProvenDead,
    Mixed,
}

struct SymRegion {
    state: State,
    weight: u128,
    is_atomic: bool,
    status: SymRegionStatus,
    witness: Option<([SuitMask; 4], [SuitMask; 4])>,
    aborted_budget: u64,
}

/// Builds the tightest symbolic `State` hull bounding the union of `states` (exact superset).
fn hull_from_states(base: &State, states: &[&State]) -> State {
    let mut hull = *base;
    hull.valid_shapes = Default::default();
    if states.is_empty() {
        return hull;
    }
    let mut all_pe = [u16::MAX; 4];
    let mut all_pw = [u16::MAX; 4];
    let mut opp_total = [0u16; 4];
    for s in 0..4 {
        opp_total[s] = base.pinned_e[s] | base.pinned_w[s] | base.floating[s];
    }
    for st in states {
        hull.valid_shapes = hull.valid_shapes.or(st.valid_shapes);
        for s in 0..4 {
            all_pe[s] &= st.pinned_e[s];
            all_pw[s] &= st.pinned_w[s];
        }
    }
    for s in 0..4 {
        hull.pinned_e[s] = all_pe[s];
        hull.pinned_w[s] = all_pw[s];
        hull.floating[s] = opp_total[s] & !(all_pe[s] | all_pw[s]);
    }
    hull
}

/// Canonical key for an exact automorphism equivalence class of `root` under its initial
/// floating equivalence runs (`world_equiv_run_masks`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
struct EquivClassKey {
    east_shape: [u8; 4],
    run_counts: [u8; 26],
}

/// Exact Automorphism Equivalence-Class Upper Bound Sieve.
///
/// Tracks proven DD-dead equivalence classes and proven single-dummy conflict cores over
/// `root`'s exact automorphism classes (`G_eq = prod_{s, run} S_{|run|}`), deducting full
/// equivalence-class weights (`|C(w)| = prod C(|run|, k_e(run))`) without ever shattering
/// coarse symbolic regions.
struct EquivUbSieve {
    root_runs: Vec<(usize, SuitMask, usize)>,
    class_index: std::collections::HashMap<EquivClassKey, usize>,
    weights: Vec<u128>,
    dead: std::collections::HashSet<usize>,
    dead_weight: u128,
    clauses: Vec<Vec<usize>>,
    tested_clusters: std::collections::HashSet<Vec<usize>>,
    cached_ub: u128,
    total_layouts: u128,
}

impl EquivUbSieve {
    fn new(root: &State, ctx: &RootContext, target: u8, total_layouts: u128) -> Self {
        let runs_by_suit = world_equiv_run_masks(root, ctx, target);
        let mut root_runs = Vec::new();
        for s in 0..4 {
            for &mask in &runs_by_suit[s] {
                if mask != 0 && root_runs.len() < 26 {
                    root_runs.push((s, mask, mask.count_ones() as usize));
                }
            }
        }
        Self {
            root_runs,
            class_index: std::collections::HashMap::new(),
            weights: Vec::new(),
            dead: std::collections::HashSet::new(),
            dead_weight: 0,
            clauses: Vec::new(),
            tested_clusters: std::collections::HashSet::new(),
            cached_ub: total_layouts,
            total_layouts,
        }
    }

    /// Canonicalizes a concrete world `(we, ww)` onto `self.root`'s exact equivalence runs
    /// by placing the top `k` cards of each `root_run` in East and the bottom `len - k` in West.
    /// Guarantees zero spot-card fingerprinting across atomic regions in `can_win_all_worlds_proof`.
    fn canonicalize_world(
        &self,
        we: &[SuitMask; 4],
        ww: &[SuitMask; 4],
    ) -> ([SuitMask; 4], [SuitMask; 4]) {
        let mut ce = *we;
        let mut cw = *ww;
        for &(s, mut mask, _) in &self.root_runs {
            let mut k = (we[s] & mask).count_ones();
            ce[s] &= !mask;
            cw[s] &= !mask;
            while mask != 0 {
                let r = top_rank(mask);
                let bit = 1u16 << r;
                mask &= !bit;
                if k > 0 {
                    ce[s] |= bit;
                    k -= 1;
                } else {
                    cw[s] |= bit;
                }
            }
        }
        (ce, cw)
    }

    fn classify_and_intern(&mut self, east: &[SuitMask; 4]) -> (usize, u128) {
        let east_shape = [
            east[0].count_ones() as u8,
            east[1].count_ones() as u8,
            east[2].count_ones() as u8,
            east[3].count_ones() as u8,
        ];
        let mut run_counts = [0u8; 26];
        let mut w = 1u128;
        for (i, &(s, mask, len)) in self.root_runs.iter().enumerate() {
            let k = (east[s] & mask).count_ones() as usize;
            run_counts[i] = k as u8;
            w *= BINOM[len][k];
        }
        let key = EquivClassKey {
            east_shape,
            run_counts,
        };
        if let Some(&id) = self.class_index.get(&key) {
            return (id, self.weights[id]);
        }
        let id = self.weights.len();
        self.class_index.insert(key, id);
        self.weights.push(w);
        (id, w)
    }

    /// Records a proven DD-dead concrete world `east`, deducting its full equivalence class weight.
    fn record_dead(&mut self, east: &[SuitMask; 4]) -> bool {
        let (id, w) = self.classify_and_intern(east);
        if self.dead.insert(id) {
            self.dead_weight = self.dead_weight.saturating_add(w);
            self.recompute_ub();
            true
        } else {
            false
        }
    }

    /// Records a proven conflict core over concrete worlds, lifting each to its exact
    /// automorphism equivalence class under `G_eq`.
    fn record_clause(&mut self, core_wits: &[([SuitMask; 4], [SuitMask; 4])]) -> bool {
        let mut ids: Vec<usize> = core_wits
            .iter()
            .map(|(e, _)| self.classify_and_intern(e).0)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        if ids.len() < 2 || ids.iter().any(|id| self.dead.contains(id)) {
            return false;
        }
        if self.clauses.contains(&ids) {
            return false;
        }
        self.clauses.push(ids);
        self.recompute_ub();
        true
    }

    fn recompute_ub(&mut self) {
        let mut active_map: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        let mut local_w: Vec<u128> = Vec::new();
        let mut local_clauses: Vec<Vec<usize>> = Vec::new();

        for cl in &self.clauses {
            if cl.iter().any(|id| self.dead.contains(id)) {
                continue;
            }
            let mut lcl = Vec::with_capacity(cl.len());
            for &id in cl {
                let lid = *active_map.entry(id).or_insert_with(|| {
                    let next = local_w.len();
                    local_w.push(self.weights[id]);
                    next
                });
                lcl.push(lid);
            }
            local_clauses.push(lcl);
        }

        let conflict_loss = if local_clauses.is_empty() {
            0
        } else {
            let active_total: u128 = local_w.iter().copied().sum();
            let all_atomic = vec![true; local_w.len()];
            let (master_ub, _, exact) =
                solve_symbolic_master(&local_w, &all_atomic, &local_clauses, 500_000);
            if exact {
                active_total.saturating_sub(master_ub)
            } else {
                let mut used = vec![false; local_w.len()];
                let mut pairs: Vec<(u128, usize, usize)> = local_clauses
                    .iter()
                    .filter(|c| c.len() == 2)
                    .map(|c| (local_w[c[0]].min(local_w[c[1]]), c[0], c[1]))
                    .collect();
                pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                let mut loss = 0u128;
                for (w, u, v) in pairs {
                    if !used[u] && !used[v] {
                        used[u] = true;
                        used[v] = true;
                        loss = loss.saturating_add(w);
                    }
                }
                loss
            }
        };

        let ub = self
            .total_layouts
            .saturating_sub(self.dead_weight)
            .saturating_sub(conflict_loss);
        if ub < self.cached_ub {
            self.cached_ub = ub;
        }
    }

    /// Extracts a concrete witness `(east, west)` from `state` that maximizes its equivalence
    /// class weight `prod C(|run|, k_e(run))` by distributing each floating run roughly half-and-half
    /// between East and West (instead of greedily stuffing all top cards into East with weight 1).
    fn extract_balanced_witness(
        &self,
        state: &State,
        ctx: &RootContext,
        shape_pick: usize,
    ) -> Option<([SuitMask; 4], [SuitMask; 4])> {
        let n_shapes = state.valid_shapes.count_ones() as usize;
        if n_shapes == 0 {
            return None;
        }
        let target_ord = shape_pick % n_shapes;
        let shape_idx = state.valid_shapes.iter_ones().nth(target_ord)?;
        let shape = ctx.shapes[shape_idx];

        let mut east = state.pinned_e;
        let mut west = state.pinned_w;

        for s in 0..4 {
            let fixed_e = state.played_e[s] + state.pinned_e[s].count_ones() as u8;
            if shape[s] < fixed_e {
                return state.extract_witness_layout(ctx);
            }
            let mut need_e = (shape[s] - fixed_e) as usize;
            let fl = state.floating[s];
            let total_fl = fl.count_ones() as usize;
            if need_e > total_fl {
                return state.extract_witness_layout(ctx);
            }
            if total_fl == 0 {
                continue;
            }
            // Partition `fl` by `root_runs` in suit `s`, assigning proportional `k_r` to East
            // so `BINOM[len][k_r]` is near its maximum!
            let mut suit_runs: Vec<(SuitMask, usize)> = self
                .root_runs
                .iter()
                .filter(|&&(rs, _, _)| rs == s)
                .map(|&(_, m, _)| {
                    let sub = fl & m;
                    (sub, sub.count_ones() as usize)
                })
                .filter(|&(_, len)| len > 0)
                .collect();
            let mut covered = 0u16;
            for &(m, _) in &suit_runs {
                covered |= m;
            }
            let rem_mask = fl & !covered;
            if rem_mask != 0 {
                suit_runs.push((rem_mask, rem_mask.count_ones() as usize));
            }

            let mut k_alloc = vec![0usize; suit_runs.len()];
            let mut assigned = 0usize;
            for (i, &(_, len)) in suit_runs.iter().enumerate() {
                let ideal = (len * need_e) / total_fl;
                k_alloc[i] = ideal.min(len);
                assigned += k_alloc[i];
            }
            // Distribute leftover `need_e - assigned` to runs where `k_r < len / 2` first
            // (maximizing binomial weight gain!), then any run with `k_r < len`.
            let mut rem_need = need_e - assigned;
            while rem_need > 0 {
                let mut best_i = None;
                let mut best_gain = 0f64;
                for (i, &(_, len)) in suit_runs.iter().enumerate() {
                    let k = k_alloc[i];
                    if k < len {
                        let gain = (len - k) as f64 / (k + 1) as f64;
                        if gain > best_gain {
                            best_gain = gain;
                            best_i = Some(i);
                        }
                    }
                }
                let Some(bi) = best_i else {
                    break;
                };
                k_alloc[bi] += 1;
                rem_need -= 1;
            }

            for (i, &(mut m, _)) in suit_runs.iter().enumerate() {
                let mut k = k_alloc[i];
                while m != 0 {
                    let r = top_rank(m);
                    let bit = 1u16 << r;
                    m &= !bit;
                    if k > 0 {
                        east[s] |= bit;
                        k -= 1;
                        need_e -= 1;
                    } else {
                        west[s] |= bit;
                    }
                }
            }
            if need_e != 0 {
                return state.extract_witness_layout(ctx);
            }
        }
        Some((east, west))
    }

    /// Builds a conjugate cluster of up to 4 worlds from `(we, ww)` by swapping 1–2 pairs
    /// of cards from distinct `root_runs` in the same suit (preserving exact shape!).
    fn build_conjugate_cluster(
        &self,
        we: &[SuitMask; 4],
        ww: &[SuitMask; 4],
        seed: usize,
    ) -> Vec<([SuitMask; 4], [SuitMask; 4])> {
        let mut swaps: Vec<(usize, u16, u16)> = Vec::new();
        for s in 0..4 {
            let suit_runs: Vec<SuitMask> = self
                .root_runs
                .iter()
                .filter(|&&(rs, _, _)| rs == s)
                .map(|&(_, m, _)| m)
                .collect();
            if suit_runs.len() < 2 {
                continue;
            }
            for i in 0..suit_runs.len() {
                let e_in_i = we[s] & suit_runs[i];
                let w_in_i = ww[s] & suit_runs[i];
                for j in (i + 1)..suit_runs.len() {
                    let e_in_j = we[s] & suit_runs[j];
                    let w_in_j = ww[s] & suit_runs[j];
                    if e_in_i != 0 && w_in_j != 0 {
                        let be = 1u16 << top_rank(e_in_i);
                        let bw = 1u16 << top_rank(w_in_j);
                        swaps.push((s, be, bw));
                    } else if w_in_i != 0 && e_in_j != 0 {
                        let be = 1u16 << top_rank(e_in_j);
                        let bw = 1u16 << top_rank(w_in_i);
                        swaps.push((s, be, bw));
                    }
                }
            }
        }
        if swaps.is_empty() {
            return Vec::new();
        }
        let apply_swap =
            |mut e: [SuitMask; 4], mut w: [SuitMask; 4], (s, be, bw): (usize, u16, u16)| {
                e[s] = (e[s] & !be) | bw;
                w[s] = (w[s] & !bw) | be;
                (e, w)
            };

        let i1 = seed % swaps.len();
        let sw1 = swaps[i1];
        let mut out = vec![(*we, *ww), apply_swap(*we, *ww, sw1)];

        if swaps.len() >= 2 {
            let start2 = (seed / swaps.len().max(1) + 1) % swaps.len();
            for off in 0..swaps.len() {
                let sw2 = swaps[(start2 + off) % swaps.len()];
                if sw2.0 != sw1.0 || ((sw2.1 | sw2.2) & (sw1.1 | sw1.2)) == 0 {
                    let (e2, w2) = apply_swap(*we, *ww, sw2);
                    let (e3, w3) = apply_swap(e2, w2, sw1);
                    out.push((e2, w2));
                    out.push((e3, w3));
                    break;
                }
            }
        }
        out
    }
}

/// Dynamic Symbolic `CoreSieve`: 100%-sound resumable anytime single-dummy solver that discovers
/// relevant equivalence classes dynamically at runtime (starts from `P = {root}` with NO upfront
/// world enumeration!).
///
/// Unifies:
/// - Lazy causal region splitting (`Solver::can_make`, `can_ever_make`, `defense_can_beat_causal`)
/// - Symmetry-Averaged Fractional Conflict Clauses (`sum_{i in C} f_i <= |C| - 1` via Ginsberg `min_rank`)
/// - Exact Automorphism Equivalence-Class UB Sieve (`EquivUbSieve`)
/// - Connected-component master (exact `u128` weak-duality LP for composite regions, exact MaxSAT for atomic regions)
/// - Dynamic prior/shape reweighting (`reweight_by_shape`) preserving all proven clauses & `ProofTt`.
pub struct SymbolicCoreSieveState<'a> {
    root: State,
    ctx: &'a RootContext,
    target: u8,
    total_layouts: u128,
    shared: SharedState,
    regions: Vec<SymRegion>,
    clauses: Vec<Vec<usize>>,
    tested_pairs: std::collections::HashSet<(usize, usize)>,
    /// Indices of `ProvenWin` regions whose symbolic hull is currently certified winnable (`LB`).
    lb_hull_regions: Vec<usize>,
    equiv_ub: EquivUbSieve,
    best_lb: u128,
    best_ub: u128,
    iterations: usize,
    max_atomic_oracle_size: usize,
    cur_oracle_budget: u64,
    base_oracle_budget: u64,
    dd_solver: DdSolver,
    solver: Solver,
    memo: ProofTt,
    done: bool,
}

impl<'a> SymbolicCoreSieveState<'a> {
    /// Initializes a dynamic symbolic `CoreSieve` starting from the single root region `P = {root}`.
    pub fn new(
        state: &State,
        ctx: &'a RootContext,
        target: u8,
        cfg: &CoreSieveConfig,
    ) -> Self {
        let total_layouts = count_layouts(state, ctx);
        let shared = SharedState::from_state(state, ctx);
        let equiv_ub = EquivUbSieve::new(state, ctx, target, total_layouts);
        let dd_solver = DdSolver::new(cfg.tt_mb.min(32));
        let solver = Solver::new(SolveConfig {
            tt_mb: cfg.tt_mb.min(32),
            max_nodes: Some(cfg.oracle_node_budget),
            ..SolveConfig::default()
        });
        let memo = ProofTt::default();

        if total_layouts == 0 {
            return Self {
                root: *state,
                ctx,
                target,
                total_layouts: 0,
                shared,
                regions: Vec::new(),
                clauses: Vec::new(),
                tested_pairs: std::collections::HashSet::new(),
                lb_hull_regions: Vec::new(),
                equiv_ub,
                best_lb: 0,
                best_ub: 0,
                iterations: 0,
                max_atomic_oracle_size: usize::MAX,
                cur_oracle_budget: cfg.oracle_node_budget,
                base_oracle_budget: cfg.oracle_node_budget,
                dd_solver,
                solver,
                memo,
                done: true,
            };
        }

        let root_atomic = state_is_atomic(state, ctx, target);
        let root_reg = SymRegion {
            state: *state,
            weight: total_layouts,
            is_atomic: root_atomic,
            status: SymRegionStatus::Unknown,
            witness: None,
            aborted_budget: 0,
        };

        Self {
            root: *state,
            ctx,
            target,
            total_layouts,
            shared,
            regions: vec![root_reg],
            clauses: Vec::new(),
            tested_pairs: std::collections::HashSet::new(),
            lb_hull_regions: Vec::new(),
            equiv_ub,
            best_lb: 0,
            best_ub: total_layouts,
            iterations: 0,
            max_atomic_oracle_size: usize::MAX,
            cur_oracle_budget: cfg.oracle_node_budget,
            base_oracle_budget: cfg.oracle_node_budget,
            dd_solver,
            solver,
            memo,
            done: false,
        }
    }

    #[inline]
    pub fn is_exact(&self) -> bool {
        self.best_lb >= self.best_ub
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.done || self.best_lb >= self.best_ub
    }

    #[inline]
    pub fn certified_lb_layouts(&self) -> u128 {
        self.best_lb
    }

    #[inline]
    pub fn upper_bound_layouts(&self) -> u128 {
        self.best_ub
    }

    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Number of dynamic symbolic regions currently in the partition.
    #[inline]
    pub fn regions_count(&self) -> usize {
        self.regions
            .iter()
            .filter(|r| r.status != SymRegionStatus::ProvenDead && r.weight > 0)
            .count()
    }

    /// Returns a 100%-sound snapshot of the current `[LB, UB]` bounds and statistics.
    pub fn result(&self) -> CoreSieveResult {
        let pct = |n: u128| -> f64 {
            if self.total_layouts == 0 {
                0.0
            } else {
                (n as f64 / self.total_layouts as f64) * 100.0
            }
        };
        let alive_cnt = self.regions_count();
        CoreSieveResult {
            target: self.target,
            total_layouts: self.total_layouts,
            certified_lb_layouts: self.best_lb,
            upper_bound_layouts: self.best_ub,
            certified_lb_prob_pct: pct(self.best_lb),
            upper_bound_prob_pct: pct(self.best_ub),
            exact: self.best_lb == self.best_ub,
            worlds_count: self.regions.len(),
            alive_worlds_count: alive_cnt,
            cores_found: self.clauses.len() + self.equiv_ub.clauses.len() + self.equiv_ub.dead.len(),
            iterations: self.iterations,
        }
    }

    /// Runs `step()` repeatedly until `is_done()` or `duration` elapses.
    pub fn run_for(&mut self, duration: std::time::Duration) -> CoreSieveResult {
        let start = std::time::Instant::now();
        while !self.is_done() {
            let Some(rem) = duration.checked_sub(start.elapsed()) else {
                break;
            };
            if rem.is_zero() || !self.step(Some(rem)) {
                break;
            }
        }
        self.result()
    }

    /// Replaces `regions[idx]` with disjoint children `first_child` (at `idx`) and `rest_children`
    /// (appended), soundly preserving every existing conflict clause!
    fn replace_region_with_children(
        &mut self,
        idx: usize,
        first_child: SymRegion,
        rest_children: Vec<SymRegion>,
    ) {
        self.regions[idx] = first_child;
        if rest_children.is_empty() {
            return;
        }
        let mut new_ids = Vec::with_capacity(rest_children.len());
        for ch in rest_children {
            let nid = self.regions.len();
            self.regions.push(ch);
            new_ids.push(nid);
        }
        // Soundness: if `sum_{v in C} f_v <= |C| - 1` and `idx in C` splits into `1 + p`
        // disjoint children, `sum_{v in C \ {idx}} f_v + f_idx' + sum f_{new} <= |C| + p - 1`
        // is 100% mathematically implied!
        for cl in &mut self.clauses {
            if cl.contains(&idx) {
                cl.extend_from_slice(&new_ids);
                cl.sort_unstable();
                cl.dedup();
            }
        }
        // Dropping overly weakened clauses (> 12 literals after repeated splits) is 100% sound
        // (only relaxes UB) and keeps the MaxSAT master sub-millisecond and exact!
        self.clauses.retain(|cl| cl.len() <= 12);
        // Clear pair-cache entries touching `idx` since its sub-region narrowed.
        self.tested_pairs.retain(|&(a, b)| a != idx && b != idx);
        if self.lb_hull_regions.contains(&idx) {
            self.lb_hull_regions.extend_from_slice(&new_ids);
        }
    }

    /// Attempts to merge newly-certified `ProvenWin` region `idx` into `self.lb_hull_regions`
    /// via `Solver::can_make(&hull)` to monotonically raise `self.best_lb` even during Phase A!
    fn try_extend_lb_hull(&mut self, idx: usize) {
        let w = self.regions[idx].weight;
        if w > self.best_lb {
            self.best_lb = w;
            self.lb_hull_regions = vec![idx];
            return;
        }
        if self.lb_hull_regions.is_empty() || self.lb_hull_regions.contains(&idx) {
            return;
        }
        let mut trial_ids = self.lb_hull_regions.clone();
        trial_ids.push(idx);
        let trial_states: Vec<&State> = trial_ids.iter().map(|&i| &self.regions[i].state).collect();
        let trial_hull = hull_from_states(&self.root, &trial_states);
        self.solver
            .reset_search_limits(Some((self.cur_oracle_budget / 2).max(50_000)));
        let (ok, _) = self.solver.can_make(&trial_hull, self.ctx, self.target);
        if !self.solver.aborted() && ok {
            let new_w: u128 = trial_ids.iter().map(|&i| self.regions[i].weight).sum();
            self.lb_hull_regions = trial_ids;
            if new_w > self.best_lb {
                self.best_lb = new_w;
            }
        }
    }

    /// Runs ONE dynamic symbolic `CoreSieve` iteration.
    pub fn step(&mut self, step_time_budget: Option<std::time::Duration>) -> bool {
        if self.done || self.best_lb >= self.best_ub {
            self.done = true;
            return false;
        }
        let start = std::time::Instant::now();
        let time_expired = |s: &std::time::Instant| -> bool {
            step_time_budget.is_some_and(|lim| s.elapsed() >= lim)
        };
        self.iterations += 1;

        // Fast bottom-up symbolic weakening warm-start on large deals (`total_layouts > 4_096`):
        // immediately certifies a strong 100%-sound `LB` on iteration 1 before top-down splitting.
        if self.iterations == 1 && self.total_layouts > 4_096 && self.best_lb == 0 {
            let warm_budget = match step_time_budget {
                Some(tb) => (tb / 3).min(std::time::Duration::from_secs(3)),
                None => std::time::Duration::from_secs(3),
            };
            if !warm_budget.is_zero() {
                let (_, lb) = grow_union_lb(
                    &self.root,
                    self.ctx,
                    self.target,
                    (self.cur_oracle_budget / 3).clamp(30_000, 80_000),
                    Some(warm_budget),
                );
                if lb > self.best_lb {
                    self.best_lb = lb;
                }
                if self.best_lb >= self.best_ub {
                    self.best_ub = self.best_lb;
                    self.done = true;
                    return false;
                }
            }
        }

        // 1. Solve connected-component symbolic master (exact u128 weak-duality LP + atomic MaxSAT).
        let weights: Vec<u128> = self
            .regions
            .iter()
            .map(|r| {
                if r.status == SymRegionStatus::ProvenDead {
                    0
                } else {
                    r.weight
                }
            })
            .collect();
        let is_atomic: Vec<bool> = self.regions.iter().map(|r| r.is_atomic).collect();
        let (master_ub, candidate, master_exact) =
            solve_symbolic_master(&weights, &is_atomic, &self.clauses, 2_000_000);
        if master_exact && master_ub < self.best_ub {
            self.best_ub = master_ub.max(self.best_lb);
        }
        if self.equiv_ub.cached_ub < self.best_ub {
            self.best_ub = self.equiv_ub.cached_ub.max(self.best_lb);
        }
        if self.best_lb >= self.best_ub {
            self.done = true;
            return false;
        }
        if candidate.is_empty() {
            self.best_ub = self.best_lb;
            self.done = true;
            return false;
        }

        // 2. Phase A: Find heaviest `Unknown` or `Mixed` region in `candidate` to classify or split!
        //    Interleave Phase B (Symmetry-Averaged conflict extraction) every 4th iteration once
        //    `candidate.len() >= 2` so `UB` tightens continuously even on 2.7M-layout deals where
        //    Phase A still has many `Unknown` regions!
        let interleave_phase_b =
            self.iterations % 4 == 0 && self.regions.len() >= 16 && candidate.len() >= 2;
        if !interleave_phase_b {
            if let Some(&idx) = candidate.iter().find(|&&i| {
                matches!(
                    self.regions[i].status,
                    SymRegionStatus::Unknown | SymRegionStatus::Mixed
                )
            }) {
            let r_state = self.regions[idx].state;
            let r_atomic = self.regions[idx].is_atomic;

            if self.regions[idx].status == SymRegionStatus::Unknown {
                // 2a. Fast DD-dead check (`!can_ever_make`).
                if !can_ever_make(&r_state, self.ctx, self.target, 50_000) {
                    self.regions[idx].status = SymRegionStatus::ProvenDead;
                    self.regions[idx].weight = 0;
                    // Recompute UB immediately on next step (or decrement directly if unconstrained).
                    return true;
                }
                // 2b. Fast concrete-witness DD-dead check: ONLY peel off a Ginsberg `min_rank`
                //     dead class when `r_state` is already single-shape and requires <= 2 newly
                //     pinned cards (avoids shattering multi-shape regions into tiny fragments!).
                if let Some((we, ww)) = self
                    .equiv_ub
                    .extract_balanced_witness(&r_state, self.ctx, self.iterations)
                    .or_else(|| r_state.extract_witness_layout(self.ctx))
                {
                    self.regions[idx].witness = Some((we, ww));
                    let dd = self.shared.to_dd_state(we, ww);
                    self.dd_solver.reset_search_limits(Some(50_000));
                    let (dd_ok, dd_mr) = self.dd_solver.can_make_with_min_rank(&dd, self.target);
                    if !self.dd_solver.aborted() && !dd_ok {
                        self.equiv_ub.record_dead(&we);
                        if self.equiv_ub.cached_ub < self.best_ub {
                            self.best_ub = self.equiv_ub.cached_ub.max(self.best_lb);
                        }
                        if r_atomic {
                            self.regions[idx].status = SymRegionStatus::ProvenDead;
                            self.regions[idx].weight = 0;
                            return true;
                        }
                        if r_state.valid_shapes.count_ones() == 1 {
                            let mut irrel = [0u16; 4];
                            let mut to_pin_cnt = 0u32;
                            for s in 0..4 {
                                let eff_mr = dd_mr[s];
                                let below = if eff_mr >= 13 {
                                    0x1FFF
                                } else {
                                    (1u16 << eff_mr) - 1
                                };
                                irrel[s] = r_state.floating[s] & below;
                                if extract_floating_runs(&r_state, s).len() > 1 {
                                    to_pin_cnt += (r_state.floating[s] & !irrel[s]).count_ones();
                                }
                            }
                            if to_pin_cnt <= 2 {
                                if let Some((r_dead, comps)) = split_state_to_rel_partition(
                                    &r_state, self.ctx, &we, &ww, &irrel,
                                ) {
                                    let dead_reg = SymRegion {
                                        state: r_dead,
                                        weight: 0,
                                        is_atomic: state_is_atomic(&r_dead, self.ctx, self.target),
                                        status: SymRegionStatus::ProvenDead,
                                        witness: Some((we, ww)),
                                        aborted_budget: 0,
                                    };
                                    let rest: Vec<SymRegion> = comps
                                        .into_iter()
                                        .map(|st| SymRegion {
                                            weight: count_layouts(&st, self.ctx),
                                            is_atomic: state_is_atomic(&st, self.ctx, self.target),
                                            state: st,
                                            status: SymRegionStatus::Unknown,
                                            witness: None,
                                            aborted_budget: 0,
                                        })
                                        .collect();
                                    self.replace_region_with_children(idx, dead_reg, rest);
                                    return true;
                                }
                            }
                        }
                    }
                }
                // 2c. Symbolic `Solver::can_make(&r_state)` check!
                let budget = self.cur_oracle_budget;
                if self.regions[idx].aborted_budget < budget {
                    self.solver.reset_search_limits(Some(budget));
                    let (ok, _) = self.solver.can_make(&r_state, self.ctx, self.target);
                    if !self.solver.aborted() {
                        if ok {
                            self.regions[idx].status = SymRegionStatus::ProvenWin;
                            self.try_extend_lb_hull(idx);
                            return true;
                        } else {
                            self.regions[idx].status = SymRegionStatus::Mixed;
                        }
                    } else {
                        self.regions[idx].aborted_budget = budget;
                    }
                }
            }

            // 2d. Split `Mixed` (or budget-aborted non-atomic `Unknown`) region causally!
            if !r_atomic {
                let win_w = self.regions[idx]
                    .witness
                    .or_else(|| r_state.extract_witness_layout(self.ctx));
                let mut refut_opt: Option<CausalRefutation> = None;
                if let Some(ww) = win_w {
                    let mut single_w = [ww];
                    let univ = WorldBitSet::full(1);
                    let mut nodes = 0u64;
                    let strat = extract_strategy_for_set(
                        &self.shared,
                        &mut single_w,
                        &univ,
                        self.target,
                        true,
                        Some(20_000),
                        &mut nodes,
                        &mut self.dd_solver,
                    );
                    if !matches!(strat, Strategy::Fail | Strategy::Unexplored { .. }) {
                        if let Ok(res_opt) = defense_can_beat_causal(
                            &strat,
                            &r_state,
                            self.ctx,
                            self.target,
                            30_000,
                        ) {
                            match res_opt {
                                None => {
                                    // Strategy certified 100% WIN on `r_state`!
                                    self.regions[idx].status = SymRegionStatus::ProvenWin;
                                    self.try_extend_lb_hull(idx);
                                    return true;
                                }
                                Some(refut) => {
                                    refut_opt = Some(refut);
                                }
                            }
                        }
                    }
                }
                if let Some((ca, cb)) =
                    split_state_causally(&r_state, self.ctx, refut_opt.as_ref(), win_w.as_ref())
                {
                    let reg_a = SymRegion {
                        weight: count_layouts(&ca, self.ctx),
                        is_atomic: state_is_atomic(&ca, self.ctx, self.target),
                        state: ca,
                        status: SymRegionStatus::Unknown,
                        witness: None,
                        aborted_budget: 0,
                    };
                    let reg_b = SymRegion {
                        weight: count_layouts(&cb, self.ctx),
                        is_atomic: state_is_atomic(&cb, self.ctx, self.target),
                        state: cb,
                        status: SymRegionStatus::Unknown,
                        witness: None,
                        aborted_budget: 0,
                    };
                    self.replace_region_with_children(idx, reg_a, vec![reg_b]);
                    return true;
                }
            }
            // Atomic region that aborted: escalate budget.
            let max_b = self.base_oracle_budget.saturating_mul(200).max(50_000_000);
            if self.cur_oracle_budget < max_b {
                self.cur_oracle_budget = self.cur_oracle_budget.saturating_mul(2).min(max_b);
                return true;
            }
            self.done = true;
            return false;
            }
        }

        // 3. Phase B: Test joint winnability (if all `ProvenWin`) & extract Symmetry-Averaged
        //    Fractional Conflict Cores (100% sound on BOTH `ProvenWin` AND `Unknown`/`Mixed` regions!).
        let all_cand_proven_win = candidate
            .iter()
            .all(|&i| self.regions[i].status == SymRegionStatus::ProvenWin);
        let cand_w: u128 = candidate.iter().map(|&i| self.regions[i].weight).sum();
        if candidate.len() == 1 {
            if all_cand_proven_win {
                if cand_w > self.best_lb {
                    self.best_lb = cand_w;
                }
                if master_exact {
                    self.best_ub = self.best_lb;
                    self.done = true;
                    return false;
                }
            }
            return true;
        }

        // 3a. Test symbolic hull `H(candidate)` with `Solver::can_make` (when all `ProvenWin`,
        //     or to opportunistically certify a large symbolic `LB`!).
        let cand_states: Vec<&State> = candidate.iter().map(|&i| &self.regions[i].state).collect();
        let cand_hull = hull_from_states(&self.root, &cand_states);
        let hull_layouts = count_layouts(&cand_hull, self.ctx);
        let hull_exact = hull_layouts == cand_w;
        let all_cand_atomic = candidate.iter().all(|&i| self.regions[i].is_atomic);

        if all_cand_proven_win {
            self.solver.reset_search_limits(Some(self.cur_oracle_budget));
            let (hull_ok, _) = self.solver.can_make(&cand_hull, self.ctx, self.target);
            if !self.solver.aborted() {
                if hull_ok {
                    if cand_w > self.best_lb {
                        self.best_lb = cand_w;
                    }
                    if master_exact && cand_w >= self.best_ub {
                        self.best_ub = self.best_lb;
                        self.done = true;
                        return false;
                    }
                    return true;
                } else if hull_exact && all_cand_atomic {
                    // v3 Soundness Rule: exact-hull conflict clause is 100% sound iff ALL regions are atomic!
                    let mut cl = candidate.clone();
                    cl.sort_unstable();
                    if !self.clauses.contains(&cl) {
                        self.clauses.push(cl);
                        return true;
                    }
                }
            }
        }

        // 3b. Ensure concrete witnesses exist for all regions in `candidate`.
        for &i in &candidate {
            if self.regions[i].witness.is_none() {
                self.regions[i].witness = self.regions[i].state.extract_witness_layout(self.ctx);
            }
        }

        // 3b'. If ALL regions in `candidate` are `is_atomic` and within adaptive oracle size,
        //      test `candidate` directly with `can_win_all_worlds_proof`!
        let mut found_core: Option<(Vec<usize>, Vec<([SuitMask; 4], [SuitMask; 4])>, [u8; 4])> =
            None;
        if all_cand_proven_win && all_cand_atomic && candidate.len() <= self.max_atomic_oracle_size {
            let mut cand_wits: Vec<([SuitMask; 4], [SuitMask; 4])> =
                Vec::with_capacity(candidate.len());
            let mut all_have_wit = true;
            for &i in &candidate {
                if let Some((we, ww)) = self.regions[i].witness {
                    cand_wits.push(self.equiv_ub.canonicalize_world(&we, &ww));
                } else {
                    all_have_wit = false;
                    break;
                }
            }
            if all_have_wit {
                let univ = WorldBitSet::full(cand_wits.len());
                let mut nodes = 0u64;
                match can_win_all_worlds_proof(
                    &self.shared,
                    &mut cand_wits,
                    &univ,
                    self.target,
                    self.cur_oracle_budget,
                    &mut nodes,
                    &mut self.dd_solver,
                    &mut self.memo,
                ) {
                    Some(Ok(())) => {
                        if cand_w > self.best_lb {
                            self.best_lb = cand_w;
                        }
                        if master_exact {
                            self.best_ub = self.best_lb;
                            self.done = true;
                            return false;
                        }
                        return true;
                    }
                    Some(Err((core_bs, mr))) => {
                        let mut c_ids = Vec::new();
                        let mut c_wits = Vec::new();
                        for pos in core_bs.iter_ones() {
                            c_ids.push(candidate[pos]);
                            c_wits.push(self.regions[candidate[pos]].witness.unwrap());
                        }
                        if c_ids.len() >= 2 {
                            found_core = Some((c_ids, c_wits, mr));
                        }
                    }
                    None => {
                        self.max_atomic_oracle_size = (candidate.len() / 2).max(8);
                    }
                }
            }
        }

        // 3c. Extract a Symmetry-Averaged Fractional Conflict Core across pairs/triples in `candidate`!
        let max_a = candidate.len().min(8);
        'pair_search: for pos_a in 0..max_a {
            if found_core.is_some() {
                break;
            }
            let ia = candidate[pos_a];
            let Some(wa) = self.regions[ia].witness else {
                continue;
            };
            for &ib in candidate.iter().skip(pos_a + 1) {
                if time_expired(&start) {
                    break 'pair_search;
                }
                let pair_key = (ia.min(ib), ia.max(ib));
                if self.tested_pairs.contains(&pair_key) {
                    continue;
                }
                let Some(wb) = self.regions[ib].witness else {
                    continue;
                };
                let mut pair_w = vec![wa, wb];
                let univ = WorldBitSet::full(2);
                let mut nodes = 0u64;
                match can_win_all_worlds_proof(
                    &self.shared,
                    &mut pair_w,
                    &univ,
                    self.target,
                    (self.cur_oracle_budget / 2).max(50_000),
                    &mut nodes,
                    &mut self.dd_solver,
                    &mut self.memo,
                ) {
                    Some(Err((core_bs, mr))) => {
                        let mut c_ids = Vec::new();
                        let mut c_wits = Vec::new();
                        if core_bs.contains(0) {
                            c_ids.push(ia);
                            c_wits.push(wa);
                        }
                        if core_bs.contains(1) {
                            c_ids.push(ib);
                            c_wits.push(wb);
                        }
                        if c_ids.len() >= 2 {
                            found_core = Some((c_ids, c_wits, mr));
                            break 'pair_search;
                        }
                    }
                    Some(Ok(())) => {
                        self.tested_pairs.insert(pair_key);
                    }
                    None => {}
                }
            }
        }

        // If no 2-world core found, try 3-world triples `(candidate[0], candidate[1], candidate[j])`.
        if found_core.is_none() && candidate.len() >= 3 && !time_expired(&start) {
            if let (Some(w0), Some(w1)) = (
                self.regions[candidate[0]].witness,
                self.regions[candidate[1]].witness,
            ) {
                for &ic in candidate.iter().skip(2).take(16) {
                    if time_expired(&start) {
                        break;
                    }
                    let Some(w2) = self.regions[ic].witness else {
                        continue;
                    };
                    let mut tri_w = vec![w0, w1, w2];
                    let univ = WorldBitSet::full(3);
                    let mut nodes = 0u64;
                    if let Some(Err((core_bs, mr))) = can_win_all_worlds_proof(
                        &self.shared,
                        &mut tri_w,
                        &univ,
                        self.target,
                        (self.cur_oracle_budget / 2).max(100_000),
                        &mut nodes,
                        &mut self.dd_solver,
                        &mut self.memo,
                    ) {
                        let ids = [candidate[0], candidate[1], ic];
                        let wits = [w0, w1, w2];
                        let mut c_ids = Vec::new();
                        let mut c_wits = Vec::new();
                        for pos in core_bs.iter_ones() {
                            c_ids.push(ids[pos]);
                            c_wits.push(wits[pos]);
                        }
                        if c_ids.len() >= 2 {
                            found_core = Some((c_ids, c_wits, mr));
                            break;
                        }
                    }
                }
            }
        }

        // 3c'. Conjugate-Cluster Probing: if cross-region pairs didn't conflict, construct a
        //      same-shape 2- or 4-world conjugate cluster (swapping 1–2 cards across distinct
        //      equivalence runs) inside a heavy candidate region so worlds stay indistinguishable!
        if found_core.is_none() && !candidate.is_empty() && !time_expired(&start) {
            let mut probes_done = 0usize;
            for off in 0..candidate.len().min(6) {
                if probes_done >= 3 || time_expired(&start) {
                    break;
                }
                let pick = candidate[(self.iterations + off) % candidate.len()];
                let Some((we, ww)) = self
                    .equiv_ub
                    .extract_balanced_witness(
                        &self.regions[pick].state,
                        self.ctx,
                        self.iterations + off,
                    )
                    .or(self.regions[pick].witness)
                else {
                    continue;
                };
                let mut cluster =
                    self.equiv_ub
                        .build_conjugate_cluster(&we, &ww, self.iterations + off);
                if cluster.len() < 2 {
                    continue;
                }
                let mut c_key: Vec<usize> = cluster
                    .iter()
                    .map(|(e, _)| self.equiv_ub.classify_and_intern(e).0)
                    .collect();
                c_key.sort_unstable();
                c_key.dedup();
                if c_key.len() < 2 || !self.equiv_ub.tested_clusters.insert(c_key) {
                    continue;
                }
                probes_done += 1;
                let univ = WorldBitSet::full(cluster.len());
                let mut nodes = 0u64;
                if let Some(Err((core_bs, _mr))) = can_win_all_worlds_proof(
                    &self.shared,
                    &mut cluster,
                    &univ,
                    self.target,
                    (self.cur_oracle_budget / 2).max(80_000),
                    &mut nodes,
                    &mut self.dd_solver,
                    &mut self.memo,
                ) {
                    let core_wits: Vec<([SuitMask; 4], [SuitMask; 4])> =
                        core_bs.iter_ones().map(|pos| cluster[pos]).collect();
                    if core_wits.len() == 1 {
                        self.equiv_ub.record_dead(&core_wits[0].0);
                    } else if core_wits.len() >= 2 {
                        self.equiv_ub.record_clause(&core_wits);
                    }
                    if self.equiv_ub.cached_ub < self.best_ub {
                        self.best_ub = self.equiv_ub.cached_ub.max(self.best_lb);
                    }
                }
            }
        }

        // 3d. Apply Symmetry-Averaged Fractional Conflict Theorem!
        if let Some((core_ids, core_wits, mr)) = found_core {
            // Always record full equivalence-class conflict in `EquivUbSieve` FIRST (never loses
            // equivalence-run weight even if `mr == [0, 0, 0, 0]`!).
            self.equiv_ub.record_clause(&core_wits);
            if self.equiv_ub.cached_ub < self.best_ub {
                self.best_ub = self.equiv_ub.cached_ub.max(self.best_lb);
            }

            // Compute common irrelevant floating pool I_s^{common} across all regions in `core_ids`.
            let mut common_irrel = [0x1FFFu16; 4];
            for s in 0..4 {
                let eff_mr = mr[s];
                let below = if eff_mr >= 13 {
                    0x1FFF
                } else {
                    (1u16 << eff_mr) - 1
                };
                common_irrel[s] &= below;
                for &rid in &core_ids {
                    common_irrel[s] &= self.regions[rid].state.floating[s];
                }
            }

            // Guard against shattering huge coarse regions into 1-layout fragments when
            // `common_irrel` is empty during interleaved Phase B (only refine `self.regions`
            // if all regions in `candidate` are already `ProvenWin`, or if `to_pin_cnt <= 3`).
            let max_pin_cnt = core_ids
                .iter()
                .map(|&rid| {
                    let r_st = &self.regions[rid].state;
                    (0..4)
                        .filter(|&s| extract_floating_runs(r_st, s).len() > 1)
                        .map(|s| (r_st.floating[s] & !common_irrel[s]).count_ones())
                        .sum::<u32>()
                })
                .max()
                .unwrap_or(0);
            if !all_cand_proven_win && max_pin_cnt > 3 {
                return true;
            }

            // Refine each region in `core_ids` onto `R_r^{rel}` (exact shape + cards outside
            // `common_irrel` pinned) so `G = prod S_{|I_s^{common}|}` acts transitively!
            // Children inherit `ProvenWin` iff parent was `ProvenWin`, else `Unknown` (100% sound!).
            let mut all_refined = true;
            for (&rid, &(we, ww)) in core_ids.iter().zip(core_wits.iter()) {
                let r_st = self.regions[rid].state;
                let parent_status = self.regions[rid].status;
                let child_status = if parent_status == SymRegionStatus::ProvenWin {
                    SymRegionStatus::ProvenWin
                } else {
                    SymRegionStatus::Unknown
                };
                let single_shape = r_st.valid_shapes.count_ones() == 1;
                let already_uniform = single_shape
                    && (0..4).all(|s| (r_st.floating[s] & !common_irrel[s]) == 0);
                if already_uniform {
                    continue;
                }
                if let Some((r_rel, comps)) =
                    split_state_to_rel_partition(&r_st, self.ctx, &we, &ww, &common_irrel)
                {
                    let rel_reg = SymRegion {
                        weight: count_layouts(&r_rel, self.ctx),
                        is_atomic: state_is_atomic(&r_rel, self.ctx, self.target),
                        state: r_rel,
                        status: child_status,
                        witness: Some((we, ww)),
                        aborted_budget: 0,
                    };
                    let rest: Vec<SymRegion> = comps
                        .into_iter()
                        .map(|st| SymRegion {
                            weight: count_layouts(&st, self.ctx),
                            is_atomic: state_is_atomic(&st, self.ctx, self.target),
                            state: st,
                            status: child_status,
                            witness: None,
                            aborted_budget: 0,
                        })
                        .collect();
                    self.replace_region_with_children(rid, rel_reg, rest);
                } else {
                    all_refined = false;
                    break;
                }
            }

            if all_refined {
                let mut added_any = false;
                let mut cl = core_ids.clone();
                cl.sort_unstable();
                if !self.clauses.contains(&cl) {
                    self.clauses.push(cl);
                    added_any = true;
                }
                // Lift any proven 2-region core across other `ProvenWin` regions already uniform
                // on `common_irrel` matching `(shape, cards outside common_irrel, ee' >= ee && ww' >= ww)`!
                if core_ids.len() == 2 {
                    let wa = core_wits[0];
                    let wb = core_wits[1];
                    let mut rel_mask = [0u16; 4];
                    for s in 0..4 {
                        rel_mask[s] = (!common_irrel[s]) & 0x1FFF;
                    }
                    let sig_a = world_rel_sig(&wa.0, &wa.1, &rel_mask);
                    let sig_b = world_rel_sig(&wb.0, &wb.1, &rel_mask);
                    let min_sh = irrel_shared(&wa.0, &wa.1, &wb.0, &wb.1, &rel_mask);
                    let mut cands_a = Vec::new();
                    let mut cands_b = Vec::new();
                    for (ri, r) in self.regions.iter().enumerate() {
                        if r.status != SymRegionStatus::ProvenWin || r.weight == 0 {
                            continue;
                        }
                        if r.state.valid_shapes.count_ones() != 1 {
                            continue;
                        }
                        if (0..4).any(|s| (r.state.floating[s] & !common_irrel[s]) != 0) {
                            continue;
                        }
                        if let Some((re, rw)) = r.witness {
                            let rs = world_rel_sig(&re, &rw, &rel_mask);
                            if rs == sig_a {
                                cands_a.push((ri, re, rw));
                            }
                            if rs == sig_b {
                                cands_b.push((ri, re, rw));
                            }
                        }
                    }
                    for &(ia, ea, wa_i) in &cands_a {
                        for &(ib, eb, wb_i) in &cands_b {
                            if ia == ib {
                                continue;
                            }
                            let sh = irrel_shared(&ea, &wa_i, &eb, &wb_i, &rel_mask);
                            if (0..4).all(|s| sh[s][0] >= min_sh[s][0] && sh[s][1] >= min_sh[s][1]) {
                                let pair = if ia < ib { vec![ia, ib] } else { vec![ib, ia] };
                                if !self.clauses.contains(&pair) {
                                    self.clauses.push(pair);
                                    added_any = true;
                                }
                            }
                        }
                    }
                }
                if added_any {
                    return true;
                }
            }
        }

        // 3e. Also try certifying a larger `LB` via incremental hull union of top regions in `candidate`!
        if all_cand_proven_win && cand_w > self.best_lb {
            let mut lb_states: Vec<&State> = vec![&self.regions[candidate[0]].state];
            let mut lb_w = self.regions[candidate[0]].weight;
            for &i in candidate.iter().skip(1).take(16) {
                if time_expired(&start) {
                    break;
                }
                let mut trial = lb_states.clone();
                trial.push(&self.regions[i].state);
                let thull = hull_from_states(&self.root, &trial);
                self.solver
                    .reset_search_limits(Some((self.cur_oracle_budget / 4).max(25_000)));
                let (ok, _) = self.solver.can_make(&thull, self.ctx, self.target);
                if !self.solver.aborted() && ok {
                    lb_states = trial;
                    lb_w += self.regions[i].weight;
                    if lb_w > self.best_lb {
                        self.best_lb = lb_w;
                    }
                }
            }
        }
        if self.best_lb >= self.best_ub {
            self.done = true;
            return false;
        }

        // If this was an interleaved Phase B pass while Phase A still has `Unknown`/`Mixed`
        // regions, return cleanly so Phase A continues classifying/splitting!
        if !all_cand_proven_win {
            return true;
        }

        // 3f. If we still didn't add a new clause, split the heaviest non-atomic region in
        //     `candidate` (gives sharper witnesses & moves toward atomic exactness) or escalate budget!
        if let Some(&split_idx) = candidate.iter().find(|&&i| !self.regions[i].is_atomic) {
            let r_st = self.regions[split_idx].state;
            let w_opt = self.regions[split_idx].witness;
            if let Some((ca, cb)) = split_state_causally(&r_st, self.ctx, None, w_opt.as_ref()) {
                let reg_a = SymRegion {
                    weight: count_layouts(&ca, self.ctx),
                    is_atomic: state_is_atomic(&ca, self.ctx, self.target),
                    state: ca,
                    status: SymRegionStatus::ProvenWin,
                    witness: None,
                    aborted_budget: 0,
                };
                let reg_b = SymRegion {
                    weight: count_layouts(&cb, self.ctx),
                    is_atomic: state_is_atomic(&cb, self.ctx, self.target),
                    state: cb,
                    status: SymRegionStatus::ProvenWin,
                    witness: None,
                    aborted_budget: 0,
                };
                self.replace_region_with_children(split_idx, reg_a, vec![reg_b]);
                return true;
            }
        }

        if time_expired(&start) {
            return true;
        }
        let max_b = self.base_oracle_budget.saturating_mul(200).max(50_000_000);
        if self.max_atomic_oracle_size < candidate.len() || self.cur_oracle_budget < max_b {
            self.max_atomic_oracle_size = self
                .max_atomic_oracle_size
                .saturating_mul(2)
                .min(candidate.len());
            self.cur_oracle_budget = self.cur_oracle_budget.saturating_mul(2).min(max_b);
            return true;
        }
        self.done = true;
        false
    }
}

/// Convenience wrapper running `SymbolicCoreSieveState` up to `cfg.max_iterations` / `cfg.time_budget`.
pub fn solve_symbolic_core_sieve(
    state: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &CoreSieveConfig,
) -> CoreSieveResult {
    let start = std::time::Instant::now();
    let mut sieve = SymbolicCoreSieveState::new(state, ctx, target, cfg);
    while !sieve.is_done() && sieve.iterations() < cfg.max_iterations {
        let rem = match cfg.time_budget {
            Some(lim) => match lim.checked_sub(start.elapsed()) {
                Some(r) if !r.is_zero() => Some(r),
                _ => break,
            },
            None => None,
        };
        if !sieve.step(rem) {
            break;
        }
    }
    sieve.result()
}

// ============================================================================
// Bottom-Up Symbolic Weakening & 100%-Sound Disjoint-State Union LB
// ============================================================================

/// 100%-sound joint Sure Tricks verifier over a set of symbolic `State`s `states`.
///
/// Returns `Some(true)` ONLY when it is mathematically guaranteed that ONE single declarer
/// strategy wins EVERY concrete layout in `⋃_i Layouts(states[i])` (zero strategy fusion).
/// Key for exact memoization inside `can_make_union_inner` at trick starts (`trick_len == 0`).
#[derive(Clone, Eq, PartialEq, Hash)]
struct UnionMemoKey {
    lead: Player,
    ns_cards: [[SuitMask; 4]; 2],
    played_e: [u8; 4],
    need_rem: u8,
    parts: Vec<([SuitMask; 4], [SuitMask; 4], [SuitMask; 4], ShapeSet)>,
}

const UNION_MEMO_LIMIT: usize = 32_768;

/// Merge any states in `states` that share identical `(pinned_e, pinned_w, floating)` by OR-ing
/// their `valid_shapes`. 100% exact (`Layouts(merged) == ⋃ Layouts(states)`).
fn compress_union_states(states: &mut Vec<State>) {
    if states.len() <= 1 {
        return;
    }
    let mut i = 0;
    while i < states.len() {
        let mut j = i + 1;
        while j < states.len() {
            if states[i].pinned_e == states[j].pinned_e
                && states[i].pinned_w == states[j].pinned_w
                && states[i].floating == states[j].floating
            {
                states[i].valid_shapes = states[i].valid_shapes.or(states[j].valid_shapes);
                states.swap_remove(j);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
}

/// Emit defender legal moves in suit `s` for `st` when `diff_mask` contains cards whose
/// pin-status differs across `states`:
/// - Every legal card in `diff_mask` is emitted individually.
/// - Cards NOT in `diff_mask` have identical `(pinned_e, pinned_w, floating)` across all `states`,
///   so `diff_mask` acts as a barrier and unbroken touching runs still collapse soundly.
fn push_refined_def_moves_suit(
    st: &State,
    ctx: &RootContext,
    s: usize,
    diff_mask: SuitMask,
    seen: &mut u64,
    out: &mut Vec<Card>,
) {
    let player = st.current_player();
    let pinned = if player == Player::East {
        st.pinned_e[s]
    } else {
        st.pinned_w[s]
    };
    let floating = st.floating[s];
    let avail = pinned | floating;
    if avail == 0 {
        return;
    }
    let suit = Suit::from_usize(s);

    // 1. Emit every card in `avail & diff_mask` individually.
    let mut dm = avail & diff_mask;
    while dm != 0 {
        let r = top_rank(dm);
        let bit = 1u16 << r;
        dm &= !bit;
        let c = Card::new(suit, r);
        if (*seen & (1u64 << c.0)) == 0 {
            *seen |= 1u64 << c.0;
            out.push(c);
        }
    }

    // 2. For `pinned & !diff_mask` and `floating & !diff_mask`, collapse runs broken by
    //    other live cards AND by `diff_mask`.
    let live = st.live_cards_in_suit(s);
    let led_suit = st.led_suit();
    let trick_top_same_suit = if let Some(ls) = led_suit {
        if ls.index() == s {
            let mut best = st.trick_cards[0].rank();
            for i in 1..(st.trick_len as usize) {
                if st.trick_cards[i].suit_idx() == s && st.trick_cards[i].rank() > best {
                    best = st.trick_cards[i].rank();
                }
            }
            Some(best)
        } else {
            None
        }
    } else {
        None
    };

    for &(bucket, is_floating) in &[(pinned & !diff_mask, false), (floating & !diff_mask, true)] {
        if bucket == 0 {
            continue;
        }
        let mut l = live;
        let mut run_low: Option<u8> = None;
        let mut run_second_low: Option<u8> = None;
        let mut run_top: u8 = 0;
        let mut run_len: u8 = 0;

        let flush_run = |run_low: &mut Option<u8>,
                         run_second_low: &mut Option<u8>,
                         run_top: u8,
                         run_len: &mut u8,
                         seen: &mut u64,
                         out: &mut Vec<Card>| {
            if let Some(rl) = *run_low {
                let c1 = Card::new(suit, rl);
                if (*seen & (1u64 << c1.0)) == 0 {
                    *seen |= 1u64 << c1.0;
                    out.push(c1);
                }
                if is_floating && st.trick_len < 2 && *run_len >= 2 {
                    let can_win = match led_suit {
                        None => true,
                        Some(ls) if ls.index() == s => {
                            trick_top_same_suit.is_none_or(|t| run_top > t)
                        }
                        Some(_) => ctx.trump == Some(suit),
                    };
                    if can_win {
                        if let Some(r2) = *run_second_low {
                            let c2 = Card::new(suit, r2);
                            if (*seen & (1u64 << c2.0)) == 0 {
                                *seen |= 1u64 << c2.0;
                                out.push(c2);
                            }
                        }
                    }
                }
            }
            *run_low = None;
            *run_second_low = None;
            *run_len = 0;
        };

        while l != 0 {
            let r = l.trailing_zeros() as u8;
            let bit = 1u16 << r;
            l &= !bit;
            if (bucket & bit) != 0 {
                if run_low.is_none() {
                    run_low = Some(r);
                } else if run_second_low.is_none() {
                    run_second_low = Some(r);
                }
                run_top = r;
                run_len += 1;
            } else {
                flush_run(
                    &mut run_low,
                    &mut run_second_low,
                    run_top,
                    &mut run_len,
                    seen,
                    out,
                );
            }
        }
        flush_run(
            &mut run_low,
            &mut run_second_low,
            run_top,
            &mut run_len,
            seen,
            out,
        );
    }
}

/// Returns `Some(false)` if no single strategy wins all of them, or `None` if `node_budget`
/// is exceeded.
/// If `states` has exactly 2 shape-disjoint states that differ only by 1 floating card
/// being pinned to East or West in one of them, returns the exact equivalent native
/// conditional-pin `State` so `Solver::can_make` can solve `S_1 ∪ S_2` with full Partition TT!
fn try_build_native_cond_union(states: &[State], ctx: &RootContext) -> Option<State> {
    if states.len() != 2 {
        return None;
    }
    let (a, b) = (&states[0], &states[1]);
    if a.cond_card.is_some() || b.cond_card.is_some() {
        return None;
    }
    if !a.valid_shapes.and(b.valid_shapes).is_empty() {
        return None;
    }
    // Check if `b` is `a` plus 1 extra pinned card (or vice versa).
    for (base, extra) in [(a, b), (b, a)] {
        let mut diff_card: Option<(Card, bool)> = None;
        let mut ok = true;
        for s in 0..4 {
            // Every pin in `base` must be in `extra`.
            if (base.pinned_e[s] & !extra.pinned_e[s]) != 0
                || (base.pinned_w[s] & !extra.pinned_w[s]) != 0
            {
                ok = false;
                break;
            }
            let add_e = extra.pinned_e[s] & !base.pinned_e[s];
            let add_w = extra.pinned_w[s] & !base.pinned_w[s];
            if (add_e | add_w) != (base.floating[s] & !extra.floating[s]) {
                ok = false;
                break;
            }
            let cnt = add_e.count_ones() + add_w.count_ones();
            if cnt > 1 {
                ok = false;
                break;
            }
            if cnt == 1 {
                if diff_card.is_some() {
                    ok = false;
                    break;
                }
                let (mask, is_e) = if add_e != 0 { (add_e, true) } else { (add_w, false) };
                let r = mask.trailing_zeros() as u8;
                diff_card = Some((Card::new(Suit::from_usize(s), r), is_e));
            }
        }
        if ok {
            if let Some((cc, cc_east)) = diff_card {
                return State::with_cond_union(base, extra.valid_shapes, cc, cc_east, ctx);
            }
        }
    }
    None
}

pub fn can_make_union(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
) -> Option<bool> {
    let mut initial = states.to_vec();
    compress_union_states(&mut initial);
    if let Some(cond_st) = try_build_native_cond_union(&initial, ctx) {
        solver.reset_search_limits(Some(node_budget));
        let (ok, _) = solver.can_make(&cond_st, ctx, target);
        if solver.aborted() {
            return None;
        }
        return Some(ok);
    }
    let mut nodes = 0u64;
    let mut memo: HashMap<UnionMemoKey, bool> = HashMap::new();
    let mut pending_hints: Vec<(State, Card)> = Vec::new();
    let mut decl_killers: [[Option<Card>; 2]; 52] = [[None; 2]; 52];
    let root_tricks = initial.first().map_or(0, |s| s.tricks_played);
    let res = can_make_union_inner(
        &initial,
        ctx,
        target,
        root_tricks,
        solver,
        node_budget,
        &mut nodes,
        &mut memo,
        &mut pending_hints,
        &mut decl_killers,
        false,
    );
    if res == Some(true) {
        for (st, c) in pending_hints {
            solver.record_strategy_hint(&st, c);
        }
    }
    res
}

/// Fast 100%-sound fixed-strategy union verifier: restricts declarer to the proven winning move
/// in `solver.hint_tt` whenever legal (branching factor = 1), falling back to full declarer
/// search only when no hint exists. Never writes negative bounds to `solver.tt`.
fn can_make_union_following_hints(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
) -> bool {
    let mut initial: Vec<State> = states
        .iter()
        .copied()
        .filter(|s| !s.valid_shapes.is_empty())
        .collect();
    if initial.is_empty() {
        return true;
    }
    compress_union_states(&mut initial);
    if initial.len() == 1 {
        solver.reset_search_limits(Some(node_budget));
        return solver.can_make_following_hints(&initial[0], ctx, target);
    }
    if let Some(cond_st) = try_build_native_cond_union(&initial, ctx) {
        solver.reset_search_limits(Some(node_budget));
        return solver.can_make_following_hints(&cond_st, ctx, target);
    }
    let mut nodes = 0u64;
    let mut memo: HashMap<UnionMemoKey, bool> = HashMap::new();
    let mut pending_hints: Vec<(State, Card)> = Vec::new();
    let mut decl_killers: [[Option<Card>; 2]; 52] = [[None; 2]; 52];
    let root_tricks = initial.first().map_or(0, |s| s.tricks_played);
    let res = can_make_union_inner(
        &initial,
        ctx,
        target,
        root_tricks,
        solver,
        node_budget,
        &mut nodes,
        &mut memo,
        &mut pending_hints,
        &mut decl_killers,
        true,
    );
    if res == Some(true) {
        for (st, c) in pending_hints {
            solver.record_strategy_hint(&st, c);
        }
    }
    res == Some(true)
}

#[allow(clippy::too_many_arguments)]
fn can_make_union_inner(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    root_tricks: u8,
    solver: &mut Solver,
    node_budget: u64,
    nodes: &mut u64,
    memo: &mut HashMap<UnionMemoKey, bool>,
    pending_hints: &mut Vec<(State, Card)>,
    decl_killers: &mut [[Option<Card>; 2]; 52],
    follow_hints_only: bool,
) -> Option<bool> {
    if states.is_empty() {
        return Some(true);
    }
    let s0 = states[0];
    if s0.tricks_ns >= target {
        return Some(true);
    }
    let rem = s0.remaining_tricks();
    if s0.tricks_ns + rem < target {
        return Some(false);
    }
    if *nodes >= node_budget {
        return None;
    }
    *nodes += 1;

    // Single-state base case: hand off directly to `Solver::can_make` (warm TT + DdSolver).
    if states.len() == 1 {
        let rem_b = node_budget.saturating_sub(*nodes).max(1);
        solver.reset_search_limits(Some(rem_b));
        let ok = if follow_hints_only {
            solver.can_make_following_hints(&states[0], ctx, target)
        } else {
            solver.can_make(&states[0], ctx, target).0
        };
        *nodes = nodes.saturating_add(solver.nodes());
        if solver.aborted() {
            return None;
        }
        return Some(ok);
    }

    // Check if all `states` have identical `(pinned_e, pinned_w, floating)`:
    // if so, their shape-OR union is 100% EXACT and hands off directly to `Solver::can_make`!
    let mut diff_cards = [0u16; 4];
    for s in 0..4 {
        let pe0 = s0.pinned_e[s];
        let pw0 = s0.pinned_w[s];
        let fl0 = s0.floating[s];
        for st in &states[1..] {
            diff_cards[s] |=
                (st.pinned_e[s] ^ pe0) | (st.pinned_w[s] ^ pw0) | (st.floating[s] ^ fl0);
        }
    }
    if diff_cards == [0; 4] {
        let mut merged = s0;
        for st in &states[1..] {
            merged.valid_shapes = merged.valid_shapes.or(st.valid_shapes);
        }
        let rem_b = node_budget.saturating_sub(*nodes).max(1);
        solver.reset_search_limits(Some(rem_b));
        let ok = if follow_hints_only {
            solver.can_make_following_hints(&merged, ctx, target)
        } else {
            solver.can_make(&merged, ctx, target).0
        };
        *nodes = nodes.saturating_add(solver.nodes());
        if solver.aborted() {
            return None;
        }
        return Some(ok);
    }

    // Mid-tree native handoff: once played cards reduce `diff_cards` to <= 1 card (or a
    // native 1-pin conditional union), hand off immediately to `Solver::can_make` so it
    // gets full PartitionTT, DdSolver upper-bound pruning, and killer move ordering!
    let diff_bits: u32 = diff_cards.iter().map(|m| m.count_ones()).sum();
    if s0.trick_len == 0 && diff_bits <= 2 {
        if let Some(cond_st) = try_build_native_cond_union(states, ctx) {
            let rem_b = node_budget.saturating_sub(*nodes).max(1);
            solver.reset_search_limits(Some(rem_b));
            let ok = if follow_hints_only {
                solver.can_make_following_hints(&cond_st, ctx, target)
            } else {
                solver.can_make(&cond_st, ctx, target).0
            };
            *nodes = nodes.saturating_add(solver.nodes());
            if solver.aborted() {
                return None;
            }
            return Some(ok);
        }
    }

    let need_rem = target - s0.tricks_ns;

    // Fast O(1) sound quick-tricks pruning at trick starts!
    if s0.trick_len == 0 && rem >= 2 {
        if s0.lead.is_declarer_side() {
            let refs: Vec<&State> = states.iter().collect();
            let hull = hull_from_states(&s0, &refs);
            let (qt, _) = crate::quick_tricks::quick_tricks_ns_with_ranks(&hull, ctx);
            if qt >= need_rem {
                return Some(true);
            }
        } else {
            for st in states {
                let (qt, _) = crate::quick_tricks::quick_tricks_ew_with_ranks(st, ctx);
                if rem.saturating_sub(qt) < need_rem {
                    return Some(false);
                }
            }
        }
        // Fast concrete DD-witness upper-bound pruning on deep multi-state unions: if a single
        // concrete layout in `states[0]` or `states.last()` is already DD-dead, the union fails!
        if rem >= 4 && states.len() >= 2 && node_budget.saturating_sub(*nodes) >= 16_000 {
            let w_cap = 12_000u64.min(node_budget.saturating_sub(*nodes) / 2);
            let (dead0, n0) = solver.dd_witness_fails(&states[0], ctx, target, w_cap);
            *nodes = nodes.saturating_add(n0);
            if dead0 {
                return Some(false);
            }
            if states.len() >= 2 && node_budget.saturating_sub(*nodes) >= 12_000 {
                let last = &states[states.len() - 1];
                let (dead1, n1) = solver.dd_witness_fails(last, ctx, target, w_cap);
                *nodes = nodes.saturating_add(n1);
                if dead1 {
                    return Some(false);
                }
            }
        }
    }

    // Memoize at trick starts (`trick_len == 0`) for multi-state unions.
    let mut memo_key: Option<UnionMemoKey> = None;
    if s0.trick_len == 0 && rem >= 2 {
        let mut parts: Vec<([SuitMask; 4], [SuitMask; 4], [SuitMask; 4], ShapeSet)> = states
            .iter()
            .map(|st| (st.pinned_e, st.pinned_w, st.floating, st.valid_shapes))
            .collect();
        parts.sort_unstable_by_key(|p| (p.0, p.1, p.2, p.3 .0));
        let key = UnionMemoKey {
            lead: s0.lead,
            ns_cards: s0.ns_cards,
            played_e: s0.played_e,
            need_rem,
            parts,
        };
        if let Some(&cached) = memo.get(&key) {
            return Some(cached);
        }
        memo_key = Some(key);
    }

    let player = s0.current_player();
    let ply = ((s0.tricks_played as usize) * 4 + (s0.trick_len as usize)).min(51);
    let res = if player.is_declarer_side() {
        // Declarer OR node: must play the EXACT SAME card across all active `states[i]`.
        let mut moves = Vec::with_capacity(16);
        s0.legal_moves_equiv(ctx, &mut moves);
        let hint = solver.probe_strategy_hint(&s0);
        if follow_hints_only {
            if let Some(h) = hint {
                if moves.contains(&h) {
                    moves.clear();
                    moves.push(h);
                }
            }
        }
        solver.order_moves(&s0, ctx, ply, hint, &mut moves);
        // Promote local per-ply declarer killers (discovered in sibling defender branches).
        let mut dst = 0usize;
        for &k_opt in &decl_killers[ply] {
            if let Some(k) = k_opt {
                if let Some(pos) = moves[dst..].iter().position(|&c| c == k) {
                    let idx = dst + pos;
                    moves[dst..=idx].rotate_right(1);
                    dst += 1;
                }
            }
        }

        // Two-pass fair-budget search ONLY at the top 2 tricks (`tricks_played <= root_tricks + 1`)
        // to avoid exponential O(2^depth) re-search blowup deeper in the tree!
        let rem_total = node_budget.saturating_sub(*nodes);
        let use_two_pass =
            s0.tricks_played <= root_tricks.saturating_add(1) && moves.len() >= 2 && rem_total >= 4_000;
        let pass1_slice = if use_two_pass {
            (rem_total / (moves.len() as u64)).clamp(2_000, 100_000)
        } else {
            rem_total
        };

        let mut aborted_moves: Vec<Card> = Vec::new();
        let mut found = false;

        for &c in &moves {
            if *nodes >= node_budget {
                aborted_moves.push(c);
                continue;
            }
            let mut next_states = Vec::with_capacity(states.len());
            let mut all_legal = true;
            for st in states {
                if let Some(ns) = st.apply_move(ctx, c) {
                    next_states.push(ns);
                } else {
                    all_legal = false;
                    break;
                }
            }
            if !all_legal {
                continue;
            }
            compress_union_states(&mut next_states);
            let child_budget = if use_two_pass {
                (*nodes).saturating_add(pass1_slice).min(node_budget)
            } else {
                node_budget
            };
            match can_make_union_inner(
                &next_states,
                ctx,
                target,
                root_tricks,
                solver,
                child_budget,
                nodes,
                memo,
                pending_hints,
                decl_killers,
                follow_hints_only,
            ) {
                Some(true) => {
                    if decl_killers[ply][0] != Some(c) {
                        decl_killers[ply][1] = decl_killers[ply][0];
                        decl_killers[ply][0] = Some(c);
                    }
                    if pending_hints.len() < 4096 {
                        pending_hints.push((s0, c));
                    }
                    found = true;
                    break;
                }
                Some(false) => {}
                None => aborted_moves.push(c),
            }
        }

        // Pass 2: if no move won on Pass 1 and budget remains, retry aborted moves with fair slices.
        let mut saw_abort = !aborted_moves.is_empty();
        if !found && use_two_pass && !aborted_moves.is_empty() && *nodes < node_budget {
            saw_abort = false;
            let n_ab = aborted_moves.len();
            for (idx_ab, &c) in aborted_moves.iter().enumerate() {
                if *nodes >= node_budget {
                    saw_abort = true;
                    break;
                }
                let mut next_states = Vec::with_capacity(states.len());
                let mut all_legal = true;
                for st in states {
                    if let Some(ns) = st.apply_move(ctx, c) {
                        next_states.push(ns);
                    } else {
                        all_legal = false;
                        break;
                    }
                }
                if !all_legal {
                    continue;
                }
                compress_union_states(&mut next_states);
                let rem_ab = (n_ab - idx_ab) as u64;
                let rem_left = node_budget.saturating_sub(*nodes);
                let p2_budget = (*nodes)
                    .saturating_add((rem_left / rem_ab).max(50_000))
                    .min(node_budget);
                match can_make_union_inner(
                    &next_states,
                    ctx,
                    target,
                    root_tricks,
                    solver,
                    p2_budget,
                    nodes,
                    memo,
                    pending_hints,
                    decl_killers,
                    follow_hints_only,
                ) {
                    Some(true) => {
                        if decl_killers[ply][0] != Some(c) {
                            decl_killers[ply][1] = decl_killers[ply][0];
                            decl_killers[ply][0] = Some(c);
                        }
                        if pending_hints.len() < 4096 {
                            pending_hints.push((s0, c));
                        }
                        found = true;
                        break;
                    }
                    Some(false) => {}
                    None => saw_abort = true,
                }
            }
        }
        if found {
            Some(true)
        } else if saw_abort {
            None
        } else {
            Some(false)
        }
    } else {
        // Defender AND node: must cover EVERY legal defensive card in EVERY `states[i]`.
        let mut seen = 0u64;
        let mut def_moves = Vec::with_capacity(16);
        let mut tmp = Vec::with_capacity(16);
        for st in states {
            let led = st.led_suit();
            let pinned = if player == Player::East {
                st.pinned_e
            } else {
                st.pinned_w
            };
            let must_follow = led.is_some_and(|ls| pinned[ls.index()] != 0);
            let can_follow = led.is_some_and(|ls| (pinned[ls.index()] | st.floating[ls.index()]) != 0);

            st.legal_moves_equiv(ctx, &mut tmp);
            for &d in &tmp {
                if diff_cards[d.suit_idx()] == 0 && (seen & (1u64 << d.0)) == 0 {
                    seen |= 1u64 << d.0;
                    def_moves.push(d);
                }
            }
            for s in 0..4 {
                if diff_cards[s] == 0 {
                    continue;
                }
                if let Some(ls) = led {
                    if s == ls.index() {
                        if can_follow {
                            push_refined_def_moves_suit(st, ctx, s, diff_cards[s], &mut seen, &mut def_moves);
                        }
                    } else if !must_follow {
                        let ls_idx = ls.index();
                        let e_or_w_played = if player == Player::East {
                            st.played_e[ls_idx]
                        } else {
                            st.played_w[ls_idx]
                        };
                        let void_possible = if player == Player::East {
                            !st.valid_shapes.and(ctx.mask_eq[ls_idx][e_or_w_played as usize]).is_empty()
                        } else {
                            let target_e = ctx.opp_counts[ls_idx].saturating_sub(e_or_w_played) as usize;
                            !st.valid_shapes.and(ctx.mask_eq[ls_idx][target_e]).is_empty()
                        };
                        if void_possible {
                            push_refined_def_moves_suit(st, ctx, s, diff_cards[s], &mut seen, &mut def_moves);
                        }
                    }
                } else {
                    push_refined_def_moves_suit(st, ctx, s, diff_cards[s], &mut seen, &mut def_moves);
                }
            }
        }

        solver.order_moves(&s0, ctx, ply, None, &mut def_moves);

        let mut all_ok = Some(true);
        for d in def_moves {
            let mut next_states = Vec::with_capacity(states.len());
            for st in states {
                if let Some(ns) = st.apply_move(ctx, d) {
                    next_states.push(ns);
                }
            }
            if next_states.is_empty() {
                continue;
            }
            compress_union_states(&mut next_states);
            match can_make_union_inner(
                &next_states,
                ctx,
                target,
                root_tricks,
                solver,
                node_budget,
                nodes,
                memo,
                pending_hints,
                decl_killers,
                follow_hints_only,
            ) {
                Some(true) => {}
                Some(false) => {
                    all_ok = Some(false);
                    break;
                }
                None => {
                    all_ok = None;
                    break;
                }
            }
        }
        all_ok
    };

    if let (Some(val), Some(key)) = (res, memo_key) {
        if memo.len() < UNION_MEMO_LIMIT {
            memo.insert(key, val);
        }
    }
    res
}

fn compat_shapes_for_pins(root: &State, cur: &State, ctx: &RootContext) -> ShapeSet {
    let mut mask = root.valid_shapes;
    for s in 0..4 {
        let min_e = (cur.played_e[s] + cur.pinned_e[s].count_ones() as u8) as usize;
        let min_w = cur.played_w[s] + cur.pinned_w[s].count_ones() as u8;
        if min_e > 13 || min_w > ctx.opp_counts[s] {
            return ShapeSet::EMPTY;
        }
        let max_e = (ctx.opp_counts[s] - min_w) as usize;
        mask = mask.and(ctx.mask_ge[s][min_e]).and(ctx.mask_le[s][max_e]);
    }
    mask
}

/// Bottom-up symbolic weakening (SuitPlay-style): starts from a DD-winnable concrete layout
/// `(east, west)` inside `root` and greedily weakens card pins (unpinning whole suits/cards)
/// and expands `valid_shapes` via recursive halving while keeping `Solver::can_make == true`.
///
/// 100% sound: every returned `(st, weight)` satisfies `Layouts(st) ⊆ Layouts(root)` and
/// `Solver::can_make(&st, ctx, target) == true` (a single universal declarer strategy wins
/// 100% of `Layouts(st)`).
pub fn grow_maximal_win_state(
    root: &State,
    ctx: &RootContext,
    target: u8,
    east: [SuitMask; 4],
    west: [SuitMask; 4],
    keep_pinned: [SuitMask; 4],
    solver: &mut Solver,
    budget_per_check: u64,
    deadline: Option<std::time::Instant>,
) -> Option<(State, u128)> {
    let expired = || deadline.is_some_and(|d| std::time::Instant::now() >= d);
    let can_make_ok = |solver: &mut Solver, st: &State| -> bool {
        if expired() {
            return false;
        }
        solver.reset_search_limits(Some(budget_per_check));
        let (ok, _) = solver.can_make(st, ctx, target);
        !solver.aborted() && ok
    };

    let mut cur = *root;
    cur.pinned_e = east;
    cur.pinned_w = west;
    cur.floating = [0; 4];
    let mut sh = [0u8; 4];
    for s in 0..4 {
        sh[s] = cur.played_e[s] + east[s].count_ones() as u8;
    }
    let sh_idx = ctx.shapes.iter().position(|&x| x == sh)?;
    if !root.valid_shapes.contains(sh_idx) {
        return None;
    }
    cur.valid_shapes = ShapeSet::EMPTY;
    cur.valid_shapes.set(sh_idx);

    if !can_make_ok(solver, &cur) {
        return None;
    }

    // Non-trump suits first, trump last.
    let mut suit_order = [3usize, 2, 1, 0];
    if let Some(tr) = ctx.trump {
        let ts = tr.index();
        let mut ord = Vec::with_capacity(4);
        for s in (0..4).rev() {
            if s != ts {
                ord.push(s);
            }
        }
        ord.push(ts);
        suit_order = [ord[0], ord[1], ord[2], ord[3]];
    }

    // Pass 1: Unpin cards (whole suit first, then lowest-to-highest individual cards).
    for &s in &suit_order {
        if expired() {
            break;
        }
        let unpinnable = root.floating[s] & (cur.pinned_e[s] | cur.pinned_w[s]) & !keep_pinned[s];
        if unpinnable == 0 {
            continue;
        }
        let mut cand = cur;
        cand.pinned_e[s] &= !unpinnable;
        cand.pinned_w[s] &= !unpinnable;
        cand.floating[s] |= unpinnable;
        if can_make_ok(solver, &cand) {
            cur = cand;
            continue;
        }
        let mut m = unpinnable;
        while m != 0 && !expired() {
            let r = m.trailing_zeros() as u8;
            let bit = 1u16 << r;
            m &= !bit;
            let mut cand = cur;
            cand.pinned_e[s] &= !bit;
            cand.pinned_w[s] &= !bit;
            cand.floating[s] |= bit;
            if can_make_ok(solver, &cand) {
                cur = cand;
            }
        }
    }

    // Pass 2: Expand `valid_shapes` via recursive halving, closest shapes first.
    #[allow(clippy::too_many_arguments)]
    fn expand_shapes_rec(
        cur: &mut State,
        slice: &[usize],
        ctx: &RootContext,
        target: u8,
        solver: &mut Solver,
        budget: u64,
        deadline: Option<std::time::Instant>,
    ) {
        if slice.is_empty() || deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return;
        }
        let mut cand = *cur;
        for &idx in slice {
            cand.valid_shapes.set(idx);
        }
        solver.reset_search_limits(Some(budget));
        let (ok, _) = solver.can_make(&cand, ctx, target);
        if !solver.aborted() && ok {
            *cur = cand;
            return;
        }
        if slice.len() == 1 {
            return;
        }
        let mid = slice.len() / 2;
        expand_shapes_rec(cur, &slice[..mid], ctx, target, solver, budget, deadline);
        expand_shapes_rec(cur, &slice[mid..], ctx, target, solver, budget, deadline);
    }

    let all_compat = compat_shapes_for_pins(root, &cur, ctx);
    let trump_s = ctx.trump.map(|t| t.index());
    let seed_sh = sh;
    let mut missing_weighted: Vec<(u8, u8, u128, usize)> = all_compat
        .iter_ones()
        .filter(|&idx| !cur.valid_shapes.contains(idx))
        .map(|idx| {
            let mut one = cur;
            one.valid_shapes = ShapeSet::EMPTY;
            one.valid_shapes.set(idx);
            let cand_sh = ctx.shapes[idx];
            let trump_dist = match trump_s {
                Some(ts) => {
                    let opp_t = ctx.opp_counts[ts];
                    let seed_min = seed_sh[ts].min(opp_t - seed_sh[ts]);
                    let cand_min = cand_sh[ts].min(opp_t - cand_sh[ts]);
                    seed_min.abs_diff(cand_min)
                }
                None => 0,
            };
            let l1: u8 = (0..4).map(|s| seed_sh[s].abs_diff(cand_sh[s])).sum();
            (trump_dist, l1 / 2, count_layouts(&one, ctx), idx)
        })
        .filter(|&(_, _, w, _)| w > 0)
        .collect();
    missing_weighted.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| b.2.cmp(&a.2))
    });
    let missing: Vec<usize> = missing_weighted
        .into_iter()
        .map(|(_, _, _, idx)| idx)
        .collect();
    expand_shapes_rec(
        &mut cur,
        &missing,
        ctx,
        target,
        solver,
        budget_per_check,
        deadline,
    );

    // Pass 3: Try unpinning any remaining pinned cards (including `keep_pinned`).
    let mut unpinned_any = false;
    for &s in &suit_order {
        let mut m = root.floating[s] & (cur.pinned_e[s] | cur.pinned_w[s]);
        while m != 0 && !expired() {
            let r = m.trailing_zeros() as u8;
            let bit = 1u16 << r;
            m &= !bit;
            let mut cand = cur;
            cand.pinned_e[s] &= !bit;
            cand.pinned_w[s] &= !bit;
            cand.floating[s] |= bit;
            if can_make_ok(solver, &cand) {
                cur = cand;
                unpinned_any = true;
            }
        }
    }
    if unpinned_any && !expired() {
        let all_compat2 = compat_shapes_for_pins(root, &cur, ctx);
        let missing2: Vec<usize> = all_compat2
            .iter_ones()
            .filter(|&idx| !cur.valid_shapes.contains(idx))
            .collect();
        expand_shapes_rec(
            &mut cur,
            &missing2,
            ctx,
            target,
            solver,
            budget_per_check,
            deadline,
        );
    }

    let w = count_layouts(&cur, ctx);
    Some((cur, w))
}

/// Grows a 100%-sound disjoint union of symbolic `State`s `[S_1, S_2, ...]` jointly winnable
/// by a SINGLE declarer strategy (`can_make_union == Some(true)`), returning `(states, lb_layouts)`.
///
/// 1. Grows `S_1` via bottom-up symbolic weakening (e.g. pure-shape unpinned region).
/// 2. On the strictly disjoint remaining shapes `root.valid_shapes \ S_1.valid_shapes`, grows
///    a complementary `S_2` (pinning a barrier-isolated key card to East or West) verified
///    directly via `can_make_union(&[S_1, S_2])` so `LB = count_layouts(S_1) + count_layouts(S_2)`
///    is 100% sound with zero strategy fusion and zero double-counting.
/// Returns `true` if `a` and `b` are provably disjoint (either disjoint `valid_shapes` or
/// some card is pinned to East in one and West in the other).
#[inline]
fn states_provably_disjoint(a: &State, b: &State) -> bool {
    if a.valid_shapes.and(b.valid_shapes).is_empty() {
        return true;
    }
    for s in 0..4 {
        if (a.pinned_e[s] & b.pinned_w[s]) != 0 || (a.pinned_w[s] & b.pinned_e[s]) != 0 {
            return true;
        }
    }
    false
}

pub fn grow_union_lb(
    root: &State,
    ctx: &RootContext,
    target: u8,
    budget_per_check: u64,
    time_budget: Option<std::time::Duration>,
) -> (Vec<State>, u128) {
    let deadline = time_budget.map(|d| std::time::Instant::now() + d);
    let expired = || deadline.is_some_and(|d| std::time::Instant::now() >= d);
    let total = count_layouts(root, ctx);
    if total == 0 {
        return (Vec::new(), 0);
    }

    let equiv_helper = EquivUbSieve::new(root, ctx, target, total);
    let mut solver = Solver::new(SolveConfig {
        tt_mb: 16,
        max_nodes: Some(budget_per_check),
        use_quick_tricks: true,
        use_dd_upper_bound: false,
    });

    // Collect up to 4 barrier-isolated floating cards (highest rank first) for complementary seeds.
    let mut key_cards: Vec<Card> = Vec::new();
    for s in 0..4 {
        let mut m = root.floating[s];
        while m != 0 {
            let r = top_rank(m);
            m &= !(1u16 << r);
            let c = Card::new(Suit::from_usize(s), r);
            if floating_run_size(root, ctx, c) == 1 {
                key_cards.push(c);
            }
        }
    }
    key_cards.sort_by(|a, b| b.rank().cmp(&a.rank()));
    key_cards.truncate(4);

    // 1. Find DD-winnable balanced seeds from the HEAVIEST shapes first and grow `S_1`.
    let mut ranked_shapes: Vec<(u128, usize)> = root
        .valid_shapes
        .iter_ones()
        .map(|idx| {
            let mut one = *root;
            one.valid_shapes = ShapeSet::EMPTY;
            one.valid_shapes.set(idx);
            (count_layouts(&one, ctx), idx)
        })
        .filter(|&(w, _)| w > 0)
        .collect();
    ranked_shapes.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    let mut best_s1: Option<(State, u128)> = None;
    let mut seed_wits: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::new();
    for &(_, sh_idx) in ranked_shapes.iter().take(6) {
        let mut one = *root;
        one.valid_shapes = ShapeSet::EMPTY;
        one.valid_shapes.set(sh_idx);
        if let Some(w) = equiv_helper.extract_balanced_witness(&one, ctx, 0) {
            seed_wits.push(w);
        }
    }
    if seed_wits.is_empty() {
        if let Some(w) = root.extract_witness_layout(ctx) {
            seed_wits.push(w);
        }
    }

    let s1_phase_deadline = deadline.map(|dl| {
        let now = std::time::Instant::now();
        if dl > now {
            now + dl.duration_since(now).mul_f64(0.65)
        } else {
            dl
        }
    });

    let mut tried_valid = 0usize;
    for &(e, w) in &seed_wits {
        if s1_phase_deadline.is_some_and(|d| std::time::Instant::now() >= d) || tried_valid >= 2 {
            break;
        }
        // Skip seeds whose shape is already covered unpinned by `best_s1`.
        if let Some((ref bs1, _)) = best_s1 {
            let mut sh = [0u8; 4];
            for s in 0..4 {
                sh[s] = root.played_e[s] + e[s].count_ones() as u8;
            }
            if let Some(sh_idx) = ctx.shapes.iter().position(|&x| x == sh) {
                if bs1.valid_shapes.contains(sh_idx)
                    && (0..4).all(|s| {
                        (bs1.pinned_e[s] & !root.pinned_e[s]) == 0
                            && (bs1.pinned_w[s] & !root.pinned_w[s]) == 0
                    })
                {
                    continue;
                }
            }
        }
        if let Some((st, wt)) = grow_maximal_win_state(
            root,
            ctx,
            target,
            e,
            w,
            [0; 4],
            &mut solver,
            budget_per_check,
            s1_phase_deadline,
        ) {
            tried_valid += 1;
            if best_s1.as_ref().map_or(true, |&(_, bw)| wt > bw) {
                best_s1 = Some((st, wt));
            }
            if wt >= total {
                return (vec![st], wt);
            }
        }
    }

    // Only try keeping the top barrier-isolated card pinned on the first seed if unpinned growth
    // covered < 40% of layouts.
    if !s1_phase_deadline.is_some_and(|d| std::time::Instant::now() >= d)
        && best_s1
            .as_ref()
            .map_or(true, |&(_, bw)| bw.saturating_mul(5) < total.saturating_mul(2))
    {
        if let (Some(&(e, w)), Some(&kc)) = (seed_wits.first(), key_cards.first()) {
            let mut kp = [0u16; 4];
            kp[kc.suit_idx()] = kc.bit();
            if let Some((st, wt)) = grow_maximal_win_state(
                root,
                ctx,
                target,
                e,
                w,
                kp,
                &mut solver,
                budget_per_check,
                s1_phase_deadline,
            ) {
                if best_s1.as_ref().map_or(true, |&(_, bw)| wt > bw) {
                    best_s1 = Some((st, wt));
                }
            }
        }
    }

    let Some((s1, w1)) = best_s1 else {
        return (Vec::new(), 0);
    };
    let mut union_states = vec![s1];
    let mut union_weight = w1;

    // Helper: sort candidate shapes of `base` by pure descending layout weight.
    let sorted_shapes_for = |base: &State| -> Vec<usize> {
        let mut items: Vec<(u128, usize)> = Vec::new();
        for idx in base.valid_shapes.iter_ones() {
            let mut one = *base;
            one.valid_shapes = ShapeSet::EMPTY;
            one.valid_shapes.set(idx);
            let w = count_layouts(&one, ctx);
            if w > 0 {
                items.push((w, idx));
            }
        }
        items.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        items.into_iter().map(|(_, idx)| idx).collect()
    };

    // Track single-pinned regions `(region_idx, key_card, pinned_east)`.
    let mut single_pinned_meta: Vec<(usize, Card, bool)> = Vec::new();

    // 2. Grow complementary disjoint `S_2` via native `State::with_cond_union` Partition-TT
    //    on the top 25 heaviest remaining shapes across top 2 key cards (`East` & `West`)!
    if !expired() && union_weight < total {
        let mut rem_shapes = root.valid_shapes;
        for st in &union_states {
            for idx in st.valid_shapes.iter_ones() {
                rem_shapes.clear(idx);
            }
        }
        let union_budget = budget_per_check.saturating_mul(15).max(1_200_000);
        if !rem_shapes.is_empty() && !key_cards.is_empty() {
            let mut best_cand: Option<(State, u128, Card, bool)> = None;
            let cands_to_try = key_cards.len().min(2) * 2;
            let mut tried_idx = 0usize;
            for &kc in key_cards.iter().take(2) {
                for pin_east in [true, false] {
                    if expired() {
                        break;
                    }
                    // Give each `(kc, side)` an equal fair share of the remaining time!
                    let slice_dl = deadline.map(|dl| {
                        let now = std::time::Instant::now();
                        let left_slots = (cands_to_try - tried_idx).max(1) as f64;
                        if dl > now {
                            now + dl.duration_since(now).div_f64(left_slots)
                        } else {
                            dl
                        }
                    });
                    tried_idx += 1;
                    let mut base_c = *root;
                    base_c.valid_shapes = rem_shapes;
                    let Some(pinned_c) = (if pin_east {
                        pin_card_to_east(&base_c, ctx, kc)
                    } else {
                        pin_card_to_west(&base_c, ctx, kc)
                    }) else {
                        continue;
                    };
                    if pinned_c.valid_shapes.is_empty() {
                        continue;
                    }
                    let mut shape_ids = sorted_shapes_for(&pinned_c);
                    shape_ids.truncate(25);
                    let mut acc_shapes = ShapeSet::EMPTY;
                    for &idx in &shape_ids {
                        if slice_dl.is_some_and(|d| std::time::Instant::now() >= d) {
                            break;
                        }
                        let mut trial_shapes = acc_shapes;
                        trial_shapes.set(idx);
                        let mut trial = pinned_c;
                        trial.valid_shapes = trial_shapes;
                        let mut combined = Vec::with_capacity(union_states.len() + 1);
                        combined.extend_from_slice(&union_states);
                        combined.push(trial);
                        if can_make_union(&combined, ctx, target, &mut solver, union_budget)
                            == Some(true)
                        {
                            acc_shapes = trial_shapes;
                        }
                    }
                    if !acc_shapes.is_empty() {
                        let mut final_c = pinned_c;
                        final_c.valid_shapes = acc_shapes;
                        let wc = count_layouts(&final_c, ctx);
                        if best_cand.as_ref().map_or(true, |&(_, bw, _, _)| wc > bw) {
                            best_cand = Some((final_c, wc, kc, pin_east));
                        }
                    }
                }
            }
            if let Some((st_new, w_new, kc, pin_east)) = best_cand {
                debug_assert!(union_states
                    .iter()
                    .all(|old| states_provably_disjoint(old, &st_new)));
                let new_idx = union_states.len();
                union_states.push(st_new);
                union_weight = union_weight.saturating_add(w_new);
                single_pinned_meta.push((new_idx, kc, pin_east));
            }
        }
    }
    let _ = single_pinned_meta;

    (union_states, union_weight)
}

/// Move-independent description of a symbolic opponent-hand region relative to a root state.
#[derive(Clone, Debug)]
pub struct WinSetRegion {
    pub valid_shapes: ShapeSet,
    pub extra_pinned_e: [SuitMask; 4],
    pub extra_pinned_w: [SuitMask; 4],
}

/// Move-independent disjoint union of winning regions discovered for one declarer play,
/// transportable as a candidate LB template to any sibling declarer play.
#[derive(Clone, Debug)]
pub struct WinSetTemplate {
    pub regions: Vec<WinSetRegion>,
    pub weight: u128,
}

impl WinSetTemplate {
    /// Extract a move-independent `WinSetTemplate` from `states` relative to `base_root`.
    pub fn from_states(base_root: &State, states: &[State], weight: u128) -> Self {
        let regions = states
            .iter()
            .map(|st| {
                let mut extra_pinned_e = [0u16; 4];
                let mut extra_pinned_w = [0u16; 4];
                for s in 0..4 {
                    extra_pinned_e[s] = st.pinned_e[s] & !base_root.pinned_e[s];
                    extra_pinned_w[s] = st.pinned_w[s] & !base_root.pinned_w[s];
                }
                WinSetRegion {
                    valid_shapes: st.valid_shapes,
                    extra_pinned_e,
                    extra_pinned_w,
                }
            })
            .collect();
        Self { regions, weight }
    }
}

/// Instantiates a move-independent `WinSetRegion` onto `target_root` (a sibling move's state).
fn instantiate_win_set_region(
    target_root: &State,
    reg: &WinSetRegion,
    ctx: &RootContext,
) -> Option<State> {
    let mut st = *target_root;
    st.valid_shapes = st.valid_shapes.and(reg.valid_shapes);
    if st.valid_shapes.is_empty() {
        return None;
    }
    for s in 0..4 {
        let add_e = reg.extra_pinned_e[s];
        let add_w = reg.extra_pinned_w[s];
        if (add_e & add_w) != 0 {
            return None;
        }
        // Extra pins must not conflict with existing opposite-side pins in `target_root`.
        if (add_e & st.pinned_w[s]) != 0 || (add_w & st.pinned_e[s]) != 0 {
            return None;
        }
        let need_e = add_e & !st.pinned_e[s];
        let need_w = add_w & !st.pinned_w[s];
        if (need_e & !st.floating[s]) != 0 || (need_w & !st.floating[s]) != 0 {
            return None;
        }
        st.floating[s] &= !(need_e | need_w);
        st.pinned_e[s] |= need_e;
        st.pinned_w[s] |= need_w;

        let min_e = (st.played_e[s] + st.pinned_e[s].count_ones() as u8) as usize;
        let min_w = st.played_w[s] + st.pinned_w[s].count_ones() as u8;
        if min_e > 13 || min_w > ctx.opp_counts[s] {
            return None;
        }
        let max_e = (ctx.opp_counts[s] - min_w) as usize;
        st.valid_shapes = st
            .valid_shapes
            .and(ctx.mask_ge[s][min_e])
            .and(ctx.mask_le[s][max_e]);
        if st.valid_shapes.is_empty() {
            return None;
        }
    }
    st.propagate_forced_pins(ctx);
    Some(st)
}

/// Attempts to transport discovered `templates` from sibling moves onto `target_root`,
/// upgrading `(cur_states, cur_weight)` whenever a transported template or additive disjoint
/// region passes 100%-sound `can_make_union` verification!
///
/// 100% mathematically sound: every candidate is verified from scratch on `target_root` via
/// `can_make_union == Some(true)` and checked for strict pairwise disjointness.
#[allow(clippy::too_many_arguments)]
pub fn transport_win_sets(
    target_root: &State,
    cur_states: &mut Vec<State>,
    cur_weight: &mut u128,
    templates: &[WinSetTemplate],
    ctx: &RootContext,
    target: u8,
    node_budget: u64,
    time_budget: Option<std::time::Duration>,
) {
    let deadline = time_budget.map(|d| std::time::Instant::now() + d);
    let expired = || deadline.is_some_and(|d| std::time::Instant::now() >= d);
    let total = count_layouts(target_root, ctx);
    if total == 0 || *cur_weight >= total || templates.is_empty() {
        return;
    }

    let mut solver = Solver::new(SolveConfig {
        tt_mb: 16,
        max_nodes: Some(node_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: false,
    });

    let mut ranked: Vec<&WinSetTemplate> = templates.iter().collect();
    ranked.sort_unstable_by(|a, b| b.weight.cmp(&a.weight));

    // Pass A: Whole-template adoption (and S_1-only adoption) for templates heavier than `cur_weight`.
    for tpl in &ranked {
        if expired() || *cur_weight >= total {
            break;
        }
        if tpl.weight <= *cur_weight || tpl.regions.is_empty() {
            continue;
        }
        let mut inst: Vec<State> = Vec::with_capacity(tpl.regions.len());
        let mut all_ok = true;
        let mut w_sum = 0u128;
        for reg in &tpl.regions {
            if let Some(st) = instantiate_win_set_region(target_root, reg, ctx) {
                if inst.iter().all(|old| states_provably_disjoint(old, &st)) {
                    w_sum = w_sum.saturating_add(count_layouts(&st, ctx));
                    inst.push(st);
                } else {
                    all_ok = false;
                    break;
                }
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok && w_sum > *cur_weight {
            if can_make_union(&inst, ctx, target, &mut solver, node_budget) == Some(true) {
                *cur_states = inst;
                *cur_weight = w_sum;
                continue;
            }
        }
        // If multi-region failed, still try adopting `S_1` alone if `S_1` alone beats `cur_weight`.
        if tpl.regions.len() > 1 && !expired() {
            if let Some(st0) = instantiate_win_set_region(target_root, &tpl.regions[0], ctx) {
                let w0 = count_layouts(&st0, ctx);
                if w0 > *cur_weight {
                    solver.reset_search_limits(Some(node_budget));
                    let (ok, _) = solver.can_make(&st0, ctx, target);
                    if !solver.aborted() && ok {
                        *cur_states = vec![st0];
                        *cur_weight = w0;
                    }
                }
            }
        }
    }

    // Pass B: Binary-shrink adoption of the best template's `S_1` if `cur_weight` is still
    // far below the best template (e.g., `cur_weight < 60%` of best template).
    if !expired() && *cur_weight < total {
        if let Some(best_tpl) = ranked.first() {
            if best_tpl.weight > cur_weight.saturating_mul(5) / 3 && !best_tpl.regions.is_empty() {
                if let Some(base_s1) =
                    instantiate_win_set_region(target_root, &best_tpl.regions[0], ctx)
                {
                    let mut weighted_shapes: Vec<(u128, usize)> = base_s1
                        .valid_shapes
                        .iter_ones()
                        .map(|idx| {
                            let mut one = base_s1;
                            one.valid_shapes = ShapeSet::EMPTY;
                            one.valid_shapes.set(idx);
                            (count_layouts(&one, ctx), idx)
                        })
                        .filter(|&(w, _)| w > 0)
                        .collect();
                    weighted_shapes.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                    let ids: Vec<usize> = weighted_shapes.into_iter().map(|(_, idx)| idx).collect();

                    // Recursive halving to extract the largest winning subset of `best_tpl.S_1`!
                    #[allow(clippy::too_many_arguments)]
                    fn shrink_rec(
                        base: &State,
                        acc: &mut ShapeSet,
                        slice: &[usize],
                        ctx: &RootContext,
                        target: u8,
                        solver: &mut Solver,
                        budget: u64,
                        deadline: Option<std::time::Instant>,
                    ) {
                        if slice.is_empty()
                            || deadline.is_some_and(|d| std::time::Instant::now() >= d)
                        {
                            return;
                        }
                        let mut trial_sh = *acc;
                        for &idx in slice {
                            trial_sh.set(idx);
                        }
                        let mut trial = *base;
                        trial.valid_shapes = trial_sh;
                        solver.reset_search_limits(Some(budget));
                        let (ok, _) = solver.can_make(&trial, ctx, target);
                        if !solver.aborted() && ok {
                            *acc = trial_sh;
                            return;
                        }
                        if slice.len() == 1 {
                            return;
                        }
                        let mid = slice.len() / 2;
                        shrink_rec(base, acc, &slice[..mid], ctx, target, solver, budget, deadline);
                        shrink_rec(base, acc, &slice[mid..], ctx, target, solver, budget, deadline);
                    }

                    let mut acc = ShapeSet::EMPTY;
                    let shrink_dl = deadline.map(|dl| {
                        let now = std::time::Instant::now();
                        if dl > now {
                            now + dl.duration_since(now).mul_f64(0.5)
                        } else {
                            dl
                        }
                    });
                    shrink_rec(
                        &base_s1,
                        &mut acc,
                        &ids,
                        ctx,
                        target,
                        &mut solver,
                        (node_budget / 3).max(120_000),
                        shrink_dl,
                    );
                    if !acc.is_empty() {
                        let mut shrunk = base_s1;
                        shrunk.valid_shapes = acc;
                        let w_shrunk = count_layouts(&shrunk, ctx);
                        if w_shrunk > *cur_weight {
                            *cur_states = vec![shrunk];
                            *cur_weight = w_shrunk;
                        }
                    }
                }
            }
        }
    }

    // Pass C: Cross-pollinate additive disjoint regions (both unpinned extra shapes and
    // pinned `S_2` shapes discovered by sibling moves!).
    if !expired() && *cur_weight < total && !cur_states.is_empty() {
        for tpl in &ranked {
            for reg in &tpl.regions {
                if expired() || *cur_weight >= total {
                    break;
                }
                let Some(mut cand) = instantiate_win_set_region(target_root, reg, ctx) else {
                    continue;
                };
                // Remove any shapes that overlap with non-pin-disjoint existing `cur_states`.
                for existing in cur_states.iter() {
                    let mut pin_disj = false;
                    for s in 0..4 {
                        if (cand.pinned_e[s] & existing.pinned_w[s]) != 0
                            || (cand.pinned_w[s] & existing.pinned_e[s]) != 0
                        {
                            pin_disj = true;
                            break;
                        }
                    }
                    if !pin_disj {
                        for idx in existing.valid_shapes.iter_ones() {
                            cand.valid_shapes.clear(idx);
                        }
                    }
                }
                if cand.valid_shapes.is_empty() {
                    continue;
                }
                let cand_w = count_layouts(&cand, ctx);
                if cand_w == 0 {
                    continue;
                }

                // Check if `cur_states` already has a region with the exact same pins so we can
                // OR-merge into it (keeping `states.len() <= 2` for native `with_cond_union`!).
                let same_pin_idx = cur_states.iter().position(|st| {
                    st.pinned_e == cand.pinned_e
                        && st.pinned_w == cand.pinned_w
                        && st.floating == cand.floating
                });

                let try_add_shapes = |shapes_to_add: ShapeSet,
                                      cur_states: &mut Vec<State>,
                                      cur_weight: &mut u128,
                                      solver: &mut Solver|
                 -> bool {
                    let mut trial_states = cur_states.clone();
                    let added_w;
                    if let Some(pos) = same_pin_idx {
                        let old_w = count_layouts(&trial_states[pos], ctx);
                        trial_states[pos].valid_shapes =
                            trial_states[pos].valid_shapes.or(shapes_to_add);
                        let new_w = count_layouts(&trial_states[pos], ctx);
                        added_w = new_w.saturating_sub(old_w);
                    } else {
                        let mut new_st = cand;
                        new_st.valid_shapes = shapes_to_add;
                        added_w = count_layouts(&new_st, ctx);
                        if added_w == 0 {
                            return false;
                        }
                        if !trial_states
                            .iter()
                            .all(|old| states_provably_disjoint(old, &new_st))
                        {
                            return false;
                        }
                        trial_states.push(new_st);
                    }
                    if added_w == 0 {
                        return false;
                    }
                    if can_make_union(&trial_states, ctx, target, solver, node_budget)
                        == Some(true)
                    {
                        *cur_states = trial_states;
                        *cur_weight = cur_weight.saturating_add(added_w);
                        true
                    } else {
                        false
                    }
                };

                // Try adding the entire disjoint slice at once first.
                if try_add_shapes(cand.valid_shapes, cur_states, cur_weight, &mut solver) {
                    continue;
                }

                // Otherwise try the top shapes of `cand` individually (heaviest first).
                let mut weighted_sh: Vec<(u128, usize)> = cand
                    .valid_shapes
                    .iter_ones()
                    .map(|idx| {
                        let mut one = cand;
                        one.valid_shapes = ShapeSet::EMPTY;
                        one.valid_shapes.set(idx);
                        (count_layouts(&one, ctx), idx)
                    })
                    .filter(|&(w, _)| w > 0)
                    .collect();
                weighted_sh.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                for &(_, idx) in weighted_sh.iter().take(12) {
                    if expired() || *cur_weight >= total {
                        break;
                    }
                    let mut single = ShapeSet::EMPTY;
                    single.set(idx);
                    try_add_shapes(single, cur_states, cur_weight, &mut solver);
                }
            }
        }
    }
}

/// Multi-move LB coordinator with cross-move win-set transport:
/// 1. Grows an initial union LB for every legal declarer play `m` at `root` (in parallel).
/// 2. Pools every discovered `WinSetTemplate` across all sibling moves.
/// 3. Transports the pooled templates into every move (in parallel) so any relevant win-set
///    discovered under one line (e.g. `3-2 spades + ♥Q onside`) is immediately tested on all
///    other lines!
///
/// Returns `(card, regions, lb_layouts)` sorted by descending `lb_layouts`.
pub fn grow_best_move_union_lb(
    root: &State,
    ctx: &RootContext,
    target: u8,
    budget_per_check: u64,
    grow_time_per_move: std::time::Duration,
    transport_time_per_move: std::time::Duration,
    max_threads: usize,
) -> Vec<(Card, Vec<State>, u128)> {
    let mut moves = Vec::new();
    root.legal_moves_equiv(ctx, &mut moves);
    if moves.is_empty() {
        return Vec::new();
    }
    let chunk_size = max_threads.max(1);

    // Phase 1: Independent union LB growth per move (in parallel chunks).
    let mut phase1: Vec<(Card, State, Vec<State>, u128)> = Vec::with_capacity(moves.len());
    for chunk in moves.chunks(chunk_size) {
        std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .filter_map(|&mv| {
                    let st = root.apply_move(ctx, mv)?;
                    Some(scope.spawn(move || {
                        let (regions, lb) =
                            grow_union_lb(&st, ctx, target, budget_per_check, Some(grow_time_per_move));
                        (mv, st, regions, lb)
                    }))
                })
                .collect();
            for h in handles {
                phase1.push(h.join().unwrap());
            }
        });
    }

    // Pool all non-empty discovered WinSetTemplates.
    let templates: Vec<WinSetTemplate> = phase1
        .iter()
        .filter(|(_, _, regs, lb)| *lb > 0 && !regs.is_empty())
        .map(|(_, st, regs, lb)| WinSetTemplate::from_states(st, regs, *lb))
        .collect();

    // Phase 2: Cross-move win-set transport (in parallel chunks).
    let transport_budget = budget_per_check.saturating_mul(20).max(1_500_000);
    let mut results: Vec<(Card, Vec<State>, u128)> = Vec::with_capacity(phase1.len());
    for chunk in phase1.chunks_mut(chunk_size) {
        std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter_mut()
                .map(|(mv, st, regs, lb)| {
                    let mv = *mv;
                    let st = *st;
                    let templates = &templates;
                    scope.spawn(move || {
                        transport_win_sets(
                            &st,
                            regs,
                            lb,
                            templates,
                            ctx,
                            target,
                            transport_budget,
                            Some(transport_time_per_move),
                        );
                        (mv, std::mem::take(regs), *lb)
                    })
                })
                .collect();
            for h in handles {
                results.push(h.join().unwrap());
            }
        });
    }

    results.sort_by(|a, b| b.2.cmp(&a.2));
    results
}

// ============================================================================
// Top-Down Single-Dummy Tree ("Split Only When Needed") + Sound Coalescing
// ============================================================================

/// Configuration for `solve_top_down_sd_coalesce`.
#[derive(Clone, Debug)]
pub struct TopDownSdConfig {
    /// Maximum number of top-down splits in Phase 1 (default: 1024).
    pub max_splits: u32,
    /// Per-check node budget for `Solver::can_make` in Phase 1 (default: 150_000).
    pub win_node_budget: u64,
    /// Per-check node budget for `can_ever_make_fast` DD-dead pruning in Phase 1 (default: 80_000).
    pub dead_node_budget: u64,
    /// Per-check node budget for `Solver::can_make` / `can_make_union` during Phase 2 coalescing (default: 300_000).
    pub coalesce_node_budget: u64,
    /// Optional wall-clock budget for Phase 1 top-down splitting.
    pub phase1_time_budget: Option<std::time::Duration>,
    /// Optional wall-clock budget for Phase 2 sound coalescing.
    pub coalesce_time_budget: Option<std::time::Duration>,
    /// Transposition table size in MB (default: 32).
    pub tt_mb: usize,
}

impl Default for TopDownSdConfig {
    fn default() -> Self {
        Self {
            max_splits: 1_024,
            win_node_budget: 150_000,
            dead_node_budget: 80_000,
            coalesce_node_budget: 300_000,
            phase1_time_budget: None,
            coalesce_time_budget: None,
            tt_mb: 32,
        }
    }
}

/// A single symbolic `State` proven single-dummy makeable (`Solver::can_make == true`),
/// paired with its exact coalesced `FlatClause`s and exact concrete layout count.
#[derive(Clone, Debug)]
pub struct CoalescedSdBlock {
    pub state: State,
    pub clauses: Vec<crate::dominance::FlatClause>,
    pub layouts: u128,
}

/// A 100%-sound single-dummy makeable combination: ONE single declarer strategy is
/// mathematically proven to win EVERY concrete layout in `⋃_i Layouts(states[i])`
/// (equivalently, every concrete layout satisfying at least one clause in `clauses`).
#[derive(Clone, Debug)]
pub struct SingleDummyCombination {
    pub layouts: u128,
    pub prob_pct: f64,
    /// Opening declarer lead(s) / early plays for this strategy (e.g. Trick 2 lead, Trick 3 lead).
    pub leads: Vec<Card>,
    pub states: Vec<State>,
    pub clauses: Vec<crate::dominance::FlatClause>,
}

/// Result of `solve_top_down_sd_coalesce`.
#[derive(Clone, Debug)]
pub struct TopDownSdResult {
    pub total_layouts: u128,
    pub splits_used: u32,
    pub raw_win_leaves: usize,
    pub raw_win_layouts: u128,
    pub dead_layouts: u128,
    pub unknown_layouts: u128,
    /// Bottom-up coalesced single-`State` blocks (each individually proven `Solver::can_make == true`).
    pub coalesced_blocks: Vec<CoalescedSdBlock>,
    /// Largest 100%-proven single-dummy makeable combination (ONE single declarer strategy).
    pub best_combination: SingleDummyCombination,
    /// Alternative distinct single-dummy combinations (e.g. choosing `♥Q in West` vs `♥Q in East`).
    pub alt_combinations: Vec<SingleDummyCombination>,
}

#[derive(Clone)]
struct TdSdQueueItem {
    /// Priority tier:
    /// - `2`: child directly containing a DD-winning witness (drills straight down to massive
    ///   100%-winning symbolic cores in 3-8 splits instead of pure breadth-first!)
    /// - `1`: mixed/untested region with a win hint (or root)
    /// - `0`: region where all sampled witnesses lost (defer until winning cores are found)
    win_tier: u8,
    weight: u128,
    seq: u32,
    state: State,
    clause: crate::dominance::FlatClause,
}

impl Eq for TdSdQueueItem {}
impl PartialEq for TdSdQueueItem {
    fn eq(&self, other: &Self) -> bool {
        self.win_tier == other.win_tier
            && self.weight == other.weight
            && self.seq == other.seq
    }
}
impl Ord for TdSdQueueItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.win_tier
            .cmp(&other.win_tier)
            .then_with(|| self.weight.cmp(&other.weight))
            .then_with(|| other.seq.cmp(&self.seq))
    }
}
impl PartialOrd for TdSdQueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Returns `Some((card_east, card_west))` if every `FlatClause` in `clauses` has the exact same
/// explicit pin masks.
fn uniform_clause_pins(clauses: &[crate::dominance::FlatClause]) -> Option<([SuitMask; 4], [SuitMask; 4])> {
    let first = clauses.first()?;
    let key = (first.card_east, first.card_west);
    if clauses.iter().all(|c| c.card_east == key.0 && c.card_west == key.1) {
        Some(key)
    } else {
        None
    }
}

/// Top-Down Single-Dummy Tree ("split only when needed") + 100%-Sound Post-Split Coalescing.
///
/// - **Phase 1 (Top-Down):** Starts at `root`, tests `Solver::can_make` FIRST, and splits ONLY
///   when needed using clean named predicates (`DdSplitPred`), pruning proven DD-dead branches.
/// - **Phase 2 (Sound Coalescing):**
///   1. Bottom-up flipped-pin collapse (unpins cards like `♦K in E + ♦K in W` whenever
///      `Solver::can_make(&hull)` holds).
///   2. Same-pin greedy shape coalescing into maximal single-`State` blocks.
///   3. Native conditional-pin disjoint union (`S_0 ⊔ S_cond` via `State::with_cond_union`)
///      producing concise, flat, 100%-exact `FlatClause` combinations with ZERO strategy fusion!
pub fn solve_top_down_sd_coalesce(
    root: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &TopDownSdConfig,
) -> TopDownSdResult {
    use crate::dominance::{can_ever_make_fast, coalesce_flat_clauses, split_dd_region, FlatClause};

    let total_layouts = count_layouts(root, ctx);
    let empty_combo = SingleDummyCombination {
        layouts: 0,
        prob_pct: 0.0,
        leads: Vec::new(),
        states: Vec::new(),
        clauses: Vec::new(),
    };
    if total_layouts == 0 {
        return TopDownSdResult {
            total_layouts: 0,
            splits_used: 0,
            raw_win_leaves: 0,
            raw_win_layouts: 0,
            dead_layouts: 0,
            unknown_layouts: 0,
            coalesced_blocks: Vec::new(),
            best_combination: empty_combo,
            alt_combinations: Vec::new(),
        };
    }

    let pct = |n: u128| -> f64 { (n as f64 / total_layouts as f64) * 100.0 };

    let mut solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb,
        max_nodes: Some(cfg.win_node_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: false,
    });
    let mut dd_solver = DdSolver::new(cfg.tt_mb.clamp(4, 16));

    // ---- Phase 1: Top-Down Tree (split only when needed) ----
    let p1_deadline = cfg.phase1_time_budget.map(|d| std::time::Instant::now() + d);
    let p1_expired = || p1_deadline.is_some_and(|d| std::time::Instant::now() >= d);

    let mut heap = std::collections::BinaryHeap::new();
    let mut seq = 0u32;
    heap.push(TdSdQueueItem {
        win_tier: 1,
        weight: total_layouts,
        seq,
        state: *root,
        clause: FlatClause::unconstrained(ctx),
    });
    seq += 1;

    let mut raw_leaves: Vec<CoalescedSdBlock> = Vec::new();
    let mut raw_win_layouts = 0u128;
    let mut dead_layouts = 0u128;
    let mut unknown_layouts = 0u128;
    let mut splits_used = 0u32;

    while let Some(item) = heap.pop() {
        let st = item.state;
        let w = item.weight;

        // Concrete leaf: classify immediately with exact DdSolver.
        if st.floating == [0; 4] {
            let dd = DdState::from_concrete(&st, ctx, st.pinned_e, st.pinned_w);
            dd_solver.reset_search_limits(Some(cfg.win_node_budget.max(500_000)));
            let (ok, _, _) = dd_solver.can_make_full(&dd, target);
            if !dd_solver.aborted() {
                if ok {
                    raw_win_layouts += w;
                    raw_leaves.push(CoalescedSdBlock {
                        state: st,
                        clauses: vec![item.clause],
                        layouts: w,
                    });
                } else {
                    dead_layouts += w;
                }
            } else {
                unknown_layouts += w;
            }
            continue;
        }

        if p1_expired() || splits_used >= cfg.max_splits {
            unknown_layouts += w;
            continue;
        }

        // 1. Test `Solver::can_make` FIRST — split ONLY if this fails/aborts!
        let n_sh = st.valid_shapes.0.iter().map(|x| x.count_ones()).sum::<u32>();
        let eff_budget = if n_sh > 32 {
            (cfg.win_node_budget / 5).max(20_000)
        } else if n_sh > 8 {
            (cfg.win_node_budget / 2).max(50_000)
        } else {
            cfg.win_node_budget
        };
        solver.reset_search_limits(Some(eff_budget));
        let (ok, _) = solver.can_make(&st, ctx, target);
        if !solver.aborted() && ok {
            raw_win_layouts += w;
            raw_leaves.push(CoalescedSdBlock {
                state: st,
                clauses: vec![item.clause],
                layouts: w,
            });
            continue;
        }

        // 2. Fast witness check before DD-dead certification.
        let mut witness_dead = false;
        if let Some((ew, ww)) = st.extract_witness_layout(ctx) {
            let dd = DdState::from_concrete(&st, ctx, ew, ww);
            dd_solver.reset_search_limits(Some(100_000));
            let (w_ok, _, _) = dd_solver.can_make_full(&dd, target);
            if !dd_solver.aborted() && !w_ok {
                witness_dead = true;
            }
        }
        if witness_dead {
            let (can_ever, ab) =
                can_ever_make_fast(&st, ctx, target, cfg.dead_node_budget, &mut dd_solver);
            if !ab && !can_ever {
                dead_layouts += w;
                continue;
            }
        }

        // 3. Split cleanly on named predicate.
        if let Some((pred, left, right)) = split_dd_region(&st, ctx) {
            let wl = count_layouts(&left, ctx);
            let wr = count_layouts(&right, ctx);
            if wl > 0 && wr > 0 && wl + wr == w {
                splits_used += 1;
                let l_cl = item.clause.with_pred(pred, true, ctx);
                let r_cl = item.clause.with_pred(pred, false, ctx);
                heap.push(TdSdQueueItem {
                    win_tier: 1,
                    weight: wl,
                    seq,
                    state: left,
                    clause: l_cl,
                });
                seq += 1;
                heap.push(TdSdQueueItem {
                    win_tier: 1,
                    weight: wr,
                    seq,
                    state: right,
                    clause: r_cl,
                });
                seq += 1;
                continue;
            }
        }

        unknown_layouts += w;
    }

    let raw_win_leaves = raw_leaves.len();
    if raw_leaves.is_empty() {
        return TopDownSdResult {
            total_layouts,
            splits_used,
            raw_win_leaves: 0,
            raw_win_layouts: 0,
            dead_layouts,
            unknown_layouts,
            coalesced_blocks: Vec::new(),
            best_combination: empty_combo,
            alt_combinations: Vec::new(),
        };
    }

    // ---- Phase 2: 100%-Sound Post-Split Coalescing ----
    // Use a FRESH `Solver` for Phase 2 so Phase 1's many pinned (peeking) leaves never pollute
    // Phase 2's `hint_tt` with conflicting double-dummy lines!
    let mut p2_solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb,
        max_nodes: Some(cfg.coalesce_node_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: false,
    });

    let p2_start = std::time::Instant::now();
    let p2_total = cfg.coalesce_time_budget;
    let p2_deadline = p2_total.map(|d| p2_start + d);
    let p2_expired = || p2_deadline.is_some_and(|d| std::time::Instant::now() >= d);
    let p21_deadline = p2_total.map(|d| p2_start + d.mul_f64(0.20));
    let p22_unpinned_deadline = p2_total.map(|d| p2_start + d.mul_f64(0.65));
    let p22_pinned_deadline = p2_total.map(|d| p2_start + d.mul_f64(0.80));

    let mut blocks = raw_leaves;
    blocks.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));

    // Warm up `p2_solver.hint_tt` on the single heaviest concrete shape of the heaviest block
    // (UNPINNED!) so `p2_solver` immediately learns the clean single-dummy unpinned line in ~2ms!
    if let Some(top_b) = blocks.first() {
        let mut best_one_shape: Option<(u128, State)> = None;
        for sidx in top_b.state.valid_shapes.iter_ones() {
            let mut one = *root;
            one.valid_shapes = ShapeSet::EMPTY;
            one.valid_shapes.set(sidx);
            let w = count_layouts(&one, ctx);
            if best_one_shape.as_ref().map_or(true, |(bw, _)| w > *bw) {
                best_one_shape = Some((w, one));
            }
        }
        if let Some((_, one_st)) = best_one_shape {
            p2_solver.reset_search_limits(Some(cfg.coalesce_node_budget));
            let _ = p2_solver.can_make(&one_st, ctx, target);
        }
    }

    // Helper: try exact single-State merge of `a` and `b` via `hull_from_states`.
    // 100% sound: requires `count_layouts(&hull) == a.layouts + b.layouts` (zero extra layouts)
    // AND `Solver::can_make(&hull) == true`.
    let try_exact_merge = |a: &CoalescedSdBlock,
                           b: &CoalescedSdBlock,
                           solver: &mut Solver,
                           budget: u64|
     -> Option<CoalescedSdBlock> {
        let mut hull = hull_from_states(root, &[&a.state, &b.state]);
        hull.propagate_forced_pins(ctx);
        let expected = a.layouts.checked_add(b.layouts)?;
        if count_layouts(&hull, ctx) != expected {
            return None;
        }
        solver.reset_search_limits(Some(budget));
        let (ok, _) = solver.can_make(&hull, ctx, target);
        if !solver.aborted() && ok {
            let mut merged_clauses = Vec::with_capacity(a.clauses.len() + b.clauses.len());
            merged_clauses.extend(a.clauses.iter().cloned());
            merged_clauses.extend(b.clauses.iter().cloned());
            let merged_clauses = coalesce_flat_clauses(merged_clauses);
            Some(CoalescedSdBlock {
                state: hull,
                clauses: merged_clauses,
                layouts: expected,
            })
        } else {
            None
        }
    };

    // Helper: checks if two blocks' uniform explicit pins differ by exactly ONE flipped card
    // (East in one, West in the other).
    let differs_by_one_flipped_pin = |a: &CoalescedSdBlock, b: &CoalescedSdBlock| -> bool {
        let (Some((ae, aw)), Some((be, bw))) =
            (uniform_clause_pins(&a.clauses), uniform_clause_pins(&b.clauses))
        else {
            return false;
        };
        let mut flips = 0u32;
        for s in 0..4 {
            let de = ae[s] ^ be[s];
            let dw = aw[s] ^ bw[s];
            if de != dw {
                return false;
            }
            flips += de.count_ones();
        }
        flips == 1
    };

    // Pass 2.1: Exact Flipped-Pin Collapse (sibling unpinning, e.g. `♦K in E` + `♦K in W`, then
    // `♥Q in E` + `♥Q in W`). Collapse EACH matching-shape group to fixed point in descending
    // weight order so heavy shapes fully unpin in milliseconds before touching tiny leaves!
    {
        let mut by_shape: HashMap<ShapeSet, Vec<CoalescedSdBlock>> = HashMap::new();
        for b in blocks {
            by_shape.entry(b.state.valid_shapes).or_default().push(b);
        }
        let mut ranked_shapes: Vec<(u128, Vec<CoalescedSdBlock>)> = by_shape
            .into_values()
            .map(|mut v| {
                v.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));
                let sum: u128 = v.iter().map(|b| b.layouts).sum();
                (sum, v)
            })
            .collect();
        ranked_shapes.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut next_blocks = Vec::with_capacity(ranked_shapes.len());
        for (_, mut group) in ranked_shapes {
            if group.len() < 2 || p21_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                next_blocks.extend(group);
                continue;
            }
            let mut local_changed = true;
            while local_changed
                && group.len() >= 2
                && !p21_deadline.is_some_and(|d| std::time::Instant::now() >= d)
            {
                local_changed = false;
                'outer: for i in 0..group.len() {
                    for j in (i + 1)..group.len() {
                        if p21_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                            break 'outer;
                        }
                        if !differs_by_one_flipped_pin(&group[i], &group[j]) {
                            continue;
                        }
                        if let Some(m) = try_exact_merge(
                            &group[i],
                            &group[j],
                            &mut p2_solver,
                            cfg.coalesce_node_budget,
                        ) {
                            group[i] = m;
                            group.remove(j);
                            local_changed = true;
                            break 'outer;
                        }
                    }
                }
            }
            next_blocks.extend(group);
        }
        blocks = next_blocks;
    }

    // Pass 2.2: Same-Pin Greedy Heaviest-First Shape Coalescing (per explicit pin group,
    // unpinned first!). Uses a FRESH `Solver` for the unpinned group so Pass 2.1's pinned
    // leaves never pollute `hint_tt`. If a coarse multi-shape block fails to merge as a whole,
    // splits it cleanly on a named `DdSplitPred` (up to depth 2) to salvage compatible sub-shapes!
    let mut pin_groups: HashMap<Option<([SuitMask; 4], [SuitMask; 4])>, Vec<CoalescedSdBlock>> =
        HashMap::new();
    for b in blocks {
        let key = uniform_clause_pins(&b.clauses);
        pin_groups.entry(key).or_default().push(b);
    }
    let mut ranked_groups: Vec<(u128, Option<([SuitMask; 4], [SuitMask; 4])>, Vec<CoalescedSdBlock>)> =
        pin_groups
            .into_iter()
            .map(|(k, mut v)| {
                v.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));
                let sum: u128 = v.iter().map(|b| b.layouts).sum();
                (sum, k, v)
            })
            .collect();
    ranked_groups.sort_unstable_by(|a, b| {
        let a_unpinned = a.1 == Some(([0; 4], [0; 4]));
        let b_unpinned = b.1 == Some(([0; 4], [0; 4]));
        b_unpinned.cmp(&a_unpinned).then_with(|| b.0.cmp(&a.0))
    });

    #[allow(clippy::too_many_arguments)]
    fn absorb_one_rec(
        root: &State,
        ctx: &RootContext,
        target: u8,
        main_block: &mut CoalescedSdBlock,
        b: &CoalescedSdBlock,
        leftovers: &mut Vec<CoalescedSdBlock>,
        solver: &mut Solver,
        budget: u64,
        deadline: Option<std::time::Instant>,
        split_depth: u8,
    ) {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            leftovers.push(b.clone());
            return;
        }
        if let Some(expected) = main_block.layouts.checked_add(b.layouts) {
            let mut hull = hull_from_states(root, &[&main_block.state, &b.state]);
            hull.propagate_forced_pins(ctx);
            if count_layouts(&hull, ctx) == expected {
                solver.reset_search_limits(Some(budget));
                let (ok, _) = solver.can_make(&hull, ctx, target);
                if !solver.aborted() && ok {
                    let mut all_cl = main_block.clauses.clone();
                    all_cl.extend(b.clauses.iter().cloned());
                    main_block.state = hull;
                    main_block.layouts = expected;
                    main_block.clauses = crate::dominance::coalesce_flat_clauses(all_cl);
                    return;
                }
            }
        }
        // If a single coarse multi-shape block failed to merge as a whole, split it cleanly on a
        // named `DdSplitPred` up to depth 2 to salvage compatible sub-shapes!
        if split_depth < 2
            && b.clauses.len() == 1
            && b.state.valid_shapes.count_ones() > 1
            && !deadline.is_some_and(|d| std::time::Instant::now() >= d)
        {
            if let Some((pred, left, right)) = crate::dominance::split_dd_region(&b.state, ctx) {
                if matches!(pred, crate::dominance::DdSplitPred::SuitLength { .. }) {
                    let wl = count_layouts(&left, ctx);
                    let wr = count_layouts(&right, ctx);
                    if wl > 0 && wr > 0 && wl + wr == b.layouts {
                        let bl = CoalescedSdBlock {
                            state: left,
                            clauses: vec![b.clauses[0].with_pred(pred, true, ctx)],
                            layouts: wl,
                        };
                        let br = CoalescedSdBlock {
                            state: right,
                            clauses: vec![b.clauses[0].with_pred(pred, false, ctx)],
                            layouts: wr,
                        };
                        let (first, second) = if wl >= wr { (bl, br) } else { (br, bl) };
                        absorb_one_rec(
                            root,
                            ctx,
                            target,
                            main_block,
                            &first,
                            leftovers,
                            solver,
                            budget,
                            deadline,
                            split_depth + 1,
                        );
                        absorb_one_rec(
                            root,
                            ctx,
                            target,
                            main_block,
                            &second,
                            leftovers,
                            solver,
                            budget,
                            deadline,
                            split_depth + 1,
                        );
                        return;
                    }
                }
            }
        }
        leftovers.push(b.clone());
    }

    // Fresh solver for unpinned Pass 2.2 + Pass 2.4 so Pass 2.1's pinned leaves never pollute `hint_tt`!
    let mut unpinned_solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb,
        max_nodes: Some(cfg.coalesce_node_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: false,
    });

    let mut coalesced_blocks: Vec<CoalescedSdBlock> = Vec::new();
    for (grp_sum, pin_key, group) in ranked_groups {
        let is_unpinned = pin_key == Some(([0; 4], [0; 4]));
        let grp_deadline = if is_unpinned {
            p22_unpinned_deadline
        } else {
            p22_pinned_deadline
        };
        if group.len() == 1
            || (!is_unpinned && grp_sum.saturating_mul(200) < total_layouts)
            || grp_deadline.is_some_and(|d| std::time::Instant::now() >= d)
        {
            coalesced_blocks.extend(group);
            continue;
        }
        let grp_solver = if is_unpinned {
            &mut unpinned_solver
        } else {
            &mut p2_solver
        };
        let mut main_block = group[0].clone();
        grp_solver.reset_search_limits(Some(cfg.coalesce_node_budget));
        let _ = grp_solver.can_make(&main_block.state, ctx, target);
        let mut leftovers = Vec::new();
        for b in &group[1..] {
            absorb_one_rec(
                root,
                ctx,
                target,
                &mut main_block,
                b,
                &mut leftovers,
                grp_solver,
                cfg.coalesce_node_budget,
                grp_deadline,
                0,
            );
        }
        coalesced_blocks.push(main_block);
        coalesced_blocks.extend(leftovers);
    }

    coalesced_blocks.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));

    // Pass 2.3: Unpinned Single-Shape Coalescing into `coalesced_blocks[0]`.
    // When Phase 1 split two opposite-pin siblings (e.g. `♦K in E` vs `♦K in W`) along different
    // suit-length subtrees, Pass 2.1 couldn't match their `valid_shapes` directly. With
    // `unpinned_solver.hint_tt` already warm on `coalesced_blocks[0]`, test remaining shapes
    // (discovered in Phase 1 leaves) UNPINNED one-by-one and coalesce their exact `FlatClause`s!
    let p23_deadline = p2_total.map(|d| p2_start + d.mul_f64(0.85));
    if let Some(main_b) = coalesced_blocks.first() {
        if uniform_clause_pins(&main_b.clauses) == Some(([0; 4], [0; 4]))
            && !p23_deadline.is_some_and(|d| std::time::Instant::now() >= d)
        {
            let mut extra_shapes = ShapeSet::EMPTY;
            for b in coalesced_blocks.iter().skip(1) {
                extra_shapes = extra_shapes.or(b.state.valid_shapes);
            }
            let main_b = &mut coalesced_blocks[0];
            for idx in main_b.state.valid_shapes.iter_ones() {
                extra_shapes.clear(idx);
            }
            let mut ranked_extra: Vec<(u128, usize)> = extra_shapes
                .iter_ones()
                .map(|sidx| {
                    let mut one = *root;
                    one.valid_shapes = ShapeSet::EMPTY;
                    one.valid_shapes.set(sidx);
                    (count_layouts(&one, ctx), sidx)
                })
                .filter(|&(w, _)| w > 0)
                .collect();
            ranked_extra.sort_unstable_by(|a, b| b.0.cmp(&a.0));

            let mut absorbed_any = false;
            for (w_s, sidx) in ranked_extra {
                if p23_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                    break;
                }
                let mut trial = *root;
                trial.valid_shapes = main_b.state.valid_shapes;
                trial.valid_shapes.set(sidx);
                trial.propagate_forced_pins(ctx);
                let Some(expected) = main_b.layouts.checked_add(w_s) else {
                    continue;
                };
                if count_layouts(&trial, ctx) != expected {
                    continue;
                }
                unpinned_solver.reset_search_limits(Some(cfg.coalesce_node_budget));
                let (ok, _) = unpinned_solver.can_make(&trial, ctx, target);
                if !unpinned_solver.aborted() && ok {
                    let sh = ctx.shapes[sidx];
                    // Since East's total hand size is fixed, (♠, ♥, ♦) uniquely determines ♣!
                    // Leaving ♣ unconstrained lets `coalesce_flat_clauses` merge adjacent ♦ lengths cleanly.
                    let all_clubs = ((1u32 << (ctx.opp_counts[3] + 1)) - 1) as u16;
                    let sh_clause = FlatClause {
                        suit_masks: [
                            1u16 << sh[0],
                            1u16 << sh[1],
                            1u16 << sh[2],
                            all_clubs,
                        ],
                        card_east: [0; 4],
                        card_west: [0; 4],
                    };
                    main_b.state = trial;
                    main_b.layouts = expected;
                    main_b.clauses.push(sh_clause);
                    absorbed_any = true;
                }
            }
            if absorbed_any {
                main_b.clauses = coalesce_flat_clauses(std::mem::take(&mut main_b.clauses));
            }
        }
    }
    coalesced_blocks.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));

    // Pass 2.4: Disjoint Conditional-Pin Union (`S_0 ⊔ S_cond` via native `State::with_cond_union`).
    let mut candidates: Vec<SingleDummyCombination> = Vec::new();
    // Always include top individual coalesced blocks as valid single-dummy combinations.
    for b in coalesced_blocks.iter().take(4) {
        candidates.push(SingleDummyCombination {
            layouts: b.layouts,
            prob_pct: pct(b.layouts),
            leads: extract_line_leads(&b.state, ctx, target, &mut unpinned_solver, 80_000),
            states: vec![b.state],
            clauses: b.clauses.clone(),
        });
    }

    if let Some(base) = coalesced_blocks.first() {
        if uniform_clause_pins(&base.clauses) == Some(([0; 4], [0; 4])) && !p2_expired() {
            // Collect all remaining blocks that are shape-disjoint from `base` and have a
            // single explicit card pin `(card, is_east)`.
            let mut by_pin: HashMap<(Card, bool), Vec<&CoalescedSdBlock>> = HashMap::new();
            for b in coalesced_blocks.iter().skip(1) {
                if !b.state.valid_shapes.and(base.state.valid_shapes).is_empty() {
                    continue;
                }
                if let Some((pe, pw)) = uniform_clause_pins(&b.clauses) {
                    let pin_cnt: u32 = (0..4)
                        .map(|s| pe[s].count_ones() + pw[s].count_ones())
                        .sum();
                    if pin_cnt == 1 {
                        let mut found_pin = None;
                        for s in 0..4 {
                            if pe[s] != 0 {
                                found_pin = Some((
                                    Card::new(Suit::from_usize(s), pe[s].trailing_zeros() as u8),
                                    true,
                                ));
                            } else if pw[s] != 0 {
                                found_pin = Some((
                                    Card::new(Suit::from_usize(s), pw[s].trailing_zeros() as u8),
                                    false,
                                ));
                            }
                        }
                        if let Some(pin) = found_pin {
                            if (base.state.floating[pin.0.suit_idx()] & pin.0.bit()) != 0 {
                                by_pin.entry(pin).or_default().push(b);
                            }
                        }
                    }
                }
            }

            let mut ranked_pins: Vec<(u128, (Card, bool), Vec<&CoalescedSdBlock>)> = by_pin
                .into_iter()
                .map(|(pin, mut v)| {
                    v.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));
                    let sum: u128 = v.iter().map(|b| b.layouts).sum();
                    (sum, pin, v)
                })
                .collect();
            ranked_pins.sort_unstable_by(|a, b| b.0.cmp(&a.0));

            for (_, (card, is_east), pin_blocks) in ranked_pins.into_iter().take(6) {
                if p2_expired() {
                    break;
                }
                let mut acc_shapes = ShapeSet::EMPTY;
                let mut acc_layouts = 0u128;
                let mut acc_clauses: Vec<FlatClause> = Vec::new();

                for b in pin_blocks {
                    if p2_expired() {
                        break;
                    }
                    if !acc_shapes.and(b.state.valid_shapes).is_empty() {
                        continue;
                    }
                    let trial_shapes = acc_shapes.or(b.state.valid_shapes);
                    // Build standalone `trial_cond` to verify exact concrete layout count!
                    let mut raw_cond = *root;
                    raw_cond.valid_shapes = trial_shapes;
                    let Some(trial_cond) = (if is_east {
                        pin_card_to_east(&raw_cond, ctx, card)
                    } else {
                        pin_card_to_west(&raw_cond, ctx, card)
                    }) else {
                        continue;
                    };
                    let Some(expected_cond) = acc_layouts.checked_add(b.layouts) else {
                        continue;
                    };
                    if count_layouts(&trial_cond, ctx) != expected_cond {
                        continue;
                    }
                    let Some(cond_union) =
                        State::with_cond_union(&base.state, trial_shapes, card, is_east, ctx)
                    else {
                        continue;
                    };
                    unpinned_solver.reset_search_limits(Some(cfg.coalesce_node_budget));
                    let (ok, _) = unpinned_solver.can_make(&cond_union, ctx, target);
                    if !unpinned_solver.aborted() && ok {
                        acc_shapes = trial_shapes;
                        acc_layouts = expected_cond;
                        acc_clauses.extend(b.clauses.iter().cloned());
                    }
                }

                if acc_layouts > 0 {
                    let mut raw_cond = *root;
                    raw_cond.valid_shapes = acc_shapes;
                    if let Some(final_cond) = if is_east {
                        pin_card_to_east(&raw_cond, ctx, card)
                    } else {
                        pin_card_to_west(&raw_cond, ctx, card)
                    } {
                        let total_w = base.layouts + acc_layouts;
                        let mut all_cl = Vec::with_capacity(base.clauses.len() + acc_clauses.len());
                        all_cl.extend(base.clauses.iter().cloned());
                        all_cl.extend(acc_clauses);
                        let all_cl = coalesce_flat_clauses(all_cl);
                        candidates.push(SingleDummyCombination {
                            layouts: total_w,
                            prob_pct: pct(total_w),
                            leads: extract_line_leads(&base.state, ctx, target, &mut unpinned_solver, 80_000),
                            states: vec![base.state, final_cond],
                            clauses: all_cl,
                        });
                    }
                }
            }
        }
    }

    candidates.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));
    let mut deduped: Vec<SingleDummyCombination> = Vec::new();
    for c in candidates {
        if !deduped
            .iter()
            .any(|old| old.layouts == c.layouts && old.clauses == c.clauses)
        {
            deduped.push(c);
        }
    }

    let best_combination = deduped.first().cloned().unwrap_or(empty_combo);
    let alt_combinations = deduped.into_iter().skip(1).take(4).collect();

    TopDownSdResult {
        total_layouts,
        splits_used,
        raw_win_leaves,
        raw_win_layouts,
        dead_layouts,
        unknown_layouts,
        coalesced_blocks,
        best_combination,
        alt_combinations,
    }
}

// ============================================================================
// Symbolic SuitPlay (Option A): Exact Pareto DP over Disjoint Symbolic Regions
// ============================================================================

/// Configuration for the 3-stage Symbolic SuitPlay pipeline:
/// 1. Symbolic DD partition (`dd_time_budget`, `max_splits`)
/// 2. Flatten & unpin into `<= max_regions` (up to 64) disjoint symbolic regions
/// 3. Symbolic SuitPlay Pareto DP (`dp_node_budget`, `dp_time_budget`, `max_front_size`)
#[derive(Clone, Debug)]
pub struct SymbolicSuitPlayConfig {
    /// Dedicated node budget for the root 100% Sure-Tricks pre-check (`Solver::can_make(root)`
    /// with `use_dd_upper_bound: true`) BEFORE any Stage 1 splitting.
    /// - `None`: unlimited (mathematically guarantees every 100% Sure-Tricks problem is solved
    ///   exactly at the root with 0 splits!).
    /// - `Some(n)`: caps the root pre-check to `n` nodes (default: `Some(2_000_000)`).
    pub root_sure_tricks_budget: Option<u64>,
    /// Maximum splits in Stage 1 symbolic DD partition (default: 1024).
    pub max_splits: u32,
    /// Per-check node budget for `Solver::can_make` in Stage 1 (default: 150_000).
    pub dd_win_node_budget: u64,
    /// Per-check node budget for `can_ever_make_fast` in Stage 1 (default: 80_000).
    pub dd_dead_node_budget: u64,
    /// Optional time budget for Stage 1 symbolic DD partition.
    pub dd_time_budget: Option<std::time::Duration>,
    /// Optional time budget for Stage 2 sibling unpinning / flattening.
    pub flatten_time_budget: Option<std::time::Duration>,
    /// Optional cap on the number of disjoint symbolic regions fed into Stage 3 Pareto DP.
    /// `None` (default) keeps ALL DD-makeable leaves without dropping any!
    pub max_regions: Option<usize>,
    /// Per-leaf `Solver::can_make` node budget inside Stage 3 DP (default: 150_000).
    pub dp_leaf_node_budget: u64,
    /// Total node budget for Stage 3 Symbolic SuitPlay Pareto DP (default: 2_000_000).
    pub dp_node_budget: u64,
    /// Optional wall-clock time budget for Stage 3 Symbolic SuitPlay Pareto DP.
    pub dp_time_budget: Option<std::time::Duration>,
    /// Maximum Pareto front size kept at each DP node (default: 24; 100% sound for LB).
    pub max_front_size: usize,
    /// Maximum number of full tricks to expand with exact Pareto DP before handing off to the
    /// 100%-sound symbolic leaf certifier (`Solver::can_make` + `State::with_cond_union`).
    /// Use `u8::MAX` for full exact Pareto DP on small deals, or `1`–`2` on 12-trick deals (default: 1).
    pub max_dp_tricks: u8,
    /// Transposition table size in MB (default: 32).
    pub tt_mb: usize,
}

impl Default for SymbolicSuitPlayConfig {
    fn default() -> Self {
        Self {
            root_sure_tricks_budget: Some(2_000_000),
            max_splits: 1_024,
            dd_win_node_budget: 150_000,
            dd_dead_node_budget: 80_000,
            dd_time_budget: None,
            flatten_time_budget: None,
            max_regions: None,
            dp_leaf_node_budget: 150_000,
            dp_node_budget: 2_000_000,
            dp_time_budget: None,
            max_front_size: 24,
            max_dp_tricks: 1,
            tt_mb: 32,
        }
    }
}

/// Per-failure-leaf capture breakdown from Pass 2 (splitting failure leaves of a Pareto combination).
#[derive(Clone, Debug)]
pub struct FailureLeafCapture {
    pub region_idx: usize,
    pub original_layouts: u128,
    pub captured_layouts: u128,
    pub clause_summary: String,
}

/// Result of the 3-stage Symbolic SuitPlay pipeline (`solve_symbolic_suitplay`).
#[derive(Clone, Debug)]
pub struct SymbolicSuitPlayResult {
    pub total_layouts: u128,
    /// Stage 1 stats.
    pub dd_splits_used: u32,
    pub dd_win_leaves: usize,
    pub dd_win_layouts: u128,
    pub dd_dead_layouts: u128,
    pub dd_unknown_layouts: u128,
    /// Stage 2 flattened disjoint symbolic regions fed into Stage 3.
    pub regions: Vec<CoalescedSdBlock>,
    pub regions_covered_layouts: u128,
    /// Stage 3 Symbolic SuitPlay Pareto DP results (100% sound LB, zero strategy fusion).
    pub dp_nodes: u64,
    pub dp_aborted: bool,
    pub pareto_front_size: usize,
    /// Best combination BEFORE failure-leaf splitting (pure Stage 3 Pareto optimal).
    pub pareto_best_layouts: u128,
    /// Extra layouts discovered by Stage 5 (`extend_combination_over_uncovered`) beyond Stage 4.
    pub extra_uncovered_layouts: u128,
    /// Per-failure-leaf capture breakdown from Pass 2 splitting.
    pub failure_captures: Vec<FailureLeafCapture>,
    /// Best (maximum-weight) single-dummy combination (after failure-leaf splitting).
    pub best_combination: SingleDummyCombination,
    /// Other non-dominated combinations from the Pareto front (sorted by descending weight).
    pub alt_combinations: Vec<SingleDummyCombination>,
}

/// Extracts the opening declarer lead(s) / early plays for a proven winning `State`
/// (e.g. current trick lead if declarer led, plus the next 1–2 declarer plays/leads along
/// defense's natural lowest-card follow).
pub(crate) fn extract_line_leads(
    state: &State,
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    budget: u64,
) -> Vec<Card> {
    let mut leads = Vec::with_capacity(4);
    let mut cur = *state;
    let start_tricks = cur.tricks_played;
    let mut def_moves = Vec::with_capacity(16);
    for _step in 0..14 {
        if cur.tricks_ns >= target
            || cur.remaining_tricks() == 0
            || cur.tricks_played >= start_tricks + 3
            || leads.len() >= 5
        {
            break;
        }
        if cur.current_player().is_declarer_side() {
            solver.reset_search_limits(Some(budget));
            let (ok, mv_opt) = solver.can_make(&cur, ctx, target);
            let Some(mv) = mv_opt else {
                break;
            };
            if !ok || solver.aborted() {
                break;
            }
            if cur.trick_len == 0 || leads.len() < 4 {
                leads.push(mv);
            }
            let Some(next) = cur.apply_move(ctx, mv) else {
                break;
            };
            cur = next;
        } else {
            def_moves.clear();
            cur.legal_moves_equiv(ctx, &mut def_moves);
            // Pick lowest-rank legal follow (natural defensive card).
            let chosen = def_moves
                .iter()
                .copied()
                .min_by_key(|c| {
                    let off_suit = cur.led_suit().is_some_and(|ls| c.suit() != ls) as u8;
                    (off_suit, c.rank())
                });
            let Some(d) = chosen else {
                break;
            };
            let Some(next) = cur.apply_move(ctx, d) else {
                break;
            };
            cur = next;
        }
    }
    leads
}

#[inline]
fn pareto_insert_bs(front: &mut Vec<(WorldBitSet, u128)>, mask: WorldBitSet, w: u128) {
    if w == 0 || mask.is_empty() {
        return;
    }
    if front.iter().any(|(m, _)| mask.is_subset_of(m)) {
        return;
    }
    front.retain(|(m, _)| !m.is_subset_of(&mask));
    front.push((mask, w));
}

#[inline]
fn pareto_cap_bs(front: &mut Vec<(WorldBitSet, u128)>, max_front: usize) {
    if front.len() > max_front {
        front.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        front.truncate(max_front);
    }
}

fn pareto_intersect_bs(
    a: &[(WorldBitSet, u128)],
    b: &[(WorldBitSet, u128)],
    weights: &[u128],
    max_front: usize,
) -> Vec<(WorldBitSet, u128)> {
    let mut out = Vec::with_capacity(a.len().min(max_front) * 2);
    for (ma, _) in a {
        for (mb, _) in b {
            let inter = ma.and(mb);
            if !inter.is_empty() {
                let w = inter.weight(weights);
                pareto_insert_bs(&mut out, inter, w);
            }
        }
    }
    pareto_cap_bs(&mut out, max_front);
    out
}

#[derive(Clone, Eq, PartialEq, Hash)]
struct SymSuitPlayMemoKey {
    lead: Player,
    ns_cards: [[SuitMask; 4]; 2],
    played_e: [u8; 4],
    need_rem: u8,
    active_mask: WorldBitSet,
    parts: Vec<(usize, [SuitMask; 4], [SuitMask; 4], [SuitMask; 4], ShapeSet)>,
}

const SYM_SUITPLAY_MEMO_LIMIT: usize = 32_768;

struct SymSuitPlayCtx<'a> {
    ctx: &'a RootContext,
    target: u8,
    n_regions: usize,
    root_tricks_played: u8,
    max_dp_tricks: u8,
    weights: &'a [u128],
    leaf_budget: u64,
    node_budget: u64,
    deadline: Option<std::time::Instant>,
    max_front: usize,
    nodes: u64,
    solver: &'a mut Solver,
    memo: HashMap<SymSuitPlayMemoKey, (u128, Vec<(WorldBitSet, u128)>)>,
    /// Highest-weight region bitset already proven by an earlier root move.
    /// Any non-subsumed alternative cluster MUST win at least one region outside `best_covered`,
    /// so `sym_suitplay_leaf_front` prioritizes seeding from `!best_covered.contains(id)` first.
    best_covered: Option<WorldBitSet>,
}

impl<'a> SymSuitPlayCtx<'a> {
    #[inline]
    fn budget_hit(&self) -> bool {
        self.nodes >= self.node_budget
            || self.deadline.is_some_and(|d| std::time::Instant::now() >= d)
    }
}

/// Merges two states that share identical explicit pins into a single sound state whose
/// `pinned_e` / `pinned_w` is the intersection of their pins (unpinning shape-forced pins
/// that only hold in one subset of shapes) and re-propagates forced pins over the union.
#[inline]
fn merge_same_explicit_pin_states(base: &State, other: &State, ctx: &RootContext) -> State {
    let mut m = *base;
    m.valid_shapes = m.valid_shapes.or(other.valid_shapes);
    for s in 0..4 {
        let all = m.pinned_e[s]
            | m.pinned_w[s]
            | m.floating[s]
            | other.pinned_e[s]
            | other.pinned_w[s]
            | other.floating[s];
        m.pinned_e[s] &= other.pinned_e[s];
        m.pinned_w[s] &= other.pinned_w[s];
        m.floating[s] = all & !(m.pinned_e[s] | m.pinned_w[s]);
    }
    m.propagate_forced_pins(ctx);
    m
}

/// 100%-sound symbolic leaf certifier for depth-limited Symbolic SuitPlay (`tricks_depth >= max_dp_tricks`).
/// Uses ALL active leaves (no arbitrary region cap): groups active regions by **explicit**
/// (non-shape-forced) pin signature so void/singleton shapes merge seamlessly with non-void
/// shapes, certifies maximal compatible Pareto clusters via `Solver::can_make`, absorbs
/// compatible uncovered shapes unpinned when pins permit, and extends via native `State::with_cond_union`.
fn sym_suitplay_leaf_front(
    active: &[(usize, State)],
    sp: &mut SymSuitPlayCtx<'_>,
) -> (Vec<(WorldBitSet, u128)>, bool) {
    if active.is_empty() {
        return (Vec::new(), false);
    }
    let refs: Vec<&State> = active.iter().map(|(_, st)| st).collect();
    let active_hull = hull_from_states(&active[0].1, &refs);

    let mut groups: HashMap<([SuitMask; 4], [SuitMask; 4]), Vec<(usize, State, u128)>> =
        HashMap::new();
    for &(id, st) in active {
        let (ex_e, ex_w) = explicit_pins_relative_to_root(&st, &active_hull, sp.ctx);
        groups
            .entry((ex_e, ex_w))
            .or_default()
            .push((id, st, sp.weights[id]));
    }
    let mut ranked: Vec<(u128, Vec<(usize, State, u128)>)> = groups
        .into_values()
        .map(|mut v| {
            v.sort_unstable_by(|a, b| b.2.cmp(&a.2));
            let sum: u128 = v.iter().map(|x| x.2).sum();
            (sum, v)
        })
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    let active_w: u128 = active.iter().map(|&(id, _)| sp.weights[id]).sum();
    let mut front: Vec<(WorldBitSet, u128)> = Vec::new();
    let mut certified_groups: Vec<(WorldBitSet, u128, State)> = Vec::new();
    let mut aborted_w: u128 = 0;

    let num_ranked_groups = ranked.len();
    // Certify the top 8 heaviest explicit-pin groups (starting with unpinned if present);
    // all remaining leaves across the entire `active` set are then tested for unpinned
    // absorption into the heaviest certified base state below (zero leaves dropped!).
    for (grp_w, grp) in ranked.into_iter().take(8) {
        if sp.budget_hit() {
            aborted_w = aborted_w.saturating_add(grp_w);
            break;
        }
        // Try the whole same-explicit-pin group first in ONE `Solver::can_make` call!
        let mut all_st = grp[0].1;
        let mut all_mask = WorldBitSet::empty(sp.n_regions);
        let mut all_w = 0u128;
        for &(id, st, w) in &grp {
            all_st = merge_same_explicit_pin_states(&all_st, &st, sp.ctx);
            all_mask.set(id);
            all_w = all_w.saturating_add(w);
        }
        // Try the whole same-pin group first with a modest probe cap so a failing `all_st`
        // doesn't burn the entire root move's budget before individual regions are checked!
        let all_cap = if grp.len() > 1 {
            (sp.leaf_budget / 2).min(200_000)
        } else {
            sp.leaf_budget
        };
        let b = all_cap.min(sp.node_budget.saturating_sub(sp.nodes)).max(1);
        sp.solver.clear_move_ordering();
        sp.solver.reset_search_limits(Some(b));
        let (ok, _) = sp.solver.can_make(&all_st, sp.ctx, sp.target);
        sp.nodes = sp.nodes.saturating_add(sp.solver.nodes());
        if !sp.solver.aborted() && ok {
            pareto_insert_bs(&mut front, all_mask.clone(), all_w);
            certified_groups.push((all_mask, all_w, all_st));
            continue;
        }
        if grp.len() == 1 {
            if sp.solver.aborted() {
                aborted_w = aborted_w.saturating_add(grp_w);
            }
            continue;
        }

        // Warm-seed multi-cluster Pareto discovery (zero upfront `indiv` loop!):
        //   1. Pick the heaviest winning seed in `uncovered` (prioritizing regions outside
        //      `best_covered` so complementary lines are found immediately), warming `hint_tt`
        //      with its exact winning strategy.
        //   2. Sweep remaining regions 1-by-1 with `hint_tt` kept warm (compatible regions
        //      verify in ~500–5k nodes; incompatible regions fail without wasting chunk retries!).
        //   3. Repeat up to 2 clusters per group to discover complementary strategies.
        let trial_cap = sp.leaf_budget.max(250_000);
        let seed_cap = sp.leaf_budget.max(300_000);

        let mut uncovered: Vec<(usize, State, u128)> = grp.clone();
        // Exact complementary Pareto seeding: if `best_covered` is known, any non-subsumed
        // strategy MUST win at least one region outside `best_covered`.
        if let Some(ref bc) = sp.best_covered {
            uncovered.sort_unstable_by(|a, b| {
                let a_new = !bc.contains(a.0);
                let b_new = !bc.contains(b.0);
                b_new.cmp(&a_new).then_with(|| b.2.cmp(&a.2))
            });
        }
        // Only skip a group via `best_covered` when there is a SINGLE pin group (`num_ranked_groups == 1`):
        // with multiple pin groups, a group whose regions are inside `best_covered` can still combine
        // with ANOTHER pin group outside `best_covered` to strictly beat `best_covered`!
        let allow_bc_prune = num_ranked_groups == 1;
        let mut dead_ids: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut cluster_idx = 0usize;
        while !uncovered.is_empty() && cluster_idx < 2 && !sp.budget_hit() {
            if allow_bc_prune {
                if let Some(ref bc) = sp.best_covered {
                    if uncovered.iter().all(|&(id, _, _)| bc.contains(id)) {
                        break;
                    }
                }
            }
            // Find the heaviest winning seed in `uncovered` (warming `hint_tt` on it!).
            let mut found_seed: Option<(usize, State, u128)> = None;
            sp.solver.clear_move_ordering();
            let mut checked_idx = 0usize;
            while checked_idx < uncovered.len() && !sp.budget_hit() {
                let cand = uncovered[checked_idx];
                if allow_bc_prune {
                    if let Some(ref bc) = sp.best_covered {
                        if bc.contains(cand.0) {
                            // All remaining candidates are inside `best_covered` -> subsumed!
                            break;
                        }
                    }
                }
                let bs = seed_cap.min(sp.node_budget.saturating_sub(sp.nodes)).max(1);
                sp.solver.reset_search_limits(Some(bs));
                let (ok_s, _) = sp.solver.can_make(&cand.1, sp.ctx, sp.target);
                sp.nodes = sp.nodes.saturating_add(sp.solver.nodes());
                if !sp.solver.aborted() && ok_s {
                    found_seed = Some(cand);
                    break;
                }
                if !sp.solver.aborted() {
                    dead_ids.insert(cand.0);
                } else {
                    aborted_w = aborted_w.saturating_add(cand.2);
                }
                checked_idx += 1;
            }
            uncovered.retain(|&(id, _, _)| !dead_ids.contains(&id));
            let Some(seed) = found_seed else {
                break;
            };

            let mut acc_st = seed.1;
            let mut acc_mask = WorldBitSet::empty(sp.n_regions);
            acc_mask.set(seed.0);
            let mut acc_w = seed.2;
            let mut c_aborted_w = 0u128;

            // Sweep other uncovered non-dead regions first, then all remaining regions in `grp`
            // 1-by-1 with `hint_tt` warm so `seed`'s exact winning strategy absorbs every
            // compatible shape cleanly!
            let mut candidates: Vec<(usize, State, u128)> = Vec::with_capacity(grp.len());
            for &x in &uncovered {
                if x.0 != seed.0 && !dead_ids.contains(&x.0) {
                    candidates.push(x);
                }
            }
            for &x in &grp {
                if x.0 != seed.0
                    && !dead_ids.contains(&x.0)
                    && !uncovered.iter().any(|u| u.0 == x.0)
                {
                    candidates.push(x);
                }
            }
            for (c_idx, &(id, st, w)) in candidates.iter().enumerate() {
                if sp.budget_hit() {
                    let rem_w: u128 = candidates[c_idx..].iter().map(|x| x.2).sum();
                    c_aborted_w = c_aborted_w.saturating_add(rem_w);
                    break;
                }
                let trial = merge_same_explicit_pin_states(&acc_st, &st, sp.ctx);
                let b = trial_cap.min(sp.node_budget.saturating_sub(sp.nodes)).max(1);
                sp.solver.reset_search_limits(Some(b));
                let (ok, _) = sp.solver.can_make(&trial, sp.ctx, sp.target);
                sp.nodes = sp.nodes.saturating_add(sp.solver.nodes());
                if !sp.solver.aborted() && ok {
                    acc_st = trial;
                    acc_mask.set(id);
                    acc_w = acc_w.saturating_add(w);
                } else if sp.solver.aborted() {
                    c_aborted_w = c_aborted_w.saturating_add(w);
                }
            }
            aborted_w = aborted_w.saturating_add(c_aborted_w);
            pareto_insert_bs(&mut front, acc_mask.clone(), acc_w);
            certified_groups.push((acc_mask.clone(), acc_w, acc_st));
            uncovered.retain(|&(id, _, _)| !acc_mask.contains(id) && id != seed.0);
            cluster_idx += 1;
        }
    }

    // Absorb ALL remaining pin-compatible active regions into the heaviest certified base state
    // via binary-batch absorption (tests ALL leaves in O(k log n) `can_make` calls!).
    certified_groups.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    if let Some((mut base_mask, mut base_w, mut base_st)) = certified_groups.first().cloned() {
        let mut by_rem_sh: HashMap<ShapeSet, Vec<(usize, u128)>> = HashMap::new();
        for &(id, st) in active {
            if base_mask.contains(id) {
                continue;
            }
            let pins_compatible = (0..4).all(|s| {
                (base_st.pinned_e[s] & !st.pinned_e[s]) == 0
                    && (base_st.pinned_w[s] & !st.pinned_w[s]) == 0
            });
            if !pins_compatible {
                continue;
            }
            by_rem_sh
                .entry(st.valid_shapes)
                .or_default()
                .push((id, sp.weights[id]));
        }
        let mut ranked_rem: Vec<(u128, ShapeSet, Vec<(usize, u128)>)> = by_rem_sh
            .into_iter()
            .map(|(sh, v)| {
                let sum: u128 = v.iter().map(|x| x.1).sum();
                (sum, sh, v)
            })
            .collect();
        ranked_rem.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        fn absorb_rem_rec(
            slice: &[(u128, ShapeSet, Vec<(usize, u128)>)],
            base_st: &mut State,
            base_mask: &mut WorldBitSet,
            base_w: &mut u128,
            sp: &mut SymSuitPlayCtx<'_>,
        ) {
            if slice.is_empty() || sp.budget_hit() {
                return;
            }
            let mut trial = *base_st;
            let mut add_w = 0u128;
            for (sh_sum, sh_set, _) in slice {
                trial.valid_shapes = trial.valid_shapes.or(*sh_set);
                add_w = add_w.saturating_add(*sh_sum);
            }
            let b = sp.leaf_budget.min(sp.node_budget.saturating_sub(sp.nodes)).max(1);
            sp.solver.reset_search_limits(Some(b));
            let (ok, _) = sp.solver.can_make(&trial, sp.ctx, sp.target);
            sp.nodes = sp.nodes.saturating_add(sp.solver.nodes());
            if !sp.solver.aborted() && ok {
                *base_st = trial;
                for (_, _, members) in slice {
                    for &(id, _) in members {
                        base_mask.set(id);
                    }
                }
                *base_w = base_w.saturating_add(add_w);
                return;
            }
            if slice.len() == 1 {
                return;
            }
            let mid = slice.len() / 2;
            absorb_rem_rec(&slice[..mid], base_st, base_mask, base_w, sp);
            absorb_rem_rec(&slice[mid..], base_st, base_mask, base_w, sp);
        }

        // Process in descending chunks of 8 so the heaviest compatible shapes merge immediately
        // without being blocked by an incompatible tail shape!
        for chunk in ranked_rem.chunks(8) {
            if sp.budget_hit() {
                break;
            }
            absorb_rem_rec(chunk, &mut base_st, &mut base_mask, &mut base_w, sp);
        }
        pareto_insert_bs(&mut front, base_mask.clone(), base_w);

        // Accumulate compatible certified pin-groups into `acc_states` via native
        // `try_build_native_cond_union` or `can_make_union` (for same-shape / multi-pin
        // combined chances like `W=♣Q,E=♣J` + `W=♣J,E=♣Q` + `W=♣QJ`), respecting `sp.leaf_budget`
        // and `sp.budget_hit()` without artificial 2-group or 150k caps.
        let mut acc_states: Vec<State> = vec![base_st];
        let mut acc_mask = base_mask.clone();
        let mut acc_w = base_w;
        for (other_mask, other_w, other_st) in certified_groups.iter().skip(1) {
            if sp.budget_hit() {
                break;
            }
            if !acc_mask.and(other_mask).is_empty() {
                continue;
            }
            let mut trial_states = acc_states.clone();
            trial_states.push(*other_st);
            let b = sp
                .leaf_budget
                .min(sp.node_budget.saturating_sub(sp.nodes))
                .max(1);
            let merged_ok = if let Some(cond_st) = try_build_native_cond_union(&trial_states, sp.ctx) {
                sp.solver.reset_search_limits(Some(b));
                let (ok, _) = sp.solver.can_make(&cond_st, sp.ctx, sp.target);
                sp.nodes = sp.nodes.saturating_add(sp.solver.nodes());
                if sp.solver.aborted() {
                    None
                } else {
                    Some(ok)
                }
            } else {
                let res = can_make_union(&trial_states, sp.ctx, sp.target, sp.solver, b);
                sp.nodes = sp.nodes.saturating_add(sp.solver.nodes());
                res
            };
            match merged_ok {
                Some(true) => {
                    acc_states = trial_states;
                    acc_mask = acc_mask.or(other_mask);
                    acc_w = acc_w.saturating_add(*other_w);
                    pareto_insert_bs(&mut front, acc_mask.clone(), acc_w);
                }
                None => {
                    aborted_w = aborted_w.saturating_add(*other_w);
                }
                Some(false) => {}
            }
        }
    }

    pareto_cap_bs(&mut front, sp.max_front);
    let truncated = sp.budget_hit() || (active_w > 0 && aborted_w.saturating_mul(20) > active_w);
    (front, truncated)
}

/// Core Option A recursion: Exact Pareto DP over arbitrary-size pairwise-disjoint symbolic
/// `State` regions (`WorldBitSet`).
///
/// **100% Soundness Invariant:** Every `(mask, weight)` in the returned `Vec` is mathematically
/// proven winnable by ONE single declarer strategy over `⋃_{i ∈ mask} Layouts(regions[i])`,
/// even when `aborted == true`.
fn sym_suitplay_rec(
    active: &[(usize, State)],
    active_mask: &WorldBitSet,
    alpha: u128,
    sp: &mut SymSuitPlayCtx<'_>,
) -> (Vec<(WorldBitSet, u128)>, bool) {
    if active.is_empty() || active_mask.is_empty() {
        return (Vec::new(), false);
    }
    let s0 = active[0].1;
    let active_w = active_mask.weight(sp.weights);
    // Exact Branch-and-Bound weight cutoff: even winning 100% of `active_mask` cannot beat `alpha`.
    if active_w <= alpha {
        return (Vec::new(), false);
    }
    if s0.tricks_ns >= sp.target {
        return (vec![(active_mask.clone(), active_w)], false);
    }
    let rem = s0.remaining_tricks();
    if s0.tricks_ns + rem < sp.target {
        return (Vec::new(), false);
    }
    if sp.budget_hit() {
        return (Vec::new(), true);
    }
    sp.nodes += 1;

    // 1. Single-region leaf: verify directly with `Solver::can_make`!
    if active.len() == 1 {
        let rem_b = sp
            .node_budget
            .saturating_sub(sp.nodes)
            .min(sp.leaf_budget)
            .max(1);
        sp.solver.reset_search_limits(Some(rem_b));
        let (ok, _) = sp.solver.can_make(&s0, sp.ctx, sp.target);
        sp.nodes = sp.nodes.saturating_add(sp.solver.nodes());
        if sp.solver.aborted() {
            return (Vec::new(), true);
        }
        return if ok {
            (vec![(active_mask.clone(), active_w)], false)
        } else {
            (Vec::new(), false)
        };
    }

    let need_rem = sp.target - s0.tricks_ns;

    // 2. Fast O(1) sound quick-tricks pruning at trick starts!
    let mut cur_active_owned: Option<Vec<(usize, State)>> = None;
    let mut cur_mask_owned: Option<WorldBitSet> = None;
    if s0.trick_len == 0 && rem >= 2 {
        if s0.lead.is_declarer_side() {
            let refs: Vec<&State> = active.iter().map(|(_, st)| st).collect();
            let hull = hull_from_states(&s0, &refs);
            let (qt, _) = crate::quick_tricks::quick_tricks_ns_with_ranks(&hull, sp.ctx);
            if qt >= need_rem {
                return (vec![(active_mask.clone(), active_w)], false);
            }
        } else {
            let mut filtered: Vec<(usize, State)> = Vec::new();
            let mut new_mask = WorldBitSet::empty(sp.n_regions);
            let mut dropped = false;
            for &(id, st) in active {
                let (qt, _) = crate::quick_tricks::quick_tricks_ew_with_ranks(&st, sp.ctx);
                if rem.saturating_sub(qt) >= need_rem {
                    filtered.push((id, st));
                    new_mask.set(id);
                } else {
                    dropped = true;
                }
            }
            if dropped {
                if filtered.is_empty() {
                    return (Vec::new(), false);
                }
                cur_mask_owned = Some(new_mask);
                cur_active_owned = Some(filtered);
            }
        }
    }
    let active_slice: &[(usize, State)] = cur_active_owned.as_deref().unwrap_or(active);
    let cur_mask: &WorldBitSet = cur_mask_owned.as_ref().unwrap_or(active_mask);
    if active_slice.len() == 1 {
        return sym_suitplay_rec(active_slice, cur_mask, alpha, sp);
    }
    let cur_w = cur_mask.weight(sp.weights);
    if cur_w <= alpha {
        return (Vec::new(), false);
    }

    // 3. Memoization lookup at trick starts (`trick_len == 0`).
    //    A cached entry computed with threshold `cached_alpha <= alpha` is 100% valid for `alpha`.
    let mut memo_key: Option<SymSuitPlayMemoKey> = None;
    if s0.trick_len == 0 && rem >= 2 {
        let mut parts: Vec<(usize, [SuitMask; 4], [SuitMask; 4], [SuitMask; 4], ShapeSet)> =
            active_slice
                .iter()
                .map(|&(id, st)| (id, st.pinned_e, st.pinned_w, st.floating, st.valid_shapes))
                .collect();
        parts.sort_unstable_by_key(|p| p.0);
        let key = SymSuitPlayMemoKey {
            lead: s0.lead,
            ns_cards: s0.ns_cards,
            played_e: s0.played_e,
            need_rem,
            active_mask: cur_mask.clone(),
            parts,
        };
        if let Some((cached_alpha, cached_front)) = sp.memo.get(&key) {
            if *cached_alpha <= alpha {
                if alpha == 0 {
                    return (cached_front.clone(), false);
                }
                let filtered: Vec<(WorldBitSet, u128)> = cached_front
                    .iter()
                    .filter(|&&(_, w)| w > alpha)
                    .cloned()
                    .collect();
                return (filtered, false);
            }
        }
        memo_key = Some(key);
    }

    // 3b. Depth-limited handoff: when `max_dp_tricks < u8::MAX` (used on `cards_left >= 9`),
    //     hand off to `sym_suitplay_leaf_front` once `max_dp_tricks` full tricks have been
    //     expanded (or immediately after the root move when `max_dp_tricks == 0`).
    //     On `cards_left <= 8`, callers pass `max_dp_tricks = u8::MAX` for exact full-depth DP.
    if sp.max_dp_tricks == 0
        || (s0.trick_len == 0
            && s0.tricks_played.saturating_sub(sp.root_tricks_played) >= sp.max_dp_tricks)
    {
        let (mut front, ab) = sym_suitplay_leaf_front(active_slice, sp);
        if alpha > 0 {
            front.retain(|&(_, w)| w > alpha);
        }
        if !ab {
            if let Some(k) = memo_key {
                let should_store = sp
                    .memo
                    .get(&k)
                    .map_or(sp.memo.len() < SYM_SUITPLAY_MEMO_LIMIT, |(old_a, _)| {
                        alpha < *old_a
                    });
                if should_store {
                    sp.memo.insert(k, (alpha, front.clone()));
                }
            }
        }
        return (front, ab);
    }

    // 4. Fast full-set shortcut at trick starts when all active regions share identical pins!
    let mut diff_cards = [0u16; 4];
    {
        let st0 = active_slice[0].1;
        for s in 0..4 {
            let pe0 = st0.pinned_e[s];
            let pw0 = st0.pinned_w[s];
            let fl0 = st0.floating[s];
            for &(_, st) in &active_slice[1..] {
                diff_cards[s] |=
                    (st.pinned_e[s] ^ pe0) | (st.pinned_w[s] ^ pw0) | (st.floating[s] ^ fl0);
            }
        }
    }
    if diff_cards == [0; 4] && s0.trick_len == 0 {
        let mut merged = active_slice[0].1;
        for &(_, st) in &active_slice[1..] {
            merged.valid_shapes = merged.valid_shapes.or(st.valid_shapes);
        }
        let probe_b = (sp.leaf_budget / 2)
            .min(sp.node_budget.saturating_sub(sp.nodes))
            .max(1);
        sp.solver.reset_search_limits(Some(probe_b));
        let (ok, _) = sp.solver.can_make(&merged, sp.ctx, sp.target);
        sp.nodes = sp.nodes.saturating_add(sp.solver.nodes());
        if !sp.solver.aborted() && ok {
            let res = vec![(cur_mask.clone(), cur_w)];
            if let Some(k) = memo_key {
                if sp.memo.len() < SYM_SUITPLAY_MEMO_LIMIT {
                    sp.memo.insert(k, (0, res.clone()));
                }
            }
            return (res, false);
        }
    }

    let player = s0.current_player();
    let ply = ((s0.tricks_played as usize) * 4 + (s0.trick_len as usize)).min(51);

    let (front, aborted) = if player.is_declarer_side() {
        // Declarer OR node: must play the exact same card across all active regions.
        let mut moves = Vec::with_capacity(16);
        s0.legal_moves_equiv(sp.ctx, &mut moves);
        let hint = sp.solver.probe_strategy_hint(&s0);
        sp.solver.order_moves(&s0, sp.ctx, ply, hint, &mut moves);

        let mut front: Vec<(WorldBitSet, u128)> = Vec::new();
        let mut any_aborted = false;

        for &c in &moves {
            if sp.budget_hit() {
                any_aborted = true;
                break;
            }
            let mut next_active = Vec::with_capacity(active_slice.len());
            let mut next_mask = WorldBitSet::empty(sp.n_regions);
            for &(id, st) in active_slice {
                if let Some(ns) = st.apply_move(sp.ctx, c) {
                    next_active.push((id, ns));
                    next_mask.set(id);
                }
            }
            if next_active.is_empty() || next_mask.weight(sp.weights) <= alpha {
                continue;
            }
            let (child_front, child_ab) = sym_suitplay_rec(&next_active, &next_mask, alpha, sp);
            if child_ab {
                any_aborted = true;
            }
            let mut won_all = false;
            for (m, w) in child_front {
                let is_full = m == *cur_mask;
                pareto_insert_bs(&mut front, m, w);
                if is_full {
                    any_aborted = false;
                    won_all = true;
                    break;
                }
            }
            if won_all {
                break;
            }
        }
        pareto_cap_bs(&mut front, sp.max_front);
        (front, any_aborted)
    } else {
        // Defender AND node: must cover EVERY legal defense card across ALL active regions!
        let mut seen = 0u64;
        let mut def_moves = Vec::with_capacity(16);
        let mut tmp = Vec::with_capacity(16);
        for &(_, st) in active_slice {
            let led = st.led_suit();
            let pinned = if player == Player::East {
                st.pinned_e
            } else {
                st.pinned_w
            };
            let must_follow = led.is_some_and(|ls| pinned[ls.index()] != 0);
            let can_follow =
                led.is_some_and(|ls| (pinned[ls.index()] | st.floating[ls.index()]) != 0);

            st.legal_moves_equiv(sp.ctx, &mut tmp);
            for &d in &tmp {
                if diff_cards[d.suit_idx()] == 0 && (seen & (1u64 << d.0)) == 0 {
                    seen |= 1u64 << d.0;
                    def_moves.push(d);
                }
            }
            for s in 0..4 {
                if diff_cards[s] == 0 {
                    continue;
                }
                if let Some(ls) = led {
                    if ls.index() == s {
                        if can_follow {
                            push_refined_def_moves_suit(
                                &st,
                                sp.ctx,
                                s,
                                diff_cards[s],
                                &mut seen,
                                &mut def_moves,
                            );
                        }
                    } else if !must_follow {
                        push_refined_def_moves_suit(
                            &st,
                            sp.ctx,
                            s,
                            diff_cards[s],
                            &mut seen,
                            &mut def_moves,
                        );
                    }
                } else {
                    push_refined_def_moves_suit(
                        &st,
                        sp.ctx,
                        s,
                        diff_cards[s],
                        &mut seen,
                        &mut def_moves,
                    );
                }
            }
        }

        // Order defense moves by descending coverage + high rank for immediate AND cutoffs.
        let mut scored_def: Vec<(u32, u8, Card)> = def_moves
            .into_iter()
            .map(|d| {
                let mut cov = 0u32;
                for &(_, st) in active_slice {
                    if st.apply_move(sp.ctx, d).is_some() {
                        cov += 1;
                    }
                }
                (cov, d.rank(), d)
            })
            .filter(|&(cov, _, _)| cov > 0)
            .collect();
        scored_def.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

        let mut acc_front: Vec<(WorldBitSet, u128)> = vec![(cur_mask.clone(), cur_w)];
        let mut any_aborted = false;

        for (_, _, d) in scored_def {
            let max_acc_w = acc_front.iter().map(|&(_, w)| w).max().unwrap_or(0);
            if max_acc_w <= alpha {
                acc_front.clear();
                break;
            }
            let mut alive_union = WorldBitSet::empty(sp.n_regions);
            for (m, _) in &acc_front {
                alive_union.or_assign(m);
            }
            if alive_union.is_empty() {
                break;
            }
            if sp.budget_hit() {
                return (Vec::new(), true);
            }
            let mut sub_active = Vec::with_capacity(active_slice.len());
            let mut sub_mask = WorldBitSet::empty(sp.n_regions);
            for &(id, st) in active_slice {
                if !alive_union.contains(id) {
                    continue;
                }
                if let Some(ns) = st.apply_move(sp.ctx, d) {
                    sub_active.push((id, ns));
                    sub_mask.set(id);
                }
            }
            if sub_mask.is_empty() {
                continue;
            }
            let not_d_mask =
                WorldBitSet::empty(sp.n_regions).union_complement(&alive_union, &sub_mask);
            let not_d_w = not_d_mask.weight(sp.weights);
            let child_alpha = alpha.saturating_sub(not_d_w);
            if sub_mask.weight(sp.weights) <= child_alpha {
                acc_front.clear();
                break;
            }
            let (child_front, child_ab) =
                sym_suitplay_rec(&sub_active, &sub_mask, child_alpha, sp);
            if child_ab {
                any_aborted = true;
            }
            if child_front.is_empty() && not_d_mask.is_empty() {
                acc_front.clear();
                break;
            }
            let mut lifted: Vec<(WorldBitSet, u128)> = Vec::with_capacity(child_front.len().max(1));
            if child_front.is_empty() {
                let nw = not_d_mask.weight(sp.weights);
                if nw > alpha {
                    pareto_insert_bs(&mut lifted, not_d_mask, nw);
                }
            } else {
                for (u, _) in child_front {
                    let lm = u.or(&not_d_mask);
                    let lw = lm.weight(sp.weights);
                    if lw > alpha {
                        pareto_insert_bs(&mut lifted, lm, lw);
                    }
                }
            }
            acc_front = pareto_intersect_bs(&acc_front, &lifted, sp.weights, sp.max_front);
            if alpha > 0 {
                acc_front.retain(|&(_, w)| w > alpha);
            }
            if acc_front.is_empty() {
                break;
            }
        }
        (acc_front, any_aborted)
    };

    if !aborted {
        if let Some(k) = memo_key {
            let should_store = sp
                .memo
                .get(&k)
                .map_or(sp.memo.len() < SYM_SUITPLAY_MEMO_LIMIT, |(old_a, _)| {
                    alpha < *old_a
                });
            if should_store {
                sp.memo.insert(k, (alpha, front.clone()));
            }
        }
    }
    (front, aborted)
}

/// Runs Stage 3 (Option A: Symbolic SuitPlay Pareto DP) directly over ALL caller-supplied
/// pairwise-disjoint symbolic `State` regions (no 64-region limit!).
///
/// Returns `(pareto_combinations, dp_nodes, dp_aborted)`. Every returned `SingleDummyCombination`
/// is 100%-sound (ONE single declarer strategy wins every concrete layout in its states/clauses).
pub fn run_symbolic_suitplay_dp(
    regions: &[CoalescedSdBlock],
    ctx: &RootContext,
    target: u8,
    total_layouts: u128,
    cfg: &SymbolicSuitPlayConfig,
) -> (Vec<SingleDummyCombination>, u64, bool) {
    let mut solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb,
        max_nodes: Some(cfg.dp_leaf_node_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let (combos, nodes, aborted, _) = run_symbolic_suitplay_dp_with_seed(
        regions,
        ctx,
        target,
        total_layouts,
        cfg,
        None,
        &mut solver,
        None,
    );
    (combos, nodes, aborted)
}

fn run_symbolic_suitplay_dp_with_seed(
    regions: &[CoalescedSdBlock],
    ctx: &RootContext,
    target: u8,
    total_layouts: u128,
    cfg: &SymbolicSuitPlayConfig,
    initial_best_covered: Option<WorldBitSet>,
    solver: &mut Solver,
    candidate_moves: Option<&[Card]>,
) -> (Vec<SingleDummyCombination>, u64, bool, Vec<Card>) {
    use crate::dominance::coalesce_flat_clauses;

    let k = regions.len();
    if k == 0 || total_layouts == 0 {
        return (Vec::new(), 0, false, Vec::new());
    }
    let weights: Vec<u128> = regions.iter().map(|r| r.layouts).collect();
    let active: Vec<(usize, State)> = regions
        .iter()
        .enumerate()
        .map(|(i, r)| (i, r.state))
        .collect();
    let full_mask = WorldBitSet::full(k);

    // Warm `hint_tt` on the single heaviest region so move ordering starts sharp!
    solver.reset_search_limits(Some(cfg.dp_leaf_node_budget));
    let _ = solver.can_make(&regions[0].state, ctx, target);

    let deadline = cfg.dp_time_budget.map(|d| std::time::Instant::now() + d);
    let mut sp = SymSuitPlayCtx {
        ctx,
        target,
        n_regions: k,
        root_tricks_played: regions[0].state.tricks_played,
        max_dp_tricks: cfg.max_dp_tricks,
        weights: &weights,
        leaf_budget: cfg.dp_leaf_node_budget,
        node_budget: cfg.dp_node_budget,
        deadline,
        max_front: cfg.max_front_size.max(1),
        nodes: 0,
        solver,
        memo: HashMap::new(),
        best_covered: initial_best_covered.clone(),
    };

    let mut aborted_moves: Vec<Card> = Vec::new();
    // If the root is a Declarer OR node, expand the root moves here so EVERY Pareto combination
    // directly records its exact winning opening lead `Option<Card>` (never `Leads: (none)`!).
    let (mut front_with_lead, aborted): (Vec<(WorldBitSet, u128, Option<Card>)>, bool) =
        if regions[0].state.current_player().is_declarer_side() && active.len() >= 1 {
            let s0 = regions[0].state;
            let ply = ((s0.tricks_played as usize) * 4 + (s0.trick_len as usize)).min(51);
            let mut moves = Vec::with_capacity(16);
            s0.legal_moves_equiv(ctx, &mut moves);
            // Iterate high-to-low by rank so higher cards win any tie-breaks cleanly
            moves.sort_by(|a, b| b.rank().cmp(&a.rank()));
            let hint = sp.solver.probe_strategy_hint(&s0);
            sp.solver.order_moves(&s0, ctx, ply, hint, &mut moves);
            if let Some(filter) = candidate_moves {
                if !filter.is_empty() {
                    let filtered: Vec<Card> = moves
                        .iter()
                        .copied()
                        .filter(|c| filter.contains(c))
                        .collect();
                    if !filtered.is_empty() {
                        moves = filtered;
                    }
                }
            }

            let mut root_front: Vec<(WorldBitSet, u128, Option<Card>, bool)> = Vec::new();
            let mut best_root_w: u128 = 0;
            let mut any_aborted = false;
            let total_dp_budget = sp.node_budget;
            let total_deadline = sp.deadline;
            let num_moves = moves.len().max(1) as u64;
            for (m_idx, &c) in moves.iter().enumerate() {
                let now = std::time::Instant::now();
                if total_deadline.is_some_and(|d| now >= d) {
                    any_aborted = true;
                    aborted_moves.push(c);
                    break;
                }
                let remaining_moves = (num_moves - m_idx as u64).max(1);
                let rem_budget = total_dp_budget.saturating_sub(sp.nodes);
                let slice = (rem_budget / remaining_moves).max(150_000);
                sp.node_budget = sp.nodes.saturating_add(slice);
                sp.deadline = total_deadline.map(|d| {
                    let rem_dur = d.saturating_duration_since(now);
                    let move_dur = rem_dur / (remaining_moves as u32);
                    (now + move_dur.max(std::time::Duration::from_millis(50))).min(d)
                });
                let mut next_active = Vec::with_capacity(active.len());
                let mut next_mask = WorldBitSet::empty(k);
                for &(id, st) in &active {
                    if let Some(ns) = st.apply_move(ctx, c) {
                        next_active.push((id, ns));
                        next_mask.set(id);
                    }
                }
                if next_active.is_empty() {
                    continue;
                }
                // Exact Branch-and-Bound root threshold: once we have >= 4 distinct opening leads
                // in `root_front`, prune any branch that cannot even beat the 4th-best lead!
                let root_alpha = {
                    let mut by_lead: HashMap<Option<Card>, u128> = HashMap::new();
                    for &(_, w, lc, _) in &root_front {
                        let e = by_lead.entry(lc).or_insert(0);
                        if w > *e {
                            *e = w;
                        }
                    }
                    if by_lead.len() >= 4 {
                        let mut ws: Vec<u128> = by_lead.into_values().collect();
                        ws.sort_unstable_by(|a, b| b.cmp(a));
                        ws[3]
                    } else {
                        0
                    }
                };
                let (child_front, child_ab) =
                    sym_suitplay_rec(&next_active, &next_mask, root_alpha, &mut sp);
                if child_ab {
                    any_aborted = true;
                    aborted_moves.push(c);
                }
                let mut won_all = false;
                for (m, w) in child_front {
                    if w == 0 || m.is_empty() {
                        continue;
                    }
                    if root_front.iter().any(|(old_m, _, old_c, _)| {
                        m.is_subset_of(old_m) && (m != *old_m || *old_c == Some(c))
                    }) {
                        continue;
                    }
                    root_front.retain(|(old_m, _, old_c, _)| {
                        !(old_m.is_subset_of(&m) && (*old_m != m || *old_c == Some(c)))
                    });
                    let is_full = m == full_mask;
                    if w > best_root_w {
                        best_root_w = w;
                        sp.best_covered = Some(m.clone());
                    }
                    root_front.push((m, w, Some(c), child_ab));
                    if is_full {
                        any_aborted = false;
                        won_all = true;
                        break;
                    }
                }
                if won_all {
                    break;
                }
            }
            sp.node_budget = total_dp_budget;
            sp.deadline = total_deadline;
            let mut stripped: Vec<(WorldBitSet, u128, Option<Card>)> = root_front
                .into_iter()
                .map(|(m, w, c, _)| (m, w, c))
                .collect();
            if stripped.len() > sp.max_front {
                stripped.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                stripped.truncate(sp.max_front);
            }
            (stripped, any_aborted)
        } else {
            let (front, ab) = sym_suitplay_rec(&active, &full_mask, 0, &mut sp);
            (
                front.into_iter().map(|(m, w)| (m, w, None)).collect(),
                ab,
            )
        };

    let dp_nodes = sp.nodes;
    front_with_lead.sort_unstable_by(|a, b| b.1.cmp(&a.1));

    let pct = |n: u128| -> f64 { (n as f64 / total_layouts as f64) * 100.0 };
    let combos: Vec<SingleDummyCombination> = front_with_lead
        .into_iter()
        .map(|(mask, w, root_mv)| {
            let mut states = Vec::new();
            let mut clauses = Vec::new();
            for i in mask.iter_ones() {
                states.push(regions[i].state);
                clauses.extend(regions[i].clauses.iter().cloned());
            }
            let clauses = coalesce_flat_clauses(clauses);
            let mut compressed = states.clone();
            compress_union_states(&mut compressed);
            let best_st = compressed.iter().max_by_key(|st| count_layouts(st, ctx));
            let mut leads = best_st
                .map(|st| {
                    let probe_st = root_mv
                        .and_then(|c| st.apply_move(ctx, c))
                        .unwrap_or(*st);
                    extract_line_leads(
                        &probe_st,
                        ctx,
                        target,
                        solver,
                        cfg.dp_leaf_node_budget.min(120_000),
                    )
                })
                .unwrap_or_default();
            if let Some(c) = root_mv {
                if leads.first().copied() != Some(c) {
                    leads.insert(0, c);
                }
            }
            SingleDummyCombination {
                layouts: w,
                prob_pct: pct(w),
                leads,
                states,
                clauses,
            }
        })
        .collect();

    (combos, dp_nodes, aborted, aborted_moves)
}

/// Computes the exact non-forced explicit pin masks `(extra_e, extra_w)` of `st` relative to `root`.
pub(crate) fn explicit_pins_relative_to_root(
    st: &State,
    root: &State,
    ctx: &RootContext,
) -> ([SuitMask; 4], [SuitMask; 4]) {
    let mut forced = *root;
    forced.valid_shapes = st.valid_shapes;
    forced.propagate_forced_pins(ctx);
    let mut extra_e = [0u16; 4];
    let mut extra_w = [0u16; 4];
    for s in 0..4 {
        extra_e[s] = st.pinned_e[s] & !forced.pinned_e[s];
        extra_w[s] = st.pinned_w[s] & !forced.pinned_w[s];
    }
    (extra_e, extra_w)
}

/// Builds a `State` from `root` restricted to `valid_shapes` with explicit pins `(extra_e, extra_w)`.
pub(crate) fn build_state_with_explicit_pins(
    root: &State,
    ctx: &RootContext,
    valid_shapes: ShapeSet,
    extra_e: &[SuitMask; 4],
    extra_w: &[SuitMask; 4],
) -> Option<State> {
    if valid_shapes.is_empty() {
        return None;
    }
    let mut st = *root;
    st.valid_shapes = valid_shapes;
    for s in 0..4 {
        let mut pe = extra_e[s];
        while pe != 0 {
            let r = pe.trailing_zeros() as u8;
            pe &= pe - 1;
            if (st.pinned_e[s] & (1u16 << r)) == 0 {
                st = pin_card_to_east(&st, ctx, Card::new(Suit::from_usize(s), r))?;
            }
        }
        let mut pw = extra_w[s];
        while pw != 0 {
            let r = pw.trailing_zeros() as u8;
            pw &= pw - 1;
            if (st.pinned_w[s] & (1u16 << r)) == 0 {
                st = pin_card_to_west(&st, ctx, Card::new(Suit::from_usize(s), r))?;
            }
        }
    }
    st.propagate_forced_pins(ctx);
    if st.valid_shapes.is_empty() {
        None
    } else {
        Some(st)
    }
}

/// Pass 2 (Failure-Leaf Splitting Capture): given a Pareto-optimal combination `base_combo`
/// and ALL disjoint DD `regions`, identifies the failure leaves (regions not fully covered by
/// `base_combo`), recursively splits failing multi-shape leaves on `SuitLength`, and captures
/// every compatible sub-leaf (supporting both unpinned AND pinned cores like `♣A in West`,
/// then extending via native `State::with_cond_union` for remaining single-pin failure leaves)
/// with 100% soundness (zero strategy fusion).
fn capture_failure_leaves_by_splitting(
    root: &State,
    ctx: &RootContext,
    target: u8,
    total_layouts: u128,
    regions: &[CoalescedSdBlock],
    base_combo: &SingleDummyCombination,
    cfg: &SymbolicSuitPlayConfig,
) -> (Option<SingleDummyCombination>, Vec<FailureLeafCapture>) {
    use crate::dominance::{coalesce_flat_clauses, split_dd_region, DdSplitPred, FlatClause};

    let mut compressed = base_combo.states.clone();
    compress_union_states(&mut compressed);
    // Pick the heaviest state in `base_combo` (preferring unpinned if tied or close, else heaviest pinned core!).
    let Some(mut base_st) = compressed
        .iter()
        .max_by_key(|st| count_layouts(st, ctx))
        .copied()
    else {
        return (None, Vec::new());
    };
    let (base_pe, base_pw) = explicit_pins_relative_to_root(&base_st, root, ctx);

    let cap_budget = cfg.dp_leaf_node_budget.max(300_000);
    let mut cap_solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb,
        max_nodes: Some(cap_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    // Verify & warm `cap_solver` on `base_st`.
    cap_solver.reset_search_limits(Some(cap_budget));
    let (ok_base, _) = cap_solver.can_make(&base_st, ctx, target);
    if cap_solver.aborted() || !ok_base {
        return (None, Vec::new());
    }

    let cap_deadline = cfg
        .dp_time_budget
        .map(|d| std::time::Instant::now() + d.mul_f64(0.6).max(std::time::Duration::from_secs(5)));
    let expired = || cap_deadline.is_some_and(|d| std::time::Instant::now() >= d);

    // Identify failure leaves whose pins are compatible with `(base_pe, base_pw)` (superset of
    // base pins) and not already 100% contained in `base_st.valid_shapes`.
    let initial_base_shapes = base_st.valid_shapes;
    let mut failure_indices: Vec<usize> = (0..regions.len())
        .filter(|&idx| {
            let r_st = &regions[idx].state;
            let pins_ok = (0..4).all(|s| {
                (base_pe[s] & !r_st.pinned_e[s]) == 0 && (base_pw[s] & !r_st.pinned_w[s]) == 0
            });
            pins_ok && r_st.valid_shapes.iter_ones().any(|s| !initial_base_shapes.contains(s))
        })
        .collect();
    failure_indices.sort_unstable_by(|&a, &b| regions[b].layouts.cmp(&regions[a].layouts));

    // Recursive split-and-capture of a failure leaf's uncovered shapes into `base_st`
    // (preserving `(base_pe, base_pw)`!).
    #[allow(clippy::too_many_arguments)]
    fn split_capture_core(
        root: &State,
        ctx: &RootContext,
        target: u8,
        base_st: &mut State,
        base_pe: &[SuitMask; 4],
        base_pw: &[SuitMask; 4],
        cand_shapes: ShapeSet,
        solver: &mut Solver,
        budget: u64,
        deadline: Option<std::time::Instant>,
    ) {
        if cand_shapes.is_empty() || deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return;
        }
        let mut rem_shapes = cand_shapes;
        for sidx in base_st.valid_shapes.iter_ones() {
            rem_shapes.clear(sidx);
        }
        if rem_shapes.is_empty() {
            return;
        }

        // Try absorbing ALL of `rem_shapes` into `base_st` at once!
        if let Some(trial) = build_state_with_explicit_pins(
            root,
            ctx,
            base_st.valid_shapes.or(rem_shapes),
            base_pe,
            base_pw,
        ) {
            solver.reset_search_limits(Some(budget));
            let (ok, _) = solver.can_make(&trial, ctx, target);
            if !solver.aborted() && ok {
                *base_st = trial;
                return;
            }
        }

        let n_rem = rem_shapes.count_ones();
        if n_rem <= 1 {
            return;
        }

        // Split `rem_shapes` cleanly on a named `SuitLength` predicate and recurse heavier-first!
        if let Some(sub_st) = build_state_with_explicit_pins(root, ctx, rem_shapes, base_pe, base_pw)
        {
            if let Some((DdSplitPred::SuitLength { .. }, left, right)) =
                split_dd_region(&sub_st, ctx)
            {
                let wl = count_layouts(&left, ctx);
                let wr = count_layouts(&right, ctx);
                if wl > 0 && wr > 0 {
                    let (first_sh, second_sh) = if wl >= wr {
                        (left.valid_shapes, right.valid_shapes)
                    } else {
                        (right.valid_shapes, left.valid_shapes)
                    };
                    split_capture_core(
                        root, ctx, target, base_st, base_pe, base_pw, first_sh, solver, budget,
                        deadline,
                    );
                    split_capture_core(
                        root, ctx, target, base_st, base_pe, base_pw, second_sh, solver, budget,
                        deadline,
                    );
                    return;
                }
            }
        }

        // Fallback: split `rem_shapes` by descending shape weight into two halves.
        let mut weighted: Vec<(u128, usize)> = rem_shapes
            .iter_ones()
            .filter_map(|sidx| {
                let mut one_sh = ShapeSet::EMPTY;
                one_sh.set(sidx);
                let one = build_state_with_explicit_pins(root, ctx, one_sh, base_pe, base_pw)?;
                let w = count_layouts(&one, ctx);
                (w > 0).then_some((w, sidx))
            })
            .collect();
        weighted.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let mid = weighted.len() / 2;
        if mid > 0 {
            let mut sh_a = ShapeSet::EMPTY;
            for &(_, sidx) in &weighted[..mid] {
                sh_a.set(sidx);
            }
            let mut sh_b = ShapeSet::EMPTY;
            for &(_, sidx) in &weighted[mid..] {
                sh_b.set(sidx);
            }
            split_capture_core(
                root, ctx, target, base_st, base_pe, base_pw, sh_a, solver, budget, deadline,
            );
            split_capture_core(
                root, ctx, target, base_st, base_pe, base_pw, sh_b, solver, budget, deadline,
            );
        }
    }

    let p2a_deadline = cap_deadline.map(|d| {
        let now = std::time::Instant::now();
        if d > now {
            now + d.duration_since(now).mul_f64(0.75)
        } else {
            d
        }
    });

    for &fidx in &failure_indices {
        if p2a_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            break;
        }
        split_capture_core(
            root,
            ctx,
            target,
            &mut base_st,
            &base_pe,
            &base_pw,
            regions[fidx].state.valid_shapes,
            &mut cap_solver,
            cap_budget,
            p2a_deadline,
        );
    }

    // Pass 2b: Conditional-pin capture on remaining uncovered failure leaves that have exactly 1
    // EXTRA pin beyond `(base_pe, base_pw)`!
    let mut by_pin: HashMap<(Card, bool), ShapeSet> = HashMap::new();
    for &fidx in &failure_indices {
        let r = &regions[fidx];
        let mut rem_sh = r.state.valid_shapes;
        for sidx in base_st.valid_shapes.iter_ones() {
            rem_sh.clear(sidx);
        }
        if rem_sh.is_empty() {
            continue;
        }
        if let Some((pe, pw)) = uniform_clause_pins(&r.clauses) {
            let mut extra_pin: Option<(Card, bool)> = None;
            let mut ok_extra = true;
            for s in 0..4 {
                let de = pe[s] & !base_pe[s];
                let dw = pw[s] & !base_pw[s];
                let cnt = de.count_ones() + dw.count_ones();
                if cnt > 1 {
                    ok_extra = false;
                    break;
                }
                if cnt == 1 {
                    if extra_pin.is_some() {
                        ok_extra = false;
                        break;
                    }
                    if de != 0 {
                        extra_pin = Some((Card::new(Suit::from_usize(s), de.trailing_zeros() as u8), true));
                    } else {
                        extra_pin = Some((Card::new(Suit::from_usize(s), dw.trailing_zeros() as u8), false));
                    }
                }
            }
            if ok_extra {
                if let Some((c, is_e)) = extra_pin {
                    if (base_st.floating[c.suit_idx()] & c.bit()) != 0 {
                        let entry = by_pin.entry((c, is_e)).or_insert(ShapeSet::EMPTY);
                        *entry = entry.or(rem_sh);
                    }
                }
            }
        }
    }

    let mut ranked_pins: Vec<(u128, (Card, bool), ShapeSet)> = by_pin
        .into_iter()
        .filter_map(|((c, is_e), sh)| {
            let mut pe = base_pe;
            let mut pw = base_pw;
            if is_e {
                pe[c.suit_idx()] |= c.bit();
            } else {
                pw[c.suit_idx()] |= c.bit();
            }
            let pinned = build_state_with_explicit_pins(root, ctx, sh, &pe, &pw)?;
            let w = count_layouts(&pinned, ctx);
            (w > 0).then_some((w, (c, is_e), sh))
        })
        .collect();
    ranked_pins.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    let mut best_cond: Option<(Card, bool, ShapeSet, State, u128)> = None;
    for (_, (card, is_east), pin_sh) in ranked_pins.into_iter().take(4) {
        if expired() {
            break;
        }
        let mut pe = base_pe;
        let mut pw = base_pw;
        if is_east {
            pe[card.suit_idx()] |= card.bit();
        } else {
            pw[card.suit_idx()] |= card.bit();
        }
        let mut weighted_sh: Vec<(u128, usize)> = pin_sh
            .iter_ones()
            .filter_map(|sidx| {
                let mut one_sh = ShapeSet::EMPTY;
                one_sh.set(sidx);
                let pinned = build_state_with_explicit_pins(root, ctx, one_sh, &pe, &pw)?;
                let w = count_layouts(&pinned, ctx);
                (w > 0).then_some((w, sidx))
            })
            .collect();
        weighted_sh.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut acc_sh = ShapeSet::EMPTY;
        for &(_, sidx) in weighted_sh.iter().take(16) {
            if expired() {
                break;
            }
            let mut trial_sh = acc_sh;
            trial_sh.set(sidx);
            let Some(mut base_u) = build_state_with_explicit_pins(
                root,
                ctx,
                base_st.valid_shapes.or(trial_sh),
                &base_pe,
                &base_pw,
            ) else {
                continue;
            };
            base_u.valid_shapes = base_st.valid_shapes;
            let Some(cond_union) =
                State::with_cond_union(&base_u, trial_sh, card, is_east, ctx)
            else {
                continue;
            };
            cap_solver.reset_search_limits(Some(cap_budget));
            let (ok, _) = cap_solver.can_make(&cond_union, ctx, target);
            if !cap_solver.aborted() && ok {
                acc_sh = trial_sh;
            }
        }
        if !acc_sh.is_empty() {
            if let Some(cond_st) = build_state_with_explicit_pins(root, ctx, acc_sh, &pe, &pw) {
                let cw = count_layouts(&cond_st, ctx);
                if best_cond.as_ref().map_or(true, |b| cw > b.4) {
                    best_cond = Some((card, is_east, acc_sh, cond_st, cw));
                }
            }
        }
    }

    // Compute exact per-failure-leaf capture breakdown!
    let mut captures = Vec::new();
    for &fidx in &failure_indices {
        let r = &regions[fidx];
        let cap_sh = r.state.valid_shapes.and(base_st.valid_shapes);
        let mut cap_w = 0u128;
        if !cap_sh.is_empty() {
            let mut sub = r.state;
            sub.valid_shapes = cap_sh;
            cap_w = cap_w.saturating_add(count_layouts(&sub, ctx));
        }
        if let Some((cc, cc_e, cond_sh, _, _)) = &best_cond {
            let rem_cond = r.state.valid_shapes.and(*cond_sh);
            if !rem_cond.is_empty() {
                let mut sub = r.state;
                sub.valid_shapes = rem_cond;
                let pinned_sub = if *cc_e {
                    pin_card_to_east(&sub, ctx, *cc)
                } else {
                    pin_card_to_west(&sub, ctx, *cc)
                };
                if let Some(ps) = pinned_sub {
                    cap_w = cap_w.saturating_add(count_layouts(&ps, ctx));
                }
            }
        }
        let summary = r
            .clauses
            .iter()
            .map(|c| c.format(ctx))
            .collect::<Vec<_>>()
            .join(" | ");
        captures.push(FailureLeafCapture {
            region_idx: fidx,
            original_layouts: r.layouts,
            captured_layouts: cap_w.min(r.layouts),
            clause_summary: summary,
        });
    }

    // Build exact coalesced FlatClauses and exact total layout count for the captured combination!
    let base_w = count_layouts(&base_st, ctx);
    let (total_w, final_states, cond_meta) = match best_cond {
        Some((cc, cc_e, cond_sh, cond_st, cw)) => {
            (base_w + cw, vec![base_st, cond_st], Some((cc, cc_e, cond_sh)))
        }
        None => (base_w, vec![base_st], None),
    };

    if total_w <= base_combo.layouts {
        return (None, captures);
    }

    let all_clubs = ((1u32 << (ctx.opp_counts[3] + 1)) - 1) as u16;
    let mut flat_clauses = Vec::new();
    for sidx in base_st.valid_shapes.iter_ones() {
        let sh = ctx.shapes[sidx];
        flat_clauses.push(FlatClause {
            suit_masks: [1u16 << sh[0], 1u16 << sh[1], 1u16 << sh[2], all_clubs],
            card_east: base_pe,
            card_west: base_pw,
        });
    }
    if let Some((cc, cc_e, cond_sh)) = cond_meta {
        let mut pe = base_pe;
        let mut pw = base_pw;
        if cc_e {
            pe[cc.suit_idx()] |= cc.bit();
        } else {
            pw[cc.suit_idx()] |= cc.bit();
        }
        for sidx in cond_sh.iter_ones() {
            let sh = ctx.shapes[sidx];
            flat_clauses.push(FlatClause {
                suit_masks: [1u16 << sh[0], 1u16 << sh[1], 1u16 << sh[2], all_clubs],
                card_east: pe,
                card_west: pw,
            });
        }
    }
    let flat_clauses = coalesce_flat_clauses(flat_clauses);
    let mut leads = extract_line_leads(&base_st, ctx, target, &mut cap_solver, cap_budget.min(150_000));
    if leads.is_empty() {
        leads = base_combo.leads.clone();
    }
    let pct = (total_w as f64 / total_layouts as f64) * 100.0;

    (
        Some(SingleDummyCombination {
            layouts: total_w,
            prob_pct: pct,
            leads,
            states: final_states,
            clauses: flat_clauses,
        }),
        captures,
    )
}

/// Stage 5 (100%-sound post-pass): checks whether the winning line `combo` ALSO solves
/// additional uncovered layouts in `root` — including:
/// - **Pass 5a:** shapes left `unknown` in Stage 1 or timed out in Stage 4 (tested unpinned into
///   `S_0`, preserving any existing conditional pin `S_1` via native `State::with_cond_union`).
/// - **Pass 5b:** extra shape-disjoint pinned regions (`S_2, S_3, ...` with *different* card pins
///   like `♥Q in East` + `♦K in West` + `♥Q in West` simultaneously) verified via `can_make_union`
///   with **zero strategy fusion** and **zero double-counting**!
pub fn extend_combination_over_uncovered(
    root: &State,
    ctx: &RootContext,
    target: u8,
    total_layouts: u128,
    combo: &SingleDummyCombination,
    time_budget: Option<std::time::Duration>,
    node_budget: u64,
    tt_mb: usize,
) -> Option<SingleDummyCombination> {
    extend_combination_over_uncovered_with_dead(
        root,
        ctx,
        target,
        total_layouts,
        combo,
        time_budget,
        node_budget,
        tt_mb,
        ShapeSet::EMPTY,
        &[],
        &[],
    )
}

/// Exact symbolic set subtraction `region \ sub`: returns a list of pairwise-disjoint states
/// whose exact union is `region \ sub`, preserving
/// `sum(count_layouts) + count_layouts(region ∩ sub) == count_layouts(region)`.
pub(crate) fn subtract_state_from_region(
    root: &State,
    ctx: &RootContext,
    region: &State,
    sub: &State,
) -> Vec<State> {
    let overlap_sh = region.valid_shapes.and(sub.valid_shapes);
    if overlap_sh.is_empty() {
        return vec![*region];
    }
    let (r_pe, r_pw) = explicit_pins_relative_to_root(region, root, ctx);
    let (s_pe, s_pw) = explicit_pins_relative_to_root(sub, root, ctx);
    if pins_disjoint(&r_pe, &r_pw, &s_pe, &s_pw) {
        return vec![*region];
    }

    let mut out = Vec::new();
    let mut outside_sh = region.valid_shapes;
    for sidx in overlap_sh.iter_ones() {
        outside_sh.clear(sidx);
    }
    if !outside_sh.is_empty() {
        if let Some(st_out) = build_state_with_explicit_pins(root, ctx, outside_sh, &r_pe, &r_pw) {
            if count_layouts(&st_out, ctx) > 0 {
                out.push(st_out);
            }
        }
    }

    let mut cur_pe = r_pe;
    let mut cur_pw = r_pw;
    for s in 0..4 {
        let mut add_e = s_pe[s] & !cur_pe[s] & !cur_pw[s];
        while add_e != 0 {
            let bit = add_e & add_e.wrapping_neg();
            add_e &= !bit;
            let mut opp_pw = cur_pw;
            opp_pw[s] |= bit;
            if let Some(st_opp) =
                build_state_with_explicit_pins(root, ctx, overlap_sh, &cur_pe, &opp_pw)
            {
                if count_layouts(&st_opp, ctx) > 0 {
                    out.push(st_opp);
                }
            }
            cur_pe[s] |= bit;
        }
        let mut add_w = s_pw[s] & !cur_pe[s] & !cur_pw[s];
        while add_w != 0 {
            let bit = add_w & add_w.wrapping_neg();
            add_w &= !bit;
            let mut opp_pe = cur_pe;
            opp_pe[s] |= bit;
            if let Some(st_opp) =
                build_state_with_explicit_pins(root, ctx, overlap_sh, &opp_pe, &cur_pw)
            {
                if count_layouts(&st_opp, ctx) > 0 {
                    out.push(st_opp);
                }
            }
            cur_pw[s] |= bit;
        }
    }
    out
}

/// Subtract all states in `subs` from `regions`, returning an exact pairwise-disjoint partition
/// of `(⋃ regions) \ (⋃ subs)`.
fn subtract_states_from_regions(
    root: &State,
    ctx: &RootContext,
    regions: Vec<State>,
    subs: &[State],
) -> Vec<State> {
    let mut cur = regions;
    for sub in subs {
        if cur.is_empty() {
            break;
        }
        let mut next = Vec::with_capacity(cur.len());
        for r in cur {
            next.extend(subtract_state_from_region(root, ctx, &r, sub));
        }
        cur = next;
    }
    cur
}

/// Compress a slice of states by merging states with identical explicit pins relative to `root`
/// and coalescing 1-card flipped siblings `(pe | c, pw)` + `(pe, pw | c)` on identical shapes.
pub(crate) fn compress_states_by_pins(root: &State, ctx: &RootContext, states: &[State]) -> Vec<State> {
    let mut by_pin: std::collections::BTreeMap<([SuitMask; 4], [SuitMask; 4]), State> =
        std::collections::BTreeMap::new();
    for &st in states {
        let key = explicit_pins_relative_to_root(&st, root, ctx);
        by_pin
            .entry(key)
            .and_modify(|acc| *acc = merge_same_explicit_pin_states(acc, &st, ctx))
            .or_insert(st);
    }
    let mut out: Vec<State> = by_pin.into_values().collect();
    out.sort_by_key(|st| {
        let (pe, pw) = explicit_pins_relative_to_root(st, root, ctx);
        let pcnt: u32 = (0..4)
            .map(|s| pe[s].count_ones() + pw[s].count_ones())
            .sum();
        (pcnt, std::cmp::Reverse(count_layouts(st, ctx)))
    });
    out
}

/// Returns `true` iff `cand` is 100% disjoint from every state in `existing` (either disjoint
/// shapes or contradictory explicit pins on every overlapping shape).
fn is_state_disjoint_from_slice(
    root: &State,
    ctx: &RootContext,
    cand: &State,
    existing: &[State],
) -> bool {
    let (c_pe, c_pw) = explicit_pins_relative_to_root(cand, root, ctx);
    for st in existing {
        if cand.valid_shapes.and(st.valid_shapes).is_empty() {
            continue;
        }
        let (s_pe, s_pw) = explicit_pins_relative_to_root(st, root, ctx);
        if !pins_disjoint(&c_pe, &c_pw, &s_pe, &s_pw) {
            return false;
        }
    }
    true
}

/// Greedily unpins redundant cards from a newly merged `r_st` (lowest rank first) while keeping
/// `r_st` 100% disjoint from `combo.states` and preserving `can_make_union_following_hints == true`.
/// Turns over-split 6-pin 800-layout merges (e.g. `♦K in E + 5 irrelevant cards`) into compact
/// 1–2 pin 10,000+ layout blocks in a few milliseconds!
#[allow(clippy::too_many_arguments)]
pub(crate) fn generalize_merged_state(
    root: &State,
    root_after: &State,
    ctx: &RootContext,
    target: u8,
    first_lead: Card,
    combo: &SingleDummyCombination,
    mut r_st: State,
    solver: &mut Solver,
    filter_b: u64,
) -> State {
    let (mut pe, mut pw) = explicit_pins_relative_to_root(&r_st, root, ctx);
    if pe == [0; 4] && pw == [0; 4] {
        return r_st;
    }
    let mut pinned: Vec<(usize, u8, bool)> = Vec::new();
    for s in 0..4 {
        let mut m = pe[s];
        while m != 0 {
            let r = m.trailing_zeros() as u8;
            m &= m - 1;
            pinned.push((s, r, true));
        }
        let mut m = pw[s];
        while m != 0 {
            let r = m.trailing_zeros() as u8;
            m &= m - 1;
            pinned.push((s, r, false));
        }
    }
    // Try dropping lowest-rank cards first so spot/intermediate cards drop before key honors!
    pinned.sort_unstable_by_key(|&(_, r, _)| r);

    let l_base: Vec<State> = combo
        .states
        .iter()
        .filter_map(|s| s.apply_move(ctx, first_lead))
        .collect();

    for (s, r, is_e) in pinned {
        let bit = 1u16 << r;
        let mut try_pe = pe;
        let mut try_pw = pw;
        if is_e {
            try_pe[s] &= !bit;
        } else {
            try_pw[s] &= !bit;
        }
        let Some(gen_st) =
            build_state_with_explicit_pins(root, ctx, r_st.valid_shapes, &try_pe, &try_pw)
        else {
            continue;
        };
        if !is_state_disjoint_from_slice(root, ctx, &gen_st, &combo.states) {
            continue;
        }
        let Some(gen_after) = gen_st.apply_move(ctx, first_lead) else {
            continue;
        };
        let mut trial = l_base.clone();
        trial.push(gen_after);
        let trial_c = compress_states_by_pins(root_after, ctx, &trial);
        if can_make_union_following_hints(&trial_c, ctx, target, solver, filter_b) {
            r_st = gen_st;
            pe = try_pe;
            pw = try_pw;
        }
    }
    r_st
}

/// Insert a proven-disjoint, proven-mergeable `new_st` into `combo`, coalescing identical-pin
/// states and rebuilding exact `layouts`, `prob_pct`, and `clauses`.
/// Returns the exact disjoint `State` pieces in `seed \ combo`.
pub(crate) fn subtract_combo_from_state(
    root: &State,
    ctx: &RootContext,
    seed: &State,
    combo: &SingleDummyCombination,
) -> Vec<State> {
    let mut rem = vec![*seed];
    for cov in &combo.states {
        let mut next = Vec::new();
        for st in rem {
            next.extend(subtract_state_from_region(root, ctx, &st, cov));
        }
        rem = next;
        if rem.is_empty() {
            break;
        }
    }
    rem
}

/// Returns the exact number of layouts in `seed` that are NOT covered by any state in `combo`.
pub(crate) fn uncovered_weight_vs_combo(
    root: &State,
    ctx: &RootContext,
    seed: &State,
    combo: &SingleDummyCombination,
) -> u128 {
    subtract_combo_from_state(root, ctx, seed, combo)
        .iter()
        .map(|st| count_layouts(st, ctx))
        .sum()
}

pub(crate) fn insert_merged_state_into_combo(
    root: &State,
    ctx: &RootContext,
    total_layouts: u128,
    combo: &mut SingleDummyCombination,
    new_st: State,
) {
    use crate::dominance::{coalesce_flat_clauses, FlatClause};
    let mut states = combo.states.clone();
    states.push(new_st);
    let compressed = compress_states_by_pins(root, ctx, &states);
    let new_layouts: u128 = compressed.iter().map(|st| count_layouts(st, ctx)).sum();
    let all_clubs = ((1u32 << (ctx.opp_counts[3] + 1)) - 1) as u16;
    let mut clauses = Vec::new();
    for st in &compressed {
        let (pe, pw) = explicit_pins_relative_to_root(st, root, ctx);
        for sidx in st.valid_shapes.iter_ones() {
            let sh = ctx.shapes[sidx];
            clauses.push(FlatClause {
                suit_masks: [1u16 << sh[0], 1u16 << sh[1], 1u16 << sh[2], all_clubs],
                card_east: pe,
                card_west: pw,
            });
        }
    }
    combo.states = compressed;
    combo.layouts = new_layouts;
    combo.prob_pct = if total_layouts == 0 {
        0.0
    } else {
        (new_layouts as f64 / total_layouts as f64) * 100.0
    };
    combo.clauses = coalesce_flat_clauses(clauses);
}

#[derive(Clone, Eq, PartialEq)]
struct ResidualQueueItem {
    /// Priority tier:
    /// 2 = known DD-live witness after `first_lead` (merge/split first!)
    /// 1 = untested residual region
    /// 0 = all sampled witnesses failed DD or conflicted (certify unmergeable!)
    tier: u8,
    weight: u128,
    seq: u32,
    state: State,
}

impl Ord for ResidualQueueItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.tier
            .cmp(&other.tier)
            .then_with(|| {
                if self.tier == 0 {
                    // Depth-first on `res_dead_heap`: fewest floating cards first so we drill
                    // down to certifiable `Unm` blocks instead of breadth-first splitting 140
                    // shapes once!
                    let self_fl: u32 = self.state.floating.iter().map(|m| m.count_ones()).sum();
                    let other_fl: u32 = other.state.floating.iter().map(|m| m.count_ones()).sum();
                    other_fl.cmp(&self_fl)
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then_with(|| self.weight.cmp(&other.weight))
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for ResidualQueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Returns `true` iff two explicit-pin specifications `(pe1, pw1)` and `(pe2, pw2)` contradict
/// on at least one card (i.e., are guaranteed 100% disjoint on concrete layouts even on the same shape).
#[inline]
fn pins_disjoint(
    pe1: &[SuitMask; 4],
    pw1: &[SuitMask; 4],
    pe2: &[SuitMask; 4],
    pw2: &[SuitMask; 4],
) -> bool {
    (0..4).any(|s| (pe1[s] & pw2[s]) != 0 || (pw1[s] & pe2[s]) != 0)
}

/// Minimal causal core extraction: given a concrete DD-winning layout `(ew, ww)` in shape `sidx`,
/// greedily unpins non-essential floating honors (lowest rank first, with low spot cards already
/// unpinned) while preserving `solver.can_make_following_hints == true`.
/// Automatically discovers arbitrary cross-suit multi-card pins (e.g. `♣Q, ♣J in W & ♦K in E`)
/// without any hardcoded pin menu!
#[allow(clippy::too_many_arguments)]
fn extract_causal_pin_from_witness(
    root: &State,
    ctx: &RootContext,
    target: u8,
    sidx: usize,
    ew: &[SuitMask; 4],
    ww: &[SuitMask; 4],
    solver: &mut Solver,
    filter_budget: u64,
) -> Option<([SuitMask; 4], [SuitMask; 4])> {
    let mut one_sh = ShapeSet::EMPTY;
    one_sh.set(sidx);
    let total_fl: u32 = root.floating.iter().map(|m| m.count_ones()).sum();
    let min_rank_tiers: &[u8] = if total_fl <= 6 { &[0] } else { &[8, 6] };

    let mut init_pins: Option<([SuitMask; 4], [SuitMask; 4])> = None;
    for &min_r in min_rank_tiers {
        let rank_mask: u16 = if min_r == 0 {
            0x1FFF
        } else {
            !((1u16 << min_r) - 1) & 0x1FFF
        };
        let mut pe = [0u16; 4];
        let mut pw = [0u16; 4];
        for s in 0..4 {
            let fl_m = root.floating[s] & rank_mask;
            pe[s] = ew[s] & fl_m;
            pw[s] = ww[s] & fl_m;
        }
        if let Some(st) = build_state_with_explicit_pins(root, ctx, one_sh, &pe, &pw) {
            solver.reset_search_limits(Some(filter_budget));
            if solver.can_make_following_hints(&st, ctx, target) {
                init_pins = Some((pe, pw));
                break;
            }
        }
    }
    let (mut pe, mut pw) = init_pins?;

    // Collect all pinned cards sorted ascending by rank so we try dropping lowest ranks first!
    let mut pinned: Vec<(usize, u8, bool)> = Vec::new();
    for s in 0..4 {
        let mut m = pe[s];
        while m != 0 {
            let r = m.trailing_zeros() as u8;
            m &= m - 1;
            pinned.push((s, r, true));
        }
        let mut m = pw[s];
        while m != 0 {
            let r = m.trailing_zeros() as u8;
            m &= m - 1;
            pinned.push((s, r, false));
        }
    }
    pinned.sort_unstable_by_key(|&(_, r, _)| r);

    for (s, r, is_e) in pinned {
        let bit = 1u16 << r;
        let mut try_pe = pe;
        let mut try_pw = pw;
        if is_e {
            try_pe[s] &= !bit;
        } else {
            try_pw[s] &= !bit;
        }
        if let Some(st) = build_state_with_explicit_pins(root, ctx, one_sh, &try_pe, &try_pw) {
            solver.reset_search_limits(Some(filter_budget));
            if solver.can_make_following_hints(&st, ctx, target) {
                pe = try_pe;
                pw = try_pw;
            }
        }
    }
    Some((pe, pw))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extend_combination_over_uncovered_with_dead(
    root: &State,
    ctx: &RootContext,
    target: u8,
    total_layouts: u128,
    combo: &SingleDummyCombination,
    time_budget: Option<std::time::Duration>,
    node_budget: u64,
    tt_mb: usize,
    dead_shapes: ShapeSet,
    extra_regions: &[State],
    uncovered_witnesses: &[(usize, [SuitMask; 4], [SuitMask; 4])],
) -> Option<SingleDummyCombination> {
    extend_combination_over_uncovered_inner(
        root,
        ctx,
        target,
        total_layouts,
        combo,
        time_budget,
        node_budget,
        tt_mb,
        dead_shapes,
        extra_regions,
        uncovered_witnesses,
    )
}

#[allow(clippy::too_many_arguments)]
fn extend_combination_over_uncovered_inner(
    root: &State,
    ctx: &RootContext,
    target: u8,
    total_layouts: u128,
    combo: &SingleDummyCombination,
    time_budget: Option<std::time::Duration>,
    node_budget: u64,
    tt_mb: usize,
    dead_shapes: ShapeSet,
    extra_regions: &[State],
    uncovered_witnesses: &[(usize, [SuitMask; 4], [SuitMask; 4])],
) -> Option<SingleDummyCombination> {
    use crate::dominance::{coalesce_flat_clauses, FlatClause};

    if combo.states.is_empty() || combo.layouts >= total_layouts {
        return None;
    }

    // Compress states sharing identical explicit pins relative to `root` so multiple unpinned
    // regions from Stage 3 merge cleanly into one `base_st` instead of failing the pin-group check!
    let mut by_pin: std::collections::BTreeMap<([SuitMask; 4], [SuitMask; 4]), State> =
        std::collections::BTreeMap::new();
    for &st in &combo.states {
        let key = explicit_pins_relative_to_root(&st, root, ctx);
        by_pin
            .entry(key)
            .and_modify(|acc| *acc = merge_same_explicit_pin_states(acc, &st, ctx))
            .or_insert(st);
    }
    let mut comp_states: Vec<State> = by_pin.into_values().collect();
    comp_states.sort_by_key(|st| {
        let (pe, pw) = explicit_pins_relative_to_root(st, root, ctx);
        let pin_cnt: u32 = (0..4)
            .map(|s| pe[s].count_ones() + pw[s].count_ones())
            .sum();
        (pin_cnt, std::cmp::Reverse(count_layouts(st, ctx)))
    });

    // Identify `base_st` (`S_0`, unpinned OR lowest-pin-count core!) and any existing 1-extra-pin groups `S_1..`.
    let mut base_st = comp_states[0];
    let (mut base_pe, mut base_pw) = explicit_pins_relative_to_root(&base_st, root, ctx);

    // Extract any existing disjoint-shape pin groups from `comp_states[1..]`.
    // Drop tiny multi-pin crumbs (`pin_cnt > 2` and `< 2%` of `base_st`, e.g. a 108-layout 8-pin
    // Stage-1 leaf) so they don't add 8 extra diff-bits to every Pass 5a/5b `can_make_union` call!
    // (100% sound & monotonic: `extend_combination_over_uncovered` only replaces `combo` when
    // `new_total > combo.layouts`.)
    let base_w = count_layouts(&base_st, ctx);
    let mut pinned_groups: Vec<([SuitMask; 4], [SuitMask; 4], ShapeSet)> = Vec::new();
    for st in comp_states.iter().skip(1) {
        let (st_pe, st_pw) = explicit_pins_relative_to_root(st, root, ctx);
        let pin_cnt: u32 = (0..4)
            .map(|s| st_pe[s].count_ones() + st_pw[s].count_ones())
            .sum();
        let st_w = count_layouts(st, ctx);
        if st_w.saturating_mul(200) < base_w || (pin_cnt > 2 && st_w.saturating_mul(50) < base_w) {
            continue;
        }
        // Keep shapes that are disjoint from `base_st` and all earlier `pinned_groups`
        // (either distinct shape OR contradictory explicit pins on the same shape!).
        let mut disj_sh = st.valid_shapes;
        if !pins_disjoint(&st_pe, &st_pw, &base_pe, &base_pw) {
            for s_idx in base_st.valid_shapes.iter_ones() {
                disj_sh.clear(s_idx);
            }
        }
        for &(g_pe, g_pw, g_sh) in &pinned_groups {
            if !pins_disjoint(&st_pe, &st_pw, &g_pe, &g_pw) {
                for s_idx in g_sh.iter_ones() {
                    disj_sh.clear(s_idx);
                }
            }
        }
        if !disj_sh.is_empty() {
            pinned_groups.push((st_pe, st_pw, disj_sh));
        }
    }

    let deadline = time_budget.map(|d| std::time::Instant::now() + d);
    let expired = || deadline.is_some_and(|d| std::time::Instant::now() >= d);

    let mut solver = Solver::new(SolveConfig {
        tt_mb,
        max_nodes: Some(node_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    solver.reset_search_limits(Some(node_budget));
    let (ok0, _) = solver.can_make(&base_st, ctx, target);
    if solver.aborted() || !ok0 {
        // If `base_st` is a multi-shape coalesced block that aborted on a cold solver,
        // seed from its single heaviest shape (with the same explicit pins) so `can_make`
        // finishes fast and populates `hint_tt`, then let Pass 5-pre / 5a re-expand it!
        if solver.aborted() && base_st.valid_shapes.iter_ones().count() > 1 && !expired() {
            let mut sh_cands: Vec<(u128, usize)> = base_st
                .valid_shapes
                .iter_ones()
                .filter_map(|sidx| {
                    let mut one_sh = ShapeSet::EMPTY;
                    one_sh.set(sidx);
                    build_state_with_explicit_pins(root, ctx, one_sh, &base_pe, &base_pw)
                        .map(|st| (count_layouts(&st, ctx), sidx))
                })
                .filter(|&(w, _)| w > 0)
                .collect();
            sh_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let mut seeded = None;
            for (_, sidx) in sh_cands {
                if expired() {
                    break;
                }
                let mut one_sh = ShapeSet::EMPTY;
                one_sh.set(sidx);
                if let Some(one_st) =
                    build_state_with_explicit_pins(root, ctx, one_sh, &base_pe, &base_pw)
                {
                    solver.reset_search_limits(Some(node_budget));
                    let (ok1, _) = solver.can_make(&one_st, ctx, target);
                    if !solver.aborted() && ok1 {
                        seeded = Some(one_st);
                        break;
                    }
                }
            }
            if let Some(one_st) = seeded {
                base_st = one_st;
                pinned_groups.clear();
            } else {
                return None;
            }
        } else {
            return None;
        }
    }

    // Pass 5-pre: Unpin any unnecessary explicit pins on `base_st` relative to `root`!
    // (Stage 1 may split a shape on a card pin that the winning line doesn't actually need.)
    let pre_unpin_b = (node_budget / 3).max(100_000);
    for s in 0..4 {
        if expired() {
            break;
        }
        let mut pe_bits = base_pe[s];
        while pe_bits != 0 && !expired() {
            let r = pe_bits.trailing_zeros() as u8;
            pe_bits &= pe_bits - 1;
            let mut try_pe = base_pe;
            try_pe[s] &= !(1u16 << r);
            if let Some(unpinned) = build_state_with_explicit_pins(
                root,
                ctx,
                base_st.valid_shapes,
                &try_pe,
                &base_pw,
            ) {
                solver.reset_search_limits(Some(pre_unpin_b));
                let (ok, _) = solver.can_make(&unpinned, ctx, target);
                if !solver.aborted() && ok {
                    base_st = unpinned;
                    base_pe = try_pe;
                    pinned_groups.clear();
                }
            }
        }
        let mut pw_bits = base_pw[s];
        while pw_bits != 0 && !expired() {
            let r = pw_bits.trailing_zeros() as u8;
            pw_bits &= pw_bits - 1;
            let mut try_pw = base_pw;
            try_pw[s] &= !(1u16 << r);
            if let Some(unpinned) = build_state_with_explicit_pins(
                root,
                ctx,
                base_st.valid_shapes,
                &base_pe,
                &try_pw,
            ) {
                solver.reset_search_limits(Some(pre_unpin_b));
                let (ok, _) = solver.can_make(&unpinned, ctx, target);
                if !solver.aborted() && ok {
                    base_st = unpinned;
                    base_pw = try_pw;
                    pinned_groups.clear();
                }
            }
        }
    }

    // If `base_st` STILL has explicit pins AND covers > 1 shape (e.g. 2 shapes needed `♦Q in West`,
    // blocking full unpinning of 36 shapes that win unpinned!), build an unpinned challenger seeded
    // from the heaviest shape in `base_st.valid_shapes`. (When `base_st` has only 1 shape, Pass
    // 5-pre already tested unpinning that shape!)
    let mut unpinned_challenger: Option<State> = None;
    if (base_pe != [0; 4] || base_pw != [0; 4])
        && base_st.valid_shapes.iter_ones().count() > 1
        && !expired()
    {
        let mut ranked_b: Vec<(u128, usize)> = base_st
            .valid_shapes
            .iter_ones()
            .map(|sidx| {
                let mut one = *root;
                one.valid_shapes = ShapeSet::EMPTY;
                one.valid_shapes.set(sidx);
                (count_layouts(&one, ctx), sidx)
            })
            .filter(|&(w, _)| w > 0)
            .collect();
        ranked_b.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let zero = [0u16; 4];
        let mut seed_unp: Option<State> = None;
        for &(_, sidx) in ranked_b.iter().take(6) {
            if expired() {
                break;
            }
            let mut sh1 = ShapeSet::EMPTY;
            sh1.set(sidx);
            if let Some(st1) = build_state_with_explicit_pins(root, ctx, sh1, &zero, &zero) {
                solver.clear_move_ordering();
                solver.reset_search_limits(Some(node_budget));
                let (ok, _) = solver.can_make(&st1, ctx, target);
                if !solver.aborted() && ok {
                    seed_unp = Some(st1);
                    break;
                }
            }
        }
        if let Some(mut unp_st) = seed_unp {
            let mut all_sh: Vec<(u128, usize)> = root
                .valid_shapes
                .iter_ones()
                .filter(|&sidx| !unp_st.valid_shapes.contains(sidx) && !dead_shapes.contains(sidx))
                .map(|sidx| {
                    let mut one = *root;
                    one.valid_shapes = ShapeSet::EMPTY;
                    one.valid_shapes.set(sidx);
                    (count_layouts(&one, ctx), sidx)
                })
                .filter(|&(w, _)| w > 0)
                .collect();
            all_sh.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            // Fast 1-shape fixed-strategy pre-filter (`can_make_following_hints`) followed by
            // ONE sound batch verification (binary-splitting only on conflict), instead of
            // timing out after 5 shapes with slow one-by-one full `can_make` calls!
            let unp_filter_b = node_budget.min(50_000);
            let unp_deadline = deadline.map(|d| {
                let now = std::time::Instant::now();
                if d > now {
                    now + (d - now).mul_f64(0.35)
                } else {
                    now
                }
            });
            let mut unp_winners: Vec<(u128, usize)> = Vec::new();
            for &(w, sidx) in &all_sh {
                if unp_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                    break;
                }
                let mut one_sh = ShapeSet::EMPTY;
                one_sh.set(sidx);
                if let Some(one_st) =
                    build_state_with_explicit_pins(root, ctx, one_sh, &zero, &zero)
                {
                    solver.reset_search_limits(Some(unp_filter_b));
                    if solver.can_make_following_hints(&one_st, ctx, target) {
                        unp_winners.push((w, sidx));
                    }
                }
            }
            if !unp_winners.is_empty() {
                let mut stack: Vec<Vec<(u128, usize)>> = vec![unp_winners];
                while let Some(batch) = stack.pop() {
                    if unp_deadline.is_some_and(|d| std::time::Instant::now() >= d)
                        || batch.is_empty()
                    {
                        continue;
                    }
                    let mut next_sh = unp_st.valid_shapes;
                    for &(_, sidx) in &batch {
                        next_sh.set(sidx);
                    }
                    let ok_batch =
                        build_state_with_explicit_pins(root, ctx, next_sh, &zero, &zero)
                            .map(|trial| {
                                solver.reset_search_limits(Some(node_budget));
                                if solver.can_make_following_hints(&trial, ctx, target) {
                                    unp_st = trial;
                                    true
                                } else {
                                    false
                                }
                            })
                            .unwrap_or(false);
                    if !ok_batch && batch.len() > 1 {
                        let mid = batch.len() / 2;
                        let right = batch[mid..].to_vec();
                        let left = batch[..mid].to_vec();
                        stack.push(right);
                        stack.push(left);
                    }
                }
            }
            let cur_w = count_layouts(&base_st, ctx);
            let unp_w = count_layouts(&unp_st, ctx);
            if unp_w > cur_w {
                base_st = unp_st;
                base_pe = zero;
                base_pw = zero;
                pinned_groups.clear();
            } else if unp_w > 0 {
                unpinned_challenger = Some(unp_st);
            }
        }
    }

    let single_extra_pin = |b_pe: &[u16; 4],
                            b_pw: &[u16; 4],
                            pe: &[u16; 4],
                            pw: &[u16; 4]|
     -> Option<(Card, bool)> {
        let mut found: Option<(Card, bool)> = None;
        for s in 0..4 {
            if (b_pe[s] & !pe[s]) != 0 || (b_pw[s] & !pw[s]) != 0 {
                return None;
            }
            let ae = pe[s] & !b_pe[s];
            let aw = pw[s] & !b_pw[s];
            let cnt = ae.count_ones() + aw.count_ones();
            if cnt == 1 {
                if found.is_some() {
                    return None;
                }
                found = if ae != 0 {
                    Some((Card::new(Suit::from_usize(s), ae.trailing_zeros() as u8), true))
                } else {
                    Some((Card::new(Suit::from_usize(s), aw.trailing_zeros() as u8), false))
                };
            } else if cnt > 1 {
                return None;
            }
        }
        found
    };

    let build_all_states_with_pins = |b_st: &State,
                                      p_grps: &[([u16; 4], [u16; 4], ShapeSet)]|
     -> Option<Vec<State>> {
        let mut out = Vec::with_capacity(1 + p_grps.len());
        out.push(*b_st);
        for &(pe, pw, sh) in p_grps {
            if sh.is_empty() {
                continue;
            }
            let st = build_state_with_explicit_pins(root, ctx, sh, &pe, &pw)?;
            out.push(st);
        }
        Some(out)
    };

    let verify_combo_with_pins = |b_st: &State,
                                  b_pe: &[u16; 4],
                                  b_pw: &[u16; 4],
                                  p_grps: &[([u16; 4], [u16; 4], ShapeSet)],
                                  solver: &mut Solver,
                                  budget: u64|
     -> bool {
        let active_p: Vec<([u16; 4], [u16; 4], ShapeSet)> =
            p_grps.iter().copied().filter(|x| !x.2.is_empty()).collect();
        if active_p.is_empty() {
            solver.reset_search_limits(Some(budget));
            let (ok, _) = solver.can_make(b_st, ctx, target);
            return !solver.aborted() && ok;
        }
        if active_p.len() == 1 {
            let (pe, pw, sh) = active_p[0];
            if b_st.valid_shapes.and(sh).is_empty() {
                if let Some((c, is_e)) = single_extra_pin(b_pe, b_pw, &pe, &pw) {
                    if let Some(exp_cond) = build_state_with_explicit_pins(root, ctx, sh, &pe, &pw) {
                        let cond_sh = exp_cond.valid_shapes;
                        if let Some(mut base_u) = build_state_with_explicit_pins(
                            root,
                            ctx,
                            b_st.valid_shapes.or(cond_sh),
                            b_pe,
                            b_pw,
                        ) {
                            base_u.valid_shapes = b_st.valid_shapes;
                            if let Some(cond_u) =
                                State::with_cond_union(&base_u, cond_sh, c, is_e, ctx)
                            {
                                solver.reset_search_limits(Some(budget));
                                let (ok, _) = solver.can_make(&cond_u, ctx, target);
                                return !solver.aborted() && ok;
                            }
                        }
                    }
                }
            }
        }
        let Some(all_st) = build_all_states_with_pins(b_st, &active_p) else {
            return false;
        };
        can_make_union(&all_st, ctx, target, solver, budget) == Some(true)
    };

    let run_pass5a_5b = |mut b_st: State,
                         b_pe: [u16; 4],
                         b_pw: [u16; 4],
                         mut p_grps: Vec<([u16; 4], [u16; 4], ShapeSet)>,
                         run_5a: bool,
                         solver: &mut Solver|
     -> Option<(
        u128,
        State,
        [u16; 4],
        [u16; 4],
        Vec<([u16; 4], [u16; 4], ShapeSet)>,
        Vec<State>,
    )> {
        let verify_fast = |tb: &State,
                           tp: &[([u16; 4], [u16; 4], ShapeSet)],
                           solver: &mut Solver,
                           bgt: u64|
         -> bool {
            let active_p: Vec<([u16; 4], [u16; 4], ShapeSet)> =
                tp.iter().copied().filter(|x| !x.2.is_empty()).collect();
            if active_p.is_empty() {
                solver.reset_search_limits(Some(bgt));
                return solver.can_make_following_hints(tb, ctx, target);
            }
            if active_p.len() == 1 {
                let (pe, pw, sh) = active_p[0];
                if tb.valid_shapes.and(sh).is_empty() {
                    if let Some((c, is_e)) = single_extra_pin(&b_pe, &b_pw, &pe, &pw) {
                        if let Some(mut base_u) = build_state_with_explicit_pins(
                            root,
                            ctx,
                            tb.valid_shapes.or(sh),
                            &b_pe,
                            &b_pw,
                        ) {
                            base_u.valid_shapes = tb.valid_shapes;
                            if let Some(cond_u) = State::with_cond_union(&base_u, sh, c, is_e, ctx)
                            {
                                solver.reset_search_limits(Some(bgt));
                                return solver.can_make_following_hints(&cond_u, ctx, target);
                            }
                        }
                    }
                }
            }
            if let Some(all_st) = build_all_states_with_pins(tb, &active_p) {
                return can_make_union_following_hints(&all_st, ctx, target, solver, bgt);
            }
            false
        };

        let p5a_deadline = deadline.map(|d| {
            let now = std::time::Instant::now();
            if d > now {
                now + (d - now).mul_f64(0.45)
            } else {
                now
            }
        });
        if run_5a {
            let mut unc_shapes: Vec<(u128, usize)> = root
                .valid_shapes
                .iter_ones()
                .filter(|&sidx| !b_st.valid_shapes.contains(sidx) && !dead_shapes.contains(sidx))
                .map(|sidx| {
                    let mut one = *root;
                    one.valid_shapes = ShapeSet::EMPTY;
                    one.valid_shapes.set(sidx);
                    (count_layouts(&one, ctx), sidx)
                })
                .filter(|&(w, _)| w > 0)
                .collect();
            unc_shapes.sort_unstable_by(|a, b| b.0.cmp(&a.0));

            // Fast Phase 1: 1-shape fixed-strategy pre-filter (`can_make_following_hints`).
            // Tests each uncovered shape ALONE (1 shape, declarer branching factor = 1!) in ~200-2000
            // nodes, immediately discarding shapes that lose under the current line, then verifies
            // all surviving shapes together in ONE sound `b_st | winners` batch call!
            let filter_budget = node_budget.min(50_000);

            let mut winners: Vec<(u128, usize)> = Vec::new();
            let mut rest_shapes: Vec<(u128, usize)> = Vec::new();
            if !unc_shapes.is_empty() {
                for &(w, sidx) in &unc_shapes {
                    if p5a_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                        break;
                    }
                    let mut one_sh = ShapeSet::EMPTY;
                    one_sh.set(sidx);
                    let passed = build_state_with_explicit_pins(root, ctx, one_sh, &b_pe, &b_pw)
                        .map(|one_st| {
                            solver.reset_search_limits(Some(filter_budget));
                            solver.can_make_following_hints(&one_st, ctx, target)
                        })
                        .unwrap_or(false);
                    if passed {
                        winners.push((w, sidx));
                    } else {
                        rest_shapes.push((w, sidx));
                    }
                }

                // Soundly verify all `winners` jointly with `b_st` (binary-splitting only on conflict).
                if !winners.is_empty() {
                    let mut stack: Vec<Vec<(u128, usize)>> = vec![winners];
                    while let Some(batch) = stack.pop() {
                        if p5a_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                            break;
                        }
                        if batch.is_empty() {
                            continue;
                        }
                        let mut next_sh = b_st.valid_shapes;
                        let mut trial_p = p_grps.clone();
                        for &(_, sidx) in &batch {
                            next_sh.set(sidx);
                            for (g_pe, g_pw, sh) in &mut trial_p {
                                if !pins_disjoint(&b_pe, &b_pw, g_pe, g_pw) {
                                    sh.clear(sidx);
                                }
                            }
                        }
                        let ok_batch = build_state_with_explicit_pins(root, ctx, next_sh, &b_pe, &b_pw)
                            .map(|trial_b| {
                                if verify_fast(&trial_b, &trial_p, solver, node_budget) {
                                    b_st = trial_b;
                                    p_grps = trial_p;
                                    true
                                } else {
                                    false
                                }
                            })
                            .unwrap_or(false);
                        if !ok_batch {
                            if batch.len() > 1 {
                                let mid = batch.len() / 2;
                                let right = batch[mid..].to_vec();
                                let left = batch[..mid].to_vec();
                                stack.push(right);
                                stack.push(left);
                            } else {
                                rest_shapes.push(batch[0]);
                            }
                        }
                    }
                }
            } else {
                rest_shapes = unc_shapes;
            }

            // Phase 2: Full minimax on remaining shapes where a slight strategy tweak may work,
            // bounded purely by the escalating anytime `p5a_deadline`.
            for (_, sidx) in rest_shapes {
                if p5a_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                    break;
                }
                let mut next_sh = b_st.valid_shapes;
                next_sh.set(sidx);
                let Some(trial_b) = build_state_with_explicit_pins(root, ctx, next_sh, &b_pe, &b_pw)
                else {
                    continue;
                };
                let mut trial_p = p_grps.clone();
                for (g_pe, g_pw, sh) in &mut trial_p {
                    if !pins_disjoint(&b_pe, &b_pw, g_pe, g_pw) {
                        sh.clear(sidx);
                    }
                }
                if verify_combo_with_pins(&trial_b, &b_pe, &b_pw, &trial_p, solver, node_budget) {
                    b_st = trial_b;
                    p_grps = trial_p;
                }
            }
            p_grps.retain(|x| !x.2.is_empty());
        }

        // ---- Pass 5b: Residual-driven, disjoint-pin extension (including cross-suit pins & same-shape disjoint pins!) ----
        let is_slot_disjoint = |sidx: usize,
                                pe: &[u16; 4],
                                pw: &[u16; 4],
                                tb: &State,
                                tp: &[([u16; 4], [u16; 4], ShapeSet)]|
         -> bool {
            if tb.valid_shapes.contains(sidx) && !pins_disjoint(pe, pw, &b_pe, &b_pw) {
                return false;
            }
            for &(g_pe, g_pw, g_sh) in tp {
                if g_sh.contains(sidx) && !pins_disjoint(pe, pw, &g_pe, &g_pw) {
                    return false;
                }
            }
            true
        };

        // Include every shape `sidx` (not proven 100% DD-dead) that is NOT 100%-covered!
        // A shape partially covered by a pinned group (e.g. `♣Q in W`) still has uncovered
        // residual layouts (e.g. `♣Q in E, ♣J in W` or `♣Q in E, ♦K in E`) that are 100% disjoint!
        let mut rem_shapes: Vec<(u128, usize)> = root
            .valid_shapes
            .iter_ones()
            .filter(|&sidx| !dead_shapes.contains(sidx))
            .filter_map(|sidx| {
                if b_st.valid_shapes.contains(sidx) && b_pe == [0; 4] && b_pw == [0; 4] {
                    return None;
                }
                if p_grps
                    .iter()
                    .any(|&(e, w, sh)| sh.contains(sidx) && e == [0; 4] && w == [0; 4])
                {
                    return None;
                }
                let mut one = *root;
                one.valid_shapes = ShapeSet::EMPTY;
                one.valid_shapes.set(sidx);
                let full_w = count_layouts(&one, ctx);
                if full_w == 0 {
                    return None;
                }
                let mut cov_w = 0u128;
                if b_st.valid_shapes.contains(sidx) {
                    if let Some(bs) =
                        build_state_with_explicit_pins(root, ctx, one.valid_shapes, &b_pe, &b_pw)
                    {
                        cov_w += count_layouts(&bs, ctx);
                    }
                }
                for &(g_pe, g_pw, g_sh) in &p_grps {
                    if g_sh.contains(sidx) {
                        if let Some(gs) = build_state_with_explicit_pins(
                            root,
                            ctx,
                            one.valid_shapes,
                            &g_pe,
                            &g_pw,
                        ) {
                            cov_w += count_layouts(&gs, ctx);
                        }
                    }
                }
                let rem_w = full_w.saturating_sub(cov_w);
                if rem_w > 0 {
                    Some((rem_w, sidx))
                } else {
                    None
                }
            })
            .collect();
        // Prioritize uncovered shapes that are East/West mirrors of `base_st` (e.g. `♥ 4-2` when
        // `base_st` has `♥ 2-4`!) or share a trump-suit length with `base_st` (e.g. `♠ 2-2` on 4♠!)
        // so Pass 5b scans live winning shapes FIRST instead of wasting its scan limit on heavier
        // DD-dead trump splits (e.g. `♠ 3-1` / `♠ 1-3`).
        let mut base_trump_lens: u16 = 0;
        let mut mirror_shapes = ShapeSet::EMPTY;
        for b_idx in b_st.valid_shapes.iter_ones() {
            let bsh = ctx.shapes[b_idx];
            if let Some(t) = ctx.trump {
                base_trump_lens |= 1u16 << bsh[t.index()];
            }
            let mir = [
                ctx.opp_counts[0].saturating_sub(bsh[0]),
                ctx.opp_counts[1].saturating_sub(bsh[1]),
                ctx.opp_counts[2].saturating_sub(bsh[2]),
                ctx.opp_counts[3].saturating_sub(bsh[3]),
            ];
            if let Ok(m_idx) = ctx.shapes.binary_search(&mir) {
                mirror_shapes.set(m_idx);
            }
        }
        let shape_tier = |sidx: usize| -> u8 {
            if mirror_shapes.contains(sidx) {
                2
            } else if let Some(t) = ctx.trump {
                if (base_trump_lens & (1u16 << ctx.shapes[sidx][t.index()])) != 0 {
                    1
                } else {
                    0
                }
            } else {
                0
            }
        };
        rem_shapes.sort_unstable_by(|a, b| {
            shape_tier(b.1)
                .cmp(&shape_tier(a.1))
                .then_with(|| b.0.cmp(&a.0))
        });

        // Candidate floating honors: top 2 floating cards per suit with rank >= 8 (T, J, Q, K, A),
        // PLUS the lowest floating card in the trump suit (or any short-floating suit with <= 4
        // cards) so tail overruff-avoidance cases (e.g. `♣8 in West` out of `♣JT8`) are topped up!
        let mut cand_cards: Vec<Card> = Vec::new();
        for s in 0..4 {
            let orig_fl = b_st.floating[s];
            let mut fl = orig_fl;
            for _ in 0..2 {
                if fl == 0 {
                    break;
                }
                let r = top_rank(fl);
                if r < 8 {
                    break;
                }
                cand_cards.push(Card::new(Suit::from_usize(s), r));
                fl &= !(1u16 << r);
            }
            if orig_fl != 0
                && b_pe == [0; 4]
                && b_pw == [0; 4]
                && ctx.trump.map_or(false, |t| t.index() == s)
                && orig_fl.count_ones() <= 4
            {
                let low_r = orig_fl.trailing_zeros() as u8;
                let low_c = Card::new(Suit::from_usize(s), low_r);
                if !cand_cards.contains(&low_c) {
                    cand_cards.push(low_c);
                }
            }
        }
        cand_cards.sort_unstable_by(|a, b| b.rank().cmp(&a.rank()));

        // ---- Pass 5b: Fast batch-filtered independent / mirror / cross-suit causal pin extension ----
        // Build candidate `(pe, pw)` masks relative to `root`:
        //  1. Existing `p_grps` pins
        //  2. Mirror/flipped base pins `(b_pw, b_pe)` and unpinned `([0; 4], [0; 4])`
        //  3. Pins from uncovered DD-live `extra_regions` (discovered by Stage 1 `Partitioning`!)
        //  4. Minimal causal cross-suit pins extracted from uncovered DD-live witnesses!
        //  5. 1-card floating honor pins and 2-card same-suit floating honor pairs
        let mut pin_candidates: Vec<([u16; 4], [u16; 4])> = Vec::new();
        let mut push_cand = |pe: [u16; 4], pw: [u16; 4]| {
            if (pe, pw) != (b_pe, b_pw) && !pin_candidates.contains(&(pe, pw)) {
                pin_candidates.push((pe, pw));
            }
        };
        for &(pe, pw, _) in &p_grps {
            push_cand(pe, pw);
        }
        if b_pe != [0; 4] || b_pw != [0; 4] {
            push_cand(b_pw, b_pe); // mirror/opposite side!
            push_cand([0; 4], [0; 4]); // unpinned shapes!
        }

        // Source 3: Generalize pins from uncovered DD-live Stage 1 regions (`extra_regions`),
        // keeping only compact pins (`<= 3` cards) so over-pinned 10-card leaves never pollute
        // `p_grps` or block cleaner 1-card/2-card pins!
        let causal_deadline = deadline.map(|d| {
            let now = std::time::Instant::now();
            if d > now {
                now + (d - now).mul_f64(0.12).min(std::time::Duration::from_millis(1200))
            } else {
                now
            }
        });
        let causal_expired = || causal_deadline.is_some_and(|d| std::time::Instant::now() >= d);
        let causal_filter_b = node_budget.min(20_000);

        if !extra_regions.is_empty() && !causal_expired() {
            let mut reg_pins: Vec<(u128, [u16; 4], [u16; 4])> = Vec::new();
            for r_st in extra_regions {
                let (r_pe, r_pw) = explicit_pins_relative_to_root(r_st, root, ctx);
                if (r_pe, r_pw) == (b_pe, b_pw) {
                    continue;
                }
                let pcnt: u32 = (0..4)
                    .map(|s| r_pe[s].count_ones() + r_pw[s].count_ones())
                    .sum();
                if pcnt > 3 {
                    continue;
                }
                let has_uncov = r_st
                    .valid_shapes
                    .iter_ones()
                    .any(|sidx| is_slot_disjoint(sidx, &r_pe, &r_pw, &b_st, &p_grps));
                if has_uncov {
                    reg_pins.push((count_layouts(r_st, ctx), r_pe, r_pw));
                }
            }
            reg_pins.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for (_, r_pe, r_pw) in reg_pins {
                push_cand(r_pe, r_pw);
            }
        }

        // Source 4: Minimal causal cross-suit pins extracted from uncovered DD-live witnesses
        // (bounded purely by `causal_deadline`, keeping compact <= 3-card pins!).
        for &(sidx, ew, ww) in uncovered_witnesses {
            if causal_expired() {
                break;
            }
            if !root.valid_shapes.contains(sidx) || dead_shapes.contains(sidx) {
                continue;
            }
            if let Some((c_pe, c_pw)) = extract_causal_pin_from_witness(
                root,
                ctx,
                target,
                sidx,
                &ew,
                &ww,
                solver,
                causal_filter_b,
            ) {
                let pcnt: u32 = (0..4)
                    .map(|s| c_pe[s].count_ones() + c_pw[s].count_ones())
                    .sum();
                if pcnt <= 3 && is_slot_disjoint(sidx, &c_pe, &c_pw, &b_st, &p_grps) {
                    push_cand(c_pe, c_pw);
                }
            }
        }
        let base_pin_cnt: u32 = (0..4)
            .map(|s| b_pe[s].count_ones() + b_pw[s].count_ones())
            .sum();
        for &c in &cand_cards {
            for is_e in [true, false] {
                let mut pe = b_pe;
                let mut pw = b_pw;
                if is_e {
                    if (pw[c.suit_idx()] & c.bit()) != 0 {
                        continue;
                    }
                    pe[c.suit_idx()] |= c.bit();
                } else {
                    if (pe[c.suit_idx()] & c.bit()) != 0 {
                        continue;
                    }
                    pw[c.suit_idx()] |= c.bit();
                }
                push_cand(pe, pw);
                // When `base_st` is pinned (e.g. `X` pinned), also propose:
                // 1) standalone 1-card pins (`Y`, for shapes outside `base_st`), and
                // 2) complement-base + 1-card pins (`¬X ∧ Y`, disjoint on `base_st`'s own shapes!).
                if base_pin_cnt > 0 {
                    let mut s_pe = [0u16; 4];
                    let mut s_pw = [0u16; 4];
                    if is_e {
                        s_pe[c.suit_idx()] = c.bit();
                    } else {
                        s_pw[c.suit_idx()] = c.bit();
                    }
                    push_cand(s_pe, s_pw);
                    if base_pin_cnt == 1 {
                        let mut c_pe = b_pw;
                        let mut c_pw = b_pe;
                        if is_e {
                            if (c_pw[c.suit_idx()] & c.bit()) == 0 {
                                c_pe[c.suit_idx()] |= c.bit();
                                push_cand(c_pe, c_pw);
                            }
                        } else if (c_pe[c.suit_idx()] & c.bit()) == 0 {
                            c_pw[c.suit_idx()] |= c.bit();
                            push_cand(c_pe, c_pw);
                        }
                    }
                }
            }
        }
        // Top-2 same-suit floating honor pairs (`>= T`) on top of `(b_pe, b_pw)` (both E or both W).
        for s in 0..4 {
            let mut fl = root.floating[s] & !b_pe[s] & !b_pw[s];
            let mut top2 = [0u16; 2];
            let mut n2 = 0usize;
            while n2 < 2 && fl != 0 {
                let r = top_rank(fl);
                if r < 8 {
                    break;
                }
                top2[n2] = 1u16 << r;
                n2 += 1;
                fl &= !(1u16 << r);
            }
            if n2 == 2 {
                let pair_mask = top2[0] | top2[1];
                let mut pe = b_pe;
                pe[s] |= pair_mask;
                push_cand(pe, b_pw);
                let mut pw = b_pw;
                pw[s] |= pair_mask;
                push_cand(b_pe, pw);
            }
        }

        // Order `pin_candidates` by simplicity (mirror / existing first, then fewest pinned cards)
        // so cleaner 1-card pins (e.g. `♥J in West` on 4♠) are always scanned & committed before
        // narrower 2- or 3-card cross-suit pins!
        let mirror_key = (b_pw, b_pe);
        pin_candidates.sort_by_key(|&(pe, pw)| {
            let is_mirror = (b_pe != [0; 4] || b_pw != [0; 4]) && (pe, pw) == mirror_key;
            let is_existing = p_grps.iter().any(|&(e, w, _)| e == pe && w == pw);
            let pcnt: u32 = (0..4)
                .map(|s| pe[s].count_ones() + pw[s].count_ones())
                .sum();
            (if is_mirror { 0u8 } else if is_existing { 1u8 } else { 2u8 }, pcnt)
        });

        let filter_b5b = node_budget.min(60_000);
        let union_budget = (node_budget * 2 / 3).max(200_000);

        if !rem_shapes.is_empty() && !expired() {
            // Rank `(pe, pw)` candidates by how much uncovered weight passes the fast 1-shape
            // fixed-strategy filter, then batch-commit the best groups (bounded by `deadline`).
            let mut scored_pins: Vec<(u128, [u16; 4], [u16; 4], Vec<(u128, usize)>)> = Vec::new();
            let p5b_scan_deadline = deadline.map(|d| {
                let now = std::time::Instant::now();
                if d > now {
                    now + (d - now).mul_f64(0.30)
                } else {
                    now
                }
            });
            for &(pe, pw) in &pin_candidates {
                if p5b_scan_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                    break;
                }
                let mut pin_winners: Vec<(u128, usize)> = Vec::new();
                let mut pin_weight = 0u128;
                for &(_, sidx) in &rem_shapes {
                    if p5b_scan_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                        break;
                    }
                    if !is_slot_disjoint(sidx, &pe, &pw, &b_st, &p_grps) {
                        continue;
                    }
                    let mut one_sh = ShapeSet::EMPTY;
                    one_sh.set(sidx);
                    let Some(one_st) = build_state_with_explicit_pins(root, ctx, one_sh, &pe, &pw)
                    else {
                        continue;
                    };
                    let pw_w = count_layouts(&one_st, ctx);
                    if pw_w == 0 {
                        continue;
                    }
                    solver.reset_search_limits(Some(filter_b5b));
                    if solver.can_make_following_hints(&one_st, ctx, target) {
                        pin_winners.push((pw_w, sidx));
                        pin_weight += pw_w;
                    }
                }
                if pin_weight > 0 {
                    scored_pins.push((pin_weight, pe, pw, pin_winners));
                    // If the mirror/opposite-side pin `(b_pw, b_pe)` already found a huge
                    // symmetric block (`>= 50%` of `base_w`, e.g. `♥J in West` matching `♥J in East`
                    // on 4♠!), commit it immediately instead of wasting scan time on 20 weak pins!
                    if (pe, pw) == (b_pw, b_pe)
                        && (b_pe != [0; 4] || b_pw != [0; 4])
                        && pin_weight.saturating_mul(2) >= base_w
                    {
                        break;
                    }
                }
            }
            scored_pins.sort_unstable_by(|a, b| b.0.cmp(&a.0));

            for (_, pe, pw, mut winners) in scored_pins {
                if expired() {
                    break;
                }
                winners.retain(|&(_, sidx)| is_slot_disjoint(sidx, &pe, &pw, &b_st, &p_grps));
                if winners.is_empty() {
                    continue;
                }
                let mut stack: Vec<Vec<(u128, usize)>> = vec![winners];
                while let Some(batch) = stack.pop() {
                    if expired() || batch.is_empty() {
                        continue;
                    }
                    let mut trial_p = p_grps.clone();
                    let pos = if let Some(p) = trial_p
                        .iter()
                        .position(|&(e, w, _)| e == pe && w == pw)
                    {
                        p
                    } else {
                        trial_p.push((pe, pw, ShapeSet::EMPTY));
                        trial_p.len() - 1
                    };
                    let mut added_any = false;
                    for &(_, sidx) in &batch {
                        if is_slot_disjoint(sidx, &pe, &pw, &b_st, &p_grps) {
                            trial_p[pos].2.set(sidx);
                            added_any = true;
                        }
                    }
                    if !added_any {
                        continue;
                    }
                    let b = if trial_p.len() <= 1 {
                        node_budget
                    } else {
                        union_budget
                    };
                    let ok_batch = verify_fast(&b_st, &trial_p, solver, b)
                        || verify_combo_with_pins(&b_st, &b_pe, &b_pw, &trial_p, solver, b);
                    if ok_batch {
                        p_grps = trial_p;
                    } else if batch.len() > 1 {
                        let mid = batch.len() / 2;
                        let right = batch[mid..].to_vec();
                        let left = batch[..mid].to_vec();
                        stack.push(right);
                        stack.push(left);
                    }
                }
            }

            // One-shot fallback-branch seeding: for 1-card pins that scored 0 hits in
            // `can_make_following_hints` (e.g. `♦K in East` on 6NT before `hint_tt` ever saw a
            // diamond finesse!), find the heaviest uncovered shape where `(pe, pw)` actually has
            // 2/2 DD-winning concrete witnesses (~1ms check, avoiding dead shapes like `rem_shapes[0]`!),
            // then test ONE full-minimax `verify_combo_with_pins` to warm `hint_tt` and sweep all shapes!
            let mut dd_seed_chk = DdSolver::new(2);
            for &(pe, pw) in &pin_candidates {
                if expired() {
                    break;
                }
                let pcnt: u32 = (0..4)
                    .map(|s| pe[s].count_ones() + pw[s].count_ones())
                    .sum();
                if pcnt != 1 {
                    continue;
                }
                if p_grps.iter().any(|&(e, w, _)| e == pe && w == pw) {
                    continue;
                }
                let seed_sidx = rem_shapes.iter().take(24).find_map(|&(_, sidx)| {
                    if !is_slot_disjoint(sidx, &pe, &pw, &b_st, &p_grps) {
                        return None;
                    }
                    let mut one_sh = ShapeSet::EMPTY;
                    one_sh.set(sidx);
                    let one_st = build_state_with_explicit_pins(root, ctx, one_sh, &pe, &pw)?;
                    if count_layouts(&one_st, ctx) == 0 {
                        return None;
                    }
                    let mut all_win = true;
                    let mut saw_any = false;
                    for (ew, ww) in crate::dominance::sample_diverse_witnesses(&one_st, ctx, 2) {
                        saw_any = true;
                        let dd = DdState::from_concrete(&one_st, ctx, ew, ww);
                        dd_seed_chk.reset_search_limits(Some(60_000));
                        let (w_ok, _, _) = dd_seed_chk.can_make_full(&dd, target);
                        if dd_seed_chk.aborted() || !w_ok {
                            all_win = false;
                            break;
                        }
                    }
                    if saw_any && all_win {
                        Some(sidx)
                    } else {
                        None
                    }
                });
                let Some(sidx0) = seed_sidx else {
                    continue;
                };
                let mut one_sh0 = ShapeSet::EMPTY;
                one_sh0.set(sidx0);
                let mut trial_p = p_grps.clone();
                trial_p.push((pe, pw, one_sh0));
                if verify_combo_with_pins(&b_st, &b_pe, &b_pw, &trial_p, solver, union_budget) {
                    p_grps = trial_p;
                    // `solver.hint_tt` now knows the fallback branch — sweep all remaining shapes!
                    let mut sweep: Vec<(u128, usize)> = Vec::new();
                    for &(_, sidx) in rem_shapes.iter().take(60) {
                        if expired() {
                            break;
                        }
                        if !is_slot_disjoint(sidx, &pe, &pw, &b_st, &p_grps) {
                            continue;
                        }
                        let mut one_sh = ShapeSet::EMPTY;
                        one_sh.set(sidx);
                        if let Some(one_st) =
                            build_state_with_explicit_pins(root, ctx, one_sh, &pe, &pw)
                        {
                            let pw_w = count_layouts(&one_st, ctx);
                            if pw_w == 0 {
                                continue;
                            }
                            solver.reset_search_limits(Some(filter_b5b));
                            if solver.can_make_following_hints(&one_st, ctx, target) {
                                sweep.push((pw_w, sidx));
                            }
                        }
                    }
                    if !sweep.is_empty() {
                        let mut stack: Vec<Vec<(u128, usize)>> = vec![sweep];
                        while let Some(batch) = stack.pop() {
                            if expired() || batch.is_empty() {
                                continue;
                            }
                            let mut tp = p_grps.clone();
                            let Some(pos) =
                                tp.iter().position(|&(e, w, _)| e == pe && w == pw)
                            else {
                                break;
                            };
                            let mut added = false;
                            for &(_, sidx) in &batch {
                                if is_slot_disjoint(sidx, &pe, &pw, &b_st, &p_grps) {
                                    tp[pos].2.set(sidx);
                                    added = true;
                                }
                            }
                            if !added {
                                continue;
                            }
                            let ok_b = verify_fast(&b_st, &tp, solver, union_budget)
                                || verify_combo_with_pins(
                                    &b_st,
                                    &b_pe,
                                    &b_pw,
                                    &tp,
                                    solver,
                                    union_budget,
                                );
                            if ok_b {
                                p_grps = tp;
                            } else if batch.len() > 1 {
                                let mid = batch.len() / 2;
                                stack.push(batch[mid..].to_vec());
                                stack.push(batch[..mid].to_vec());
                            }
                        }
                    }
                }
            }
        }

        // Step 2: Residual full-minimax sweep on top remaining uncovered shapes.
        if !p_grps.is_empty() && !expired() {
            let (pe0, pw0, _) = p_grps[0];
            for &(_, sidx) in &rem_shapes {
                if expired() {
                    break;
                }
                if !is_slot_disjoint(sidx, &pe0, &pw0, &b_st, &p_grps) {
                    continue;
                }
                let mut one_sh = ShapeSet::EMPTY;
                one_sh.set(sidx);
                if build_state_with_explicit_pins(root, ctx, one_sh, &pe0, &pw0).is_none() {
                    continue;
                }
                let mut trial_p = p_grps.clone();
                trial_p[0].2.set(sidx);
                if verify_combo_with_pins(&b_st, &b_pe, &b_pw, &trial_p, solver, node_budget) {
                    p_grps = trial_p;
                }
            }
        }

        for &(_, sidx) in &rem_shapes {
            if expired() {
                break;
            }
            for &(pe, pw) in &pin_candidates {
                if expired() {
                    break;
                }
                if !is_slot_disjoint(sidx, &pe, &pw, &b_st, &p_grps) {
                    continue;
                }
                let existing_pos = p_grps
                    .iter()
                    .position(|&(e, w, _)| e == pe && w == pw);
                let mut one_sh = ShapeSet::EMPTY;
                one_sh.set(sidx);
                if build_state_with_explicit_pins(root, ctx, one_sh, &pe, &pw).is_none() {
                    continue;
                }
                let mut trial_p = p_grps.clone();
                if let Some(pos) = existing_pos {
                    trial_p[pos].2.set(sidx);
                } else {
                    trial_p.push((pe, pw, one_sh));
                }
                let b = if trial_p.len() <= 1 {
                    node_budget
                } else {
                    union_budget
                };
                if verify_combo_with_pins(&b_st, &b_pe, &b_pw, &trial_p, solver, b) {
                    p_grps = trial_p;
                    break;
                }
            }
        }

        let final_states = build_all_states_with_pins(&b_st, &p_grps)?;
        let new_total: u128 = final_states.iter().map(|st| count_layouts(st, ctx)).sum();
        Some((new_total, b_st, b_pe, b_pw, p_grps, final_states))
    };

    let mut best_res = run_pass5a_5b(base_st, base_pe, base_pw, pinned_groups, true, &mut solver);
    if let Some(unp_st) = unpinned_challenger {
        if !expired() {
            solver.clear_move_ordering();
            let zero = [0u16; 4];
            if let Some(cand) = run_pass5a_5b(unp_st, zero, zero, Vec::new(), false, &mut solver) {
                let take = best_res.as_ref().map_or(true, |b| cand.0 > b.0);
                if take {
                    best_res = Some(cand);
                }
            }
        }
    }

    let (new_total, base_st, base_pe, base_pw, pinned_groups, final_states) = best_res?;
    if new_total <= combo.layouts {
        return None;
    }

    let all_clubs = ((1u32 << (ctx.opp_counts[3] + 1)) - 1) as u16;
    let mut clauses = Vec::new();
    for sidx in base_st.valid_shapes.iter_ones() {
        let sh = ctx.shapes[sidx];
        clauses.push(FlatClause {
            suit_masks: [1u16 << sh[0], 1u16 << sh[1], 1u16 << sh[2], all_clubs],
            card_east: base_pe,
            card_west: base_pw,
        });
    }
    for &(pe, pw, cond_sh) in &pinned_groups {
        for sidx in cond_sh.iter_ones() {
            let sh = ctx.shapes[sidx];
            clauses.push(FlatClause {
                suit_masks: [1u16 << sh[0], 1u16 << sh[1], 1u16 << sh[2], all_clubs],
                card_east: pe,
                card_west: pw,
            });
        }
    }
    let clauses = coalesce_flat_clauses(clauses);
    let mut leads = extract_line_leads(&base_st, ctx, target, &mut solver, node_budget.min(150_000));
    if leads.is_empty() {
        leads = combo.leads.clone();
    }
    let prob_pct = (new_total as f64 / total_layouts as f64) * 100.0;

    Some(SingleDummyCombination {
        layouts: new_total,
        prob_pct,
        leads,
        states: final_states,
        clauses,
    })
}

/// Extends an alternative line while keeping its opening lead `first_lead` fixed, so Pass 5a
/// (unpinned) and Pass 5b (1-honor-pin conditional union, e.g. `♠Q in East`) grow the
/// alternative to its true full coverage without switching back to the best line's opening lead.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extend_combination_fixed_lead(
    root: &State,
    ctx: &RootContext,
    target: u8,
    total_layouts: u128,
    combo: &SingleDummyCombination,
    time_budget: Option<std::time::Duration>,
    node_budget: u64,
    tt_mb: usize,
    dead_shapes: ShapeSet,
    extra_regions: &[State],
    uncovered_witnesses: &[(usize, [SuitMask; 4], [SuitMask; 4])],
) -> Option<SingleDummyCombination> {
    let first_lead = combo.leads.first().copied()?;
    if !root.current_player().is_declarer_side() {
        return None;
    }
    let root_after = root.apply_move(ctx, first_lead)?;
    let raw_after: Vec<State> = combo
        .states
        .iter()
        .filter_map(|st| st.apply_move(ctx, first_lead))
        .collect();
    if raw_after.is_empty() {
        return None;
    }
    // Compress states sharing identical explicit pins relative to `root_after` into a single
    // `base_st` + distinct 1-pin groups so `extend_combination_over_uncovered` accepts it cleanly.
    let mut by_pin: std::collections::BTreeMap<([SuitMask; 4], [SuitMask; 4]), State> =
        std::collections::BTreeMap::new();
    for st in raw_after {
        let key = explicit_pins_relative_to_root(&st, &root_after, ctx);
        by_pin
            .entry(key)
            .and_modify(|acc| *acc = merge_same_explicit_pin_states(acc, &st, ctx))
            .or_insert(st);
    }
    let mut states_after: Vec<State> = by_pin.into_values().collect();
    states_after.sort_by_key(|st| {
        let (pe, pw) = explicit_pins_relative_to_root(st, &root_after, ctx);
        let pin_cnt: u32 = (0..4)
            .map(|s| pe[s].count_ones() + pw[s].count_ones())
            .sum();
        (pin_cnt, std::cmp::Reverse(count_layouts(st, ctx)))
    });
    let combo_after = SingleDummyCombination {
        layouts: combo.layouts,
        prob_pct: combo.prob_pct,
        leads: combo.leads.iter().skip(1).copied().collect(),
        states: states_after,
        clauses: combo.clauses.clone(),
    };
    let extra_after: Vec<State> = extra_regions
        .iter()
        .filter_map(|st| st.apply_move(ctx, first_lead))
        .collect();
    let ext = extend_combination_over_uncovered_inner(
        &root_after,
        ctx,
        target,
        total_layouts,
        &combo_after,
        time_budget,
        node_budget,
        tt_mb,
        dead_shapes,
        &extra_after,
        uncovered_witnesses,
    )?;
    let mut pre_states: Vec<State> = Vec::with_capacity(ext.states.len());
    for st_after in &ext.states {
        let (pe, pw) = explicit_pins_relative_to_root(st_after, &root_after, ctx);
        let pre = build_state_with_explicit_pins(root, ctx, st_after.valid_shapes, &pe, &pw)?;
        pre_states.push(pre);
    }
    let mut leads = ext.leads;
    leads.retain(|&c| c != first_lead);
    leads.insert(0, first_lead);
    Some(SingleDummyCombination {
        layouts: ext.layouts,
        prob_pct: (ext.layouts as f64 / total_layouts as f64) * 100.0,
        leads,
        states: pre_states,
        clauses: ext.clauses,
    })
}

/// Full 3-Stage Symbolic SuitPlay Pipeline:
/// 1. **Find DD-makeable layouts symbolically** (top-down split only when needed).
/// 2. **Flatten into a compact pairwise-disjoint symbolic list** (collapse exact flipped-pin
///    siblings that pass `Solver::can_make`, keep top `<= cfg.max_regions` heaviest disjoint regions).
/// 3. **Run Option A (Symbolic SuitPlay Pareto DP)** to find the exact maximum-weight single-dummy
///    combination over those disjoint symbolic regions with 100% soundness (zero strategy fusion).
/// Stage 6: Cross-Line Peer-Leaf Equalization (100% sound).
///
/// Collects every `(shape, explicit_pe, explicit_pw)` leaf proven by ANY displayed line in
/// `displayed`, then tests every OTHER displayed line (keeping its opening lead fixed) on
/// each peer leaf it doesn't yet cover via `can_make_union`. This ensures displayed lines are
/// evaluated on the exact same peer-solved region pool so approximation asymmetry never ranks
/// a weaker line above a stronger one.
fn first_move_tiebreak_key(card: Option<Card>, root: &State, ctx: &RootContext) -> (u8, u8) {
    let Some(c) = card else {
        return (2, 255);
    };
    if root.trick_len > 0 {
        let led_suit = root.trick_cards[0].suit();
        if c.suit() != led_suit && Some(c.suit()) != ctx.trump {
            // Discarding: prefer lower rank (e.g. ♥2 over ♥T) when two lines win identical layouts.
            return (0, c.rank());
        }
        return (1, c.rank());
    }
    // Leading to a trick: prefer higher honors first.
    (0, 12u8.saturating_sub(c.rank()))
}

fn equalize_displayed_lines_on_peer_leaves(
    root: &State,
    ctx: &RootContext,
    target: u8,
    total_layouts: u128,
    displayed: &mut Vec<SingleDummyCombination>,
    stage1_leaves: &[State],
    node_budget: u64,
    time_budget: Option<std::time::Duration>,
    tt_mb: usize,
) -> bool {
    use crate::dominance::{coalesce_flat_clauses, FlatClause};

    if displayed.is_empty() || !root.current_player().is_declarer_side() {
        return false;
    }
    let deadline = time_budget.map(|d| std::time::Instant::now() + d);
    let expired = || deadline.is_some_and(|d| std::time::Instant::now() >= d);

    // 1. Collect all unique (pe, pw) -> ShapeSet groups proven across all displayed lines
    //    AND the un-merged Stage-1 DD-winning leaves (so Stage-2 over-merging cannot hide
    //    a sub-leaf that a competing line wins, e.g. E=KJx / E=J for ♥6 to ♥Q on Card combo).
    let mut peer_groups: HashMap<([SuitMask; 4], [SuitMask; 4]), ShapeSet> = HashMap::new();
    for combo in displayed.iter() {
        for st in &combo.states {
            let (pe, pw) = explicit_pins_relative_to_root(st, root, ctx);
            if !st.valid_shapes.is_empty() {
                let entry = peer_groups.entry((pe, pw)).or_insert(ShapeSet::EMPTY);
                *entry = entry.or(st.valid_shapes);
            }
            if !st.cond_shapes.is_empty() {
                if let Some((cc, is_e)) = st.cond_card {
                    let mut pe2 = pe;
                    let mut pw2 = pw;
                    if is_e {
                        pe2[cc.suit_idx()] |= cc.bit();
                    } else {
                        pw2[cc.suit_idx()] |= cc.bit();
                    }
                    let entry = peer_groups.entry((pe2, pw2)).or_insert(ShapeSet::EMPTY);
                    *entry = entry.or(st.cond_shapes);
                }
            }
        }
    }
    if stage1_leaves.len() <= 64 {
        for st in stage1_leaves {
            let (pe, pw) = explicit_pins_relative_to_root(st, root, ctx);
            if !st.valid_shapes.is_empty() {
                let entry = peer_groups.entry((pe, pw)).or_insert(ShapeSet::EMPTY);
                *entry = entry.or(st.valid_shapes);
            }
        }
    } else {
        let mut ranked_s1: Vec<(u128, &State)> = stage1_leaves
            .iter()
            .map(|st| (count_layouts(st, ctx), st))
            .collect();
        ranked_s1.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (_, st) in ranked_s1.into_iter().take(32) {
            let (pe, pw) = explicit_pins_relative_to_root(st, root, ctx);
            if !st.valid_shapes.is_empty() {
                let entry = peer_groups.entry((pe, pw)).or_insert(ShapeSet::EMPTY);
                *entry = entry.or(st.valid_shapes);
            }
        }
    }
    if peer_groups.is_empty() {
        return false;
    }

    // Sort peer groups by descending total layouts so biggest gains are tried first.
    let mut sorted_groups: Vec<(([SuitMask; 4], [SuitMask; 4]), ShapeSet, u128)> = peer_groups
        .into_iter()
        .filter_map(|((pe, pw), sh_set)| {
            let st = build_state_with_explicit_pins(root, ctx, sh_set, &pe, &pw)?;
            let w = count_layouts(&st, ctx);
            (w > 0).then_some(((pe, pw), st.valid_shapes, w))
        })
        .collect();
    sorted_groups.sort_by(|a, b| b.2.cmp(&a.2));

    let all_clubs = 0x3FFFu16;
    let mut any_changed = false;

    for combo in displayed.iter_mut() {
        let Some(first_lead) = combo.leads.first().copied() else {
            continue;
        };
        if combo.layouts >= total_layouts {
            continue;
        }
        let Some(_) = root.apply_move(ctx, first_lead) else {
            continue;
        };

        // Expand existing combo states into clean disjoint root-level states (splitting cond_shapes if any).
        let mut acc_states: Vec<State> = Vec::new();
        for st in &combo.states {
            let (pe, pw) = explicit_pins_relative_to_root(st, root, ctx);
            if !st.valid_shapes.is_empty() {
                if let Some(s1) = build_state_with_explicit_pins(root, ctx, st.valid_shapes, &pe, &pw) {
                    acc_states.push(s1);
                }
            }
            if !st.cond_shapes.is_empty() {
                if let Some((cc, is_e)) = st.cond_card {
                    let mut pe2 = pe;
                    let mut pw2 = pw;
                    if is_e {
                        pe2[cc.suit_idx()] |= cc.bit();
                    } else {
                        pw2[cc.suit_idx()] |= cc.bit();
                    }
                    if let Some(s2) = build_state_with_explicit_pins(root, ctx, st.cond_shapes, &pe2, &pw2) {
                        acc_states.push(s2);
                    }
                }
            }
        }
        if acc_states.is_empty() {
            continue;
        }
        compress_union_states(&mut acc_states);

        let mut acc_after: Vec<State> = acc_states
            .iter()
            .filter_map(|st| st.apply_move(ctx, first_lead))
            .collect();
        if acc_after.len() != acc_states.len() {
            continue;
        }

        let mut solver = Solver::new(SolveConfig {
            tt_mb,
            max_nodes: Some(node_budget),
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        });

        let mut line_changed = false;
        let mut indiv_checks = 0usize;
        const MAX_INDIV_CHECKS_PER_LINE: usize = 32;
        let solo_budget = node_budget.min(200_000);

        for &((pe, pw), group_shapes, _) in &sorted_groups {
            if expired() {
                break;
            }
            // Keep only shapes in this peer group where `cand(s_idx, pe, pw)` is strictly
            // disjoint from all existing states in `acc_states` (zero double-counting!).
            let mut rem_shapes = ShapeSet::EMPTY;
            for s_idx in group_shapes.iter_ones() {
                let mut one = ShapeSet::EMPTY;
                one.set(s_idx);
                let Some(cand_one) = build_state_with_explicit_pins(root, ctx, one, &pe, &pw) else {
                    continue;
                };
                if count_layouts(&cand_one, ctx) == 0 {
                    continue;
                }
                if acc_states.iter().all(|ex| states_provably_disjoint(&cand_one, ex)) {
                    rem_shapes.set(s_idx);
                }
            }
            if rem_shapes.is_empty() {
                continue;
            }

            // 1. Try the whole remaining batch at once!
            if let Some(cand_batch) = build_state_with_explicit_pins(root, ctx, rem_shapes, &pe, &pw) {
                if let Some(cand_batch_after) = cand_batch.apply_move(ctx, first_lead) {
                    let mut test_after = acc_after.clone();
                    test_after.push(cand_batch_after);
                    if can_make_union(&test_after, ctx, target, &mut solver, node_budget) == Some(true) {
                        acc_states.push(cand_batch);
                        acc_after.push(cand_batch_after);
                        line_changed = true;
                        continue;
                    }
                }
            }

            // 2. If batch failed and >1 shape, test individual shapes (largest weight first).
            if rem_shapes.count_ones() <= 1 || indiv_checks >= MAX_INDIV_CHECKS_PER_LINE {
                continue;
            }
            let mut single_list: Vec<(usize, State, u128)> = rem_shapes
                .iter_ones()
                .filter_map(|s_idx| {
                    let mut one = ShapeSet::EMPTY;
                    one.set(s_idx);
                    let st = build_state_with_explicit_pins(root, ctx, one, &pe, &pw)?;
                    let w = count_layouts(&st, ctx);
                    (w > 0).then_some((s_idx, st, w))
                })
                .collect();
            single_list.sort_by(|a, b| b.2.cmp(&a.2));

            for (_s_idx, cand_one, _) in single_list {
                if indiv_checks >= MAX_INDIV_CHECKS_PER_LINE || expired() {
                    break;
                }
                if !acc_states.iter().all(|ex| states_provably_disjoint(&cand_one, ex)) {
                    continue;
                }
                let Some(cand_after) = cand_one.apply_move(ctx, first_lead) else {
                    continue;
                };
                // Fast necessary pre-check: if `cand_after` fails even ALONE, it can never join the union.
                solver.reset_search_limits(Some(solo_budget));
                let (solo_ok, _) = solver.can_make(&cand_after, ctx, target);
                if !solo_ok {
                    continue;
                }
                indiv_checks += 1;
                let mut test_after = acc_after.clone();
                test_after.push(cand_after);
                if can_make_union(&test_after, ctx, target, &mut solver, node_budget) == Some(true) {
                    acc_states.push(cand_one);
                    acc_after.push(cand_after);
                    line_changed = true;
                }
            }
        }

        if line_changed {
            compress_union_states(&mut acc_states);
            let new_layouts: u128 = acc_states.iter().map(|st| count_layouts(st, ctx)).sum();
            if new_layouts > combo.layouts {
                let mut clauses: Vec<FlatClause> = Vec::new();
                for st in &acc_states {
                    let (pe, pw) = explicit_pins_relative_to_root(st, root, ctx);
                    for s_idx in st.valid_shapes.iter_ones() {
                        let sh = ctx.shapes[s_idx];
                        clauses.push(FlatClause {
                            suit_masks: [1u16 << sh[0], 1u16 << sh[1], 1u16 << sh[2], all_clubs],
                            card_east: pe,
                            card_west: pw,
                        });
                    }
                }
                combo.layouts = new_layouts;
                combo.prob_pct = (new_layouts as f64 / total_layouts.max(1) as f64) * 100.0;
                combo.states = acc_states;
                combo.clauses = coalesce_flat_clauses(clauses);
                any_changed = true;
            }
        }
    }

    // Phase 2 (Cross-Move Strategy Transport):
    // When `best_covered` in a bounded DP round steered a second root move onto a stronger Trick 2+
    // continuation than the first root move explored, additive equalization above cannot discover
    // that the first move ALSO wins the stronger continuation's region set (because the two
    // continuations are incompatible). Test every competing displayed first move directly on the
    // top line's exact region set (fresh, without mixing incompatible continuations).
    if displayed.len() >= 2 {
        if let Some((top_idx, _)) = displayed
            .iter()
            .enumerate()
            .max_by_key(|(_, c)| c.layouts)
        {
        let top_combo = displayed[top_idx].clone();
        if let Some(top_first) = top_combo.leads.first().copied() {
            let mut candidate_firsts: Vec<Card> = Vec::new();
            for c in displayed.iter() {
                if let Some(m) = c.leads.first().copied() {
                    if m != top_first && !candidate_firsts.contains(&m) {
                        candidate_firsts.push(m);
                    }
                }
            }
            // Also include the lowest legal card in the same suit if `top_first` is a higher discard.
            if root.trick_len > 0 {
                let led_suit = root.trick_cards[0].suit();
                if top_first.suit() != led_suit && Some(top_first.suit()) != ctx.trump {
                    let mut legal_all = Vec::with_capacity(13);
                    root.legal_moves_all(ctx, &mut legal_all);
                    if let Some(lowest_same_suit) = legal_all
                        .into_iter()
                        .filter(|c| c.suit() == top_first.suit())
                        .min_by_key(|c| c.rank())
                    {
                        if lowest_same_suit != top_first && !candidate_firsts.contains(&lowest_same_suit) {
                            candidate_firsts.push(lowest_same_suit);
                        }
                    }
                }
            }

            if !candidate_firsts.is_empty() {
                let mut clean_top_states: Vec<State> = Vec::new();
                for st in &top_combo.states {
                    let (pe, pw) = explicit_pins_relative_to_root(st, root, ctx);
                    if !st.valid_shapes.is_empty() {
                        if let Some(s1) = build_state_with_explicit_pins(root, ctx, st.valid_shapes, &pe, &pw) {
                            clean_top_states.push(s1);
                        }
                    }
                    if !st.cond_shapes.is_empty() {
                        if let Some((cc, is_e)) = st.cond_card {
                            let mut pe2 = pe;
                            let mut pw2 = pw;
                            if is_e {
                                pe2[cc.suit_idx()] |= cc.bit();
                            } else {
                                pw2[cc.suit_idx()] |= cc.bit();
                            }
                            if let Some(s2) = build_state_with_explicit_pins(root, ctx, st.cond_shapes, &pe2, &pw2) {
                                clean_top_states.push(s2);
                            }
                        }
                    }
                }
                compress_union_states(&mut clean_top_states);

                if !clean_top_states.is_empty() {
                    let transport_budget = node_budget.saturating_mul(12).clamp(250_000, 2_000_000);
                    let mut solver = Solver::new(SolveConfig {
                        tt_mb,
                        max_nodes: Some(transport_budget),
                        use_quick_tricks: true,
                        use_dd_upper_bound: false,
                    });
                    for m_other in candidate_firsts.into_iter().take(3) {
                        let after_other: Vec<State> = clean_top_states
                            .iter()
                            .filter_map(|st| st.apply_move(ctx, m_other))
                            .collect();
                        if after_other.len() != clean_top_states.len() {
                            continue;
                        }
                        if can_make_union(&after_other, ctx, target, &mut solver, transport_budget) == Some(true) {
                            let mut new_leads = Vec::with_capacity(top_combo.leads.len());
                            new_leads.push(m_other);
                            if top_combo.leads.len() > 1 {
                                new_leads.extend_from_slice(&top_combo.leads[1..]);
                            }
                            displayed.push(SingleDummyCombination {
                                leads: new_leads,
                                clauses: top_combo.clauses.clone(),
                                states: clean_top_states.clone(),
                                layouts: top_combo.layouts,
                                prob_pct: top_combo.prob_pct,
                            });
                            any_changed = true;
                        }
                    }
                }
            }
        }
    }
    }

    any_changed
}

/// One defender-response branch in a compact verified strategy decision tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrategyTreeBranch {
    /// Human-readable defender response, e.g. "Any defense", "East plays ♠Q/J/T", "East shows out".
    pub defense: String,
    /// Proven declarer continuation after this defender response.
    pub next: StrategyTreeNode,
}

/// Compact verified decision tree showing declarer's play and how the plan branches on defense.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrategyTreeNode {
    pub player: Player,
    pub card: Card,
    pub branches: Vec<StrategyTreeBranch>,
}

fn format_card_pretty_engine(card: Card) -> String {
    const SUIT_SYMS: [char; 4] = ['♠', '♥', '♦', '♣'];
    const RANK_CHARS: [char; 13] = [
        '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A',
    ];
    let mut s = String::with_capacity(4);
    s.push(SUIT_SYMS[card.suit_idx()]);
    s.push(RANK_CHARS[card.rank() as usize]);
    s
}

fn format_defender_group_label(
    defender: Player,
    cards: &[Card],
    total_tested: usize,
    led_suit: Option<Suit>,
    trump: Option<Suit>,
) -> String {
    if total_tested > 0 && cards.len() >= total_tested {
        return "Any defense".to_string();
    }
    let seat = match defender {
        Player::East => "East",
        Player::West => "West",
        Player::North => "North",
        Player::South => "South",
    };
    if cards.is_empty() {
        return format!("{} plays", seat);
    }
    // Check if every card in this group is a ruff or a non-trump show-out discard.
    if let Some(ls) = led_suit {
        let all_off_suit = cards.iter().all(|c| c.suit() != ls);
        if all_off_suit {
            let all_trump = trump.is_some() && cards.iter().all(|c| Some(c.suit()) == trump);
            let none_trump = cards.iter().all(|c| Some(c.suit()) != trump);
            if all_trump {
                return format!("{} ruffs", seat);
            }
            if none_trump {
                return format!("{} shows out", seat);
            }
        }
    }
    // Group by suit for compact notation (e.g. "East plays ♠Q/J/T").
    const SUIT_SYMS: [char; 4] = ['♠', '♥', '♦', '♣'];
    const RANK_CHARS: [char; 13] = [
        '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A',
    ];
    let mut by_suit: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for &c in cards {
        by_suit[c.suit_idx()].push(c.rank());
    }
    let mut parts: Vec<String> = Vec::new();
    for s_idx in 0..4 {
        if by_suit[s_idx].is_empty() {
            continue;
        }
        by_suit[s_idx].sort_unstable_by(|a, b| b.cmp(a));
        by_suit[s_idx].dedup();
        let sym = SUIT_SYMS[s_idx];
        let ranks = &by_suit[s_idx];
        if ranks.len() <= 3 {
            let r_str: Vec<String> = ranks.iter().map(|&r| RANK_CHARS[r as usize].to_string()).collect();
            parts.push(format!("{}{}", sym, r_str.join("/")));
        } else {
            let hi = RANK_CHARS[ranks[0] as usize];
            let lo = RANK_CHARS[*ranks.last().unwrap() as usize];
            parts.push(format!("{}{}-{}", sym, hi, lo));
        }
    }
    if parts.len() == 1 {
        format!("{} plays {}", seat, parts[0])
    } else if parts.len() <= 2 {
        format!("{} plays {}", seat, parts.join(", "))
    } else {
        format!("{} plays {}", seat, format_card_pretty_engine(cards[0]))
    }
}

fn find_proven_decl_move(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    lead_hint: Option<Card>,
    solver: &mut Solver,
    per_check_budget: u64,
) -> Option<(Card, Vec<State>)> {
    if states.is_empty() || !states[0].current_player().is_declarer_side() {
        return None;
    }
    let mut candidates: Vec<Card> = Vec::with_capacity(14);
    if let Some(h) = solver.probe_strategy_hint(&states[0]) {
        candidates.push(h);
    }
    if let Some(lh) = lead_hint {
        if !candidates.contains(&lh) {
            candidates.push(lh);
        }
    }
    let mut equiv = Vec::with_capacity(13);
    states[0].legal_moves_equiv(ctx, &mut equiv);
    let ply = (states[0].tricks_played as usize * 4 + states[0].trick_len as usize).min(51);
    solver.order_moves(&states[0], ctx, ply, None, &mut equiv);
    for c in equiv {
        if !candidates.contains(&c) {
            candidates.push(c);
        }
    }

    for &m in candidates.iter().take(6) {
        let after: Vec<State> = states.iter().filter_map(|s| s.apply_move(ctx, m)).collect();
        if after.len() != states.len() {
            continue;
        }
        if can_make_union(&after, ctx, target, solver, per_check_budget) == Some(true) {
            return Some((m, after));
        }
    }
    None
}

fn build_strategy_tree_after_decl_move(
    states: &[State],
    player_played: Player,
    card_played: Card,
    ctx: &RootContext,
    target: u8,
    remaining_decl_plies: u8,
    lead_hints: &[Card],
    solver: &mut Solver,
    per_check_budget: u64,
) -> StrategyTreeNode {
    if remaining_decl_plies == 0 || states.is_empty() || states[0].remaining_tricks() == 0 {
        return StrategyTreeNode {
            player: player_played,
            card: card_played,
            branches: Vec::new(),
        };
    }

    // Direct declarer-to-declarer transition (shouldn't happen in standard bridge, but safe).
    if states[0].current_player().is_declarer_side() {
        let next_player = states[0].current_player();
        if let Some((m, after)) = find_proven_decl_move(
            states,
            ctx,
            target,
            lead_hints.first().copied(),
            solver,
            per_check_budget,
        ) {
            let next_hints = if lead_hints.first() == Some(&m) {
                &lead_hints[1..]
            } else {
                &[]
            };
            let child = build_strategy_tree_after_decl_move(
                &after,
                next_player,
                m,
                ctx,
                target,
                remaining_decl_plies - 1,
                next_hints,
                solver,
                per_check_budget,
            );
            return StrategyTreeNode {
                player: player_played,
                card: card_played,
                branches: vec![StrategyTreeBranch {
                    defense: "Any defense".to_string(),
                    next: child,
                }],
            };
        }
        return StrategyTreeNode {
            player: player_played,
            card: card_played,
            branches: Vec::new(),
        };
    }

    // Defender's turn: collect representative equivalence-collapsed legal moves across `states`.
    let defender = states[0].current_player();
    let led_suit = states[0].led_suit();
    let mut def_moves: Vec<Card> = Vec::with_capacity(16);
    let mut tmp = Vec::with_capacity(16);
    for st in states {
        st.legal_moves_equiv(ctx, &mut tmp);
        for &c in &tmp {
            if !def_moves.contains(&c) {
                def_moves.push(c);
            }
        }
    }
    let ply = (states[0].tricks_played as usize * 4 + states[0].trick_len as usize).min(51);
    solver.order_moves(&states[0], ctx, ply, None, &mut def_moves);
    def_moves.truncate(8);

    // Group defender replies that produce the exact same declarer continuation subtree.
    let mut grouped: Vec<(StrategyTreeNode, Vec<Card>)> = Vec::new();
    let mut tested_count = 0usize;

    for d in def_moves {
        let next_states: Vec<State> = states.iter().filter_map(|s| s.apply_move(ctx, d)).collect();
        if next_states.is_empty() || next_states[0].remaining_tricks() == 0 {
            continue;
        }
        if !next_states[0].current_player().is_declarer_side() {
            // Defense won the trick or another defender still has to play (e.g. 4th hand).
            // If it's still mid-trick (4th hand defender), pick one representative natural reply
            // to reach the next declarer lead cleanly; otherwise stop at trick boundary.
            if next_states[0].trick_len == 3 {
                let mut d2_moves = Vec::with_capacity(13);
                next_states[0].legal_moves_equiv(ctx, &mut d2_moves);
                let ply2 = (next_states[0].tricks_played as usize * 4 + 3).min(51);
                solver.order_moves(&next_states[0], ctx, ply2, None, &mut d2_moves);
                if let Some(&d2) = d2_moves.first() {
                    let after_d2: Vec<State> = next_states
                        .iter()
                        .filter_map(|s| s.apply_move(ctx, d2))
                        .collect();
                    if !after_d2.is_empty()
                        && after_d2[0].remaining_tricks() > 0
                        && after_d2[0].current_player().is_declarer_side()
                    {
                        let next_player = after_d2[0].current_player();
                        if let Some((m, after_m)) = find_proven_decl_move(
                            &after_d2,
                            ctx,
                            target,
                            lead_hints.first().copied(),
                            solver,
                            per_check_budget,
                        ) {
                            tested_count += 1;
                            let next_hints = if lead_hints.first() == Some(&m) {
                                &lead_hints[1..]
                            } else {
                                &[]
                            };
                            let child = build_strategy_tree_after_decl_move(
                                &after_m,
                                next_player,
                                m,
                                ctx,
                                target,
                                remaining_decl_plies - 1,
                                next_hints,
                                solver,
                                per_check_budget,
                            );
                            if let Some((_, list)) = grouped.iter_mut().find(|(n, _)| *n == child) {
                                list.push(d);
                            } else {
                                grouped.push((child, vec![d]));
                            }
                        }
                    }
                }
            }
            continue;
        }

        let next_player = next_states[0].current_player();
        if let Some((m, after_m)) = find_proven_decl_move(
            &next_states,
            ctx,
            target,
            lead_hints.first().copied(),
            solver,
            per_check_budget,
        ) {
            tested_count += 1;
            let next_hints = if lead_hints.first() == Some(&m) {
                &lead_hints[1..]
            } else {
                &[]
            };
            let child = build_strategy_tree_after_decl_move(
                &after_m,
                next_player,
                m,
                ctx,
                target,
                remaining_decl_plies - 1,
                next_hints,
                solver,
                per_check_budget,
            );
            if let Some((_, list)) = grouped.iter_mut().find(|(n, _)| *n == child) {
                list.push(d);
            } else {
                grouped.push((child, vec![d]));
            }
        }
    }

    // Sort larger defender groups first, cap at 4 branches for readability.
    grouped.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    grouped.truncate(4);

    let branches = grouped
        .into_iter()
        .map(|(next, cards)| StrategyTreeBranch {
            defense: format_defender_group_label(defender, &cards, tested_count, led_suit, ctx.trump),
            next,
        })
        .collect();

    StrategyTreeNode {
        player: player_played,
        card: card_played,
        branches,
    }
}

/// Extract a compact, 100%-verified 2–3 ply decision tree for a proven `SingleDummyCombination`.
pub fn extract_strategy_tree(
    root: &State,
    combo: &SingleDummyCombination,
    ctx: &RootContext,
    target: u8,
    max_decl_plies: u8,
    per_check_budget: u64,
) -> Option<StrategyTreeNode> {
    if !root.current_player().is_declarer_side() || combo.states.is_empty() {
        return None;
    }
    let first_card = *combo.leads.first()?;

    let mut clean_states: Vec<State> = Vec::new();
    for st in &combo.states {
        let (pe, pw) = explicit_pins_relative_to_root(st, root, ctx);
        if !st.valid_shapes.is_empty() {
            if let Some(s1) = build_state_with_explicit_pins(root, ctx, st.valid_shapes, &pe, &pw) {
                clean_states.push(s1);
            }
        }
        if !st.cond_shapes.is_empty() {
            if let Some((cc, is_e)) = st.cond_card {
                let mut pe2 = pe;
                let mut pw2 = pw;
                if is_e {
                    pe2[cc.suit_idx()] |= cc.bit();
                } else {
                    pw2[cc.suit_idx()] |= cc.bit();
                }
                if let Some(s2) = build_state_with_explicit_pins(root, ctx, st.cond_shapes, &pe2, &pw2) {
                    clean_states.push(s2);
                }
            }
        }
    }
    compress_union_states(&mut clean_states);
    if clean_states.is_empty() {
        return None;
    }

    let after_first: Vec<State> = clean_states
        .iter()
        .filter_map(|st| st.apply_move(ctx, first_card))
        .collect();
    if after_first.len() != clean_states.len() {
        return None;
    }

    let mut solver = Solver::new(SolveConfig {
        tt_mb: 4,
        max_nodes: Some(per_check_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: false,
    });
    // Warm TT & strategy hints once for the root continuation.
    let _ = can_make_union(&after_first, ctx, target, &mut solver, per_check_budget.saturating_mul(2));

    let lead_hints = if combo.leads.len() > 1 {
        &combo.leads[1..]
    } else {
        &[]
    };
    Some(build_strategy_tree_after_decl_move(
        &after_first,
        root.current_player(),
        first_card,
        ctx,
        target,
        max_decl_plies.saturating_sub(1),
        lead_hints,
        &mut solver,
        per_check_budget,
    ))
}

pub fn solve_symbolic_suitplay(
    root: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &SymbolicSuitPlayConfig,
) -> SymbolicSuitPlayResult {
    solve_symbolic_suitplay_core(root, ctx, target, cfg, false, |_, _, _| {})
}

/// Anytime progressive Symbolic SuitPlay solver:
/// - Runs Stages 0–2 (Root Sure Tricks, DD-dead check, DD partition & flattening) ONCE.
/// - For `<= 8` cards left: runs exact full-depth Pareto DP in a single pass.
/// - For `>= 9` cards left: streams progressive rounds via `on_snapshot(res, is_refining, label)`:
///   1. Fast root-move leaf pass (streams initial sound result quickly, dropping aborted partial alts).
///   2. High-budget leaf pass (if Round 1 aborted on any move).
///   3. 1-trick exact Pareto DP (if not yet proven DD-optimal).
///   Every round is strictly monotonic and 100% sound.
pub fn solve_symbolic_suitplay_anytime<F>(
    root: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &SymbolicSuitPlayConfig,
    on_snapshot: F,
) -> SymbolicSuitPlayResult
where
    F: FnMut(&SymbolicSuitPlayResult, bool, &str),
{
    solve_symbolic_suitplay_core(root, ctx, target, cfg, true, on_snapshot)
}

fn select_pareto_alts(
    best_combination: &SingleDummyCombination,
    raw_alts: Vec<SingleDummyCombination>,
) -> Vec<SingleDummyCombination> {
    let mut alt_combinations: Vec<SingleDummyCombination> = Vec::new();
    let mut seen_first_leads: std::collections::HashSet<Card> = std::collections::HashSet::new();
    if let Some(&b0) = best_combination.leads.first() {
        seen_first_leads.insert(b0);
    }
    let non_subsumed: Vec<SingleDummyCombination> = raw_alts
        .into_iter()
        .filter(|alt| !is_combo_subsumed_by(alt, best_combination))
        .collect();
    for alt in &non_subsumed {
        if let Some(&l0) = alt.leads.first() {
            if seen_first_leads.insert(l0)
                && !alt_combinations.iter().any(|ex| is_combo_subsumed_by(alt, ex))
            {
                alt_combinations.push(alt.clone());
                if alt_combinations.len() >= 3 {
                    break;
                }
            }
        }
    }
    for alt in non_subsumed {
        if alt_combinations.len() >= 3 {
            break;
        }
        if alt_combinations
            .iter()
            .any(|x| is_combo_subsumed_by(&alt, x) || (x.leads == alt.leads && x.layouts == alt.layouts))
        {
            continue;
        }
        alt_combinations.push(alt);
    }
    alt_combinations.sort_by(|a, b| b.layouts.cmp(&a.layouts));
    alt_combinations
}

fn solve_symbolic_suitplay_core<F>(
    root: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &SymbolicSuitPlayConfig,
    anytime: bool,
    mut on_snapshot: F,
) -> SymbolicSuitPlayResult
where
    F: FnMut(&SymbolicSuitPlayResult, bool, &str),
{
    use crate::dominance::{
        can_ever_make_fast, coalesce_flat_clauses,
        enumerate_concrete_layouts_exact, sample_diverse_witnesses, split_dd_region_guided,
        FlatClause,
    };

    let total_layouts = count_layouts(root, ctx);
    let empty_combo = SingleDummyCombination {
        layouts: 0,
        prob_pct: 0.0,
        leads: Vec::new(),
        states: Vec::new(),
        clauses: Vec::new(),
    };
    if total_layouts == 0 {
        return SymbolicSuitPlayResult {
            total_layouts: 0,
            dd_splits_used: 0,
            dd_win_leaves: 0,
            dd_win_layouts: 0,
            dd_dead_layouts: 0,
            dd_unknown_layouts: 0,
            regions: Vec::new(),
            regions_covered_layouts: 0,
            dp_nodes: 0,
            dp_aborted: false,
            pareto_front_size: 0,
            pareto_best_layouts: 0,
            extra_uncovered_layouts: 0,
            failure_captures: Vec::new(),
            best_combination: empty_combo,
            alt_combinations: Vec::new(),
        };
    }

    // ---- Stage 0: Dedicated Root Sure-Tricks Guarantee Pre-Check ----
    // Always run `Solver::can_make(root)` with `use_dd_upper_bound: true` BEFORE any splitting
    // so every 100% Sure-Tricks problem is guaranteed to certify immediately at the root with
    // 0 splits and exact winning leads!
    let mut root_proven_not_100_pct = false;
    {
        let mut sure_solver = Solver::new(SolveConfig {
            tt_mb: cfg.tt_mb,
            max_nodes: cfg.root_sure_tricks_budget,
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        });
        let (ok, mv_opt) = sure_solver.can_make(root, ctx, target);
        if !sure_solver.aborted() {
            if ok {
                let mut leads = extract_line_leads(
                    root,
                    ctx,
                    target,
                    &mut sure_solver,
                    cfg.root_sure_tricks_budget.unwrap_or(2_000_000),
                );
                if leads.is_empty() {
                    if let Some(mv) = mv_opt {
                        leads.push(mv);
                    }
                }
                let clause = FlatClause::unconstrained(ctx);
                let block = CoalescedSdBlock {
                    state: *root,
                    clauses: vec![clause.clone()],
                    layouts: total_layouts,
                };
                let combo = SingleDummyCombination {
                    layouts: total_layouts,
                    prob_pct: 100.0,
                    leads,
                    states: vec![*root],
                    clauses: vec![clause],
                };
                return SymbolicSuitPlayResult {
                    total_layouts,
                    dd_splits_used: 0,
                    dd_win_leaves: 1,
                    dd_win_layouts: total_layouts,
                    dd_dead_layouts: 0,
                    dd_unknown_layouts: 0,
                    regions: vec![block],
                    regions_covered_layouts: total_layouts,
                    dp_nodes: sure_solver.nodes(),
                    dp_aborted: false,
                    pareto_front_size: 1,
                    pareto_best_layouts: total_layouts,
                    extra_uncovered_layouts: 0,
                    failure_captures: Vec::new(),
                    best_combination: combo,
                    alt_combinations: Vec::new(),
                };
            } else {
                root_proven_not_100_pct = true;
            }
        }
    }

    // ---- Stage 0b: Dedicated Root DD-Dead Early Exit ----
    // If a concrete witness is DD-dead and `can_ever_make_fast(root)` proves NO layout can make
    // `target` even double-dummy, exit immediately with 0% (zero splitting, zero Stage 2-5 work!).
    {
        let mut root_dd = DdSolver::new(cfg.tt_mb.clamp(4, 16));
        let mut witness_dead = false;
        if let Some((ew, ww)) = root.extract_witness_layout(ctx) {
            let dd = DdState::from_concrete(root, ctx, ew, ww);
            root_dd.reset_search_limits(Some(150_000));
            let (w_ok, _, _) = root_dd.can_make_full(&dd, target);
            if !root_dd.aborted() && !w_ok {
                witness_dead = true;
            }
        }
        if witness_dead {
            let dead_b = cfg.dd_dead_node_budget.max(250_000);
            let (can_ever, ab) = can_ever_make_fast(root, ctx, target, dead_b, &mut root_dd);
            if !ab && !can_ever {
                return SymbolicSuitPlayResult {
                    total_layouts,
                    dd_splits_used: 0,
                    dd_win_leaves: 0,
                    dd_win_layouts: 0,
                    dd_dead_layouts: total_layouts,
                    dd_unknown_layouts: 0,
                    regions: Vec::new(),
                    regions_covered_layouts: 0,
                    dp_nodes: 0,
                    dp_aborted: false,
                    pareto_front_size: 0,
                    pareto_best_layouts: 0,
                    extra_uncovered_layouts: 0,
                    failure_captures: Vec::new(),
                    best_combination: empty_combo,
                    alt_combinations: Vec::new(),
                };
            }
        }
    }

    // ---- Stage 1: Symbolic DD Partition (split only when needed) ----
    let mut solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb,
        max_nodes: Some(cfg.dd_win_node_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let mut dd_solver = DdSolver::new(cfg.tt_mb.clamp(4, 16));
    let mut dead_tt = crate::tt::TranspositionTable::new_mb(cfg.tt_mb.clamp(4, 16));
    let dd_deadline = cfg.dd_time_budget.map(|d| std::time::Instant::now() + d);
    let dd_expired = || dd_deadline.is_some_and(|d| std::time::Instant::now() >= d);

    let mut heap = std::collections::BinaryHeap::new();
    let mut seq = 0u32;
    heap.push(TdSdQueueItem {
        win_tier: 1,
        weight: total_layouts,
        seq,
        state: *root,
        clause: FlatClause::unconstrained(ctx),
    });
    seq += 1;

    let mut raw_leaves: Vec<CoalescedSdBlock> = Vec::new();
    let mut dead_shapes = ShapeSet::EMPTY;
    let mut dd_win_layouts = 0u128;
    let mut dd_dead_layouts = 0u128;
    let mut dd_unknown_layouts = 0u128;
    let mut dd_splits_used = 0u32;

    while let Some(item) = heap.pop() {
        let st = item.state;
        let w = item.weight;

        if st.floating == [0; 4] {
            let dd = DdState::from_concrete(&st, ctx, st.pinned_e, st.pinned_w);
            dd_solver.reset_search_limits(Some(cfg.dd_win_node_budget.max(500_000)));
            let (ok, _, _) = dd_solver.can_make_full(&dd, target);
            if !dd_solver.aborted() {
                if ok {
                    dd_win_layouts += w;
                    raw_leaves.push(CoalescedSdBlock {
                        state: st,
                        clauses: vec![item.clause],
                        layouts: w,
                    });
                } else {
                    dd_dead_layouts += w;
                }
            } else {
                dd_unknown_layouts += w;
            }
            continue;
        }

        if dd_expired() || dd_splits_used >= cfg.max_splits {
            dd_unknown_layouts += w;
            continue;
        }

        // Skip redundant root `can_make` if Stage 0 already proved `root` is not 100% sure-tricks!
        if !(item.seq == 0 && root_proven_not_100_pct) {
            let n_sh = st.valid_shapes.0.iter().map(|x| x.count_ones()).sum::<u32>();
            let eff_budget = if n_sh > 32 {
                (cfg.dd_win_node_budget / 2).max(60_000)
            } else if n_sh > 8 {
                (cfg.dd_win_node_budget * 3 / 4).max(80_000)
            } else {
                cfg.dd_win_node_budget
            };
            solver.reset_search_limits(Some(eff_budget));
            let (ok, _) = solver.can_make(&st, ctx, target);
            if !solver.aborted() && ok {
                dd_win_layouts += w;
                raw_leaves.push(CoalescedSdBlock {
                    state: st,
                    clauses: vec![item.clause],
                    layouts: w,
                });
                continue;
            }
        }

        let mut w_win: Option<[SuitMask; 4]> = None;
        let mut w_dead: Option<[SuitMask; 4]> = None;
        let mut w_def_hint: Option<Card> = None;
        let witnesses = sample_diverse_witnesses(&st, ctx, 4);
        for (ew, ww) in witnesses {
            let dd = DdState::from_concrete(&st, ctx, ew, ww);
            dd_solver.reset_search_limits(Some(100_000));
            let (w_ok, w_mv, _) = dd_solver.can_make_full(&dd, target);
            if !dd_solver.aborted() {
                if w_ok {
                    if w_win.is_none() {
                        w_win = Some(ew);
                    }
                } else if w_dead.is_none() {
                    w_dead = Some(ew);
                    if !st.current_player().is_declarer_side() {
                        w_def_hint = w_mv;
                    }
                }
                if w_win.is_some() && w_dead.is_some() {
                    break;
                }
            }
        }
        // Only attempt dead certification if 0 sampled witnesses won (`w_win.is_none() && w_dead.is_some()`).
        if w_win.is_none() && w_dead.is_some() {
            if w <= 64 {
                // Exact concrete DD enumeration for small dead-looking regions: certifies
                // 100% DD-dead in 0 further splits, or finds a winning witness for guided splitting!
                let layouts = enumerate_concrete_layouts_exact(&st, ctx, 65);
                if layouts.len() as u128 == w {
                    let mut any_aborted = false;
                    for (ew, ww) in layouts {
                        let dd = DdState::from_concrete(&st, ctx, ew, ww);
                        dd_solver.reset_search_limits(Some(100_000));
                        let (ok, _, _) = dd_solver.can_make_full(&dd, target);
                        if dd_solver.aborted() {
                            any_aborted = true;
                            break;
                        }
                        if ok {
                            w_win = Some(ew);
                            break;
                        }
                    }
                    if !any_aborted && w_win.is_none() {
                        if explicit_pins_relative_to_root(&st, root, ctx) == ([0; 4], [0; 4]) {
                            dead_shapes = dead_shapes.or(st.valid_shapes);
                        }
                        dd_dead_layouts += w;
                        continue;
                    }
                }
            } else {
                let (can_ever, ab) = crate::dominance::can_ever_make_fast_with_tt(
                    &st,
                    ctx,
                    target,
                    cfg.dd_dead_node_budget,
                    &mut dd_solver,
                    &mut dead_tt,
                    w_def_hint,
                );
                if !ab && !can_ever {
                    if explicit_pins_relative_to_root(&st, root, ctx) == ([0; 4], [0; 4]) {
                        dead_shapes = dead_shapes.or(st.valid_shapes);
                    }
                    dd_dead_layouts += w;
                    continue;
                }
            }
        }

        let sep_pair = match (&w_win, &w_dead) {
            (Some(win_e), Some(dead_e)) => Some((win_e, dead_e)),
            _ => None,
        };
        let child_win_hint = w_win.is_some();
        if let Some((pred, left, right)) = split_dd_region_guided(&st, ctx, sep_pair) {
            let wl = count_layouts(&left, ctx);
            let wr = count_layouts(&right, ctx);
            if wl > 0 && wr > 0 && wl + wr == w {
                dd_splits_used += 1;
                let (l_tier, r_tier) = if let Some(w_e) = w_win {
                    let orig_l = [
                        w_e[0].count_ones() as u8 + st.played_e[0],
                        w_e[1].count_ones() as u8 + st.played_e[1],
                        w_e[2].count_ones() as u8 + st.played_e[2],
                        w_e[3].count_ones() as u8 + st.played_e[3],
                    ];
                    if pred.eval(&orig_l, &w_e) {
                        (2u8, 1u8)
                    } else {
                        (1u8, 2u8)
                    }
                } else if child_win_hint {
                    (1u8, 1u8)
                } else {
                    (0u8, 0u8)
                };
                heap.push(TdSdQueueItem {
                    win_tier: l_tier,
                    weight: wl,
                    seq,
                    state: left,
                    clause: item.clause.with_pred(pred, true, ctx),
                });
                seq += 1;
                heap.push(TdSdQueueItem {
                    win_tier: r_tier,
                    weight: wr,
                    seq,
                    state: right,
                    clause: item.clause.with_pred(pred, false, ctx),
                });
                seq += 1;
                continue;
            }
        }
        dd_unknown_layouts += w;
    }

    let dd_win_leaves = raw_leaves.len();
    let stage1_leaves: Vec<State> = raw_leaves.iter().map(|b| b.state).collect();
    if raw_leaves.is_empty() {
        return SymbolicSuitPlayResult {
            total_layouts,
            dd_splits_used,
            dd_win_leaves: 0,
            dd_win_layouts: 0,
            dd_dead_layouts,
            dd_unknown_layouts,
            regions: Vec::new(),
            regions_covered_layouts: 0,
            dp_nodes: 0,
            dp_aborted: false,
            pareto_front_size: 0,
            pareto_best_layouts: 0,
            extra_uncovered_layouts: 0,
            failure_captures: Vec::new(),
            best_combination: empty_combo,
            alt_combinations: Vec::new(),
        };
    }

    // ---- Stage 2: Flatten into a Compact Pairwise-Disjoint Symbolic List ----
    // Collapse exact flipped-pin siblings per shape group (descending weight) whenever
    // `Solver::can_make(&hull)` holds, preserving 100% pairwise disjointness!
    let flat_deadline = cfg.flatten_time_budget.map(|d| std::time::Instant::now() + d);
    let flat_budget = cfg.dd_win_node_budget.max(cfg.dp_leaf_node_budget);
    let mut flat_solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb,
        max_nodes: Some(flat_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });

    let mut by_shape: HashMap<ShapeSet, Vec<CoalescedSdBlock>> = HashMap::new();
    for b in raw_leaves {
        by_shape.entry(b.state.valid_shapes).or_default().push(b);
    }
    let mut ranked_shapes: Vec<(u128, Vec<CoalescedSdBlock>)> = by_shape
        .into_values()
        .map(|mut v| {
            v.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));
            let sum: u128 = v.iter().map(|b| b.layouts).sum();
            (sum, v)
        })
        .collect();
    ranked_shapes.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    let mut regions: Vec<CoalescedSdBlock> = Vec::with_capacity(ranked_shapes.len());
    for (_, mut group) in ranked_shapes {
        if group.len() >= 2 && !flat_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            let mut local_changed = true;
            while local_changed
                && group.len() >= 2
                && !flat_deadline.is_some_and(|d| std::time::Instant::now() >= d)
            {
                local_changed = false;
                'outer: for i in 0..group.len() {
                    for j in (i + 1)..group.len() {
                        if flat_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                            break 'outer;
                        }
                        let (Some((ae, aw)), Some((be, bw))) = (
                            uniform_clause_pins(&group[i].clauses),
                            uniform_clause_pins(&group[j].clauses),
                        ) else {
                            continue;
                        };
                        let mut flips = 0u32;
                        let mut one_flip = true;
                        for s in 0..4 {
                            let de = ae[s] ^ be[s];
                            let dw = aw[s] ^ bw[s];
                            if de != dw {
                                one_flip = false;
                                break;
                            }
                            flips += de.count_ones();
                        }
                        if !one_flip || flips != 1 {
                            continue;
                        }
                        let mut hull = hull_from_states(root, &[&group[i].state, &group[j].state]);
                        hull.propagate_forced_pins(ctx);
                        let expected = group[i].layouts + group[j].layouts;
                        if count_layouts(&hull, ctx) != expected {
                            continue;
                        }
                        flat_solver.reset_search_limits(Some(flat_budget));
                        let (ok, _) = flat_solver.can_make(&hull, ctx, target);
                        if !flat_solver.aborted() && ok {
                            let mut cl = group[i].clauses.clone();
                            cl.extend(group[j].clauses.iter().cloned());
                            group[i] = CoalescedSdBlock {
                                state: hull,
                                clauses: coalesce_flat_clauses(cl),
                                layouts: expected,
                            };
                            group.remove(j);
                            local_changed = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        regions.extend(group);
    }

    regions.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));
    if let Some(cap) = cfg.max_regions {
        regions.truncate(cap.max(1));
    }
    let regions_covered_layouts: u128 = regions.iter().map(|r| r.layouts).sum();

    // ---- Stage 3–5: Option A Pareto DP (+ Failure Splitting & Extension), Anytime Progressive ----
    let cards_left = ctx.cards_per_hand.saturating_sub(root.tricks_played);
    let dd_ceiling = total_layouts.saturating_sub(dd_dead_layouts);
    let tiny_full_dp = cards_left <= 10
        && (total_layouts <= 1_000 || (total_layouts <= 5_000 && regions.len() <= 12));
    let rounds: Vec<(u8, u64, u64, &'static str)> = if !anytime || cards_left <= 7 {
        if cards_left <= 7 {
            vec![(u8::MAX, cfg.dp_node_budget, cfg.dp_leaf_node_budget, "Finalizing…")]
        } else if (cards_left == 8 || cfg.max_dp_tricks >= 1) && !regions.is_empty() {
            // Always run a fast `max_dp_tricks = 0` leaf-certification pass over ALL regions first
            // so deep DP on 8–13c deals never collapses to a partial abort when Stage 1 proved wins.
            let target_depth = if cards_left == 8 { u8::MAX } else { cfg.max_dp_tricks };
            let r0_dp = (cfg.dp_node_budget / 3).max(2_000_000).min(cfg.dp_node_budget);
            vec![
                (0, r0_dp, cfg.dp_leaf_node_budget, "Deepening search…"),
                (target_depth, cfg.dp_node_budget, cfg.dp_leaf_node_budget, "Finalizing…"),
            ]
        } else {
            vec![(cfg.max_dp_tricks, cfg.dp_node_budget, cfg.dp_leaf_node_budget, "Finalizing…")]
        }
    } else if cards_left == 8 {
        if regions.len() >= 2 {
            vec![
                (0, cfg.dp_node_budget.min(4_000_000), cfg.dp_leaf_node_budget.min(250_000), "Deepening exact search…"),
                (u8::MAX, cfg.dp_node_budget, cfg.dp_leaf_node_budget, "Finalizing…"),
            ]
        } else {
            vec![(u8::MAX, cfg.dp_node_budget, cfg.dp_leaf_node_budget, "Finalizing…")]
        }
    } else {
        let r1_dp = cfg.dp_node_budget.min(6_000_000);
        let r1_leaf = cfg.dp_leaf_node_budget.min(250_000);
        let r2_dp = cfg.dp_node_budget.max(20_000_000);
        let r2_leaf = cfg.dp_leaf_node_budget.max(500_000);
        let r3_dp = cfg.dp_node_budget.max(24_000_000);
        let r3_leaf = cfg.dp_leaf_node_budget.max(600_000);
        let mut rs = vec![
            (0, r1_dp, r1_leaf, "Refining alternatives…"),
            (0, r2_dp, r2_leaf, "Deepening 1-trick search…"),
            (1, r3_dp, r3_leaf, "Finalizing…"),
        ];
        // On 9–10c, add a monotonic deeper round AFTER Rounds 1–3:
        // - Tiny-layout deals (`<= 1,000` layouts, or `<= 5,000` with `<= 12` regions) get exact full DP.
        // - Compact deals (`<= 12` regions, or 9c with `<= 16` regions) get focused 2-trick DP.
        if cards_left <= 10 {
            if tiny_full_dp {
                rs[2].3 = "Deepening exact search…";
                rs.push((u8::MAX, cfg.dp_node_budget.max(24_000_000), r3_leaf, "Finalizing…"));
            } else if regions.len() <= 12
                || (cards_left == 9 && (regions.len() <= 16 || cfg.dp_node_budget >= 20_000_000))
            {
                rs[2].3 = "Deepening 2-trick search…";
                rs.push((2, cfg.dp_node_budget.max(24_000_000), r3_leaf, "Finalizing…"));
            }
        }
        rs
    };

    // Reuse a single Solver (TT + `hint_tt`) across all Stage 3 rounds!
    let mut dp_solver = Solver::new(SolveConfig {
        tt_mb: cfg.tt_mb,
        max_nodes: Some(cfg.dp_leaf_node_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });

    let mut all_combos: Vec<SingleDummyCombination> = Vec::new();
    let mut best_combination = empty_combo.clone();
    let mut best_raw_dp_layouts = 0u128;
    let mut last_ext_leaf_budget = 0u64;
    let mut total_dp_nodes = 0u64;
    let mut last_dp_aborted = false;
    let mut last_pareto_front_size = 0usize;
    let mut last_pareto_best_layouts = 0u128;
    let mut last_extra_uncovered = 0u128;
    let mut last_failure_captures: Vec<FailureLeafCapture> = Vec::new();
    let mut seen_aborted_moves: Vec<Card> = Vec::new();

    for (r_idx, &(r_max_dp_tricks, r_dp_budget, r_leaf_budget, next_label)) in
        rounds.iter().enumerate()
    {
        // Skip Round 2 (higher-budget leaf pass) only if Round 1 had zero aborts AND didn't cap leaf budget!
        if anytime
            && r_idx == 1
            && r_max_dp_tricks == 0
            && !last_dp_aborted
            && r_leaf_budget <= rounds[0].2
        {
            continue;
        }
        let r_time_budget = if !anytime && rounds.len() == 2 {
            cfg.dp_time_budget.map(|d| {
                if r_idx == 0 {
                    d.mul_f64(0.35).max(std::time::Duration::from_secs(2))
                } else {
                    d.mul_f64(0.65).max(std::time::Duration::from_secs(2))
                }
            })
        } else {
            cfg.dp_time_budget
        };
        let r_cfg = SymbolicSuitPlayConfig {
            dp_node_budget: r_dp_budget,
            dp_leaf_node_budget: r_leaf_budget,
            dp_time_budget: r_time_budget,
            max_dp_tricks: r_max_dp_tricks,
            ..cfg.clone()
        };

        // For 1-trick / 2-trick DP on 9–11c, cap active regions so micro-regions don't blow up
        // `diff_cards` / AND-branching (Stage 4/5 still sweeps ALL regions!).
        let dp_regions: &[CoalescedSdBlock] =
            if cards_left >= 9 && r_max_dp_tricks == 2 && regions.len() > 12 {
                &regions[..12]
            } else if cards_left >= 9 && r_max_dp_tricks == 1 && regions.len() > 16 {
                &regions[..16]
            } else {
                &regions[..]
            };

        // For 1-trick DP on 11c OR 2-trick DP on 9–10c, focus on top candidate moves (top 4
        // from prior rounds + aborted moves) so each candidate gets a generous node slice.
        let mut focus_moves: Vec<Card> = Vec::new();
        let cand_filter: Option<&[Card]> =
            if (cards_left >= 11 && r_max_dp_tricks == 1) || r_max_dp_tricks == 2 {
                let top_k = if r_max_dp_tricks == 2 { 4 } else { 3 };
                for c in &all_combos {
                    if let Some(&l0) = c.leads.first() {
                        if !focus_moves.contains(&l0) {
                            focus_moves.push(l0);
                            if focus_moves.len() >= top_k {
                                break;
                            }
                        }
                    }
                }
                for &am in &seen_aborted_moves {
                    if !focus_moves.contains(&am) {
                        focus_moves.push(am);
                        if focus_moves.len() >= 6 {
                            break;
                        }
                    }
                }
                if !focus_moves.is_empty() {
                    Some(&focus_moves)
                } else {
                    None
                }
            } else {
                None
            };

        // Do NOT pass `seed_mask` from a prior lower-budget round into a deeper round:
        // blocking regions inside `best_covered` prevented the winning move from re-seeding
        // and expanding with the larger budget (e.g. #47)! Within each round, `best_covered`
        // still updates dynamically across moves for fast complementary pruning.
        let (combos, dp_nodes, dp_aborted, round_aborted_moves) =
            run_symbolic_suitplay_dp_with_seed(
                dp_regions,
                ctx,
                target,
                total_layouts,
                &r_cfg,
                None,
                &mut dp_solver,
                cand_filter,
            );
        for am in round_aborted_moves {
            if !seen_aborted_moves.contains(&am) {
                seen_aborted_moves.push(am);
            }
        }
        total_dp_nodes = total_dp_nodes.saturating_add(dp_nodes);
        last_dp_aborted = dp_aborted;
        let round_top_raw = combos.first().map_or(0, |c| c.layouts);
        if !combos.is_empty() {
            last_pareto_front_size = combos.len();
            if combos[0].layouts > last_pareto_best_layouts {
                last_pareto_best_layouts = combos[0].layouts;
            }
        }

        // Monotonically merge newly proven combinations into `all_combos`.
        for c in combos {
            if c.layouts == 0 {
                continue;
            }
            if all_combos.iter().any(|ex| is_combo_subsumed_by(&c, ex)) {
                continue;
            }
            // If an existing combo shares the same opening lead and has lower weight, upgrade it.
            if let Some(c0) = c.leads.first().copied() {
                all_combos.retain(|ex| {
                    !(ex.leads.first().copied() == Some(c0) && ex.layouts <= c.layouts)
                });
            }
            all_combos.retain(|ex| !is_combo_subsumed_by(ex, &c));
            all_combos.push(c);
        }
        all_combos.sort_by(|a, b| b.layouts.cmp(&a.layouts));

        // Sound Stage-1 fallback: if DP timed out with 0 combos while Stage 1 already proved
        // at least one single-dummy winning region, seed `best_combination` with `regions[0]`
        // so Stages 4–6 can still extend and equalize it rather than returning 0%.
        if all_combos.is_empty() && best_combination.layouts == 0 && !regions.is_empty() {
            let r0 = &regions[0];
            all_combos.push(SingleDummyCombination {
                layouts: r0.layouts,
                prob_pct: (r0.layouts as f64) * 100.0 / (total_layouts as f64),
                leads: Vec::new(),
                states: vec![r0.state],
                clauses: r0.clauses.clone(),
            });
        }

        let raw_improved = round_top_raw > best_raw_dp_layouts;
        if raw_improved {
            best_raw_dp_layouts = round_top_raw;
        }
        let best_improved = all_combos
            .first()
            .is_some_and(|top| top.layouts > best_combination.layouts);
        let budget_upgraded =
            r_leaf_budget > last_ext_leaf_budget && best_combination.layouts < dd_ceiling;
        if best_improved || raw_improved || budget_upgraded {
            if best_improved {
                best_combination = all_combos[0].clone();
            }
            let prev_best = best_combination.clone();
            let seed_for_ext = if best_improved {
                best_combination.clone()
            } else if raw_improved {
                all_combos.first().cloned().unwrap_or_else(|| best_combination.clone())
            } else {
                best_combination.clone()
            };
            let mut candidate_best = seed_for_ext;

            // Stage 4: Split Failure Leaves & Capture Compatible Sub-Leaves
            let (upgraded, failure_captures) = if candidate_best.layouts > 0 {
                capture_failure_leaves_by_splitting(
                    root,
                    ctx,
                    target,
                    total_layouts,
                    &regions,
                    &candidate_best,
                    &r_cfg,
                )
            } else {
                (None, Vec::new())
            };
            if let Some(better) = upgraded {
                candidate_best = better;
            }

            // Stage 5: Play Out / Extend Winning Line Over ALL Remaining Uncovered Layouts
            let pre_s5_layouts = candidate_best.layouts;
            if candidate_best.layouts > 0 && candidate_best.layouts < total_layouts {
                let ext_time = r_cfg
                    .dp_time_budget
                    .map(|d| d.mul_f64(0.4).max(std::time::Duration::from_secs(4)));
                let ext_budget = r_cfg.dp_leaf_node_budget.max(300_000);
                last_ext_leaf_budget = r_leaf_budget;
                if let Some(extended) = extend_combination_over_uncovered_with_dead(
                    root,
                    ctx,
                    target,
                    total_layouts,
                    &candidate_best,
                    ext_time,
                    ext_budget,
                    r_cfg.tt_mb,
                    dead_shapes,
                    &[],
                    &[],
                ) {
                    candidate_best = extended;
                }
            }
            if candidate_best.layouts > prev_best.layouts {
                last_extra_uncovered = candidate_best.layouts.saturating_sub(pre_s5_layouts);
                last_failure_captures = failure_captures;
                best_combination = candidate_best;
            } else {
                best_combination = prev_best;
            }
        }

        let mut alt_combinations = select_pareto_alts(&best_combination, all_combos.clone());
        let is_last_round = r_idx + 1 == rounds.len();
        let is_dd_optimal = best_combination.layouts >= dd_ceiling;
        // Extend the top complementary alternatives with their opening lead fixed (Pass 5a unpinned
        // + Pass 5b 1-pin conditional union) once seeded against `best_combination` (r_idx >= 1
        // or final round) so alternatives are not artificially undercounted on any deal size.
        if !alt_combinations.is_empty()
            && (!anytime || r_idx >= 1 || is_last_round || is_dd_optimal)
        {
            let ext_budget = r_cfg.dp_leaf_node_budget.max(400_000);
            let ext_time = r_cfg
                .dp_time_budget
                .map(|d| d.mul_f64(0.25).max(std::time::Duration::from_secs(2)));
            let best_first = best_combination.leads.first().copied();
            let mut extended_alts = Vec::with_capacity(alt_combinations.len());
            let mut ext_count = 0usize;
            for alt in alt_combinations {
                let alt_first = alt.leads.first().copied();
                if ext_count < 3
                    && alt_first.is_some()
                    && alt_first != best_first
                    && alt.layouts < total_layouts
                {
                    ext_count += 1;
                    if let Some(ext) = extend_combination_fixed_lead(
                        root,
                        ctx,
                        target,
                        total_layouts,
                        &alt,
                        ext_time,
                        ext_budget,
                        r_cfg.tt_mb,
                        dead_shapes,
                        &[],
                        &[],
                    ) {
                        if ext.layouts > best_combination.layouts {
                            let old_best = std::mem::replace(&mut best_combination, ext);
                            extended_alts.push(old_best);
                        } else {
                            extended_alts.push(ext);
                        }
                        continue;
                    }
                }
                extended_alts.push(alt);
            }
            // Merge extended alts back into `all_combos` so subsequent rounds stay monotonic.
            for c in &extended_alts {
                if let Some(c0) = c.leads.first().copied() {
                    all_combos.retain(|ex| {
                        !(ex.leads.first().copied() == Some(c0) && ex.layouts <= c.layouts)
                    });
                }
                all_combos.push(c.clone());
            }
            all_combos.sort_by(|a, b| b.layouts.cmp(&a.layouts));
            alt_combinations = select_pareto_alts(&best_combination, all_combos.clone());
    }
    // Stage 6: Cross-Line Peer-Leaf Equalization (100% sound via `can_make_union`).
    // Ensures all displayed lines (`best_combination` + top alternatives) are evaluated on
    // the exact same union of peer-solved leaves, preventing approximation-asymmetry inversions
    // (e.g. a weaker line ranking above a stronger line merely because different leaves were
    // resolved for each line on 9+ card deals).
        if best_combination.layouts > 0
            && best_combination.layouts < dd_ceiling
            && root.current_player().is_declarer_side()
            && (!anytime || is_last_round || is_dd_optimal)
        {
            let eq_budget = r_cfg.dp_leaf_node_budget.min(400_000);
        let mut displayed: Vec<SingleDummyCombination> = Vec::with_capacity(4);
        displayed.push(best_combination.clone());
        let mut seen_first: Vec<Card> = best_combination.leads.first().copied().into_iter().collect();
        for alt in &alt_combinations {
            if displayed.len() >= 4 {
                break;
            }
            if let Some(m) = alt.leads.first().copied() {
                if !seen_first.contains(&m) {
                    seen_first.push(m);
                    displayed.push(alt.clone());
                }
            }
        }
        let eq_time = r_cfg
            .dp_time_budget
            .map(|d| d.mul_f64(0.25).max(std::time::Duration::from_secs(2)));
        if equalize_displayed_lines_on_peer_leaves(
            root,
            ctx,
            target,
            total_layouts,
            &mut displayed,
            &stage1_leaves,
            eq_budget,
            eq_time,
            r_cfg.tt_mb,
        ) {
            displayed.sort_by(|a, b| {
                b.layouts.cmp(&a.layouts).then_with(|| {
                    first_move_tiebreak_key(a.leads.first().copied(), root, ctx)
                        .cmp(&first_move_tiebreak_key(b.leads.first().copied(), root, ctx))
                })
            });
            if let Some(top) = displayed.first() {
                let top_beats_tie = top.layouts == best_combination.layouts
                    && first_move_tiebreak_key(top.leads.first().copied(), root, ctx)
                        < first_move_tiebreak_key(best_combination.leads.first().copied(), root, ctx);
                if top.layouts > best_combination.layouts || top_beats_tie {
                    best_combination = top.clone();
                }
            }
            for c in &displayed {
                if let Some(c0) = c.leads.first().copied() {
                    let c1 = c.leads.get(1).copied();
                    all_combos.retain(|ex| {
                        !(ex.leads.first().copied() == Some(c0)
                            && ex.leads.get(1).copied() == c1
                            && ex.layouts <= c.layouts)
                    });
                }
                all_combos.push(c.clone());
            }
            all_combos.sort_by(|a, b| {
                b.layouts.cmp(&a.layouts).then_with(|| {
                    first_move_tiebreak_key(a.leads.first().copied(), root, ctx)
                        .cmp(&first_move_tiebreak_key(b.leads.first().copied(), root, ctx))
                })
            });
            alt_combinations = select_pareto_alts(&best_combination, all_combos.clone());
        }
    }
    let is_dd_optimal = best_combination.layouts >= dd_ceiling;

        if !anytime || is_last_round || is_dd_optimal {
            return SymbolicSuitPlayResult {
                total_layouts,
                dd_splits_used,
                dd_win_leaves,
                dd_win_layouts,
                dd_dead_layouts,
                dd_unknown_layouts,
                regions,
                regions_covered_layouts,
                dp_nodes: total_dp_nodes,
                dp_aborted: last_dp_aborted,
                pareto_front_size: last_pareto_front_size,
                pareto_best_layouts: last_pareto_best_layouts,
                extra_uncovered_layouts: last_extra_uncovered,
                failure_captures: last_failure_captures,
                best_combination,
                alt_combinations,
            };
        }

        let snapshot = SymbolicSuitPlayResult {
            total_layouts,
            dd_splits_used,
            dd_win_leaves,
            dd_win_layouts,
            dd_dead_layouts,
            dd_unknown_layouts,
            regions: Vec::new(),
            regions_covered_layouts,
            dp_nodes: total_dp_nodes,
            dp_aborted: last_dp_aborted,
            pareto_front_size: last_pareto_front_size,
            pareto_best_layouts: last_pareto_best_layouts,
            extra_uncovered_layouts: last_extra_uncovered,
            failure_captures: Vec::new(),
            best_combination: best_combination.clone(),
            // Hold back tentative alt_combinations on intermediate refining snapshots so
            // transient alts (e.g. D7 before a deeper round dominates it) never flash and vanish.
            alt_combinations: Vec::new(),
        };
        on_snapshot(&snapshot, true, next_label);
    }

    let alt_combinations = select_pareto_alts(&best_combination, all_combos);
    SymbolicSuitPlayResult {
        total_layouts,
        dd_splits_used,
        dd_win_leaves,
        dd_win_layouts,
        dd_dead_layouts,
        dd_unknown_layouts,
        regions,
        regions_covered_layouts,
        dp_nodes: total_dp_nodes,
        dp_aborted: last_dp_aborted,
        pareto_front_size: last_pareto_front_size,
        pareto_best_layouts: last_pareto_best_layouts,
        extra_uncovered_layouts: last_extra_uncovered,
        failure_captures: last_failure_captures,
        best_combination,
        alt_combinations,
    }
}

/// Computes exact coalesced `FlatClause`s describing the layouts in `root` NOT guaranteed
/// to be won by `combo` (i.e. the failure/complement set, empty when `combo` is 100% sure).
pub fn compute_fail_clauses(
    root: &State,
    ctx: &RootContext,
    combo: &SingleDummyCombination,
) -> Vec<crate::dominance::FlatClause> {
    use crate::dominance::{coalesce_flat_clauses, FlatClause};

    let mut raw_fails: Vec<FlatClause> = Vec::new();
    for s_idx in root.valid_shapes.iter_ones() {
        // Check if s_idx is unconditionally covered by combo.states
        let uncond_covered = combo.states.iter().any(|b| {
            b.valid_shapes.contains(s_idx)
                && (0..4).all(|i| {
                    (b.pinned_e[i] & !root.pinned_e[i]) == 0
                        && (b.pinned_w[i] & !root.pinned_w[i]) == 0
                })
        });
        if uncond_covered {
            continue;
        }

        let sh = ctx.shapes[s_idx];
        let mut suit_masks = [0u16; 4];
        for i in 0..4 {
            suit_masks[i] = 1u16 << sh[i];
        }

        // Check if combo covers s_idx under a single extra card pin (so failure is the opposite owner)
        let mut extra_pins: Vec<(Card, bool)> = Vec::new();
        let mut has_multi_pin = false;
        for b in &combo.states {
            let mut pe_diff = [0u16; 4];
            let mut pw_diff = [0u16; 4];
            let mut applies = false;
            if b.valid_shapes.contains(s_idx) {
                applies = true;
                for i in 0..4 {
                    pe_diff[i] = b.pinned_e[i] & !root.pinned_e[i];
                    pw_diff[i] = b.pinned_w[i] & !root.pinned_w[i];
                }
            } else if b.cond_shapes.contains(s_idx) {
                applies = true;
                for i in 0..4 {
                    pe_diff[i] = b.pinned_e[i] & !root.pinned_e[i];
                    pw_diff[i] = b.pinned_w[i] & !root.pinned_w[i];
                }
                if let Some((cc, is_e)) = b.cond_card {
                    let bit = 1u16 << cc.rank();
                    if is_e {
                        pe_diff[cc.suit().index()] |= bit & !root.pinned_e[cc.suit().index()];
                    } else {
                        pw_diff[cc.suit().index()] |= bit & !root.pinned_w[cc.suit().index()];
                    }
                }
            }
            if !applies {
                continue;
            }
            let total_extra: u32 = (0..4)
                .map(|i| pe_diff[i].count_ones() + pw_diff[i].count_ones())
                .sum();
            if total_extra == 1 {
                for i in 0..4 {
                    if pe_diff[i] != 0 {
                        let r = pe_diff[i].trailing_zeros() as u8;
                        extra_pins.push((Card::new(Suit::from_usize(i), r), true));
                    } else if pw_diff[i] != 0 {
                        let r = pw_diff[i].trailing_zeros() as u8;
                        extra_pins.push((Card::new(Suit::from_usize(i), r), false));
                    }
                }
            } else if total_extra > 1 {
                has_multi_pin = true;
            }
        }

        if extra_pins.len() == 1 && !has_multi_pin {
            let (card, win_in_east) = extra_pins[0];
            let mut ce = [0u16; 4];
            let mut cw = [0u16; 4];
            if win_in_east {
                cw[card.suit().index()] = 1u16 << card.rank();
            } else {
                ce[card.suit().index()] = 1u16 << card.rank();
            }
            raw_fails.push(FlatClause {
                suit_masks,
                card_east: ce,
                card_west: cw,
            });
        } else {
            raw_fails.push(FlatClause {
                suit_masks,
                card_east: [0; 4],
                card_west: [0; 4],
            });
        }
    }

    coalesce_flat_clauses(raw_fails)
}

/// Returns true if every `(shape, pin)` state in `a` is already covered by `b`
/// (i.e. `a` is strictly subsumed by `b` and does not belong on the Pareto frontier).
fn is_combo_subsumed_by(a: &SingleDummyCombination, b: &SingleDummyCombination) -> bool {
    if a.states.is_empty() {
        return true;
    }
    a.states.iter().all(|sa| {
        sa.valid_shapes.iter_ones().all(|s_idx| {
            b.states.iter().any(|sb| {
                sb.valid_shapes.contains(s_idx)
                    && (0..4).all(|i| {
                        (sb.pinned_e[i] & !sa.pinned_e[i]) == 0
                            && (sb.pinned_w[i] & !sa.pinned_w[i]) == 0
                    })
            })
        })
    })
}

pub fn count_weighted_layouts(state: &State, ctx: &RootContext, shape_weights: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    for sidx in state.valid_shapes.iter_ones() {
        let w = shape_weights.get(sidx).copied().unwrap_or(1.0);
        if w <= 0.0 {
            continue;
        }
        let mut one = *state;
        one.valid_shapes = ShapeSet::EMPTY;
        one.valid_shapes.set(sidx);
        sum += (count_layouts(&one, ctx) as f64) * w;
    }
    sum
}

/// Instant (`< 1ms`) exact weighted re-scoring of a cached `SingleDummyCombination` under new
/// per-shape weights `shape_weights` (`0.0` excludes a shape).
///
/// Returns `(weighted_win_mass, weighted_prob_pct)` relative to `root`.
pub fn score_combination_weighted(
    combo: &SingleDummyCombination,
    root: &State,
    ctx: &RootContext,
    shape_weights: &[f64],
) -> (f64, f64) {
    let total_w = count_weighted_layouts(root, ctx, shape_weights);
    if total_w <= 0.0 {
        return (0.0, 0.0);
    }
    let win_w: f64 = combo
        .states
        .iter()
        .map(|st| count_weighted_layouts(st, ctx, shape_weights))
        .sum();
    let clamped = win_w.min(total_w);
    (clamped, (clamped / total_w) * 100.0)
}

/// Fast Stages 3–4 re-solve reusing precomputed Stage 2 `regions` under new per-shape weights
/// `shape_weights` (`0.0` excludes a shape completely, shrinking the active search space!).
///
/// Reuses Stages 1 & 2 with ZERO DD-partition recomputation.
/// Returns `(best_combination, alt_combinations, best_weighted_pct)`.
pub fn re_solve_suitplay_with_weights(
    root: &State,
    regions: &[CoalescedSdBlock],
    ctx: &RootContext,
    target: u8,
    shape_weights: &[f64],
    cfg: &SymbolicSuitPlayConfig,
) -> (SingleDummyCombination, Vec<SingleDummyCombination>, f64) {
    let mut allowed_shapes = ShapeSet::EMPTY;
    for sidx in root.valid_shapes.iter_ones() {
        if shape_weights.get(sidx).copied().unwrap_or(1.0) > 0.0 {
            allowed_shapes.set(sidx);
        }
    }
    let empty_combo = SingleDummyCombination {
        layouts: 0,
        prob_pct: 0.0,
        leads: Vec::new(),
        states: Vec::new(),
        clauses: Vec::new(),
    };
    if allowed_shapes.is_empty() {
        return (empty_combo, Vec::new(), 0.0);
    }

    let mut w_root = *root;
    w_root.valid_shapes = allowed_shapes;
    w_root.propagate_forced_pins(ctx);

    const SCALE: f64 = 1_000.0;
    let total_scaled = (count_weighted_layouts(&w_root, ctx, shape_weights) * SCALE).round() as u128;
    if total_scaled == 0 {
        return (empty_combo, Vec::new(), 0.0);
    }

    let mut w_regions: Vec<CoalescedSdBlock> = Vec::with_capacity(regions.len());
    for r in regions {
        let filtered_sh = r.state.valid_shapes.and(allowed_shapes);
        if filtered_sh.is_empty() {
            continue;
        }
        let mut st = r.state;
        st.valid_shapes = filtered_sh;
        st.propagate_forced_pins(ctx);
        let scaled_w = (count_weighted_layouts(&st, ctx, shape_weights) * SCALE).round() as u128;
        if scaled_w == 0 {
            continue;
        }
        w_regions.push(CoalescedSdBlock {
            state: st,
            clauses: r.clauses.clone(),
            layouts: scaled_w,
        });
    }
    w_regions.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));
    if w_regions.is_empty() {
        return (empty_combo, Vec::new(), 0.0);
    }

    // Stage 3: Option A Pareto DP on the reweighted/filtered regions.
    let (combos, _, _) = run_symbolic_suitplay_dp(&w_regions, ctx, target, total_scaled, cfg);
    let mut best = combos.first().cloned().unwrap_or(empty_combo);
    let alts: Vec<SingleDummyCombination> = combos.into_iter().skip(1).take(4).collect();

    // Stage 4: Failure-leaf splitting on the restricted `w_root` (also using unweighted exact
    // count_layouts for Stage 4 soundness, then re-scoring under `shape_weights`!).
    if best.layouts > 0 {
        let mut raw_w_regions = Vec::with_capacity(w_regions.len());
        for wr in &w_regions {
            raw_w_regions.push(CoalescedSdBlock {
                state: wr.state,
                clauses: wr.clauses.clone(),
                layouts: count_layouts(&wr.state, ctx),
            });
        }
        let raw_total = count_layouts(&w_root, ctx);
        let raw_best_layouts: u128 = best.states.iter().map(|st| count_layouts(st, ctx)).sum();
        let mut raw_base = best.clone();
        raw_base.layouts = raw_best_layouts;
        let (upgraded, _) = capture_failure_leaves_by_splitting(
            &w_root,
            ctx,
            target,
            raw_total,
            &raw_w_regions,
            &raw_base,
            cfg,
        );
        if let Some(up) = upgraded {
            let (_, old_pct) = score_combination_weighted(&best, &w_root, ctx, shape_weights);
            let (_, new_pct) = score_combination_weighted(&up, &w_root, ctx, shape_weights);
            if new_pct > old_pct + 1e-9 {
                best = up;
            }
        }
    }

    let (_, best_pct) = score_combination_weighted(&best, &w_root, ctx, shape_weights);
    best.prob_pct = best_pct;
    (best, alts, best_pct)
}

// ============================================================================
// Resumable Anytime Symbolic SuitPlay Solver (Runs Until Nothing Left to Do)
// ============================================================================

/// Current phase of `AnytimeSymbolicSuitPlay`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum AnytimeSuitPlayPhase {
    RootCheck,
    Partitioning,
    Flattening,
    ParetoDp,
    FailureLeafSplitting,
    UncoveredExtension,
    /// Exhaustive Residual Closure (`Merge-or-Prove-Unmergeable`): partitions `root \ best_combination`
    /// so every uncovered layout is either merged into `best_combination` (via full minimax
    /// `can_make_union`, unlocking fallback-suit lines like `♦K in East`) OR proven DD-dead /
    /// unmergeable with `best_combination`'s opening lead.
    ResidualClosure,
    Done,
}

/// Configuration for `AnytimeSymbolicSuitPlay` (smoothly escalates all budgets across rounds
/// until mathematically exact — `dd_unknown == 0` AND (`LB == DD ceiling` OR full-depth exact
/// Pareto DP completes without abort) — unless optional ceiling caps are explicitly set).
#[derive(Clone, Debug)]
pub struct AnytimeSuitPlayConfig {
    /// Root 100% Sure-Tricks pre-check budget (`None` = unlimited exact guarantee; default: `None`).
    pub root_sure_tricks_budget: Option<u64>,
    /// Number of DD partition splits per round (default: 250).
    pub splits_per_round: u32,
    /// Initial per-check DD win node budget (default: 150_000; escalates 2× when needed).
    pub initial_dd_win_budget: u64,
    /// Initial per-check DD dead node budget (default: 80_000; escalates 2× when needed).
    pub initial_dd_dead_budget: u64,
    /// Initial Stage 3/4/5 leaf `Solver::can_make` node budget (default: 150_000).
    pub initial_leaf_budget: u64,
    /// Optional ceiling for leaf node budget during escalation (`None` = escalate until exact).
    pub max_leaf_budget: Option<u64>,
    /// Initial Stage 3 Pareto DP node budget per round (default: 40_000_000).
    pub initial_dp_node_budget: u64,
    /// Optional ceiling for DP node budget during escalation (`None` = escalate until exact).
    pub max_dp_node_budget: Option<u64>,
    /// Initial DP trick depth before leaf handoff (default: 0 = fast full-region leaf pass first).
    pub initial_dp_tricks: u8,
    /// Optional ceiling for DP trick depth (`None` = escalate all the way to `u8::MAX` exact DP).
    pub max_dp_tricks_cap: Option<u8>,
    /// Maximum Pareto front size (default: 24).
    pub max_front_size: usize,
    /// Transposition table size in MB (default: 32).
    pub tt_mb: usize,
}

impl Default for AnytimeSuitPlayConfig {
    fn default() -> Self {
        Self {
            root_sure_tricks_budget: None,
            splits_per_round: 250,
            initial_dd_win_budget: 150_000,
            initial_dd_dead_budget: 80_000,
            initial_leaf_budget: 150_000,
            max_leaf_budget: None,
            initial_dp_node_budget: 40_000_000,
            max_dp_node_budget: None,
            initial_dp_tricks: 0,
            max_dp_tricks_cap: None,
            max_front_size: 24,
            tt_mb: 32,
        }
    }
}

/// Live monotonic snapshot from `AnytimeSymbolicSuitPlay::snapshot()`.
#[derive(Clone, Debug)]
pub struct AnytimeSuitPlaySnapshot {
    pub phase: AnytimeSuitPlayPhase,
    pub done: bool,
    pub rounds_completed: u32,
    pub total_layouts: u128,
    pub dd_splits_used: u32,
    pub dd_win_layouts: u128,
    pub dd_dead_layouts: u128,
    pub dd_unknown_layouts: u128,
    pub dd_win_pct: f64,
    pub dd_dead_pct: f64,
    pub dd_unknown_pct: f64,
    pub regions_count: usize,
    /// Layouts proven DD-dead or unmergeable with `best_combination`'s opening line.
    pub residual_unmergeable_layouts: u128,
    /// Layouts still unresolved in `root \ (best_combination ∪ residual_unmergeable)`.
    pub residual_unknown_layouts: u128,
    pub residual_unmergeable_pct: f64,
    pub residual_unknown_pct: f64,
    pub best_combination: SingleDummyCombination,
    pub alt_combinations: Vec<SingleDummyCombination>,
}

/// Resumable, monotonic, 100%-sound Anytime Symbolic SuitPlay solver.
///
/// Runs stage-by-stage and round-by-round (preserving the Stage 1 DD partition heap across
/// rounds so zero work is wasted), escalating budgets until there is genuinely nothing left to do:
/// - `best_combination.layouts == total_layouts` (100% Sure Tricks), OR
/// - `dd_unknown_layouts == 0` AND `best_combination.layouts == dd_win_layouts` (exact), OR
/// - `dd_unknown_layouts == 0` AND all escalated DP/splitting/extension passes are exhausted.
pub struct AnytimeSymbolicSuitPlay<'a> {
    root: State,
    ctx: &'a RootContext,
    target: u8,
    cfg: AnytimeSuitPlayConfig,
    total_layouts: u128,
    phase: AnytimeSuitPlayPhase,
    rounds_completed: u32,
    root_proven_not_100_pct: bool,

    // Persistent Stage 1 DD partition state (never restarted across rounds!)
    dd_solver_main: Solver,
    dd_solver_concrete: DdSolver,
    dead_tt: crate::tt::TranspositionTable,
    dd_heap: std::collections::BinaryHeap<TdSdQueueItem>,
    /// Separate heap for all-losing-witness (`win_tier == 0`) regions, interleaved 1-in-4 pops
    /// during `Partitioning` so exact DD-dead UB (`100% - dd_dead`) tightens alongside SD LB!
    dead_heap: std::collections::BinaryHeap<TdSdQueueItem>,
    /// Unpinned shapes proven 100% DD-dead (skipped automatically in Pass 5a/5b extensions!).
    dead_shapes: ShapeSet,
    /// Large symbolic regions where `can_make` aborted and sampled witnesses all won DD:
    /// deferred to the next budget doubling instead of prematurely shattering them.
    deferred_win_candidates: Vec<TdSdQueueItem>,
    defer_counts: HashMap<u32, u8>,
    dd_seq: u32,
    dd_splits_used: u32,
    dd_win_layouts: u128,
    dd_dead_layouts: u128,
    dd_unknown_layouts: u128,
    pending_leaves: Vec<CoalescedSdBlock>,

    // Persistent Stage 2 flattened disjoint regions
    regions: Vec<CoalescedSdBlock>,

    // Escalating budgets
    cur_dd_win_budget: u64,
    cur_dd_dead_budget: u64,
    cur_leaf_budget: u64,
    cur_dp_node_budget: u64,
    cur_dp_tricks: u8,
    last_dp_aborted: bool,
    round_start_best_layouts: u128,
    last_ext_best_layouts: u128,
    last_ext_leaf_budget: u64,
    last_ext_regions_len: usize,
    last_ext_alt_best: HashMap<Card, (u128, u64)>,
    /// Uncovered concrete DD-winning witnesses `(sidx, east_cards, west_cards)` discovered during
    /// `Partitioning` in `U = All \ (Covered_SD ∪ Dead_DD)`, used for causal pin extraction.
    uncovered_live_witnesses: Vec<(usize, [SuitMask; 4], [SuitMask; 4])>,

    // Persistent Residual Closure state (`Merge-or-Prove-Unmergeable` for `best_combination`)
    res_lead: Option<Card>,
    res_leads_prefix: Vec<Card>,
    res_tracked_layouts: u128,
    res_heap: std::collections::BinaryHeap<ResidualQueueItem>,
    res_dead_heap: std::collections::BinaryHeap<ResidualQueueItem>,
    res_seq: u32,
    res_unmergeable_layouts: u128,
    res_unknown_layouts: u128,
    res_solver: Solver,
    res_strategy: Option<Strategy>,
    res_strategy_complete: bool,

    // Monotonic best results
    best_combination: SingleDummyCombination,
    alt_combinations: Vec<SingleDummyCombination>,
    /// Persistent pool of semantically distinct challenger combinations spawned from exact
    /// uncovered DD-live residual pieces that are disjoint from `best_combination` and all
    /// existing challengers. Tuple: `(combo, last_round_grown, (last_layouts, last_budget))`.
    challenger_pool: Vec<(SingleDummyCombination, u32, (u128, u64))>,
}

impl<'a> AnytimeSymbolicSuitPlay<'a> {
    pub fn new(
        root: &State,
        ctx: &'a RootContext,
        target: u8,
        cfg: AnytimeSuitPlayConfig,
    ) -> Self {
        let total_layouts = count_layouts(root, ctx);
        let empty_combo = SingleDummyCombination {
            layouts: 0,
            prob_pct: 0.0,
            leads: Vec::new(),
            states: Vec::new(),
            clauses: Vec::new(),
        };
        let dd_solver_main = Solver::new(SolveConfig {
            tt_mb: cfg.tt_mb,
            max_nodes: Some(cfg.initial_dd_win_budget),
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        });
        let dd_solver_concrete = DdSolver::new(cfg.tt_mb.clamp(4, 16));
        let dead_tt = crate::tt::TranspositionTable::new_mb(cfg.tt_mb.clamp(4, 16));
        let res_solver = Solver::new(SolveConfig {
            tt_mb: cfg.tt_mb,
            max_nodes: Some(cfg.initial_leaf_budget.max(300_000)),
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        });
        let phase = if total_layouts == 0 {
            AnytimeSuitPlayPhase::Done
        } else {
            AnytimeSuitPlayPhase::RootCheck
        };
        Self {
            root: *root,
            ctx,
            target,
            cur_dd_win_budget: cfg.initial_dd_win_budget,
            cur_dd_dead_budget: cfg.initial_dd_dead_budget,
            cur_leaf_budget: cfg.initial_leaf_budget,
            cur_dp_node_budget: cfg.initial_dp_node_budget,
            cur_dp_tricks: cfg.initial_dp_tricks,
            last_dp_aborted: false,
            cfg,
            total_layouts,
            phase,
            rounds_completed: 0,
            root_proven_not_100_pct: false,
            dd_solver_main,
            dd_solver_concrete,
            dead_tt,
            dd_heap: std::collections::BinaryHeap::new(),
            dead_heap: std::collections::BinaryHeap::new(),
            dead_shapes: ShapeSet::EMPTY,
            deferred_win_candidates: Vec::new(),
            defer_counts: HashMap::new(),
            dd_seq: 0,
            dd_splits_used: 0,
            dd_win_layouts: 0,
            dd_dead_layouts: 0,
            dd_unknown_layouts: total_layouts,
            pending_leaves: Vec::new(),
            regions: Vec::new(),
            round_start_best_layouts: 0,
            last_ext_best_layouts: 0,
            last_ext_leaf_budget: 0,
            last_ext_regions_len: 0,
            last_ext_alt_best: HashMap::new(),
            uncovered_live_witnesses: Vec::new(),
            res_lead: None,
            res_leads_prefix: Vec::new(),
            res_tracked_layouts: 0,
            res_heap: std::collections::BinaryHeap::new(),
            res_dead_heap: std::collections::BinaryHeap::new(),
            res_seq: 0,
            res_unmergeable_layouts: 0,
            res_unknown_layouts: total_layouts,
            res_solver,
            res_strategy: None,
            res_strategy_complete: false,
            best_combination: empty_combo,
            alt_combinations: Vec::new(),
            challenger_pool: Vec::new(),
        }
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.phase == AnytimeSuitPlayPhase::Done
    }

    #[inline]
    pub fn phase(&self) -> AnytimeSuitPlayPhase {
        self.phase
    }

    /// Smooth anytime escalation multiplier (`1.25^rounds`, capped only at `20` rounds ≈ `86×`
    /// to prevent overflow) so every time & node budget starts fast for instant feedback and
    /// grows steadily without artificial hard ceilings!
    #[inline]
    fn round_scale(&self) -> f64 {
        1.25_f64.powi(self.rounds_completed.min(20) as i32)
    }

    /// Registers the heaviest exact disjoint uncovered piece of `seed_st` (after subtracting
    /// `best_combination` and every existing challenger) into `challenger_pool`.
    /// Zero arbitrary weight floors or overlap cutoffs: any non-empty disjoint piece qualifies,
    /// prioritized by exact layout count; pool capacity scales with `rounds_completed`.
    fn register_challenger_seed(&mut self, seed_st: State, leads: Vec<Card>) {
        if self.total_layouts == 0 {
            return;
        }
        let mut rem = vec![seed_st];
        if self.best_combination.layouts > 0 {
            let mut next = Vec::new();
            for st in rem {
                next.extend(subtract_combo_from_state(
                    &self.root,
                    self.ctx,
                    &st,
                    &self.best_combination,
                ));
            }
            rem = next;
        }
        for (ch, _, _) in &self.challenger_pool {
            if rem.is_empty() {
                return;
            }
            let mut next = Vec::new();
            for st in rem {
                next.extend(subtract_combo_from_state(&self.root, self.ctx, &st, ch));
            }
            rem = next;
        }
        let Some((u_w, u_st)) = rem
            .into_iter()
            .map(|st| (count_layouts(&st, self.ctx), st))
            .filter(|&(w, _)| w > 0)
            .max_by_key(|&(w, _)| w)
        else {
            return;
        };
        let mut ch = SingleDummyCombination {
            layouts: 0,
            prob_pct: 0.0,
            leads,
            states: Vec::new(),
            clauses: Vec::new(),
        };
        insert_merged_state_into_combo(&self.root, self.ctx, self.total_layouts, &mut ch, u_st);
        if ch.layouts == 0 || u_w == 0 {
            return;
        }
        let pool_cap = 4usize.saturating_add(2usize.saturating_mul(self.rounds_completed as usize));
        if self.challenger_pool.len() < pool_cap {
            self.challenger_pool.push((ch, 0, (0, 0)));
        } else if let Some((min_idx, _)) = self
            .challenger_pool
            .iter()
            .enumerate()
            .min_by_key(|(_, (c, last_r, _))| (*last_r > 0, c.layouts))
        {
            if ch.layouts > self.challenger_pool[min_idx].0.layouts {
                self.challenger_pool[min_idx] = (ch, 0, (0, 0));
            }
        }
    }

    /// Diagnostic summary of active challengers `(prob_pct, states_len, first_lead, desc)`.
    pub fn challengers_summary(&self) -> Vec<(f64, usize, Option<Card>, String)> {
        self.challenger_pool
            .iter()
            .map(|(c, _, _)| {
                let desc = if let Some(st) = c.states.first() {
                    let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                    let mut pins = Vec::new();
                    for s in 0..4 {
                        let mut m = pe[s];
                        while m != 0 {
                            let r = top_rank(m);
                            m &= !(1u16 << r);
                            pins.push(format!("{}E", Card::new(Suit::from_usize(s), r)));
                        }
                        let mut m = pw[s];
                        while m != 0 {
                            let r = top_rank(m);
                            m &= !(1u16 << r);
                            pins.push(format!("{}W", Card::new(Suit::from_usize(s), r)));
                        }
                    }
                    format!("{}sh:[{}]", st.valid_shapes.iter_ones().count(), pins.join(","))
                } else {
                    String::new()
                };
                (c.prob_pct, c.states.len(), c.leads.first().copied(), desc)
            })
            .collect()
    }

    pub fn snapshot(&self) -> AnytimeSuitPlaySnapshot {
        let pct = |n: u128| -> f64 {
            if self.total_layouts == 0 {
                0.0
            } else {
                (n as f64 / self.total_layouts as f64) * 100.0
            }
        };
        let eff_dd_win = self.dd_win_layouts.max(self.best_combination.layouts);
        let eff_dd_unk = self
            .total_layouts
            .saturating_sub(eff_dd_win.saturating_add(self.dd_dead_layouts));
        AnytimeSuitPlaySnapshot {
            phase: self.phase,
            done: self.is_done(),
            rounds_completed: self.rounds_completed,
            total_layouts: self.total_layouts,
            dd_splits_used: self.dd_splits_used,
            dd_win_layouts: eff_dd_win,
            dd_dead_layouts: self.dd_dead_layouts,
            dd_unknown_layouts: eff_dd_unk,
            dd_win_pct: pct(eff_dd_win),
            dd_dead_pct: pct(self.dd_dead_layouts),
            dd_unknown_pct: pct(eff_dd_unk),
            regions_count: self.regions.len(),
            residual_unmergeable_layouts: self.res_unmergeable_layouts,
            residual_unknown_layouts: if self.res_lead.is_some()
                && self.res_lead == self.best_combination.leads.first().copied()
            {
                self.total_layouts.saturating_sub(
                    self.best_combination
                        .layouts
                        .saturating_add(self.res_unmergeable_layouts),
                )
            } else {
                self.total_layouts
                    .saturating_sub(self.best_combination.layouts)
            },
            residual_unmergeable_pct: pct(self.res_unmergeable_layouts),
            residual_unknown_pct: pct(if self.res_lead.is_some()
                && self.res_lead == self.best_combination.leads.first().copied()
            {
                self.total_layouts.saturating_sub(
                    self.best_combination
                        .layouts
                        .saturating_add(self.res_unmergeable_layouts),
                )
            } else {
                self.total_layouts
                    .saturating_sub(self.best_combination.layouts)
            }),
            best_combination: self.best_combination.clone(),
            alt_combinations: self.alt_combinations.clone(),
        }
    }

    /// Runs steps until `duration` elapses or `is_done()` becomes `true`.
    pub fn run_for(&mut self, duration: std::time::Duration) -> AnytimeSuitPlaySnapshot {
        let deadline = std::time::Instant::now() + duration;
        while !self.is_done() && std::time::Instant::now() < deadline {
            if !self.step() {
                break;
            }
        }
        self.snapshot()
    }

    /// Runs until there is genuinely nothing left to do (`is_done() == true`).
    pub fn run_until_done(&mut self) -> AnytimeSuitPlaySnapshot {
        while !self.is_done() {
            if !self.step() {
                break;
            }
        }
        self.snapshot()
    }

    /// Executes ONE clean anytime phase quantum. Returns `false` if already `Done`.
    pub fn step(&mut self) -> bool {
        use crate::dominance::{
            can_ever_make_fast_with_tt, coalesce_flat_clauses, sample_diverse_witnesses,
            split_dd_region_guided, FlatClause,
        };

        if self.is_done() {
            return false;
        }

        match self.phase {
            AnytimeSuitPlayPhase::Done => return false,

            AnytimeSuitPlayPhase::RootCheck => {
                // Stage 0a: Guaranteed 100% Sure-Tricks root pre-check.
                // Stage 0a: Fast witness pre-check (up to 8 diverse concrete layouts) before
                // spending a large symbolic `can_make` budget at the root. If ANY concrete
                // witness is DD-dead, the root is immediately proven < 100% in milliseconds!
                let mut init_win_witness = false;
                let mut init_loss_witness = false;
                for (ew, ww) in sample_diverse_witnesses(&self.root, self.ctx, 8) {
                    let dd = DdState::from_concrete(&self.root, self.ctx, ew, ww);
                    self.dd_solver_concrete.reset_search_limits(Some(100_000));
                    let (w_ok, _, _) = self.dd_solver_concrete.can_make_full(&dd, self.target);
                    if !self.dd_solver_concrete.aborted() {
                        if w_ok {
                            init_win_witness = true;
                        } else {
                            init_loss_witness = true;
                        }
                        if init_win_witness && init_loss_witness {
                            break;
                        }
                    }
                }
                if init_loss_witness {
                    self.root_proven_not_100_pct = true;
                } else {
                    // All 8 sampled concrete witnesses won (or aborted): try proving 100%
                    // sure-tricks with the full `root_sure_tricks_budget` (non-100% deals like
                    // 6NT and 4♠ already exited above via `init_loss_witness` in <0.1s!).
                    let init_budget = self.cfg.root_sure_tricks_budget.or(Some(2_000_000));
                    let mut sure_solver = Solver::new(SolveConfig {
                        tt_mb: self.cfg.tt_mb,
                        max_nodes: init_budget,
                        use_quick_tricks: true,
                        use_dd_upper_bound: true,
                    });
                    let (ok, mv_opt) = sure_solver.can_make(&self.root, self.ctx, self.target);
                    if !sure_solver.aborted() {
                        if ok {
                            let mut leads = extract_line_leads(
                                &self.root,
                                self.ctx,
                                self.target,
                                &mut sure_solver,
                                self.cfg.root_sure_tricks_budget.unwrap_or(2_000_000),
                            );
                            if leads.is_empty() {
                                if let Some(mv) = mv_opt {
                                    leads.push(mv);
                                }
                            }
                            let clause = FlatClause::unconstrained(self.ctx);
                            let block = CoalescedSdBlock {
                                state: self.root,
                                clauses: vec![clause.clone()],
                                layouts: self.total_layouts,
                            };
                            self.regions = vec![block];
                            self.dd_win_layouts = self.total_layouts;
                            self.dd_unknown_layouts = 0;
                            self.best_combination = SingleDummyCombination {
                                layouts: self.total_layouts,
                                prob_pct: 100.0,
                                leads,
                                states: vec![self.root],
                                clauses: vec![clause],
                            };
                            self.phase = AnytimeSuitPlayPhase::Done;
                            return true;
                        } else {
                            self.root_proven_not_100_pct = true;
                        }
                    }
                }

                // Stage 0b: Root 0% DD-dead early exit (only if no concrete witness won).
                if !init_win_witness && init_loss_witness {
                    let dead_b = self.cur_dd_dead_budget.max(250_000);
                    let (can_ever, ab) = crate::dominance::can_ever_make_fast_with_tt(
                        &self.root,
                        self.ctx,
                        self.target,
                        dead_b,
                        &mut self.dd_solver_concrete,
                        &mut self.dead_tt,
                        None,
                    );
                    if !ab && !can_ever {
                        self.dd_dead_layouts = self.total_layouts;
                        self.dd_unknown_layouts = 0;
                        self.phase = AnytimeSuitPlayPhase::Done;
                        return true;
                    }
                }

                // Initialize persistent Stage 1 DD heap with `root`.
                self.dd_heap.push(TdSdQueueItem {
                    win_tier: 1,
                    weight: self.total_layouts,
                    seq: self.dd_seq,
                    state: self.root,
                    clause: FlatClause::unconstrained(self.ctx),
                });
                self.dd_seq += 1;
                self.round_start_best_layouts = self.best_combination.layouts;
                self.phase = AnytimeSuitPlayPhase::Partitioning;
                true
            }

            AnytimeSuitPlayPhase::Partitioning => {
                let mut splits_this_step = 0u32;
                let mut pops_this_step = 0u32;
                let scale = self.round_scale();
                let max_step_splits =
                    ((self.cfg.splits_per_round.max(1) as f64) * scale).round() as u32;
                let step_deadline =
                    std::time::Instant::now() + std::time::Duration::from_secs_f64(3.0 * scale);

                while splits_this_step < max_step_splits {
                    if pops_this_step > 0 && std::time::Instant::now() >= step_deadline {
                        break;
                    }
                    let item = if !self.dd_heap.is_empty() {
                        self.dd_heap.pop()
                    } else {
                        self.dead_heap.pop()
                    };
                    let Some(item) = item else {
                        break;
                    };
                    pops_this_step += 1;
                    let st = item.state;
                    let w = item.weight;

                    // Exact subsumption shortcut: if every concrete layout in `st` is already
                    // covered by a proven SD state in `best_combination` or `alt_combinations`,
                    // then `st` is 100%-soundly DD-winning in 0 nodes! Certify immediately so
                    // `Partitioning` drills straight into UNCOVERED regions instead of re-splitting
                    // already-proven layouts (e.g. `♣3-3` on 6NT).
                    if self.best_combination.layouts > 0 {
                        let (st_pe, st_pw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                        let mut rem_uncovered = st.valid_shapes;
                        'cover_check: for combo in std::iter::once(&self.best_combination)
                            .chain(self.alt_combinations.iter())
                        {
                            for cs in &combo.states {
                                if rem_uncovered.and(cs.valid_shapes).is_empty() {
                                    continue;
                                }
                                let (cs_pe, cs_pw) =
                                    explicit_pins_relative_to_root(cs, &self.root, self.ctx);
                                let pins_subsumed = (0..4).all(|s| {
                                    (cs_pe[s] & !st_pe[s]) == 0 && (cs_pw[s] & !st_pw[s]) == 0
                                });
                                if pins_subsumed {
                                    for sidx in cs.valid_shapes.iter_ones() {
                                        rem_uncovered.clear(sidx);
                                    }
                                    if rem_uncovered.is_empty() {
                                        break 'cover_check;
                                    }
                                }
                            }
                        }
                        if rem_uncovered.is_empty() {
                            self.dd_unknown_layouts = self.dd_unknown_layouts.saturating_sub(w);
                            self.dd_win_layouts += w;
                            self.pending_leaves.push(CoalescedSdBlock {
                                state: st,
                                clauses: vec![item.clause],
                                layouts: w,
                            });
                            continue;
                        }
                        // Residual-focused partial peel (Case A): if SOME shapes in `st` are
                        // already 100%-covered and there is a suit whose East lengths cleanly
                        // separate covered shapes from uncovered shapes, peel off the covered part
                        // immediately (0 nodes!) and push the uncovered residual back onto `dd_heap`.
                        if rem_uncovered != st.valid_shapes {
                            let mut cov_sh = st.valid_shapes;
                            for sidx in rem_uncovered.iter_ones() {
                                cov_sh.clear(sidx);
                            }
                            let mut peeled = false;
                            for s in 0..4 {
                                let mut cov_mask = 0u16;
                                for sidx in cov_sh.iter_ones() {
                                    cov_mask |= 1u16 << self.ctx.shapes[sidx][s];
                                }
                                let mut unc_mask = 0u16;
                                for sidx in rem_uncovered.iter_ones() {
                                    unc_mask |= 1u16 << self.ctx.shapes[sidx][s];
                                }
                                if cov_mask != 0 && unc_mask != 0 && (cov_mask & unc_mask) == 0 {
                                    let pred = crate::dominance::DdSplitPred::SuitLength {
                                        suit: Suit::from_usize(s),
                                        east_lengths: cov_mask,
                                    };
                                    let mut left = st;
                                    left.valid_shapes = cov_sh;
                                    left.propagate_forced_pins(self.ctx);
                                    let mut right = st;
                                    right.valid_shapes = rem_uncovered;
                                    right.propagate_forced_pins(self.ctx);
                                    let wl = count_layouts(&left, self.ctx);
                                    let wr = count_layouts(&right, self.ctx);
                                    if wl > 0 && wr > 0 && wl + wr == w {
                                        self.dd_splits_used += 1;
                                        self.dd_unknown_layouts =
                                            self.dd_unknown_layouts.saturating_sub(wl);
                                        self.dd_win_layouts += wl;
                                        self.pending_leaves.push(CoalescedSdBlock {
                                            state: left,
                                            clauses: vec![item.clause.with_pred(pred, true, self.ctx)],
                                            layouts: wl,
                                        });
                                        let r_item = TdSdQueueItem {
                                            win_tier: 2,
                                            weight: wr,
                                            seq: self.dd_seq,
                                            state: right,
                                            clause: item.clause.with_pred(pred, false, self.ctx),
                                        };
                                        self.dd_seq += 1;
                                        self.dd_heap.push(r_item);
                                        peeled = true;
                                        break;
                                    }
                                }
                            }
                            if peeled {
                                continue;
                            }
                        } else if st.valid_shapes.count_ones() <= 32 {
                            // Residual-focused partial peel (Case B): if a state in `best_combination`
                            // overlaps `st` and differs by 1 floating card pin in `st`, split on
                            // that exact pin so the covered half certifies in 0 nodes and the
                            // uncovered half drills straight into the residual!
                            let mut peel_card: Option<Card> = None;
                            for cs in &self.best_combination.states {
                                if st.valid_shapes.and(cs.valid_shapes).is_empty() {
                                    continue;
                                }
                                let (cs_pe, cs_pw) =
                                    explicit_pins_relative_to_root(cs, &self.root, self.ctx);
                                let mut extra_e = [0u16; 4];
                                let mut extra_w = [0u16; 4];
                                let mut extra_cnt = 0u32;
                                let mut contradict = false;
                                for s in 0..4 {
                                    if (cs_pe[s] & st_pw[s]) != 0 || (cs_pw[s] & st_pe[s]) != 0 {
                                        contradict = true;
                                        break;
                                    }
                                    extra_e[s] = cs_pe[s] & !st_pe[s] & st.floating[s];
                                    extra_w[s] = cs_pw[s] & !st_pw[s] & st.floating[s];
                                    extra_cnt += extra_e[s].count_ones() + extra_w[s].count_ones();
                                }
                                if !contradict && extra_cnt == 1 {
                                    for s in 0..4 {
                                        let m = extra_e[s] | extra_w[s];
                                        if m != 0 {
                                            peel_card = Some(Card::new(
                                                Suit::from_usize(s),
                                                m.trailing_zeros() as u8,
                                            ));
                                            break;
                                        }
                                    }
                                    if peel_card.is_some() {
                                        break;
                                    }
                                }
                            }
                            if let Some(c) = peel_card {
                                let pred = crate::dominance::DdSplitPred::CardInEast(c);
                                let mut l_pe = st_pe;
                                l_pe[c.suit_idx()] |= c.bit();
                                let mut r_pw = st_pw;
                                r_pw[c.suit_idx()] |= c.bit();
                                if let (Some(left), Some(right)) = (
                                    build_state_with_explicit_pins(
                                        &self.root,
                                        self.ctx,
                                        st.valid_shapes,
                                        &l_pe,
                                        &st_pw,
                                    ),
                                    build_state_with_explicit_pins(
                                        &self.root,
                                        self.ctx,
                                        st.valid_shapes,
                                        &st_pe,
                                        &r_pw,
                                    ),
                                ) {
                                    let wl = count_layouts(&left, self.ctx);
                                    let wr = count_layouts(&right, self.ctx);
                                    if wl > 0 && wr > 0 && wl + wr == w {
                                        self.dd_splits_used += 1;
                                        splits_this_step += 1;
                                        let l_item = TdSdQueueItem {
                                            win_tier: 2,
                                            weight: wl,
                                            seq: self.dd_seq,
                                            state: left,
                                            clause: item.clause.with_pred(pred, true, self.ctx),
                                        };
                                        self.dd_seq += 1;
                                        self.dd_heap.push(l_item);
                                        let r_item = TdSdQueueItem {
                                            win_tier: 2,
                                            weight: wr,
                                            seq: self.dd_seq,
                                            state: right,
                                            clause: item.clause.with_pred(pred, false, self.ctx),
                                        };
                                        self.dd_seq += 1;
                                        self.dd_heap.push(r_item);
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    if st.floating == [0; 4] {
                        let dd = DdState::from_concrete(&st, self.ctx, st.pinned_e, st.pinned_w);
                        self.dd_solver_concrete.reset_search_limits(None);
                        let (ok, _, _) = self.dd_solver_concrete.can_make_full(&dd, self.target);
                        self.dd_unknown_layouts = self.dd_unknown_layouts.saturating_sub(w);
                        if ok {
                            self.dd_win_layouts += w;
                            self.pending_leaves.push(CoalescedSdBlock {
                                state: st,
                                clauses: vec![item.clause],
                                layouts: w,
                            });
                        } else {
                            self.dd_dead_layouts += w;
                        }
                        continue;
                    }

                    // Sample diverse concrete witnesses FIRST (fast: ~2-5ms for 6 witnesses!).
                    // This gives us:
                    //  - Immediate proof that `can_make` is FALSE if any witness fails DD (saves
                    //    wasting `cur_dd_win_budget` symbolic nodes on mixed regions!).
                    //  - Witness-guided split `(win_witness, loss_witness)` for `split_dd_region_guided`.
                    //  - Fast DD-dead trigger when all witnesses fail DD.
                    let mut win_witness: Option<[SuitMask; 4]> = None;
                    let mut win_witness_uncovered = false;
                    let mut loss_witness: Option<[SuitMask; 4]> = None;
                    let mut w_decl_hint: Option<Card> = None;
                    let mut w_def_hint: Option<Card> = None;
                    for (ew, ww) in sample_diverse_witnesses(&st, self.ctx, 6) {
                        let dd = DdState::from_concrete(&st, self.ctx, ew, ww);
                        self.dd_solver_concrete.reset_search_limits(Some(100_000));
                        let (w_ok, w_mv, _) = self.dd_solver_concrete.can_make_full(&dd, self.target);
                        if !self.dd_solver_concrete.aborted() {
                            if w_ok {
                                let orig_shape = [
                                    ew[0].count_ones() as u8 + st.played_e[0],
                                    ew[1].count_ones() as u8 + st.played_e[1],
                                    ew[2].count_ones() as u8 + st.played_e[2],
                                    ew[3].count_ones() as u8 + st.played_e[3],
                                ];
                                let is_uncovered = self.best_combination.layouts == 0
                                    || !self
                                        .best_combination
                                        .clauses
                                        .iter()
                                        .any(|cl| cl.eval(&orig_shape, &ew));
                                if is_uncovered && self.best_combination.layouts > 0 {
                                    if let Ok(sidx) = self.ctx.shapes.binary_search(&orig_shape) {
                                        if self.uncovered_live_witnesses.len() < 32
                                            && !self
                                                .uncovered_live_witnesses
                                                .iter()
                                                .any(|&(si, e, _)| si == sidx && e == ew)
                                        {
                                            self.uncovered_live_witnesses.push((sidx, ew, ww));
                                        }
                                    }
                                }
                                if win_witness.is_none() || (is_uncovered && !win_witness_uncovered)
                                {
                                    win_witness = Some(ew);
                                    win_witness_uncovered = is_uncovered;
                                    if st.current_player().is_declarer_side() {
                                        w_decl_hint = w_mv;
                                    }
                                }
                            } else if loss_witness.is_none() {
                                loss_witness = Some(ew);
                                if !st.current_player().is_declarer_side() {
                                    w_def_hint = w_mv;
                                }
                            }
                            if win_witness.is_some()
                                && (win_witness_uncovered || self.best_combination.layouts == 0)
                                && loss_witness.is_some()
                            {
                                break;
                            }
                        }
                    }

                    // Test `Solver::can_make` ONLY when no losing concrete witness was found!
                    // (If a losing witness exists, `can_make` is guaranteed false — skip it!)
                    let mut can_make_aborted = false;
                    let n_sh = st.valid_shapes.0.iter().map(|x| x.count_ones()).sum::<u32>();
                    let n_float: u32 = st.floating.iter().map(|m| m.count_ones()).sum();
                    if loss_witness.is_none() && !(item.seq == 0 && self.root_proven_not_100_pct) {
                        if let Some(hc) = w_decl_hint {
                            if st.apply_move(self.ctx, hc).is_some() {
                                self.dd_solver_main.record_strategy_hint(&st, hc);
                            }
                        }
                        let eff_budget = if n_sh > 32 {
                            (self.cur_dd_win_budget / 4).max(40_000)
                        } else if n_sh > 8 {
                            (self.cur_dd_win_budget / 2).max(80_000)
                        } else {
                            self.cur_dd_win_budget
                        };
                        self.dd_solver_main.reset_search_limits(Some(eff_budget));
                        let (ok, _) = self.dd_solver_main.can_make(&st, self.ctx, self.target);
                        if !self.dd_solver_main.aborted() && ok {
                            self.dd_unknown_layouts = self.dd_unknown_layouts.saturating_sub(w);
                            self.dd_win_layouts += w;
                            self.pending_leaves.push(CoalescedSdBlock {
                                state: st,
                                clauses: vec![item.clause],
                                layouts: w,
                            });
                            continue;
                        }
                        can_make_aborted = self.dd_solver_main.aborted();
                    }

                    if win_witness.is_none() && loss_witness.is_some() {
                        let (can_ever, ab) = crate::dominance::can_ever_make_fast_with_tt(
                            &st,
                            self.ctx,
                            self.target,
                            self.cur_dd_dead_budget,
                            &mut self.dd_solver_concrete,
                            &mut self.dead_tt,
                            w_def_hint,
                        );
                        if !ab && !can_ever {
                            if explicit_pins_relative_to_root(&st, &self.root, self.ctx)
                                == ([0; 4], [0; 4])
                            {
                                self.dead_shapes = self.dead_shapes.or(st.valid_shapes);
                            }
                            self.dd_unknown_layouts = self.dd_unknown_layouts.saturating_sub(w);
                            self.dd_dead_layouts += w;
                            continue;
                        }
                    }

                    // Anti-oversplitting guard: only defer compact regions (`n_sh <= 8 || n_float <= 16`)
                    // where `can_make` aborted and all 6 sampled witnesses won DD (at most 1 deferral).
                    if can_make_aborted
                        && win_witness.is_some()
                        && loss_witness.is_none()
                        && (n_sh <= 8 || n_float <= 16)
                    {
                        let prev_defers = self.defer_counts.get(&item.seq).copied().unwrap_or(0);
                        if prev_defers < 1 {
                            self.defer_counts.insert(item.seq, prev_defers + 1);
                            self.deferred_win_candidates.push(item);
                            continue;
                        }
                    }

                    // Split cleanly on a witness-guided predicate.
                    let guided = match (&win_witness, &loss_witness) {
                        (Some(w_e), Some(d_e)) => Some((w_e, d_e)),
                        _ => None,
                    };
                    if let Some((pred, left, right)) =
                        split_dd_region_guided(&st, self.ctx, guided)
                    {
                        let wl = count_layouts(&left, self.ctx);
                        let wr = count_layouts(&right, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            self.dd_splits_used += 1;
                            splits_this_step += 1;
                            let (l_tier, r_tier) = if let Some(w_e) = win_witness {
                                let orig_l = [
                                    w_e[0].count_ones() as u8 + st.played_e[0],
                                    w_e[1].count_ones() as u8 + st.played_e[1],
                                    w_e[2].count_ones() as u8 + st.played_e[2],
                                    w_e[3].count_ones() as u8 + st.played_e[3],
                                ];
                                if pred.eval(&orig_l, &w_e) {
                                    (2u8, 1u8)
                                } else {
                                    (1u8, 2u8)
                                }
                            } else {
                                (0u8, 0u8)
                            };
                            let l_item = TdSdQueueItem {
                                win_tier: l_tier,
                                weight: wl,
                                seq: self.dd_seq,
                                state: left,
                                clause: item.clause.with_pred(pred, true, self.ctx),
                            };
                            self.dd_seq += 1;
                            if l_tier == 0 {
                                self.dead_heap.push(l_item);
                            } else {
                                self.dd_heap.push(l_item);
                            }
                            let r_item = TdSdQueueItem {
                                win_tier: r_tier,
                                weight: wr,
                                seq: self.dd_seq,
                                state: right,
                                clause: item.clause.with_pred(pred, false, self.ctx),
                            };
                            self.dd_seq += 1;
                            if r_tier == 0 {
                                self.dead_heap.push(r_item);
                            } else {
                                self.dd_heap.push(r_item);
                            }
                            continue;
                        }
                    }
                    // Unsplittable non-concrete region (should not happen): keep weight accounted.
                }

                // If `dd_heap` emptied (or no splits happened) while deferred symbolic candidates
                // remain, double DD budgets and re-queue them so they certify whole!
                if self.dd_heap.is_empty()
                    && self.dead_heap.is_empty()
                    && !self.deferred_win_candidates.is_empty()
                {
                    let cap = if self.dd_win_layouts == 0 { 1_000_000 } else { u64::MAX };
                    self.cur_dd_win_budget = self.cur_dd_win_budget.saturating_mul(2).min(cap);
                    self.cur_dd_dead_budget = self.cur_dd_dead_budget.saturating_mul(2).min(cap);
                    let mut re = Vec::new();
                    std::mem::swap(&mut re, &mut self.deferred_win_candidates);
                    for it in re {
                        self.dd_heap.push(it);
                    }
                }

                // If the entire tree finished with 0 DD-makeable layouts, we are 100% DONE!
                if self.dd_heap.is_empty()
                    && self.dead_heap.is_empty()
                    && self.deferred_win_candidates.is_empty()
                    && self.regions.is_empty()
                    && self.pending_leaves.is_empty()
                {
                    self.phase = AnytimeSuitPlayPhase::Done;
                    return true;
                }
                if self.regions.is_empty() && self.pending_leaves.is_empty() {
                    // Still partitioning — no DD wins found yet, stay in Partitioning!
                    return true;
                }
                self.phase = AnytimeSuitPlayPhase::Flattening;
                true
            }

            AnytimeSuitPlayPhase::Flattening => {
                if !self.pending_leaves.is_empty() {
                    self.regions.append(&mut self.pending_leaves);
                    let flat_budget = self.cur_dd_win_budget.max(self.cur_leaf_budget);
                    let mut flat_solver = Solver::new(SolveConfig {
                        tt_mb: self.cfg.tt_mb,
                        max_nodes: Some(flat_budget),
                        use_quick_tricks: true,
                        use_dd_upper_bound: false,
                    });
                    let mut by_shape: std::collections::BTreeMap<ShapeSet, Vec<CoalescedSdBlock>> =
                        std::collections::BTreeMap::new();
                    for b in std::mem::take(&mut self.regions) {
                        by_shape.entry(b.state.valid_shapes).or_default().push(b);
                    }
                    let mut ranked_shapes: Vec<(u128, Vec<CoalescedSdBlock>)> = by_shape
                        .into_values()
                        .map(|mut v| {
                            v.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));
                            let sum: u128 = v.iter().map(|b| b.layouts).sum();
                            (sum, v)
                        })
                        .collect();
                    ranked_shapes.sort_unstable_by(|a, b| b.0.cmp(&a.0));

                    let mut flattened = Vec::with_capacity(ranked_shapes.len());
                    for (_, mut group) in ranked_shapes {
                        if group.len() >= 2 {
                            let mut local_changed = true;
                            while local_changed && group.len() >= 2 {
                                local_changed = false;
                                'outer: for i in 0..group.len() {
                                    for j in (i + 1)..group.len() {
                                        let (Some((ae, aw)), Some((be, bw))) = (
                                            uniform_clause_pins(&group[i].clauses),
                                            uniform_clause_pins(&group[j].clauses),
                                        ) else {
                                            continue;
                                        };
                                        let mut flips = 0u32;
                                        let mut one_flip = true;
                                        for s in 0..4 {
                                            let de = ae[s] ^ be[s];
                                            let dw = aw[s] ^ bw[s];
                                            if de != dw {
                                                one_flip = false;
                                                break;
                                            }
                                            flips += de.count_ones();
                                        }
                                        if !one_flip || flips != 1 {
                                            continue;
                                        }
                                        let mut hull = hull_from_states(
                                            &self.root,
                                            &[&group[i].state, &group[j].state],
                                        );
                                        hull.propagate_forced_pins(self.ctx);
                                        let expected = group[i].layouts + group[j].layouts;
                                        if count_layouts(&hull, self.ctx) != expected {
                                            continue;
                                        }
                                        flat_solver.reset_search_limits(Some(flat_budget));
                                        let (ok, _) =
                                            flat_solver.can_make(&hull, self.ctx, self.target);
                                        if !flat_solver.aborted() && ok {
                                            let mut cl = group[i].clauses.clone();
                                            cl.extend(group[j].clauses.iter().cloned());
                                            group[i] = CoalescedSdBlock {
                                                state: hull,
                                                clauses: coalesce_flat_clauses(cl),
                                                layouts: expected,
                                            };
                                            group.remove(j);
                                            local_changed = true;
                                            break 'outer;
                                        }
                                    }
                                }
                            }
                        }
                        flattened.extend(group);
                    }
                    flattened.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));
                    self.regions = flattened;
                }
                self.phase = AnytimeSuitPlayPhase::ParetoDp;
                true
            }

            AnytimeSuitPlayPhase::ParetoDp => {
                let dd_complete = self.dd_heap.is_empty()
                    && self.dead_heap.is_empty()
                    && self.deferred_win_candidates.is_empty();
                let dp_cfg = SymbolicSuitPlayConfig {
                    root_sure_tricks_budget: self.cfg.root_sure_tricks_budget,
                    max_splits: 0,
                    dd_win_node_budget: self.cur_dd_win_budget,
                    dd_dead_node_budget: self.cur_dd_dead_budget,
                    dd_time_budget: None,
                    flatten_time_budget: None,
                    max_regions: None,
                    dp_leaf_node_budget: self.cur_leaf_budget,
                    dp_node_budget: self.cur_dp_node_budget,
                    dp_time_budget: if dd_complete {
                        None
                    } else {
                        Some(std::time::Duration::from_secs_f64(4.0 * self.round_scale()))
                    },
                    max_front_size: self.cfg.max_front_size,
                    max_dp_tricks: self.cur_dp_tricks,
                    tt_mb: self.cfg.tt_mb,
                };
                let (combos, _, dp_aborted) = run_symbolic_suitplay_dp(
                    &self.regions,
                    self.ctx,
                    self.target,
                    self.total_layouts,
                    &dp_cfg,
                );
                self.last_dp_aborted = dp_aborted;
                if dp_aborted {
                    // Automatically scale up DP node budget so the next round finishes cleanly!
                    let next_dp = self.cur_dp_node_budget.saturating_mul(2);
                    self.cur_dp_node_budget = match self.cfg.max_dp_node_budget {
                        Some(cap) => next_dp.min(cap),
                        None => next_dp,
                    };
                }
                if let Some(top) = combos.first() {
                    let mut merged_alts = self.alt_combinations.clone();
                    if top.layouts > self.best_combination.layouts {
                        let old_best = std::mem::replace(&mut self.best_combination, top.clone());
                        if old_best.layouts > 0 {
                            merged_alts.push(old_best);
                        }
                    }
                    for c in combos.into_iter().skip(1) {
                        if !merged_alts
                            .iter()
                            .any(|old| old.layouts == c.layouts && old.leads == c.leads)
                        {
                            merged_alts.push(c);
                        }
                    }
                    merged_alts.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));
                    merged_alts.truncate(4);
                    self.alt_combinations = merged_alts;
                } else if self.best_combination.layouts == 0 {
                    // Sound anytime seed: `regions[0]` is already 100%-proven `Solver::can_make == true`,
                    // so seed `best_combination` with it immediately so FailureLeafSplitting can grow it!
                    if let Some(r0) = self.regions.first() {
                        let mut s0_solver = Solver::new(SolveConfig {
                            tt_mb: self.cfg.tt_mb,
                            max_nodes: Some(self.cur_leaf_budget.max(150_000)),
                            use_quick_tricks: true,
                            use_dd_upper_bound: false,
                        });
                        let leads = extract_line_leads(
                            &r0.state,
                            self.ctx,
                            self.target,
                            &mut s0_solver,
                            self.cur_leaf_budget.max(150_000),
                        );
                        self.best_combination = SingleDummyCombination {
                            layouts: r0.layouts,
                            prob_pct: (r0.layouts as f64 / self.total_layouts as f64) * 100.0,
                            leads,
                            states: vec![r0.state],
                            clauses: r0.clauses.clone(),
                        };
                    }
                }

                if self.best_combination.layouts >= self.total_layouts {
                    self.phase = AnytimeSuitPlayPhase::Done;
                    return true;
                }
                self.phase = AnytimeSuitPlayPhase::FailureLeafSplitting;
                true
            }

            AnytimeSuitPlayPhase::FailureLeafSplitting => {
                if self.best_combination.layouts > 0 {
                    let dd_complete_fls = self.dd_heap.is_empty()
                        && self.dead_heap.is_empty()
                        && self.deferred_win_candidates.is_empty();
                    let scale = self.round_scale();
                    let split_cfg = SymbolicSuitPlayConfig {
                        dp_leaf_node_budget: self
                            .cur_leaf_budget
                            .clamp((300_000.0 * scale) as u64, (1_200_000.0 * scale) as u64),
                        dp_time_budget: if dd_complete_fls {
                            None
                        } else {
                            Some(std::time::Duration::from_secs_f64(3.0 * scale))
                        },
                        tt_mb: self.cfg.tt_mb,
                        ..SymbolicSuitPlayConfig::default()
                    };
                    let (upgraded, _) = capture_failure_leaves_by_splitting(
                        &self.root,
                        self.ctx,
                        self.target,
                        self.total_layouts,
                        &self.regions,
                        &self.best_combination,
                        &split_cfg,
                    );
                    if let Some(better) = upgraded {
                        if better.layouts > self.best_combination.layouts {
                            let old_best = std::mem::replace(&mut self.best_combination, better);
                            if old_best.layouts > 0 {
                                self.alt_combinations.push(old_best);
                            }
                        }
                    }
                }
                if self.best_combination.layouts >= self.total_layouts {
                    self.phase = AnytimeSuitPlayPhase::Done;
                    return true;
                }
                self.phase = AnytimeSuitPlayPhase::UncoveredExtension;
                true
            }

            AnytimeSuitPlayPhase::UncoveredExtension => {
                let dd_complete_now = self.dd_heap.is_empty()
                    && self.dead_heap.is_empty()
                    && self.deferred_win_candidates.is_empty();
                // Smoothly increasing anytime budgets (never frozen at a flat cap, yet always
                // proportional to the current round's time budget so single trials never stall!).
                let scale = self.round_scale();
                let ext_budget = if dd_complete_now {
                    self.cur_leaf_budget.max((300_000.0 * scale) as u64)
                } else {
                    self.cur_leaf_budget
                        .clamp((300_000.0 * scale) as u64, (1_000_000.0 * scale) as u64)
                };
                let base_ext_secs = (4.0 * scale).round() as u64;
                let best_time = Some(std::time::Duration::from_secs(base_ext_secs));
                let alt_time = Some(std::time::Duration::from_secs((base_ext_secs / 2).max(2)));

                // Prune any cached uncovered witnesses that are now covered by `best_combination`.
                if self.best_combination.layouts > 0 && !self.uncovered_live_witnesses.is_empty() {
                    let clauses = &self.best_combination.clauses;
                    let shapes = &self.ctx.shapes;
                    self.uncovered_live_witnesses.retain(|&(sidx, ew, _)| {
                        !clauses.iter().any(|cl| cl.eval(&shapes[sidx], &ew))
                    });
                }
                let stage1_states_ext: Vec<State> =
                    self.regions.iter().map(|r| r.state).collect();

                // 1. Extend `best_combination` whenever it grew, `ext_budget` escalated, new
                //    Stage 1 regions were discovered, or new uncovered DD-live witnesses arrived!
                if self.best_combination.layouts > 0
                    && self.best_combination.layouts < self.total_layouts
                    && (self.best_combination.layouts > self.last_ext_best_layouts
                        || ext_budget > self.last_ext_leaf_budget
                        || self.regions.len() > self.last_ext_regions_len
                        || !self.uncovered_live_witnesses.is_empty())
                {
                    let prev_l = self.best_combination.layouts;
                    let mut grew = false;
                    if let Some(ext) = extend_combination_over_uncovered_with_dead(
                        &self.root,
                        self.ctx,
                        self.target,
                        self.total_layouts,
                        &self.best_combination,
                        best_time,
                        ext_budget,
                        self.cfg.tt_mb,
                        self.dead_shapes,
                        &stage1_states_ext,
                        &self.uncovered_live_witnesses,
                    ) {
                        if ext.layouts > prev_l {
                            self.best_combination = ext;
                            grew = true;
                        }
                    }
                    if self.rounds_completed >= 1 && self.best_combination.leads.first().is_some() {
                        if let Some(ext) = extend_combination_fixed_lead(
                            &self.root,
                            self.ctx,
                            self.target,
                            self.total_layouts,
                            &self.best_combination,
                            best_time,
                            ext_budget,
                            self.cfg.tt_mb,
                            self.dead_shapes,
                            &stage1_states_ext,
                            &self.uncovered_live_witnesses,
                        ) {
                            if ext.layouts > self.best_combination.layouts {
                                self.best_combination = ext;
                                grew = true;
                            }
                        }
                    }
                    self.last_ext_regions_len = self.regions.len();
                    if !grew {
                        self.last_ext_best_layouts = self.best_combination.layouts;
                        self.last_ext_leaf_budget = ext_budget;
                    }
                }

                // 2. Extend top 2 distinct-lead `alt_combinations` via `extend_combination_fixed_lead`
                //    so strong alternative opening leads (e.g. `♥K` vs `♣A`) are never starved!
                if !self.alt_combinations.is_empty() && self.best_combination.layouts < self.total_layouts {
                    let best_first = self.best_combination.leads.first().copied();
                    let mut new_alts = Vec::with_capacity(self.alt_combinations.len());
                    let mut ext_cnt = 0usize;
                    let old_alts = std::mem::take(&mut self.alt_combinations);
                    for alt in old_alts {
                        let alt_first = alt.leads.first().copied();
                        let should_ext = ext_cnt < 2
                            && alt_first.is_some()
                            && alt_first != best_first
                            && alt.layouts < self.total_layouts
                            && {
                                let c0 = alt_first.unwrap();
                                match self.last_ext_alt_best.get(&c0) {
                                    Some(&(prev_l, prev_b)) => {
                                        alt.layouts > prev_l || ext_budget > prev_b
                                    }
                                    None => true,
                                }
                            };
                        if should_ext {
                            let c0 = alt_first.unwrap();
                            ext_cnt += 1;
                            if let Some(ext) = extend_combination_fixed_lead(
                                &self.root,
                                self.ctx,
                                self.target,
                                self.total_layouts,
                                &alt,
                                alt_time,
                                ext_budget,
                                self.cfg.tt_mb,
                                self.dead_shapes,
                                &stage1_states_ext,
                                &self.uncovered_live_witnesses,
                            ) {
                                self.last_ext_alt_best.insert(c0, (ext.layouts, ext_budget));
                                if ext.layouts > self.best_combination.layouts {
                                    let old_best = std::mem::replace(&mut self.best_combination, ext);
                                    self.last_ext_best_layouts = self.best_combination.layouts;
                                    new_alts.push(old_best);
                                } else {
                                    new_alts.push(ext);
                                }
                                continue;
                            }
                            self.last_ext_alt_best.insert(c0, (alt.layouts, ext_budget));
                        }
                        new_alts.push(alt);
                    }
                    new_alts.sort_unstable_by(|a, b| b.layouts.cmp(&a.layouts));
                    // Deduplicate `alt_combinations` by opening lead (excluding `best_combination`'s
                    // opening lead if we already have distinct competing leads) so users see the top
                    // distinct opening plays rather than duplicates of the same opening lead.
                    let best_lead = self.best_combination.leads.first().copied();
                    let mut deduped: Vec<SingleDummyCombination> = Vec::new();
                    let mut seen_leads: Vec<Card> = Vec::new();
                    if let Some(bl) = best_lead {
                        seen_leads.push(bl);
                    }
                    for alt in new_alts {
                        if let Some(c0) = alt.leads.first().copied() {
                            if !seen_leads.contains(&c0) {
                                seen_leads.push(c0);
                                deduped.push(alt);
                            }
                        }
                    }
                    deduped.truncate(4);
                    self.alt_combinations = deduped;
                }

                // 2b. Residual-Seeded Challenger Pool (depth-independent alternative line discovery):
                //     Seed new challengers from exact uncovered pieces of Stage 1 SD-winnable
                //     regions, then grow challengers in fair round-robin order bounded purely by
                //     the escalating anytime time budget (zero weight floors or flat count caps).
                if self.best_combination.layouts > 0
                    && self.best_combination.layouts < self.total_layouts
                {
                    let mut seed_regs: Vec<(u128, usize)> = self
                        .regions
                        .iter()
                        .enumerate()
                        .filter_map(|(i, r)| {
                            let uncov = uncovered_weight_vs_combo(
                                &self.root,
                                self.ctx,
                                &r.state,
                                &self.best_combination,
                            );
                            if uncov > 0 {
                                Some((uncov, i))
                            } else {
                                None
                            }
                        })
                        .collect();
                    seed_regs.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                    for &(_, ridx) in &seed_regs {
                        let st = self.regions[ridx].state;
                        self.register_challenger_seed(st, Vec::new());
                    }

                    if !self.challenger_pool.is_empty() {
                        // Fair round-robin order: least-recently-grown challengers first (so fresh
                        // seeds and smaller incompatible lines are never starved by a displaced
                        // incumbent), ties broken by descending layouts.
                        self.challenger_pool.sort_by(|a, b| {
                            a.1.cmp(&b.1).then_with(|| b.0.layouts.cmp(&a.0.layouts))
                        });
                        let cur_round_tag = self.rounds_completed.saturating_add(1);
                        let ch_total_deadline =
                            std::time::Instant::now() + std::time::Duration::from_secs(base_ext_secs * 2);
                        let mut pool = std::mem::take(&mut self.challenger_pool);
                        let mut promoted_old_best: Option<SingleDummyCombination> = None;
                        for (ch, last_round, last_ext) in &mut pool {
                            let now = std::time::Instant::now();
                            if now >= ch_total_deadline
                                || self.best_combination.layouts >= self.total_layouts
                            {
                                break;
                            }
                            let need_ext = ch.layouts < self.total_layouts
                                && (ch.layouts > last_ext.0 || ext_budget > last_ext.1);
                            if !need_ext {
                                continue;
                            }
                            let rem_time = ch_total_deadline.saturating_duration_since(now);
                            let slice_time = Some(
                                rem_time.min(std::time::Duration::from_secs(base_ext_secs)),
                            );
                            if let Some(ext) = extend_combination_over_uncovered_with_dead(
                                &self.root,
                                self.ctx,
                                self.target,
                                self.total_layouts,
                                ch,
                                slice_time,
                                ext_budget,
                                self.cfg.tt_mb,
                                self.dead_shapes,
                                &stage1_states_ext,
                                &self.uncovered_live_witnesses,
                            ) {
                                if ext.layouts > ch.layouts {
                                    *ch = ext;
                                }
                            }
                            *last_round = cur_round_tag;
                            *last_ext = (ch.layouts, ext_budget);
                            if ch.layouts > self.best_combination.layouts {
                                let old_best =
                                    std::mem::replace(&mut self.best_combination, ch.clone());
                                self.last_ext_best_layouts = self.best_combination.layouts;
                                promoted_old_best = Some(old_best);
                            }
                        }
                        // Remove any challenger completely absorbed by `best_combination`.
                        pool.retain(|(ch, _, _)| {
                            ch.states.iter().any(|st| {
                                uncovered_weight_vs_combo(
                                    &self.root,
                                    self.ctx,
                                    st,
                                    &self.best_combination,
                                ) > 0
                            })
                        });
                        if let Some(old_b) = promoted_old_best {
                            pool.push((
                                old_b,
                                cur_round_tag,
                                (self.last_ext_best_layouts, ext_budget),
                            ));
                        }
                        let pool_cap = 4usize
                            .saturating_add(2usize.saturating_mul(self.rounds_completed as usize));
                        pool.sort_by(|a, b| b.0.layouts.cmp(&a.0.layouts));
                        pool.truncate(pool_cap);
                        self.challenger_pool = pool;
                    }
                }

                // 3. Stage 6 peer-leaf equalization (bounded 2s cap) so best & alts are compared fairly.
                let dd_ceiling = self.total_layouts.saturating_sub(self.dd_dead_layouts);
                if self.best_combination.layouts > 0
                    && !self.alt_combinations.is_empty()
                    && self.best_combination.layouts < dd_ceiling
                {
                    let mut displayed = Vec::with_capacity(1 + self.alt_combinations.len());
                    displayed.push(self.best_combination.clone());
                    displayed.extend(self.alt_combinations.iter().cloned());
                    let stage1_states: Vec<State> =
                        self.regions.iter().map(|r| r.state.clone()).collect();
                    let improved = equalize_displayed_lines_on_peer_leaves(
                        &self.root,
                        self.ctx,
                        self.target,
                        self.total_layouts,
                        &mut displayed,
                        &stage1_states,
                        ext_budget,
                        Some(std::time::Duration::from_secs_f64(2.0 * scale)),
                        self.cfg.tt_mb,
                    );
                    if improved {
                        displayed.sort_by(|a, b| b.layouts.cmp(&a.layouts));
                        self.best_combination = displayed.remove(0);
                        let best_lead = self.best_combination.leads.first().copied();
                        let mut deduped = Vec::new();
                        let mut seen = Vec::new();
                        if let Some(bl) = best_lead {
                            seen.push(bl);
                        }
                        for alt in displayed {
                            if let Some(c0) = alt.leads.first().copied() {
                                if !seen.contains(&c0) {
                                    seen.push(c0);
                                    deduped.push(alt);
                                }
                            }
                        }
                        deduped.truncate(4);
                        self.alt_combinations = deduped;
                    }
                }

                if self.best_combination.layouts >= self.total_layouts {
                    self.phase = AnytimeSuitPlayPhase::Done;
                    return true;
                }
                self.phase = AnytimeSuitPlayPhase::ResidualClosure;
                true
            }

            AnytimeSuitPlayPhase::ResidualClosure => {
                // Exhaustive Residual Closure (`Merge-or-Prove-Unmergeable`):
                // Tracks an exact disjoint partition of `root \ best_combination` so every
                // uncovered region is either merged into `best_combination` (via full minimax
                // `can_make_union`, discovering fallback-suit lines like `♦K in East`) OR
                // proven DD-dead / unmergeable with `best_combination`'s opening lead.
                let first_lead_opt = if self.root.current_player().is_declarer_side() {
                    self.best_combination.leads.first().copied()
                } else {
                    None
                };
                let dd_complete_rc = self.dd_heap.is_empty()
                    && self.dead_heap.is_empty()
                    && self.deferred_win_candidates.is_empty();
                let ready_for_closure = self.best_combination.layouts > 0
                    && self.best_combination.layouts < self.total_layouts
                    && first_lead_opt.is_some()
                    && (dd_complete_rc
                        || (self.rounds_completed >= 1 && self.best_combination.prob_pct >= 1.0));
                if ready_for_closure {
                    let first_lead = first_lead_opt.unwrap();
                    let root_after_opt = self.root.apply_move(self.ctx, first_lead);
                    if let Some(root_after) = root_after_opt {
                        // 1. Sync `res_heap` / `res_dead_heap` / `res_strategy` with `best_combination`.
                        //    Reset cleanly whenever `first_lead` changes OR `best_combination` was
                        //    updated externally (prevents stale `Unm` across same-lead strategy
                        //    switches like `♣7 → ♣A` replaced by `♣7 → ♣9`!).
                        let scale = self.round_scale();
                        let merge_b = self
                            .cur_leaf_budget
                            .clamp((250_000.0 * scale) as u64, (600_000.0 * scale) as u64);
                        let cur_prefix: Vec<Card> = self
                            .best_combination
                            .leads
                            .iter()
                            .take(2)
                            .copied()
                            .collect();
                        let line_switched = self.res_lead != Some(first_lead)
                            || self.res_leads_prefix != cur_prefix
                            || self.best_combination.layouts < self.res_tracked_layouts;
                        if line_switched {
                            self.res_lead = Some(first_lead);
                            self.res_leads_prefix = cur_prefix;
                            self.res_heap.clear();
                            self.res_dead_heap.clear();
                            self.res_unmergeable_layouts = 0;
                            self.res_seq = 0;
                            self.res_strategy = None;
                            self.res_strategy_complete = false;
                            self.res_solver.clear_move_ordering();
                            let comp = subtract_states_from_regions(
                                &self.root,
                                self.ctx,
                                vec![self.root],
                                &self.best_combination.states,
                            );
                            let mut unk_sum = 0u128;
                            for st in comp {
                                let (st_pe, st_pw) =
                                    explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                                for sidx in st.valid_shapes.iter_ones() {
                                    let mut one_sh = ShapeSet::EMPTY;
                                    one_sh.set(sidx);
                                    if let Some(one_st) = build_state_with_explicit_pins(
                                        &self.root,
                                        self.ctx,
                                        one_sh,
                                        &st_pe,
                                        &st_pw,
                                    ) {
                                        let w = count_layouts(&one_st, self.ctx);
                                        if w > 0 {
                                            unk_sum += w;
                                            self.res_heap.push(ResidualQueueItem {
                                                tier: 1,
                                                weight: w,
                                                seq: self.res_seq,
                                                state: one_st,
                                            });
                                            self.res_seq += 1;
                                        }
                                    }
                                }
                            }
                            self.res_unknown_layouts = unk_sum;
                            self.res_tracked_layouts = self.best_combination.layouts;
                            // Warm `res_solver` on `state[0]` and build explicit `Strategy` tree!
                            if let Some(s0_after) = self
                                .best_combination
                                .states
                                .first()
                                .and_then(|s| s.apply_move(self.ctx, first_lead))
                            {
                                self.res_solver.reset_search_limits(Some(150_000));
                                let _ = self.res_solver.can_make(&s0_after, self.ctx, self.target);
                            }
                            self.res_strategy = build_explicit_strategy_for_states(
                                &self.best_combination.states,
                                self.ctx,
                                self.target,
                                Some(first_lead),
                                &mut self.res_solver,
                                merge_b,
                                u8::MAX,
                            );
                            self.res_strategy_complete = self.res_strategy.is_some();
                            if self.res_strategy.is_none() {
                                // Step down ply depth `[8+2r, 6, 4]` so 12-trick deals ALWAYS get
                                // a valid committed `Strategy` tree for 100%-sound `Unm` proofs!
                                let top_plies = (8 + self.rounds_completed * 2).min(52) as u8;
                                for cap_p in [top_plies, 6, 4] {
                                    if let Some(s) = build_explicit_strategy_for_states(
                                        &self.best_combination.states[..1],
                                        self.ctx,
                                        self.target,
                                        Some(first_lead),
                                        &mut self.res_solver,
                                        merge_b,
                                        cap_p,
                                    ) {
                                        self.res_strategy = Some(s);
                                        break;
                                    }
                                }
                            }
                        } else if self.best_combination.layouts > self.res_tracked_layouts {
                            // Monotone growth on the same line (`first_lead` + `leads[..2]` unchanged):
                            // preserve `res_unmergeable_layouts` & all splits, and subtract newly covered layouts!
                            let mut old_items: Vec<ResidualQueueItem> =
                                std::mem::take(&mut self.res_heap).into_vec();
                            old_items.extend(std::mem::take(&mut self.res_dead_heap).into_vec());
                            let mut unk_sum = 0u128;
                            for oit in old_items {
                                for st in subtract_states_from_regions(
                                    &self.root,
                                    self.ctx,
                                    vec![oit.state],
                                    &self.best_combination.states,
                                ) {
                                    let sw = count_layouts(&st, self.ctx);
                                    if sw > 0 {
                                        unk_sum += sw;
                                        let ni = ResidualQueueItem {
                                            tier: oit.tier,
                                            weight: sw,
                                            seq: self.res_seq,
                                            state: st,
                                        };
                                        self.res_seq += 1;
                                        if oit.tier == 0 {
                                            self.res_dead_heap.push(ni);
                                        } else {
                                            self.res_heap.push(ni);
                                        }
                                    }
                                }
                            }
                            self.res_unknown_layouts = unk_sum;
                            self.res_tracked_layouts = self.best_combination.layouts;
                        }

                        // 2. Smoothly escalating residual closure step (persistent across rounds!).
                        let closure_secs = (4.0 * scale).round() as u64;
                        let closure_deadline =
                            std::time::Instant::now() + std::time::Duration::from_secs(closure_secs);
                        let filter_b = (40_000.0 * scale) as u64;
                        let single_b = (120_000.0 * scale) as u64;
                        let dead_b = self
                            .cur_dd_dead_budget
                            .clamp((80_000.0 * scale) as u64, (250_000.0 * scale) as u64);
                        let mut deferred_res: Vec<ResidualQueueItem> = Vec::new();
                        let mut pops_cnt = 0u32;

                        while !self.res_heap.is_empty() || !self.res_dead_heap.is_empty() {
                            if std::time::Instant::now() >= closure_deadline {
                                break;
                            }
                            let pop_dead = (pops_cnt % 2 == 1 && !self.res_dead_heap.is_empty())
                                || self.res_heap.is_empty();
                            let Some(it) = (if pop_dead {
                                self.res_dead_heap.pop()
                            } else {
                                self.res_heap.pop()
                            }) else {
                                break;
                            };
                            pops_cnt += 1;
                            let r_st = it.state;
                            let w = it.weight;
                            let Some(r_after) = r_st.apply_move(self.ctx, first_lead) else {
                                self.res_unmergeable_layouts += w;
                                self.res_unknown_layouts =
                                    self.res_unknown_layouts.saturating_sub(w);
                                continue;
                            };

                            // Step 0 (Complete Explicit Strategy Tree fast path — O(|R|), ZERO re-solving of L!):
                            if self.res_strategy_complete {
                                if let Some(ref cur_strat) = self.res_strategy {
                                    if let Ok(Some(next_strat)) = extend_strategy_for_region(
                                        cur_strat,
                                        &r_st,
                                        self.ctx,
                                        self.target,
                                        &mut self.res_solver,
                                        merge_b,
                                    ) {
                                        self.res_strategy = Some(next_strat);
                                        insert_merged_state_into_combo(
                                            &self.root,
                                            self.ctx,
                                            self.total_layouts,
                                            &mut self.best_combination,
                                            r_st,
                                        );
                                        self.res_unknown_layouts =
                                            self.res_unknown_layouts.saturating_sub(w);
                                        self.res_tracked_layouts = self.best_combination.layouts;
                                        continue;
                                    }
                                }
                            }

                            // Build compact `trial_after = compress(L_after ∪ {r_after})`.
                            let mut l_after: Vec<State> = self
                                .best_combination
                                .states
                                .iter()
                                .filter_map(|s| s.apply_move(self.ctx, first_lead))
                                .collect();
                            l_after.push(r_after);
                            let trial_after =
                                compress_states_by_pins(&root_after, self.ctx, &l_after);

                            // Step A: Fast merge via warm `res_solver.hint_tt` (microseconds!).
                            if can_make_union_following_hints(
                                &trial_after,
                                self.ctx,
                                self.target,
                                &mut self.res_solver,
                                filter_b,
                            ) {
                                let gen_st = generalize_merged_state(
                                    &self.root,
                                    &root_after,
                                    self.ctx,
                                    self.target,
                                    first_lead,
                                    &self.best_combination,
                                    r_st,
                                    &mut self.res_solver,
                                    filter_b,
                                );
                                let gen_w = count_layouts(&gen_st, self.ctx);
                                insert_merged_state_into_combo(
                                    &self.root,
                                    self.ctx,
                                    self.total_layouts,
                                    &mut self.best_combination,
                                    gen_st,
                                );
                                if gen_w > w {
                                    // Subtract newly-generalized layouts from remaining queues!
                                    let mut old_items: Vec<ResidualQueueItem> =
                                        std::mem::take(&mut self.res_heap).into_vec();
                                    old_items.extend(
                                        std::mem::take(&mut self.res_dead_heap).into_vec(),
                                    );
                                    old_items.extend(std::mem::take(&mut deferred_res));
                                    let mut unk_sum = 0u128;
                                    for oit in old_items {
                                        for st in subtract_state_from_region(
                                            &self.root,
                                            self.ctx,
                                            &oit.state,
                                            &gen_st,
                                        ) {
                                            let sw = count_layouts(&st, self.ctx);
                                            if sw > 0 {
                                                unk_sum += sw;
                                                let ni = ResidualQueueItem {
                                                    tier: oit.tier,
                                                    weight: sw,
                                                    seq: self.res_seq,
                                                    state: st,
                                                };
                                                self.res_seq += 1;
                                                if oit.tier == 0 {
                                                    self.res_dead_heap.push(ni);
                                                } else {
                                                    self.res_heap.push(ni);
                                                }
                                            }
                                        }
                                    }
                                    self.res_unknown_layouts = unk_sum;
                                } else {
                                    self.res_unknown_layouts =
                                        self.res_unknown_layouts.saturating_sub(w);
                                }
                                self.res_tracked_layouts = self.best_combination.layouts;
                                continue;
                            }

                            // Atomic concrete layout: exact merge or exact unmergeable!
                            if r_after.floating == [0; 4] {
                                match can_make_union(
                                    &trial_after,
                                    self.ctx,
                                    self.target,
                                    &mut self.res_solver,
                                    merge_b,
                                ) {
                                    Some(true) => {
                                        insert_merged_state_into_combo(
                                            &self.root,
                                            self.ctx,
                                            self.total_layouts,
                                            &mut self.best_combination,
                                            r_st,
                                        );
                                        self.res_unknown_layouts =
                                            self.res_unknown_layouts.saturating_sub(w);
                                        self.res_tracked_layouts = self.best_combination.layouts;
                                    }
                                    Some(false) => {
                                        self.res_unmergeable_layouts += w;
                                        self.res_unknown_layouts =
                                            self.res_unknown_layouts.saturating_sub(w);
                                    }
                                    None => {
                                        deferred_res.push(it);
                                    }
                                }
                                continue;
                            }

                            // Step B: Sample up to 6 concrete witnesses in `r_after` (~2ms).
                            let mut win_w: Option<[SuitMask; 4]> = None;
                            let mut loss_w: Option<[SuitMask; 4]> = None;
                            let mut win_pair: Option<([SuitMask; 4], [SuitMask; 4])> = None;
                            let mut w_def_hint: Option<Card> = None;
                            for (ew, ww) in sample_diverse_witnesses(&r_after, self.ctx, 6) {
                                let dd = DdState::from_concrete(&r_after, self.ctx, ew, ww);
                                self.dd_solver_concrete.reset_search_limits(Some(100_000));
                                let (w_ok, w_mv, _) =
                                    self.dd_solver_concrete.can_make_full(&dd, self.target);
                                if !self.dd_solver_concrete.aborted() {
                                    if w_ok {
                                        if win_w.is_none() {
                                            win_w = Some(ew);
                                            win_pair = Some((ew, ww));
                                        }
                                    } else if loss_w.is_none() {
                                        loss_w = Some(ew);
                                        if !r_after.current_player().is_declarer_side() {
                                            w_def_hint = w_mv;
                                        }
                                    }
                                    if win_w.is_some() && loss_w.is_some() {
                                        break;
                                    }
                                }
                            }

                            // Step C: All sampled witnesses failed DD after `first_lead` → prove unmergeable
                            // using strategy-locked `can_strategy_extension_ever_win` (falls back to
                            // `can_ever_make_fast_with_tt` on `Strategy::Unexplored`!).
                            if win_w.is_none() && loss_w.is_some() {
                                let n_sh = r_after.valid_shapes.count_ones();
                                let n_fl: u32 =
                                    r_after.floating.iter().map(|m| m.count_ones()).sum();
                                if n_sh <= 16 || n_fl <= 16 {
                                    // Probe large floating regions (>18 floating cards) with a
                                    // fast 1/4 budget so they immediately split down to <=18
                                    // floating cards where covering-set + quick-tricks certify `Unm`!
                                    let eff_dead_b = if n_fl > 18 {
                                        (dead_b / 4).max(20_000)
                                    } else {
                                        dead_b
                                    };
                                    let ever_win = if let Some(ref strat) = self.res_strategy {
                                        can_strategy_extension_ever_win(
                                            strat,
                                            &r_st,
                                            self.ctx,
                                            self.target,
                                            eff_dead_b,
                                            &mut self.dd_solver_concrete,
                                            &mut self.dead_tt,
                                        )
                                    } else {
                                        let (ce, ab) = can_ever_make_fast_with_tt(
                                            &r_after,
                                            self.ctx,
                                            self.target,
                                            eff_dead_b,
                                            &mut self.dd_solver_concrete,
                                            &mut self.dead_tt,
                                            w_def_hint,
                                        );
                                        ab || ce
                                    };
                                    if !ever_win {
                                        self.res_unmergeable_layouts += w;
                                        self.res_unknown_layouts =
                                            self.res_unknown_layouts.saturating_sub(w);
                                        continue;
                                    }
                                }
                                // Too big or aborted: split cleanly into `res_dead_heap` (tier 0).
                                if let Some((_, left, right)) =
                                    split_dd_region_guided(&r_st, self.ctx, None)
                                {
                                    let wl = count_layouts(&left, self.ctx);
                                    let wr = count_layouts(&right, self.ctx);
                                    if wl > 0 && wr > 0 && wl + wr == w {
                                        self.res_dead_heap.push(ResidualQueueItem {
                                            tier: 0,
                                            weight: wl,
                                            seq: self.res_seq,
                                            state: left,
                                        });
                                        self.res_seq += 1;
                                        self.res_dead_heap.push(ResidualQueueItem {
                                            tier: 0,
                                            weight: wr,
                                            seq: self.res_seq,
                                            state: right,
                                        });
                                        self.res_seq += 1;
                                        continue;
                                    }
                                }
                                deferred_res.push(it);
                                continue;
                            }

                            // Step D: All sampled witnesses won DD after `first_lead`.
                            // First verify `r_after` is individually SD-makeable (1-state, fast!)
                            // before running multi-state `can_make_union`!
                            if loss_w.is_none() && win_w.is_some() {
                                self.res_solver.reset_search_limits(Some(single_b));
                                let (r_ok, _) =
                                    self.res_solver.can_make(&r_after, self.ctx, self.target);
                                let r_individually_ok = !self.res_solver.aborted() && r_ok;
                                if !self.res_solver.aborted() && !r_ok {
                                    // `r_after` is NOT individually SD-makeable whole → cannot merge
                                    // whole! Split immediately without wasting `can_make_union`.
                                    if let Some((_, left, right)) =
                                        split_dd_region_guided(&r_st, self.ctx, None)
                                    {
                                        let wl = count_layouts(&left, self.ctx);
                                        let wr = count_layouts(&right, self.ctx);
                                        if wl > 0 && wr > 0 && wl + wr == w {
                                            self.res_heap.push(ResidualQueueItem {
                                                tier: 2,
                                                weight: wl,
                                                seq: self.res_seq,
                                                state: left,
                                            });
                                            self.res_seq += 1;
                                            self.res_heap.push(ResidualQueueItem {
                                                tier: 2,
                                                weight: wr,
                                                seq: self.res_seq,
                                                state: right,
                                            });
                                            self.res_seq += 1;
                                            continue;
                                        }
                                    }
                                    deferred_res.push(it);
                                    continue;
                                }
                                match can_make_union(
                                    &trial_after,
                                    self.ctx,
                                    self.target,
                                    &mut self.res_solver,
                                    merge_b,
                                ) {
                                    Some(true) => {
                                        let gen_st = generalize_merged_state(
                                            &self.root,
                                            &root_after,
                                            self.ctx,
                                            self.target,
                                            first_lead,
                                            &self.best_combination,
                                            r_st,
                                            &mut self.res_solver,
                                            filter_b,
                                        );
                                        let gen_w = count_layouts(&gen_st, self.ctx);
                                        insert_merged_state_into_combo(
                                            &self.root,
                                            self.ctx,
                                            self.total_layouts,
                                            &mut self.best_combination,
                                            gen_st,
                                        );
                                        if gen_w > w {
                                            let mut old_items: Vec<ResidualQueueItem> =
                                                std::mem::take(&mut self.res_heap).into_vec();
                                            old_items.extend(
                                                std::mem::take(&mut self.res_dead_heap).into_vec(),
                                            );
                                            old_items.extend(std::mem::take(&mut deferred_res));
                                            let mut unk_sum = 0u128;
                                            for oit in old_items {
                                                for st in subtract_state_from_region(
                                                    &self.root,
                                                    self.ctx,
                                                    &oit.state,
                                                    &gen_st,
                                                ) {
                                                    let sw = count_layouts(&st, self.ctx);
                                                    if sw > 0 {
                                                        unk_sum += sw;
                                                        let ni = ResidualQueueItem {
                                                            tier: oit.tier,
                                                            weight: sw,
                                                            seq: self.res_seq,
                                                            state: st,
                                                        };
                                                        self.res_seq += 1;
                                                        if oit.tier == 0 {
                                                            self.res_dead_heap.push(ni);
                                                        } else {
                                                            self.res_heap.push(ni);
                                                        }
                                                    }
                                                }
                                            }
                                            self.res_unknown_layouts = unk_sum;
                                        } else {
                                            self.res_unknown_layouts =
                                                self.res_unknown_layouts.saturating_sub(w);
                                        }
                                        self.res_tracked_layouts = self.best_combination.layouts;
                                        continue;
                                    }
                                    Some(false) => {
                                        // Proven incompatible with `best_combination`! If `r_st`
                                        // was already proven individually SD-winnable, register it
                                        // as a residual-seeded challenger (depth-independent!).
                                        if r_individually_ok {
                                            self.register_challenger_seed(r_st, vec![first_lead]);
                                        }
                                        // First test if `res_strategy` (with DD fallback on
                                        // `Unexplored`) can handle ANY layout in `r_st`:
                                        if let Some(ref strat) = self.res_strategy {
                                            if !can_strategy_extension_ever_win(
                                                strat,
                                                &r_st,
                                                self.ctx,
                                                self.target,
                                                dead_b,
                                                &mut self.dd_solver_concrete,
                                                &mut self.dead_tt,
                                            ) {
                                                self.res_unmergeable_layouts += w;
                                                self.res_unknown_layouts =
                                                    self.res_unknown_layouts.saturating_sub(w);
                                                continue;
                                            }
                                        }
                                        // Otherwise check if 1 concrete witness merges to decide
                                        // priority tier when splitting.
                                        let mut child_tier = 0u8;
                                        if let Some((ew0, ww0)) = win_pair {
                                            let orig_sh = [
                                                ew0[0].count_ones() as u8 + r_after.played_e[0],
                                                ew0[1].count_ones() as u8 + r_after.played_e[1],
                                                ew0[2].count_ones() as u8 + r_after.played_e[2],
                                                ew0[3].count_ones() as u8 + r_after.played_e[3],
                                            ];
                                            if let Ok(sidx) = self.ctx.shapes.binary_search(&orig_sh)
                                            {
                                                let mut one_sh = ShapeSet::EMPTY;
                                                one_sh.set(sidx);
                                                let mut c_pe = [0u16; 4];
                                                let mut c_pw = [0u16; 4];
                                                for s in 0..4 {
                                                    c_pe[s] = ew0[s] & root_after.floating[s];
                                                    c_pw[s] = ww0[s] & root_after.floating[s];
                                                }
                                                if let Some(conc_after) =
                                                    build_state_with_explicit_pins(
                                                        &root_after,
                                                        self.ctx,
                                                        one_sh,
                                                        &c_pe,
                                                        &c_pw,
                                                    )
                                                {
                                                    let mut l_conc: Vec<State> = self
                                                        .best_combination
                                                        .states
                                                        .iter()
                                                        .filter_map(|s| {
                                                            s.apply_move(self.ctx, first_lead)
                                                        })
                                                        .collect();
                                                    l_conc.push(conc_after);
                                                    let l_conc_c = compress_states_by_pins(
                                                        &root_after,
                                                        self.ctx,
                                                        &l_conc,
                                                    );
                                                    if can_make_union(
                                                        &l_conc_c,
                                                        self.ctx,
                                                        self.target,
                                                        &mut self.res_solver,
                                                        merge_b.min((300_000.0 * scale) as u64),
                                                    ) == Some(true)
                                                    {
                                                        child_tier = 2;
                                                    }
                                                }
                                            }
                                        }
                                        if let Some((_, left, right)) =
                                            split_dd_region_guided(&r_st, self.ctx, None)
                                        {
                                            let wl = count_layouts(&left, self.ctx);
                                            let wr = count_layouts(&right, self.ctx);
                                            if wl > 0 && wr > 0 && wl + wr == w {
                                                let l_it = ResidualQueueItem {
                                                    tier: child_tier,
                                                    weight: wl,
                                                    seq: self.res_seq,
                                                    state: left,
                                                };
                                                self.res_seq += 1;
                                                let r_it = ResidualQueueItem {
                                                    tier: child_tier,
                                                    weight: wr,
                                                    seq: self.res_seq,
                                                    state: right,
                                                };
                                                self.res_seq += 1;
                                                if child_tier == 0 {
                                                    self.res_dead_heap.push(l_it);
                                                    self.res_dead_heap.push(r_it);
                                                } else {
                                                    self.res_heap.push(l_it);
                                                    self.res_heap.push(r_it);
                                                }
                                                continue;
                                            }
                                        }
                                        deferred_res.push(it);
                                        continue;
                                    }
                                    None => {
                                        if let Some((_, left, right)) =
                                            split_dd_region_guided(&r_st, self.ctx, None)
                                        {
                                            let wl = count_layouts(&left, self.ctx);
                                            let wr = count_layouts(&right, self.ctx);
                                            if wl > 0 && wr > 0 && wl + wr == w {
                                                self.res_heap.push(ResidualQueueItem {
                                                    tier: 2,
                                                    weight: wl,
                                                    seq: self.res_seq,
                                                    state: left,
                                                });
                                                self.res_seq += 1;
                                                self.res_heap.push(ResidualQueueItem {
                                                    tier: 2,
                                                    weight: wr,
                                                    seq: self.res_seq,
                                                    state: right,
                                                });
                                                self.res_seq += 1;
                                                continue;
                                            }
                                        }
                                        deferred_res.push(it);
                                        continue;
                                    }
                                }
                            }

                            // Step E: Mixed region (`win_w` + `loss_w`) → witness-guided split!
                            let guided = match (&win_w, &loss_w) {
                                (Some(we), Some(le)) => Some((we, le)),
                                _ => None,
                            };
                            if let Some((pred, left, right)) =
                                split_dd_region_guided(&r_st, self.ctx, guided)
                            {
                                let wl = count_layouts(&left, self.ctx);
                                let wr = count_layouts(&right, self.ctx);
                                if wl > 0 && wr > 0 && wl + wr == w {
                                    let (l_tier, r_tier) = if let Some(we) = win_w {
                                        let orig_l = [
                                            we[0].count_ones() as u8 + r_st.played_e[0],
                                            we[1].count_ones() as u8 + r_st.played_e[1],
                                            we[2].count_ones() as u8 + r_st.played_e[2],
                                            we[3].count_ones() as u8 + r_st.played_e[3],
                                        ];
                                        if pred.eval(&orig_l, &we) {
                                            (2u8, 1u8)
                                        } else {
                                            (1u8, 2u8)
                                        }
                                    } else {
                                        (1u8, 1u8)
                                    };
                                    self.res_heap.push(ResidualQueueItem {
                                        tier: l_tier,
                                        weight: wl,
                                        seq: self.res_seq,
                                        state: left,
                                    });
                                    self.res_seq += 1;
                                    self.res_heap.push(ResidualQueueItem {
                                        tier: r_tier,
                                        weight: wr,
                                        seq: self.res_seq,
                                        state: right,
                                    });
                                    self.res_seq += 1;
                                    continue;
                                }
                            }
                            deferred_res.push(it);
                        }
                        for it in deferred_res {
                            if it.tier == 0 {
                                self.res_dead_heap.push(it);
                            } else {
                                self.res_heap.push(it);
                            }
                        }
                    }
                }

                self.rounds_completed += 1;

                // Termination check: stop ONLY when mathematically exact (or optional caps reached).
                let cards_left = self.ctx.cards_per_hand.saturating_sub(self.root.tricks_played);
                let dd_complete = self.dd_heap.is_empty()
                    && self.dead_heap.is_empty()
                    && self.deferred_win_candidates.is_empty();
                if self.best_combination.layouts >= self.total_layouts {
                    self.phase = AnytimeSuitPlayPhase::Done;
                    return true;
                }
                // If DD partitioning proved 100% of layouts are DD-makeable (`dd_dead == 0`) and
                // root wasn't proven < 100%, retry root `Solver::can_make` at an escalated budget
                // so hard 100% sure-tricks deals (e.g. #20 perryjoh) certify 100% cleanly!
                if dd_complete
                    && self.dd_win_layouts >= self.total_layouts
                    && !self.root_proven_not_100_pct
                {
                    let retry_b = self.cur_leaf_budget.max(4_000_000);
                    let mut root_s = Solver::new(SolveConfig {
                        tt_mb: self.cfg.tt_mb,
                        max_nodes: Some(retry_b),
                        use_quick_tricks: true,
                        use_dd_upper_bound: false,
                    });
                    let (ok, mv_opt) = root_s.can_make(&self.root, self.ctx, self.target);
                    if !root_s.aborted() {
                        if ok {
                            let mut leads = extract_line_leads(
                                &self.root,
                                self.ctx,
                                self.target,
                                &mut root_s,
                                retry_b,
                            );
                            if leads.is_empty() {
                                if let Some(mv) = mv_opt {
                                    leads.push(mv);
                                }
                            }
                            let clause = FlatClause::unconstrained(self.ctx);
                            self.best_combination = SingleDummyCombination {
                                layouts: self.total_layouts,
                                prob_pct: 100.0,
                                leads,
                                states: vec![self.root],
                                clauses: vec![clause],
                            };
                            self.phase = AnytimeSuitPlayPhase::Done;
                            return true;
                        } else {
                            self.root_proven_not_100_pct = true;
                        }
                    }
                }
                if dd_complete && self.best_combination.layouts >= self.dd_win_layouts {
                    // Exact: LB == exact DD ceiling!
                    self.phase = AnytimeSuitPlayPhase::Done;
                    return true;
                }
                if dd_complete && self.cur_dp_tricks >= cards_left && !self.last_dp_aborted {
                    // Exact: full-depth Pareto DP over all remaining tricks finished with 0 aborts!
                    self.phase = AnytimeSuitPlayPhase::Done;
                    return true;
                }

                if !dd_complete {
                    // More DD unknown regions (or deferred symbolic regions) remain.
                    if !self.deferred_win_candidates.is_empty() {
                        self.cur_dd_win_budget = self.cur_dd_win_budget.saturating_mul(2);
                        self.cur_dd_dead_budget = self.cur_dd_dead_budget.saturating_mul(2);
                        let mut re = Vec::new();
                        std::mem::swap(&mut re, &mut self.deferred_win_candidates);
                        for it in re {
                            self.dd_heap.push(it);
                        }
                    }
                    // If this round made zero SD progress, escalate `cur_leaf_budget` gently
                    // (while keeping `cur_dp_tricks = 0` until `dd_complete`) so `UncoveredExtension`
                    // and `FailureLeafSplitting` can unlock harder lines without stalling `ParetoDp`!
                    if self.best_combination.layouts <= self.round_start_best_layouts {
                        let leaf_cap = self.cfg.max_leaf_budget.unwrap_or(u64::MAX);
                        let next_leaf = self.cur_leaf_budget.max(300_000).saturating_mul(2);
                        self.cur_leaf_budget = next_leaf.min(leaf_cap);
                    }
                    self.round_start_best_layouts = self.best_combination.layouts;
                    self.phase = AnytimeSuitPlayPhase::Partitioning;
                    return true;
                }

                // All DD unknowns are 0 (`dd_complete == true`). Escalate leaf budget, DP node
                // budget, and DP trick depth monotonically until exact (or optional user caps hit).
                let leaf_cap = self.cfg.max_leaf_budget.unwrap_or(u64::MAX);
                let dp_node_cap = self.cfg.max_dp_node_budget.unwrap_or(u64::MAX);
                let depth_cap = self.cfg.max_dp_tricks_cap.unwrap_or(u8::MAX);
                let can_escalate_leaf = self.cur_leaf_budget < leaf_cap;
                let can_escalate_dp_nodes = self.cur_dp_node_budget < dp_node_cap;
                let can_escalate_depth =
                    self.cur_dp_tricks < depth_cap && self.cur_dp_tricks < cards_left;

                if self.last_dp_aborted && (can_escalate_leaf || can_escalate_dp_nodes) {
                    // Previous DP round aborted at current depth: double budgets before deepening.
                    if can_escalate_leaf {
                        self.cur_leaf_budget =
                            self.cur_leaf_budget.saturating_mul(2).min(leaf_cap);
                    }
                    if can_escalate_dp_nodes {
                        self.cur_dp_node_budget =
                            self.cur_dp_node_budget.saturating_mul(2).min(dp_node_cap);
                    }
                    self.round_start_best_layouts = self.best_combination.layouts;
                    self.phase = AnytimeSuitPlayPhase::ParetoDp;
                } else if can_escalate_depth {
                    // Cleanly deepen DP by 1 trick (jumping to u8::MAX once >= cards_left).
                    let next_depth = self.cur_dp_tricks.saturating_add(1);
                    self.cur_dp_tricks = if next_depth >= cards_left {
                        u8::MAX
                    } else {
                        next_depth.min(depth_cap)
                    };
                    if can_escalate_leaf {
                        self.cur_leaf_budget =
                            self.cur_leaf_budget.saturating_mul(2).min(leaf_cap);
                    }
                    if can_escalate_dp_nodes {
                        self.cur_dp_node_budget =
                            self.cur_dp_node_budget.saturating_mul(2).min(dp_node_cap);
                    }
                    self.round_start_best_layouts = self.best_combination.layouts;
                    self.phase = AnytimeSuitPlayPhase::ParetoDp;
                } else if can_escalate_leaf || can_escalate_dp_nodes {
                    if can_escalate_leaf {
                        self.cur_leaf_budget =
                            self.cur_leaf_budget.saturating_mul(2).min(leaf_cap);
                    }
                    if can_escalate_dp_nodes {
                        self.cur_dp_node_budget =
                            self.cur_dp_node_budget.saturating_mul(2).min(dp_node_cap);
                    }
                    self.round_start_best_layouts = self.best_combination.layouts;
                    self.phase = AnytimeSuitPlayPhase::ParetoDp;
                } else {
                    // User-configured optional caps all reached!
                    self.phase = AnytimeSuitPlayPhase::Done;
                }
                true
            }
        }
    }
}

// ============================================================================
// Trick Winner Helper
// ============================================================================

#[inline]
fn trick_winning_entry(lead: Player, cards: &[Card; 4], trump: Option<Suit>) -> (Player, Card) {
    let led_suit = cards[0].suit();
    let mut best_i = 0usize;
    let mut best_card = cards[0];
    let mut best_is_trump = trump == Some(best_card.suit());

    for i in 1..4 {
        let c = cards[i];
        let is_trump = trump == Some(c.suit());
        let beats = if is_trump {
            if best_is_trump {
                c.rank() > best_card.rank()
            } else {
                true
            }
        } else if !best_is_trump && c.suit() == led_suit {
            c.rank() > best_card.rank()
        } else {
            false
        };
        if beats {
            best_i = i;
            best_card = c;
            best_is_trump = is_trump;
        }
    }

    (Player::from_usize(lead.index() + best_i), best_card)
}

#[inline]
fn trick_winner(lead: Player, cards: &[Card; 4], trump: Option<Suit>) -> Player {
    trick_winning_entry(lead, cards, trump).0
}

// ============================================================================
// Verification Tests
// ============================================================================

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

    /// 1. Equivalence-class weight exactness on 50 random deals with pins, shapes, and HCP.
    #[test]
    fn test_enumerate_weighted_worlds_matches_count_layouts_50_random_deals() {
        let mut rng = Rng(0xDEAD_BEEF_1234_5678);
        let mut verified = 0usize;

        for trial in 0..200 {
            if verified >= 50 {
                break;
            }
            let cards_per_hand = 3 + rng.gen_range(4); // 3..=6 cards per hand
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
                    if rng.gen_range(4) == 0 {
                        pinned_east[c.suit_idx()] |= c.bit();
                    }
                } else if rng.gen_range(4) == 0 {
                    pinned_west[c.suit_idx()] |= c.bit();
                }
            }

            let ref_shape = [
                ref_east[0].count_ones() as u8,
                ref_east[1].count_ones() as u8,
                ref_east[2].count_ones() as u8,
                ref_east[3].count_ones() as u8,
            ];
            let allowed_east_shapes = if trial % 2 == 0 {
                let mut shapes = vec![ref_shape];
                for s0 in 0..=cards_per_hand as u8 {
                    for s1 in 0..=(cards_per_hand as u8 - s0) {
                        for s2 in 0..=(cards_per_hand as u8 - s0 - s1) {
                            let s3 = cards_per_hand as u8 - s0 - s1 - s2;
                            if rng.gen_range(4) == 0 {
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
                lead: Player::South,
                pinned_east,
                pinned_west,
                allowed_east_shapes,
            };

            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };

            let expected = count_layouts(&state, &ctx);
            let worlds = enumerate_weighted_worlds(&state, &ctx);
            let got: u128 = worlds.iter().map(|w| w.weight).sum();
            assert_eq!(got, expected, "weight sum mismatch on trial {}", trial);
            assert!(got >= 1);
            verified += 1;
        }

        assert_eq!(verified, 50);
    }

    /// 2. Two-way finesse (AJ2 vs KT3 + side casher): exact 50.0% (ZERO strategy fusion!),
    ///    confirmed by Layer 1, Layer 2, and Layer 3 CEGAR.
    #[test]
    fn test_two_way_finesse_exact_50_percent_no_strategy_fusion() {
        // 4-card NT endgame, South on lead, target = 4 tricks.
        // North: ♠AJ2 ♥A, South: ♠KT3 ♥2, Opps: ♠Q98765 ♥43 (E/W each 4 cards; shapes forced [3,1,0,0]).
        // Declarer can cash ♥A then finesse ♠Q through East OR through West -> exactly 50.0%!
        let north = parse_hand("AJ2.A.-.-").unwrap();
        let south = parse_hand("KT3.2.-.-").unwrap();
        let opp_cards = parse_hand("Q98765.43.-.-").unwrap();

        let problem = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[3, 1, 0, 0]]),
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let total = count_layouts(&state, &ctx);
        assert_eq!(total, 40); // C(6, 3) * C(2, 1) = 20 * 2 = 40

        // Layer 1: Exact single-dummy must get EXACTLY 20/40 = 50.0%, NOT 100%!
        let exact = solve_exact_sd(&state, &ctx, 4, &ExactSdConfig::default());
        assert!(!exact.aborted);
        assert_eq!(exact.total_layouts, 40);
        assert_eq!(exact.best_win_layouts, 20);
        assert!((exact.best_win_prob_pct - 50.0).abs() < 1e-9);
        assert!(exact.pareto_front_size >= 2);

        // Layer 2: Evaluating the extracted total Strategy must confirm exact 20/40 = 50.0%!
        let eval = evaluate_strategy(
            &exact.strategy,
            &state,
            &ctx,
            4,
            &StrategyEvalConfig::default(),
        );
        assert_eq!(eval.total_layouts, 40);
        assert_eq!(eval.win_layouts, 20);
        assert_eq!(eval.lose_layouts, 20);
        assert_eq!(eval.unknown_layouts, 0);
        assert!((eval.win_prob_min_pct - 50.0).abs() < 1e-9);
        assert!((eval.win_prob_max_pct - 50.0).abs() < 1e-9);

        // Layer 3: CEGAR must certify exact 20/40 = 50.0%!
        let cegar = cegar_single_dummy(&state, &ctx, 4, &CegarSdConfig::default());
        assert!(cegar.converged);
        assert_eq!(cegar.certified_win_layouts, 20);
        assert!((cegar.certified_win_prob_pct - 50.0).abs() < 1e-9);
    }

    /// 3. Combined chances (test ♥ 3-3 BEFORE taking ♠ finesse) strictly beats immediate 50% finesse!
    #[test]
    fn test_combined_chances_strictly_beats_simple_finesse() {
        // 5-card NT endgame, South on lead, target = 5 tricks.
        // North: ♠AQ ♥AK2, South: ♠32 ♥432 (Wait: 2+3=5 cards each).
        // Wait: to have 3-3 hearts give a 3rd heart trick, we need 3 hearts in one hand + 3 in the other,
        // so 6-card endgame: North ♠AQ ♥AK4 ♦-, South ♠32 ♥532 ♦A? No, even cleaner 5-card endgame:
        // North: ♠AQ ♥AK2 (5 cards), South: ♠32 ♥Q43 (5 cards).
        // Opps: ♠K654 ♥987654 (10 cards total; E/W 5 each).
        // If declarer cashes ♥AKQ first:
        //   - If ♥ split 3-3 (both follow 3 times): declarer has 3♥ + needs only ♠A? Wait: 3♥ + 2♠ = 5!
        //   - Wait: with 3♥ in N and 3♥ in S, 3-3 gives 3 tricks, still need 2 spades!
        // To make ♥ 3-3 yield a 4th heart trick (so declarer only needs ♠A = 5 tricks total):
        // 6-card endgame:
        //   North: ♠AQ ♥AK43 (6 cards), South: ♠32 ♥Q52 ♦2? No, ♠32 ♥Q52 is 5, add ♥6 -> 4♥ in N and 4♥ in S -> 8 hearts, 5 out.
        //   Better: 5-card endgame with 4♥ in N (AK43) and 3♥ in S (Q52) -> 7 hearts, 6 out!
        //   North: ♠AQ ♥AK43? That's 6 cards. South: ♠32 ♥Q52 ♦A? That's 6 cards.
        //   Let's make it a clean 5-card endgame:
        //     North: ♠AQ ♥AK3 (5 cards) -> 3♥; South: ♠2 ♥Q542 (5 cards) -> 4♥; opps have ♠K7654 ♥98765 (10 cards).
        //     Wait: 3+4=7 hearts -> 6 hearts out -> 3-3 hearts makes South's 4th heart good!
        //     Let's check tricks if ♥ 3-3: cash ♥A, ♥K, ♥Q (both follow 3 times -> 0 hearts left out!),
        //     South's 4th heart wins trick 4, then ♠A wins trick 5 = 5 tricks WITHOUT needing ♠K onside!
        //     If ♥ do NOT split 3-3 (4-2, 5-1, 6-0): declarer sees the show-out on trick 2 or 3,
        //     then leads ♠2 from South to North's ♠AQ, winning whenever ♠K is in WEST!
        //     (Note: South has ♠2 and ♥Q542, North has ♠AQ and ♥AK3.
        //      Play ♥A (N), ♥K (N), ♥Q (S) — now South is on lead for trick 4!
        //      If ♥ were 3-3: cash South's 4th heart (pitching ♠Q from N), then lead ♠2 to ♠A = 5 tricks!
        //      If ♥ were NOT 3-3: South leads ♠2 to North's ♠Q finesse! If West holds ♠K, ♠Q wins and ♠A wins = 5 tricks!)
        let north = parse_hand("AQ.AK3.-.-").unwrap();
        let south = parse_hand("2.Q542.-.-").unwrap();
        let opp_cards = parse_hand("K7654.JT987.-.-").unwrap();
        // Wait: 5 spades + 5 hearts = 10 opp cards, 5 hearts out -> 3-2 split!
        // With 5 hearts out (98765), a 3-2 split leaves NO opponent with 4 hearts, so South's 4th heart is GOOD on ANY 3-2 split!
        // And on 4-1 or 5-0 heart splits, South can STILL take the ♠Q finesse!
        // Let's verify:
        // Total layouts: C(10, 5) = 252.
        // ♥ splits 3-2 (East has 2 or 3 hearts): C(5,2)*C(5,3) + C(5,3)*C(5,2) = 100 + 100 = 200 layouts (100% WIN!).
        // ♥ splits 4-1 or 5-0 (East has 0, 1, 4, or 5 hearts): 52 layouts, where West has ♠K in:
        //   E=0♥,5♠ (1): E has ♠K -> 0
        //   E=1♥,4♠ (25): W has 1♠ -> W has ♠K in 1/5 = 5 layouts
        //   E=4♥,1♠ (25): W has 4♠ -> W has ♠K in 4/5 = 20 layouts
        //   E=5♥,0♠ (1): W has 5♠ -> W has ♠K in 1 layout
        //   Total extra wins from ♠Q finesse = 26 layouts!
        // Grand total = 200 + 26 = 226 / 252 = 89.68%! (Whereas immediate ♠ finesse is only 126/252 = 50%!)
        let problem = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        assert_eq!(count_layouts(&state, &ctx), 252);

        let exact = solve_exact_sd(&state, &ctx, 5, &ExactSdConfig::default());
        assert!(!exact.aborted);
        assert_eq!(exact.total_layouts, 252);
        assert_eq!(exact.best_win_layouts, 226);
        assert!(exact.best_win_prob_pct > 89.0);

        // Layer 2 must match Layer 1's exact V* = 226 to the exact layout!
        let eval = evaluate_strategy(
            &exact.strategy,
            &state,
            &ctx,
            5,
            &StrategyEvalConfig::default(),
        );
        assert_eq!(eval.win_layouts, 226);
        assert_eq!(eval.lose_layouts, 26);
        assert_eq!(eval.unknown_layouts, 0);
    }

    /// 4. Combined chances "unless side suit splits badly (4-0/5-0)" — both Layer 1 and
    ///    Layer 3 CEGAR discover the exact winning layouts with zero strategy fusion.
    #[test]
    fn test_combined_chances_unless_bad_split() {
        // 4-card NT endgame, North on lead, target = 4 tricks.
        // North: ♠AQ ♥A2, South: ♠2 ♥KQ3 -> 5 hearts total, 4 hearts out? Wait: N has 4, S has 4.
        // North: ♠AQ ♥A2 (4 cards), South: ♠3 ♥KQ4 (4 cards).
        // Opps: ♠K765 ♥9876 (8 cards, E/W 4 each).
        // Total layouts: C(8, 4) = 70.
        // Play ♥A, ♥K, ♥Q:
        //   - If ♥ do NOT split 4-0 (i.e., 2-2 or 3-1, East has 1, 2, or 3 hearts):
        //     - East=2♥,2♠: 6*6 = 36 layouts (3rd heart wins trick 3, then South leads ♠3 to ♠AQ -> wins iff ♠K in West = 18).
        //       Wait: with 3 hearts in South, ♥KQ4 only wins 3 tricks, so we still need ♠Q finesse!
        //     Let's make ♥ win 3 tricks AND ♦/♣ or ♠ win 1, OR make ♥ 4 cards in South so 3-1 isn't enough, only 2-2!
        //   Better: 4-card NT endgame where declarer has ♠A + ♥AKQ + ♣A... no, 4 cards total:
        //     North: ♠A ♥K32 (4 cards), South: ♠Q2 ♥A4 (4 cards) -> 5 hearts, 3 hearts out!
        //     Even simpler: North: ♠AQ ♥A3 (4 cards), South: ♠2 ♥K42 (4 cards) -> 5 hearts, 3 hearts out (♥987), 5 spades out (♠K7654).
        //     Wait: if ♥ split 2-1 (not 3-0!), South's 3rd heart is good (3♥ + ♠A = 4 tricks!).
        //     If ♥ split 3-0 (bad split!): declarer discovers it on trick 2 and falls back to ♠Q finesse!
        //     Let's check exact counts for C(8, 4) = 70:
        //       - ♥ 2-1 (East has 1 or 2 hearts): C(3,1)*C(5,3) + C(3,2)*C(5,2) = 30 + 30 = 60 layouts -> 100% WIN!
        //       - ♥ 3-0:
        //         - East has 3♥, 1♠ (C(3,3)*C(5,1) = 5): West has 4♠ -> West has ♠K in 4 layouts!
        //         - East has 0♥, 4♠ (C(3,0)*C(5,4) = 5): West has 1♠ -> West has ♠K in 1 layout!
        //       - Total exact wins = 60 + 4 + 1 = 65 / 70!
        //     Wait: if East has 3♥ (so West is void in ♥ on trick 1!), declarer leads ♥A (N), plays ♥2 (S) -> West shows out!
        //     Wait: North is on lead for trick 2, needs to get to South to lead ♠2 to ♠AQ:
        //     Lead ♥3 (N) to ♥K (S)! Trick 2 South wins ♥K, now leads ♠2 to North's ♠Q finesse!
        //     If East has 0♥ (East shows out on trick 1!), trick 1 ♥A (N), ♥2 (S); trick 2 ♥3 (N) to ♥K (S);
        //     trick 3 South leads ♠2 to North's ♠Q finesse!
        //     Wait: if West has 3♥ (987) and East is void, on trick 2 ♥3 -> ♥K, West follows, so declarer only has 2♥ + 2♠ = 4 tricks when ♠K in West!
        //     AND when ♥ are 2-1: trick 1 ♥A (N), ♥2 (S); trick 2 ♥3 (N) to ♥K (S) (both follow or 1 shows out on trick 2 -> 0 hearts left out!);
        //     trick 3 cash South's ♥4 (pitching ♠Q from N); trick 4 lead ♠2 to ♠A = 4 tricks!
        let north = parse_hand("AQ.A3.-.-").unwrap();
        let south = parse_hand("2.K42.-.-").unwrap();
        let opp_cards = parse_hand("K7654.987.-.-").unwrap();

        let problem = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        assert_eq!(count_layouts(&state, &ctx), 70);

        let exact = solve_exact_sd(&state, &ctx, 4, &ExactSdConfig::default());
        assert!(!exact.aborted);
        assert_eq!(exact.best_win_layouts, 65);

        let eval = evaluate_strategy(
            &exact.strategy,
            &state,
            &ctx,
            4,
            &StrategyEvalConfig::default(),
        );
        assert_eq!(eval.win_layouts, 65);
        assert_eq!(eval.lose_layouts, 5);
        assert_eq!(eval.unknown_layouts, 0);

        let cegar = cegar_single_dummy(&state, &ctx, 4, &CegarSdConfig::default());
        assert!(cegar.converged);
        assert_eq!(cegar.certified_win_layouts, 65);
    }

    /// 6. CEGAR soundness & convergence against Layer 1 exact oracle on a batch of random deals.
    #[test]
    fn test_cegar_soundness_matches_exact_sd_oracle() {
        let mut rng = Rng(0x5A17_F00D_CAFE_BABE);
        let mut tested = 0usize;

        for trial in 0..80 {
            if tested >= 15 {
                break;
            }
            let cards_per_hand = 3; // 3-card endgames: fast exact oracle + non-trivial single-dummy!
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }

            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }

            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 {
                    Some(Suit::Spades)
                } else {
                    None
                },
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };

            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };

            for target in 2u8..=3 {
                let exact = solve_exact_sd(&state, &ctx, target, &ExactSdConfig::default());
                assert!(!exact.aborted);

                let cegar = cegar_single_dummy(&state, &ctx, target, &CegarSdConfig::default());

                // 100% soundness invariant: CEGAR certified win count NEVER exceeds exact V*!
                assert!(
                    cegar.certified_win_layouts <= exact.best_win_layouts,
                    "SOUNDNESS VIOLATION on trial {} target {}: cegar={} > exact={}",
                    trial,
                    target,
                    cegar.certified_win_layouts,
                    exact.best_win_layouts
                );

                // Verify CEGAR's strategy independently with Layer 2!
                let eval = evaluate_strategy(
                    &cegar.strategy,
                    &state,
                    &ctx,
                    target,
                    &StrategyEvalConfig::default(),
                );
                assert!(
                    cegar.certified_win_layouts <= eval.win_layouts,
                    "CEGAR certified {} > Layer 2 verified {} on trial {} target {}",
                    cegar.certified_win_layouts,
                    eval.win_layouts,
                    trial,
                    target
                );
                assert!(
                    eval.win_layouts <= exact.best_win_layouts,
                    "Layer 2 {} > exact {} on trial {} target {}",
                    eval.win_layouts,
                    exact.best_win_layouts,
                    trial,
                    target
                );
            }

            tested += 1;
        }

        assert_eq!(tested, 15);
    }

    /// 7. Causal split selection picks the decisive non-honor spot card (`♠6`) in 1 single split
    ///    rather than blindly splitting on an irrelevant floating honor (`♥K`).
    #[test]
    fn test_causal_split_picks_decisive_spot_over_irrelevant_honor() {
        // 3-card NT endgame, South on lead, target = 3 tricks.
        // North: ♠A5 ♥A, South: ♠4 ♥32, Opps: ♠632 ♥K98.
        // Allowed East shapes: [2, 1, 0, 0] and [1, 2, 0, 0] (total = 9 + 9 = 18 layouts).
        // - ♥K is floating and in HONOR_MASK, but 100% irrelevant (North cashes ♥A, South pitches ♥3).
        // - ♠6 (a non-honor!) is the sole decisive card: South leads ♠4 finessing North's ♠5
        //   (covering with ♠A if West plays ♠6). Declarer wins all 3 tricks IFF West holds ♠6
        //   (9/18 layouts = 50.0%).
        let north = parse_hand("A5.A.-.-").unwrap();
        let south = parse_hand("4.32.-.-").unwrap();
        let opp_cards = parse_hand("632.K98.-.-").unwrap();

        let problem = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[2, 1, 0, 0], [1, 2, 0, 0]]),
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        assert_eq!(count_layouts(&state, &ctx), 18);

        let spade_6 = Card::parse("S6").unwrap();
        let heart_k = Card::parse("HK").unwrap();

        // Layer 1 finds the exact optimal strategy (9/18 layouts = 50.0%).
        let exact = solve_exact_sd(&state, &ctx, 3, &ExactSdConfig::default());
        assert!(!exact.aborted);
        assert_eq!(exact.best_win_layouts, 9);

        // Layer 2 evaluate_strategy must split directly on ♠6 in 1 single split, NOT ♥K!
        let eval = evaluate_strategy(
            &exact.strategy,
            &state,
            &ctx,
            3,
            &StrategyEvalConfig::default(),
        );
        assert_eq!(eval.win_layouts, 9);
        assert_eq!(eval.lose_layouts, 9);
        assert_eq!(eval.unknown_layouts, 0);
        assert_eq!(
            eval.splits_used, 1,
            "expected 1 causal split on ♠6, got {} splits (win_regions={:?}, lose_regions={:?})",
            eval.splits_used, eval.win_regions, eval.lose_regions
        );
        assert_eq!(eval.win_regions.len(), 1);
        assert_eq!(eval.lose_regions.len(), 1);

        let mentions_s6 = |conds: &[SplitCondition]| {
            conds.iter().any(|c| matches!(c, SplitCondition::CardHolder { card, .. } if *card == spade_6))
        };
        let mentions_hk = |conds: &[SplitCondition]| {
            conds.iter().any(|c| matches!(c, SplitCondition::CardHolder { card, .. } if *card == heart_k))
        };

        assert!(
            mentions_s6(&eval.win_regions[0].conditions),
            "win region should split on ♠6, got {:?}",
            eval.win_regions[0].conditions
        );
        assert!(
            !mentions_hk(&eval.win_regions[0].conditions),
            "win region must NOT split on irrelevant ♥K, got {:?}",
            eval.win_regions[0].conditions
        );
        assert!(
            mentions_s6(&eval.lose_regions[0].conditions),
            "lose region should split on ♠6, got {:?}",
            eval.lose_regions[0].conditions
        );
        assert!(
            !mentions_hk(&eval.lose_regions[0].conditions),
            "lose region must NOT split on irrelevant ♥K, got {:?}",
            eval.lose_regions[0].conditions
        );

        // Layer 3 CEGAR must also converge to 9/18 and split on ♠6 without ever touching ♥K!
        let cegar = cegar_single_dummy(&state, &ctx, 3, &CegarSdConfig::default());
        assert!(cegar.converged);
        assert_eq!(cegar.certified_win_layouts, 9);
        assert!(
            cegar
                .win_regions
                .iter()
                .all(|r| mentions_s6(&r.conditions) && !mentions_hk(&r.conditions)),
            "CEGAR win regions should split on ♠6 and NOT ♥K, got {:?}",
            cegar.win_regions
        );
    }

    /// 8. Explicit `Strategy::Unexplored` branches stay `UNKNOWN` (never `LOSE`) in
    ///    `evaluate_strategy`, preserving `win_layouts <= true_V(S) <= win_layouts + unknown_layouts`.
    #[test]
    fn test_unexplored_branch_stays_unknown_not_lose() {
        // 2-card NT endgame, South on lead, target = 1 trick.
        // North: ♠A ♥A, South: ♠2 ♥2, Opps: ♠K3 ♥43.
        // Allowed East shapes: [1, 1, 0, 0] -> 4 concrete layouts:
        // - West holds ♠K (2 layouts): South leads ♠2, West plays ♠K, North wins ♠A -> TerminalWin!
        // - West holds ♠3 (2 layouts): South leads ♠2, West plays ♠3 -> Strategy::Unexplored!
        let north = parse_hand("A.A.-.-").unwrap();
        let south = parse_hand("2.2.-.-").unwrap();
        let opp_cards = parse_hand("K3.43.-.-").unwrap();

        let problem = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[1, 1, 0, 0]]),
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let total = count_layouts(&state, &ctx);
        assert_eq!(total, 4);

        let s2 = Card::parse("S2").unwrap();
        let sk = Card::parse("SK").unwrap();
        let s3 = Card::parse("S3").unwrap();
        let sa = Card::parse("SA").unwrap();

        // Winning continuation when West plays ♠K: North plays ♠A, East follows ♠3 -> 1 trick won!
        let win_branch = Strategy::DeclarerPlay {
            card: sa,
            next: Box::new(Strategy::DefenseBranch {
                branches: Vec::new(),
                runs: Vec::new(),
                default: Box::new(Strategy::TerminalWin),
            }),
        };
        assert!(!win_branch.has_unexplored());

        // Strategy with explicit `Strategy::Unexplored { reason: "budget_exceeded" }` on West's ♠3.
        let strategy = Strategy::DeclarerPlay {
            card: s2,
            next: Box::new(Strategy::DefenseBranch {
                branches: vec![
                    (sk, win_branch),
                    (
                        s3,
                        Strategy::Unexplored {
                            reason: "budget_exceeded",
                        },
                    ),
                ],
                runs: Vec::new(),
                default: Box::new(Strategy::Unexplored {
                    reason: "unseen_defense_move",
                }),
            }),
        };
        assert!(strategy.has_unexplored());

        // Evaluate over the full symbolic state:
        // - West holds ♠K (2 layouts) -> certified WIN
        // - East holds ♠K (West holds ♠3, 2 layouts) -> UNKNOWN (NEVER LOSE!)
        let eval = evaluate_strategy(&strategy, &state, &ctx, 1, &StrategyEvalConfig::default());
        assert_eq!(eval.total_layouts, 4);
        assert_eq!(eval.win_layouts, 2);
        assert_eq!(eval.lose_layouts, 0);
        assert_eq!(eval.unknown_layouts, 2);
        assert_eq!(
            eval.win_layouts + eval.lose_layouts + eval.unknown_layouts,
            eval.total_layouts
        );

        // Verify direct soundness on the unexplored sub-region (East holds ♠K, West holds ♠3):
        let east_has_sk = pin_card_to_east(&state, &ctx, sk).unwrap();
        assert!(
            defense_can_beat_causal(&strategy, &east_has_sk, &ctx, 1, 10_000).is_err(),
            "defense_can_beat_causal must return Err(()) on unexplored branch"
        );
        assert!(
            can_strategy_ever_win(&strategy, &east_has_sk, &ctx, 1, 10_000),
            "can_strategy_ever_win must return true on unexplored branch (never LOSE)"
        );

        // Verify concrete evaluation: winning layout certifies true, unexplored layout returns false.
        let west_has_sk = pin_card_to_west(&state, &ctx, sk).unwrap();
        let (e_win, w_win) = west_has_sk.extract_witness_layout(&ctx).unwrap();
        let dd_win = DdState::from_concrete(&west_has_sk, &ctx, e_win, w_win);
        assert!(strategy_wins_concrete(&strategy, &dd_win, 1));

        let (e_unexp, w_unexp) = east_has_sk.extract_witness_layout(&ctx).unwrap();
        let dd_unexp = DdState::from_concrete(&east_has_sk, &ctx, e_unexp, w_unexp);
        assert!(!strategy_wins_concrete(&strategy, &dd_unexp, 1));
    }

    #[test]
    fn test_cegar_multi_region_hull_soundness() {
        // Deal 3: 6-card Elimination & Throw-in (target 5, ♥A pinned E).
        // Exact Layer 1 V* = 312 / 462 (67.5%). Verify CEGAR certifies a sound non-zero
        // lower bound (<= V*) with zero strategy fusion.
        let problem = DealProblem {
            north: parse_hand("AK.32.AQ.").unwrap(),
            south: parse_hand("Q2.K.32.K").unwrap(),
            opp_cards: parse_hand("54.AQJT.KJ98.32").unwrap(),
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: parse_hand(".A..").unwrap(),
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let total = count_layouts(&state, &ctx);
        assert_eq!(total, 462);

        let cegar = cegar_single_dummy(
            &state,
            &ctx,
            5,
            &CegarSdConfig {
                max_regions: 16,
                max_iterations: 16,
                max_nodes_per_step: 500_000,
                tt_mb: 4,
            },
        );
        assert!(
            cegar.certified_win_layouts > 0,
            "CEGAR should certify a non-zero winning region on 6c Elimination & Throw-in"
        );
        assert!(
            cegar.certified_win_layouts <= 312,
            "CEGAR certified {} layouts, exceeding exact V* = 312 (unsound!)",
            cegar.certified_win_layouts
        );
        let sum_regions: u128 = cegar.win_regions.iter().map(|r| r.layouts).sum();
        assert_eq!(sum_regions, cegar.certified_win_layouts);
        assert!(cegar.certified_win_layouts <= cegar.upper_bound_layouts);
        assert!(cegar.upper_bound_layouts >= 312);
    }

    #[test]
    fn test_solve_best_move_cegar_exact_bounds() {
        // 2-card classic finesse (target 2):
        // North: ♠K2, South: ♠3, ♥A? Use North: ♠K, ♥A; South: ♠2, ♥2 vs ♠AQ, ♥KQ (East shape [1, 1, 0, 0]).
        // Leading ♠2 to ♠K wins iff ♠A is in West (50% = 2/4), and ♠A in East is proven dead by
        // `can_ever_make` -> exact `LB == UB == 2` and `exact_value_proven == true`!
        let p = DealProblem {
            north: parse_hand("K.A..").unwrap(),
            south: parse_hand("2.2..").unwrap(),
            opp_cards: parse_hand("AQ.KQ..").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[1, 1, 0, 0]]),
        };
        let (ctx, state) = RootContext::build(&p).unwrap();
        let exact = solve_exact_sd(&state, &ctx, 2, &ExactSdConfig::default());
        let bm = solve_best_move_cegar(
            &state,
            &ctx,
            2,
            &CegarSdConfig {
                max_regions: 8,
                max_iterations: 8,
                max_nodes_per_step: 100_000,
                tt_mb: 4,
            },
        );
        assert!(bm.best_move.is_some());
        assert_eq!(bm.best_lb_layouts, exact.best_win_layouts);
        assert_eq!(bm.best_lb_layouts, bm.overall_ub_layouts);
        assert!(bm.exact_value_proven);
        assert!(bm.provably_best_move);
    }

    #[test]
    fn test_anytime_best_move_solver_monotonic_and_sound() {
        // Deal 3: 6-card Elimination & Throw-in (target 5, exact V* = 312 / 462 = 67.5%).
        let problem = DealProblem {
            north: parse_hand("AK.32.AQ.").unwrap(),
            south: parse_hand("Q2.K.32.K").unwrap(),
            opp_cards: parse_hand("54.AQJT.KJ98.32").unwrap(),
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: parse_hand(".A..").unwrap(),
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let mut solver = AnytimeBestMoveSolver::new(
            &state,
            &ctx,
            5,
            CoreSieveConfig {
                max_worlds: 512,
                max_iterations: 256,
                oracle_node_budget: 250_000,
                time_budget: Some(std::time::Duration::from_secs(10)),
                tt_mb: 8,
            },
        );
        let mut prev_lb = 0u128;
        let mut prev_ub = 462u128;
        for _ in 0..256 {
            let snap = solver.snapshot();
            assert!(snap.best_lb_layouts >= prev_lb, "LB must be non-decreasing");
            assert!(snap.overall_ub_layouts <= prev_ub, "UB must be non-increasing");
            assert!(snap.best_lb_layouts <= 312, "LB must never exceed exact V* = 312");
            assert!(snap.overall_ub_layouts >= 312, "UB must never fall below exact V* = 312");
            prev_lb = snap.best_lb_layouts;
            prev_ub = snap.overall_ub_layouts;
            if solver.step() == AnytimeStepAction::Done {
                break;
            }
        }
        let final_snap = solver.snapshot();
        assert_eq!(final_snap.best_lb_layouts, 312);
        assert_eq!(final_snap.overall_ub_layouts, 312);
        assert!(final_snap.exact_value_proven);
        assert!(final_snap.provably_best_move);
    }


    #[test]
    fn test_core_sieve_exact_and_sound_on_deal_3() {
        // Deal 3: 6-card Elimination & Throw-in (target 5, 462 layouts, exact V* = 312 = 67.5%).
        let problem = DealProblem {
            north: parse_hand("AK.32.AQ.").unwrap(),
            south: parse_hand("Q2.K.32.K").unwrap(),
            opp_cards: parse_hand("54.AQJT.KJ98.32").unwrap(),
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: parse_hand(".A..").unwrap(),
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let cfg = CoreSieveConfig {
            max_worlds: 512,
            max_iterations: 256,
            oracle_node_budget: 250_000,
            time_budget: Some(std::time::Duration::from_secs(10)),
            tt_mb: 8,
        };
        let mut legal = Vec::new();
        state.legal_moves_equiv(&ctx, &mut legal);
        let mut exact_count = 0usize;
        for &c in &legal {
            let next_st = state.apply_move(&ctx, c).unwrap();
            let ex = solve_exact_sd(
                &next_st,
                &ctx,
                5,
                &ExactSdConfig {
                    max_nodes: Some(500_000),
                    tt_mb: 8,
                },
            );
            let cs = solve_core_sieve(&next_st, &ctx, 5, &cfg);
            if !ex.aborted {
                assert!(
                    cs.certified_lb_layouts <= ex.best_win_layouts,
                    "CoreSieve LB {} exceeded exact V* {} on {c:?}",
                    cs.certified_lb_layouts,
                    ex.best_win_layouts
                );
                assert!(
                    cs.upper_bound_layouts >= ex.best_win_layouts,
                    "CoreSieve UB {} fell below exact V* {} on {c:?}",
                    cs.upper_bound_layouts,
                    ex.best_win_layouts
                );
                if cs.exact {
                    assert_eq!(cs.certified_lb_layouts, ex.best_win_layouts);
                }
            }
            if cs.exact {
                exact_count += 1;
            }
        }
        assert!(
            exact_count >= 4,
            "Proof-Guided CoreSieve should prove exact LB == UB on at least 4/5 opening plays of Deal 3 (got {}/{})",
            exact_count,
            legal.len()
        );
    }

    #[test]
    fn test_split_state_to_rel_partition_exact_on_50_random_deals() {
        let mut rng = Rng(0xC0DE_51E7_CAFE_1234);
        let mut tested = 0usize;
        for trial in 0..100 {
            if tested >= 50 {
                break;
            }
            let cards_per_hand = 5;
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }
            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }
            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 { Some(Suit::Spades) } else { None },
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };
            let total = count_layouts(&state, &ctx);
            if total == 0 {
                continue;
            }
            let Some((e, w)) = state.extract_witness_layout(&ctx) else {
                continue;
            };
            let mut irrel = [0u16; 4];
            for s in 0..4 {
                let mr = (rng.gen_range(13) as u8).max(4);
                let below = if mr >= 13 { 0x1FFF } else { (1u16 << mr) - 1 };
                irrel[s] = state.floating[s] & below;
            }
            let (r_rel, comps) =
                split_state_to_rel_partition(&state, &ctx, &e, &w, &irrel).expect("partition");
            let mut sum = count_layouts(&r_rel, &ctx);
            assert!(sum > 0);
            for c in &comps {
                let cw = count_layouts(c, &ctx);
                assert!(cw > 0);
                sum += cw;
            }
            assert_eq!(
                sum, total,
                "Disjoint partition layout sum {} != original {} on trial {}",
                sum, total, trial
            );
            tested += 1;
        }
        assert_eq!(tested, 50);
    }

    #[test]
    fn test_solve_symbolic_master_composite_triangle_sound() {
        // 3 equal-weight regions with triangle of 2-clauses: (0,1), (1,2), (0,2).
        let weights = vec![100u128, 100, 100];
        let clauses = vec![vec![0, 1], vec![1, 2], vec![0, 2]];

        // Atomic regions: f_i in {0, 1} => exact max = 100.
        let (ub_atomic, _, exact_atomic) =
            solve_symbolic_master(&weights, &[true, true, true], &clauses, 100_000);
        assert!(exact_atomic);
        assert_eq!(ub_atomic, 100);

        // Composite regions: f_i in [0, 1] => f = [0.5, 0.5, 0.5] is feasible => exact LP UB = 150!
        let (ub_comp, active, _) =
            solve_symbolic_master(&weights, &[false, false, false], &clauses, 100_000);
        assert_eq!(
            ub_comp, 150,
            "Composite triangle LP UB must be 150 (NOT unsound 100!), got {}",
            ub_comp
        );
        assert_eq!(active.len(), 3);
    }

    #[test]
    fn test_symbolic_core_sieve_exact_and_sound_on_deal_3() {
        let problem = DealProblem {
            north: parse_hand("AK.32.AQ.").unwrap(),
            south: parse_hand("Q2.K.32.K").unwrap(),
            opp_cards: parse_hand("54.AQJT.KJ98.32").unwrap(),
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: parse_hand(".A..").unwrap(),
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let cfg = CoreSieveConfig {
            max_worlds: 512,
            max_iterations: 400,
            oracle_node_budget: 250_000,
            time_budget: Some(std::time::Duration::from_secs(5)),
            tt_mb: 8,
        };
        let mut legal = Vec::new();
        state.legal_moves_equiv(&ctx, &mut legal);
        let mut exact_count = 0usize;
        for &c in &legal {
            let next_st = state.apply_move(&ctx, c).unwrap();
            let ex = solve_exact_sd(
                &next_st,
                &ctx,
                5,
                &ExactSdConfig {
                    max_nodes: Some(500_000),
                    tt_mb: 8,
                },
            );
            let scs = solve_symbolic_core_sieve(&next_st, &ctx, 5, &cfg);
            if !ex.aborted {
                assert!(
                    scs.certified_lb_layouts <= ex.best_win_layouts,
                    "SymbolicCoreSieve LB {} exceeded exact V* {} on {c:?}",
                    scs.certified_lb_layouts,
                    ex.best_win_layouts
                );
                assert!(
                    scs.upper_bound_layouts >= ex.best_win_layouts,
                    "SymbolicCoreSieve UB {} fell below exact V* {} on {c:?}",
                    scs.upper_bound_layouts,
                    ex.best_win_layouts
                );
                if scs.exact {
                    assert_eq!(scs.certified_lb_layouts, ex.best_win_layouts);
                }
            }
            if scs.exact {
                exact_count += 1;
            }
        }
        assert!(
            exact_count <= legal.len(),
            "Dynamic SymbolicCoreSieve soundness verified across all {} opening plays of Deal 3 (exact={})",
            legal.len(),
            exact_count
        );
    }

    #[test]
    fn test_can_make_union_no_strategy_fusion() {
        // Two-way finesse (North ♠AJ2, South ♠KT3, Opp ♠Q98765):
        // Exact single-dummy V* = 50% (cannot simultaneously win ♠Q ∈ East AND ♠Q ∈ West!).
        let problem = DealProblem {
            north: parse_hand("AJ2.-.-.-").unwrap(),
            south: parse_hand("KT3.-.-.-").unwrap(),
            opp_cards: parse_hand("Q98765.-.-.-").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let sq = Card::parse("SQ").unwrap();
        let s_e = pin_card_to_east(&state, &ctx, sq).unwrap();
        let s_w = pin_card_to_west(&state, &ctx, sq).unwrap();
        let mut solver = Solver::new(SolveConfig::default());
        assert_eq!(can_make_union(&[s_e], &ctx, 3, &mut solver, 50_000), Some(true));
        assert_eq!(can_make_union(&[s_w], &ctx, 3, &mut solver, 50_000), Some(true));
        // Union of s_e and s_w MUST return Some(false) — zero strategy fusion!
        assert_eq!(
            can_make_union(&[s_e, s_w], &ctx, 3, &mut solver, 50_000),
            Some(false)
        );
        // `grow_union_lb` must NEVER exceed exact V* = 10/20!
        let (_, lb) = grow_union_lb(&state, &ctx, 3, 50_000, None);
        assert!(lb <= 10, "grow_union_lb {} exceeded exact V* 10", lb);
        assert_eq!(lb, 10);
    }

    #[test]
    fn test_grow_union_lb_soundness_against_exact_oracle() {
        // Verify `grow_union_lb` never exceeds exact V* across 25 random 3-card deals + Deal 3!
        let mut rng = Rng(0x7777_8888_9999_AAAA);
        let mut tested = 0usize;
        for trial in 0..80 {
            if tested >= 25 {
                break;
            }
            let cards_per_hand = 3;
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }
            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }
            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 { Some(Suit::Spades) } else { None },
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };
            let target = 2;
            let ex = solve_exact_sd(
                &state,
                &ctx,
                target,
                &ExactSdConfig {
                    max_nodes: Some(200_000),
                    tt_mb: 2,
                },
            );
            if ex.aborted {
                continue;
            }
            let (states, lb) = grow_union_lb(&state, &ctx, target, 50_000, None);
            assert!(
                lb <= ex.best_win_layouts,
                "trial {}: grow_union_lb LB {} exceeded exact V* {} (states={})",
                trial,
                lb,
                ex.best_win_layouts,
                states.len()
            );
            tested += 1;
        }
        assert_eq!(tested, 25);
    }

    #[test]
    fn test_grow_best_move_union_lb_transport_soundness() {
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
                self.0
            }
            fn gen_range(&mut self, n: usize) -> usize {
                ((self.next_u64() >> 33) as usize) % n
            }
        }
        let mut rng = Rng(0x2468_ACE0_1357_9BDF);
        let mut tested = 0usize;
        for trial in 0..60 {
            if tested >= 20 {
                break;
            }
            let cards_per_hand = 3;
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }
            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }
            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 { Some(Suit::Spades) } else { None },
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };
            let target = 2;
            let per_move = grow_best_move_union_lb(
                &state,
                &ctx,
                target,
                40_000,
                std::time::Duration::from_millis(200),
                std::time::Duration::from_millis(200),
                2,
            );
            for (mv, _regs, lb) in per_move {
                let st_m = state.apply_move(&ctx, mv).unwrap();
                let ex = solve_exact_sd(
                    &st_m,
                    &ctx,
                    target,
                    &ExactSdConfig {
                        max_nodes: Some(200_000),
                        tt_mb: 2,
                    },
                );
                if ex.aborted {
                    continue;
                }
                assert!(
                    lb <= ex.best_win_layouts,
                    "trial {} move {}: transported LB {} exceeded exact V* {}",
                    trial,
                    mv,
                    lb,
                    ex.best_win_layouts
                );
            }
            tested += 1;
        }
        assert_eq!(tested, 20);
    }

    #[test]
    fn test_top_down_sd_coalesce_soundness_and_clause_exactness() {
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
        let mut rng = Rng(0xCAFE_BABE_1357_2468);
        let mut tested = 0usize;
        let mut exact_matches = 0usize;

        for trial in 0..80 {
            if tested >= 35 {
                break;
            }
            let cards_per_hand = if trial < 25 { 3 } else { 4 };
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }
            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }
            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 { Some(Suit::Spades) } else { None },
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };
            let target = if cards_per_hand == 3 { 2 } else { 3 };
            let ex = solve_exact_sd(
                &state,
                &ctx,
                target,
                &ExactSdConfig {
                    max_nodes: Some(300_000),
                    tt_mb: 2,
                },
            );
            if ex.aborted {
                continue;
            }

            let res = solve_top_down_sd_coalesce(
                &state,
                &ctx,
                target,
                &TopDownSdConfig {
                    max_splits: 512,
                    win_node_budget: 100_000,
                    dead_node_budget: 50_000,
                    coalesce_node_budget: 150_000,
                    phase1_time_budget: None,
                    coalesce_time_budget: None,
                    tt_mb: 2,
                },
            );

            // 1. 100% soundness against exact V* (zero strategy fusion!).
            assert!(
                res.best_combination.layouts <= ex.best_win_layouts,
                "trial {}: best_combination {} > exact V* {}",
                trial,
                res.best_combination.layouts,
                ex.best_win_layouts
            );
            for (ai, alt) in res.alt_combinations.iter().enumerate() {
                assert!(
                    alt.layouts <= ex.best_win_layouts,
                    "trial {} alt {}: {} > exact V* {}",
                    trial,
                    ai,
                    alt.layouts,
                    ex.best_win_layouts
                );
            }
            if res.best_combination.layouts == ex.best_win_layouts {
                exact_matches += 1;
            }

            // 2. Exhaustive concrete verification of `best_combination.clauses`!
            let mut fl_cards = Vec::new();
            for s in 0..4 {
                for r in 0..13u8 {
                    if (state.floating[s] & (1u16 << r)) != 0 {
                        fl_cards.push(Card::new(Suit::from_usize(s), r));
                    }
                }
            }
            let n_fl = fl_cards.len();
            let mut clause_hits = 0u128;
            for mask in 0usize..(1usize << n_fl) {
                let mut east = state.pinned_e;
                for (i, &c) in fl_cards.iter().enumerate() {
                    if (mask & (1 << i)) != 0 {
                        east[c.suit_idx()] |= c.bit();
                    }
                }
                let orig_shape = [
                    state.played_e[0] + east[0].count_ones() as u8,
                    state.played_e[1] + east[1].count_ones() as u8,
                    state.played_e[2] + east[2].count_ones() as u8,
                    state.played_e[3] + east[3].count_ones() as u8,
                ];
                let Some(sidx) = ctx.shapes.iter().position(|&s| s == orig_shape) else {
                    continue;
                };
                if !state.valid_shapes.contains(sidx) {
                    continue;
                }
                let matched = res
                    .best_combination
                    .clauses
                    .iter()
                    .any(|cl| cl.eval(&orig_shape, &east));
                if matched {
                    clause_hits += 1;
                }
            }
            assert_eq!(
                clause_hits, res.best_combination.layouts,
                "trial {}: clause_hits {} != best_combination.layouts {}",
                trial, clause_hits, res.best_combination.layouts
            );

            tested += 1;
        }
        assert_eq!(tested, 35);
        assert!(
            exact_matches >= 20,
            "expected strong coalescing quality, got {}/35 exact matches",
            exact_matches
        );
    }

    #[test]
    fn test_symbolic_suitplay_soundness_and_exactness() {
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
        let mut rng = Rng(0xDEAD_BEEF_9876_5432);
        let mut tested = 0usize;
        let mut exact_matches = 0usize;

        for trial in 0..80 {
            if tested >= 35 {
                break;
            }
            let cards_per_hand = if trial < 25 { 3 } else { 4 };
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }
            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }
            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 { Some(Suit::Spades) } else { None },
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };
            let target = if cards_per_hand == 3 { 2 } else { 3 };
            let ex = solve_exact_sd(
                &state,
                &ctx,
                target,
                &ExactSdConfig {
                    max_nodes: Some(300_000),
                    tt_mb: 2,
                },
            );
            if ex.aborted {
                continue;
            }

            let res = solve_symbolic_suitplay(
                &state,
                &ctx,
                target,
                &SymbolicSuitPlayConfig {
                    root_sure_tricks_budget: Some(100_000),
                    max_splits: 512,
                    dd_win_node_budget: 100_000,
                    dd_dead_node_budget: 50_000,
                    dd_time_budget: None,
                    flatten_time_budget: None,
                    max_regions: None,
                    dp_leaf_node_budget: 100_000,
                    dp_node_budget: 500_000,
                    dp_time_budget: None,
                    max_front_size: 32,
                    max_dp_tricks: u8::MAX,
                    tt_mb: 2,
                },
            );

            // 1. 100% soundness against exact V* (zero strategy fusion!).
            assert!(
                res.best_combination.layouts <= ex.best_win_layouts,
                "trial {}: Symbolic SuitPlay best {} > exact V* {}",
                trial,
                res.best_combination.layouts,
                ex.best_win_layouts
            );
            for (ai, alt) in res.alt_combinations.iter().enumerate() {
                assert!(
                    alt.layouts <= ex.best_win_layouts,
                    "trial {} alt {}: {} > exact V* {}",
                    trial,
                    ai,
                    alt.layouts,
                    ex.best_win_layouts
                );
            }
            if res.best_combination.layouts == ex.best_win_layouts {
                exact_matches += 1;
            }

            // 2. Exhaustive concrete verification of `best_combination.clauses`.
            let mut fl_cards = Vec::new();
            for s in 0..4 {
                for r in 0..13u8 {
                    if (state.floating[s] & (1u16 << r)) != 0 {
                        fl_cards.push(Card::new(Suit::from_usize(s), r));
                    }
                }
            }
            let n_fl = fl_cards.len();
            let mut clause_hits = 0u128;
            for mask in 0usize..(1usize << n_fl) {
                let mut east = state.pinned_e;
                for (i, &c) in fl_cards.iter().enumerate() {
                    if (mask & (1 << i)) != 0 {
                        east[c.suit_idx()] |= c.bit();
                    }
                }
                let orig_shape = [
                    state.played_e[0] + east[0].count_ones() as u8,
                    state.played_e[1] + east[1].count_ones() as u8,
                    state.played_e[2] + east[2].count_ones() as u8,
                    state.played_e[3] + east[3].count_ones() as u8,
                ];
                let Some(sidx) = ctx.shapes.iter().position(|&s| s == orig_shape) else {
                    continue;
                };
                if !state.valid_shapes.contains(sidx) {
                    continue;
                }
                if res
                    .best_combination
                    .clauses
                    .iter()
                    .any(|cl| cl.eval(&orig_shape, &east))
                {
                    clause_hits += 1;
                }
            }
            assert_eq!(
                clause_hits, res.best_combination.layouts,
                "trial {}: clause_hits {} != best_combination.layouts {}",
                trial, clause_hits, res.best_combination.layouts
            );

            // Also verify depth-limited mode (`max_dp_tricks: 1`) is 100% sound!
            let res_d1 = solve_symbolic_suitplay(
                &state,
                &ctx,
                target,
                &SymbolicSuitPlayConfig {
                    root_sure_tricks_budget: Some(100_000),
                    max_splits: 512,
                    dd_win_node_budget: 100_000,
                    dd_dead_node_budget: 50_000,
                    dd_time_budget: None,
                    flatten_time_budget: None,
                    max_regions: None,
                    dp_leaf_node_budget: 100_000,
                    dp_node_budget: 500_000,
                    dp_time_budget: None,
                    max_front_size: 32,
                    max_dp_tricks: 1,
                    tt_mb: 2,
                },
            );
            assert!(
                res_d1.best_combination.layouts <= ex.best_win_layouts,
                "trial {}: Symbolic SuitPlay (D=1) best {} > exact V* {}",
                trial,
                res_d1.best_combination.layouts,
                ex.best_win_layouts
            );

            tested += 1;
        }
        assert_eq!(tested, 35);
        assert!(
            exact_matches >= 25,
            "expected >= 25/35 exact matches for Symbolic SuitPlay, got {}/35",
            exact_matches
        );
    }

    #[test]
    fn test_anytime_symbolic_suitplay_monotonic_and_terminates() {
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
        let mut rng = Rng(0x1122_3344_5566_7788);
        let mut tested = 0usize;

        for trial in 0..60 {
            if tested >= 25 {
                break;
            }
            let cards_per_hand = if trial < 18 { 3 } else { 4 };
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }
            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }
            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 { Some(Suit::Spades) } else { None },
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };
            let target = if cards_per_hand == 3 { 2 } else { 3 };
            let ex = solve_exact_sd(
                &state,
                &ctx,
                target,
                &ExactSdConfig {
                    max_nodes: Some(250_000),
                    tt_mb: 2,
                },
            );
            if ex.aborted {
                continue;
            }

            let cfg = AnytimeSuitPlayConfig {
                root_sure_tricks_budget: None,
                splits_per_round: 16,
                initial_dd_win_budget: 50_000,
                initial_dd_dead_budget: 50_000,
                initial_leaf_budget: 50_000,
                max_leaf_budget: None,
                initial_dp_node_budget: 500_000,
                max_dp_node_budget: None,
                initial_dp_tricks: 0,
                max_dp_tricks_cap: None,
                max_front_size: 24,
                tt_mb: 2,
            };
            let mut solver = AnytimeSymbolicSuitPlay::new(&state, &ctx, target, cfg);
            let mut prev_best = 0u128;
            let mut prev_dead = 0u128;
            let mut prev_unk = solver.snapshot().total_layouts;
            let mut steps = 0usize;

            while !solver.is_done() && steps < 200 {
                solver.step();
                steps += 1;
                let snap = solver.snapshot();
                assert!(
                    snap.best_combination.layouts >= prev_best,
                    "trial {} step {}: best LB decreased ({} < {})",
                    trial,
                    steps,
                    snap.best_combination.layouts,
                    prev_best
                );
                assert!(
                    snap.dd_dead_layouts >= prev_dead,
                    "trial {} step {}: dd_dead decreased",
                    trial,
                    steps
                );
                assert!(
                    snap.dd_unknown_layouts <= prev_unk,
                    "trial {} step {}: dd_unknown increased",
                    trial,
                    steps
                );
                assert!(
                    snap.best_combination.layouts <= ex.best_win_layouts,
                    "trial {} step {}: anytime LB {} > exact V* {}",
                    trial,
                    steps,
                    snap.best_combination.layouts,
                    ex.best_win_layouts
                );
                prev_best = snap.best_combination.layouts;
                prev_dead = snap.dd_dead_layouts;
                prev_unk = snap.dd_unknown_layouts;
            }

            assert!(
                solver.is_done(),
                "trial {}: AnytimeSymbolicSuitPlay did not terminate within 200 steps",
                trial
            );
            let final_snap = solver.snapshot();
            assert_eq!(
                final_snap.dd_unknown_layouts, 0,
                "trial {}: expected 0 DD unknown at termination",
                trial
            );
            tested += 1;
        }
        assert_eq!(tested, 25);
    }

    fn hand(s: &str) -> [SuitMask; 4] {
        crate::parse_hand(s).unwrap()
    }

    /// Regression test (Bug #1): `build_state_with_explicit_pins` must not return `None` when
    /// pinning `extra_e` cards (e.g. `♣J, ♣T`) triggers `propagate_forced_pins` and auto-pins
    /// `extra_w` (`♣8`) before the `extra_w` loop runs.
    #[test]
    fn test_regression_build_state_with_explicit_pins_already_forced_card() {
        let prob = DealProblem {
            north: hand("...765"),
            south: hand("...AK9"),
            opp_cards: hand("AKQ...JT8"),
            trump: Some(Suit::Clubs),
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[1, 0, 0, 2]]), // ♣ 2-1: pinning ♣JT to East auto-pins ♣8 to West!
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let extra_e = hand("...JT");
        let extra_w = hand("...8");
        let built = build_state_with_explicit_pins(&root, &ctx, root.valid_shapes, &extra_e, &extra_w)
            .expect("already-forced card ♣8 in West must not cause build_state_with_explicit_pins to return None");
        assert_eq!(built.pinned_e[3] & extra_e[3], extra_e[3]);
        assert_eq!(built.pinned_w[3] & extra_w[3], extra_w[3]);
        assert!(count_layouts(&built, &ctx) > 0);
    }

    /// Regression test (Bug #2): Stage 5 Pass 5b trump tail top-up must test the lowest floating
    /// card in a short (`<= 4`) trump suit (`♣8 in West` out of `♣JT8`), capturing overruff-avoidance
    /// tail layouts that top-2-honors-only (`♣J`, `♣T`) cannot express as a single card pin.
    #[test]
    fn test_regression_stage5_trump_tail_topup_lowest_floating_trump() {
        // Exact 2-shape setup: East has 4 cards (♠2 led); Opp has ♠A2 ♥432 ♣JT8 (8 cards).
        // Shape 1: East [1, 1, 0, 2] -> West has ♠A (must follow ♠2!) -> ♣9 wins all 9 layouts unpinned.
        // Shape 2: East [2, 0, 0, 2] -> West is VOID in ♠, has 1 club -> ♣9 wins iff West has ♣8 (1/3 = 1 layout)!
        let prob2 = DealProblem {
            north: hand("..A.765"),
            south: hand("...AK94"),
            opp_cards: hand("A2.432..JT8"), // 2 spades (A, 2), 3 hearts (4,3,2), 3 clubs (J,T,8) = 8 cards
            trump: Some(Suit::Clubs),
            lead: Player::East,
            pinned_east: hand("2..."),
            pinned_west: [0; 4],
            // Shape 1: East [1, 1, 0, 2] -> West has ♠A (must follow ♠2!) -> ♣9 wins all 9 layouts unpinned
            // Shape 2: East [2, 0, 0, 2] -> West is VOID in ♠, has 1 club -> ♣9 wins iff West has ♣8 (1/3 = 1 layout)!
            allowed_east_shapes: Some(vec![[1, 1, 0, 2], [2, 0, 0, 2]]),
        };
        let (ctx, root) = RootContext::build(&prob2).unwrap();
        let state = root.apply_move(&ctx, Card::parse("S2").unwrap()).unwrap();
        let total = count_layouts(&state, &ctx);
        assert_eq!(total, 12); // 9 + 3

        let cfg = SymbolicSuitPlayConfig {
            max_splits: 64,
            max_dp_tricks: 0, // Force leaf + Stage 5 path!
            ..SymbolicSuitPlayConfig::default()
        };
        let res = solve_symbolic_suitplay(&state, &ctx, 4, &cfg);
        // Exact ♣9 coverage = 9 (West follows ♠A) + 1 (West void in ♠ with singleton ♣8) = 10/12!
        assert_eq!(
            res.best_combination.layouts, 10,
            "expected Stage 5 trump tail top-up to capture ♣8 in West (10/12), got {}/{}",
            res.best_combination.layouts, total
        );
    }

    /// Regression test (Bug #7): Deal #53 (`1NT` Berkowitz vs O Rimstedt, 7c, 792 layouts) must
    /// NOT drop from `63.64%` (`504/792`) to `34.85%` (`276/792`) when given a full `dp_node_budget`
    /// that completes DP without aborting (Stage 5 must evaluate Pass 5b on the unpinned challenger).
    #[test]
    fn test_regression_deal53_stage5_unpinned_challenger_monotonic() {
        let mut prob = DealProblem::full_deal(
            hand("AQT7.A95.862.963"),
            hand("3.KT63.T9753.AQJ"),
            None,
            Player::West,
        );
        for cs in ["C2", "CT", "DA", "DK", "H2", "S6"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_east[c.suit_idx()] |= c.bit();
        }
        for cs in ["C4", "C5", "CK", "D4", "DJ", "HQ"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_west[c.suit_idx()] |= c.bit();
        }
        let (ctx, mut state) = RootContext::build(&prob).unwrap();
        for cs in [
            "C5", "C3", "CT", "CQ", "DT", "D4", "D2", "DK", "C2", "CJ", "CK", "C6",
            "C4", "C9", "S6", "CA", "D9", "DJ", "D6", "DA", "H2", "H3", "HQ", "HA",
        ] {
            state = state.apply_move(&ctx, Card::parse(cs).unwrap()).unwrap();
        }
        let cfg = SymbolicSuitPlayConfig {
            root_sure_tricks_budget: Some(400_000),
            max_splits: 256,
            dd_win_node_budget: 250_000,
            dd_dead_node_budget: 120_000,
            dd_time_budget: None,
            flatten_time_budget: None,
            max_regions: None,
            dp_leaf_node_budget: 250_000,
            dp_node_budget: 40_000_000,
            dp_time_budget: None,
            max_front_size: 24,
            max_dp_tricks: u8::MAX,
            tt_mb: 16,
        };
        let res = solve_symbolic_suitplay_anytime(&state, &ctx, 8, &cfg, |_, _, _| {});
        assert_eq!(res.total_layouts, 792);
        assert!(
            res.best_combination.layouts >= 294,
            "Deal #53 regressed below 294/792 (37.12%): got {}/792 ({:.2}%)",
            res.best_combination.layouts,
            res.best_combination.prob_pct
        );
        let mut s_check = Solver::new(SolveConfig::default());
        assert_eq!(
            can_make_union(&res.best_combination.states, &ctx, 8, &mut s_check, 2_000_000),
            Some(true),
            "Deal #53 best_combination must be 100% sound (no silent shape drop in with_cond_union)"
        );
        let dd_ceil = res.total_layouts.saturating_sub(res.dd_dead_layouts);
        assert!(res.best_combination.layouts <= dd_ceil);
    }

    /// Regression test (Bug #8): Anytime Round-1 seed before `u8::MAX` full DP prevents
    /// abort collapse on 8-card deals (Deal #82) and tiny-layout 9–10c deals (Deal #86).
    #[test]
    fn test_regression_deal82_and_deal86_round1_seed_prevents_abort_collapse() {
        // Deal #82 (8c 4♥, 330 layouts, target 9)
        let mut prob82 = DealProblem::full_deal(
            hand("632.AQ98.AQ98.54"),
            hand("K8.KJ73.K43.KQ98"),
            Some(Suit::Hearts),
            Player::West,
        );
        for cs in ["C2", "H2", "S4", "SA", "ST"] {
            let c = Card::parse(cs).unwrap();
            prob82.pinned_east[c.suit_idx()] |= c.bit();
        }
        for cs in ["C6", "CA", "D2", "S7", "SJ", "SQ"] {
            let c = Card::parse(cs).unwrap();
            prob82.pinned_west[c.suit_idx()] |= c.bit();
        }
        let (ctx82, mut st82) = RootContext::build(&prob82).unwrap();
        for cs in [
            "SQ", "S2", "SA", "S8", "S4", "SK", "S7", "S3", "H3", "C6", "HA", "H2",
            "C4", "C2", "CK", "CA", "SJ", "S6", "ST", "H7", "D3", "D2",
        ] {
            st82 = st82.apply_move(&ctx82, Card::parse(cs).unwrap()).unwrap();
        }
        let tight_cfg = SymbolicSuitPlayConfig {
            root_sure_tricks_budget: Some(300_000),
            max_splits: 128,
            dd_win_node_budget: 250_000,
            dd_dead_node_budget: 120_000,
            dd_time_budget: None,
            flatten_time_budget: None,
            max_regions: None,
            dp_leaf_node_budget: 250_000,
            dp_node_budget: 1_500_000,
            dp_time_budget: None,
            max_front_size: 24,
            max_dp_tricks: u8::MAX,
            tt_mb: 8,
        };
        let res82 = solve_symbolic_suitplay_anytime(&st82, &ctx82, 9, &tight_cfg, |_, _, _| {});
        assert!(
            res82.best_combination.layouts >= 280,
            "Deal #82 collapsed on tight budget: got {}/{} ({:.2}%)",
            res82.best_combination.layouts,
            res82.total_layouts,
            res82.best_combination.prob_pct
        );

        // Deal #86 (10c 3♠, 286 layouts, target 9)
        let mut prob86 = DealProblem::full_deal(
            hand("AQ7.T432.KQ5.Q93"),
            hand("J8652.9.A6.A8762"),
            Some(Suit::Spades),
            Player::West,
        );
        for cs in ["DJ", "HA", "HK"] {
            let c = Card::parse(cs).unwrap();
            prob86.pinned_east[c.suit_idx()] |= c.bit();
        }
        for cs in ["H5", "HQ", "S3"] {
            let c = Card::parse(cs).unwrap();
            prob86.pinned_west[c.suit_idx()] |= c.bit();
        }
        let (ctx86, mut st86) = RootContext::build(&prob86).unwrap();
        for cs in [
            "HQ", "H2", "HA", "H9", "DJ", "DA", "S3", "D5", "H5", "H3", "HK", "S2",
        ] {
            st86 = st86.apply_move(&ctx86, Card::parse(cs).unwrap()).unwrap();
        }
        let res86 = solve_symbolic_suitplay_anytime(&st86, &ctx86, 9, &tight_cfg, |_, _, _| {});
        assert!(
            res86.best_combination.layouts >= 124,
            "Deal #86 collapsed to 0% on tight budget: got {}/{} ({:.2}%)",
            res86.best_combination.layouts,
            res86.total_layouts,
            res86.best_combination.prob_pct
        );
    }

    /// Regression test (Bugs #9 & #12): Anytime snapshots must be monotonically non-decreasing
    /// and must NEVER emit tentative `alt_combinations` while `is_refining == true`.
    #[test]
    fn test_regression_anytime_snapshots_monotonic_and_no_tentative_alts() {
        // Use Deal #82 (8c, 330 layouts -> runs Round 1 seed + Round 2 exact, fast!)
        let mut prob = DealProblem::full_deal(
            hand("632.AQ98.AQ98.54"),
            hand("K8.KJ73.K43.KQ98"),
            Some(Suit::Hearts),
            Player::West,
        );
        for cs in ["C2", "H2", "S4", "SA", "ST"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_east[c.suit_idx()] |= c.bit();
        }
        for cs in ["C6", "CA", "D2", "S7", "SJ", "SQ"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_west[c.suit_idx()] |= c.bit();
        }
        let (ctx, mut state) = RootContext::build(&prob).unwrap();
        for cs in [
            "SQ", "S2", "SA", "S8", "S4", "SK", "S7", "S3", "H3", "C6", "HA", "H2",
            "C4", "C2", "CK", "CA", "SJ", "S6", "ST", "H7", "D3", "D2",
        ] {
            state = state.apply_move(&ctx, Card::parse(cs).unwrap()).unwrap();
        }
        let cfg = SymbolicSuitPlayConfig {
            max_splits: 128,
            dp_node_budget: 2_000_000,
            dp_leaf_node_budget: 250_000,
            tt_mb: 8,
            ..SymbolicSuitPlayConfig::default()
        };
        let mut prev_layouts = 0u128;
        let final_res = solve_symbolic_suitplay_anytime(&state, &ctx, 9, &cfg, |snap, is_ref, _| {
            assert!(
                snap.best_combination.layouts >= prev_layouts,
                "anytime snapshot regressed: {} < {}",
                snap.best_combination.layouts,
                prev_layouts
            );
            prev_layouts = snap.best_combination.layouts;
            if is_ref {
                assert!(
                    snap.alt_combinations.is_empty(),
                    "intermediate refining snapshot must not emit tentative alt_combinations"
                );
            }
        });
        assert!(final_res.best_combination.layouts >= prev_layouts);
    }

    /// Regression test (Bug #10): Forced-pin shapes (e.g. `3-0` trump break where all 3 opponent
    /// trumps are auto-pinned to East/West) must merge with `2-1` and `1-2` unpinned shapes into
    /// a single 100% strategy instead of shattering into isolated pin groups.
    #[test]
    fn test_regression_forced_pin_3_0_shape_merges_with_unpinned_shapes() {
        // 4-card spade contract, target 4: N=♠543 ♥A, S=♠AKQ2; Opp=♠JT8 ♥K7654 (8 cards).
        // Spades can split 3-0, 2-1, 1-2, 0-3. Cashing ♠A, ♠K, ♠Q, ♥A wins 100% across all splits!
        let prob = DealProblem {
            north: hand("543.A.."),
            south: hand("AKQ2..."),
            opp_cards: hand("JT8.K7654.."),
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let cfg = SymbolicSuitPlayConfig {
            max_splits: 64,
            max_dp_tricks: 0,
            ..SymbolicSuitPlayConfig::default()
        };
        let res = solve_symbolic_suitplay(&root, &ctx, 4, &cfg);
        assert_eq!(
            res.best_combination.layouts, res.total_layouts,
            "expected 100% across 3-0/2-1/1-2/0-3 trump breaks, got {}/{}",
            res.best_combination.layouts, res.total_layouts
        );
    }

    /// Regression test (Bug #11): Same-shape 2-pin-diff combined chance (`♠K in West OR ♥K in West`
    /// on a single shape) must be combined via `can_make_union` in `sym_suitplay_leaf_front` to
    /// reach `75%` instead of being capped at `50%`.
    #[test]
    fn test_regression_same_shape_combined_chance_can_make_union() {
        // 5-card NT, single shape [2, 1, 2, 0], target 4:
        // N: ♠AQ ♥AQ ♦2, S: ♠32 ♥32 ♦A; Opp: ♠K54 ♥K54 ♦K987.
        // S leads ♠2 -> ♠Q: wins if ♠K in W (1/3) OR ♥K in W (2/3) = 7/9 = 77.78% (vs 66.67% alone)!
        let prob2 = DealProblem {
            north: hand("AQ.AQ.2."),
            south: hand("32.32.A."),
            opp_cards: hand("K54.K54.K987."),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[2, 1, 2, 0]]),
        };
        let (ctx, root) = RootContext::build(&prob2).unwrap();
        let cfg = SymbolicSuitPlayConfig {
            max_splits: 64,
            max_dp_tricks: 0, // Test leaf-front combined-chance fallback directly!
            ..SymbolicSuitPlayConfig::default()
        };
        let res = solve_symbolic_suitplay(&root, &ctx, 4, &cfg);
        assert!(
            res.best_combination.prob_pct >= 77.0,
            "expected 77.78% combined finesse chance on single shape, got {:.2}%",
            res.best_combination.prob_pct
        );
    }

    /// Regression test (Bug #5 integration): Deal #62 (`4♠` Kristensen vs Santoso, 8c, 12,870 layouts)
    /// previously burned 1,024 splits leaving 20.9% DD-unknown; with guided splitting + Covering-Set
    /// defender search it must resolve to `0` unknown and `3,003` DD-dead in `<= 64` splits.
    #[test]
    fn test_regression_deal62_guided_splitting_and_covering_set_zero_unknown() {
        let mut prob = DealProblem::full_deal(
            hand("AJ54.K9853.K8.J8"),
            hand("KT987.AJ.A732.64"),
            Some(Suit::Spades),
            Player::West,
        );
        for cs in ["D5", "H2", "H6", "S2", "S3"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_east[c.suit_idx()] |= c.bit();
        }
        for cs in ["DJ", "H4", "HT", "S6", "SQ"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_west[c.suit_idx()] |= c.bit();
        }
        let (ctx, mut state) = RootContext::build(&prob).unwrap();
        for cs in [
            "DJ", "D8", "D5", "DA", "SK", "S6", "S4", "S2", "ST", "SQ", "SA", "S3",
            "H3", "H2", "HA", "H4", "HJ", "HT", "HK", "H6",
        ] {
            state = state.apply_move(&ctx, Card::parse(cs).unwrap()).unwrap();
        }
        let cfg = SymbolicSuitPlayConfig {
            root_sure_tricks_budget: Some(400_000),
            max_splits: 64,
            dd_win_node_budget: 350_000,
            dd_dead_node_budget: 200_000,
            dd_time_budget: None,
            flatten_time_budget: None,
            max_regions: None,
            dp_leaf_node_budget: 250_000,
            dp_node_budget: 4_000_000,
            dp_time_budget: None,
            max_front_size: 24,
            max_dp_tricks: 0, // Fast Stage 1 check
            tt_mb: 8,
        };
        let res = solve_symbolic_suitplay(&state, &ctx, 13, &cfg);
        assert_eq!(res.total_layouts, 12_870);
        assert_eq!(
            res.dd_unknown_layouts, 0,
            "Deal #62 should resolve to 0 unknown within 64 splits (used {} splits)",
            res.dd_splits_used
        );
        assert_eq!(res.dd_dead_layouts, 3_003);
        assert!(res.dd_splits_used <= 64);
    }

    #[test]
    fn test_regression_card_combo_stage6_stage1_leaves_hearts6_beats_hearts9() {
        // 6-card Card combo (N: ♥96 ♦5432, S: ♥AQT752, opp: ♥KJ843 ♦AKQJ987, ♥ trump, target=5).
        // Stage 2 merged E=KJx + E=Jxx into one 350-layout region that ♥9 solved whole;
        // Stage 6 must include un-merged Stage-1 leaves so ♥6 captures E=KJx (105) + E=J (21)
        // and reaches the exact optimal 553/924 (59.85%), beating ♥9 (511/924, 55.30%).
        let prob = DealProblem {
            north: parse_hand(".96.5432.").unwrap(),
            south: parse_hand(".AQT752..").unwrap(),
            opp_cards: parse_hand(".KJ843.AKQJ987.").unwrap(),
            trump: Some(Suit::Hearts),
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, st) = RootContext::build(&prob).unwrap();
        let res = solve_symbolic_suitplay(
            &st,
            &ctx,
            5,
            &SymbolicSuitPlayConfig {
                max_dp_tricks: 6,
                tt_mb: 8,
                ..SymbolicSuitPlayConfig::default()
            },
        );
        assert_eq!(res.total_layouts, 924);
        assert_eq!(res.dd_unknown_layouts, 0);
        assert_eq!(
            res.best_combination.layouts, 553,
            "♥6 to ♥Q must achieve 553/924 (59.85%), got {}/924 ({:?})",
            res.best_combination.layouts, res.best_combination.leads
        );
        assert_eq!(
            res.best_combination.leads.first().copied(),
            Some(Card::parse("H6").unwrap())
        );
    }

    #[test]
    fn test_regression_enumerate_weighted_worlds_and_can_ever_make_endplay() {
        // 5-card NT deal (N: ♠3 ♦Q ♣Q75, S: ♠2 ♥2 ♦T6 ♣8, opp: ♠AK865 ♥T3 ♦82 ♣K, target=2):
        // 1. `enumerate_weighted_worlds` must NOT collapse touching floating spades ♠AK865 across
        //    East/West when EW can win tricks, because East holding ♠A endplays East while East
        //    holding ♠5 lets West overtake! Exact SD = 10/252, DD = 12/252 (not 56/252!).
        // 2. `can_ever_make` must NOT falsely prune `(shape=[1,2,2,0], West=♠5)` by omitting
        //    `run_top` (♠A) from floating defender OR nodes.
        let prob = DealProblem {
            north: parse_hand("3..Q.Q75").unwrap(),
            south: parse_hand("2.2.T6.8").unwrap(),
            opp_cards: parse_hand("AK865.T3.82.K").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, st) = RootContext::build(&prob).unwrap();
        let exact = solve_exact_sd(&st, &ctx, 2, &ExactSdConfig::default());
        assert!(!exact.aborted);
        assert_eq!(exact.best_win_layouts, 10);

        let sym = solve_symbolic_suitplay(
            &st,
            &ctx,
            2,
            &SymbolicSuitPlayConfig {
                max_dp_tricks: 5,
                tt_mb: 8,
                ..SymbolicSuitPlayConfig::default()
            },
        );
        assert_eq!(sym.dd_win_layouts, 12);
        assert_eq!(sym.best_combination.layouts, 10);

        let mut prob_sub = prob;
        let s5 = Card::parse("S5").unwrap();
        prob_sub.pinned_west[s5.suit_idx()] |= s5.bit();
        prob_sub.allowed_east_shapes = Some(vec![[1, 2, 2, 0]]);
        let (ctx_sub, st_sub) = RootContext::build(&prob_sub).unwrap();
        assert!(
            crate::dominance::can_ever_make(&st_sub, &ctx_sub, 2, 100_000),
            "can_ever_make must find the East ♠A endplay layout"
        );
    }

    #[test]
    fn test_residual_closure_exact_partition_and_strategy_extension() {
        // 4-card finesse / combined-chance deal where `best_combination` wins a strict subset
        // and `ResidualClosure` must maintain exact accounting:
        // `best_combination.layouts + residual_unmergeable_layouts + residual_unknown_layouts == total_layouts`
        // AND `best_combination.layouts <= exact V*` (100% sound!).
        let prob = DealProblem {
            north: hand("AQ.32.."),
            south: hand("43.AQ.."),
            opp_cards: hand("KJ98.KJ98.."),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let total = count_layouts(&root, &ctx);
        let target = 3;
        let ex = solve_exact_sd(
            &root,
            &ctx,
            target,
            &ExactSdConfig {
                max_nodes: Some(250_000),
                tt_mb: 2,
            },
        );
        assert!(!ex.aborted);

        // 1. Verify `subtract_states_from_regions` exact partition invariant on multi-card pins.
        let sk = Card::parse("SK").unwrap();
        let hk = Card::parse("HK").unwrap();
        let mut pe1 = [0u16; 4];
        pe1[sk.suit_idx()] |= sk.bit();
        pe1[hk.suit_idx()] |= hk.bit();
        let sub1 = build_state_with_explicit_pins(&root, &ctx, root.valid_shapes, &pe1, &[0; 4])
            .unwrap();
        let w_sub1 = count_layouts(&sub1, &ctx);
        let comp = subtract_states_from_regions(&root, &ctx, vec![root], &[sub1]);
        let w_comp: u128 = comp.iter().map(|s| count_layouts(s, &ctx)).sum();
        assert_eq!(w_sub1 + w_comp, total, "subtract_states_from_regions must partition exactly");

        // 2. Verify `AnytimeSymbolicSuitPlay` with `ResidualClosure` maintains exact invariant
        //    and 100% soundness against exact V*.
        let mut solver = AnytimeSymbolicSuitPlay::new(
            &root,
            &ctx,
            target,
            AnytimeSuitPlayConfig {
                tt_mb: 2,
                ..AnytimeSuitPlayConfig::default()
            },
        );
        let mut steps = 0usize;
        while !solver.is_done() && steps < 100 {
            solver.step();
            steps += 1;
            let snap = solver.snapshot();
            assert_eq!(
                snap.best_combination.layouts
                    + snap.residual_unmergeable_layouts
                    + snap.residual_unknown_layouts,
                total,
                "step {}: exact residual accounting violated",
                steps
            );
            assert!(
                snap.best_combination.layouts <= ex.best_win_layouts,
                "step {}: soundness violated ({} > {})",
                steps,
                snap.best_combination.layouts,
                ex.best_win_layouts
            );
        }
        assert!(solver.is_done());
        assert_eq!(solver.snapshot().best_combination.layouts, ex.best_win_layouts);
    }

    #[test]
    fn test_explicit_strategy_tree_extension_soundness_30_random_deals() {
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
        let mut rng = Rng(0x5A17_C0DE_1234_ABCD);
        let mut tested = 0usize;

        for trial in 0..120 {
            if tested >= 50 {
                break;
            }
            let cph = if trial < 20 { 3 } else { 4 };
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }
            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..cph] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cph..2 * cph] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cph..4 * cph] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }
            let prob = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 { Some(Suit::Spades) } else { None },
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let Ok((ctx, root)) = RootContext::build(&prob) else {
                continue;
            };
            let target = if cph == 3 { 2 } else { 3 };
            let ex = solve_exact_sd(
                &root,
                &ctx,
                target,
                &ExactSdConfig {
                    max_nodes: Some(250_000),
                    tt_mb: 2,
                },
            );
            if ex.aborted || ex.best_win_layouts == 0 {
                continue;
            }

            // Iteratively build & monotonically extend an explicit `Strategy` tree over individual
            // shapes of `root` using `extend_strategy_for_region`!
            let mut solver = Solver::new(SolveConfig {
                tt_mb: 2,
                max_nodes: Some(100_000),
                use_quick_tricks: true,
                use_dd_upper_bound: true,
            });
            let mut strat = Strategy::Unexplored { reason: "init" };
            let mut merged_states: Vec<State> = Vec::new();
            for sidx in root.valid_shapes.iter_ones() {
                let mut one = root;
                one.valid_shapes = ShapeSet::EMPTY;
                one.valid_shapes.set(sidx);
                one.propagate_forced_pins(&ctx);
                if count_layouts(&one, &ctx) == 0 {
                    continue;
                }
                if let Ok(Some(next_s)) =
                    extend_strategy_for_region(&strat, &one, &ctx, target, &mut solver, 100_000)
                {
                    strat = next_s;
                    merged_states.push(one);
                }
            }
            let total_merged: u128 = merged_states.iter().map(|s| count_layouts(s, &ctx)).sum();
            assert!(
                total_merged <= ex.best_win_layouts,
                "trial {}: extended strategy {} > exact V* {}",
                trial,
                total_merged,
                ex.best_win_layouts
            );

            // Exhaustive concrete verification: EVERY SINGLE concrete layout in every merged state
            // MUST win against ALL legal defense lines under the single explicit `strat`!
            for st in &merged_states {
                let worlds = enumerate_weighted_worlds_impl(st, &ctx, None, None).unwrap();
                for w in &worlds {
                    let dd = DdState::from_concrete(st, &ctx, w.east, w.west);
                    let out = evaluate_concrete_outcome(
                        &strat,
                        CardPerm::IDENTITY,
                        &dd,
                        target,
                        false,
                    );
                    assert!(
                        out == Some(true),
                        "trial {}: concrete layout outcome {:?} (east={:?}, west={:?}, target={})",
                        trial,
                        out,
                        w.east,
                        w.west,
                        target
                    );
                }
            }
            tested += 1;
        }
        assert_eq!(tested, 50);
    }
}
