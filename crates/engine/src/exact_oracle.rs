//! Exact small-deal single-dummy Pareto oracle (`solve_exact_sd`), equivalence-collapsed
//! weighted world enumeration, and zero-fusion concrete strategy verification.

use crate::dd::{DdSolver, DdState};
use crate::dominance::{pick_split_card, pin_card_to_east, pin_card_to_west};
use crate::hash::FastHashMap;
use crate::state::{RootContext, State};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::types::{top_rank, Card, Player, Suit, SuitMask};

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
pub(crate) struct CardPerm([u8; 52]);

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
    pub(crate) fn next_after_defense_perm(&self, card: Card, perm: CardPerm) -> (&Strategy, CardPerm) {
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
    memo: FastHashMap<ParetoMemoKey, Vec<WorldBitSet>>,
}

impl<'a> ParetoCtx<'a> {
    fn new(dd_solver: &'a mut DdSolver, max_nodes: Option<u64>) -> Self {
        Self {
            dd_solver,
            nodes: 0,
            max_nodes,
            aborted: false,
            memo: FastHashMap::default(),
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

#[inline]
pub(crate) fn trick_winning_entry(lead: Player, cards: &[Card; 4], trump: Option<Suit>) -> (Player, Card) {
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

