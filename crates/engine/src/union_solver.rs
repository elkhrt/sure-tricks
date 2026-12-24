//! Exact zero-fusion multi-state union solver (`can_make_union`), native conditional-union
//! delegation, cross-call `UnionCache`, and unified decomposable public-strategy verification.

use crate::hash::{FastHashMap, FastHashSet};
use crate::solver::Solver;
use crate::state::{RootContext, State};
use crate::types::{top_rank, Card, Player, ShapeSet, Suit, SuitMask};

pub(crate) type UnionKeyPart = ([u64; 4], ShapeSet);

#[derive(Clone)]
pub(crate) enum UnionKeyParts<'a> {
    Borrowed(&'a [UnionKeyPart]),
    Owned(Box<[UnionKeyPart]>),
}

impl<'a> UnionKeyParts<'a> {
    #[inline]
    fn as_slice(&self) -> &[UnionKeyPart] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(b) => b,
        }
    }

    #[inline]
    pub(crate) fn into_owned(self) -> UnionKeyParts<'static> {
        match self {
            Self::Borrowed(s) => UnionKeyParts::Owned(s.into()),
            Self::Owned(b) => UnionKeyParts::Owned(b),
        }
    }
}

/// Order-isomorphism-invariant key for exact memoization inside `can_make_union_inner` at trick
/// starts (`trick_len == 0`). Uses `encode_rel_owners` (compressing out already-played ranks) so
/// rank-equivalent transpositions share the same `UnionCache` entry with 100% soundness.
/// Probes borrow a stack slice with a precomputed 64-bit hash (zero heap allocation on cache hits
/// and aborted searches) and allocate a tight `Box<[UnionKeyPart]>` only when storing.
#[derive(Clone)]
pub(crate) struct UnionMemoKey<'a> {
    hash: u64,
    lead: Player,
    played_e: [u8; 4],
    live_len: [u8; 4],
    need_rem: u8,
    parts: UnionKeyParts<'a>,
}

impl<'a> UnionMemoKey<'a> {
    #[inline]
    pub(crate) fn new_borrowed(
        lead: Player,
        played_e: [u8; 4],
        live_len: [u8; 4],
        need_rem: u8,
        parts: &'a [UnionKeyPart],
    ) -> Self {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        #[inline(always)]
        fn mix(h: u64, w: u64) -> u64 {
            (h.rotate_left(5) ^ w).wrapping_mul(K)
        }
        let hdr = (u32::from_le_bytes(played_e) as u64)
            | ((u32::from_le_bytes(live_len) as u64) << 32);
        let meta = (lead as u64) | ((need_rem as u64) << 8) | ((parts.len() as u64) << 16);
        let mut h = mix(mix(0, hdr), meta);
        for &(ref ro, ref sh) in parts {
            for &w in ro {
                h = mix(h, w);
            }
            for &w in &sh.0 {
                h = mix(h, w);
            }
        }
        // Final avalanche so precomputed hash distributes evenly across power-of-two buckets.
        h ^= h >> 33;
        Self {
            hash: h,
            lead,
            played_e,
            live_len,
            need_rem,
            parts: UnionKeyParts::Borrowed(parts),
        }
    }

    #[inline]
    pub(crate) fn into_owned(self) -> UnionMemoKey<'static> {
        UnionMemoKey {
            hash: self.hash,
            lead: self.lead,
            played_e: self.played_e,
            live_len: self.live_len,
            need_rem: self.need_rem,
            parts: self.parts.into_owned(),
        }
    }
}

impl PartialEq for UnionMemoKey<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
            && self.need_rem == other.need_rem
            && self.lead == other.lead
            && self.played_e == other.played_e
            && self.live_len == other.live_len
            && self.parts.as_slice() == other.parts.as_slice()
    }
}

impl Eq for UnionMemoKey<'_> {}

impl std::hash::Hash for UnionMemoKey<'_> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

#[cfg(target_arch = "wasm32")]
const UNION_MEMO_MAX: usize = 262_144;
#[cfg(not(target_arch = "wasm32"))]
const UNION_MEMO_MAX: usize = 1_048_576;
#[cfg(target_arch = "wasm32")]
const UNION_CACHE_CAP: usize = 32_768;
#[cfg(not(target_arch = "wasm32"))]
const UNION_CACHE_CAP: usize = 65_536;

/// Scales per-call memoization capacity smoothly with `node_budget` instead of freezing at a fixed
/// low ceiling during deep anytime escalations, while bounding peak memory on `wasm32`.
#[inline]
fn union_memo_limit(node_budget: u64) -> usize {
    ((node_budget / 4).min(UNION_MEMO_MAX as u64) as usize).max(65_536)
}

/// Persistent cross-call exact transposition table for multi-state unions (`can_make_union_inner`).
/// Stores `(is_winnable, winning_declarer_card)` keyed by `UnionMemoKey` for the active `RootContext`.
#[derive(Default)]
pub(crate) struct UnionCache {
    ctx_sig: u64,
    map: FastHashMap<UnionMemoKey<'static>, (bool, Option<(u8, u8)>)>,
}

impl UnionCache {
    pub(crate) fn clear(&mut self) {
        self.map.clear();
    }

    pub(crate) fn ensure_ctx(&mut self, ctx: &RootContext) {
        let mut h = (ctx.cards_per_hand as u64)
            ^ ((ctx.trump.map_or(4, |t| t.index()) as u64) << 8)
            ^ (u32::from_le_bytes(ctx.opp_counts) as u64) << 16
            ^ ((ctx.shapes.len() as u64) << 48);
        for &sh in &ctx.shapes {
            h = (h.rotate_left(5) ^ (u32::from_le_bytes(sh) as u64))
                .wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        if h == 0 {
            h = 1;
        }
        if self.ctx_sig != h {
            self.ctx_sig = h;
            self.map.clear();
        }
    }

    #[inline]
    pub(crate) fn probe<'a>(&self, key: &UnionMemoKey<'a>) -> Option<(bool, Option<(u8, u8)>)> {
        let map: &FastHashMap<UnionMemoKey<'a>, (bool, Option<(u8, u8)>)> = &self.map;
        map.get(key).copied()
    }

    #[inline]
    pub(crate) fn store(
        &mut self,
        key: UnionMemoKey<'static>,
        val: bool,
        best_rel: Option<(u8, u8)>,
    ) {
        if self.map.len() >= UNION_CACHE_CAP && !self.map.contains_key(&key) {
            self.map.clear();
        }
        self.map.insert(key, (val, best_rel));
    }
}

#[inline]
fn pins_subset_of(a: &State, b: &State) -> bool {
    !a.has_cond()
        && !b.has_cond()
        && (0..4).all(|s| {
            (a.pinned_e[s] & !b.pinned_e[s]) == 0 && (a.pinned_w[s] & !b.pinned_w[s]) == 0
        })
}

/// Exact union-state compression preserving `⋃_i Layouts(states[i])`:
/// 1. Merge states with identical `(pinned_e, pinned_w, floating)` by OR-ing `valid_shapes`.
/// 2. Pin-subsumption: if `A`'s pins are a subset of `B`'s pins (`A` strictly more general),
///    remove `A.valid_shapes` from `B.valid_shapes` (dropping `B` if empty), often reducing
///    overlapping unions to 1 state or shape-disjoint native conditional unions!
/// 3. Complementary-pin collapse: if `A` and `B` differ only by one card `c` pinned to East in
///    one and West in the other, and one's `valid_shapes` is a subset of the other's, unpin `c`
///    on their common shapes (collapsing `[♥J(E), ♥J(W)]` to 1 unpinned state or a native cond union).
#[inline]
pub(crate) fn compress_union_states(states: &mut Vec<State>) {
    compress_union_states_from(states, 0);
}

fn compress_union_states_from(states: &mut Vec<State>, start: usize) {
    if states.len().saturating_sub(start) <= 1 {
        return;
    }
    loop {
        let mut changed = false;
        // 1. Merge identical pin-sets.
        let mut i = start;
        while i < states.len() {
            let mut j = i + 1;
            while j < states.len() {
                if !states[i].has_cond()
                    && !states[j].has_cond()
                    && states[i].pinned_e == states[j].pinned_e
                    && states[i].pinned_w == states[j].pinned_w
                    && states[i].floating == states[j].floating
                {
                    states[i].valid_shapes = states[i].valid_shapes.or(states[j].valid_shapes);
                    states.swap_remove(j);
                    changed = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
        // 2. Pin-subsumption: clear shapes in `B` already covered by more general `A`.
        let mut i = start;
        while i < states.len() {
            let mut j = start;
            while j < states.len() {
                if i == j {
                    j += 1;
                    continue;
                }
                if pins_subset_of(&states[i], &states[j]) {
                    let next_sh = states[j].valid_shapes.and_not(states[i].valid_shapes);
                    if next_sh != states[j].valid_shapes {
                        changed = true;
                        if next_sh.is_empty() {
                            states.swap_remove(j);
                            if i == states.len() {
                                i = j;
                            }
                            continue;
                        } else {
                            states[j].valid_shapes = next_sh;
                        }
                    }
                }
                j += 1;
            }
            i += 1;
        }
        // 3. Complementary-pin resolution & Boolean absorption:
        //    - `(P ∧ x∈E) ∪ (P ∧ x∈W) = P` on common shapes
        //    - `(P ∧ x∈E) ∪ (P ∧ Q ∧ x∈W) = (P ∧ x∈E) ∪ (P ∧ Q)` on common shapes
        //    Applied whenever `states.len()` stays the same or shrinks!
        let mut i = start;
        'comp: while i < states.len() {
            if states[i].has_cond() {
                i += 1;
                continue;
            }
            let mut j = start;
            while j < states.len() {
                if i == j || states[j].has_cond() {
                    j += 1;
                    continue;
                }
                let common = states[i].valid_shapes.and(states[j].valid_shapes);
                if common.is_empty() {
                    j += 1;
                    continue;
                }
                // Check: identical remaining opponent cards, and `states[i]` has all pins inside
                // `states[j]` except for a single card `bit` in suit `cs` pinned to the opposite
                // defender in `states[j]`.
                let mut flip: Option<(usize, u16)> = None;
                let mut j_has_extra = false;
                let mut ok = true;
                for s in 0..4 {
                    let opp_i = states[i].pinned_e[s] | states[i].pinned_w[s] | states[i].floating[s];
                    let opp_j = states[j].pinned_e[s] | states[j].pinned_w[s] | states[j].floating[s];
                    if opp_i != opp_j {
                        ok = false;
                        break;
                    }
                    let only_ie = states[i].pinned_e[s] & !states[j].pinned_e[s];
                    let only_iw = states[i].pinned_w[s] & !states[j].pinned_w[s];
                    let ie_cnt = only_ie.count_ones();
                    let iw_cnt = only_iw.count_ones();
                    if ie_cnt + iw_cnt > 1 {
                        ok = false;
                        break;
                    }
                    if ie_cnt == 1 {
                        if flip.is_some() || (states[j].pinned_w[s] & only_ie) == 0 {
                            ok = false;
                            break;
                        }
                        flip = Some((s, only_ie));
                    } else if iw_cnt == 1 {
                        if flip.is_some() || (states[j].pinned_e[s] & only_iw) == 0 {
                            ok = false;
                            break;
                        }
                        flip = Some((s, only_iw));
                    }
                    let extra_je = states[j].pinned_e[s] & !(states[i].pinned_e[s] | only_iw);
                    let extra_jw = states[j].pinned_w[s] & !(states[i].pinned_w[s] | only_ie);
                    if (extra_je | extra_jw) != 0 {
                        j_has_extra = true;
                    }
                }
                if ok {
                    if let Some((cs, bit)) = flip {
                        if !j_has_extra && i > j {
                            j += 1;
                            continue;
                        }
                        let mut unp_pe = states[j].pinned_e;
                        let mut unp_pw = states[j].pinned_w;
                        let mut unp_fl = states[j].floating;
                        unp_pe[cs] &= !bit;
                        unp_pw[cs] &= !bit;
                        unp_fl[cs] |= bit;
                        let existing_unp = states[start..]
                            .iter()
                            .enumerate()
                            .position(|(off, st)| {
                                let k = start + off;
                                k != i
                                    && k != j
                                    && !st.has_cond()
                                    && st.pinned_e == unp_pe
                                    && st.pinned_w == unp_pw
                                    && st.floating == unp_fl
                            })
                            .map(|off| start + off);
                        let rem_j = states[j].valid_shapes.and_not(common);
                        if j_has_extra {
                            // Boolean absorption: drop `bit` from `states[j]` on `common`, keeping `states[i]`.
                            if rem_j.is_empty() {
                                states[j].pinned_e = unp_pe;
                                states[j].pinned_w = unp_pw;
                                states[j].floating = unp_fl;
                                changed = true;
                                break 'comp;
                            } else if let Some(uk) = existing_unp {
                                states[uk].valid_shapes = states[uk].valid_shapes.or(common);
                                states[j].valid_shapes = rem_j;
                                changed = true;
                                break 'comp;
                            }
                        } else {
                            // Complementary resolution: `(P ∧ x∈E) ⊔ (P ∧ x∈W) = P` on `common`.
                            let rem_i = states[i].valid_shapes.and_not(common);
                            if rem_i.is_empty() || rem_j.is_empty() {
                                let mut unpinned = states[i];
                                unpinned.pinned_e = unp_pe;
                                unpinned.pinned_w = unp_pw;
                                unpinned.floating = unp_fl;
                                unpinned.valid_shapes = common;
                                if rem_i.is_empty() && rem_j.is_empty() {
                                    states[i] = unpinned;
                                    states.swap_remove(j);
                                } else if rem_i.is_empty() {
                                    states[i] = unpinned;
                                    states[j].valid_shapes = rem_j;
                                } else {
                                    states[i].valid_shapes = rem_i;
                                    states[j] = unpinned;
                                }
                                changed = true;
                                break 'comp;
                            } else if let Some(uk) = existing_unp {
                                states[uk].valid_shapes = states[uk].valid_shapes.or(common);
                                states[i].valid_shapes = rem_i;
                                states[j].valid_shapes = rem_j;
                                changed = true;
                                break 'comp;
                            }
                        }
                    }
                }
                j += 1;
            }
            i += 1;
        }
        if !changed || states.len().saturating_sub(start) <= 1 {
            break;
        }
    }
}

/// Emit defender legal moves in suit `s` for `st` when `diff_mask` contains cards whose
/// pin-status differs across `states`:
/// - Every legal card in `diff_mask` is emitted individually.
/// - Cards NOT in `diff_mask` have identical `(pinned_e, pinned_w, floating)` across all `states`,
///   so `diff_mask` acts as a barrier and unbroken touching runs still collapse soundly.
fn push_refined_def_moves_suit<S: crate::state::CardSink>(
    st: &State,
    ctx: &RootContext,
    s: usize,
    diff_mask: SuitMask,
    seen: &mut u64,
    out: &mut S,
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
            out.push_card(c);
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
                         out: &mut S| {
            if let Some(rl) = *run_low {
                let c1 = Card::new(suit, rl);
                if (*seen & (1u64 << c1.0)) == 0 {
                    *seen |= 1u64 << c1.0;
                    out.push_card(c1);
                }
                if is_floating && st.trick_len < 2 && *run_len >= 2 {
                    let below_top = (1u16 << run_top) - 1;
                    let can_win = match led_suit {
                        None => {
                            // Match `State::push_equiv_bucket`: if 2nd-hand declarer must follow
                            // strictly above `run_top` (or 4th-hand holds a singleton strictly
                            // above `run_top`), `c2` can neither win nor change any declarer key.
                            let i2 = st.lead.next().ns_index();
                            let ns2 = st.ns_cards[i2][s];
                            let ns4 = st.ns_cards[1 - i2][s];
                            let ns2_beats = ns2 != 0 && (ns2 & below_top) == 0;
                            let ns4_sing_beats =
                                ns4 != 0 && (ns4 & (ns4 - 1)) == 0 && (ns4 & below_top) == 0;
                            !(ns2_beats || ns4_sing_beats)
                        }
                        Some(ls) if ls.index() == s => {
                            trick_top_same_suit.is_none_or(|t| run_top > t) && {
                                let ns3 = if st.trick_len == 1 {
                                    st.ns_cards[st.lead.partner().ns_index()][s]
                                } else {
                                    0
                                };
                                ns3 == 0 || (ns3 & below_top) != 0
                            }
                        }
                        Some(_) => ctx.trump == Some(suit),
                    };
                    if can_win {
                        if let Some(r2) = *run_second_low {
                            let c2 = Card::new(suit, r2);
                            if (*seen & (1u64 << c2.0)) == 0 {
                                *seen |= 1u64 << c2.0;
                                out.push_card(c2);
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
/// If `states` has exactly 2 plain states at the same public history (whether shape-disjoint or
/// shape-overlapping, e.g. `[♥J(E), ♥J(W)]`, `[♣Q(W), ♦K(E)]`, or `[∅, ♣QJ(W)]`), returns the
/// exact equivalent native 2-branch `State` so `Solver::can_make` solves `S_1 ∪ S_2` with full
/// winning-ranks `PartitionTT` and defender equivalence collapsing!
pub(crate) fn try_build_native_cond_union(states: &[State], ctx: &RootContext) -> Option<State> {
    if states.len() != 2 {
        return None;
    }
    State::with_two_branch_union(&states[0], &states[1], ctx)
}

pub fn can_make_union(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
) -> Option<bool> {
    let hint_tx = solver.begin_hint_tx();
    let res = can_make_union_tx(states, ctx, target, solver, node_budget);
    solver.finish_hint_tx(hint_tx, res == Some(true));
    res
}

fn can_make_union_tx(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
) -> Option<bool> {
    let mut initial = states.to_vec();
    compress_union_states(&mut initial);
    if let Some(cond_st) = try_build_native_cond_union(&initial, ctx) {
        if initial
            .iter()
            .any(|st| solver.probe_tt_proven_loss_with_ro(st, None, target))
        {
            return Some(false);
        }
        // On non-trivial 2-state conditional unions (`[A, B]` or `[base, pin]`):
        // - Two-sided `[A, B]` (`alt_* != 0`): try warm `can_make_following_hints` first.
        // - Pre-solve the more-constrained (`min floating`) branch alone in a rollback-safe
        //   hint transaction: immediately proves `Some(false)` if that branch is unwinnable, or
        //   synthesizes its required tempo/finesse line (e.g. `W:♦K` alongside an unpinned `3-3`
        //   break) and verifies `&cond_st` via `can_make_following_hints` in milliseconds.
        // Single-branch hints roll back cleanly whenever they fail to certify `cond_st`.
        let mut rem_b = node_budget;
        let is_two_sided =
            cond_st.has_cond() && (cond_st.alt_e != [0; 4] || cond_st.alt_w != [0; 4]);
        let has_hints = !solver.hint_tt_is_empty();
        if cond_st.has_cond()
            && has_hints
            && solver.use_quick_tricks()
            && node_budget >= 40_000
            && initial.len() == 2
            && initial[0]
                .valid_shapes
                .count_ones()
                .max(initial[1].valid_shapes.count_ones())
                >= 8
        {
            // Fast decomposable `O(|A| + |B|)` check when merging a candidate pin `B` onto an
            // already-hinted multi-shape core `A` (`>= 8` shapes): verifies and locks `A`'s exact
            // public-key domain via strict hints and solves only `B`'s unlocked disjoint
            // continuations as a pure 1-branch `State`.
            let hull = initial[0].valid_shapes.or(initial[1].valid_shapes);
            let s_cap = (node_budget / 16).clamp(2_048, 32_768).min(rem_b);
            let (ok0, n0) = can_make_union_strict_hints_with_hull(
                std::slice::from_ref(&initial[0]),
                hull,
                ctx,
                target,
                solver,
                s_cap,
            );
            rem_b = rem_b.saturating_sub(n0);
            let (ok1, n1) = can_make_union_strict_hints_with_hull(
                std::slice::from_ref(&initial[1]),
                hull,
                ctx,
                target,
                solver,
                s_cap.min(rem_b),
            );
            rem_b = rem_b.saturating_sub(n1);
            if ok0 && ok1 {
                return Some(true);
            }
            if ok0 ^ ok1 {
                let warm_idx = usize::from(ok1);
                if initial[warm_idx].valid_shapes.count_ones() >= 8 {
                    let ext_cap = (node_budget / 5).min(rem_b);
                    if ext_cap >= 12_000 {
                        match extend_strict_hints_mrv_order(
                            &initial,
                            hull,
                            &[warm_idx],
                            ctx,
                            target,
                            solver,
                            ext_cap,
                        ) {
                            Ok(_) => return Some(true),
                            Err((_, e_nodes)) => rem_b = rem_b.saturating_sub(e_nodes),
                        }
                    }
                }
            }
        }
        if cond_st.has_cond() && node_budget >= 80_000 && initial.len() == 2 {
            if is_two_sided && has_hints {
                let h_cap = (node_budget / 8).max(20_000).min(rem_b);
                let prev_ce = solver.set_commit_multi_follow_hints();
                solver.reset_search_limits(Some(h_cap));
                let h_ok = solver.can_make_following_hints(&cond_st, ctx, target);
                solver.restore_commit_follow_hints(prev_ce);
                if h_ok {
                    return Some(true);
                }
                rem_b = rem_b.saturating_sub(solver.nodes());
                if !solver.aborted() && !solver.last_hint_restricted() {
                    return Some(false);
                }
            }
            let fl0: u32 = initial[0].floating.iter().map(|m| m.count_ones()).sum();
            let fl1: u32 = initial[1].floating.iter().map(|m| m.count_ones()).sum();
            let has_unpinned = initial
                .iter()
                .any(|st| st.pinned_e == [0; 4] && st.pinned_w == [0; 4]);
            let run_mrv = is_two_sided || !has_hints || (has_unpinned && fl0 != fl1);
            let pre_idx = if run_mrv {
                initial
                    .iter()
                    .enumerate()
                    .min_by_key(|&(_, st)| {
                        let fl: u32 = st.floating.iter().map(|m| m.count_ones()).sum();
                        (fl, st.valid_shapes.iter_ones().count())
                    })
                    .map(|(i, _)| i)
            } else {
                None
            };
            let mrv_cap = (node_budget / 5).min(rem_b);
            if let Some(pre_idx) = pre_idx.filter(|_| mrv_cap >= 10_000) {
                let pre_tx = solver.begin_hint_tx();
                solver.reset_search_limits(Some(mrv_cap));
                let (mrv_ok, _) = solver.can_make(&initial[pre_idx], ctx, target);
                let mrv_ab = solver.aborted();
                let mrv_used = solver.nodes();
                rem_b = rem_b.saturating_sub(mrv_used);
                if !mrv_ab && !mrv_ok {
                    solver.finish_hint_tx(pre_tx, false);
                    return Some(false);
                }
                if !mrv_ab && mrv_ok {
                    // For two-sided multi-shape unions (`[A, B]` with `alt_* != 0`), compose with
                    // the pure 1-branch sibling `initial[1 - pre_idx]` first (filling only empty
                    // hint slots untouched by `pre_idx` at full 1-branch PartitionTT/quick-tricks
                    // speed): refutes incompatible siblings fast and hands a branching-factor-1
                    // two-branch strategy to `&cond_st`, rolling back cleanly on TT-cut collisions.
                    let sib_idx = 1 - pre_idx;
                    let ext_raw = if mrv_used <= node_budget / 16 {
                        node_budget / 2
                    } else {
                        node_budget / 3
                    };
                    let sib_cap = if is_two_sided
                        && initial[sib_idx].valid_shapes.count_ones() >= 2
                    {
                        (node_budget / 6).min(rem_b)
                    } else {
                        0
                    };
                    let mut sib_dead = false;
                    let mut sib_tx: Option<(usize, usize)> = None;
                    if sib_cap >= 8_000 {
                        let stx = solver.begin_hint_tx();
                        let prev_ce = solver.set_commit_multi_follow_hints();
                        solver.reset_search_limits(Some(sib_cap));
                        let sib_ok =
                            solver.can_make_following_hints(&initial[sib_idx], ctx, target);
                        solver.restore_commit_follow_hints(prev_ce);
                        rem_b = rem_b.saturating_sub(solver.nodes());
                        if sib_ok {
                            sib_tx = Some(stx);
                        } else {
                            solver.finish_hint_tx(stx, false);
                            if !solver.aborted() {
                                if !solver.last_hint_restricted() {
                                    solver.finish_hint_tx(pre_tx, false);
                                    return Some(false);
                                }
                                sib_dead = true;
                            }
                        }
                    }
                    if let Some(stx) = sib_tx {
                        let fast_cap = (ext_raw / 2).min(rem_b);
                        if fast_cap >= 8_000 {
                            let prev_ce = solver.set_commit_multi_follow_hints();
                            solver.reset_search_limits(Some(fast_cap));
                            let f_ok = solver.can_make_following_hints(&cond_st, ctx, target);
                            solver.restore_commit_follow_hints(prev_ce);
                            if f_ok {
                                solver.finish_hint_tx(stx, true);
                                solver.finish_hint_tx(pre_tx, true);
                                return Some(true);
                            }
                            rem_b = rem_b.saturating_sub(solver.nodes());
                            if !solver.aborted() && !solver.last_hint_restricted() {
                                solver.finish_hint_tx(stx, false);
                                solver.finish_hint_tx(pre_tx, false);
                                return Some(false);
                            }
                        }
                        // Roll back only sibling empty-slot fills if one collided with a TT-cut
                        // unhinted node of `pre_idx`, and retry `&cond_st` with pure `pre_tx`.
                        solver.finish_hint_tx(stx, false);
                    }
                    let ext_cap = ext_raw.min(rem_b);
                    if !sib_dead && ext_cap >= 8_000 {
                        let prev_ce = solver.set_commit_multi_follow_hints();
                        solver.reset_search_limits(Some(ext_cap));
                        let e_ok = solver.can_make_following_hints(&cond_st, ctx, target);
                        solver.restore_commit_follow_hints(prev_ce);
                        if e_ok {
                            solver.finish_hint_tx(pre_tx, true);
                            return Some(true);
                        }
                        rem_b = rem_b.saturating_sub(solver.nodes());
                        if !solver.aborted() && !solver.last_hint_restricted() {
                            solver.finish_hint_tx(pre_tx, false);
                            return Some(false);
                        }
                    }
                }
                solver.finish_hint_tx(pre_tx, false);
            }
        }
        if rem_b == 0 {
            return None;
        }
        solver.reset_search_limits(Some(rem_b));
        let (ok, _) = solver.can_make(&cond_st, ctx, target);
        if solver.aborted() {
            return None;
        }
        return Some(ok);
    }
    solver.ensure_union_ctx(ctx);
    let mut nodes = 0u64;
    // Fast O(k) strict-hint pre-check + hint-guided pre-pass (~2-15ms when `hint_tt` is already
    // warm for most of the union, e.g. merging a new pin family into a warm line!).
    if initial.len() >= 2 && node_budget >= 40_000 {
        let has_hints = !solver.hint_tt_is_empty();
        if has_hints {
            let mut hull = ShapeSet::EMPTY;
            for s in &initial {
                hull = hull.or(s.valid_shapes);
            }
            let (s_ok, s_nodes) = can_make_union_strict_hints_with_hull(
                &initial,
                hull,
                ctx,
                target,
                solver,
                (node_budget / 8).max(20_000),
            );
            nodes = nodes.saturating_add(s_nodes);
            if s_ok {
                return Some(true);
            }
            // Decomposable O(k) locked-domain extension for multi-state (`>= 3`) unions: fills any
            // fresh unlocked show-out slots one state at a time while freezing all public strategy
            // keys observed by prior states (exact zero-fusion, orders of magnitude faster than
            // walking 15-30 states simultaneously in `can_make_union_inner`).
            if initial.len() >= 3 && solver.use_quick_tricks() && nodes < node_budget {
                let ext_cap = (node_budget / 6).min(node_budget.saturating_sub(nodes));
                if ext_cap >= 16_000 {
                    match extend_strict_hints_mrv_order(
                        &initial,
                        hull,
                        &[],
                        ctx,
                        target,
                        solver,
                        ext_cap,
                    ) {
                        Ok(_) => return Some(true),
                        Err((_, e_nodes)) => nodes = nodes.saturating_add(e_nodes),
                    }
                }
            }
        }
        let root_tricks = initial.first().map_or(0, |s| s.tricks_played);
        let mut arena: Vec<State> = Vec::with_capacity(initial.len().saturating_mul(24));
        if has_hints && nodes < node_budget {
            let hint_cap = (node_budget / 4)
                .min(node_budget.saturating_sub(nodes))
                .max(1);
            let mut h_nodes = 0u64;
            let mut h_memo: FastHashMap<UnionMemoKey<'static>, bool> = FastHashMap::default();
            let mut h_pending: Vec<(u64, Card)> = Vec::new();
            let mut h_killers: [[Option<Card>; 2]; 52] = [[None; 2]; 52];
            arena.clear();
            arena.extend_from_slice(&initial);
            let end = arena.len();
            let h_tx = solver.begin_hint_tx();
            let prev_ce = solver.set_commit_multi_follow_hints();
            let h_res = can_make_union_inner(
                &mut arena,
                0,
                end,
                ctx,
                target,
                root_tricks,
                0,
                solver,
                hint_cap,
                &mut h_nodes,
                &mut h_memo,
                &mut h_pending,
                &mut h_killers,
                true,
            );
            solver.restore_commit_follow_hints(prev_ce);
            if h_res == Some(true) {
                solver.commit_unanimous_empty_hints(&mut h_pending);
                solver.finish_hint_tx(h_tx, true);
                return Some(true);
            }
            solver.finish_hint_tx(h_tx, false);
            nodes = nodes.saturating_add(h_nodes);
        }

        // Unhinted-first MRV (Most-Constrained-State) pre-solve: pick the state with the FEWEST
        // floating cards (preferring states that failed current `hint_tt`, and breaking ties by
        // most distinct pinned suits so cross-suit conjunction constraints like `A ∧ B` solve first).
        // Solving it alone via `Solver::can_make` (full PartitionTT + DdSolver) either:
        // 1. Proves `Some(false)` immediately (100%-sound necessary condition!), OR
        // 2. Populates `hint_tt` with the missing state's required strategy (e.g. an early entry-
        //    preserving or finesse move) so a fast `follow_hints_only` pass certifies the full
        //    multi-state union in milliseconds!
        if nodes < node_budget {
            let mut hint_fails = vec![true; initial.len()];
            if has_hints && initial.len() >= 3 {
                let mut hull = ShapeSet::EMPTY;
                for s in &initial {
                    hull = hull.or(s.valid_shapes);
                }
                let per_check = ((node_budget / 32) / (initial.len() as u64)).clamp(1_024, 8_192);
                for (si, st) in initial.iter().enumerate() {
                    let (ok_i, used_i) = can_make_union_strict_hints_with_hull(
                        std::slice::from_ref(st),
                        hull,
                        ctx,
                        target,
                        solver,
                        per_check,
                    );
                    nodes = nodes.saturating_add(used_i);
                    if ok_i {
                        hint_fails[si] = false;
                    }
                }
            }
            let mrv_idx = initial
                .iter()
                .enumerate()
                .min_by_key(|&(i, st)| {
                    let fl: u32 = st.floating.iter().map(|m| m.count_ones()).sum();
                    let pinned_suits: u32 = (0..4)
                        .filter(|&s| (st.pinned_e[s] | st.pinned_w[s]) != 0)
                        .count() as u32;
                    (
                        !hint_fails[i],
                        fl,
                        std::cmp::Reverse(pinned_suits),
                        st.valid_shapes.iter_ones().count(),
                    )
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            let mrv_cap = (node_budget / 4)
                .min(node_budget.saturating_sub(nodes))
                .max(1);
            let mrv_tx = solver.begin_hint_tx();
            solver.reset_search_limits(Some(mrv_cap));
            let (mrv_ok, _) = solver.can_make(&initial[mrv_idx], ctx, target);
            let mrv_ab = solver.aborted();
            nodes = nodes.saturating_add(solver.nodes());
            if !mrv_ab && !mrv_ok {
                solver.finish_hint_tx(mrv_tx, false);
                return Some(false);
            }
            if !mrv_ab && mrv_ok && nodes < node_budget {
                let mut cegar_conflict: Option<usize> = None;
                let mut hull = ShapeSet::EMPTY;
                if initial.len() >= 3 && solver.use_quick_tricks() {
                    for s in &initial {
                        hull = hull.or(s.valid_shapes);
                    }
                    let ext_cap = (node_budget / 5).min(node_budget.saturating_sub(nodes));
                    if ext_cap >= 16_000 {
                        match extend_strict_hints_mrv_order(
                            &initial,
                            hull,
                            &[mrv_idx],
                            ctx,
                            target,
                            solver,
                            ext_cap,
                        ) {
                            Ok(_) => {
                                solver.finish_hint_tx(mrv_tx, true);
                                return Some(true);
                            }
                            Err((cidx, e_nodes)) => {
                                nodes = nodes.saturating_add(e_nodes);
                                if cidx != mrv_idx {
                                    cegar_conflict = Some(cidx);
                                }
                            }
                        }
                    }
                }
                // Counterexample-guided 2-branch conditional synthesis (CEGAR-2): when `mrv_idx`'s
                // single-branch strategy collided on `cidx`, solve the exact 2-branch union
                // `initial[mrv_idx] ∪ initial[cidx]` natively (with PartitionTT + witness-rank
                // pruning). Either proves `Some(false)` immediately (sound subset refutation) or
                // synthesizes the joint entry/tempo line so MRV-ordered locked-domain extension
                // certifies all `k` states (including overlapping double finesses) in O(k).
                let mut active_tx = mrv_tx;
                if let Some(cidx) = cegar_conflict {
                    let rem_now = node_budget.saturating_sub(nodes);
                    let pair_cap = (node_budget / 2).min(rem_now);
                    if pair_cap >= 24_000 {
                        if let Some(pair_cond) = State::with_two_branch_union(
                            &initial[mrv_idx],
                            &initial[cidx],
                            ctx,
                        ) {
                            solver.finish_hint_tx(active_tx, false);
                            let pair_tx = solver.begin_hint_tx();
                            solver.reset_search_limits(Some(pair_cap));
                            let (pair_ok, _) = solver.can_make(&pair_cond, ctx, target);
                            let pair_ab = solver.aborted();
                            nodes = nodes.saturating_add(solver.nodes());
                            if !pair_ab && !pair_ok {
                                solver.finish_hint_tx(pair_tx, false);
                                return Some(false);
                            }
                            if !pair_ab && pair_ok {
                                let ext2_cap =
                                    (node_budget / 4).min(node_budget.saturating_sub(nodes));
                                if ext2_cap >= 16_000 {
                                    match extend_strict_hints_mrv_order(
                                        &initial,
                                        hull,
                                        &[mrv_idx, cidx],
                                        ctx,
                                        target,
                                        solver,
                                        ext2_cap,
                                    ) {
                                        Ok(_) => {
                                            solver.finish_hint_tx(pair_tx, true);
                                            return Some(true);
                                        }
                                        Err((_, e2_nodes)) => {
                                            nodes = nodes.saturating_add(e2_nodes);
                                        }
                                    }
                                }
                                active_tx = pair_tx;
                            } else {
                                solver.finish_hint_tx(pair_tx, false);
                                active_tx = solver.begin_hint_tx();
                            }
                        }
                    }
                }
                if nodes >= node_budget {
                    solver.finish_hint_tx(active_tx, false);
                    return None;
                }
                let hint_cap2 = (node_budget / 3)
                    .min(node_budget.saturating_sub(nodes))
                    .max(1);
                let mut h2_nodes = 0u64;
                let mut h2_memo: FastHashMap<UnionMemoKey<'static>, bool> = FastHashMap::default();
                let mut h2_pending: Vec<(u64, Card)> = Vec::new();
                let mut h2_killers: [[Option<Card>; 2]; 52] = [[None; 2]; 52];
                arena.clear();
                arena.extend_from_slice(&initial);
                let end = arena.len();
                let h2_tx = solver.begin_hint_tx();
                let prev_ce = solver.set_commit_multi_follow_hints();
                let h2_res = can_make_union_inner(
                    &mut arena,
                    0,
                    end,
                    ctx,
                    target,
                    root_tricks,
                    0,
                    solver,
                    hint_cap2,
                    &mut h2_nodes,
                    &mut h2_memo,
                    &mut h2_pending,
                    &mut h2_killers,
                    true,
                );
                solver.restore_commit_follow_hints(prev_ce);
                if h2_res == Some(true) {
                    solver.commit_unanimous_empty_hints(&mut h2_pending);
                    solver.finish_hint_tx(h2_tx, true);
                    solver.finish_hint_tx(active_tx, true);
                    return Some(true);
                }
                solver.finish_hint_tx(h2_tx, false);
                nodes = nodes.saturating_add(h2_nodes);
                // Roll back unverified single/pair MRV overwrites before full union search so a
                // failed MRV strategy never leaks into `solver.hints` on abort or `union_cache` hits!
                solver.finish_hint_tx(active_tx, false);
            } else {
                solver.finish_hint_tx(mrv_tx, false);
            }
        }
    }
    let mut memo: FastHashMap<UnionMemoKey<'static>, bool> = FastHashMap::default();
    let mut pending_hints: Vec<(u64, Card)> = Vec::new();
    let mut decl_killers: [[Option<Card>; 2]; 52] = [[None; 2]; 52];
    let root_tricks = initial.first().map_or(0, |s| s.tricks_played);
    let end = initial.len();
    let mut arena = initial;
    arena.reserve(end.saturating_mul(24));
    let res = can_make_union_inner(
        &mut arena,
        0,
        end,
        ctx,
        target,
        root_tricks,
        0,
        solver,
        node_budget,
        &mut nodes,
        &mut memo,
        &mut pending_hints,
        &mut decl_killers,
        false,
    );
    if res == Some(true) {
        for (k, c) in pending_hints {
            solver.record_strategy_hint_key(k, c);
        }
    }
    res
}

/// O(1)-guarded public-hull quick-tricks check for strict/extended fixed-strategy verifiers.
/// Depends strictly on public observable state (`ns_cards`, `opp_rem`, `played_e`, `union_shapes`).
#[inline]
pub(crate) fn public_hull_quick_tricks_makes(
    st: &State,
    union_shapes: ShapeSet,
    ctx: &RootContext,
    need_rem: u8,
) -> bool {
    let opp = [
        st.pinned_e[0] | st.pinned_w[0] | st.floating[0],
        st.pinned_e[1] | st.pinned_w[1] | st.floating[1],
        st.pinned_e[2] | st.pinned_w[2] | st.floating[2],
        st.pinned_e[3] | st.pinned_w[3] | st.floating[3],
    ];
    let is_decl = st.lead.is_declarer_side();
    if is_decl {
        let li = st.lead.ns_index();
        let lh = st.ns_cards[li];
        let ph = st.ns_cards[1 - li];
        let mut any_master = false;
        let mut ceil = 0u8;
        for s in 0..4 {
            let l_s = lh[s];
            let p_s = ph[s];
            if (l_s | p_s) > opp[s] {
                any_master |= l_s != 0;
                ceil += (l_s.count_ones() as u8).max(p_s.count_ones() as u8);
            }
        }
        if !any_master || ceil < need_rem {
            return false;
        }
    } else {
        if let Some(t) = ctx.trump {
            if opp[t.index()] != 0 {
                return false;
            }
        }
        let slack = st.remaining_tricks_ctx(ctx).saturating_sub(need_rem);
        let ns = st.ns_cards;
        let mut unstopped = 0u8;
        for s in 0..4 {
            if opp[s] != 0 && (ns[0][s] | ns[1][s]) < opp[s] && ctx.trump.is_none() {
                unstopped += 1;
            }
        }
        if unstopped > slack {
            return false;
        }
    }
    let mut pub_shapes = union_shapes;
    for s in 0..4 {
        let min_e = st.played_e[s] as usize;
        if min_e > 13 {
            return false;
        }
        let max_e = (min_e + opp[s].count_ones() as usize).min(13);
        pub_shapes = pub_shapes
            .and(ctx.mask_ge[s][min_e])
            .and(ctx.mask_le[s][max_e]);
    }
    let mut pub_st = *st;
    pub_st.cond_shapes = ShapeSet::EMPTY;
    pub_st.alt_e = [0; 4];
    pub_st.alt_w = [0; 4];
    pub_st.cond_e = [0; 4];
    pub_st.cond_w = [0; 4];
    pub_st.pinned_e = [0; 4];
    pub_st.pinned_w = [0; 4];
    pub_st.floating = opp;
    pub_st.valid_shapes = pub_shapes;
    if is_decl {
        crate::quick_tricks::quick_tricks_ns_makes(&pub_st, ctx, need_rem).is_some()
    } else {
        crate::quick_tricks::ns_stop_cashout_with_ranks(&pub_st, ctx, need_rem).is_some()
    }
}

/// Bijective per-suit relative-rank owner encoding of remaining E/W cards against remaining N/S
/// cards: each card of `ns_s | pe_s | pw_s | fl_s` in ascending rank order is packed as a 2-bit
/// code (`0` = N/S, `1` = `pinned_e`, `2` = `pinned_w`, `3` = `floating`), terminated by sentinel
/// bit `1 << (2 * n_live)` (`n_live <= 13`, fits in 27 bits). Returns `0` when `opp_s == 0`.
///
/// Combined with exact `ns_cards` and `played_e`, two trick-start states with identical encodings
/// are order-isomorphic via a bijection fixing every N/S card and preserving every E/W card's
/// owner category and N/S interval, so every descendant state has bit-for-bit identical
/// `public_strategy_key`, consulted lock set, and strategy outcome.
#[inline(always)]
fn encode_suit_rel_owners(
    ns_s: SuitMask,
    pe_s: SuitMask,
    pw_s: SuitMask,
    fl_s: SuitMask,
) -> u32 {
    let opp_s = pe_s | pw_s | fl_s;
    if opp_s == 0 {
        return 0;
    }
    if fl_s == opp_s {
        let ko = opp_s.count_ones();
        if ns_s == 0 {
            return (2u32 << (2 * ko)) - 1;
        }
        let kn = ns_s.count_ones();
        if opp_s < (ns_s & ns_s.wrapping_neg()) {
            return ((1u32 << (2 * ko)) - 1) | (1u32 << (2 * (ko + kn)));
        }
        if ns_s < (opp_s & opp_s.wrapping_neg()) {
            return ((2u32 << (2 * ko)) - 1) << (2 * kn);
        }
    }
    let mut m = ns_s | opp_s;
    let mut acc = 0u32;
    let mut shift = 0u32;
    while m != 0 {
        let low = m & m.wrapping_neg();
        m ^= low;
        if (opp_s & low) != 0 {
            let code = if (fl_s & low) != 0 {
                3u32
            } else if (pe_s & low) != 0 {
                1u32
            } else {
                2u32
            };
            acc |= code << shift;
        }
        shift += 2;
    }
    acc | (1u32 << shift)
}

/// Shared word-packed, strategy-isomorphic relative-rank trick-start memo key for
/// `can_make_union_strict_hints_with_hull`, `extend_strict_hints_with_hull`, and
/// `strict_hints_with_hull_and_locks` (collapses played E/W rank gaps while preserving exact
/// `ns_cards` and every descendant `public_strategy_key`).
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) struct HintCheckKey {
    lead: Player,
    ns_cards: [[SuitMask; 4]; 2],
    played_e: [u8; 4],
    opp_rel: [u32; 4],
    valid_shapes: ShapeSet,
    need_rem: u8,
}

impl HintCheckKey {
    #[inline(always)]
    fn from_state(st: &State, need_rem: u8) -> Self {
        let ns0 = st.ns_cards[0];
        let ns1 = st.ns_cards[1];
        Self {
            lead: st.lead,
            ns_cards: st.ns_cards,
            played_e: st.played_e,
            opp_rel: [
                encode_suit_rel_owners(ns0[0] | ns1[0], st.pinned_e[0], st.pinned_w[0], st.floating[0]),
                encode_suit_rel_owners(ns0[1] | ns1[1], st.pinned_e[1], st.pinned_w[1], st.floating[1]),
                encode_suit_rel_owners(ns0[2] | ns1[2], st.pinned_e[2], st.pinned_w[2], st.floating[2]),
                encode_suit_rel_owners(ns0[3] | ns1[3], st.pinned_e[3], st.pinned_w[3], st.floating[3]),
            ],
            valid_shapes: st.valid_shapes,
            need_rem,
        }
    }
}

impl std::hash::Hash for HintCheckKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        #[inline(always)]
        fn pack4(a: [u16; 4]) -> u64 {
            (a[0] as u64)
                | ((a[1] as u64) << 16)
                | ((a[2] as u64) << 32)
                | ((a[3] as u64) << 48)
        }
        let meta = (u32::from_le_bytes(self.played_e) as u64)
            | ((self.lead as u64) << 32)
            | ((self.need_rem as u64) << 40);
        state.write_u64(meta);
        state.write_u64(pack4(self.ns_cards[0]));
        state.write_u64(pack4(self.ns_cards[1]));
        state.write_u64((self.opp_rel[0] as u64) | ((self.opp_rel[1] as u64) << 32));
        state.write_u64((self.opp_rel[2] as u64) | ((self.opp_rel[3] as u64) << 32));
        for &w in &self.valid_shapes.0 {
            state.write_u64(w);
        }
    }
}


/// Locked-domain set for `extend_strict_hints_with_hull`: tracks every 56-bit `public_strategy_key`
/// observed by previously verified states so extending `hint_tt` onto new states (filling only
/// unlocked absent keys) never alters any move of the already-certified public strategy.
pub(crate) struct LockedHintSet {
    keys: FastHashSet<u64>,
    undo: Vec<u64>,
}

impl LockedHintSet {
    pub(crate) fn new() -> Self {
        Self {
            keys: FastHashSet::default(),
            undo: Vec::with_capacity(512),
        }
    }

    #[inline]
    pub(crate) fn checkpoint(&self) -> usize {
        self.undo.len()
    }

    #[inline]
    pub(crate) fn finish(&mut self, cp: usize, commit: bool) {
        if !commit {
            while self.undo.len() > cp {
                if let Some(key) = self.undo.pop() {
                    self.keys.remove(&key);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn keys(&self) -> &FastHashSet<u64> {
        &self.keys
    }

    #[inline]
    fn contains(&self, key: u64) -> bool {
        self.keys.contains(&key)
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: u64) {
        if self.keys.insert(key) {
            self.undo.push(key);
        }
    }
}

/// Strategy-node and memoization policy for the unified decomposable public-strategy walker.
///
/// Monomorphized into three zero-overhead modes sharing a single traversal implementation:
/// 1. `ReadOnlyStrict` (`can_make_union_strict_hints_with_hull`) — immutable `&Solver`, no lock set.
/// 2. `ReadOnlyCollectLocks` (`strict_hints_with_hull_and_locks`) — immutable `&Solver`, collects
///    every consulted `public_strategy_key` for parallel verification before sequential lock replay.
/// 3. `ExtendLocked` (`extend_strict_hints_with_hull`) — transactional `&mut Solver` + `&mut LockedHintSet`,
///    synthesizing or repairing only unlocked keys while keeping all locked keys invariant.
trait HintWalkPolicy {
    fn memo_get(&self, key: &HintCheckKey) -> Option<bool>;
    fn memo_put(&mut self, key: HintCheckKey, val: bool, reversible_only: bool);
    fn step_declarer(
        &mut self,
        st: &State,
        ctx: &RootContext,
        target: u8,
        union_shapes: ShapeSet,
        node_budget: u64,
        nodes: &mut u64,
    ) -> bool;
}

fn walk_strict_state<P: HintWalkPolicy>(
    policy: &mut P,
    st: &State,
    ctx: &RootContext,
    target: u8,
    union_shapes: ShapeSet,
    node_budget: u64,
    nodes: &mut u64,
) -> bool {
    if st.tricks_ns >= target {
        return true;
    }
    let rem = st.remaining_tricks_ctx(ctx);
    if st.tricks_ns + rem < target || *nodes >= node_budget {
        return false;
    }
    *nodes += 1;

    if st.trick_len == 0 && rem == 1 && !st.has_cond() {
        return crate::solver::eval_last_trick_symbolic(st, ctx).0;
    }
    let need_rem = target - st.tricks_ns;
    let mut mkey = None;
    if st.trick_len == 0 && rem >= 2 && !st.has_cond() {
        let k = HintCheckKey::from_state(st, need_rem);
        if let Some(v) = policy.memo_get(&k) {
            return v;
        }
        mkey = Some(k);
    }
    if st.trick_len == 0 && rem >= 2 {
        if st.lead.is_declarer_side() {
            if need_rem == rem && crate::solver::declarer_must_lose_first_trick(st, ctx).is_some() {
                if let Some(k) = mkey {
                    policy.memo_put(k, false, false);
                }
                return false;
            }
        } else {
            let need_ew = rem - need_rem + 1;
            if crate::quick_tricks::quick_tricks_ew_makes(st, ctx, need_ew).is_some() {
                if let Some(k) = mkey {
                    policy.memo_put(k, false, false);
                }
                return false;
            }
        }
        // Sound public-hull quick-tricks cutoff: depends strictly on public state and `union_shapes`.
        if public_hull_quick_tricks_makes(st, union_shapes, ctx, need_rem) {
            if let Some(k) = mkey {
                policy.memo_put(k, true, true);
            }
            return true;
        }
    }

    let player = st.current_player();
    let res = if player.is_declarer_side() {
        // Forced singleton follow in led suit is 100% public and never consults `hint_tt`.
        if st.trick_len > 0 {
            let ls = st.trick_cards[0].suit_idx();
            let m = st.ns_cards[player.ns_index()][ls];
            if m != 0 && (m & (m - 1)) == 0 {
                let c = Card::new(Suit::from_usize(ls), m.trailing_zeros() as u8);
                let next = st.apply_declarer_card_unchecked(ctx, c);
                return walk_strict_state(
                    policy,
                    &next,
                    ctx,
                    target,
                    union_shapes,
                    node_budget,
                    nodes,
                );
            }
        }
        policy.step_declarer(st, ctx, target, union_shapes, node_budget, nodes)
    } else {
        if st.trick_len > 0 && !st.has_cond() {
            let ls = st.trick_cards[0].suit_idx();
            if st.floating[ls] == 0 {
                let is_east = player == Player::East;
                let m = if is_east { st.pinned_e[ls] } else { st.pinned_w[ls] };
                if m != 0 && (m & (m - 1)) == 0 {
                    let c = Card::new(Suit::from_usize(ls), m.trailing_zeros() as u8);
                    let next = st.apply_defender_pinned_follow_unchecked(ctx, c, is_east);
                    return walk_strict_state(
                        policy,
                        &next,
                        ctx,
                        target,
                        union_shapes,
                        node_budget,
                        nodes,
                    );
                }
            }
        }
        let mut moves = crate::state::MoveBuf::new();
        st.legal_moves_equiv_buf(ctx, &mut moves);
        let mut all_ok = true;
        for &d in &*moves {
            if let Some(next) = st.apply_move(ctx, d) {
                if !walk_strict_state(
                    policy,
                    &next,
                    ctx,
                    target,
                    union_shapes,
                    node_budget,
                    nodes,
                ) {
                    all_ok = false;
                    break;
                }
            }
        }
        all_ok
    };

    if let Some(k) = mkey {
        if res || *nodes < node_budget {
            policy.memo_put(k, res, false);
        }
    }
    res
}

fn walk_strict_slice<P: HintWalkPolicy>(
    policy: &mut P,
    states: &[State],
    ctx: &RootContext,
    target: u8,
    union_shapes: ShapeSet,
    node_budget: u64,
    nodes: &mut u64,
) -> bool {
    for st in states {
        if st.has_cond() {
            let (b0, b1) = st.split_cond_branches(ctx);
            for b in [b0, b1] {
                if !b.valid_shapes.is_empty()
                    && !walk_strict_state(
                        policy,
                        &b,
                        ctx,
                        target,
                        union_shapes,
                        node_budget,
                        nodes,
                    )
                {
                    return false;
                }
            }
        } else if !walk_strict_state(policy, st, ctx, target, union_shapes, node_budget, nodes) {
            return false;
        }
    }
    true
}

#[inline]
fn single_forced_equiv_move(st: &State, ctx: &RootContext) -> Option<Card> {
    let mut moves = crate::state::MoveBuf::new();
    st.legal_moves_equiv_buf(ctx, &mut moves);
    if moves.len() == 1 {
        Some(moves[0])
    } else {
        None
    }
}

struct ReadOnlyStrict<'a> {
    solver: &'a Solver,
    memo_limit: usize,
    memo: FastHashMap<HintCheckKey, bool>,
    locks: Option<(FastHashSet<u64>, Vec<u64>)>,
}

impl HintWalkPolicy for ReadOnlyStrict<'_> {
    #[inline]
    fn memo_get(&self, key: &HintCheckKey) -> Option<bool> {
        self.memo.get(key).copied()
    }

    #[inline]
    fn memo_put(&mut self, key: HintCheckKey, val: bool, _reversible_only: bool) {
        if self.memo.len() < self.memo_limit {
            self.memo.insert(key, val);
        }
    }

    #[inline]
    fn step_declarer(
        &mut self,
        st: &State,
        ctx: &RootContext,
        target: u8,
        union_shapes: ShapeSet,
        node_budget: u64,
        nodes: &mut u64,
    ) -> bool {
        let key = crate::solver::public_strategy_key(st, ctx.trump);
        let chosen = self
            .solver
            .probe_strategy_hint_key(key)
            .or_else(|| single_forced_equiv_move(st, ctx));
        let Some(h) = chosen else {
            return false;
        };
        let Some(next) = st.apply_move(ctx, h) else {
            return false;
        };
        if let Some((ref mut seen, ref mut out)) = self.locks {
            if seen.insert(key) {
                out.push(key);
            }
        }
        walk_strict_state(self, &next, ctx, target, union_shapes, node_budget, nodes)
    }
}

/// Decomposable `O(|states|)` strict fixed-strategy verifier over public `union_shapes`.
pub(crate) fn can_make_union_strict_hints_with_hull(
    states: &[State],
    union_shapes: ShapeSet,
    ctx: &RootContext,
    target: u8,
    solver: &Solver,
    node_budget: u64,
) -> (bool, u64) {
    let mut nodes = 0u64;
    let mut policy = ReadOnlyStrict {
        solver,
        memo_limit: union_memo_limit(node_budget),
        memo: FastHashMap::default(),
        locks: None,
    };
    let ok = walk_strict_slice(
        &mut policy,
        states,
        ctx,
        target,
        union_shapes,
        node_budget,
        &mut nodes,
    );
    (ok, nodes)
}

/// Read-only single-state public-strategy verifier returning every consulted `public_strategy_key`
/// (exact read-only counterpart of `extend_strict_hints_with_hull` for parallel verification).
#[cfg(any(test, not(target_arch = "wasm32")))]
pub(crate) fn strict_hints_with_hull_and_locks(
    state: &State,
    union_shapes: ShapeSet,
    ctx: &RootContext,
    target: u8,
    solver: &Solver,
    node_budget: u64,
) -> (bool, u64, Vec<u64>) {
    let mut nodes = 0u64;
    let mut policy = ReadOnlyStrict {
        solver,
        memo_limit: union_memo_limit(node_budget),
        memo: FastHashMap::default(),
        locks: Some((FastHashSet::default(), Vec::new())),
    };
    let ok = walk_strict_slice(
        &mut policy,
        std::slice::from_ref(state),
        ctx,
        target,
        union_shapes,
        node_budget,
        &mut nodes,
    );
    let keys = if ok {
        policy.locks.map_or_else(Vec::new, |(_, out)| out)
    } else {
        Vec::new()
    };
    (ok, nodes, keys)
}

struct ExtendLocked<'a> {
    solver: &'a mut Solver,
    locked: &'a mut LockedHintSet,
    per_fill_cap: u64,
    repairs_left: usize,
    memo_limit: usize,
    memo: FastHashMap<HintCheckKey, bool>,
    memo_undo: Vec<HintCheckKey>,
}

impl ExtendLocked<'_> {
    #[inline]
    fn rollback_memo(&mut self, mark: usize) {
        while self.memo_undo.len() > mark {
            if let Some(mk) = self.memo_undo.pop() {
                self.memo.remove(&mk);
            }
        }
    }
}

impl HintWalkPolicy for ExtendLocked<'_> {
    #[inline]
    fn memo_get(&self, key: &HintCheckKey) -> Option<bool> {
        self.memo.get(key).copied()
    }

    #[inline]
    fn memo_put(&mut self, key: HintCheckKey, val: bool, reversible_only: bool) {
        if self.memo.len() < self.memo_limit {
            if !reversible_only || self.per_fill_cap > 0 {
                self.memo_undo.push(key.clone());
            }
            self.memo.insert(key, val);
        }
    }

    fn step_declarer(
        &mut self,
        st: &State,
        ctx: &RootContext,
        target: u8,
        union_shapes: ShapeSet,
        node_budget: u64,
        nodes: &mut u64,
    ) -> bool {
        let key = crate::solver::public_strategy_key(st, ctx.trump);
        let was_locked = self.locked.contains(key);
        let mut ok = false;
        let mut tried_hint: Option<Card> = None;

        if let Some(h) = self.solver.probe_strategy_hint_key(key) {
            tried_hint = Some(h);
            if let Some(next) = st.apply_move(ctx, h) {
                if was_locked || self.repairs_left == 0 || self.per_fill_cap == 0 {
                    if !was_locked {
                        self.locked.insert(key);
                    }
                    ok = walk_strict_state(
                        self,
                        &next,
                        ctx,
                        target,
                        union_shapes,
                        node_budget,
                        nodes,
                    );
                } else {
                    let sub_tx = self.solver.begin_hint_tx();
                    let sub_lcp = self.locked.checkpoint();
                    let sub_mcp = self.memo_undo.len();
                    self.locked.insert(key);
                    ok = walk_strict_state(
                        self,
                        &next,
                        ctx,
                        target,
                        union_shapes,
                        node_budget,
                        nodes,
                    );
                    self.solver.finish_hint_tx(sub_tx, ok);
                    self.locked.finish(sub_lcp, ok);
                    if !ok {
                        self.rollback_memo(sub_mcp);
                    }
                }
            }
        } else if let Some(h) = single_forced_equiv_move(st, ctx) {
            if let Some(next) = st.apply_move(ctx, h) {
                if was_locked {
                    ok = walk_strict_state(
                        self,
                        &next,
                        ctx,
                        target,
                        union_shapes,
                        node_budget,
                        nodes,
                    );
                } else {
                    let sub_tx = self.solver.begin_hint_tx();
                    let sub_lcp = self.locked.checkpoint();
                    let sub_mcp = self.memo_undo.len();
                    self.locked.insert(key);
                    ok = walk_strict_state(
                        self,
                        &next,
                        ctx,
                        target,
                        union_shapes,
                        node_budget,
                        nodes,
                    );
                    self.solver.finish_hint_tx(sub_tx, ok);
                    self.locked.finish(sub_lcp, ok);
                    if !ok {
                        self.rollback_memo(sub_mcp);
                    }
                }
            }
            return ok;
        }

        // Synthesize or repair on an unlocked key without modifying any locked key.
        let can_fill = tried_hint.is_none() || self.repairs_left > 0;
        if !ok && !was_locked && can_fill && self.per_fill_cap > 0 && *nodes < node_budget {
            let is_repair = tried_hint.is_some();
            if is_repair {
                self.repairs_left -= 1;
            }
            let mut moves = crate::state::MoveBuf::new();
            st.legal_moves_equiv_buf(ctx, &mut moves);
            if moves.len() > 1 || tried_hint.is_none() {
                let max_tries: u8 = if is_repair { 2 } else { 3 };
                let mut tries: u8 = 0;
                let mut skip_cards: u64 = tried_hint.map_or(0, |c| 1u64 << c.0);
                while !ok && tries < max_tries && *nodes < node_budget {
                    tries += 1;
                    let sub_tx = self.solver.begin_hint_tx();
                    let sub_lcp = self.locked.checkpoint();
                    let sub_mcp = self.memo_undo.len();
                    if self.solver.probe_strategy_hint_key(key).is_some() {
                        self.solver.clear_strategy_hint_key(key);
                    }
                    let fill_b = self.per_fill_cap.min(node_budget.saturating_sub(*nodes));
                    let (filled, used) = self.solver.fill_unlocked_hints(
                        st,
                        ctx,
                        target,
                        &self.locked.keys,
                        skip_cards,
                        None,
                        fill_b,
                    );
                    *nodes = nodes.saturating_add(used.max(1));
                    let Some(h) = filled else {
                        self.solver.finish_hint_tx(sub_tx, false);
                        self.locked.finish(sub_lcp, false);
                        break;
                    };
                    skip_cards |= 1u64 << h.0;
                    if let Some(next) = st.apply_move(ctx, h) {
                        self.locked.insert(key);
                        ok = walk_strict_state(
                            self,
                            &next,
                            ctx,
                            target,
                            union_shapes,
                            node_budget,
                            nodes,
                        );
                    }
                    self.solver.finish_hint_tx(sub_tx, ok);
                    self.locked.finish(sub_lcp, ok);
                    if !ok {
                        self.rollback_memo(sub_mcp);
                    }
                }
            }
        }
        ok
    }
}

/// Decomposable `O(|states|)` monotone locked-domain public-strategy verifier & extender.
///
/// Inductive soundness: if `extend(B, hull, locked, solver)` succeeds and then
/// `extend(C, hull, locked, solver)` succeeds, no key observed during `B` was modified during `C`,
/// so the resulting `solver.hint_tt` certifies `B ∪ C` under `can_make_union_strict_hints_with_hull`
/// with zero strategy fusion. Transactional: rolls back both `hint_tt` and `locked` on failure.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extend_strict_hints_with_hull(
    states: &[State],
    union_shapes: ShapeSet,
    locked: &mut LockedHintSet,
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
    per_fill_cap: u64,
    max_stale_repairs: usize,
) -> (bool, u64) {
    if states.is_empty() {
        return (true, 0);
    }
    let tx = solver.begin_hint_tx();
    let lcp = locked.checkpoint();
    let mut nodes = 0u64;
    let mut policy = ExtendLocked {
        solver,
        locked,
        per_fill_cap,
        repairs_left: max_stale_repairs,
        memo_limit: union_memo_limit(node_budget),
        memo: FastHashMap::default(),
        memo_undo: Vec::new(),
    };
    let ok = walk_strict_slice(
        &mut policy,
        states,
        ctx,
        target,
        union_shapes,
        node_budget,
        &mut nodes,
    );
    let ExtendLocked { solver, locked, .. } = policy;
    solver.finish_hint_tx(tx, ok);
    locked.finish(lcp, ok);
    (ok, nodes)
}

/// Runs `ExtendLocked` over `states` ordered with `prefer_first` first and remaining states sorted
/// most-constrained-first (`floating` ascending, distinct pinned suits descending), so sequential
/// fallback chances (e.g. `W:♦K -> W:♦J -> E:♣K -> 3-3`) lock their disjoint continuation keys
/// before unpinned cashouts can collide with them. On failure, rolls back cleanly and returns
/// `Err((first_failing_state_idx, nodes_used))` to drive CEGAR-2 pair synthesis.
fn extend_strict_hints_mrv_order(
    states: &[State],
    union_shapes: ShapeSet,
    prefer_first: &[usize],
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
) -> Result<u64, (usize, u64)> {
    let mut order: Vec<usize> = Vec::with_capacity(states.len());
    for &pi in prefer_first {
        if pi < states.len() && !order.contains(&pi) {
            order.push(pi);
        }
    }
    let mut rest: Vec<usize> = (0..states.len()).filter(|i| !order.contains(i)).collect();
    rest.sort_by_key(|&i| {
        let st = &states[i];
        let fl: u32 = st.floating.iter().map(|m| m.count_ones()).sum();
        let ps: u32 = (0..4)
            .filter(|&s| (st.pinned_e[s] | st.pinned_w[s]) != 0)
            .count() as u32;
        (fl, std::cmp::Reverse(ps), st.valid_shapes.count_ones(), i)
    });
    order.extend(rest);

    let per_fill_cap = (node_budget / 2).max(8_000);
    let mut locked = LockedHintSet::new();
    let tx = solver.begin_hint_tx();
    let mut nodes = 0u64;
    let mut failed_idx: Option<usize> = None;
    {
        let repairs_left =
            2usize.saturating_add(usize::try_from(node_budget / 1_000_000).unwrap_or(usize::MAX));
        let mut policy = ExtendLocked {
            solver,
            locked: &mut locked,
            per_fill_cap,
            repairs_left,
            memo_limit: union_memo_limit(node_budget),
            memo: FastHashMap::default(),
            memo_undo: Vec::new(),
        };
        for idx in order {
            if !walk_strict_state(
                &mut policy,
                &states[idx],
                ctx,
                target,
                union_shapes,
                node_budget,
                &mut nodes,
            ) {
                failed_idx = Some(idx);
                break;
            }
        }
    }
    match failed_idx {
        None => {
            solver.finish_hint_tx(tx, true);
            Ok(nodes)
        }
        Some(fi) => {
            solver.finish_hint_tx(tx, false);
            Err((fi, nodes))
        }
    }
}

/// Fast 100%-sound fixed-strategy union verifier: restricts declarer to the proven winning move
/// in `solver.hint_tt` whenever legal (branching factor = 1), falling back to full declarer
/// search only when no hint exists. Never writes negative bounds to `solver.tt`.
pub fn can_make_union_following_hints(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
) -> bool {
    can_make_union_following_hints_nodes(states, ctx, target, solver, node_budget).0
}

/// Exact zero-fusion multi-rung shape profiler for a certified public strategy `hints`.
///
/// For `after` (typically `cur.apply_move(ctx, lead)`) and all trick targets `k` in
/// `k_min..=k_max` (clamped to `0..=13`), returns `out` where `out[k]` is the set of East shapes
/// in `after.valid_shapes` proven to make `>= k` tricks under **one single universal public
/// strategy `σ`** that strictly extends `hints` (`σ|_dom(hints) = hints`):
/// - Zero strategy fusion across shapes, across rungs (`out[k + 1] ⊆ out[k]`), or with any region
///   already certified by `hints` (every input hint key is pre-locked and never modified).
/// - Deterministic across runs and thread counts; never mutates caller state; smoothly escalates
///   per-shape search budgets until completion or `deadline` (no fixed node cap).
#[cfg(not(target_arch = "wasm32"))]
pub fn certify_following_hints_profile(
    after: &State,
    ctx: &RootContext,
    hints: &[(u64, Card)],
    k_min: u8,
    k_max: u8,
    deadline: std::time::Instant,
) -> [ShapeSet; 14] {
    certify_following_hints_profile_bounds_with_solver(after, ctx, hints, k_min, k_max, deadline).0
}

/// Exact zero-fusion multi-rung shape profiler with certified lower and upper bounds.
///
/// Returns `(cert_lb, poss_ub)` across all trick targets `k ∈ k_min..=k_max.min(13)` (entries
/// outside that range are `ShapeSet::EMPTY`):
/// - `cert_lb[k]`: shapes in `after.valid_shapes` proven to make `>= k` tricks across all layouts
///   under one single universal public strategy `σ*` strictly extending `hints` (`σ*|_dom(hints) =
///   hints`), with zero fusion across shapes or rungs (`cert_lb[k + 1] ⊆ cert_lb[k]`).
/// - `poss_ub[k]`: universal upper bound over all completions of `hints` — every non-empty shape
///   `s ∈ after.valid_shapes \ poss_ub[k]` is proven without truncation to have at least one layout
///   where *every* public strategy `σ` extending `hints` (including `σ*`) wins `< k` tricks. Always
///   satisfies `cert_lb[k] ⊆ poss_ub[k] ⊆ after.valid_shapes` and `poss_ub[k + 1] ⊆ poss_ub[k]`.
/// - Deterministic across runs and thread counts on completion; smoothly escalates budgets with no
///   fixed node cap.
#[cfg(not(target_arch = "wasm32"))]
pub fn certify_following_hints_profile_bounds(
    after: &State,
    ctx: &RootContext,
    hints: &[(u64, Card)],
    k_min: u8,
    k_max: u8,
    deadline: std::time::Instant,
) -> ([ShapeSet; 14], [ShapeSet; 14]) {
    let (lb, ub, _) =
        certify_following_hints_profile_bounds_with_solver(after, ctx, hints, k_min, k_max, deadline);
    (lb, ub)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn certify_following_hints_profile_with_solver(
    after: &State,
    ctx: &RootContext,
    hints: &[(u64, Card)],
    k_min: u8,
    k_max: u8,
    deadline: std::time::Instant,
) -> ([ShapeSet; 14], Solver) {
    let (lb, _, sv) =
        certify_following_hints_profile_bounds_with_solver(after, ctx, hints, k_min, k_max, deadline);
    (lb, sv)
}

/// Deterministic branching-factor-1 read-only strict-hint + cashout/`σ_hull`/`σ_pstop` wave
/// across `idxs` (parallel on `PHASE_A_POOL` when multi-core, bit-identical across thread counts).
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn run_strict_ro_wave<F, G>(
    solver: &mut Solver,
    get_state: G,
    idxs: &[usize],
    ctx: &RootContext,
    k: u8,
    ro_cap: u64,
    wave_dl: std::time::Instant,
    hard_dl: std::time::Instant,
    mut on_item: F,
) where
    G: Fn(usize) -> State + Sync,
    F: FnMut(usize, bool, bool) -> bool,
{
    use crate::strict_profile::ReadOnlyCommitLog;
    use rayon::prelude::*;
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    if idxs.len() < 4 {
        return;
    }
    let Some((cur_hints, gsnap)) = solver.snapshot_strict_profile() else {
        return;
    };
    if cur_hints.is_empty() {
        return;
    }
    static RO_SNAP_ID: AtomicU64 = AtomicU64::new(1);
    let snap_id = RO_SNAP_ID.fetch_add(1, Ordering::Relaxed);
    thread_local! {
        static RO_PROF_SOLVER: RefCell<(u64, Option<Solver>)> = const { RefCell::new((0, None)) };
    }
    let eval_chunk = |chunk: &[usize]| -> Vec<(usize, bool, bool, ReadOnlyCommitLog)> {
        if Instant::now() >= hard_dl {
            return chunk
                .iter()
                .map(|&i| (i, false, false, ReadOnlyCommitLog::default()))
                .collect();
        }
        RO_PROF_SOLVER.with(|cell| {
            let mut slot = cell.borrow_mut();
            let (ref mut last_id, ref mut wsv_opt) = *slot;
            let wsv = wsv_opt.get_or_insert_with(|| {
                Solver::new(crate::solver::SolveConfig {
                    tt_mb: 1,
                    max_nodes: Some(ro_cap),
                    use_quick_tricks: true,
                    use_dd_upper_bound: true,
                })
            });
            wsv.clear_tt_only();
            wsv.set_deadline(Some(hard_dl));
            if *last_id != snap_id {
                wsv.load_read_only_strict_profile(&cur_hints, &gsnap);
                *last_id = snap_id;
            }
            let out = chunk
                .iter()
                .map(|&i| {
                    if Instant::now() >= hard_dl {
                        return (i, false, false, ReadOnlyCommitLog::default());
                    }
                    let st = get_state(i);
                    wsv.reset_read_only_strict_guard(&gsnap);
                    wsv.reset_search_limits(Some(ro_cap));
                    let ok = wsv.can_make_following_hints(&st, ctx, k);
                    if ok {
                        let log = wsv.take_read_only_qt_log();
                        (i, true, false, log)
                    } else {
                        let in_dead = wsv.last_strict_exact_refuted();
                        (i, false, in_dead, ReadOnlyCommitLog::default())
                    }
                })
                .collect();
            wsv.set_deadline(None);
            out
        })
    };
    for wave in idxs.chunks(32) {
        if Instant::now() >= hard_dl {
            break;
        }
        let chunks: Vec<Vec<(usize, bool, bool, ReadOnlyCommitLog)>> =
            if crate::worklist_sd::parallel::parallel_phase_a::is_parallel() {
                crate::worklist_sd::parallel::parallel_phase_a::install_in_pool(|| {
                    wave.par_chunks(8).map(eval_chunk).collect()
                })
            } else {
                wave.chunks(8).map(eval_chunk).collect()
            };
        for (i, ok, in_dead, log) in chunks.into_iter().flatten() {
            let committed = ok && solver.merge_read_only_qt_log(&log, ctx);
            if !on_item(i, committed, !ok && in_dead) {
                return;
            }
        }
        if Instant::now() >= wave_dl {
            break;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn certify_following_hints_profile_bounds_with_solver(
    after: &State,
    ctx: &RootContext,
    hints: &[(u64, Card)],
    k_min: u8,
    k_max: u8,
    deadline: std::time::Instant,
) -> ([ShapeSet; 14], [ShapeSet; 14], Solver) {
    use rayon::prelude::*;
    use std::time::Instant;

    let mut solver = Solver::new(crate::solver::SolveConfig {
        tt_mb: 2,
        max_nodes: None,
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let mut out = [ShapeSet::EMPTY; 14];
    let mut poss = [ShapeSet::EMPTY; 14];
    let hi = k_max.min(13);
    if k_min > hi || after.valid_shapes.is_empty() || after.has_cond() {
        return (out, poss, solver);
    }
    let hull = after.valid_shapes;
    solver.enable_strict_profile(hull, hints);

    // Build deterministic per-shape states with exact shape-forced pins propagated, ordered by
    // descending layout weight (`(Reverse(weight), shape_idx)`).
    let mut items: Vec<(u128, usize, State)> = Vec::new();
    let mut valid_hull = ShapeSet::EMPTY;
    for si in hull.iter_ones() {
        let mut one = ShapeSet::EMPTY;
        one.set(si);
        let mut st = *after;
        st.valid_shapes = one;
        st.propagate_forced_pins(ctx);
        let w = crate::count::count_layouts(&st, ctx);
        if w > 0 {
            valid_hull.set(si);
            items.push((w, si, st));
        }
    }
    if items.is_empty() {
        return (out, poss, solver);
    }
    let floor_tricks = after.tricks_ns.min(hi);
    if k_min <= floor_tricks {
        for k in k_min as usize..=floor_tricks as usize {
            out[k] = valid_hull;
            poss[k] = valid_hull;
        }
    }
    let max_possible = after
        .tricks_ns
        .saturating_add(after.remaining_tricks_ctx(ctx))
        .min(hi);
    let lo = k_min.max(after.tricks_ns.saturating_add(1));
    if lo > max_possible {
        return (out, poss, solver);
    }
    items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let n = items.len();
    let mut cert_k = vec![lo - 1; n];
    let mut dd_ub = vec![max_possible; n];

    // 1. Fast parallel concrete double-dummy upper-bound screen per shape so impossible top
    //    overtrick rungs drop in ~2ms (bit-identical across thread counts, deadline-safe).
    let dl_dd_cap = |want: u64, dl: Instant| -> u64 {
        let rem_us = dl.saturating_duration_since(Instant::now()).as_micros() / 8;
        if rem_us == 0 {
            0
        } else {
            want.min(rem_us.min(u64::MAX as u128) as u64)
        }
    };
    let screen_dd_ub = |dd: &mut crate::dd::DdSolver,
                        st: &State,
                        si: usize,
                        cur_lo: u8,
                        cur_hi: u8,
                        dd_cap: u64,
                        dl: Instant|
     -> u8 {
        if cur_hi < cur_lo {
            return cur_hi;
        }
        let shared = crate::exact_oracle::SharedState::from_state(st, ctx);
        let mut ws = crate::exact_oracle::extract_up_to_two_witnesses(st, ctx);
        if let Some(hw) = st.extract_witness_for_shape_polarity(ctx, si, true) {
            if !ws.contains(&hw) {
                ws.push(hw);
            }
        }
        let mut ub = cur_hi;
        for (ew, ww) in ws {
            let dd_st = shared.to_dd_state(ew, ww);
            while ub >= cur_lo {
                let eff = dl_dd_cap(dd_cap, dl);
                if eff == 0 {
                    return ub;
                }
                dd.reset_search_limits(Some(eff));
                let (ok, _) = dd.can_make(&dd_st, ub);
                if dd.aborted() || ok {
                    break;
                }
                ub -= 1;
            }
            if ub < cur_lo {
                break;
            }
        }
        ub
    };

    if Instant::now() < deadline {
        let init_dd_cap = 2_048u64;
        let screen_one = |dd: &mut crate::dd::DdSolver, i: usize| -> u8 {
            if Instant::now() >= deadline {
                return max_possible;
            }
            let shared = crate::exact_oracle::SharedState::from_state(&items[i].2, ctx);
            let mut ws = crate::exact_oracle::extract_up_to_two_witnesses(&items[i].2, ctx);
            ws.truncate(1);
            let mut ub = max_possible;
            for (ew, ww) in ws {
                let dd_st = shared.to_dd_state(ew, ww);
                while ub >= lo {
                    dd.reset_search_limits(Some(init_dd_cap));
                    let (ok, _) = dd.can_make(&dd_st, ub);
                    if dd.aborted() || ok {
                        break;
                    }
                    ub -= 1;
                }
            }
            ub
        };
        if n >= 4 && crate::worklist_sd::parallel::parallel_phase_a::is_parallel() {
            dd_ub = crate::worklist_sd::parallel::parallel_phase_a::install_in_pool(|| {
                (0..n)
                    .into_par_iter()
                    .chunks(8)
                    .map(|chunk| {
                        let mut dd = crate::dd::DdSolver::new(1);
                        chunk.into_iter().map(|i| screen_one(&mut dd, i)).collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect();
        } else {
            let mut dd = crate::dd::DdSolver::new(1);
            for i in 0..n {
                dd_ub[i] = screen_one(&mut dd, i);
            }
        }
    }

    // 2. Smoothly escalating deadline-bounded zero-fusion certification using `PartitionTT`-backed
    //    strict `can_make_following_hints` (monotonically extending empty continuation keys and
    //    hint-free `σ_QT` cashout windows; every pre-existing or newly committed decision is
    //    immutable, and failed/aborted probes roll back atomically). Tries the full DD-eligible
    //    shape union and balanced multi-shape chunks first (certifying cold/near-cold rungs across
    //    all 200 shapes in a single symbolic solve!), then refines per shape with no fixed cap.
    let build_subset_state = |idxs: &[usize]| -> State {
        let mut ss = ShapeSet::EMPTY;
        for &i in idxs {
            ss.set(items[i].1);
        }
        let mut st = *after;
        st.valid_shapes = ss;
        st.propagate_forced_pins(ctx);
        st
    };

    let run_ro_wave = |solver: &mut Solver,
                       cert_k: &mut [u8],
                       dd_ub: &mut [u8],
                       idxs: &[usize],
                       k: u8,
                       ro_cap: u64,
                       rung_dl: Instant| {
        run_strict_ro_wave(
            solver,
            |i| items[i].2,
            idxs,
            ctx,
            k,
            ro_cap,
            rung_dl,
            deadline,
            |i, made, in_dead| {
                if made {
                    cert_k[i] = cert_k[i].max(k);
                } else if in_dead {
                    dd_ub[i] = dd_ub[i].min(k - 1);
                }
                true
            },
        );
    };

    let mut dd_seq = crate::dd::DdSolver::new(2);
    let mut node_cap: u64 = 32_768;
    let mut round: u32 = 0;
    'escalate: while Instant::now() < deadline {
        let mut any_truncated = false;
        // Round 0 sweeps all active rungs top-down so cold high rungs certify lower rungs in one
        // pass. On escalated rounds, cap the top probed rung at `max_cert + 1` (by monotonicity
        // `can_make(k+1) => can_make(k)`, if zero shapes certified `k` at the prior budget,
        // probing `k+1..` first only starves `k`; as soon as `k` certifies any shape, `k+1` opens
        // immediately on the next round, preserving 100% anytime exactness).
        let rung_hi = if round == 0 {
            max_possible
        } else {
            let max_cert = cert_k.iter().copied().max().unwrap_or(0);
            if max_cert < lo {
                lo
            } else {
                max_cert.saturating_add(1).min(max_possible)
            }
        };
        let active_rungs: Vec<u8> = (lo..=rung_hi)
            .rev()
            .filter(|&k| {
                cert_k
                    .iter()
                    .zip(dd_ub.iter())
                    .any(|(&c, &u)| c < k && u >= k)
            })
            .collect();
        if active_rungs.is_empty() {
            break;
        }

        for (ri, &k) in active_rungs.iter().enumerate() {
            let now = Instant::now();
            if now >= deadline {
                break 'escalate;
            }
            let rem_rungs = (active_rungs.len() - ri) as u32;
            let div = if round == 0 {
                (rem_rungs + 1).max(1)
            } else {
                rem_rungs.max(1)
            };
            let rung_slice = (deadline - now) / div;
            let rung_deadline = if rung_slice.is_zero() {
                deadline
            } else {
                now + rung_slice
            };

            let elig: Vec<usize> = (0..n)
                .filter(|&i| cert_k[i] < k && dd_ub[i] >= k)
                .collect();
            if elig.is_empty() {
                continue;
            }
            let mut rung_timed_out = false;
            solver.set_deadline(Some(rung_deadline));
            // For empty-hint (pure sure-tricks) profiles, certify cold rungs across the whole union
            // in a single symbolic solve before splitting per shape.
            if round == 0 && hints.is_empty() && elig.len() >= 4 && Instant::now() < rung_deadline {
                let bst = build_subset_state(&elig);
                let tx = solver.begin_hint_tx();
                solver.reset_search_limits(Some(node_cap.saturating_mul(2)));
                let bok = solver.can_make_following_hints(&bst, ctx, k);
                solver.finish_hint_tx(tx, bok);
                if bok {
                    for &i in &elig {
                        cert_k[i] = cert_k[i].max(k);
                    }
                    continue;
                }
            }
            // Screen leading shapes with fast concrete DD on escalated rounds so a mixed heavy
            // shape (e.g. a 4-1 break failing `k`) tightens `dd_ub` in ~0.05ms instead of aborting
            // `lead_cap` and fast-skipping a winnable rung.
            let mut lead_pos = 0usize;
            if round >= 1 && node_cap >= 65_536 {
                let dd_c = (node_cap / 4).max(16_384);
                while lead_pos < elig.len() {
                    if Instant::now() >= rung_deadline {
                        rung_timed_out = true;
                        break;
                    }
                    let i = elig[lead_pos];
                    dd_ub[i] = screen_dd_ub(
                        &mut dd_seq,
                        &items[i].2,
                        items[i].1,
                        k,
                        dd_ub[i],
                        dd_c,
                        rung_deadline,
                    );
                    if dd_ub[i] >= k {
                        break;
                    }
                    lead_pos += 1;
                }
            }
            if rung_timed_out {
                any_truncated = true;
                continue;
            }
            if lead_pos >= elig.len() {
                continue;
            }
            let lead_i = elig[lead_pos];
            let lead_cap = node_cap;
            let tx = solver.begin_hint_tx();
            solver.reset_search_limits(Some(lead_cap));
            let lead_won = solver.can_make_following_hints(&items[lead_i].2, ctx, k);
            let lead_aborted = solver.aborted();
            let lead_exact_dead = !lead_won && solver.last_strict_exact_refuted();
            solver.finish_hint_tx(tx, lead_won);
            if lead_won {
                cert_k[lead_i] = k;
            } else if lead_exact_dead {
                dd_ub[lead_i] = dd_ub[lead_i].min(k - 1);
            } else {
                any_truncated = true;
            }
            let wave_slice = &elig[(lead_pos + 1)..];
            if lead_won && wave_slice.len() >= 4 {
                let t_now = Instant::now();
                if t_now >= deadline {
                    break 'escalate;
                }
                if t_now < rung_deadline {
                    run_ro_wave(
                        &mut solver,
                        &mut cert_k,
                        &mut dd_ub,
                        wave_slice,
                        k,
                        lead_cap,
                        rung_deadline,
                    );
                } else {
                    rung_timed_out = true;
                }
            } else if lead_aborted && round <= 2 {
                // Fast-skip to the next lower rung so unmakeable/deep top rungs never starve `< T`!
                continue;
            } else if !hints.is_empty()
                && lead_exact_dead
                && wave_slice.len() >= 4
                && Instant::now() < rung_deadline
            {
                run_ro_wave(
                    &mut solver,
                    &mut cert_k,
                    &mut dd_ub,
                    wave_slice,
                    k,
                    node_cap,
                    rung_deadline,
                );
            }

            if !rung_timed_out {
                let seq_cap = if lead_won { lead_cap } else { node_cap };
                let mut new_seq_wins = 0u32;
                let mut rewave_thresh = 2u32;
                solver.set_deadline(Some(rung_deadline));
                for idx_pos in 0..elig.len() {
                    let i = elig[idx_pos];
                    if cert_k[i] >= k || dd_ub[i] < k {
                        continue;
                    }
                    let t_now = Instant::now();
                    if t_now >= deadline {
                        break 'escalate;
                    }
                    if t_now >= rung_deadline {
                        rung_timed_out = true;
                        break;
                    }
                    if round >= 1 && node_cap >= 65_536 {
                        dd_ub[i] = screen_dd_ub(
                            &mut dd_seq,
                            &items[i].2,
                            items[i].1,
                            k,
                            dd_ub[i],
                            (node_cap / 4).max(16_384),
                            rung_deadline,
                        );
                        if dd_ub[i] < k {
                            continue;
                        }
                    }
                    let tx = solver.begin_hint_tx();
                    solver.reset_search_limits(Some(seq_cap));
                    let ok = solver.can_make_following_hints(&items[i].2, ctx, k);
                    let exact_dead = !ok && solver.last_strict_exact_refuted();
                    solver.finish_hint_tx(tx, ok);
                    if ok {
                        cert_k[i] = k;
                        new_seq_wins += 1;
                        // Newly committed empty-slot hints often unlock 50-150 remaining sibling
                        // shapes simultaneously; harvest them in parallel with geometric backoff!
                        if new_seq_wins >= rewave_thresh && Instant::now() < rung_deadline {
                            let rem_wave: Vec<usize> = elig[(idx_pos + 1)..]
                                .iter()
                                .copied()
                                .filter(|&j| cert_k[j] < k && dd_ub[j] >= k)
                                .collect();
                            if rem_wave.len() >= 8 {
                                run_ro_wave(
                                    &mut solver,
                                    &mut cert_k,
                                    &mut dd_ub,
                                    &rem_wave,
                                    k,
                                    seq_cap,
                                    rung_deadline,
                                );
                                solver.set_deadline(Some(rung_deadline));
                            }
                            new_seq_wins = 0;
                            rewave_thresh = rewave_thresh.saturating_mul(2);
                        }
                    } else if exact_dead {
                        dd_ub[i] = dd_ub[i].min(k - 1);
                    } else {
                        any_truncated = true;
                    }
                }
            }
            if rung_timed_out {
                any_truncated = true;
            }
        }

        if !any_truncated || node_cap > u64::MAX / 4 {
            break;
        }
        round += 1;
        node_cap = node_cap.saturating_mul(4);
    }
    solver.set_deadline(None);

    for (i, &(_, si, _)) in items.iter().enumerate() {
        let ck = cert_k[i];
        let uk = dd_ub[i].max(ck);
        for slot in &mut out[lo as usize..=ck as usize] {
            slot.set(si);
        }
        for slot in &mut poss[lo as usize..=uk as usize] {
            slot.set(si);
        }
    }
    (out, poss, solver)
}

/// Exact zero-fusion overtrick certifier across 100% of a pinned `after_states` union.
///
/// Finds the highest `k ∈ target..=k_max.min(13)` such that a single universal public strategy
/// `σ*` strictly extending `hints` (and consistent across public shape hull `hull`) wins `>= k`
/// tricks on every layout of every state in `after_states`, returning `0` if none is certified
/// before `deadline`. Never mutates `hints` or caller state; smoothly escalates budgets with no
/// fixed node cap; deterministic across runs and thread counts.
#[cfg(not(target_arch = "wasm32"))]
pub fn certify_following_hints_combo_top(
    after_states: &[State],
    hull: ShapeSet,
    ctx: &RootContext,
    hints: &[(u64, Card)],
    target: u8,
    k_max: u8,
    deadline: std::time::Instant,
) -> u8 {
    certify_following_hints_combo_top_with_solver(
        after_states,
        hull,
        ctx,
        hints,
        target,
        k_max,
        deadline,
    )
    .0
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn certify_following_hints_combo_top_with_solver(
    after_states: &[State],
    hull: ShapeSet,
    ctx: &RootContext,
    hints: &[(u64, Card)],
    target: u8,
    k_max: u8,
    deadline: std::time::Instant,
) -> (u8, Solver) {
    use std::time::Instant;

    let mut solver = Solver::new(crate::solver::SolveConfig {
        tt_mb: 2,
        max_nodes: None,
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let hi_req = k_max.min(13);
    if target > hi_req || after_states.is_empty() {
        return (0, solver);
    }

    // Compress flat branches by pin signature (keeping wide same-pin states merged so whole-combo
    // cashouts certify in 1 call instead of 200!), sorted in deterministic MRV order.
    let mut raw: Vec<State> = Vec::with_capacity(after_states.len());
    let mut eff_hull = hull;
    for st in after_states {
        if st.has_cond() {
            let (b1, b2) = st.split_cond_branches(ctx);
            for b in [b1, b2] {
                if !b.valid_shapes.is_empty() {
                    eff_hull = eff_hull.or(b.valid_shapes);
                    raw.push(b);
                }
            }
        } else if !st.valid_shapes.is_empty() {
            eff_hull = eff_hull.or(st.valid_shapes);
            raw.push(*st);
        }
    }
    compress_union_states(&mut raw);
    let mut flat: Vec<(u128, usize, State)> = Vec::with_capacity(raw.len());
    for (idx, mut st) in raw.into_iter().enumerate() {
        st.propagate_forced_pins(ctx);
        let w = crate::count::count_layouts(&st, ctx);
        if w > 0 {
            flat.push((w, idx, st));
        }
    }
    if flat.is_empty() {
        return (0, solver);
    }
    flat.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let min_floor = flat.iter().map(|x| x.2.tricks_ns).min().unwrap_or(0);
    let mut hi = flat
        .iter()
        .map(|x| x.2.tricks_ns.saturating_add(x.2.remaining_tricks_ctx(ctx)))
        .min()
        .unwrap_or(0)
        .min(hi_req);
    solver.enable_strict_profile(eff_hull, hints);
    if hi < target {
        return (0, solver);
    }
    if hi <= min_floor {
        return (hi, solver);
    }
    let best_trivial = if min_floor >= target { min_floor } else { 0 };
    let lo = target.max(min_floor.saturating_add(1));

    // Fast deadline-safe concrete DD upper-bound check across every union branch (sampling both
    // the tightest and last shape of each multi-shape branch so impossible overtricks drop in <1ms).
    let mut dd = crate::dd::DdSolver::new(1);
    let dd_refutes_k = |dd: &mut crate::dd::DdSolver, k: u8, dd_cap: u64, dl: Instant| -> bool {
        for &(_, _, ref st) in &flat {
            let mut probes: [Option<State>; 2] = [Some(*st), None];
            if let Some(si_last) = st.valid_shapes.iter_ones().last() {
                let mut one = ShapeSet::EMPTY;
                one.set(si_last);
                let mut s_last = *st;
                s_last.valid_shapes = one;
                s_last.propagate_forced_pins(ctx);
                if s_last.valid_shapes != st.valid_shapes {
                    probes[1] = Some(s_last);
                }
            }
            for pst in probes.into_iter().flatten() {
                let shared = crate::exact_oracle::SharedState::from_state(&pst, ctx);
                for (ew, ww) in crate::exact_oracle::extract_up_to_two_witnesses(&pst, ctx) {
                    let rem_us = dl.saturating_duration_since(Instant::now()).as_micros() / 32;
                    if rem_us == 0 {
                        return false;
                    }
                    let eff = dd_cap.min(rem_us.min(u64::MAX as u128) as u64);
                    let dd_st = shared.to_dd_state(ew, ww);
                    dd.reset_search_limits(Some(eff));
                    let (ok, _) = dd.can_make(&dd_st, k);
                    if !dd.aborted() && !ok {
                        return true;
                    }
                }
            }
        }
        false
    };

    let total_shapes: usize = flat
        .iter()
        .map(|x| x.2.valid_shapes.count_ones() as usize)
        .sum();
    let mut units: Option<Vec<State>> = None;
    let mut unit_idxs: Vec<usize> = Vec::new();

    // Anytime ascending certification (`cur_lo..=hi`): confirms `target` (or `target + 1`) first
    // so proven overtricks are banked immediately even on tight deadlines, and stops the instant
    // any rung `k` is refuted (killing `k..=hi` in a single check!). Each rung rolls back cleanly
    // before attempting `k + 1` (and preserves the winning `σ*` for `best_k`).
    let mut best_k = best_trivial;
    let mut best_solver: Option<Solver> = None;
    let mut cur_lo = lo;
    let mut per_state_cap: u64 = 65_536;
    let mut round: u32 = 0;
    while cur_lo <= hi && Instant::now() < deadline {
        let mut any_truncated = false;
        let mut k = cur_lo;
        while k <= hi && Instant::now() < deadline {
            let dd_cap = if round == 0 {
                4_096
            } else {
                (per_state_cap / 4).max(16_384)
            };
            if dd_refutes_k(&mut dd, k, dd_cap, deadline) {
                hi = k - 1;
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let rem_c = (hi - k + 1) as u32;
            let k_slice = (deadline - now) / rem_c.max(1);
            let k_dl = if k_slice.is_zero() {
                deadline
            } else {
                now + k_slice
            };
            solver.set_deadline(Some(k_dl));

            // 1. Fast compressed whole-branch pass (certifies pure cashout & tight pinned unions
            //    in <1ms without splitting shapes).
            if round == 0 || total_shapes <= flat.len() {
                let comp_cap = if total_shapes > flat.len() {
                    8_192
                } else {
                    per_state_cap
                };
                let grp = solver.begin_strict_group();
                let mut all_ok = true;
                let mut refuted = false;
                for &(_, _, ref st) in &flat {
                    if Instant::now() >= k_dl {
                        all_ok = false;
                        break;
                    }
                    solver.reset_search_limits(Some(comp_cap));
                    if !solver.can_make_following_hints(st, ctx, k) {
                        all_ok = false;
                        if solver.last_strict_exact_refuted() {
                            refuted = true;
                        }
                        break;
                    }
                }
                if all_ok {
                    solver.finish_strict_group(grp, true);
                    best_k = k;
                    cur_lo = k + 1;
                    if cur_lo > hi {
                        solver.set_deadline(None);
                        return (best_k, solver);
                    }
                    let mut next_sv = Solver::new(crate::solver::SolveConfig {
                        tt_mb: 2,
                        max_nodes: None,
                        use_quick_tricks: true,
                        use_dd_upper_bound: true,
                    });
                    next_sv.enable_strict_profile(eff_hull, hints);
                    best_solver = Some(std::mem::replace(&mut solver, next_sv));
                    k += 1;
                    continue;
                }
                solver.finish_strict_group(grp, false);
                if refuted {
                    hi = k - 1;
                    break;
                }
                if total_shapes <= flat.len() {
                    any_truncated = true;
                    k += 1;
                    continue;
                }
            }

            // 2. Atomic per-shape parallel read-only wave + sequential straggler completion inside
            //    a single `begin_strict_group` transaction (zero-fusion across all branches & shapes).
            let us = units.get_or_insert_with(|| {
                let mut v = Vec::with_capacity(total_shapes);
                for &(_, _, ref st) in &flat {
                    if st.valid_shapes.count_ones() <= 1 {
                        v.push(*st);
                        continue;
                    }
                    let mut sub: Vec<(u128, usize, State)> = Vec::new();
                    for si in st.valid_shapes.iter_ones() {
                        let mut one = ShapeSet::EMPTY;
                        one.set(si);
                        let mut s1 = *st;
                        s1.valid_shapes = one;
                        s1.propagate_forced_pins(ctx);
                        let w = crate::count::count_layouts(&s1, ctx);
                        if w > 0 {
                            sub.push((w, si, s1));
                        }
                    }
                    sub.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for (_, _, s1) in sub {
                        v.push(s1);
                    }
                }
                unit_idxs = (0..v.len()).collect();
                v
            });
            let nu = us.len();
            if nu == 0 {
                break;
            }
            let grp = solver.begin_strict_group();
            let mut passed = vec![false; nu];
            let mut refuted = false;
            let mut truncated = false;
            if !hints.is_empty() && nu >= 4 && Instant::now() < k_dl {
                run_strict_ro_wave(
                    &mut solver,
                    |u| us[u],
                    &unit_idxs,
                    ctx,
                    k,
                    per_state_cap,
                    k_dl,
                    k_dl,
                    |u, made, in_dead| {
                        if made {
                            passed[u] = true;
                            true
                        } else if in_dead {
                            refuted = true;
                            false
                        } else {
                            true
                        }
                    },
                );
            }
            let mut new_wins = 0u32;
            let mut rewave_at = 1u32;
            if !refuted {
                for u in 0..nu {
                    if passed[u] {
                        continue;
                    }
                    if Instant::now() >= k_dl {
                        truncated = true;
                        break;
                    }
                    solver.reset_search_limits(Some(per_state_cap));
                    if solver.can_make_following_hints(&us[u], ctx, k) {
                        passed[u] = true;
                        new_wins += 1;
                        if new_wins >= rewave_at && Instant::now() < k_dl {
                            let rem_u: Vec<usize> =
                                ((u + 1)..nu).filter(|&j| !passed[j]).collect();
                            if rem_u.len() >= 8 {
                                run_strict_ro_wave(
                                    &mut solver,
                                    |j| us[j],
                                    &rem_u,
                                    ctx,
                                    k,
                                    per_state_cap,
                                    k_dl,
                                    k_dl,
                                    |j, made, in_dead| {
                                        if made {
                                            passed[j] = true;
                                            true
                                        } else if in_dead {
                                            refuted = true;
                                            false
                                        } else {
                                            true
                                        }
                                    },
                                );
                                solver.set_deadline(Some(k_dl));
                                if refuted {
                                    break;
                                }
                            }
                            new_wins = 0;
                            rewave_at = rewave_at.saturating_mul(2);
                        }
                    } else {
                        if solver.last_strict_exact_refuted() {
                            refuted = true;
                        } else {
                            truncated = true;
                        }
                        break;
                    }
                }
            }
            if !refuted && !truncated && passed.iter().all(|&p| p) {
                solver.finish_strict_group(grp, true);
                best_k = k;
                cur_lo = k + 1;
                if cur_lo > hi {
                    solver.set_deadline(None);
                    return (best_k, solver);
                }
                let mut next_sv = Solver::new(crate::solver::SolveConfig {
                    tt_mb: 2,
                    max_nodes: None,
                    use_quick_tricks: true,
                    use_dd_upper_bound: true,
                });
                next_sv.enable_strict_profile(eff_hull, hints);
                best_solver = Some(std::mem::replace(&mut solver, next_sv));
                k += 1;
                continue;
            }
            solver.finish_strict_group(grp, false);
            if refuted {
                hi = k - 1;
                break;
            }
            // If `k` couldn't certify yet at `per_state_cap`, don't waste this round on harder `k+1`.
            any_truncated = true;
            break;
        }
        if !any_truncated || per_state_cap > u64::MAX / 4 {
            break;
        }
        round += 1;
        per_state_cap = per_state_cap.saturating_mul(4);
    }
    solver.set_deadline(None);
    (best_k, best_solver.unwrap_or(solver))
}

pub(crate) fn can_make_union_following_hints_nodes(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
) -> (bool, u64) {
    can_make_union_following_hints_impl(states, ctx, target, solver, node_budget, true)
}

pub(crate) fn can_make_union_following_hints_no_strict(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
) -> (bool, u64) {
    can_make_union_following_hints_impl(states, ctx, target, solver, node_budget, false)
}

fn can_make_union_following_hints_impl(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
    run_strict_precheck: bool,
) -> (bool, u64) {
    let mut initial: Vec<State> = states
        .iter()
        .copied()
        .filter(|s| !s.valid_shapes.is_empty())
        .collect();
    if initial.is_empty() {
        return (true, 0);
    }
    compress_union_states(&mut initial);
    if initial.len() == 1 {
        solver.reset_search_limits(Some(node_budget));
        let ok = solver.can_make_following_hints(&initial[0], ctx, target);
        return (ok, solver.nodes());
    }
    if let Some(cond_st) = try_build_native_cond_union(&initial, ctx) {
        solver.reset_search_limits(Some(node_budget));
        let ok = solver.can_make_following_hints(&cond_st, ctx, target);
        return (ok, solver.nodes());
    }
    solver.ensure_union_ctx(ctx);
    let mut nodes = 0u64;
    if run_strict_precheck && initial.len() >= 2 && !solver.hint_tt_is_empty() {
        let mut hull = ShapeSet::EMPTY;
        for s in &initial {
            hull = hull.or(s.valid_shapes);
        }
        let (s_ok, s_nodes) = can_make_union_strict_hints_with_hull(
            &initial,
            hull,
            ctx,
            target,
            solver,
            (node_budget / 2).max(50_000),
        );
        nodes = nodes.saturating_add(s_nodes);
        if s_ok {
            return (true, nodes);
        }
        if initial.len() >= 3 && solver.use_quick_tricks() && nodes < node_budget {
            let ext_cap = (node_budget / 3).min(node_budget.saturating_sub(nodes));
            if ext_cap >= 16_000 {
                match extend_strict_hints_mrv_order(
                    &initial,
                    hull,
                    &[],
                    ctx,
                    target,
                    solver,
                    ext_cap,
                ) {
                    Ok(e_nodes) => return (true, nodes.saturating_add(e_nodes)),
                    Err((_, e_nodes)) => nodes = nodes.saturating_add(e_nodes),
                }
            }
        }
    }
    let mut memo: FastHashMap<UnionMemoKey<'static>, bool> = FastHashMap::default();
    let mut pending_hints: Vec<(u64, Card)> = Vec::new();
    let mut decl_killers: [[Option<Card>; 2]; 52] = [[None; 2]; 52];
    let hint_tx = solver.begin_hint_tx();
    let prev_commit = solver.set_commit_multi_follow_hints();
    let root_tricks = initial.first().map_or(0, |s| s.tricks_played);
    let end = initial.len();
    let mut arena = initial;
    arena.reserve(end.saturating_mul(24));
    let res = can_make_union_inner(
        &mut arena,
        0,
        end,
        ctx,
        target,
        root_tricks,
        0,
        solver,
        node_budget,
        &mut nodes,
        &mut memo,
        &mut pending_hints,
        &mut decl_killers,
        true,
    );
    solver.restore_commit_follow_hints(prev_commit);
    let ok = res == Some(true);
    if ok {
        solver.commit_unanimous_empty_hints(&mut pending_hints);
    }
    solver.finish_hint_tx(hint_tx, ok);
    (ok, nodes)
}

/// Trick-start transposition-cache probe and sound TT / quick-tricks / DD-witness pruning for
/// `can_make_union_inner`, outlined so mid-trick recursive frames stay compact.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn union_trick_start_check(
    states: &[State],
    s0: &State,
    rem: u8,
    need_rem: u8,
    player: Player,
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    node_budget: u64,
    nodes: &mut u64,
    memo: &FastHashMap<UnionMemoKey<'static>, bool>,
    pending_hints: &mut Vec<(u64, Card)>,
    follow_hints_only: bool,
    decl_key: &mut Option<u64>,
    decl_hint: &mut Option<Card>,
    out_memo: &mut Option<(UnionMemoKey<'static>, [u16; 4])>,
) -> Option<bool> {
    let mut parts_inline: [UnionKeyPart; 8] = [([0u64; 4], ShapeSet::EMPTY); 8];
    let mut parts_overflow: Vec<UnionKeyPart> = Vec::new();
    let mut state_ros_inline = [[0u64; 4]; 16];
    let mut state_ros_len = 0usize;
    let mut state_ros_overflow: Vec<[u64; 4]> = Vec::new();
    let mut memo_key: Option<UnionMemoKey<'_>> = None;
    let mut live_for_memo = [0u16; 4];

    if states.iter().all(|st| !st.has_cond()) {
        let opp0 = [
            s0.pinned_e[0] | s0.pinned_w[0] | s0.floating[0],
            s0.pinned_e[1] | s0.pinned_w[1] | s0.floating[1],
            s0.pinned_e[2] | s0.pinned_w[2] | s0.floating[2],
            s0.pinned_e[3] | s0.pinned_w[3] | s0.floating[3],
        ];
        let (base_ro, lv) = crate::tt::encode_rel_owners(&s0.ns_cards, &[0; 4], &[0; 4], &opp0);
        live_for_memo = lv;
        let n_st = states.len();
        if n_st > 8 {
            parts_overflow.reserve(n_st);
        }
        if n_st > 16 {
            state_ros_overflow.reserve(n_st);
        }
        for (si, st) in states.iter().enumerate() {
            let ro =
                crate::tt::patch_rel_owners_pins(&base_ro, &lv, &st.pinned_e, &st.pinned_w);
            if n_st <= 16 {
                state_ros_inline[si] = ro;
                state_ros_len = n_st;
            } else {
                state_ros_overflow.push(ro);
            }
            if n_st <= 8 {
                parts_inline[si] = (ro, st.valid_shapes);
            } else {
                parts_overflow.push((ro, st.valid_shapes));
            }
        }
        let parts_slice: &[UnionKeyPart] = if n_st <= 8 {
            let sl = &mut parts_inline[..n_st];
            if n_st == 2 {
                if (sl[1].0, sl[1].1 .0) < (sl[0].0, sl[0].1 .0) {
                    sl.swap(0, 1);
                }
            } else if n_st > 2 {
                sl.sort_unstable_by_key(|p| (p.0, p.1 .0));
            }
            sl
        } else {
            parts_overflow.sort_unstable_by_key(|p| (p.0, p.1 .0));
            &parts_overflow
        };
        let key = UnionMemoKey::new_borrowed(
            s0.lead,
            s0.played_e,
            [
                lv[0].count_ones() as u8,
                lv[1].count_ones() as u8,
                lv[2].count_ones() as u8,
                lv[3].count_ones() as u8,
            ],
            need_rem,
            parts_slice,
        );
        if let Some((cached, best_rel)) = solver.probe_union_cache(&key) {
            if cached {
                if let Some((su, rel_idx)) = best_rel {
                    let mut m = lv[su as usize];
                    let mut k = 0u8;
                    while m != 0 {
                        let r = top_rank(m);
                        if k == rel_idx {
                            pending_hints.push((
                                crate::solver::public_strategy_key(s0, ctx.trump),
                                Card::new(Suit::from_usize(su as usize), r),
                            ));
                            break;
                        }
                        m &= !(1u16 << r);
                        k += 1;
                    }
                }
            }
            return Some(cached);
        }
        let borrowed_memo: &FastHashMap<UnionMemoKey<'_>, bool> = memo;
        if let Some(&cached) = borrowed_memo.get(&key) {
            return Some(cached);
        }
        memo_key = Some(key);
    }

    if rem >= 3 {
        let ros_slice: &[[u64; 4]] = if state_ros_len > 0 {
            &state_ros_inline[..state_ros_len]
        } else {
            &state_ros_overflow
        };
        for (si, st) in states.iter().enumerate() {
            if solver.probe_tt_proven_loss_with_ro(st, ros_slice.get(si), target) {
                if let Some(key) = memo_key {
                    solver.store_union_cache(key.into_owned(), false, None);
                }
                return Some(false);
            }
        }
    }

    let union_hull = || -> State {
        let mut hull = *s0;
        let mut common_pe = [!0u16; 4];
        let mut common_pw = [!0u16; 4];
        let mut shapes = ShapeSet::EMPTY;
        for st in states {
            shapes = shapes.or(st.valid_shapes);
            let has_c = st.has_cond();
            for s in 0..4 {
                common_pe[s] &= st.pinned_e[s];
                common_pw[s] &= st.pinned_w[s];
                if has_c {
                    common_pe[s] &= st.alt_e[s];
                    common_pw[s] &= st.alt_w[s];
                }
            }
        }
        let opp0 = [
            s0.pinned_e[0] | s0.pinned_w[0] | s0.floating[0],
            s0.pinned_e[1] | s0.pinned_w[1] | s0.floating[1],
            s0.pinned_e[2] | s0.pinned_w[2] | s0.floating[2],
            s0.pinned_e[3] | s0.pinned_w[3] | s0.floating[3],
        ];
        hull.pinned_e = common_pe;
        hull.pinned_w = common_pw;
        hull.floating = [
            opp0[0] & !(common_pe[0] | common_pw[0]),
            opp0[1] & !(common_pe[1] | common_pw[1]),
            opp0[2] & !(common_pe[2] | common_pw[2]),
            opp0[3] & !(common_pe[3] | common_pw[3]),
        ];
        hull.valid_shapes = shapes;
        hull.cond_shapes = ShapeSet::EMPTY;
        hull.alt_e = [0; 4];
        hull.alt_w = [0; 4];
        hull.cond_e = [0; 4];
        hull.cond_w = [0; 4];
        hull
    };

    if ctx.trump.is_some() && solver.use_quick_tricks() {
        let need_ew = rem - need_rem + 1;
        if states
            .iter()
            .any(|st| crate::solver::opp_trump_tricks_refute(st, ctx, need_ew).is_some())
        {
            if let Some(key) = memo_key {
                solver.store_union_cache(key.into_owned(), false, None);
            }
            return Some(false);
        }
    }
    if s0.lead.is_declarer_side() {
        if need_rem == rem && crate::solver::declarer_must_lose_first_trick(s0, ctx).is_some() {
            if let Some(key) = memo_key {
                solver.store_union_cache(key.into_owned(), false, None);
            }
            return Some(false);
        }
        let may_qt = if ctx.trump.is_some() {
            true
        } else {
            let mut ub = 0u32;
            for s in 0..4 {
                let n0 = s0.ns_cards[0][s];
                let n1 = s0.ns_cards[1][s];
                let ns = n0 | n1;
                if ns == 0 {
                    continue;
                }
                let opp = s0.pinned_e[s] | s0.pinned_w[s] | s0.floating[s];
                if opp == 0
                    || ns > opp
                    || ((s0.pinned_e[s] | s0.pinned_w[s]) & (1u16 << top_rank(opp))) != 0
                {
                    ub += n0.count_ones().max(n1.count_ones());
                }
            }
            ub >= need_rem as u32
        };
        if may_qt && crate::quick_tricks::quick_tricks_ns_makes(&union_hull(), ctx, need_rem).is_some()
        {
            if let Some(key) = memo_key {
                solver.store_union_cache(key.into_owned(), true, None);
            }
            return Some(true);
        }
        if rem >= 3 && need_rem < rem {
            for st in states {
                if crate::quick_tricks::ew_stop_cashout_with_ranks(st, ctx, need_rem).is_some() {
                    if let Some(key) = memo_key {
                        solver.store_union_cache(key.into_owned(), false, None);
                    }
                    return Some(false);
                }
            }
        }
    } else {
        let need_ew = rem - need_rem + 1;
        for st in states {
            if crate::quick_tricks::quick_tricks_ew_makes(st, ctx, need_ew).is_some() {
                if let Some(key) = memo_key {
                    solver.store_union_cache(key.into_owned(), false, None);
                }
                return Some(false);
            }
        }
        if rem >= 3
            && crate::quick_tricks::ns_stop_cashout_with_ranks(&union_hull(), ctx, need_rem)
                .is_some()
        {
            if let Some(key) = memo_key {
                solver.store_union_cache(key.into_owned(), true, None);
            }
            return Some(true);
        }
    }

    if follow_hints_only && player.is_declarer_side() && !solver.hint_tt_is_empty() {
        let k = crate::solver::public_strategy_key(s0, ctx.trump);
        *decl_key = Some(k);
        *decl_hint = solver.probe_strategy_hint_key(k);
    }
    let skip_dd_for_locked_hint = follow_hints_only
        && s0.lead.is_declarer_side()
        && decl_hint.is_some_and(|h| (s0.ns_cards[player.ns_index()][h.suit_idx()] & h.bit()) != 0);
    if !skip_dd_for_locked_hint
        && rem >= 4
        && states.len() >= 2
        && node_budget.saturating_sub(*nodes) >= 16_000
    {
        let rem_nodes = node_budget.saturating_sub(*nodes);
        let max_dd_total = 18_000u64.min(rem_nodes / 3);
        let per_st_cap = if states.len() <= 2 { 10_000u64 } else { 6_000u64 };
        let mut dd_spent = 0u64;
        let last_i = states.len() - 1;
        for idx_s in std::iter::once(0)
            .chain(std::iter::once(last_i))
            .chain((1..last_i).rev())
        {
            if dd_spent >= max_dd_total {
                break;
            }
            let w_cap = per_st_cap.min(max_dd_total - dd_spent);
            if w_cap < 512 {
                break;
            }
            let (dead, used) = solver.dd_witness_fails(&states[idx_s], ctx, target, w_cap);
            *nodes = nodes.saturating_add(used);
            dd_spent = dd_spent.saturating_add(used);
            if dead {
                if let Some(key) = memo_key {
                    solver.store_union_cache(key.into_owned(), false, None);
                }
                return Some(false);
            }
        }
    }

    if let Some(key) = memo_key {
        *out_memo = Some((key.into_owned(), live_for_memo));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn can_make_union_inner(
    arena: &mut Vec<State>,
    start: usize,
    end: usize,
    ctx: &RootContext,
    target: u8,
    root_tricks: u8,
    or_depth: u8,
    solver: &mut Solver,
    node_budget: u64,
    nodes: &mut u64,
    memo: &mut FastHashMap<UnionMemoKey<'static>, bool>,
    pending_hints: &mut Vec<(u64, Card)>,
    decl_killers: &mut [[Option<Card>; 2]; 52],
    follow_hints_only: bool,
) -> Option<bool> {
    if start >= end {
        return Some(true);
    }
    let s0 = arena[start];
    if s0.tricks_ns >= target {
        return Some(true);
    }
    let rem = s0.remaining_tricks();
    if s0.tricks_ns + rem < target {
        return Some(false);
    }
    if *nodes >= node_budget || ((*nodes & 0x3F) == 0 && solver.deadline_reached()) {
        return None;
    }
    *nodes += 1;
    let states = &arena[start..end];

    // Single-state base case: hand off directly to `Solver::can_make` (warm TT + DdSolver).
    // When `follow_hints_only` is true, try `can_make_following_hints` first (~0.5ms), and if
    // the newly-separated branch isn't in `hint_tt` yet, fall back to full `Solver::can_make`!
    // 100% sound (only 1 state remains consistent with observed play, so zero strategy fusion)
    // and automatically populates `hint_tt` for the new branch (e.g. ♦Q finesse after ♥4-2!).
    // 1- and 2-state base case: hand off directly to native `Solver::can_make` (full 16MB
    // winning-ranks `PartitionTT` + defender equivalence collapsing + 2-branch conditional state!).
    // 100% sound (zero strategy fusion) because `states` is the complete remaining belief set on
    // this observed public branch, and `State::with_two_branch_union` is exact for any 2 plain states.
    let native_base = if states.len() == 1 {
        Some(states[0])
    } else if states.len() == 2 {
        try_build_native_cond_union(states, ctx)
    } else {
        None
    };
    if let Some(base_st) = native_base {
        let rem_b = node_budget.saturating_sub(*nodes).max(1);
        solver.reset_search_limits(Some(rem_b));
        let ok = if follow_hints_only {
            let h_ok = solver.can_make_following_hints(&base_st, ctx, target);
            *nodes = nodes.saturating_add(solver.nodes());
            if h_ok {
                true
            } else if solver.aborted() {
                return None;
            } else if !solver.last_hint_restricted() {
                false
            } else if states.len() == 1 {
                let rem_b2 = node_budget.saturating_sub(*nodes);
                if rem_b2 == 0 {
                    return None;
                }
                solver.reset_search_limits(Some(rem_b2));
                let full_ok = solver.can_make(&base_st, ctx, target).0;
                *nodes = nodes.saturating_add(solver.nodes());
                if solver.aborted() {
                    return None;
                }
                full_ok
            } else {
                false
            }
        } else {
            let full_ok = solver.can_make(&base_st, ctx, target).0;
            *nodes = nodes.saturating_add(solver.nodes());
            if solver.aborted() {
                return None;
            }
            full_ok
        };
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

    let need_rem = target - s0.tricks_ns;
    let player = s0.current_player();

    // Defer `public_strategy_key` past TT/QT/DD cutoffs and skip probing when `solver.hints` is empty.
    let mut decl_key: Option<u64> = None;
    let mut decl_hint: Option<Card> = None;
    let mut memo_key: Option<(UnionMemoKey<'static>, [u16; 4])> = None;

    if s0.trick_len == 0 && rem >= 2 {
        if let Some(outcome) = union_trick_start_check(
            states,
            &s0,
            rem,
            need_rem,
            player,
            ctx,
            target,
            solver,
            node_budget,
            nodes,
            memo,
            pending_hints,
            follow_hints_only,
            &mut decl_key,
            &mut decl_hint,
            &mut memo_key,
        ) {
            return Some(outcome);
        }
    }

    let mut chosen_decl_card: Option<Card> = None;
    let ply = ((s0.tricks_played as usize) * 4 + (s0.trick_len as usize)).min(51);
    let res = if player.is_declarer_side() {
        // Forced single-card follow fast path: skip `MoveBuf`, hint probe, ordering, and hint tx.
        if s0.trick_len > 0 {
            let ls = s0.trick_cards[0].suit_idx();
            let m = s0.ns_cards[player.ns_index()][ls];
            if m != 0 && (m & (m - 1)) == 0 {
                let c = Card::new(Suit::from_usize(ls), m.trailing_zeros() as u8);
                let c_start = arena.len();
                arena.reserve(end - start);
                for idx in start..end {
                    let ns = arena[idx].apply_declarer_card_unchecked(ctx, c);
                    arena.push(ns);
                }
                let c_end = arena.len();
                let r = can_make_union_inner(
                    arena,
                    c_start,
                    c_end,
                    ctx,
                    target,
                    root_tricks,
                    or_depth,
                    solver,
                    node_budget,
                    nodes,
                    memo,
                    pending_hints,
                    decl_killers,
                    follow_hints_only,
                );
                arena.truncate(c_start);
                return r;
            }
        }
        // Declarer OR node: must play the EXACT SAME card across all active `states[i]`.
        if decl_key.is_none() && !solver.hint_tt_is_empty() {
            let k = crate::solver::public_strategy_key(&s0, ctx.trump);
            decl_key = Some(k);
            decl_hint = solver.probe_strategy_hint_key(k);
        }
        let mut moves = crate::state::MoveBuf::new();
        let hint = decl_hint;
        let mut locked_single = false;
        if follow_hints_only {
            if let Some(h) = hint {
                let hand = s0.ns_cards[player.ns_index()];
                let hs = h.suit_idx();
                let led = s0.led_suit();
                if (hand[hs] & h.bit()) != 0
                    && led.is_none_or(|ls| ls.index() == hs || hand[ls.index()] == 0)
                {
                    moves.push(h);
                    locked_single = true;
                }
            }
        }
        if !locked_single {
            s0.legal_moves_equiv_buf(ctx, &mut moves);
            if s0.trick_len > 0
                && moves.len() >= 2
                && need_rem.saturating_add(1) >= rem
                && !follow_hints_only
                && solver.use_quick_tricks()
            {
                crate::solver::prune_zero_slack_declarer_moves_no_runs(
                    &s0,
                    ctx,
                    need_rem == rem,
                    &mut moves,
                );
                if moves.is_empty() {
                    return Some(false);
                }
            }
        }
        // Replace `hint_slice` loading with commutative overlay loading so `coarse` hints are
        // 100% invariant to caller slice ordering as well.
        let order_hint =
            hint.or_else(|| decl_key.and_then(|k| solver.probe_coarse_hint_key(k)));
        if moves.len() > 1 {
            solver.order_moves(&s0, ctx, ply, order_hint, &mut moves);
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
        }

        // Fair-budget search at the top 2 tricks (`tricks_played <= root_tricks + 1`) AND
        // escalating iterative-deepening slices (`2K -> 8K -> 32K -> ... -> rem_total`) at the
        // first 2 unhinted declarer OR-nodes (`or_depth <= 1`) of high-budget `follow_hints_only`
        // calls — prevents a single slow unhinted branch from starving a fast winning sibling even
        // when `node_budget` is `u64::MAX`, without O(2^depth) re-search blowup deeper in the tree!
        let rem_total = node_budget.saturating_sub(*nodes);
        let use_follow_id = follow_hints_only
            && or_depth <= 2
            && moves.len() >= 2
            && node_budget >= 1_500_000
            && rem_total >= 16_384;
        let use_two_pass = !use_follow_id
            && moves.len() >= 2
            && rem_total >= 4_000
            && s0.tricks_played <= root_tricks.saturating_add(1);
        let next_or_depth = if moves.len() >= 2 {
            or_depth.saturating_add(1)
        } else {
            or_depth
        };
        let mut follow_slice: u64 = if or_depth == 0 { 2_048 } else { 1_024 };
        let pass1_slice = if use_follow_id {
            follow_slice.min(rem_total)
        } else if use_two_pass {
            (rem_total / (moves.len() as u64)).max(2_000)
        } else {
            rem_total
        };

        let mut aborted_moves = crate::state::MoveBuf::new();
        let mut found = false;
        let n_cur = end - start;

        for &c in &*moves {
            if *nodes >= node_budget || solver.deadline_reached() {
                aborted_moves.push(c);
                continue;
            }
            // All active states share identical public `ns_cards` and `trick_cards`, and every `c`
            // is legal for `s0` (re-verified when injected from `hint_tt`), so apply unchecked into
            // the shared `arena` with zero heap allocation.
            let c_start = arena.len();
            arena.reserve(n_cur);
            for idx in start..end {
                let ns = arena[idx].apply_declarer_card_unchecked(ctx, c);
                arena.push(ns);
            }
            let c_end = arena.len();
            // Declarer moves never alter pins or `valid_shapes`, so `c_start..c_end` stays compressed.
            let child_budget = if use_follow_id || use_two_pass {
                (*nodes).saturating_add(pass1_slice).min(node_budget)
            } else {
                node_budget
            };
            let hint_mark = pending_hints.len();
            let child_tx = solver.begin_hint_tx();
            let child_res = can_make_union_inner(
                arena,
                c_start,
                c_end,
                ctx,
                target,
                root_tricks,
                next_or_depth,
                solver,
                child_budget,
                nodes,
                memo,
                pending_hints,
                decl_killers,
                follow_hints_only,
            );
            arena.truncate(c_start);
            match child_res {
                Some(true) => {
                    solver.finish_hint_tx(child_tx, true);
                    if decl_killers[ply][0] != Some(c) {
                        decl_killers[ply][1] = decl_killers[ply][0];
                        decl_killers[ply][0] = Some(c);
                    }
                    let k = *decl_key.get_or_insert_with(|| {
                        crate::solver::public_strategy_key(&s0, ctx.trump)
                    });
                    pending_hints.push((k, c));
                    chosen_decl_card = Some(c);
                    found = true;
                    break;
                }
                Some(false) => {
                    let mutated = solver.hint_tx_mutated(child_tx);
                    solver.finish_hint_tx(child_tx, false);
                    if follow_hints_only && mutated {
                        memo.clear();
                    }
                    pending_hints.truncate(hint_mark);
                }
                None => {
                    let mutated = solver.hint_tx_mutated(child_tx);
                    solver.finish_hint_tx(child_tx, false);
                    if follow_hints_only && mutated {
                        memo.clear();
                    }
                    pending_hints.truncate(hint_mark);
                    aborted_moves.push(c);
                }
            }
        }

        // Escalating retry passes: for `use_follow_id`, quadruple `follow_slice` across surviving
        // moves until one wins, all are refuted, or `node_budget` is exhausted; for `use_two_pass`,
        // run one fair-share second pass over the remaining budget.
        let mut saw_abort = !aborted_moves.is_empty();
        if !found
            && use_follow_id
            && !aborted_moves.is_empty()
            && *nodes < node_budget
            && !solver.deadline_reached()
        {
            while !found
                && !aborted_moves.is_empty()
                && *nodes < node_budget
                && !solver.deadline_reached()
            {
                follow_slice = if follow_slice >= u64::MAX / 8 {
                    u64::MAX
                } else {
                    follow_slice.saturating_mul(4)
                };
                let mut next_ab = crate::state::MoveBuf::new();
                let n_ab = aborted_moves.len();
                for (idx_ab, &c) in aborted_moves.iter().enumerate() {
                    if *nodes >= node_budget || solver.deadline_reached() {
                        next_ab.push(c);
                        continue;
                    }
                    let c_start = arena.len();
                    arena.reserve(n_cur);
                    for idx in start..end {
                        let ns = arena[idx].apply_declarer_card_unchecked(ctx, c);
                        arena.push(ns);
                    }
                    let c_end = arena.len();
                    let rem_left = node_budget.saturating_sub(*nodes);
                    let slice_now = if n_ab == 1 && idx_ab == 0 {
                        rem_left
                    } else {
                        follow_slice.min(rem_left)
                    };
                    let p_budget = (*nodes).saturating_add(slice_now).min(node_budget);
                    let hint_mark = pending_hints.len();
                    let child_tx = solver.begin_hint_tx();
                    let child_res = can_make_union_inner(
                        arena,
                        c_start,
                        c_end,
                        ctx,
                        target,
                        root_tricks,
                        next_or_depth,
                        solver,
                        p_budget,
                        nodes,
                        memo,
                        pending_hints,
                        decl_killers,
                        follow_hints_only,
                    );
                    arena.truncate(c_start);
                    match child_res {
                        Some(true) => {
                            solver.finish_hint_tx(child_tx, true);
                            if decl_killers[ply][0] != Some(c) {
                                decl_killers[ply][1] = decl_killers[ply][0];
                                decl_killers[ply][0] = Some(c);
                            }
                            let k = *decl_key.get_or_insert_with(|| {
                                crate::solver::public_strategy_key(&s0, ctx.trump)
                            });
                            pending_hints.push((k, c));
                            chosen_decl_card = Some(c);
                            found = true;
                            break;
                        }
                        Some(false) => {
                            let mutated = solver.hint_tx_mutated(child_tx);
                            solver.finish_hint_tx(child_tx, false);
                            if mutated {
                                memo.clear();
                            }
                            pending_hints.truncate(hint_mark);
                        }
                        None => {
                            let mutated = solver.hint_tx_mutated(child_tx);
                            solver.finish_hint_tx(child_tx, false);
                            if mutated {
                                memo.clear();
                            }
                            pending_hints.truncate(hint_mark);
                            next_ab.push(c);
                        }
                    }
                }
                aborted_moves = next_ab;
            }
            saw_abort = !found && !aborted_moves.is_empty();
        } else if !found
            && use_two_pass
            && !aborted_moves.is_empty()
            && *nodes < node_budget
            && !solver.deadline_reached()
        {
            saw_abort = false;
            let n_ab = aborted_moves.len();
            for (idx_ab, &c) in aborted_moves.iter().enumerate() {
                if *nodes >= node_budget || solver.deadline_reached() {
                    saw_abort = true;
                    break;
                }
                let c_start = arena.len();
                arena.reserve(n_cur);
                for idx in start..end {
                    let ns = arena[idx].apply_declarer_card_unchecked(ctx, c);
                    arena.push(ns);
                }
                let c_end = arena.len();
                let rem_ab = (n_ab - idx_ab) as u64;
                let rem_left = node_budget.saturating_sub(*nodes);
                let p2_budget = (*nodes)
                    .saturating_add((rem_left / rem_ab).max(50_000))
                    .min(node_budget);
                let hint_mark = pending_hints.len();
                let child_tx = solver.begin_hint_tx();
                let child_res = can_make_union_inner(
                    arena,
                    c_start,
                    c_end,
                    ctx,
                    target,
                    root_tricks,
                    next_or_depth,
                    solver,
                    p2_budget,
                    nodes,
                    memo,
                    pending_hints,
                    decl_killers,
                    follow_hints_only,
                );
                arena.truncate(c_start);
                match child_res {
                    Some(true) => {
                        solver.finish_hint_tx(child_tx, true);
                        if decl_killers[ply][0] != Some(c) {
                            decl_killers[ply][1] = decl_killers[ply][0];
                            decl_killers[ply][0] = Some(c);
                        }
                        let k = *decl_key.get_or_insert_with(|| {
                        crate::solver::public_strategy_key(&s0, ctx.trump)
                    });
                    pending_hints.push((k, c));
                        chosen_decl_card = Some(c);
                        found = true;
                        break;
                    }
                    Some(false) => {
                        let mutated = solver.hint_tx_mutated(child_tx);
                        solver.finish_hint_tx(child_tx, false);
                        if follow_hints_only && mutated {
                            memo.clear();
                        }
                        pending_hints.truncate(hint_mark);
                    }
                    None => {
                        let mutated = solver.hint_tx_mutated(child_tx);
                        solver.finish_hint_tx(child_tx, false);
                        if follow_hints_only && mutated {
                            memo.clear();
                        }
                        pending_hints.truncate(hint_mark);
                        saw_abort = true;
                    }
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
        let mut def_moves = crate::state::MoveBuf::new();
        let mut tmp = crate::state::MoveBuf::new();
        let any_undiff =
            diff_cards[0] == 0 || diff_cards[1] == 0 || diff_cards[2] == 0 || diff_cards[3] == 0;
        for st in states {
            let led = st.led_suit();
            let pinned = if player == Player::East {
                st.pinned_e
            } else {
                st.pinned_w
            };
            let must_follow = led.is_some_and(|ls| pinned[ls.index()] != 0);
            let can_follow =
                led.is_some_and(|ls| (pinned[ls.index()] | st.floating[ls.index()]) != 0);

            if any_undiff && led.is_none_or(|ls| diff_cards[ls.index()] == 0 || !must_follow) {
                st.legal_moves_equiv_buf(ctx, &mut tmp);
                for &d in &*tmp {
                    if diff_cards[d.suit_idx()] == 0 && (seen & (1u64 << d.0)) == 0 {
                        seen |= 1u64 << d.0;
                        def_moves.push(d);
                    }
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

        if def_moves.len() > 1 {
            solver.order_moves(&s0, ctx, ply, None, &mut def_moves);
        }

        let mut all_ok = Some(true);
        let n_cur = end - start;
        for &d in &*def_moves {
            let ds = d.suit_idx();
            let dbit = 1u16 << d.rank();
            let mut needs_compress = false;
            let c_start = arena.len();
            arena.reserve(n_cur);
            for idx in start..end {
                let st = arena[idx];
                if let Some(ns) = st.apply_move(ctx, d) {
                    if ((st.pinned_e[ds] | st.pinned_w[ds]) & dbit) != 0
                        || ns.valid_shapes != st.valid_shapes
                        || (ns.floating[ds] == 0 && (st.floating[ds] & !dbit) != 0)
                    {
                        needs_compress = true;
                    }
                    arena.push(ns);
                } else {
                    needs_compress = true;
                }
            }
            if arena.len() == c_start {
                continue;
            }
            if needs_compress && arena.len() - c_start > 1 {
                compress_union_states_from(arena, c_start);
            }
            let c_end = arena.len();
            let child_res = can_make_union_inner(
                arena,
                c_start,
                c_end,
                ctx,
                target,
                root_tricks,
                or_depth,
                solver,
                node_budget,
                nodes,
                memo,
                pending_hints,
                decl_killers,
                follow_hints_only,
            );
            arena.truncate(c_start);
            match child_res {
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

    if let (Some(val), Some((key, live_for_memo))) = (res, memo_key) {
        // `val == true` (from either hint-only or full search) and `val == false` (from full
        // search only!) are 100%-exact universal union truths -> persist in `solver.union_cache`!
        if val || !follow_hints_only {
            let best_rel = chosen_decl_card.map(|c| {
                let su = c.suit_idx();
                let r = c.rank();
                let higher = if r >= 12 {
                    0u8
                } else {
                    (live_for_memo[su] >> (r + 1)).count_ones() as u8
                };
                (su as u8, higher)
            });
            solver.store_union_cache(key, val, best_rel);
        } else if memo.len() < union_memo_limit(node_budget) {
            memo.insert(key, false);
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::encode_suit_rel_owners;

    fn ref_encode(ns: u16, pe: u16, pw: u16, fl: u16) -> u32 {
        let opp = pe | pw | fl;
        if opp == 0 {
            return 0;
        }
        let mut out = 0u32;
        let mut shift = 0u32;
        for r in 0..13u16 {
            let b = 1u16 << r;
            if ((ns | opp) & b) != 0 {
                let c = if (pe & b) != 0 {
                    1
                } else if (pw & b) != 0 {
                    2
                } else if (fl & b) != 0 {
                    3
                } else {
                    0
                };
                out |= c << shift;
                shift += 2;
            }
        }
        out | (1u32 << shift)
    }

    #[test]
    fn test_encode_suit_rel_owners_closed_forms_and_gap_invariance() {
        let mut z = 0x9e37_79b9_7f4a_7c15u64;
        assert_eq!(encode_suit_rel_owners(0, 0, 0, 0x1fff), ref_encode(0, 0, 0, 0x1fff));
        assert_eq!(encode_suit_rel_owners(0x1fff, 0, 0, 0), 0);
        assert_eq!(encode_suit_rel_owners(0x1000, 0, 0, 0x0fff), ref_encode(0x1000, 0, 0, 0x0fff));
        assert_eq!(encode_suit_rel_owners(0x0001, 0, 0, 0x1ffe), ref_encode(0x0001, 0, 0, 0x1ffe));
        for _ in 0..4_000 {
            let (mut ns, mut pe, mut pw, mut fl) = (0u16, 0u16, 0u16, 0u16);
            for r in 0..13u16 {
                z = z.wrapping_mul(6364136223846793005).wrapping_add(1);
                match (z >> 60) % 5 {
                    1 => ns |= 1 << r,
                    2 => pe |= 1 << r,
                    3 => pw |= 1 << r,
                    4 => fl |= 1 << r,
                    _ => {}
                }
            }
            assert_eq!(encode_suit_rel_owners(ns, pe, pw, fl), ref_encode(ns, pe, pw, fl));
        }
        let ns = (1 << 12) | 1;
        assert_eq!(
            encode_suit_rel_owners(ns, 1 << 10, 1 << 4, 1 << 7),
            encode_suit_rel_owners(ns, 1 << 11, 1 << 2, 1 << 9),
        );
        assert_ne!(
            encode_suit_rel_owners(ns, 1 << 10, 0, 1 << 7),
            encode_suit_rel_owners(ns, 1 << 7, 0, 1 << 10),
        );
        let ns_mid = (1 << 12) | (1 << 8) | 1;
        assert_ne!(
            encode_suit_rel_owners(ns_mid, 0, 0, 1 << 9),
            encode_suit_rel_owners(ns_mid, 0, 0, 1 << 7),
        );
    }
}
