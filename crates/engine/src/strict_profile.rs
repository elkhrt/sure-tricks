//! Exact zero-fusion public-strategy guard for `certify_following_hints_profile`.
//!
//! Certifies that a single universal public strategy `σ*` strictly extending input `hints` achieves
//! `>= k` tricks simultaneously across all certified shapes and all rungs `k ∈ k_min..=k_max`:
//! 1. Inside the active-hint zone (`tew < input_free_tew`): combines immutable `hints`, monotone
//!    empty-key extensions, and exact trajectory-locked canonical public-hull cashouts (both
//!    declarer-lead `canonical_hull_qt_plan` and defender-lead `canonical_hull_stop_plan`), using
//!    the 14-bit `ns_state_sig14` and 4-bit `tew` tags in `public_strategy_key` for O(1)
//!    zero-false-negative hint-collision checks.
//! 2. In hint-free post-set subtrees (`tew >= input_free_tew` with no dynamic hint/cashout
//!    descendant): certifies `canonical_pub_hull(state, hull, pub_void, ctx)` directly with a
//!    persistent standard `Solver` (`PartitionTT` + QuickTricks + `DdSolver`), locking the subtree
//!    root `PubDom` to the canonical public policy `σ_hull(h) = argmax_c V_sure(apply(pub_hull(h), c))`
//!    and keeping `hull_roots` strictly disjoint from all explicit hints and cashout locks.

use std::sync::Arc;

use crate::hash::{FastHashMap, FastHashSet};
#[cfg(not(target_arch = "wasm32"))]
use crate::solver::SolveConfig;
use crate::solver::{public_strategy_key, Solver};
use crate::state::{RootContext, State};
use crate::tt::min_rank_to_rel_k;
use crate::types::{Card, Player, ShapeSet, Suit, SuitMask};

#[inline]
pub(crate) fn pack_hand64(h: &[SuitMask; 4]) -> u64 {
    (h[0] as u64) | ((h[1] as u64) << 16) | ((h[2] as u64) << 32) | ((h[3] as u64) << 48)
}

/// 14-bit public signature of `(tricks_ns, tricks_ew, lead, trick_len, ns_cards)` embedded in bits
/// `50..63` of `public_strategy_key` (enables O(1) zero-false-negative cashout Bloom checks and
/// L1-resident certified `HintTable::coarse` move ordering).
#[inline]
pub(crate) fn ns_state_sig14(tns: u8, tew: u8, lead_tl: u8, ns: &[[SuitMask; 4]; 2]) -> u16 {
    let mut x = ((tns as u64) | ((tew as u64) << 4) | ((lead_tl as u64) << 8))
        .wrapping_add(0x9E37_79B9_7F4A_7C15)
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ pack_hand64(&ns[0])).wrapping_mul(0x94D0_49BB_1331_11EB);
    x = (x ^ pack_hand64(&ns[1])).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    ((x >> 50) & 0x3FFF) as u16
}

#[inline]
pub(crate) fn pack_lead_tl_ls(lead: Player, trick_len: u8, led_suit: u8) -> u8 {
    ((lead.index() as u8) << 4) | ((trick_len & 3) << 2) | (led_suit & 3)
}

#[inline]
pub(crate) fn state_lead_tl_ls(state: &State) -> u8 {
    let ls = if state.trick_len > 0 {
        state.trick_cards[0].suit_idx() as u8
    } else {
        0
    };
    pack_lead_tl_ls(state.lead, state.trick_len, ls)
}

#[inline]
fn pack_sig22(tns: u8, tew: u8, sig14: u16) -> u32 {
    (((sig14 & 0x3FFF) as u32) << 8) | (((tew & 0xF) as u32) << 4) | ((tns & 0xF) as u32)
}

/// Public subset of remaining NS cards still beaten by at least one unplayed E/W card in the same
/// suit. Strictly monotone decreasing along every legal move and invariant under `public_strategy_key`.
#[inline]
fn ns_beaten64(ns: &[[SuitMask; 4]; 2], opp: &[SuitMask; 4]) -> u64 {
    let mut out = 0u64;
    for s in 0..4 {
        let o = opp[s];
        if o != 0 {
            let ns_s = ns[0][s] | ns[1][s];
            let top_o = 15 - o.leading_zeros();
            out |= ((ns_s & ((1u16 << top_o) - 1)) as u64) << (s * 16);
        }
    }
    out
}

#[inline]
fn state_opp(state: &State) -> [SuitMask; 4] {
    [
        state.pinned_e[0] | state.pinned_w[0] | state.floating[0],
        state.pinned_e[1] | state.pinned_w[1] | state.floating[1],
        state.pinned_e[2] | state.pinned_w[2] | state.floating[2],
        state.pinned_e[3] | state.pinned_w[3] | state.floating[3],
    ]
}

#[inline]
pub(crate) fn key_tns(key: u64) -> u8 {
    ((key >> 42) & 0xF) as u8
}

#[inline]
pub(crate) fn key_tew(key: u64) -> u8 {
    ((key >> 46) & 0xF) as u8
}

/// Updates the 8-bit public show-out mask (`bits 0..3` = East void in suit `s`, `bits 4..7` = West
/// void in suit `s`) when a defender fails to follow to `state.trick_cards[0]`.
#[inline]
pub(crate) fn advance_pub_void(pv: u8, state: &State, player: Player, card: Card) -> u8 {
    if state.trick_len > 0 {
        let ls = state.trick_cards[0].suit_idx();
        if card.suit_idx() != ls {
            return match player {
                Player::East => pv | (1u8 << ls),
                Player::West => pv | (16u8 << ls),
                _ => pv,
            };
        }
    }
    pv
}

/// Filters `hull` strictly by public information `(played_e, played_w, pub_void)` and returns
/// `(pub_shapes, opp_cards)`. Never inspects private `state.valid_shapes` or private pins.
#[inline]
fn filter_public_shapes(
    state: &State,
    hull: ShapeSet,
    pub_void: u8,
    ctx: &RootContext,
) -> (ShapeSet, [SuitMask; 4]) {
    let mut shapes = hull;
    let mut opp = [0u16; 4];
    for s in 0..4 {
        let pe = state.played_e[s] as usize;
        let max_e = ctx.opp_counts[s].saturating_sub(state.played_w[s]) as usize;
        if pe > 13 || pe > max_e {
            return (ShapeSet::EMPTY, [0; 4]);
        }
        shapes = shapes.and(ctx.mask_ge[s][pe]).and(ctx.mask_le[s][max_e]);
        if (pub_void & (1u8 << s)) != 0 {
            shapes = shapes.and(ctx.mask_eq[s][pe]);
        }
        if (pub_void & (16u8 << s)) != 0 {
            shapes = shapes.and(ctx.mask_eq[s][max_e]);
        }
        opp[s] = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
    }
    (shapes, opp)
}

/// Canonical 100%-public belief state across `hull` at `(state, pub_void)`.
/// Commutes bit-for-bit with `State::apply_move` and `advance_pub_void` for every legal play.
pub(crate) fn canonical_pub_hull(
    state: &State,
    hull: ShapeSet,
    pub_void: u8,
    ctx: &RootContext,
) -> Option<State> {
    let (shapes, opp) = filter_public_shapes(state, hull, pub_void, ctx);
    if shapes.is_empty() {
        return None;
    }
    let mut ph = *state;
    ph.valid_shapes = shapes;
    ph.cond_shapes = ShapeSet::EMPTY;
    ph.alt_e = [0; 4];
    ph.alt_w = [0; 4];
    ph.cond_e = [0; 4];
    ph.cond_w = [0; 4];
    ph.pinned_e = [0; 4];
    ph.pinned_w = [0; 4];
    ph.floating = opp;
    ph.propagate_forced_pins(ctx);
    Some(ph)
}

#[inline]
fn suit_opp_extremes(
    state: &State,
    shapes: ShapeSet,
    opp: &[SuitMask; 4],
    ctx: &RootContext,
) -> ([u8; 4], [u8; 4]) {
    let mut min_opp = [13u8; 4];
    let mut max_opp = [0u8; 4];
    for s in 0..4 {
        let opp_rem = opp[s].count_ones() as u8;
        if opp_rem == 0 {
            min_opp[s] = 0;
            continue;
        }
        let pe = state.played_e[s];
        let hi_e = ctx.opp_counts[s].saturating_sub(state.played_w[s]);
        let mut lo_rem_e = opp_rem;
        let mut hi_rem_e = 0u8;
        for orig_e in pe..=hi_e {
            if !shapes.and(ctx.mask_eq[s][orig_e as usize]).is_empty() {
                lo_rem_e = orig_e - pe;
                break;
            }
        }
        for orig_e in (pe..=hi_e).rev() {
            if !shapes.and(ctx.mask_eq[s][orig_e as usize]).is_empty() {
                hi_rem_e = orig_e - pe;
                break;
            }
        }
        let lo_rem_w = opp_rem.saturating_sub(hi_rem_e);
        let hi_rem_w = opp_rem.saturating_sub(lo_rem_e);
        min_opp[s] = lo_rem_e.min(lo_rem_w);
        max_opp[s] = hi_rem_e.max(hi_rem_w);
    }
    (min_opp, max_opp)
}

#[inline]
fn ns_index_player(li: usize) -> Player {
    if li == 0 {
        Player::North
    } else {
        Player::South
    }
}

#[inline]
fn pop_top_card(hand: &mut [SuitMask; 4], s: usize) -> Card {
    let r = 15 - hand[s].leading_zeros() as u8;
    hand[s] &= !(1u16 << r);
    Card::new(Suit::from_usize(s), r)
}

#[inline]
fn pop_low_card(hand: &mut [SuitMask; 4], s: usize) -> Card {
    let r = hand[s].trailing_zeros() as u8;
    hand[s] &= !(1u16 << r);
    Card::new(Suit::from_usize(s), r)
}

#[inline]
fn count_strict_top(my: SuitMask, other: SuitMask) -> u8 {
    if my == 0 {
        return 0;
    }
    if other == 0 {
        return my.count_ones() as u8;
    }
    let top_o = 15 - other.leading_zeros() as u8;
    let above = my & !(((1u16 << top_o) << 1) - 1);
    above.count_ones() as u8
}

/// Appends deterministic leader-only top/length-winner cashout pairs `(leader_card, partner_card)`
/// starting from `li` (0 = North, 1 = South). Partner's card depends strictly on `ns` (never on
/// defender plays), and every trick is unconditionally won by `li` on every layout in `hull`.
fn append_leader_only_qt_plan(
    ns: &mut [[SuitMask; 4]; 2],
    li: usize,
    opp: &[SuitMask; 4],
    mut safe: [u8; 4],
    mut max_opp: [u8; 4],
    trump: Option<Suit>,
    out: &mut [(Card, Card); 13],
    len: &mut usize,
) {
    let pi = 1 - li;
    let pop_partner_follow_or_discard = |ns: &mut [[SuitMask; 4]; 2], ls: usize| -> Card {
        if ns[pi][ls] != 0 {
            return pop_low_card(&mut ns[pi], ls);
        }
        for ds in 0..4 {
            if Some(Suit::from_usize(ds)) != trump && ns[pi][ds] != 0 {
                return pop_low_card(&mut ns[pi], ds);
            }
        }
        pop_low_card(&mut ns[pi], ls)
    };
    let partner_can_avoid_overruff = |ns: &[[SuitMask; 4]; 2], ls: usize| -> bool {
        let Some(tr) = trump.map(Suit::index) else {
            return true;
        };
        if ls == tr || ns[pi][ls] != 0 {
            return true;
        }
        (0..4).any(|ds| ds != tr && ns[pi][ds] != 0)
    };

    if let Some(tr) = trump.map(Suit::index) {
        let top_tr = count_strict_top(ns[li][tr], ns[pi][tr] | opp[tr]);
        let mut cashed = 0u8;
        for _ in 0..top_tr {
            if *len >= 13 || ns[li][tr] == 0 {
                break;
            }
            let lc = pop_top_card(&mut ns[li], tr);
            let pc = pop_partner_follow_or_discard(ns, tr);
            out[*len] = (lc, pc);
            *len += 1;
            cashed += 1;
        }
        let was_max = max_opp[tr];
        max_opp[tr] = max_opp[tr].saturating_sub(cashed);
        if cashed >= was_max {
            safe = [13; 4];
            while *len < 13 && ns[li][tr] != 0 && (ns[pi][tr] == 0 || ns[li][tr] > ns[pi][tr]) {
                let lc = pop_top_card(&mut ns[li], tr);
                let pc = pop_partner_follow_or_discard(ns, tr);
                out[*len] = (lc, pc);
                *len += 1;
            }
        }
    }

    let opp_no_trump = trump.is_none_or(|t| max_opp[t.index()] == 0);
    for s in 0..4 {
        if Some(Suit::from_usize(s)) == trump {
            continue;
        }
        let n_top = count_strict_top(ns[li][s], ns[pi][s] | opp[s]).min(safe[s]);
        let mut cashed = 0u8;
        for _ in 0..n_top {
            if *len >= 13 || ns[li][s] == 0 || !partner_can_avoid_overruff(ns, s) {
                break;
            }
            let lc = pop_top_card(&mut ns[li], s);
            let pc = pop_partner_follow_or_discard(ns, s);
            out[*len] = (lc, pc);
            *len += 1;
            cashed += 1;
        }
        if opp_no_trump && cashed >= max_opp[s] {
            while *len < 13
                && ns[li][s] != 0
                && partner_can_avoid_overruff(ns, s)
                && (ns[pi][s] == 0 || ns[li][s] > ns[pi][s])
            {
                let lc = pop_top_card(&mut ns[li], s);
                let pc = pop_partner_follow_or_discard(ns, s);
                out[*len] = (lc, pc);
                *len += 1;
            }
        }
    }
}

/// Appends a deterministic multi-entry cashout plan starting from `li` with up to `switches_left`
/// safe crossings (`L -> P -> L`), maximizing total consecutive NS tricks across `hull`.
#[allow(clippy::too_many_arguments)]
fn build_qt_plan_rec(
    init_ns: &[[SuitMask; 4]; 2],
    li: usize,
    opp: &[SuitMask; 4],
    safe: [u8; 4],
    max_opp: [u8; 4],
    trump: Option<Suit>,
    rem: usize,
    switches_left: u8,
    base_plan: [(Card, Card); 13],
    base_len: usize,
) -> (usize, [(Card, Card); 13]) {
    let mut best_plan = base_plan;
    let mut best_len = base_len;
    {
        let mut ns0 = *init_ns;
        append_leader_only_qt_plan(
            &mut ns0,
            li,
            opp,
            safe,
            max_opp,
            trump,
            &mut best_plan,
            &mut best_len,
        );
    }
    if switches_left == 0 || best_len >= rem {
        return (best_len.min(rem), best_plan);
    }

    let pi = 1 - li;
    let tr_idx = trump.map(Suit::index);
    let pop_pre_partner = |ns: &mut [[SuitMask; 4]; 2],
                           ls: usize,
                           entry: usize,
                           allow_void_discard: bool|
     -> Option<Card> {
        if ns[pi][ls] != 0 {
            return Some(pop_low_card(&mut ns[pi], ls));
        }
        if !allow_void_discard {
            return None;
        }
        for ds in 0..4 {
            if ds == entry || Some(ds) == tr_idx || ns[pi][ds] == 0 {
                continue;
            }
            let lo = ns[pi][ds].trailing_zeros() as u8;
            let other = ns[li][ds] | opp[ds];
            if other != 0 && (1u16 << lo) < other {
                return Some(pop_low_card(&mut ns[pi], ds));
            }
        }
        for ds in 0..4 {
            if ds == entry || Some(ds) == tr_idx || ns[pi][ds] == 0 {
                continue;
            }
            if count_strict_top(ns[pi][ds], ns[li][ds] | opp[ds]) < ns[pi][ds].count_ones() as u8 {
                return Some(pop_low_card(&mut ns[pi], ds));
            }
        }
        None
    };

    for e in 0..4 {
        if init_ns[li][e] == 0 || init_ns[pi][e] == 0 {
            continue;
        }
        let mut ns = *init_ns;
        let mut sf = safe;
        let mut mo = max_opp;
        let mut plan = base_plan;
        let mut len = base_len;

        if let Some(tr) = tr_idx {
            let l_top = count_strict_top(ns[li][tr], ns[pi][tr] | opp[tr]);
            let k_tr = if e == tr {
                l_top
                    .min(ns[li][tr].count_ones().saturating_sub(1) as u8)
                    .min(ns[pi][tr].count_ones().saturating_sub(1) as u8)
            } else {
                l_top
            };
            let mut drawn = 0u8;
            for _ in 0..k_tr {
                if len >= rem || ns[li][tr] == 0 {
                    break;
                }
                let Some(pc) = pop_pre_partner(&mut ns, tr, e, true) else {
                    break;
                };
                let lc = pop_top_card(&mut ns[li], tr);
                plan[len] = (lc, pc);
                len += 1;
                drawn += 1;
            }
            let was = mo[tr];
            mo[tr] = mo[tr].saturating_sub(drawn);
            if drawn >= was {
                sf = [13; 4];
            }
        }
        if sf[e] == 0 || ns[li][e] == 0 || ns[pi][e] == 0 {
            continue;
        }
        let opp_no_trump = tr_idx.is_none_or(|t| mo[t] == 0);
        for s in 0..4 {
            if s == e || Some(s) == tr_idx {
                continue;
            }
            let k_s = count_strict_top(ns[li][s], ns[pi][s] | opp[s]).min(sf[s]);
            let mut cashed = 0u8;
            for _ in 0..k_s {
                if len >= rem || ns[li][s] == 0 {
                    break;
                }
                let Some(pc) = pop_pre_partner(&mut ns, s, e, opp_no_trump) else {
                    break;
                };
                let lc = pop_top_card(&mut ns[li], s);
                plan[len] = (lc, pc);
                len += 1;
                cashed += 1;
            }
            let was_s = mo[s];
            sf[s] = sf[s].saturating_sub(cashed);
            mo[s] = mo[s].saturating_sub(cashed);
            if opp_no_trump && cashed >= was_s {
                while len < rem && ns[li][s] != 0 && (ns[pi][s] == 0 || ns[li][s] > ns[pi][s]) {
                    let Some(pc) = pop_pre_partner(&mut ns, s, e, true) else {
                        break;
                    };
                    let lc = pop_top_card(&mut ns[li], s);
                    plan[len] = (lc, pc);
                    len += 1;
                }
            }
        }
        if Some(e) != tr_idx {
            let k_e = count_strict_top(ns[li][e], ns[pi][e] | opp[e])
                .min(ns[li][e].count_ones().saturating_sub(1) as u8)
                .min(ns[pi][e].count_ones().saturating_sub(1) as u8)
                .min(sf[e].saturating_sub(1));
            for _ in 0..k_e {
                if len >= rem {
                    break;
                }
                let lc = pop_top_card(&mut ns[li], e);
                let pc = pop_low_card(&mut ns[pi], e);
                plan[len] = (lc, pc);
                len += 1;
            }
            sf[e] = sf[e].saturating_sub(k_e);
            mo[e] = mo[e].saturating_sub(k_e);
        }
        if len >= rem || sf[e] == 0 || ns[li][e] == 0 || ns[pi][e] == 0 {
            continue;
        }
        let l_lo = ns[li][e].trailing_zeros() as u8;
        let p_hi = 15 - ns[pi][e].leading_zeros() as u8;
        if p_hi <= l_lo || (opp[e] != 0 && p_hi <= (15 - opp[e].leading_zeros() as u8)) {
            continue;
        }
        let lc = pop_low_card(&mut ns[li], e);
        let pc = pop_top_card(&mut ns[pi], e);
        plan[len] = (lc, pc);
        len += 1;
        sf[e] = sf[e].saturating_sub(1);
        let was_e = mo[e];
        mo[e] = mo[e].saturating_sub(1);
        if Some(e) == tr_idx && was_e <= 1 {
            sf = [13; 4];
        }
        let (tot_len, tot_plan) = build_qt_plan_rec(
            &ns,
            pi,
            opp,
            sf,
            mo,
            trump,
            rem,
            switches_left - 1,
            plan,
            len,
        );
        if tot_len > best_len {
            best_len = tot_len;
            best_plan = tot_plan;
            if best_len >= rem {
                return (rem, best_plan);
            }
        }
    }
    (best_len.min(rem), best_plan)
}

/// Canonical, 100% public-information quick-tricks cashout plan across `hull` (filtered strictly
/// by `played_e`/`played_w`/`pub_void`, independent of `state.valid_shapes` and `need_rem`).
pub(crate) fn canonical_hull_qt_plan(
    state: &State,
    hull: ShapeSet,
    pub_void: u8,
    ctx: &RootContext,
) -> (usize, [(Card, Card); 13]) {
    let empty = [(Card(0), Card(0)); 13];
    if state.trick_len != 0 || !state.lead.is_declarer_side() {
        return (0, empty);
    }
    let rem = state.remaining_tricks_ctx(ctx) as usize;
    if rem == 0 {
        return (0, empty);
    }
    let (shapes, opp) = filter_public_shapes(state, hull, pub_void, ctx);
    if shapes.is_empty() {
        return (0, empty);
    }
    let li = state.lead.ns_index();
    let pi = 1 - li;
    if !(0..4).any(|s| {
        state.ns_cards[li][s] != 0
            && (opp[s] == 0 || (state.ns_cards[li][s] | state.ns_cards[pi][s]) > opp[s])
    }) {
        return (0, empty);
    }
    let (min_opp, max_opp) = suit_opp_extremes(state, shapes, &opp, ctx);
    let mut safe = [13u8; 4];
    if let Some(tr) = ctx.trump.map(Suit::index) {
        if max_opp[tr] > 0 {
            for s in 0..4 {
                if s != tr {
                    safe[s] = min_opp[s];
                }
            }
        }
    }
    build_qt_plan_rec(&state.ns_cards, li, &opp, safe, max_opp, ctx.trump, rem, 2, empty, 0)
}

/// Canonical 100%-public, shape-independent, rung-independent stop-and-cashout policy `σ_pstop`
/// for input-hint-free subtrees. Depends strictly on `(ns_cards, opp, trump, lead, trick_len,
/// trick_cards)` — zero private shape, pin, `hull`, or target-rung dependence.
mod pub_stop {
    use super::*;

    #[inline]
    fn top_r(m: SuitMask) -> u8 {
        debug_assert!(m != 0 && (m & !0x1FFF) == 0);
        15 - m.leading_zeros() as u8
    }

    #[inline]
    fn low_r(m: SuitMask) -> u8 {
        debug_assert!(m != 0 && (m & !0x1FFF) == 0);
        m.trailing_zeros() as u8
    }

    #[inline]
    fn can_overtake(l_m: SuitMask, p_m: SuitMask, o_m: SuitMask) -> bool {
        l_m != 0 && p_m != 0 && p_m > o_m && low_r(l_m) < top_r(p_m)
    }

    #[inline]
    fn suit_order(tr_idx: Option<usize>) -> [usize; 4] {
        match tr_idx {
            Some(0) | None => [0, 1, 2, 3],
            Some(1) => [1, 0, 2, 3],
            Some(2) => [2, 0, 1, 3],
            _ => [3, 0, 1, 2],
        }
    }

    /// Deterministic idle discard for hand `p` preserving strict top winners and stoppers.
    #[inline]
    pub(super) fn pick_idle_discard(
        p: usize,
        ns: &[[SuitMask; 4]; 2],
        opp: &[SuitMask; 4],
        tr_idx: Option<usize>,
    ) -> Card {
        let q = 1 - p;
        // Tier 1: lowest strictly-beaten non-trump card in a suit without top winners in `p`
        // (and not a sole entry card under partner's master).
        for pass in 0..3 {
            for ds in 0..4 {
                if Some(ds) == tr_idx || ns[p][ds] == 0 {
                    continue;
                }
                let pm = ns[p][ds];
                let other = ns[q][ds] | opp[ds];
                let lo = low_r(pm);
                if other == 0 || (1u16 << lo) >= other {
                    continue;
                }
                if pass == 0 {
                    if pm > other {
                        continue;
                    }
                    if (pm & (pm - 1)) == 0 && ns[q][ds] > opp[ds] && lo < top_r(ns[q][ds]) {
                        continue;
                    }
                } else if pass == 1 && (pm & (pm - 1)) == 0 && ns[q][ds] > opp[ds] && lo < top_r(ns[q][ds]) {
                    continue;
                }
                return Card::new(Suit::from_usize(ds), lo);
            }
        }
        // Tier 2: non-trump where partner is void (cannot serve as a crossing entry from `q`),
        // then 2+-card non-trump, then any non-trump, else trump.
        for ds in 0..4 {
            if Some(ds) != tr_idx && ns[p][ds] != 0 && ns[q][ds] == 0 {
                return Card::new(Suit::from_usize(ds), low_r(ns[p][ds]));
            }
        }
        for ds in 0..4 {
            if Some(ds) != tr_idx && (ns[p][ds] & ns[p][ds].wrapping_sub(1)) != 0 {
                return Card::new(Suit::from_usize(ds), low_r(ns[p][ds]));
            }
        }
        for ds in 0..4 {
            if Some(ds) != tr_idx && ns[p][ds] != 0 {
                return Card::new(Suit::from_usize(ds), low_r(ns[p][ds]));
            }
        }
        let ti = tr_idx.unwrap_or(0);
        if ns[p][ti] != 0 {
            Card::new(Suit::from_usize(ti), low_r(ns[p][ti]))
        } else {
            Card(0)
        }
    }

    /// Deterministic declarer lead (`tl == 0`) for `li`.
    pub(crate) fn cash_lead(
        ns: &[[SuitMask; 4]; 2],
        li: usize,
        opp: &[SuitMask; 4],
        tr_idx: Option<usize>,
    ) -> Card {
        let pi = 1 - li;
        if let Some(ti) = tr_idx {
            if opp[ti] != 0 {
                if ns[li][ti] > (ns[pi][ti] | opp[ti]) {
                    return Card::new(Suit::from_usize(ti), top_r(ns[li][ti]));
                }
                if ns[pi][ti] > (ns[li][ti] | opp[ti]) {
                    if ns[li][ti] != 0 {
                        return Card::new(Suit::from_usize(ti), low_r(ns[li][ti]));
                    }
                    for e in 0..4 {
                        if e != ti && can_overtake(ns[li][e], ns[pi][e], opp[e]) {
                            return Card::new(Suit::from_usize(e), low_r(ns[li][e]));
                        }
                    }
                }
            }
        }
        let ord = suit_order(tr_idx);
        let pi_other_top = |skip: usize| -> bool {
            (0..4).any(|u| u != skip && ns[pi][u] > (ns[li][u] | opp[u]))
        };
        let pi_no_ruff = |s: usize| -> bool {
            tr_idx.is_none_or(|ti| {
                s == ti || ns[pi][s] != 0 || (0..4).any(|ds| ds != ti && ns[pi][ds] != 0)
            })
        };
        // 1. Cash `li`'s strict top winners while preserving any last entry to `pi`'s top winners.
        for s in ord {
            let lm = ns[li][s];
            let pm = ns[pi][s];
            if lm > (pm | opp[s]) && pi_no_ruff(s) {
                let hi = top_r(lm);
                let l_rem = lm & !(1u16 << hi);
                let p_rem = if pm != 0 { pm & (pm - 1) } else { 0 };
                let breaks_entry = can_overtake(lm, pm, opp[s])
                    && !can_overtake(l_rem, p_rem, opp[s])
                    && pi_other_top(s);
                if !breaks_entry {
                    return Card::new(Suit::from_usize(s), hi);
                }
            }
        }
        // 2. Cross to `pi`'s master (preferring an entry when `pi` has additional top winners).
        for e in ord {
            if can_overtake(ns[li][e], ns[pi][e], opp[e]) && pi_other_top(e) {
                return Card::new(Suit::from_usize(e), low_r(ns[li][e]));
            }
        }
        for e in ord {
            if can_overtake(ns[li][e], ns[pi][e], opp[e]) {
                return Card::new(Suit::from_usize(e), low_r(ns[li][e]));
            }
        }
        // 3. Any remaining top card, else lowest card.
        for s in ord {
            if ns[li][s] > (ns[pi][s] | opp[s]) {
                return Card::new(Suit::from_usize(s), top_r(ns[li][s]));
            }
        }
        for s in 0..4 {
            if ns[li][s] != 0 {
                return Card::new(Suit::from_usize(s), low_r(ns[li][s]));
            }
        }
        Card(0)
    }

    /// Deterministic partner response (`tl == 2`) when `li` led `lc`.
    #[inline]
    pub(crate) fn cash_partner(
        ns: &[[SuitMask; 4]; 2],
        pi: usize,
        lc: Card,
        opp: &[SuitMask; 4],
        tr_idx: Option<usize>,
    ) -> Card {
        let ls = lc.suit_idx();
        let pm = ns[pi][ls];
        if pm != 0 {
            let hi = top_r(pm);
            if pm > opp[ls] && hi > lc.rank() {
                Card::new(Suit::from_usize(ls), hi)
            } else {
                Card::new(Suit::from_usize(ls), low_r(pm))
            }
        } else {
            pick_idle_discard(pi, ns, opp, tr_idx)
        }
    }

    /// Reconstructs trick-start public `(ns_start, opp_start)` at any mid-trick `tl > 0`.
    #[inline]
    fn trick_start_cards(state: &State) -> ([[SuitMask; 4]; 2], [SuitMask; 4]) {
        let mut ns = state.ns_cards;
        let mut opp = state_opp(state);
        let mut cur = state.lead;
        for i in 0..state.trick_len as usize {
            let tc = state.trick_cards[i];
            if cur.is_declarer_side() {
                ns[cur.ns_index()][tc.suit_idx()] |= tc.bit();
            } else {
                opp[tc.suit_idx()] |= tc.bit();
            }
            cur = cur.next();
        }
        (ns, opp)
    }

    pub(crate) fn choose_move(state: &State, trump: Option<Suit>) -> Card {
        let tr_idx = trump.map(Suit::index);
        let tl = state.trick_len;
        let p = state.current_player().ns_index();
        if tl == 0 {
            let opp = state_opp(state);
            return cash_lead(&state.ns_cards, p, &opp, tr_idx);
        }
        let (ns0, opp0) = trick_start_cards(state);
        if tl == 2 {
            return cash_partner(&state.ns_cards, p, state.trick_cards[0], &opp0, tr_idx);
        }
        // Defender-led trick (`tl == 1` or `tl == 3`).
        let ls = state.trick_cards[0].suit_idx();
        let opp_ruffed = tr_idx.is_some_and(|ti| {
            ls != ti
                && (tl == 3 && state.trick_cards[2].suit_idx() == ti)
        });
        let pm = state.ns_cards[p][ls];
        let qm0 = ns0[1 - p][ls];
        if pm != 0 {
            if !opp_ruffed && pm > opp0[ls] {
                if tl == 1 {
                    if pm > qm0 {
                        return Card::new(Suit::from_usize(ls), top_r(pm));
                    }
                } else {
                    let pc = state.trick_cards[1];
                    let partner_already_stops = (pc.suit_idx() == ls && pc.bit() > opp0[ls])
                        || (Some(pc.suit_idx()) == tr_idx
                            && Some(ls) != tr_idx
                            && pc.bit() > opp0[pc.suit_idx()]);
                    if !partner_already_stops {
                        return Card::new(Suit::from_usize(ls), top_r(pm));
                    }
                }
            }
            return Card::new(Suit::from_usize(ls), low_r(pm));
        }
        // Void in `ls`: master ruff if `ls` is not master-stopped in suit.
        if let Some(ti) = tr_idx {
            let tm = state.ns_cards[p][ti];
            if ls != ti && tm != 0 && (ns0[0][ls] | ns0[1][ls]) <= opp0[ls] {
                let partner_ruffed = tl == 3 && state.trick_cards[1].suit_idx() == ti;
                if !partner_ruffed {
                    if opp0[ti] == 0 && !opp_ruffed {
                        return Card::new(Suit::from_usize(ti), low_r(tm));
                    }
                    // Preserve primary trump-drawer's trumps; allow partner's high ruff above `opp0[ti]`.
                    if opp0[ti] != 0 && tm > opp0[ti] && ns0[1 - p][ti] > tm {
                        let above = tm & !(((1u16 << top_r(opp0[ti])) << 1) - 1);
                        if above != 0 {
                            return Card::new(Suit::from_usize(ti), low_r(above));
                        }
                    }
                }
            }
        }
        pick_idle_discard(p, &state.ns_cards, &opp0, tr_idx)
    }

    #[inline]
    fn above_cnt(opp_s: SuitMask, r: u8) -> u8 {
        if opp_s == 0 || r >= 15 {
            0
        } else {
            ((opp_s as u32) >> (r as u32 + 1)).count_ones() as u8
        }
    }

    /// Sound lower bound on consecutive tricks won by `(cash_lead, cash_partner)` starting from
    /// `li` on exact hands `ns` with state opponent bounds `(opp, mino, mo, sf)`.
    #[allow(clippy::too_many_arguments)]
    fn verify_exact_cash(
        mut ns: [[SuitMask; 4]; 2],
        mut li: usize,
        mut opp: [SuitMask; 4],
        mut mino: [u8; 4],
        mut mo: [u8; 4],
        mut sf: [u8; 4],
        tr_idx: Option<usize>,
        need: u8,
        mut void_disc: u8,
        depth: u8,
    ) -> bool {
        if need == 0 {
            return true;
        }
        let mut won = 0u8;
        let mut rounds = [0u8; 4];
        while won < need {
            let pi = 1 - li;
            let lc = cash_lead(&ns, li, &opp, tr_idx);
            let ls = lc.suit_idx();
            if (ns[li][ls] & lc.bit()) == 0 || sf[ls] == 0 {
                return false;
            }
            ns[li][ls] &= !lc.bit();
            let pc = cash_partner(&ns, pi, lc, &opp, tr_idx);
            let ps = pc.suit_idx();
            if (ns[pi][ps] & pc.bit()) == 0 {
                return false;
            }
            if Some(ps) == tr_idx && Some(ls) != tr_idx {
                return false;
            }
            ns[pi][ps] &= !pc.bit();
            let (wli, wc) = if ps == ls && pc.rank() > lc.rank() {
                (pi, pc)
            } else {
                (li, lc)
            };
            if opp[ls] != 0 && wc.rank() <= top_r(opp[ls]) {
                return false;
            }
            won += 1;
            li = wli;
            if won >= need {
                return true;
            }
            let had_void = mino[ls] == 0;
            mino[ls] = mino[ls].saturating_sub(1);
            sf[ls] = sf[ls].saturating_sub(1);
            mo[ls] = mo[ls].saturating_sub(1);
            rounds[ls] += 1;
            if mo[ls] == 0 {
                opp[ls] = 0;
                if Some(ls) == tr_idx {
                    sf = [13; 4];
                }
            }
            if had_void {
                void_disc = void_disc.saturating_add(1);
                let opp_tr = tr_idx.is_some_and(|ti| mo[ti] > 0);
                for s2 in 0..4 {
                    if s2 != ls {
                        mino[s2] = mino[s2].saturating_sub(1);
                        if opp_tr && Some(s2) != tr_idx {
                            sf[s2] = sf[s2].saturating_sub(1);
                        }
                    }
                }
            }
            // Verify branch invariance if played/discarded E/W cards could promote a new NS master
            // (or void `opp[s2]`, shifting `pick_idle_discard`).
            for s2 in 0..4 {
                if opp[s2] == 0 {
                    continue;
                }
                let budget = if s2 == ls {
                    rounds[ls].saturating_add(void_disc)
                } else if had_void {
                    void_disc
                } else {
                    continue;
                };
                let ns_s = ns[0][s2] | ns[1][s2];
                if ns_s == 0 {
                    continue;
                }
                let ac = above_cnt(opp[s2], top_r(ns_s));
                if ac > 0 && ac <= budget {
                    if depth >= 2 {
                        return false;
                    }
                    let mut opp_drop = opp;
                    for _ in 0..ac {
                        opp_drop[s2] &= !(1u16 << top_r(opp_drop[s2]));
                    }
                    if !verify_exact_cash(
                        ns,
                        li,
                        opp_drop,
                        mino,
                        mo,
                        sf,
                        tr_idx,
                        need - won,
                        void_disc,
                        depth + 1,
                    ) {
                        return false;
                    }
                }
                if ac == 0 && had_void && (opp[s2].count_ones() as u8) <= budget {
                    if depth >= 2 {
                        return false;
                    }
                    let mut opp_zero = opp;
                    opp_zero[s2] = 0;
                    if !verify_exact_cash(
                        ns,
                        li,
                        opp_zero,
                        mino,
                        mo,
                        sf,
                        tr_idx,
                        need - won,
                        void_disc,
                        depth + 1,
                    ) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Sound lower bound on consecutive tricks won by `(cash_lead, cash_partner)` across EVERY
    /// actual hand `res[p][s] <= actual[p][s] <= orig[p][s]` and every post-discard opponent
    /// subset `opp_real ⊆ opp` (with at most `vdisc` cross-suit opponent discards) when `opp[tr] == 0`.
    #[allow(clippy::too_many_arguments)]
    fn verify_bounded_cash_no_trump(
        res: &[[SuitMask; 4]; 2],
        orig: &[[SuitMask; 4]; 2],
        li: usize,
        opp: &[SuitMask; 4],
        mo: &[u8; 4],
        tr_idx: Option<usize>,
        vdisc: u8,
        need: u8,
    ) -> bool {
        if need == 0 {
            return true;
        }
        let pi = 1 - li;
        let ord = suit_order(tr_idx);
        let may_top = |p_m: SuitMask, q_m: SuitMask, o_m: SuitMask, vd: u8| -> bool {
            p_m > q_m && above_cnt(o_m, top_r(p_m)) <= vd
        };
        let may_overtake = |l_m: SuitMask, p_m: SuitMask, o_m: SuitMask, vd: u8| -> bool {
            l_m != 0 && p_m != 0 && low_r(l_m) < top_r(p_m) && above_cnt(o_m, top_r(p_m)) <= vd
        };
        let leader_only = |r: &[[SuitMask; 4]; 2],
                           o: &[[SuitMask; 4]; 2],
                           l: usize,
                           opp_c: &[SuitMask; 4],
                           mo_c: &[u8; 4]|
         -> u8 {
            let q = 1 - l;
            if tr_idx.is_some_and(|ti| o[q][ti] != 0) {
                // Only proceed if `l` first pulls all of `q`'s remaining trumps.
                let ti = tr_idx.unwrap();
                let st_t = count_strict_top(r[l][ti], o[q][ti] | opp_c[ti]);
                if st_t < o[q][ti].count_ones() as u8 {
                    return st_t;
                }
            }
            let mut tot = 0u8;
            for s in ord {
                let st = count_strict_top(r[l][s], o[q][s] | opp_c[s]);
                let gain = if st >= mo_c[s]
                    && (o[q][s] == 0 || (r[l][s] & r[l][s].wrapping_neg()) > o[q][s])
                {
                    r[l][s].count_ones() as u8
                } else {
                    st
                };
                tot = tot.saturating_add(gain);
            }
            tot
        };

        let pi_maybe_any_top = (0..4).any(|s| may_top(orig[pi][s], orig[li][s], opp[s], vdisc));
        if !pi_maybe_any_top && leader_only(res, orig, li, opp, mo) >= need {
            return true;
        }
        // Pass 1 pre-cash (keeping `k <= pre_r[pi][s].count_ones()` so `pi` never discards).
        let mut pre_r = *res;
        let mut pre_o = *orig;
        let mut pre_mo = *mo;
        let mut pre_opp = *opp;
        let mut pre_won = 0u8;
        let mut vd = vdisc;
        let mut q_tr = tr_idx.is_some_and(|ti| pre_o[pi][ti] != 0);
        for s in ord {
            let st = count_strict_top(pre_r[li][s], pre_o[pi][s] | pre_opp[s]);
            if st == 0 {
                continue;
            }
            let pi_oth = (0..4).any(|u| u != s && may_top(pre_o[pi][u], pre_o[li][u], pre_opp[u], vd));
            let hold = u8::from(may_overtake(pre_o[li][s], pre_o[pi][s], pre_opp[s], vd) && pi_oth);
            let mut k = st;
            if hold != 0 {
                k = k
                    .min((pre_r[li][s].count_ones() as u8).saturating_sub(1))
                    .min((pre_r[pi][s].count_ones() as u8).saturating_sub(1));
            }
            let pi_fol = pre_r[pi][s].count_ones() as u8;
            let mut extra_pi_disc = 0u8;
            if k > pi_fol {
                if q_tr {
                    k = pi_fol;
                } else {
                    extra_pi_disc = k - pi_fol;
                }
            }
            // Stop before any rank in `pre_o[li][s]` that could be promoted on only some layouts
            // unless `pi` still follows to it (or we verify spare non-entry idle discards below).
            if k > 0 && pre_opp[s] != 0 && extra_pi_disc == 0 {
                let mut rem_l = pre_o[li][s];
                for _ in 0..k {
                    rem_l &= !(1u16 << top_r(rem_l));
                }
                if rem_l > pre_o[pi][s]
                    && above_cnt(pre_opp[s], top_r(rem_l)) <= vd.saturating_add(k)
                    && pi_fol <= k
                    && q_tr
                {
                    return false;
                }
            }
            for _ in 0..k {
                let hi = 1u16 << top_r(pre_r[li][s]);
                pre_r[li][s] &= !hi;
                pre_o[li][s] &= !hi;
                if pre_r[pi][s] != 0 {
                    pre_r[pi][s] &= pre_r[pi][s] - 1;
                }
                if pre_o[pi][s] != 0 {
                    pre_o[pi][s] &= pre_o[pi][s] - 1;
                }
            }
            // Deduct `extra_pi_disc` strictly-beaten non-trump discards from `pre_r[pi]`.
            for _ in 0..extra_pi_disc {
                if pre_r[pi] == [0; 4] {
                    return false;
                }
                let dc = pick_idle_discard(pi, &pre_r, &pre_opp, tr_idx);
                let ds = dc.suit_idx();
                let other = pre_o[li][ds] | pre_opp[ds];
                if Some(ds) == tr_idx
                    || (pre_r[pi][ds] & dc.bit()) == 0
                    || other == 0
                    || dc.bit() >= other
                    || (dc.bit() >= pre_o[li][ds]
                        && (pre_opp[ds].count_ones() as u8) <= vd.saturating_add(k))
                {
                    return false;
                }
                pre_r[pi][ds] &= !dc.bit();
            }
            if Some(s) == tr_idx && pre_o[pi][s] == 0 {
                q_tr = false;
            }
            vd = vd.saturating_add(k);
            pre_mo[s] = pre_mo[s].saturating_sub(k);
            if pre_mo[s] == 0 {
                pre_opp[s] = 0;
                // Length winners in `s` when `li`'s remaining cards are all above `pre_o[pi][s]`.
                if !q_tr
                    && hold == 0
                    && pre_r[li][s] != 0
                    && (pre_o[pi][s] == 0
                        || (pre_r[li][s] & pre_r[li][s].wrapping_neg()) > pre_o[pi][s])
                {
                    let lw = (pre_r[li][s].count_ones() as u8).min(need - pre_won - k);
                    let mut ok_lw = true;
                    let mut tmp_r = pre_r;
                    let mut tmp_o = pre_o;
                    for _ in 0..lw {
                        let hi = 1u16 << top_r(tmp_r[li][s]);
                        tmp_r[li][s] &= !hi;
                        tmp_o[li][s] &= !hi;
                        if tmp_r[pi][s] != 0 {
                            tmp_r[pi][s] &= tmp_r[pi][s] - 1;
                            if tmp_o[pi][s] != 0 {
                                tmp_o[pi][s] &= tmp_o[pi][s] - 1;
                            }
                        } else {
                            if tmp_o[pi][s] != 0 {
                                tmp_o[pi][s] &= tmp_o[pi][s] - 1;
                            }
                            if tmp_r[pi] == [0; 4] {
                                ok_lw = false;
                                break;
                            }
                            let dc = pick_idle_discard(pi, &tmp_r, &pre_opp, tr_idx);
                            let ds = dc.suit_idx();
                            let other = tmp_o[li][ds] | pre_opp[ds];
                            if Some(ds) == tr_idx
                                || (tmp_r[pi][ds] & dc.bit()) == 0
                                || other == 0
                                || dc.bit() >= other
                                || (dc.bit() >= tmp_o[li][ds]
                                    && (pre_opp[ds].count_ones() as u8) <= vd.saturating_add(lw))
                            {
                                ok_lw = false;
                                break;
                            }
                            tmp_r[pi][ds] &= !dc.bit();
                        }
                    }
                    if ok_lw {
                        pre_r = tmp_r;
                        pre_o = tmp_o;
                        vd = vd.saturating_add(lw);
                        pre_won = pre_won.saturating_add(lw);
                    }
                }
            }
            pre_won = pre_won.saturating_add(k);
            if pre_won >= need {
                return true;
            }
        }
        // Account for any bonus promoted cards `li` could cash before Pass 2 when `pre_r[pi][s] == 0`:
        // each such card wins +1 trick (up to `need - 1 - pre_won` before already hitting `need`)
        // while `pi` discards from strictly-beaten non-trump non-entry spare cards.
        if q_tr {
            return false;
        }
        let mut max_prom_disc = 0u8;
        for s in ord {
            if pre_r[pi][s] == 0
                && pre_o[li][s] > pre_o[pi][s]
                && pre_opp[s] != 0
                && above_cnt(pre_opp[s], top_r(pre_o[li][s])) <= vd
            {
                max_prom_disc = max_prom_disc.saturating_add(pre_o[li][s].count_ones() as u8);
            }
        }
        let cap_prom = max_prom_disc.min((need - pre_won).saturating_sub(1));
        if cap_prom > 0 {
            let mut spare = 0u8;
            for ds in 0..4 {
                if Some(ds) == tr_idx || pre_r[pi][ds] == 0 {
                    continue;
                }
                let safe_top = if (pre_opp[ds].count_ones() as u8) > vd.saturating_add(cap_prom) {
                    pre_o[li][ds] | pre_opp[ds]
                } else {
                    pre_o[li][ds]
                };
                if safe_top == 0 {
                    continue;
                }
                let bc = (pre_r[pi][ds] & ((1u16 << top_r(safe_top)) - 1)).count_ones() as u8;
                // Keep all non-beaten cards (strict tops & entry masters) untouched; reserve 1 if
                // `ds` has no top card above `safe_top`.
                spare = spare.saturating_add(if pre_o[pi][ds] > safe_top {
                    bc
                } else {
                    bc.saturating_sub(1)
                });
            }
            if spare < cap_prom {
                return false;
            }
        }
        // Pass 2: every possibly-chosen entry `e` (including promoted overtakes, which only trigger
        // when `opp_real[e]` already lost all cards above `top_r(pi[e])`!) must achieve `>= need`,
        // and at least one guaranteed entry must exist.
        let eval_cross = |e: usize| -> bool {
            let mut ar = pre_r;
            let mut ao = pre_o;
            let mut amo = pre_mo;
            let mut aopp = pre_opp;
            if ar[li][e] != 0 {
                ar[li][e] &= ar[li][e] - 1;
            }
            ao[li][e] &= ao[li][e] - 1;
            let p_hi = 1u16 << top_r(ao[pi][e]);
            ar[pi][e] &= !p_hi;
            ao[pi][e] &= !p_hi;
            amo[e] = amo[e].saturating_sub(1);
            if amo[e] == 0 {
                aopp[e] = 0;
            }
            let rem_need = need - pre_won - 1;
            rem_need == 0 || leader_only(&ar, &ao, pi, &aopp, &amo) >= rem_need
        };
        for prefer_oth in [true, false] {
            for e in ord {
                let poss_oth =
                    (0..4).any(|u| u != e && may_top(pre_o[pi][u], pre_o[li][u], pre_opp[u], vd));
                if prefer_oth && !poss_oth {
                    continue;
                }
                if !may_overtake(pre_o[li][e], pre_o[pi][e], pre_opp[e], vd) {
                    continue;
                }
                if !eval_cross(e) {
                    return false;
                }
                let guar = can_overtake(pre_r[li][e], pre_r[pi][e], pre_opp[e])
                    && (!prefer_oth
                        || (0..4)
                            .any(|u| u != e && pre_r[pi][u] > (pre_o[li][u] | pre_opp[u])));
                if guar {
                    return true;
                }
            }
        }
        false
    }

    /// Returns `true` iff following `choose_move` from `state` (`trick_len == 0`) is 100% proven
    /// to win `>= need_rem` tricks on EVERY layout in `state.valid_shapes` (zero search nodes).
    pub(crate) fn verify_makes(state: &State, ctx: &RootContext, need_rem: u8) -> bool {
        if state.trick_len != 0 || state.has_cond() || state.valid_shapes.is_empty() {
            return false;
        }
        if need_rem == 0 {
            return true;
        }
        let rem = state.remaining_tricks_ctx(ctx);
        if rem < 2 || need_rem > rem {
            return false;
        }
        let opp = state_opp(state);
        let tr_idx = ctx.trump.map(Suit::index);
        let (min_opp, max_opp) = suit_opp_extremes(state, state.valid_shapes, &opp, ctx);

        if state.lead.is_declarer_side() {
            let mut sf = [13u8; 4];
            if let Some(ti) = tr_idx {
                if max_opp[ti] > 0 {
                    for s in 0..4 {
                        if s != ti {
                            sf[s] = min_opp[s];
                        }
                    }
                }
            }
            return verify_exact_cash(
                state.ns_cards,
                state.lead.ns_index(),
                opp,
                min_opp,
                max_opp,
                sf,
                tr_idx,
                need_rem,
                0,
                0,
            );
        }

        // Defender on lead with arbitrary slack `rem - need_rem`.
        let slack = rem - need_rem;
        let ns = state.ns_cards;
        let opp_has_tr = tr_idx.is_some_and(|ti| max_opp[ti] > 0);
        let mut draw_info: Option<(usize, usize, u8)> = None;
        if let Some(ti) = tr_idx {
            if opp_has_tr {
                if (ns[0][ti] | ns[1][ti]) <= opp[ti] {
                    return false;
                }
                let d = if ns[0][ti] > ns[1][ti] { 0 } else { 1 };
                let u = 1 - d;
                let m_t = max_opp[ti];
                if count_strict_top(ns[d][ti], ns[u][ti] | opp[ti]) < m_t {
                    return false;
                }
                draw_info = Some((ti, d, m_t));
            }
        }

        // Classify suits identically to `choose_move`.
        let mut kind = [0u8; 4];
        let mut stop_h = [0usize; 4];
        let mut stop_r = [0u8; 4];
        let mut total_ew = 0u8;
        for s in 0..4 {
            if max_opp[s] == 0 {
                continue;
            }
            if (ns[0][s] | ns[1][s]) > opp[s] {
                kind[s] = 1;
                let p = if ns[0][s] > ns[1][s] { 0 } else { 1 };
                stop_h[s] = p;
                stop_r[s] = top_r(ns[p][s]);
            } else if let Some(ti) = tr_idx {
                if s != ti {
                    if !opp_has_tr {
                        if ns[0][s] == 0 && ns[0][ti] != 0 {
                            kind[s] = 2;
                            stop_h[s] = 0;
                            stop_r[s] = low_r(ns[0][ti]);
                            continue;
                        } else if ns[1][s] == 0 && ns[1][ti] != 0 {
                            kind[s] = 2;
                            stop_h[s] = 1;
                            stop_r[s] = low_r(ns[1][ti]);
                            continue;
                        }
                    } else if let Some((_, d, _)) = draw_info {
                        let u = 1 - d;
                        if ns[u][s] == 0 && ns[u][ti] > opp[ti] {
                            let above = ns[u][ti] & !(((1u16 << top_r(opp[ti])) << 1) - 1);
                            if above != 0 {
                                kind[s] = 2;
                                stop_h[s] = u;
                                stop_r[s] = low_r(above);
                                continue;
                            }
                        }
                    }
                }
                kind[s] = 3;
                total_ew = total_ew.saturating_add(max_opp[s]);
                if total_ew > slack {
                    return false;
                }
            } else {
                kind[s] = 3;
                total_ew = total_ew.saturating_add(max_opp[s]);
                if total_ew > slack {
                    return false;
                }
            }
        }
        // In active-trump case, every `kind == 1` side suit must survive `total_ew` defender
        // discards without either defender becoming void (and thus able to ruff the master!).
        if let Some((ti, _, _)) = draw_info {
            for s in 0..4 {
                if s != ti && kind[s] == 1 && min_opp[s] < total_ew.saturating_add(1) {
                    return false;
                }
            }
        }

        // Build `orig_res` and deduct worst-case `max_disc[p]` strictly-beaten discards via the
        // exact `pick_idle_discard` order (rejecting if any non-beaten card or stopper is touched).
        let mut orig_res = [[0u16; 4]; 2];
        let mut max_disc = [0u8; 2];
        for s in 0..4 {
            if kind[s] <= 2 {
                orig_res[0][s] = ns[0][s];
                orig_res[1][s] = ns[1][s];
            } else {
                max_disc[0] += max_opp[s].saturating_sub(ns[0][s].count_ones() as u8);
                max_disc[1] += max_opp[s].saturating_sub(ns[1][s].count_ones() as u8);
            }
        }
        let drop_strict_idle =
            |r: &mut [[SuitMask; 4]; 2], o: &[[SuitMask; 4]; 2], p: usize, cnt: u8| -> bool {
                let q = 1 - p;
                for _ in 0..cnt {
                    if r[p] == [0; 4] {
                        return false;
                    }
                    // Since a defender could discard from a short opp suit, require `p` to hold a
                    // strictly-beaten non-trump card in a suit whose `opp[ds]` cannot be exhausted
                    // (or is already beaten by `o[q][ds]`), and deduct conservatively from EVERY
                    // suit that `pick_idle_discard` could pick — simplest exact rule: pick with
                    // `opp` and verify no earlier/later shift drops a top winner or entry.
                    let c = pick_idle_discard(p, r, &opp, tr_idx);
                    let ds = c.suit_idx();
                    if Some(ds) == tr_idx || (r[p][ds] & c.bit()) == 0 {
                        return false;
                    }
                    let other = o[q][ds] | opp[ds];
                    if other == 0 || c.bit() >= other {
                        return false;
                    }
                    // Guard against a defender discarding ALL `opp[ds]` cards (making `c` unbeaten):
                    if c.bit() >= o[q][ds]
                        && (opp[ds].count_ones() as u8) <= total_ew.saturating_add(1)
                    {
                        return false;
                    }
                    r[p][ds] &= !c.bit();
                }
                // Also verify that if a defender discarded into a DIFFERENT suit (shifting which
                // strictly-beaten card was chosen), every single strict top card and entry of `r[p]`
                // still survives `cnt` arbitrary strictly-beaten discards: since `pick_idle_discard`
                // ONLY removes cards strictly below `o[q][s] | opp[s]`, strict top cards are NEVER
                // removed; only check sole entry cards (protected by pass 0/1 unless all non-entry
                // idle cards are exhausted).
                if cnt > 0 {
                    let safe_pool: u8 = (0..4)
                        .filter(|&s| Some(s) != tr_idx)
                        .map(|s| {
                            let safe_top =
                                if (opp[s].count_ones() as u8) > total_ew.saturating_add(1) {
                                    o[q][s] | opp[s]
                                } else {
                                    o[q][s]
                                };
                            if safe_top == 0 {
                                return 0;
                            }
                            let safe_beaten =
                                (o[p][s] & ((1u16 << top_r(safe_top)) - 1)).count_ones() as u8;
                            if o[q][s] != 0 && safe_beaten == o[p][s].count_ones() as u8 {
                                safe_beaten.saturating_sub(1)
                            } else {
                                safe_beaten
                            }
                        })
                        .sum();
                    if safe_pool < cnt {
                        return false;
                    }
                }
                true
            };
        let mut res = orig_res;
        for p in 0..2 {
            if !drop_strict_idle(&mut res, &orig_res, p, max_disc[p]) {
                return false;
            }
        }

        let need_after = need_rem - 1;
        let check_from = |mut r: [[SuitMask; 4]; 2],
                          mut o: [[SuitMask; 4]; 2],
                          mut win_p: usize,
                          mut mo: [u8; 4],
                          mut opp_a: [SuitMask; 4]|
         -> bool {
            if need_after == 0 {
                return true;
            }
            let mut rem_need = need_after;
            if let Some((ti, d, _)) = draw_info {
                let u = 1 - d;
                let mut m_t = mo[ti];
                if m_t > 0 {
                    // If `u` won the stop trick, `cash_lead` immediately crosses to `d` in trump
                    // (or first side entry).
                    if win_p == u {
                        if r[u][ti] != 0 && o[d][ti] > (o[u][ti] | opp_a[ti]) {
                            r[u][ti] &= r[u][ti] - 1;
                            o[u][ti] &= o[u][ti] - 1;
                            let d_hi = 1u16 << top_r(o[d][ti]);
                            r[d][ti] &= !d_hi;
                            o[d][ti] &= !d_hi;
                            m_t -= 1;
                            mo[ti] = m_t;
                            rem_need -= 1;
                            win_p = d;
                        } else if o[u][ti] == 0 {
                            let mut crossed = false;
                            for e in 0..4 {
                                if e == ti {
                                    continue;
                                }
                                let poss = can_overtake(o[u][e], o[d][e], opp_a[e]);
                                if !poss {
                                    continue;
                                }
                                if !can_overtake(r[u][e], r[d][e], opp_a[e])
                                    || min_opp[e] < total_ew.saturating_add(2)
                                {
                                    return false;
                                }
                                r[u][e] &= r[u][e] - 1;
                                o[u][e] &= o[u][e] - 1;
                                let d_hi = 1u16 << top_r(o[d][e]);
                                r[d][e] &= !d_hi;
                                o[d][e] &= !d_hi;
                                mo[e] = mo[e].saturating_sub(1);
                                if mo[e] == 0 {
                                    opp_a[e] = 0;
                                }
                                rem_need -= 1;
                                win_p = d;
                                crossed = true;
                                break;
                            }
                            if !crossed {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    }
                    if rem_need == 0 {
                        return true;
                    }
                    // Now `d` draws all remaining `m_t` opponent trumps from the top.
                    if count_strict_top(r[d][ti], o[u][ti] | opp_a[ti]) < m_t {
                        return false;
                    }
                    let take = m_t.min(rem_need);
                    let u_fol = r[u][ti].count_ones() as u8;
                    let u_disc = take.saturating_sub(u_fol);
                    for _ in 0..take {
                        let hi = 1u16 << top_r(r[d][ti]);
                        r[d][ti] &= !hi;
                        o[d][ti] &= !hi;
                        if r[u][ti] != 0 {
                            r[u][ti] &= r[u][ti] - 1;
                        }
                        if o[u][ti] != 0 {
                            o[u][ti] &= o[u][ti] - 1;
                        }
                    }
                    if !drop_strict_idle(&mut r, &o, u, u_disc) {
                        return false;
                    }
                    rem_need -= take;
                    if rem_need == 0 {
                        return true;
                    }
                    mo[ti] = 0;
                }
                opp_a[ti] = 0;
            }
            let vd0 = total_ew.saturating_add(1).saturating_add(
                draw_info.map_or(0, |(_, _, mt)| mt),
            );
            verify_bounded_cash_no_trump(&r, &o, win_p, &opp_a, &mo, tr_idx, vd0, rem_need)
        };

        let mut any_stop = false;
        for w in 0..4 {
            match kind[w] {
                0 => {}
                1 => {
                    any_stop = true;
                    let p = stop_h[w];
                    let q = 1 - p;
                    let mut r = res;
                    let mut o = orig_res;
                    let mut mo = max_opp;
                    let mut opp_a = opp;
                    let hi = 1u16 << stop_r[w];
                    if (r[p][w] & hi) == 0 {
                        return false;
                    }
                    r[p][w] &= !hi;
                    o[p][w] &= !hi;
                    if o[q][w] != 0 {
                        o[q][w] &= o[q][w] - 1;
                        if r[q][w] != 0 {
                            r[q][w] &= r[q][w] - 1;
                        }
                    } else if need_after > 0 && !drop_strict_idle(&mut r, &o, q, 1) {
                        return false;
                    } else if need_after == 0 && tr_idx.is_some_and(|ti| Some(w) != Some(ti) && draw_info.is_some()) {
                        // Even if partner ruffs `p`'s ace at `need_rem == 1`, require non-trump so
                        // 3rd/4th hand can't overruff, or `p` already beat all opp cards in `w`.
                    }
                    mo[w] = mo[w].saturating_sub(1);
                    if mo[w] == 0 {
                        opp_a[w] = 0;
                    }
                    if !check_from(r, o, p, mo, opp_a) {
                        return false;
                    }
                }
                2 => {
                    any_stop = true;
                    let ti = tr_idx.unwrap();
                    let p = stop_h[w];
                    let q = 1 - p;
                    let mut r = res;
                    let mut o = orig_res;
                    let mut mo = max_opp;
                    let mut opp_a = opp;
                    let tb = 1u16 << stop_r[w];
                    r[p][ti] &= !tb;
                    o[p][ti] &= !tb;
                    if o[q][w] != 0 {
                        o[q][w] &= o[q][w] - 1;
                        if r[q][w] != 0 {
                            r[q][w] &= r[q][w] - 1;
                        }
                    } else if need_after > 0 && !drop_strict_idle(&mut r, &o, q, 1) {
                        return false;
                    }
                    mo[w] = mo[w].saturating_sub(1);
                    if mo[w] == 0 {
                        opp_a[w] = 0;
                    }
                    if draw_info.is_some() {
                        // Defender may also follow/underruff without reducing max trump stack.
                    }
                    if !check_from(r, o, p, mo, opp_a) {
                        return false;
                    }
                }
                3 => {
                    for p in 0..2 {
                        if ns[p][w] == 0 {
                            continue;
                        }
                        any_stop = true;
                        let mut mo = max_opp;
                        let mut opp_a = opp;
                        mo[w] = mo[w].saturating_sub(1);
                        if mo[w] == 0 {
                            opp_a[w] = 0;
                        }
                        if !check_from(res, orig_res, p, mo, opp_a) {
                            return false;
                        }
                    }
                }
                _ => {}
            }
        }
        any_stop
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use pub_stop::choose_move as canonical_pub_stop_move;

pub(crate) type NsTuple = (u8, u8, u8, u64, u64);

/// Monotone public-history dominance coordinate: for every legal play `s -> s'`,
/// `PubDom::of(s).dominates(&PubDom::of(s'))` holds unconditionally, and any two states sharing
/// `coarse_strategy_key` (or `public_strategy_key`) have identical `PubDom`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PubDom {
    tns: u8,
    tew: u8,
    ns0: u64,
    ns1: u64,
    beaten: u64,
    pe: [u8; 4],
    pw: [u8; 4],
}

impl PubDom {
    #[inline]
    pub(crate) fn of(state: &State) -> Self {
        let opp = state_opp(state);
        Self {
            tns: state.tricks_ns,
            tew: state.tricks_played.saturating_sub(state.tricks_ns),
            ns0: pack_hand64(&state.ns_cards[0]),
            ns1: pack_hand64(&state.ns_cards[1]),
            beaten: ns_beaten64(&state.ns_cards, &opp),
            pe: state.played_e,
            pw: state.played_w,
        }
    }

    #[inline]
    fn cashout_envelope(tup: NsTuple) -> Self {
        Self {
            tns: tup.0,
            tew: tup.1,
            ns0: tup.3,
            ns1: tup.4,
            beaten: 0,
            pe: [13; 4],
            pw: [13; 4],
        }
    }

    #[inline]
    pub(crate) fn dominates(&self, other: &Self) -> bool {
        self.tns <= other.tns
            && self.tew <= other.tew
            && (other.ns0 & !self.ns0) == 0
            && (other.ns1 & !self.ns1) == 0
            && (other.beaten & !self.beaten) == 0
            && self.pe[0] <= other.pe[0]
            && self.pe[1] <= other.pe[1]
            && self.pe[2] <= other.pe[2]
            && self.pe[3] <= other.pe[3]
            && self.pw[0] <= other.pw[0]
            && self.pw[1] <= other.pw[1]
            && self.pw[2] <= other.pw[2]
            && self.pw[3] <= other.pw[3]
    }

    #[inline]
    fn may_dominate_cashout_tup(&self, tup: NsTuple) -> bool {
        self.tns <= tup.0
            && self.tew <= tup.1
            && (tup.3 & !self.ns0) == 0
            && (tup.4 & !self.ns1) == 0
    }

    /// Sound upper test on whether `self` and `other` can share ANY non-forced (`rem >= 2`)
    /// descendant state (`self.dominates(d) && other.dominates(d)`).
    #[inline]
    fn may_share_choice(&self, other: &Self, cph: u8, opp_counts: &[u8; 4]) -> bool {
        let tp_lo = self.tns.max(other.tns).saturating_add(self.tew.max(other.tew));
        if tp_lo.saturating_add(2) > cph {
            return false;
        }
        let n0 = (self.ns0 & other.ns0).count_ones() as u8;
        let n1 = (self.ns1 & other.ns1).count_ones() as u8;
        if n0 == 0 || n1 == 0 || n0.saturating_add(n1) < 3 {
            return false;
        }
        let mut pe_s = 0u8;
        let mut pw_s = 0u8;
        for s in 0..4 {
            let pe = self.pe[s].max(other.pe[s]);
            let pw = self.pw[s].max(other.pw[s]);
            if pe + pw > opp_counts[s] {
                return false;
            }
            pe_s += pe;
            pw_s += pw;
        }
        tp_lo
            .max(pe_s.saturating_sub(1))
            .max(pw_s.saturating_sub(1))
            .saturating_add(2)
            <= cph
    }
}

/// `(tew, tns)`-bucketed `PubDom` index with exact 16×16 occupancy bitmasks, per-cell bitwise
/// `ns0`/`ns1` union/intersection filters, exact same-`(tns, tew, ns0, ns1)` hash lookup, and O(1)
/// transactional rollback. Eliminates quadratic scans across multi-thousand-root profiles.
#[derive(Clone)]
pub(crate) struct DomGrid {
    occ: [u16; 16],
    ns0_or: Vec<u64>,
    ns1_or: Vec<u64>,
    ns0_and: Vec<u64>,
    ns1_and: Vec<u64>,
    cells: Vec<Vec<PubDom>>,
    undo: Vec<(u8, u64, u64, u64, u64)>,
    total: usize,
}

impl Default for DomGrid {
    fn default() -> Self {
        Self {
            occ: [0; 16],
            ns0_or: vec![0; 256],
            ns1_or: vec![0; 256],
            ns0_and: vec![!0; 256],
            ns1_and: vec![!0; 256],
            cells: vec![Vec::new(); 256],
            undo: Vec::new(),
            total: 0,
        }
    }
}

impl DomGrid {
    #[inline]
    fn len(&self) -> usize {
        self.total
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.total == 0
    }

    #[inline]
    fn push(&mut self, d: PubDom) {
        let e = (d.tew & 15) as usize;
        let t = (d.tns & 15) as usize;
        let idx = (e << 4) | t;
        let p0o = self.ns0_or[idx];
        let p1o = self.ns1_or[idx];
        let p0a = self.ns0_and[idx];
        let p1a = self.ns1_and[idx];
        self.undo.push((idx as u8, p0o, p1o, p0a, p1a));
        self.occ[e] |= 1u16 << t;
        self.ns0_or[idx] = p0o | d.ns0;
        self.ns1_or[idx] = p1o | d.ns1;
        self.ns0_and[idx] = p0a & d.ns0;
        self.ns1_and[idx] = p1a & d.ns1;
        self.cells[idx].push(d);
        self.total += 1;
    }

    #[inline]
    fn truncate(&mut self, mark: usize) {
        while self.total > mark {
            if let Some((idx_u8, p0o, p1o, p0a, p1a)) = self.undo.pop() {
                let idx = idx_u8 as usize;
                self.cells[idx].pop();
                self.ns0_or[idx] = p0o;
                self.ns1_or[idx] = p1o;
                self.ns0_and[idx] = p0a;
                self.ns1_and[idx] = p1a;
                if self.cells[idx].is_empty() {
                    self.occ[idx >> 4] &= !(1u16 << (idx & 15));
                }
                self.total -= 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn clear_undo_keep_entries(&mut self) {
        // Keep `undo` only while inside an uncommitted call; once committed at top level, entries
        // are permanent so `undo` never needs to retain them if `mark` is relative to `total`.
        self.undo.clear();
    }

    /// True iff `∃ r ∈ self : r.dominates(other)`.
    #[inline]
    fn any_dominates(&self, other: &PubDom) -> bool {
        if self.total == 0 {
            return false;
        }
        let max_e = (other.tew & 15) as usize;
        let t_mask = ((1u32 << ((other.tns & 15) as u32 + 1)) - 1) as u16;
        for e in 0..=max_e {
            let mut m = self.occ[e] & t_mask;
            while m != 0 {
                let t = m.trailing_zeros() as usize;
                m &= m - 1;
                let idx = (e << 4) | t;
                if (other.ns0 & !self.ns0_or[idx]) != 0 || (other.ns1 & !self.ns1_or[idx]) != 0 {
                    continue;
                }
                if self.cells[idx].iter().any(|r| r.dominates(other)) {
                    return true;
                }
            }
        }
        false
    }

    /// True iff `∃ d ∈ self : dom.dominates(d)`.
    #[inline]
    fn any_dominated_by(&self, dom: &PubDom) -> bool {
        if self.total == 0 {
            return false;
        }
        let min_e = (dom.tew & 15) as usize;
        let t_mask = !(((1u32 << (dom.tns & 15) as u32) - 1) as u16);
        let inv0 = !dom.ns0;
        let inv1 = !dom.ns1;
        for e in min_e..16 {
            let mut m = self.occ[e] & t_mask;
            while m != 0 {
                let t = m.trailing_zeros() as usize;
                m &= m - 1;
                let idx = (e << 4) | t;
                if (self.ns0_and[idx] & inv0) != 0 || (self.ns1_and[idx] & inv1) != 0 {
                    continue;
                }
                if self.cells[idx].iter().any(|d| dom.dominates(d)) {
                    return true;
                }
            }
        }
        false
    }

    /// True iff `∃ r ∈ self : r.may_dominate_cashout_tup(tup)`.
    #[inline]
    fn any_dominates_tup(&self, tup: NsTuple) -> bool {
        if self.total == 0 {
            return false;
        }
        let max_e = (tup.1 & 15) as usize;
        let t_mask = ((1u32 << ((tup.0 & 15) as u32 + 1)) - 1) as u16;
        for e in 0..=max_e {
            let mut m = self.occ[e] & t_mask;
            while m != 0 {
                let t = m.trailing_zeros() as usize;
                m &= m - 1;
                let idx = (e << 4) | t;
                if (tup.3 & !self.ns0_or[idx]) != 0 || (tup.4 & !self.ns1_or[idx]) != 0 {
                    continue;
                }
                if self.cells[idx]
                    .iter()
                    .any(|r| r.may_dominate_cashout_tup(tup))
                {
                    return true;
                }
            }
        }
        false
    }

    /// True iff `∃ r ∈ self : r.may_share_choice(dom, cph, oc)`.
    #[inline]
    fn any_shares_choice(&self, dom: &PubDom, cph: u8, oc: &[u8; 4]) -> bool {
        if self.total == 0 || cph < 2 {
            return false;
        }
        let cap_tp = cph - 2;
        if dom.tns + dom.tew > cap_tp {
            return false;
        }
        let max_e = (cap_tp.saturating_sub(dom.tns) as usize).min(15);
        for e in 0..=max_e {
            let em = (e as u8).max(dom.tew);
            if em > cap_tp {
                break;
            }
            let max_t = (cap_tp - em).min(15) as u32;
            let mut m = self.occ[e] & (((1u32 << (max_t + 1)) - 1) as u16);
            while m != 0 {
                let t = m.trailing_zeros() as usize;
                m &= m - 1;
                let idx = (e << 4) | t;
                if (dom.ns0 & self.ns0_or[idx]) == 0 || (dom.ns1 & self.ns1_or[idx]) == 0 {
                    continue;
                }
                if self.cells[idx]
                    .iter()
                    .any(|r| r.may_share_choice(dom, cph, oc))
                {
                    return true;
                }
            }
        }
        false
    }
}

/// Read-only parallel commit log (`σ_QT`/`σ_stop_QT` locked steps, `σ_hull`, and `σ_pstop`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub(crate) struct ReadOnlyCommitLog {
    qt_steps: Vec<(NsTuple, Card)>,
    hull_roots: Vec<PubDom>,
    pstop_roots: Vec<PubDom>,
}

const SIG_AMBIG: u8 = u8::MAX;

pub(crate) type GuardMarks = (usize, usize, usize, usize, usize, usize);

pub(crate) struct StrictProfileGuard {
    pub(crate) hull: ShapeSet,
    pub(crate) read_only: bool,
    /// Per-call flag: `true` if `read_only` stopped at an unhinted declarer choice (`n_legal > 1`).
    pub(crate) ro_unhinted_stop: bool,
    /// Per-call flag: `true` if search stopped at a `hull_roots`-locked declarer node.
    pub(crate) lock_stop: bool,
    /// Per-call flag: `true` if a failing choice followed a non-input hint or cashout/`σ_pstop` lock.
    non_input_refute: bool,
    /// Exact immutable set of caller-supplied input hint keys (shared zero-copy across RO workers).
    input_hints: Arc<FastHashSet<u64>>,
    /// Exact `(tns, tew)` suffix occupancy of locked input hints: bit `tns` of `input_free[tew]`
    /// is `1` iff zero input hints have `(tns' >= tns && tew' >= tew)` (O(1) hint-free subtree test).
    input_free: [u16; 16],
    /// Exact `(tns, tew)` occupancy of all active hints (O(1) pre-filter before 22-bit consensus).
    hint_grid: [u16; 16],
    grid_undo: Vec<(u8, u8)>,
    /// Exact 22-bit `(sig14_with_led_suit, tew, tns)` consensus over input hints (`4,194,304`
    /// virtual buckets: >99.6% collision-free even on 17K-hint overlays, O(1) `Arc` snapshot) +
    /// tiny transactional overlay `dyn_sig` for dynamic hints.
    /// Encoding: `0` = absent, `1..=52` = unique `Card(v - 1)`, `255` = 2+ distinct cards.
    input_sig: Arc<FastHashMap<u32, u8>>,
    dyn_sig: FastHashMap<u32, u8>,
    dyn_sig_undo: Vec<(u32, u8)>,
    qt_locked_ns: FastHashMap<NsTuple, Card>,
    qt_locked_undo: Vec<NsTuple>,
    /// Committed `σ_hull` subtree roots (input-free, disjoint from `pstop_roots` and `dyn_doms`).
    hull_roots: DomGrid,
    /// Committed `σ_pstop` subtree roots (input-free, disjoint from `hull_roots` and `dyn_doms`).
    pstop_roots: DomGrid,
    /// All dynamic hints and cashout envelopes committed in `input_free` space.
    dyn_doms: DomGrid,
    /// Persistent pure-public sure-tricks solver for `canonical_pub_hull` subtrees.
    free_solver: Solver,
    /// Per-guard cache of `(pk ^ pv, target)` multi-shape `ph` probes that failed or aborted.
    hull_miss: FastHashSet<(u64, u8)>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) ro_log: ReadOnlyCommitLog,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
pub(crate) struct StrictGuardSnapshot {
    hull: ShapeSet,
    input_hints: Arc<FastHashSet<u64>>,
    input_free: [u16; 16],
    hint_grid: [u16; 16],
    input_sig: Arc<FastHashMap<u32, u8>>,
    dyn_sig: FastHashMap<u32, u8>,
    qt_locked_ns: FastHashMap<NsTuple, Card>,
    hull_roots: DomGrid,
    pstop_roots: DomGrid,
    dyn_doms: DomGrid,
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn make_free_solver(tt_mb: usize) -> Solver {
    let mut sv = Solver::new(SolveConfig {
        tt_mb,
        max_nodes: None,
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    sv.set_record_hints(false);
    sv
}

impl StrictProfileGuard {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn new(hull: ShapeSet, hints: &[(u64, Card)]) -> Self {
        let mut input_free = [0xFFFFu16; 16];
        let mut hint_grid = [0u16; 16];
        let mut in_hints = FastHashSet::default();
        let mut in_sig = FastHashMap::default();
        if !hints.is_empty() {
            in_hints.reserve(hints.len());
            in_sig.reserve(hints.len());
        }
        // Replay slice identically to `apply_hint_slice` (last-write-wins on duplicate keys).
        let mut key_card = FastHashMap::default();
        if !hints.is_empty() {
            key_card.reserve(hints.len());
            for &(k, c) in hints {
                key_card.insert(k, c);
            }
        }
        for (&k, &c) in &key_card {
            in_hints.insert(k);
            let tns = (key_tns(k) & 15) as usize;
            let tew = (key_tew(k) & 15) as usize;
            let clr = !(((1u32 << (tns + 1)) - 1) as u16);
            for slot in &mut input_free[..=tew] {
                *slot &= clr;
            }
            hint_grid[tew] |= 1u16 << tns;
            let s22 = ((k >> 42) & 0x3F_FFFF) as u32;
            let enc = c.0 + 1;
            in_sig
                .entry(s22)
                .and_modify(|v| {
                    if *v != enc {
                        *v = SIG_AMBIG;
                    }
                })
                .or_insert(enc);
        }
        Self {
            hull,
            read_only: false,
            ro_unhinted_stop: false,
            lock_stop: false,
            non_input_refute: false,
            input_hints: Arc::new(in_hints),
            input_free,
            hint_grid,
            grid_undo: Vec::new(),
            input_sig: Arc::new(in_sig),
            dyn_sig: FastHashMap::default(),
            dyn_sig_undo: Vec::new(),
            qt_locked_ns: FastHashMap::default(),
            qt_locked_undo: Vec::new(),
            hull_roots: DomGrid::default(),
            pstop_roots: DomGrid::default(),
            dyn_doms: DomGrid::default(),
            free_solver: make_free_solver(2),
            hull_miss: FastHashSet::default(),
            ro_log: ReadOnlyCommitLog::default(),
        }
    }

    #[inline]
    pub(crate) fn reset_call_flags(&mut self) {
        self.ro_unhinted_stop = false;
        self.lock_stop = false;
        self.non_input_refute = false;
    }

    /// True iff a non-aborted `false` return proves NO public strategy extending input `hints`
    /// can make the target on all layouts of the queried state.
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn exact_sigma_refuted(&self) -> bool {
        !self.ro_unhinted_stop && !self.lock_stop && !self.non_input_refute
    }

    #[inline]
    pub(crate) fn note_failed_forced_move(&mut self, table_key: Option<u64>) {
        if !self.non_input_refute && !table_key.is_some_and(|k| self.input_hints.contains(&k)) {
            self.non_input_refute = true;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn snapshot(&self) -> StrictGuardSnapshot {
        StrictGuardSnapshot {
            hull: self.hull,
            input_hints: Arc::clone(&self.input_hints),
            input_free: self.input_free,
            hint_grid: self.hint_grid,
            input_sig: Arc::clone(&self.input_sig),
            dyn_sig: self.dyn_sig.clone(),
            qt_locked_ns: self.qt_locked_ns.clone(),
            hull_roots: self.hull_roots.clone(),
            pstop_roots: self.pstop_roots.clone(),
            dyn_doms: self.dyn_doms.clone(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn from_read_only_snapshot(snap: &StrictGuardSnapshot) -> Self {
        Self {
            hull: snap.hull,
            read_only: true,
            ro_unhinted_stop: false,
            lock_stop: false,
            non_input_refute: false,
            input_hints: Arc::clone(&snap.input_hints),
            input_free: snap.input_free,
            hint_grid: snap.hint_grid,
            grid_undo: Vec::new(),
            input_sig: Arc::clone(&snap.input_sig),
            dyn_sig: snap.dyn_sig.clone(),
            dyn_sig_undo: Vec::new(),
            qt_locked_ns: snap.qt_locked_ns.clone(),
            qt_locked_undo: Vec::new(),
            hull_roots: snap.hull_roots.clone(),
            pstop_roots: snap.pstop_roots.clone(),
            dyn_doms: snap.dyn_doms.clone(),
            free_solver: make_free_solver(1),
            hull_miss: FastHashSet::default(),
            ro_log: ReadOnlyCommitLog::default(),
        }
    }

    /// Resets per-shape read-only worker state in O(1) when loaded from the current wave snapshot
    /// (`load_read_only_strict_profile` installs a fresh snapshot each wave).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn reset_from_snapshot(&mut self, snap: &StrictGuardSnapshot) {
        self.hull = snap.hull;
        self.read_only = true;
        self.reset_call_flags();
        if !Arc::ptr_eq(&self.input_hints, &snap.input_hints) {
            self.input_hints = Arc::clone(&snap.input_hints);
            self.input_free = snap.input_free;
            self.input_sig = Arc::clone(&snap.input_sig);
            self.hull_miss.clear();
        }
        self.hint_grid = snap.hint_grid;
        self.dyn_sig.clone_from(&snap.dyn_sig);
        self.ro_log.qt_steps.clear();
        self.ro_log.hull_roots.clear();
        self.ro_log.pstop_roots.clear();
        self.qt_locked_undo.clear();
        self.qt_locked_ns.clone_from(&snap.qt_locked_ns);
        self.hull_roots.clone_from(&snap.hull_roots);
        self.pstop_roots.clone_from(&snap.pstop_roots);
        self.dyn_doms.clone_from(&snap.dyn_doms);
    }

    /// Fast per-shape reset within the same read-only wave (`input_hints`/`input_sig`/`dyn_sig`
    /// are never mutated while `read_only == true`; any per-shape `qt_locked_ns`/`hull_roots`/
    /// `pstop_roots`/`dyn_doms` entries roll back in O(|logged|) via their undo stacks).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn reset_within_ro_wave(&mut self, snap: &StrictGuardSnapshot) {
        self.reset_call_flags();
        self.ro_log.qt_steps.clear();
        self.ro_log.hull_roots.clear();
        self.ro_log.pstop_roots.clear();
        while let Some(t) = self.qt_locked_undo.pop() {
            self.qt_locked_ns.remove(&t);
        }
        if self.hull_roots.len() != snap.hull_roots.len() {
            self.hull_roots.truncate(snap.hull_roots.len());
        }
        if self.pstop_roots.len() != snap.pstop_roots.len() {
            self.pstop_roots.truncate(snap.pstop_roots.len());
        }
        if self.dyn_doms.len() != snap.dyn_doms.len() {
            self.dyn_doms.truncate(snap.dyn_doms.len());
        }
    }

    /// Deterministically validates & merges read-only cashout, `σ_hull`, and `σ_pstop` records.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn try_merge_ro_log(&mut self, log: &ReadOnlyCommitLog, ctx: &RootContext) -> bool {
        let cph = ctx.cards_per_hand;
        let oc = &ctx.opp_counts;
        for r in &log.hull_roots {
            if !self.is_input_free(r.tns, r.tew)
                || self.has_dyn_descendant(r)
                || self.overlaps_pstop(r, cph, oc)
                || log
                    .pstop_roots
                    .iter()
                    .any(|pr| r.may_share_choice(pr, cph, oc))
                || log
                    .qt_steps
                    .iter()
                    .any(|&(t, _)| r.may_dominate_cashout_tup(t))
            {
                return false;
            }
        }
        for r in &log.pstop_roots {
            if !self.is_input_free(r.tns, r.tew)
                || self.has_dyn_descendant(r)
                || self.overlaps_hull(r, cph, oc)
                || log
                    .qt_steps
                    .iter()
                    .any(|&(t, _)| r.may_dominate_cashout_tup(t))
            {
                return false;
            }
        }
        for (idx, &(t, c)) in log.qt_steps.iter().enumerate() {
            if self.qt_locked_ns.get(&t).is_some_and(|&ec| ec != c)
                || self.tup_hits_free_root(t)
                || log.qt_steps[..idx]
                    .iter()
                    .any(|&(pt, pc)| pt == t && pc != c)
            {
                return false;
            }
        }
        for &r in &log.hull_roots {
            if !self.is_hull_locked_dom(&r) {
                self.hull_roots.push(r);
            }
        }
        for &r in &log.pstop_roots {
            if !self.is_pstop_locked_dom(&r) {
                self.pstop_roots.push(r);
            }
        }
        for &(t, c) in &log.qt_steps {
            if self.qt_locked_ns.insert(t, c).is_none() {
                self.qt_locked_undo.push(t);
                if self.is_input_free(t.0, t.1) {
                    self.dyn_doms.push(PubDom::cashout_envelope(t));
                }
            }
        }
        true
    }

    #[inline]
    pub(crate) fn marks(&self) -> GuardMarks {
        (
            self.grid_undo.len(),
            self.dyn_sig_undo.len(),
            self.qt_locked_undo.len(),
            self.hull_roots.len(),
            self.pstop_roots.len(),
            self.dyn_doms.len(),
        )
    }

    #[inline]
    pub(crate) fn finish(&mut self, m: GuardMarks, commit: bool, top_level: bool) {
        if commit {
            // In `read_only` workers, retain per-shape undo logs so `reset_within_ro_wave` can
            // unwind a winning shape back to the exact wave snapshot in O(|logged|).
            if top_level && !self.read_only {
                self.grid_undo.truncate(m.0);
                self.dyn_sig_undo.truncate(m.1);
                self.qt_locked_undo.truncate(m.2);
                self.hull_roots.clear_undo_keep_entries();
                self.pstop_roots.clear_undo_keep_entries();
                self.dyn_doms.clear_undo_keep_entries();
            }
        } else {
            while self.grid_undo.len() > m.0 {
                if let Some((tns, tew)) = self.grid_undo.pop() {
                    self.hint_grid[tew as usize] &= !(1u16 << tns);
                }
            }
            while self.dyn_sig_undo.len() > m.1 {
                if let Some((s22, prev)) = self.dyn_sig_undo.pop() {
                    if prev == 0 {
                        self.dyn_sig.remove(&s22);
                    } else {
                        self.dyn_sig.insert(s22, prev);
                    }
                }
            }
            while self.qt_locked_undo.len() > m.2 {
                if let Some(t) = self.qt_locked_undo.pop() {
                    self.qt_locked_ns.remove(&t);
                }
            }
            self.hull_roots.truncate(m.3);
            self.pstop_roots.truncate(m.4);
            self.dyn_doms.truncate(m.5);
        }
    }

    #[inline]
    fn is_input_free(&self, tns: u8, tew: u8) -> bool {
        (self.input_free[(tew & 15) as usize] & (1u16 << (tns & 15))) != 0
    }

    /// Records a newly inserted dynamic hint `(key, card)` at `state`.
    #[inline]
    pub(crate) fn record_dyn_hint(&mut self, state: &State, key: u64, card: Card) {
        let tns = key_tns(key) & 15;
        let tew = key_tew(key) & 15;
        let tb = 1u16 << tns;
        if (self.hint_grid[tew as usize] & tb) == 0 {
            self.grid_undo.push((tns, tew));
            self.hint_grid[tew as usize] |= tb;
        }
        let s22 = ((key >> 42) & 0x3F_FFFF) as u32;
        let prev_dyn = self.dyn_sig.get(&s22).copied();
        let base = prev_dyn.unwrap_or_else(|| self.input_sig.get(&s22).copied().unwrap_or(0));
        let enc = card.0 + 1;
        let next = if base == 0 || base == enc {
            enc
        } else {
            SIG_AMBIG
        };
        if prev_dyn != Some(next) {
            self.dyn_sig_undo.push((s22, prev_dyn.unwrap_or(0)));
            self.dyn_sig.insert(s22, next);
        }
        let st_tns = state.tricks_ns;
        let st_tew = state.tricks_played.saturating_sub(st_tns);
        if self.is_input_free(st_tns, st_tew) {
            self.dyn_doms.push(PubDom::of(state));
        }
    }

    /// Exact 22-bit `(sig14, tew, tns)` consensus query: `0` = zero active hints match, `1..=52` =
    /// every active hint plays `Card(v - 1)`, `255` = 2+ distinct cards.
    #[inline]
    fn sig_consensus(&self, tns: u8, tew: u8, sig14: u16) -> u8 {
        if (self.hint_grid[(tew & 15) as usize] & (1u16 << (tns & 15))) == 0 {
            return 0;
        }
        let s22 = pack_sig22(tns, tew, sig14);
        if !self.dyn_sig.is_empty() {
            if let Some(&v) = self.dyn_sig.get(&s22) {
                return v;
            }
        }
        self.input_sig.get(&s22).copied().unwrap_or(0)
    }

    #[inline]
    fn is_hull_locked_dom(&self, dom: &PubDom) -> bool {
        self.is_input_free(dom.tns, dom.tew) && self.hull_roots.any_dominates(dom)
    }

    #[inline]
    fn is_pstop_locked_dom(&self, dom: &PubDom) -> bool {
        self.is_input_free(dom.tns, dom.tew) && self.pstop_roots.any_dominates(dom)
    }

    #[inline]
    fn overlaps_pstop(&self, dom: &PubDom, cph: u8, oc: &[u8; 4]) -> bool {
        self.pstop_roots.any_shares_choice(dom, cph, oc)
    }

    #[inline]
    fn overlaps_hull(&self, dom: &PubDom, cph: u8, oc: &[u8; 4]) -> bool {
        self.hull_roots.any_shares_choice(dom, cph, oc)
    }

    #[inline]
    fn has_dyn_descendant(&self, dom: &PubDom) -> bool {
        self.dyn_doms.any_dominated_by(dom)
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    #[inline]
    pub(crate) fn is_in_hull_domain(&self, state: &State) -> bool {
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        self.is_input_free(tns, tew) && self.is_hull_locked_dom(&PubDom::of(state))
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    #[inline]
    pub(crate) fn is_in_pstop_domain(&self, state: &State) -> bool {
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        self.is_input_free(tns, tew) && self.is_pstop_locked_dom(&PubDom::of(state))
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    #[inline]
    pub(crate) fn probe_qt_only(&self, state: &State) -> Option<Card> {
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        self.qt_locked_ns
            .get(&(
                tns,
                tew,
                state_lead_tl_ls(state),
                pack_hand64(&state.ns_cards[0]),
                pack_hand64(&state.ns_cards[1]),
            ))
            .copied()
    }

    /// If `state` is already bound to a single-valued `σ_QT`/`σ_stop_QT` step or `σ_pstop`
    /// subtree, returns its exact forced public card so sibling branches and rungs follow it
    /// seamlessly (zero self-lock failures and zero fusion!).
    #[inline]
    pub(crate) fn probe_locked_card(&self, state: &State, trump: Option<Suit>) -> Option<Card> {
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        if !self.qt_locked_ns.is_empty() {
            let tup = (
                tns,
                tew,
                state_lead_tl_ls(state),
                pack_hand64(&state.ns_cards[0]),
                pack_hand64(&state.ns_cards[1]),
            );
            if let Some(&c) = self.qt_locked_ns.get(&tup) {
                return Some(c);
            }
        }
        if !self.pstop_roots.is_empty()
            && self.is_input_free(tns, tew)
            && self.is_pstop_locked_dom(&PubDom::of(state))
        {
            return Some(pub_stop::choose_move(state, trump));
        }
        None
    }

    /// True if `state` lies inside a committed `σ_hull` subtree (so no unhinted decision may
    /// override `σ_hull`).
    #[inline]
    pub(crate) fn is_locked_for_new_hint(&self, state: &State) -> bool {
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        !self.hull_roots.is_empty()
            && self.is_input_free(tns, tew)
            && self.is_hull_locked_dom(&PubDom::of(state))
    }

    #[inline]
    fn tup_hits_free_root(&self, tup: NsTuple) -> bool {
        self.is_input_free(tup.0, tup.1)
            && (self.hull_roots.any_dominates_tup(tup) || self.pstop_roots.any_dominates_tup(tup))
    }

    #[inline]
    fn push_pstop_root(&mut self, dom: PubDom) {
        if !self.is_pstop_locked_dom(&dom) {
            self.pstop_roots.push(dom);
            #[cfg(not(target_arch = "wasm32"))]
            if self.read_only {
                self.ro_log.pstop_roots.push(dom);
            }
        }
    }

    #[inline]
    fn push_hull_root(&mut self, dom: PubDom) {
        if !self.is_hull_locked_dom(&dom) {
            self.hull_roots.push(dom);
            #[cfg(not(target_arch = "wasm32"))]
            if self.read_only {
                self.ro_log.hull_roots.push(dom);
            }
        }
    }

    /// Certifies `target_total_ns` on input-hint-free subtrees (`is_input_free(tns, tew)`, zero
    /// `dyn_doms` descendants), either across `state` via O(1) shape-independent `σ_pstop` (handles
    /// arbitrary-slack defender leads, trump draws, and length runs even when freak shapes exist in
    /// `hull`!) or across all of `canonical_pub_hull` via `σ_hull`. Returns `(made, nodes_used)`.
    pub(crate) fn try_commit_hull_sure_tricks(
        &mut self,
        state: &State,
        pub_void: u8,
        ctx: &RootContext,
        target_total_ns: u8,
        rem_budget: u64,
        #[cfg(not(target_arch = "wasm32"))] deadline: Option<std::time::Instant>,
    ) -> (bool, u64) {
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        if !self.is_input_free(tns, tew) {
            return (false, 0);
        }
        let dom = PubDom::of(state);
        if self.has_dyn_descendant(&dom) {
            return (false, 0);
        }
        let need_rem = target_total_ns - state.tricks_ns;
        let rem = state.remaining_tricks_ctx(ctx);
        let cph = ctx.cards_per_hand;
        let oc = &ctx.opp_counts;
        let overlaps_p = self.overlaps_pstop(&dom, cph, oc);
        let ph_opt = if !overlaps_p {
            canonical_pub_hull(state, self.hull, pub_void, ctx)
        } else {
            None
        };
        // 1. Instant O(1) full quick-tricks / defender-lead stop-cashout over public hull `ph`
        //    (zero nodes; certifies ALL public-consistent shapes in `hull` simultaneously!).
        if let Some(ref ph) = ph_opt {
            let qt_hit = if ph.lead.is_declarer_side() {
                crate::quick_tricks::quick_tricks_ns_makes(ph, ctx, need_rem).is_some()
            } else {
                rem >= 3
                    && crate::quick_tricks::ns_stop_cashout_with_ranks(ph, ctx, need_rem).is_some()
            };
            if qt_hit {
                self.push_hull_root(dom);
                return (true, 0);
            }
            // Exact single-shape or concrete-leaf post-set solve via `free_solver` (full `PartitionTT`
            // + `QuickTricks` + `DdSolver`, zero 200-shape blowup!).
            let locked_h = self.is_hull_locked_dom(&dom);
            let is_full_hull = state.valid_shapes == ph.valid_shapes
                && state.pinned_e == ph.pinned_e
                && state.pinned_w == ph.pinned_w;
            if rem_budget >= 8 && (is_full_hull || ph.floating == [0; 4] || locked_h) {
                #[cfg(not(target_arch = "wasm32"))]
                self.free_solver.set_deadline(deadline);
                self.free_solver.reset_search_limits(Some(rem_budget));
                let (ok, _) = self.free_solver.can_make(ph, ctx, target_total_ns);
                #[cfg(not(target_arch = "wasm32"))]
                self.free_solver.set_deadline(None);
                let used = self.free_solver.nodes();
                if ok && !self.free_solver.aborted() {
                    self.push_hull_root(dom);
                    return (true, used);
                }
                return (false, used);
            }
        }
        // 2. Instant O(1) shape-independent `σ_pstop` over private `state` (zero nodes; handles
        //    arbitrary-slack defender runs, 2-2/3-1 trump draws, and 3-3/4-2 length cashouts even
        //    when 7-0/5-0 outlier shapes remain in `hull`!). Keep `rem <= 5` cross-shape ruffing
        //    endgames eligible for `σ_hull` first so outlier shapes aren't locked out by `σ_pstop`.
        if rem > 5
            && !self.overlaps_hull(&dom, cph, oc)
            && pub_stop::verify_makes(state, ctx, need_rem)
        {
            self.push_pstop_root(dom);
            return (true, 0);
        }
        // 3. Anytime public-hull `ph` solve at any remaining depth (no fixed cap — scales linearly
        //    with `rem_budget` and memoizes misses per `(ph, target, cap_bucket)` so a failing
        //    public state is probed once instead of per shape; when `ph` wins, one `free_solver`
        //    search certifies every public-consistent shape in `hull` simultaneously!).
        if let Some(ref ph) = ph_opt {
            if rem_budget >= 64 {
                let div: u64 = if self.read_only { 16 } else { 8 };
                let cap = (rem_budget / div).max(64).min(rem_budget);
                #[cfg(not(target_arch = "wasm32"))]
                let dl_cap = if let Some(dl) = deadline {
                    let us = dl.saturating_duration_since(std::time::Instant::now()).as_micros();
                    if us == 0 {
                        return (false, rem_budget.max(1));
                    }
                    (us.saturating_mul(2)).min(cap as u128) as u64
                } else {
                    cap
                };
                #[cfg(target_arch = "wasm32")]
                let dl_cap = cap;
                let pk = public_strategy_key(ph, ctx.trump) ^ ((pub_void as u64) << 1);
                let exact_mk = (pk, target_total_ns);
                let cap_bucket = (cap.leading_zeros() as u8) | 0x80;
                let cap_mk = (pk, target_total_ns.wrapping_mul(17) ^ cap_bucket);
                if !self.hull_miss.contains(&exact_mk) && !self.hull_miss.contains(&cap_mk) {
                    #[cfg(not(target_arch = "wasm32"))]
                    self.free_solver.set_deadline(deadline);
                    self.free_solver.reset_search_limits(Some(dl_cap.max(1)));
                    let (ok, _) = self.free_solver.can_make(ph, ctx, target_total_ns);
                    let ab = self.free_solver.aborted();
                    #[cfg(not(target_arch = "wasm32"))]
                    self.free_solver.set_deadline(None);
                    let used = self.free_solver.nodes();
                    if ok && !ab {
                        self.push_hull_root(dom);
                        return (true, used);
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    if ab && (dl_cap < cap || deadline.is_some_and(|dl| std::time::Instant::now() >= dl)) {
                        if deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
                            return (false, rem_budget.max(1));
                        }
                        return (false, used);
                    }
                    if self.hull_miss.len() < 32_768 {
                        self.hull_miss.insert(if ab { cap_mk } else { exact_mk });
                    }
                    if rem_budget <= used {
                        return (false, used);
                    }
                }
            }
        }
        if rem <= 5
            && !self.overlaps_hull(&dom, cph, oc)
            && pub_stop::verify_makes(state, ctx, need_rem)
        {
            self.push_pstop_root(dom);
            return (true, 0);
        }
        (false, 0)
    }

    #[inline]
    fn resolve_fixed_step(
        &self,
        tup: NsTuple,
        ns: &[[SuitMask; 4]; 2],
        pending: &[(NsTuple, Card)],
    ) -> Result<Option<Card>, ()> {
        if self.tup_hits_free_root(tup) {
            return Err(());
        }
        let sig = ns_state_sig14(tup.0, tup.1, tup.2, ns);
        let sc = self.sig_consensus(tup.0, tup.1, sig);
        if sc == SIG_AMBIG {
            return Err(());
        }
        let mut req = if sc != 0 { Some(Card(sc - 1)) } else { None };
        if let Some(&lc) = self.qt_locked_ns.get(&tup) {
            if req.is_some_and(|r| r != lc) {
                return Err(());
            }
            req = Some(lc);
        }
        if !pending.is_empty() {
            if let Some(&(_, pc)) = pending.iter().find(|&&(pt, _)| pt == tup) {
                if req.is_some_and(|r| r != pc) {
                    return Err(());
                }
                req = Some(pc);
            }
        }
        Ok(req)
    }

    #[inline]
    fn commit_qt_steps(&mut self, steps: &[(NsTuple, Card)]) {
        for &(t, c) in steps {
            if self.qt_locked_ns.insert(t, c).is_none() {
                self.qt_locked_undo.push(t);
                if self.is_input_free(t.0, t.1) {
                    self.dyn_doms.push(PubDom::cashout_envelope(t));
                }
                #[cfg(not(target_arch = "wasm32"))]
                if self.read_only {
                    self.ro_log.qt_steps.push((t, c));
                }
            }
        }
    }

    /// Traces `need` consecutive hint-consistent declarer-lead NS tricks across `(opp_cur, mino,
    /// mo, sf)` (following exact 22-bit hint consensus + `qt_locked_ns` + `pending`, including
    /// hinted ruffs/entries/trump draws/length runs, with canonical public fallback on unhinted
    /// steps). Stops as soon as `need` tricks are certified so later overtrick choices stay free.
    #[allow(clippy::too_many_arguments)]
    fn trace_qt_cashout(
        &self,
        mut ns: [[SuitMask; 4]; 2],
        mut li: usize,
        tns: u8,
        tew: u8,
        mut opp_cur: [SuitMask; 4],
        mut mino: [u8; 4],
        mut mo: [u8; 4],
        mut sf: [u8; 4],
        tr_idx: Option<usize>,
        need: usize,
        hull_seed: Option<(&State, u8, &RootContext)>,
        pending: &[(NsTuple, Card)],
        out: &mut [(NsTuple, Card); 26],
    ) -> bool {
        if need == 0 {
            return true;
        }
        let mut hull_plan: Option<(usize, [(Card, Card); 13])> = None;
        let mut hull_aligned = hull_seed.is_some();

        for j in 0..need {
            let tj = tns + j as u8;
            let pi = 1 - li;
            let lead_p = ns_index_player(li);
            let t0 = (
                tj,
                tew,
                pack_lead_tl_ls(lead_p, 0, 0),
                pack_hand64(&ns[0]),
                pack_hand64(&ns[1]),
            );
            let Ok(fix0) = self.resolve_fixed_step(t0, &ns, pending) else {
                return false;
            };
            let lc = if let Some(fc) = fix0 {
                fc
            } else {
                if hull_aligned {
                    if let Some((st, pv, ctx)) = hull_seed {
                        let hp = *hull_plan
                            .get_or_insert_with(|| canonical_hull_qt_plan(st, self.hull, pv, ctx));
                        if j < hp.0 && hp.0 >= need {
                            hp.1[j].0
                        } else {
                            hull_aligned = false;
                            pub_stop::cash_lead(&ns, li, &opp_cur, tr_idx)
                        }
                    } else {
                        pub_stop::cash_lead(&ns, li, &opp_cur, tr_idx)
                    }
                } else {
                    pub_stop::cash_lead(&ns, li, &opp_cur, tr_idx)
                }
            };
            let ls = lc.suit_idx();
            if (ns[li][ls] & lc.bit()) == 0 || sf[ls] == 0 {
                return false;
            }
            if hull_aligned {
                if let Some((hq, ref hpl)) = hull_plan {
                    if j >= hq || hpl[j].0 != lc {
                        hull_aligned = false;
                    }
                }
            }

            let mut ns_mid = ns;
            ns_mid[li][ls] &= !lc.bit();
            let t1 = (
                tj,
                tew,
                pack_lead_tl_ls(lead_p, 2, ls as u8),
                pack_hand64(&ns_mid[0]),
                pack_hand64(&ns_mid[1]),
            );
            let Ok(fix1) = self.resolve_fixed_step(t1, &ns_mid, pending) else {
                return false;
            };
            let pc = if let Some(fc) = fix1 {
                fc
            } else if hull_aligned && hull_plan.is_some_and(|(hq, _)| j < hq) {
                hull_plan.unwrap().1[j].1
            } else {
                hull_aligned = false;
                pub_stop::cash_partner(&ns_mid, pi, lc, &opp_cur, tr_idx)
            };
            let ps = pc.suit_idx();
            if (ns_mid[pi][ps] & pc.bit()) == 0 || (ps != ls && ns_mid[pi][ls] != 0) {
                return false;
            }
            if hull_aligned {
                if let Some((hq, ref hpl)) = hull_plan {
                    if j >= hq || hpl[j].1 != pc {
                        hull_aligned = false;
                    }
                }
            }

            // `sf[ls] > 0` already guarantees neither defender can ruff `ls`.
            let win_li = if ps == ls {
                let (wl, wc) = if pc.rank() > lc.rank() {
                    (pi, pc)
                } else {
                    (li, lc)
                };
                if opp_cur[ls] != 0 && wc.bit() <= opp_cur[ls] {
                    return false;
                }
                wl
            } else if Some(ps) == tr_idx {
                pi
            } else {
                if opp_cur[ls] != 0 && lc.bit() <= opp_cur[ls] {
                    return false;
                }
                li
            };

            ns_mid[pi][ps] &= !pc.bit();
            out[2 * j] = (t0, lc);
            out[2 * j + 1] = (t1, pc);
            if j + 1 >= need {
                return true;
            }
            ns = ns_mid;
            li = win_li;

            let had_void = mino[ls] == 0;
            mino[ls] = mino[ls].saturating_sub(1);
            sf[ls] = sf[ls].saturating_sub(1);
            mo[ls] = mo[ls].saturating_sub(1);
            if mo[ls] == 0 {
                opp_cur[ls] = 0;
                if Some(ls) == tr_idx {
                    sf = [13; 4];
                }
            }
            if had_void && tr_idx.is_some_and(|ti| mo[ti] > 0) {
                for s2 in 0..4 {
                    if s2 != ls && Some(s2) != tr_idx {
                        mino[s2] = mino[s2].saturating_sub(1);
                        sf[s2] = sf[s2].saturating_sub(1);
                    }
                }
            }
        }
        true
    }

    /// Certifies `>= need_rem` consecutive hint-consistent NS tricks from declarer-lead `state`
    /// (`trick_len == 0`) in O(1) with zero search nodes — even inside active input hints.
    pub(crate) fn try_commit_qt_cashout(
        &mut self,
        state: &State,
        pub_void: u8,
        ctx: &RootContext,
        need_rem: u8,
    ) -> u8 {
        let rem = state.remaining_tricks_ctx(ctx);
        if need_rem == 0 || need_rem > rem || state.has_cond() {
            return 0;
        }
        let tr_idx = ctx.trump.map(Suit::index);
        let li0 = state.lead.ns_index();
        let lh = state.ns_cards[li0];
        let ph = state.ns_cards[1 - li0];
        let mut opp_cur = [0u16; 4];
        let mut any_m = false;
        let mut ceil = 0u8;
        for s in 0..4 {
            let o = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
            opp_cur[s] = o;
            if (lh[s] | ph[s]) > o {
                any_m |= lh[s] != 0;
                ceil += (lh[s].count_ones() as u8).max(ph[s].count_ones() as u8);
            } else if let Some(ti) = tr_idx {
                if s != ti && lh[s] != 0 && ph[s] == 0 && ph[ti] != 0 {
                    any_m = true;
                    ceil += lh[s].count_ones().min(ph[ti].count_ones()) as u8;
                }
            }
        }
        if !any_m || ceil < need_rem {
            return 0;
        }
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        let (mino, mo) = suit_opp_extremes(state, state.valid_shapes, &opp_cur, ctx);
        for s in 0..4 {
            if mo[s] == 0 {
                opp_cur[s] = 0;
            }
        }
        let mut sf = [13u8; 4];
        if let Some(ti) = tr_idx {
            if mo[ti] > 0 {
                for s in 0..4 {
                    if s != ti {
                        sf[s] = mino[s];
                    }
                }
            }
        }
        let need = need_rem as usize;
        let mut steps = [((0u8, 0u8, 0u8, 0u64, 0u64), Card(0)); 26];
        if !self.trace_qt_cashout(
            state.ns_cards,
            li0,
            tns,
            tew,
            opp_cur,
            mino,
            mo,
            sf,
            tr_idx,
            need,
            Some((state, pub_void, ctx)),
            &[],
            &mut steps,
        ) {
            return 0;
        }
        self.commit_qt_steps(&steps[..2 * need]);
        need_rem
    }

    /// Certifies `>= need_rem` consecutive hint-consistent NS tricks from defender-lead `state`
    /// (`trick_len == 0`) in O(1) with zero search nodes across `state.valid_shapes` — handles
    /// hinted & unhinted 2nd/4th-hand stops, master ruffs, trump draws, entries, and length runs!
    pub(crate) fn try_commit_stop_cashout(
        &mut self,
        state: &State,
        ctx: &RootContext,
        need_rem: u8,
    ) -> u8 {
        let rem = state.remaining_tricks_ctx(ctx);
        if need_rem == 0 || need_rem > rem || state.has_cond() || state.valid_shapes.is_empty() {
            return 0;
        }
        let opp = state_opp(state);
        let h_n = state.ns_cards[0];
        let h_s = state.ns_cards[1];
        let tr_idx = ctx.trump.map(Suit::index);
        let is_e1 = state.lead == Player::East;
        let mut def1_sh = [ShapeSet::EMPTY; 4];
        let mut any_suit = false;
        for ls in 0..4 {
            if opp[ls] == 0 {
                continue;
            }
            let pe = state.played_e[ls] as usize;
            let max_e = ctx.opp_counts[ls].saturating_sub(state.played_w[ls]) as usize;
            let sh = if is_e1 {
                if pe + 1 <= 13 {
                    state.valid_shapes.and(ctx.mask_ge[ls][pe + 1])
                } else {
                    ShapeSet::EMPTY
                }
            } else if max_e > 0 {
                state.valid_shapes.and(ctx.mask_le[ls][max_e - 1])
            } else {
                ShapeSet::EMPTY
            };
            if sh.is_empty() {
                continue;
            }
            if (h_n[ls] | h_s[ls]) <= opp[ls] {
                let can_ruff = tr_idx.is_some_and(|ti| {
                    ls != ti
                        && ((h_n[ls] == 0 && h_n[ti] != 0) || (h_s[ls] == 0 && h_s[ti] != 0))
                });
                if !can_ruff {
                    return 0;
                }
            }
            def1_sh[ls] = sh;
            any_suit = true;
        }
        if !any_suit {
            return 0;
        }

        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        let li2 = state.lead.next().ns_index();
        let li4 = 1 - li2;
        let h2 = state.ns_cards[li2];
        let h4 = state.ns_cards[li4];
        let ns0_root = pack_hand64(&h_n);
        let ns1_root = pack_hand64(&h_s);
        let need_after = (need_rem - 1) as usize;
        let is_e3 = !is_e1;

        let top_card = |s: usize, m: SuitMask| Card::new(Suit::from_usize(s), 15 - m.leading_zeros() as u8);
        let low_card = |s: usize, m: SuitMask| Card::new(Suit::from_usize(s), m.trailing_zeros() as u8);
        let winning_ruff = |tr: usize, tm: SuitMask, must_beat_opp: bool| -> Option<Card> {
            if tm == 0 {
                return None;
            }
            if !must_beat_opp || opp[tr] == 0 {
                return Some(low_card(tr, tm));
            }
            let top_o = 15 - opp[tr].leading_zeros() as u8;
            let above = tm & !(((1u16 << top_o) << 1) - 1);
            (above != 0).then(|| low_card(tr, above))
        };
        let is_legal = |hand: &[SuitMask; 4], ls: usize, c: Card| -> bool {
            let cs = c.suit_idx();
            (hand[cs] & c.bit()) != 0 && (cs == ls || hand[ls] == 0)
        };

        let mut pending: Vec<(NsTuple, Card)> = Vec::with_capacity(4 * (2 + 2 * need_after));
        let mut sub_steps = [((0u8, 0u8, 0u8, 0u64, 0u64), Card(0)); 26];

        for ls in 0..4 {
            let sh_ls = def1_sh[ls];
            if sh_ls.is_empty() {
                continue;
            }
            let pe_ls = state.played_e[ls] as usize;
            let max_e_ls = ctx.opp_counts[ls].saturating_sub(state.played_w[ls]) as usize;
            let def3_void_sh = if is_e3 {
                sh_ls.and(ctx.mask_eq[ls][pe_ls])
            } else {
                sh_ls.and(ctx.mask_eq[ls][max_e_ls])
            };
            let def3_can_void = !def3_void_sh.is_empty();
            let def3_can_ruff = tr_idx.is_some_and(|tr| {
                if ls == tr || !def3_can_void || opp[tr] == 0 {
                    return false;
                }
                let pe_tr = state.played_e[tr] as usize;
                let max_e_tr = ctx.opp_counts[tr].saturating_sub(state.played_w[tr]) as usize;
                if is_e3 {
                    pe_tr + 1 <= 13 && !def3_void_sh.and(ctx.mask_ge[tr][pe_tr + 1]).is_empty()
                } else {
                    max_e_tr > 0 && !def3_void_sh.and(ctx.mask_le[tr][max_e_tr - 1]).is_empty()
                }
            });

            let t_c2 = (
                tns,
                tew,
                pack_lead_tl_ls(state.lead, 1, ls as u8),
                ns0_root,
                ns1_root,
            );
            let Ok(fix2) = self.resolve_fixed_step(t_c2, &state.ns_cards, &pending) else {
                return 0;
            };
            let mut c2_buf = [Card(0); 2];
            let mut n_c2 = 0usize;
            if let Some(fc2) = fix2 {
                if !is_legal(&h2, ls, fc2) {
                    return 0;
                }
                c2_buf[0] = fc2;
                n_c2 = 1;
            } else if h2[ls] != 0 {
                let m2 = !def3_can_ruff && h2[ls] > opp[ls];
                let m4 = (!def3_can_ruff && h4[ls] > opp[ls])
                    || tr_idx.is_some_and(|tr| {
                        ls != tr
                            && h4[ls] == 0
                            && winning_ruff(tr, h4[tr], def3_can_ruff).is_some()
                    });
                if m2 {
                    c2_buf[n_c2] = top_card(ls, h2[ls]);
                    n_c2 += 1;
                }
                if m4 && (!m2 || (h2[ls] & (h2[ls] - 1)) != 0) {
                    c2_buf[n_c2] = low_card(ls, h2[ls]);
                    n_c2 += 1;
                }
            } else {
                if let Some(tr) = tr_idx {
                    if ls != tr {
                        if let Some(rc) = winning_ruff(tr, h2[tr], def3_can_ruff) {
                            c2_buf[n_c2] = rc;
                            n_c2 += 1;
                        }
                    }
                }
                let m4 = (!def3_can_ruff && h4[ls] > opp[ls])
                    || tr_idx.is_some_and(|tr| {
                        ls != tr
                            && h4[ls] == 0
                            && winning_ruff(tr, h4[tr], def3_can_ruff).is_some()
                    });
                if m4 && n_c2 < 2 {
                    c2_buf[n_c2] = pub_stop::pick_idle_discard(li2, &state.ns_cards, &opp, tr_idx);
                    n_c2 += 1;
                }
            }
            if n_c2 == 0 {
                return 0;
            }

            // Compute post-trick-0 opponent suit bounds on `sh_ls` lazily (once per `ls`).
            let (mut mino_a, mut mo_a) = suit_opp_extremes(state, sh_ls, &opp, ctx);
            mino_a[ls] = mino_a[ls].saturating_sub(1);
            mo_a[ls] = mo_a[ls].saturating_sub(1);
            if def3_can_void {
                for s2 in 0..4 {
                    if s2 != ls {
                        mino_a[s2] = mino_a[s2].saturating_sub(1);
                    }
                }
            }
            let mut opp_a = opp;
            for s in 0..4 {
                if mo_a[s] == 0 {
                    opp_a[s] = 0;
                }
            }
            let mut sf_a = [13u8; 4];
            if let Some(ti) = tr_idx {
                if mo_a[ti] > 0 {
                    for s in 0..4 {
                        if s != ti {
                            sf_a[s] = mino_a[s];
                        }
                    }
                }
            }

            let mut suit_ok = false;
            'try_c2: for &c2 in &c2_buf[..n_c2] {
                let mut ns_m = state.ns_cards;
                ns_m[li2][c2.suit_idx()] &= !c2.bit();
                let t_c4 = (
                    tns,
                    tew,
                    pack_lead_tl_ls(state.lead, 3, ls as u8),
                    pack_hand64(&ns_m[0]),
                    pack_hand64(&ns_m[1]),
                );
                let Ok(fix4) = self.resolve_fixed_step(t_c4, &ns_m, &pending) else {
                    continue;
                };
                let c2_stops = if Some(c2.suit_idx()) == tr_idx && Some(ls) != tr_idx {
                    !def3_can_ruff || opp[tr_idx.unwrap()] == 0 || c2.bit() > opp[tr_idx.unwrap()]
                } else {
                    c2.suit_idx() == ls && !def3_can_ruff && c2.bit() > opp[ls]
                };
                let mut c4_buf = [Card(0); 2];
                let mut n_c4 = 0usize;
                if let Some(fc4) = fix4 {
                    if !is_legal(&h4, ls, fc4) {
                        continue;
                    }
                    c4_buf[0] = fc4;
                    n_c4 = 1;
                } else if h4[ls] != 0 {
                    if c2_stops {
                        c4_buf[n_c4] = low_card(ls, h4[ls]);
                        n_c4 += 1;
                        let tc = top_card(ls, h4[ls]);
                        if c2.suit_idx() == ls && tc.rank() > c2.rank() {
                            c4_buf[n_c4] = tc;
                            n_c4 += 1;
                        }
                    } else if !def3_can_ruff && h4[ls] > opp[ls] {
                        c4_buf[0] = top_card(ls, h4[ls]);
                        n_c4 = 1;
                    }
                } else if c2_stops {
                    c4_buf[0] = pub_stop::pick_idle_discard(li4, &ns_m, &opp, tr_idx);
                    n_c4 = 1;
                } else if let Some(tr) = tr_idx {
                    if ls != tr {
                        if let Some(rc) = winning_ruff(tr, h4[tr], def3_can_ruff) {
                            c4_buf[0] = rc;
                            n_c4 = 1;
                        }
                    }
                }

                for &c4 in &c4_buf[..n_c4] {
                    // Verify `(c2, c4)` wins trick 0 unconditionally against every legal `(d1, d3)`.
                    let c4_over_c2 = if c4.suit_idx() == c2.suit_idx() {
                        c4.rank() > c2.rank()
                    } else if Some(c4.suit_idx()) == tr_idx {
                        true
                    } else if Some(c2.suit_idx()) == tr_idx || c2.suit_idx() == ls {
                        false
                    } else {
                        c4.suit_idx() == ls
                    };
                    let (win_li, wc) = if c4_over_c2 { (li4, c4) } else { (li2, c2) };
                    let wins_t0 = if Some(wc.suit_idx()) == tr_idx && Some(ls) != tr_idx {
                        let tr = wc.suit_idx();
                        !def3_can_ruff || opp[tr] == 0 || wc.bit() > opp[tr]
                    } else if wc.suit_idx() == ls {
                        !def3_can_ruff && (opp[ls] == 0 || wc.bit() > opp[ls])
                    } else {
                        false
                    };
                    if !wins_t0 {
                        continue;
                    }
                    let mut ns_after = ns_m;
                    ns_after[li4][c4.suit_idx()] &= !c4.bit();
                    if self.trace_qt_cashout(
                        ns_after,
                        win_li,
                        tns + 1,
                        tew,
                        opp_a,
                        mino_a,
                        mo_a,
                        sf_a,
                        tr_idx,
                        need_after,
                        None,
                        &pending,
                        &mut sub_steps,
                    ) {
                        pending.push((t_c2, c2));
                        pending.push((t_c4, c4));
                        pending.extend_from_slice(&sub_steps[..2 * need_after]);
                        suit_ok = true;
                        break 'try_c2;
                    }
                }
            }
            if !suit_ok {
                return 0;
            }
        }

        self.commit_qt_steps(&pending);
        need_rem
    }
}

/// Clamps `min_rank` for positive `PartitionTT` entries under `strict_follow_no_pos_shortcuts`
/// to `low_rank(ns_s)` so defender rank generalization never alters relative NS/EW ordering.
#[inline]
pub(crate) fn strict_pos_rel_k(state: &State, min_rank: &[u8; 4], live: &[SuitMask; 4]) -> [u8; 4] {
    let mut clamped = *min_rank;
    for s in 0..4 {
        let ns_s = state.ns_cards[0][s] | state.ns_cards[1][s];
        if ns_s != 0 {
            clamped[s] = clamped[s].min(ns_s.trailing_zeros() as u8);
        }
    }
    min_rank_to_rel_k(&clamped, live)
}
