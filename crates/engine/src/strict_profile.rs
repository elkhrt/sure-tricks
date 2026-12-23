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
pub(crate) fn pack_lead_tl(lead: Player, trick_len: u8) -> u8 {
    ((lead.index() as u8) << 2) | (trick_len & 3)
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
fn pop_follow_or_non_trump(hand: &mut [SuitMask; 4], ls: usize, tr_idx: Option<usize>) -> Option<Card> {
    if hand[ls] != 0 {
        return Some(pop_low_card(hand, ls));
    }
    // Prefer discarding a lowest card from a non-trump suit.
    for ds in 0..4 {
        if Some(ds) != tr_idx && hand[ds] != 0 {
            return Some(pop_low_card(hand, ds));
        }
    }
    None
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

/// Per-led-suit deterministic defender-lead stopper response + follow-up cashout plan:
/// `(c_2nd, c_4th, win_ns_idx, q_after, plan_after)`.
pub(crate) type StopSuitPlan = (Card, Card, usize, usize, [(Card, Card); 13]);

/// Canonical, 100% public-information defender-on-lead stopper + cashout plan across `hull`.
/// Returns `Some(per_suit)` iff for EVERY suit `ls` leadable by `state.lead` across `hull`, N/S
/// has a defender-card-independent `(c_2nd, c_4th)` response that unconditionally wins trick 1.
pub(crate) fn canonical_hull_stop_plan(
    state: &State,
    hull: ShapeSet,
    pub_void: u8,
    ctx: &RootContext,
) -> Option<[Option<StopSuitPlan>; 4]> {
    if state.trick_len != 0 || state.lead.is_declarer_side() {
        return None;
    }
    let rem = state.remaining_tricks_ctx(ctx) as usize;
    if rem == 0 {
        return None;
    }
    let (shapes, opp) = filter_public_shapes(state, hull, pub_void, ctx);
    if shapes.is_empty() {
        return None;
    }
    let is_e1 = state.lead == Player::East;
    let is_e3 = !is_e1;
    let li2 = state.lead.next().ns_index();
    let li4 = 1 - li2;
    let tr_idx = ctx.trump.map(Suit::index);
    let (min_opp, max_opp) = suit_opp_extremes(state, shapes, &opp, ctx);
    let empty = [(Card(0), Card(0)); 13];
    let mut out: [Option<StopSuitPlan>; 4] = [None; 4];
    let mut any_suit = false;

    for ls in 0..4 {
        if opp[ls] == 0 {
            continue;
        }
        let pe_ls = state.played_e[ls] as usize;
        let max_e_ls = ctx.opp_counts[ls].saturating_sub(state.played_w[ls]) as usize;
        // Can `def1` hold >= 1 card of `ls` across `shapes`?
        let def1_has = if is_e1 {
            pe_ls + 1 <= 13 && !shapes.and(ctx.mask_ge[ls][pe_ls + 1]).is_empty()
        } else {
            max_e_ls > 0 && !shapes.and(ctx.mask_le[ls][max_e_ls - 1]).is_empty()
        };
        if !def1_has {
            continue;
        }
        any_suit = true;
        // Shapes where `def1` leads `ls` AND `def3` is void in `ls`.
        let def3_void_sh = if is_e3 {
            shapes.and(ctx.mask_eq[ls][pe_ls])
        } else {
            shapes.and(ctx.mask_eq[ls][max_e_ls])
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

        let top_opp_ls = 15 - opp[ls].leading_zeros() as u8;
        let h2 = state.ns_cards[li2];
        let h4 = state.ns_cards[li4];
        let pick_stop = || -> Option<(Card, Card, usize, [[SuitMask; 4]; 2])> {
            // Try winning in `ls` (2nd-hand master, else 4th-hand master) when unruffable by 3rd hand.
            if !def3_can_ruff {
                let m2_ok = h2[ls] != 0 && (15 - h2[ls].leading_zeros() as u8) > top_opp_ls;
                let m4_ok = h4[ls] != 0 && (15 - h4[ls].leading_zeros() as u8) > top_opp_ls;
                // Evaluate both candidates (when both exist) and choose the one yielding more
                // follow-up cashout tricks (deterministic tie-break: 2nd-hand first).
                let mut cand: [Option<(Card, Card, usize, [[SuitMask; 4]; 2])>; 2] = [None, None];
                if m2_ok {
                    let mut ns = state.ns_cards;
                    let c2 = pop_top_card(&mut ns[li2], ls);
                    if let Some(c4) = pop_follow_or_non_trump(&mut ns[li4], ls, tr_idx) {
                        let wli = if c4.suit_idx() == ls && c4.rank() > c2.rank() {
                            li4
                        } else {
                            li2
                        };
                        cand[0] = Some((c2, c4, wli, ns));
                    }
                }
                if m4_ok {
                    let mut ns = state.ns_cards;
                    if let Some(c2) = pop_follow_or_non_trump(&mut ns[li2], ls, tr_idx) {
                        if ns[li4][ls] != 0 {
                            let c4 = pop_top_card(&mut ns[li4], ls);
                            let wli = if c2.suit_idx() == ls && c2.rank() > c4.rank() {
                                li2
                            } else {
                                li4
                            };
                            cand[1] = Some((c2, c4, wli, ns));
                        }
                    }
                }
                match (cand[0], cand[1]) {
                    (Some(a), None) => return Some(a),
                    (None, Some(b)) => return Some(b),
                    (Some(a), Some(b)) => {
                        // Prefer whichever winner hand yields the longer cashout when `a.2 != b.2`.
                        if a.2 == b.2 || rem <= 1 {
                            return Some(a);
                        }
                        let mut opp_a = opp;
                        if opp[ls].count_ones() == 1 {
                            opp_a[ls] = 0;
                        }
                        let mut mo = max_opp;
                        mo[ls] = mo[ls].saturating_sub(1);
                        let mut sf = [13u8; 4];
                        if let Some(tr) = tr_idx {
                            if mo[tr] > 0 {
                                for s in 0..4 {
                                    if s != tr {
                                        let dec = u8::from(s == ls || def3_can_void);
                                        sf[s] = min_opp[s].saturating_sub(dec);
                                    }
                                }
                            }
                        }
                        let qa = build_qt_plan_rec(
                            &a.3, a.2, &opp_a, sf, mo, ctx.trump, rem - 1, 2, empty, 0,
                        )
                        .0;
                        let qb = build_qt_plan_rec(
                            &b.3, b.2, &opp_a, sf, mo, ctx.trump, rem - 1, 2, empty, 0,
                        )
                        .0;
                        return Some(if qb > qa { b } else { a });
                    }
                    (None, None) => {}
                }
            }
            // Trump contract: unconditional master ruff in 2nd or 4th hand when void in `ls`.
            if let Some(tr) = tr_idx {
                if ls != tr {
                    if h2[ls] == 0
                        && h2[tr] != 0
                        && (!def3_can_ruff || opp[tr] == 0 || h2[tr] > opp[tr])
                    {
                        let mut ns = state.ns_cards;
                        let c2 = pop_top_card(&mut ns[li2], tr);
                        if let Some(c4) = pop_follow_or_non_trump(&mut ns[li4], ls, tr_idx) {
                            return Some((c2, c4, li2, ns));
                        }
                    }
                    if h4[ls] == 0
                        && h4[tr] != 0
                        && (!def3_can_ruff || opp[tr] == 0 || h4[tr] > opp[tr])
                    {
                        let mut ns = state.ns_cards;
                        if let Some(c2) = pop_follow_or_non_trump(&mut ns[li2], ls, tr_idx) {
                            let c4 = pop_top_card(&mut ns[li4], tr);
                            return Some((c2, c4, li4, ns));
                        }
                    }
                }
            }
            None
        };

        let (c2, c4, win_li, ns_after) = pick_stop()?;
        let (q_after, plan_after) = if rem <= 1 {
            (0, empty)
        } else {
            let mut opp_after = opp;
            if opp[ls].count_ones() == 1 {
                opp_after[ls] = 0;
            }
            let mut mo = max_opp;
            mo[ls] = mo[ls].saturating_sub(1);
            let mut sf = [13u8; 4];
            if let Some(tr) = tr_idx {
                if mo[tr] > 0 {
                    for s in 0..4 {
                        if s != tr {
                            let dec = u8::from(s == ls || def3_can_void);
                            sf[s] = min_opp[s].saturating_sub(dec);
                        }
                    }
                }
            }
            build_qt_plan_rec(
                &ns_after,
                win_li,
                &opp_after,
                sf,
                mo,
                ctx.trump,
                rem - 1,
                2,
                empty,
                0,
            )
        };
        out[ls] = Some((c2, c4, win_li, q_after, plan_after));
    }

    any_suit.then_some(out)
}

pub(crate) type NsTuple = (u8, u8, u8, u64, u64);

/// Monotone public-history dominance coordinate: for every legal play `(s, pv) -> (s', pv')`,
/// `PubDom::of(s, pv).dominates(&PubDom::of(s', pv'))` holds unconditionally.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PubDom {
    tns: u8,
    tew: u8,
    ns0: u64,
    ns1: u64,
    pe: [u8; 4],
    pw: [u8; 4],
}

impl PubDom {
    #[inline]
    pub(crate) fn of(state: &State) -> Self {
        Self {
            tns: state.tricks_ns,
            tew: state.tricks_played.saturating_sub(state.tricks_ns),
            ns0: pack_hand64(&state.ns_cards[0]),
            ns1: pack_hand64(&state.ns_cards[1]),
            pe: state.played_e,
            pw: state.played_w,
        }
    }

    /// Upper-envelope coordinate for a defender-independent cashout tuple `(tj, tew, ns0, ns1)`:
    /// every actual game state hitting that tuple is dominated by `r` only if `r.dominates(&env)`.
    #[inline]
    fn cashout_envelope(tup: NsTuple) -> Self {
        Self {
            tns: tup.0,
            tew: tup.1,
            ns0: tup.3,
            ns1: tup.4,
            pe: [13; 4],
            pw: [13; 4],
        }
    }

    #[inline]
    pub(crate) fn dominates(&self, other: &Self) -> bool {
        // Intentionally ignores `pv` (which is not part of `public_strategy_key`) so `hull_roots`
        // and `dyn_doms` are 100% disjoint on `public_strategy_key` as well as full histories.
        self.tns <= other.tns
            && self.tew <= other.tew
            && (other.ns0 & !self.ns0) == 0
            && (other.ns1 & !self.ns1) == 0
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
}

/// Read-only parallel commit record (either a `σ_QT`/`σ_stop_QT` cashout or a `σ_hull` root).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct QtCommitRecord {
    pk: u64,
    is_stop: bool,
    q_free: u8,
    need_rem: u8,
    root: NsTuple,
    /// All locked `NsTuple` steps (and subset checked against `qt_root_ns`).
    locked_steps: Vec<NsTuple>,
    root_check_steps: Vec<NsTuple>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub(crate) struct ReadOnlyCommitLog {
    qt: Vec<QtCommitRecord>,
    hull_roots: Vec<PubDom>,
}

pub(crate) type GuardMarks = (usize, usize, usize, usize, usize, usize, usize, usize);

pub(crate) struct StrictProfileGuard {
    pub(crate) hull: ShapeSet,
    pub(crate) read_only: bool,
    /// Exact `(tns, tew)` suffix occupancy of locked input hints: bit `tns` of `input_free[tew]`
    /// is `1` iff zero input hints have `(tns' >= tns && tew' >= tew)` (O(1) hint-free subtree test!).
    input_free: [u16; 16],
    /// Exact `(tns, tew)` occupancy of all active hints (O(1) pre-filter before `sig_bloom`).
    hint_grid: [u16; 16],
    grid_undo: Vec<(u8, u8)>,
    sig_bloom: [u64; 256],
    bloom_undo: Vec<u16>,
    qt_locked_ns: FastHashSet<NsTuple>,
    qt_locked_undo: Vec<NsTuple>,
    qt_root_ns: FastHashSet<NsTuple>,
    qt_root_undo: Vec<NsTuple>,
    pub(crate) qt_exact: FastHashMap<u64, u8>,
    qt_exact_undo: Vec<u64>,
    pub(crate) stop_exact: FastHashMap<u64, u8>,
    stop_exact_undo: Vec<u64>,
    /// Committed `σ_hull` subtree roots (all with `tew >= input_free_tew`, disjoint from `dyn_doms`).
    hull_roots: Vec<PubDom>,
    /// All dynamic hints and cashout envelopes committed at `tew >= input_free_tew`.
    dyn_doms: Vec<PubDom>,
    /// Persistent pure-public sure-tricks solver for `canonical_pub_hull` subtrees.
    free_solver: Solver,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) ro_log: ReadOnlyCommitLog,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
pub(crate) struct StrictGuardSnapshot {
    hull: ShapeSet,
    input_free: [u16; 16],
    hint_grid: [u16; 16],
    sig_bloom: [u64; 256],
    qt_root_ns: FastHashSet<NsTuple>,
    qt_exact: FastHashMap<u64, u8>,
    stop_exact: FastHashMap<u64, u8>,
    hull_roots: Vec<PubDom>,
    dyn_doms: Vec<PubDom>,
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
        let mut g = Self {
            hull,
            read_only: false,
            input_free: [0xFFFF; 16],
            hint_grid: [0; 16],
            grid_undo: Vec::new(),
            sig_bloom: [0u64; 256],
            bloom_undo: Vec::new(),
            qt_locked_ns: FastHashSet::default(),
            qt_locked_undo: Vec::new(),
            qt_root_ns: FastHashSet::default(),
            qt_root_undo: Vec::new(),
            qt_exact: FastHashMap::default(),
            qt_exact_undo: Vec::new(),
            stop_exact: FastHashMap::default(),
            stop_exact_undo: Vec::new(),
            hull_roots: Vec::new(),
            dyn_doms: Vec::new(),
            free_solver: make_free_solver(2),
            ro_log: ReadOnlyCommitLog::default(),
        };
        for &(k, _) in hints {
            let tns = key_tns(k) as usize;
            let tew = key_tew(k) as usize;
            // Clear all `(t <= tns, e <= tew)`: an input hint at `(tns, tew)` is reachable from them.
            let clr = !(((1u32 << (tns + 1)) - 1) as u16);
            for slot in &mut g.input_free[..=tew] {
                *slot &= clr;
            }
            g.record_hint_key(k, false);
        }
        g
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn snapshot(&self) -> StrictGuardSnapshot {
        StrictGuardSnapshot {
            hull: self.hull,
            input_free: self.input_free,
            hint_grid: self.hint_grid,
            sig_bloom: self.sig_bloom,
            qt_root_ns: self.qt_root_ns.clone(),
            qt_exact: self.qt_exact.clone(),
            stop_exact: self.stop_exact.clone(),
            hull_roots: self.hull_roots.clone(),
            dyn_doms: self.dyn_doms.clone(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn from_read_only_snapshot(snap: &StrictGuardSnapshot) -> Self {
        Self {
            hull: snap.hull,
            read_only: true,
            input_free: snap.input_free,
            hint_grid: snap.hint_grid,
            grid_undo: Vec::new(),
            sig_bloom: snap.sig_bloom,
            bloom_undo: Vec::new(),
            qt_locked_ns: FastHashSet::default(),
            qt_locked_undo: Vec::new(),
            qt_root_ns: snap.qt_root_ns.clone(),
            qt_root_undo: Vec::new(),
            qt_exact: snap.qt_exact.clone(),
            qt_exact_undo: Vec::new(),
            stop_exact: snap.stop_exact.clone(),
            stop_exact_undo: Vec::new(),
            hull_roots: snap.hull_roots.clone(),
            dyn_doms: snap.dyn_doms.clone(),
            free_solver: make_free_solver(1),
            ro_log: ReadOnlyCommitLog::default(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn reset_from_snapshot(&mut self, snap: &StrictGuardSnapshot) {
        self.hull = snap.hull;
        self.read_only = true;
        self.input_free = snap.input_free;
        self.hint_grid = snap.hint_grid;
        self.sig_bloom = snap.sig_bloom;
        self.ro_log.qt.clear();
        self.ro_log.hull_roots.clear();
        if self.qt_root_ns.len() != snap.qt_root_ns.len() {
            self.qt_root_ns.clone_from(&snap.qt_root_ns);
        }
        if self.qt_exact.len() != snap.qt_exact.len() {
            self.qt_exact.clone_from(&snap.qt_exact);
        }
        if self.stop_exact.len() != snap.stop_exact.len() {
            self.stop_exact.clone_from(&snap.stop_exact);
        }
        if self.hull_roots.len() != snap.hull_roots.len() {
            self.hull_roots.clone_from(&snap.hull_roots);
        }
        if self.dyn_doms.len() != snap.dyn_doms.len() {
            self.dyn_doms.clone_from(&snap.dyn_doms);
        }
    }

    /// Deterministically validates & merges read-only cashout and `σ_hull` records into `self`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn try_merge_ro_log(&mut self, log: &ReadOnlyCommitLog) -> bool {
        // 1. Validate all `hull_roots` against current `dyn_doms` AND against `log.qt`.
        for r in &log.hull_roots {
            if !self.is_input_free(r.tns, r.tew) || self.has_dyn_descendant(r) {
                return false;
            }
            for qr in &log.qt {
                if qr.locked_steps.iter().any(|&t| r.may_dominate_cashout_tup(t)) {
                    return false;
                }
            }
        }
        // 2. Validate all `qt` records against current `qt_exact`/`stop_exact`, `qt_root_ns`, and `hull_roots`.
        for r in &log.qt {
            let map = if r.is_stop {
                &self.stop_exact
            } else {
                &self.qt_exact
            };
            if let Some(&pq) = map.get(&r.pk) {
                if pq < r.need_rem {
                    return false;
                }
                continue;
            }
            if r.root_check_steps
                .iter()
                .any(|t| self.qt_root_ns.contains(t))
            {
                return false;
            }
            if r.locked_steps.iter().any(|&t| {
                self.is_input_free(t.0, t.1)
                    && self.hull_roots.iter().any(|hr| hr.may_dominate_cashout_tup(t))
            }) {
                return false;
            }
        }
        // 3. Commit atomically.
        for &r in &log.hull_roots {
            if !self.is_hull_locked_dom(&r) {
                self.hull_roots.push(r);
            }
        }
        for r in &log.qt {
            let map = if r.is_stop {
                &self.stop_exact
            } else {
                &self.qt_exact
            };
            if map.contains_key(&r.pk) {
                continue;
            }
            self.qt_root_ns.insert(r.root);
            for &t in &r.locked_steps {
                self.qt_locked_ns.insert(t);
                if self.is_input_free(t.0, t.1) {
                    self.dyn_doms.push(PubDom::cashout_envelope(t));
                }
            }
            if r.is_stop {
                self.stop_exact.insert(r.pk, r.q_free);
            } else {
                self.qt_exact.insert(r.pk, r.q_free);
            }
        }
        true
    }

    #[inline]
    pub(crate) fn marks(&self) -> GuardMarks {
        (
            self.grid_undo.len(),
            self.bloom_undo.len(),
            self.qt_locked_undo.len(),
            self.qt_root_undo.len(),
            self.qt_exact_undo.len(),
            self.stop_exact_undo.len(),
            self.hull_roots.len(),
            self.dyn_doms.len(),
        )
    }

    #[inline]
    pub(crate) fn finish(&mut self, m: GuardMarks, commit: bool, top_level: bool) {
        if commit {
            if top_level {
                self.grid_undo.truncate(m.0);
                self.bloom_undo.truncate(m.1);
                self.qt_locked_undo.truncate(m.2);
                self.qt_root_undo.truncate(m.3);
                self.qt_exact_undo.truncate(m.4);
                self.stop_exact_undo.truncate(m.5);
            }
        } else {
            while self.grid_undo.len() > m.0 {
                if let Some((tns, tew)) = self.grid_undo.pop() {
                    self.hint_grid[tew as usize] &= !(1u16 << tns);
                }
            }
            while self.bloom_undo.len() > m.1 {
                if let Some(sig) = self.bloom_undo.pop() {
                    self.sig_bloom[(sig >> 6) as usize] &= !(1u64 << (sig & 63));
                }
            }
            while self.qt_locked_undo.len() > m.2 {
                if let Some(t) = self.qt_locked_undo.pop() {
                    self.qt_locked_ns.remove(&t);
                }
            }
            while self.qt_root_undo.len() > m.3 {
                if let Some(t) = self.qt_root_undo.pop() {
                    self.qt_root_ns.remove(&t);
                }
            }
            while self.qt_exact_undo.len() > m.4 {
                if let Some(k) = self.qt_exact_undo.pop() {
                    self.qt_exact.remove(&k);
                }
            }
            while self.stop_exact_undo.len() > m.5 {
                if let Some(k) = self.stop_exact_undo.pop() {
                    self.stop_exact.remove(&k);
                }
            }
            self.hull_roots.truncate(m.6);
            self.dyn_doms.truncate(m.7);
        }
    }

    #[inline]
    fn is_input_free(&self, tns: u8, tew: u8) -> bool {
        (self.input_free[(tew & 15) as usize] & (1u16 << (tns & 15))) != 0
    }

    #[inline]
    fn record_hint_key(&mut self, key: u64, log_undo: bool) {
        let tns = key_tns(key) & 15;
        let tew = key_tew(key) & 15;
        let tb = 1u16 << tns;
        if (self.hint_grid[tew as usize] & tb) == 0 {
            if log_undo {
                self.grid_undo.push((tns, tew));
            }
            self.hint_grid[tew as usize] |= tb;
        }
        let sig = ((key >> 50) & 0x3FFF) as u16;
        let w = (sig >> 6) as usize;
        let bit = 1u64 << (sig & 63);
        if (self.sig_bloom[w] & bit) == 0 {
            if log_undo {
                self.bloom_undo.push(sig);
            }
            self.sig_bloom[w] |= bit;
        }
    }

    /// Records a newly inserted dynamic hint at `(state, key)`.
    #[inline]
    pub(crate) fn record_dyn_hint(&mut self, state: &State, key: u64) {
        self.record_hint_key(key, true);
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        if self.is_input_free(tns, tew) {
            self.dyn_doms.push(PubDom::of(state));
        }
    }

    #[inline]
    fn has_hint_sig(&self, tns: u8, tew: u8, sig: u16) -> bool {
        (self.hint_grid[(tew & 15) as usize] & (1u16 << (tns & 15))) != 0
            && (self.sig_bloom[(sig >> 6) as usize] & (1u64 << (sig & 63))) != 0
    }

    #[inline]
    fn is_hull_locked_dom(&self, dom: &PubDom) -> bool {
        self.is_input_free(dom.tns, dom.tew) && self.hull_roots.iter().any(|r| r.dominates(dom))
    }

    #[inline]
    fn has_dyn_descendant(&self, dom: &PubDom) -> bool {
        self.dyn_doms.iter().any(|d| dom.dominates(d))
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    #[inline]
    pub(crate) fn is_in_hull_domain(&self, state: &State) -> bool {
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        self.is_input_free(tns, tew) && self.is_hull_locked_dom(&PubDom::of(state))
    }

    /// True if `state` is already bound to a committed `σ_QT`/`σ_stop_QT` trajectory or `σ_hull`
    /// subtree (so no unhinted declarer decision may override it).
    #[inline]
    pub(crate) fn is_locked_for_new_hint(&self, state: &State) -> bool {
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        let ltl = pack_lead_tl(state.lead, state.trick_len);
        if !self.qt_locked_ns.is_empty()
            && self.qt_locked_ns.contains(&(
                tns,
                tew,
                ltl,
                pack_hand64(&state.ns_cards[0]),
                pack_hand64(&state.ns_cards[1]),
            ))
        {
            return true;
        }
        !self.hull_roots.is_empty()
            && self.is_input_free(tns, tew)
            && self.is_hull_locked_dom(&PubDom::of(state))
    }

    #[inline]
    fn tup_hits_hull_root(&self, tup: NsTuple) -> bool {
        !self.hull_roots.is_empty()
            && self.is_input_free(tup.0, tup.1)
            && self.hull_roots.iter().any(|r| r.may_dominate_cashout_tup(tup))
    }

    /// Certifies `target_total_ns` across ALL public-consistent layouts in `hull` when `(state, pv)`
    /// lies in a strictly hint-free subtree (`is_input_free(tns, tew)`, zero `dyn_doms`
    /// descendants), binding the subtree to the single canonical public strategy `σ_hull`.
    /// Returns `(made, nodes_used)`.
    pub(crate) fn try_commit_hull_sure_tricks(
        &mut self,
        state: &State,
        pub_void: u8,
        ctx: &RootContext,
        target_total_ns: u8,
        rem_budget: u64,
    ) -> (bool, u64) {
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        if !self.is_input_free(tns, tew) || rem_budget < 8 {
            return (false, 0);
        }
        let dom = PubDom::of(state);
        if self.has_dyn_descendant(&dom) {
            return (false, 0);
        }
        let Some(ph) = canonical_pub_hull(state, self.hull, pub_void, ctx) else {
            return (false, 0);
        };
        let is_full_hull = state.valid_shapes == ph.valid_shapes
            && state.pinned_e == ph.pinned_e
            && state.pinned_w == ph.pinned_w;
        // 1. Instant O(1) full quick-tricks / defender-lead stop-cashout over `ph` (captures all
        //    ruffing, unblocking, and multi-entry cashouts in ~50ns with zero search nodes).
        let need_rem = target_total_ns - state.tricks_ns;
        let qt_hit = if ph.lead.is_declarer_side() {
            crate::quick_tricks::quick_tricks_ns_makes(&ph, ctx, need_rem).is_some()
        } else {
            ph.remaining_tricks_ctx(ctx) >= 3
                && crate::quick_tricks::ns_stop_cashout_with_ranks(&ph, ctx, need_rem).is_some()
        };
        if qt_hit {
            if !self.is_hull_locked_dom(&dom) {
                self.hull_roots.push(dom);
                #[cfg(not(target_arch = "wasm32"))]
                if self.read_only {
                    self.ro_log.hull_roots.push(dom);
                }
            }
            return (true, 0);
        }
        // 2. Bounded full `PartitionTT` + `DdSolver` sure-tricks check on `ph`: unthrottled when
        //    `ph == state` or `ph` has collapsed to a concrete layout; compact probe when `ph` is
        //    strictly wider than `state` so multi-shape endgames certify in ~100 nodes without ever
        //    stalling shallow multi-shape nodes.
        let cap = if is_full_hull || ph.floating == [0; 4] {
            rem_budget
        } else {
            (rem_budget / 16).clamp(1, 2_048).min(rem_budget)
        };
        self.free_solver.reset_search_limits(Some(cap));
        let (ok, _) = self.free_solver.can_make(&ph, ctx, target_total_ns);
        let used = self.free_solver.nodes();
        if ok && !self.free_solver.aborted() {
            if !self.is_hull_locked_dom(&dom) {
                self.hull_roots.push(dom);
                #[cfg(not(target_arch = "wasm32"))]
                if self.read_only {
                    self.ro_log.hull_roots.push(dom);
                }
            }
            return (true, used);
        }
        (false, used)
    }

    /// Tries to certify `>= need_rem` consecutive hint-free NS cashout tricks from `state`.
    pub(crate) fn try_commit_qt_cashout(
        &mut self,
        state: &State,
        pub_void: u8,
        ctx: &RootContext,
        need_rem: u8,
    ) -> u8 {
        let li0 = state.lead.ns_index();
        let lh = state.ns_cards[li0];
        let ph = state.ns_cards[1 - li0];
        let mut any_m = false;
        let mut ceil = 0u8;
        for s in 0..4 {
            let o = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
            if (lh[s] | ph[s]) > o {
                any_m |= lh[s] != 0;
                ceil += (lh[s].count_ones() as u8).max(ph[s].count_ones() as u8);
            }
        }
        if !any_m || ceil < need_rem {
            return 0;
        }
        let pk = public_strategy_key(state, ctx.trump);
        if let Some(&prev_q) = self.qt_exact.get(&pk) {
            return if prev_q >= need_rem { prev_q } else { 0 };
        }
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        let (q_max, plan) = canonical_hull_qt_plan(state, self.hull, pub_void, ctx);
        if q_max < need_rem as usize {
            return 0;
        }
        let mut ns = state.ns_cards;
        let mut li = state.lead.ns_index();
        let mut q_free = 0usize;
        for (j, &(lc, pc)) in plan[..q_max].iter().enumerate() {
            let tj = tns + j as u8;
            let lead_p = ns_index_player(li);
            let ltl0 = pack_lead_tl(lead_p, 0);
            let ltl2 = pack_lead_tl(lead_p, 2);
            let t0 = (tj, tew, ltl0, pack_hand64(&ns[0]), pack_hand64(&ns[1]));
            if self.tup_hits_hull_root(t0) {
                break;
            }
            if j > 0
                && (self.has_hint_sig(tj, tew, ns_state_sig14(tj, tew, ltl0, &ns))
                    || (!self.qt_root_ns.is_empty() && self.qt_root_ns.contains(&t0)))
            {
                break;
            }
            let mut ns_mid = ns;
            ns_mid[li][lc.suit_idx()] &= !lc.bit();
            let t1 = (tj, tew, ltl2, pack_hand64(&ns_mid[0]), pack_hand64(&ns_mid[1]));
            if self.has_hint_sig(tj, tew, ns_state_sig14(tj, tew, ltl2, &ns_mid))
                || self.tup_hits_hull_root(t1)
            {
                break;
            }
            let pi = 1 - li;
            ns_mid[pi][pc.suit_idx()] &= !pc.bit();
            if pc.suit_idx() == lc.suit_idx() && pc.rank() > lc.rank() {
                li = pi;
            }
            ns = ns_mid;
            q_free = j + 1;
        }
        if q_free < need_rem as usize {
            return 0;
        }
        let mut ns = state.ns_cards;
        let mut li = state.lead.ns_index();
        let root_tup = (
            tns,
            tew,
            pack_lead_tl(state.lead, 0),
            pack_hand64(&ns[0]),
            pack_hand64(&ns[1]),
        );
        if self.qt_root_ns.insert(root_tup) {
            self.qt_root_undo.push(root_tup);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let mut ro_locked = if self.read_only {
            Vec::with_capacity(2 * q_free)
        } else {
            Vec::new()
        };
        #[cfg(not(target_arch = "wasm32"))]
        let mut ro_rchk = if self.read_only {
            Vec::with_capacity(q_free.saturating_sub(1))
        } else {
            Vec::new()
        };
        for (j, &(lc, pc)) in plan[..q_free].iter().enumerate() {
            let tj = tns + j as u8;
            let lead_p = ns_index_player(li);
            let t0 = (
                tj,
                tew,
                pack_lead_tl(lead_p, 0),
                pack_hand64(&ns[0]),
                pack_hand64(&ns[1]),
            );
            ns[li][lc.suit_idx()] &= !lc.bit();
            let t1 = (
                tj,
                tew,
                pack_lead_tl(lead_p, 2),
                pack_hand64(&ns[0]),
                pack_hand64(&ns[1]),
            );
            if !self.read_only {
                for t in [t0, t1] {
                    if self.qt_locked_ns.insert(t) {
                        self.qt_locked_undo.push(t);
                    }
                    if self.is_input_free(tj, tew) {
                        self.dyn_doms.push(PubDom::cashout_envelope(t));
                    }
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            if self.read_only {
                ro_locked.push(t0);
                ro_locked.push(t1);
                if j > 0 {
                    ro_rchk.push(t0);
                }
            }
            let pi = 1 - li;
            ns[pi][pc.suit_idx()] &= !pc.bit();
            if pc.suit_idx() == lc.suit_idx() && pc.rank() > lc.rank() {
                li = pi;
            }
        }
        let q_u8 = q_free as u8;
        self.qt_exact.insert(pk, q_u8);
        self.qt_exact_undo.push(pk);
        #[cfg(not(target_arch = "wasm32"))]
        if self.read_only {
            self.ro_log.qt.push(QtCommitRecord {
                pk,
                is_stop: false,
                q_free: q_u8,
                need_rem,
                root: root_tup,
                locked_steps: ro_locked,
                root_check_steps: ro_rchk,
            });
        }
        q_u8
    }

    /// Tries to certify `>= need_rem` consecutive hint-free NS tricks when a defender is on lead
    /// (`trick_len == 0`): unconditional stopper on every leadable suit + canonical cashout.
    pub(crate) fn try_commit_stop_cashout(
        &mut self,
        state: &State,
        pub_void: u8,
        ctx: &RootContext,
        need_rem: u8,
    ) -> u8 {
        // Fast O(1) stopper check: N/S must hold the master (or a trump with a void) in every live opp suit.
        let ns_u = [
            state.ns_cards[0][0] | state.ns_cards[1][0],
            state.ns_cards[0][1] | state.ns_cards[1][1],
            state.ns_cards[0][2] | state.ns_cards[1][2],
            state.ns_cards[0][3] | state.ns_cards[1][3],
        ];
        let tr_idx = ctx.trump.map(Suit::index);
        let has_tr = tr_idx.is_some_and(|t| ns_u[t] != 0);
        for s in 0..4 {
            let o = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
            if o != 0 && ns_u[s] <= o {
                let can_ruff = has_tr
                    && Some(s) != tr_idx
                    && (state.ns_cards[0][s] == 0 || state.ns_cards[1][s] == 0);
                if !can_ruff {
                    return 0;
                }
            }
        }
        let pk = public_strategy_key(state, ctx.trump);
        if let Some(&prev_q) = self.stop_exact.get(&pk) {
            return if prev_q >= need_rem { prev_q } else { 0 };
        }
        let Some(per_suit) = canonical_hull_stop_plan(state, self.hull, pub_void, ctx) else {
            return 0;
        };
        let tns = state.tricks_ns;
        let tew = state.tricks_played.saturating_sub(tns);
        let li2 = state.lead.next().ns_index();
        let ltl1 = pack_lead_tl(state.lead, 1);
        let ltl3 = pack_lead_tl(state.lead, 3);
        let t_c2 = (
            tns,
            tew,
            ltl1,
            pack_hand64(&state.ns_cards[0]),
            pack_hand64(&state.ns_cards[1]),
        );
        if self.has_hint_sig(tns, tew, ns_state_sig14(tns, tew, ltl1, &state.ns_cards))
            || self.tup_hits_hull_root(t_c2)
        {
            return 0;
        }

        let mut suit_q_free = [0usize; 4];
        let mut min_total = usize::MAX;
        for ls in 0..4 {
            let Some((c2, c4, win_li, q_after, plan)) = per_suit[ls] else {
                continue;
            };
            if 1 + q_after < need_rem as usize {
                return 0;
            }
            let mut ns_m = state.ns_cards;
            ns_m[li2][c2.suit_idx()] &= !c2.bit();
            let t_c4 = (tns, tew, ltl3, pack_hand64(&ns_m[0]), pack_hand64(&ns_m[1]));
            if self.has_hint_sig(tns, tew, ns_state_sig14(tns, tew, ltl3, &ns_m))
                || self.tup_hits_hull_root(t_c4)
            {
                return 0;
            }
            ns_m[1 - li2][c4.suit_idx()] &= !c4.bit();
            let mut ns = ns_m;
            let mut li = win_li;
            let mut qf = 0usize;
            for (j, &(lc, pc)) in plan[..q_after].iter().enumerate() {
                let tj = tns + 1 + j as u8;
                let lp = ns_index_player(li);
                let l0 = pack_lead_tl(lp, 0);
                let l2 = pack_lead_tl(lp, 2);
                let t0 = (tj, tew, l0, pack_hand64(&ns[0]), pack_hand64(&ns[1]));
                if self.has_hint_sig(tj, tew, ns_state_sig14(tj, tew, l0, &ns))
                    || self.tup_hits_hull_root(t0)
                    || (!self.qt_root_ns.is_empty() && self.qt_root_ns.contains(&t0))
                {
                    break;
                }
                let mut ns2 = ns;
                ns2[li][lc.suit_idx()] &= !lc.bit();
                let t1 = (tj, tew, l2, pack_hand64(&ns2[0]), pack_hand64(&ns2[1]));
                if self.has_hint_sig(tj, tew, ns_state_sig14(tj, tew, l2, &ns2))
                    || self.tup_hits_hull_root(t1)
                {
                    break;
                }
                let pi = 1 - li;
                ns2[pi][pc.suit_idx()] &= !pc.bit();
                if pc.suit_idx() == lc.suit_idx() && pc.rank() > lc.rank() {
                    li = pi;
                }
                ns = ns2;
                qf = j + 1;
            }
            if 1 + qf < need_rem as usize {
                return 0;
            }
            suit_q_free[ls] = qf;
            min_total = min_total.min(1 + qf);
        }
        if min_total == usize::MAX || min_total < need_rem as usize {
            return 0;
        }

        // Lock `t_c2` plus every suit's `t_c4` and `plan[0..qf]` steps.
        let root_tup = (
            tns,
            tew,
            pack_lead_tl(state.lead, 0),
            pack_hand64(&state.ns_cards[0]),
            pack_hand64(&state.ns_cards[1]),
        );
        if self.qt_root_ns.insert(root_tup) {
            self.qt_root_undo.push(root_tup);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let mut ro_locked = Vec::new();
        #[cfg(not(target_arch = "wasm32"))]
        let mut ro_rchk = Vec::new();
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut lock_tup = |this: &mut Self, t: NsTuple, check_root: bool| {
            if !this.read_only {
                if this.qt_locked_ns.insert(t) {
                    this.qt_locked_undo.push(t);
                }
                if this.is_input_free(t.0, t.1) {
                    this.dyn_doms.push(PubDom::cashout_envelope(t));
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            if this.read_only {
                ro_locked.push(t);
                if check_root {
                    ro_rchk.push(t);
                }
            }
            #[cfg(target_arch = "wasm32")]
            let _ = check_root;
        };
        lock_tup(self, t_c2, false);
        for ls in 0..4 {
            let Some((c2, c4, win_li, _, plan)) = per_suit[ls] else {
                continue;
            };
            let mut ns = state.ns_cards;
            ns[li2][c2.suit_idx()] &= !c2.bit();
            let t_c4 = (tns, tew, ltl3, pack_hand64(&ns[0]), pack_hand64(&ns[1]));
            lock_tup(self, t_c4, false);
            ns[1 - li2][c4.suit_idx()] &= !c4.bit();
            let mut li = win_li;
            for (j, &(lc, pc)) in plan[..suit_q_free[ls]].iter().enumerate() {
                let tj = tns + 1 + j as u8;
                let lp = ns_index_player(li);
                let t0 = (
                    tj,
                    tew,
                    pack_lead_tl(lp, 0),
                    pack_hand64(&ns[0]),
                    pack_hand64(&ns[1]),
                );
                lock_tup(self, t0, true);
                ns[li][lc.suit_idx()] &= !lc.bit();
                let t1 = (
                    tj,
                    tew,
                    pack_lead_tl(lp, 2),
                    pack_hand64(&ns[0]),
                    pack_hand64(&ns[1]),
                );
                lock_tup(self, t1, false);
                let pi = 1 - li;
                ns[pi][pc.suit_idx()] &= !pc.bit();
                if pc.suit_idx() == lc.suit_idx() && pc.rank() > lc.rank() {
                    li = pi;
                }
            }
        }
        let q_u8 = min_total as u8;
        self.stop_exact.insert(pk, q_u8);
        self.stop_exact_undo.push(pk);
        #[cfg(not(target_arch = "wasm32"))]
        if self.read_only {
            self.ro_log.qt.push(QtCommitRecord {
                pk,
                is_stop: true,
                q_free: q_u8,
                need_rem,
                root: root_tup,
                locked_steps: ro_locked,
                root_check_steps: ro_rchk,
            });
        }
        q_u8
    }
}

/// Clamps `min_rank` for positive `PartitionTT` entries under `strict_follow_no_pos_shortcuts`
/// so rank generalization applies only across defender cards strictly below all remaining N/S
/// cards in each suit (preserving identical `public_strategy_key` trajectories everywhere).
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
