use crate::state::{RootContext, State};
use crate::types::{low_rank, top_rank, Player, Suit, SuitMask};

/// Computes a provably sound lower bound on immediate tricks North/South can cash
/// starting from `state.lead` at trick start (`state.trick_len == 0`).
///
/// Returns `0` if `state.trick_len != 0`, `state.lead` is not on the declarer side,
/// no tricks remain, or `state.valid_shapes` is empty.
pub fn quick_tricks_ns(state: &State, ctx: &RootContext) -> u8 {
    quick_tricks_ns_with_ranks(state, ctx).0
}

/// Like `quick_tricks_ns`, but also returns a 100% sound `min_rank: [u8; 4]` witness
/// (`0..=12`, or `13` if no card rank in that suit mattered) for partition TT soundness.
pub fn quick_tricks_ns_with_ranks(state: &State, ctx: &RootContext) -> (u8, [u8; 4]) {
    if state.trick_len != 0 || !state.lead.is_declarer_side() || state.valid_shapes.is_empty() {
        return (0, [13; 4]);
    }
    let rem = ctx.cards_per_hand.saturating_sub(state.tricks_played);
    if rem == 0 {
        return (0, [13; 4]);
    }
    if state.has_cond() {
        // Universal NS quick tricks must use a single line safe across `valid_shapes ∪ cond_shapes`.
        let mut hull = *state;
        hull.valid_shapes = state.valid_shapes.or(state.cond_shapes);
        hull.cond_shapes = crate::types::ShapeSet::EMPTY;
        hull.alt_e = [0; 4];
        hull.alt_w = [0; 4];
        hull.cond_e = [0; 4];
        hull.cond_w = [0; 4];
        return quick_tricks_ns_with_ranks(&hull, ctx);
    }

    let mut opp = [0u16; 4];
    let leader_idx = state.lead.ns_index();
    let partner_idx = 1 - leader_idx;
    let leader_hand = state.ns_cards[leader_idx];
    let partner_hand = state.ns_cards[partner_idx];
    // Fast O(1) check: NS can cash >= 1 quick trick only if leader has a card in some suit `s`
    // where NS holds the master card above `opp[s]`.
    let mut any_master = false;
    for s in 0..4 {
        let o = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
        opp[s] = o;
        if !any_master && leader_hand[s] != 0 {
            let ns_s = leader_hand[s] | partner_hand[s];
            if o == 0 || ns_s > o {
                any_master = true;
            }
        }
    }
    if !any_master {
        return (0, [13; 4]);
    }

    let safe_rounds = compute_ns_safe_rounds(state, ctx, &opp);
    let max_opp_len = compute_max_opp_len(state, ctx, &opp);

    // Option 1: Leader cashes top winners (and length winners when opp voided) without transferring lead.
    let (mut best, mut best_mr) = cash_leader_only(
        &leader_hand,
        &partner_hand,
        &opp,
        &safe_rounds,
        &max_opp_len,
        ctx.trump,
    );
    if best >= rem {
        return (rem, best_mr);
    }

    // Option 2: Leader optionally cashes top winners in suits `s != e` where partner can
    // follow suit (no partner discards or ruffs), then crosses to partner in suit `e`
    // and partner cashes their own top winners.
    let mut leader_top = [0u8; 4];
    for s in 0..4 {
        leader_top[s] =
            count_top_winners(leader_hand[s], partner_hand[s] | opp[s]).min(safe_rounds[s]);
    }

    for e in 0..4 {
        if leader_hand[e] == 0 || partner_hand[e] == 0 || safe_rounds[e] == 0 {
            continue;
        }
        let l_low = low_rank(leader_hand[e]);
        let p_top = top_rank(partner_hand[e]);
        if p_top <= l_low {
            continue;
        }
        if opp[e] != 0 && p_top <= top_rank(opp[e]) {
            continue;
        }

        // Leader can safely cash `k_s = min(leader_top[s], len(partner_hand[s]))` tricks
        // in each suit `s != e` first: partner follows with lowest cards (no discards,
        // no ruffs) and any defender with trumps must follow suit (no side-suit discards).
        let mut l_after = leader_hand;
        let mut p_after = partner_hand;
        let mut safe_after = safe_rounds;
        let mut max_opp_after = max_opp_len;
        let mut pre_tricks = 0u8;
        let mut mr = [13u8; 4];

        for s in 0..4 {
            if s == e {
                continue;
            }
            let k_s = leader_top[s].min(partner_hand[s].count_ones() as u8);
            if k_s > 0 {
                if (partner_hand[s] | opp[s]) != 0 {
                    mr[s] = nth_top_rank(leader_hand[s], k_s);
                }
                l_after[s] = remove_top_k(l_after[s], k_s);
                p_after[s] = remove_low_k(p_after[s], k_s);
                if safe_after[s] < 13 {
                    safe_after[s] -= k_s;
                }
                max_opp_after[s] = max_opp_after[s].saturating_sub(k_s);
                pre_tricks += k_s;
            }
        }

        // Cross to partner in suit `e`: leader plays `l_low`, partner wins with `p_top`.
        // Mark `mr[e] = p_top` unconditionally so partner's top card beats both `l_low` and `opp[e]`.
        mr[e] = p_top;
        l_after[e] &= !(1u16 << l_low);
        p_after[e] &= !(1u16 << p_top);
        if safe_after[e] < 13 {
            safe_after[e] -= 1;
        }
        max_opp_after[e] = max_opp_after[e].saturating_sub(1);
        let mut entry_tricks = 1u8;

        // Pinned-LHO immediate tenace finesse (e.g. Partner holds `AQ`, `K` pinned in LHO):
        // In a no-ruff suit (`safe_rounds[e] == 13`), if leader has >= 2 cards in `e` (`l_after[e] != 0`),
        // `opp_hi = top_rank(opp[e])` is strictly pinned to LHO (`state.lead.next()`), and partner
        // holds a second honor `p_2nd` strictly above all remaining opp cards `opp[e] & !(1 << opp_hi)`,
        // then leading low from leader immediately wins BOTH `p_top` and `p_2nd` in partner's hand
        // without ever losing the lead (LHO covers -> win `p_top`, cash `p_2nd`; LHO ducks -> win
        // `p_2nd`, cash `p_top`). Setting `mr[e] = p_2nd` (< `opp_hi` < `p_top`) soundly pins all 3
        // cards in PartitionTT!
        if safe_rounds[e] == 13 && l_after[e] != 0 && p_after[e] != 0 && opp[e] != 0 {
            let opp_hi = top_rank(opp[e]);
            let lho_pinned = if state.lead.next() == Player::East {
                state.pinned_e[e]
            } else {
                state.pinned_w[e]
            };
            if (lho_pinned & (1u16 << opp_hi)) != 0 {
                let opp_rest = opp[e] & !(1u16 << opp_hi);
                let p_2nd = top_rank(p_after[e]);
                let l_2nd_low = low_rank(l_after[e]);
                if p_2nd > l_2nd_low && (opp_rest == 0 || p_2nd > top_rank(opp_rest)) {
                    mr[e] = p_2nd;
                    l_after[e] &= !(1u16 << l_2nd_low);
                    p_after[e] &= !(1u16 << p_2nd);
                    max_opp_after[e] = max_opp_after[e].saturating_sub(1);
                    entry_tricks = 2;
                }
            }
        }

        let (post_tricks, post_mr) = cash_leader_only(
            &p_after,
            &l_after,
            &opp,
            &safe_after,
            &max_opp_after,
            ctx.trump,
        );
        let mut total = pre_tricks + entry_tricks + post_tricks;
        // In No-Trump (`ctx.trump.is_none()`), if leader has additional top winners in suits
        // `s != e` where partner is now void (`p_after[s] == 0`), leader can cash up to `idle`
        // of them before crossing to partner, with partner discarding cards not needed for
        // `pre_tricks + 1 + post_tricks`. Since `p_after[s] == 0`, partner never leads suit `s`
        // during `post_tricks`, and opponents cannot ruff in NT.
        let no_ruffs = ctx
            .trump
            .map_or(true, |t| opp[t.index()] == 0 && p_after[t.index()] == 0);
        if no_ruffs && total < rem {
            let mut idle = rem.saturating_sub(total);
            for s in 0..4 {
                if s == e || idle == 0 {
                    continue;
                }
                let k_s = leader_top[s].min(partner_hand[s].count_ones() as u8);
                let extra_avail = leader_top[s].saturating_sub(k_s);
                if extra_avail > 0 {
                    let take = extra_avail.min(idle);
                    if (partner_hand[s] | opp[s]) != 0 {
                        mr[s] = mr[s].min(nth_top_rank(leader_hand[s], k_s + take));
                    }
                    total += take;
                    idle -= take;
                }
            }
        }
        if total > best {
            for s in 0..4 {
                mr[s] = mr[s].min(post_mr[s]);
            }
            best = total;
            best_mr = mr;
            if best >= rem {
                return (rem, best_mr);
            }
        }
    }

    (best.min(rem), best_mr)
}

/// Computes a provably sound lower bound on immediate tricks East/West can take
/// starting from `state.lead` at trick start (`state.trick_len == 0`).
///
/// Accounts for top cashers (verified against both `valid_shapes` and exact HCP),
/// single ruffs, and alternating cross-ruffs.
///
/// Returns `0` if `state.trick_len != 0`, `state.lead` is not a defender,
/// no tricks remain, or `state.valid_shapes` is empty.
pub fn quick_tricks_ew(state: &State, ctx: &RootContext) -> u8 {
    quick_tricks_ew_with_ranks(state, ctx).0
}

/// Like `quick_tricks_ew`, but also returns a 100% sound `min_rank: [u8; 4]` witness
/// (`0..=12`, or `13` if no card rank in that suit mattered) for partition TT soundness.
pub fn quick_tricks_ew_with_ranks(state: &State, ctx: &RootContext) -> (u8, [u8; 4]) {
    quick_tricks_ew_with_cutoff(state, ctx, 13)
}

/// Like `quick_tricks_ew_with_ranks`, stopping as soon as at least `cutoff` EW quick tricks are
/// proven (100% sound for zero-window refutation when `cutoff = rem - need_rem + 1`).
pub(crate) fn quick_tricks_ew_with_cutoff(
    state: &State,
    ctx: &RootContext,
    cutoff: u8,
) -> (u8, [u8; 4]) {
    if state.trick_len != 0
        || !state.lead.is_defender()
        || cutoff == 0
        || state.valid_shapes.is_empty()
    {
        return (0, [13; 4]);
    }
    let rem = ctx.cards_per_hand.saturating_sub(state.tricks_played);
    if rem == 0 {
        return (0, [13; 4]);
    }
    let eff_cut = cutoff.min(rem);
    if state.has_cond() {
        // Disjunctive 2-branch state `b1 ∪ b2`: EW refutes a universal NS strategy as soon as EW
        // takes `qt` quick tricks in EITHER branch `b1` (respecting `alt_e/alt_w`) OR branch `b2`
        // (respecting `cond_e/cond_w`). Never evaluate raw `state` directly, which would ignore
        // `alt_e/alt_w` partner pins on `b1` and miss `b2` altogether.
        let (b1, b2) = state.split_cond_branches(ctx);
        let (q1, m1) = quick_tricks_ew_with_cutoff(&b1, ctx, eff_cut);
        if q1 >= eff_cut {
            return (q1, m1);
        }
        let (q2, m2) = quick_tricks_ew_with_cutoff(&b2, ctx, eff_cut);
        return if q2 > q1 { (q2, m2) } else { (q1, m1) };
    }

    let ns_safe = compute_ew_safe_rounds(state, ctx);
    let (casher_qt, casher_mr) = ew_casher_quick_tricks(state, ctx, &ns_safe, rem, eff_cut);
    if ctx.trump.is_none() || casher_qt >= eff_cut {
        return (casher_qt.min(rem), casher_mr);
    }
    let ruff_qt = ew_ruff_cross_ruff_quick_tricks(state, ctx, &ns_safe);

    // Pure ruff / cross-ruff bounds depend only on suit lengths (never card ranks),
    // so prefer them on ties for a strictly more general `[13; 4]` witness.
    if ruff_qt >= casher_qt {
        (ruff_qt.min(rem), [13; 4])
    } else {
        (casher_qt.min(rem), casher_mr)
    }
}

/// Returns `(min_e_orig, max_e_orig)` for East's original length in suit `s`
/// across all active shapes in `state.valid_shapes`.
#[inline]
fn east_orig_range(state: &State, ctx: &RootContext, s: usize) -> (u8, u8) {
    let lo_bound = state.played_e[s] as usize;
    let hi_bound = (ctx.opp_counts[s] - state.played_w[s]) as usize;

    let mut min_e = hi_bound;
    for k in lo_bound..=hi_bound {
        if !state.valid_shapes.is_disjoint(&ctx.mask_eq[s][k]) {
            min_e = k;
            break;
        }
    }

    let mut max_e = lo_bound;
    for k in (lo_bound..=hi_bound).rev() {
        if !state.valid_shapes.is_disjoint(&ctx.mask_eq[s][k]) {
            max_e = k;
            break;
        }
    }

    (min_e as u8, max_e as u8)
}

/// For each suit `s`, computes how many rounds N/S can lead `s` before either defender
/// who could hold a trump might be able to ruff.
fn compute_ns_safe_rounds(state: &State, ctx: &RootContext, opp: &[SuitMask; 4]) -> [u8; 4] {
    let Some(trump) = ctx.trump else {
        return [13; 4];
    };
    let ti = trump.index();
    if opp[ti] == 0 {
        return [13; 4];
    }

    let pe_t = state.played_e[ti] as usize;
    let e_has_trump = pe_t < 13 && !state.valid_shapes.is_disjoint(&ctx.mask_ge[ti][pe_t + 1]);
    let w_has_trump = ctx.opp_counts[ti]
        .checked_sub(state.played_w[ti] + 1)
        .is_some_and(|max_e| !state.valid_shapes.is_disjoint(&ctx.mask_le[ti][max_e as usize]));
    if !e_has_trump && !w_has_trump {
        return [13; 4];
    }

    let mut safe = [13u8; 4];
    for s in 0..4 {
        if s == ti {
            continue;
        }
        // `safe[s]` only bounds N/S top cashers in suit `s`; skip shape scans if N/S lacks the master.
        let ns_s = state.ns_cards[0][s] | state.ns_cards[1][s];
        if ns_s == 0 || (opp[s] != 0 && top_rank(ns_s) <= top_rank(opp[s])) {
            safe[s] = 0;
            continue;
        }
        let (min_e, max_e) = east_orig_range(state, ctx, s);
        let min_rem_e = min_e - state.played_e[s];
        let min_rem_w = (ctx.opp_counts[s] - max_e) - state.played_w[s];
        safe[s] = match (e_has_trump, w_has_trump) {
            (true, true) => min_rem_e.min(min_rem_w),
            (true, false) => min_rem_e,
            (false, true) => min_rem_w,
            (false, false) => 13,
        };
    }
    safe
}

/// For each suit `s`, computes how many rounds E/W can lead `s` before either North or South
/// (who holds a trump) could ruff or overruff.
fn compute_ew_safe_rounds(state: &State, ctx: &RootContext) -> [u8; 4] {
    let Some(trump) = ctx.trump else {
        return [13; 4];
    };
    let ti = trump.index();
    let n_has_trump = state.ns_cards[0][ti] != 0;
    let s_has_trump = state.ns_cards[1][ti] != 0;

    let mut safe = [13u8; 4];
    for s in 0..4 {
        if s == ti {
            safe[s] = 13;
            continue;
        }
        let len_n = state.ns_cards[0][s].count_ones() as u8;
        let len_s = state.ns_cards[1][s].count_ones() as u8;
        safe[s] = match (n_has_trump, s_has_trump) {
            (true, true) => len_n.min(len_s),
            (true, false) => len_n,
            (false, true) => len_s,
            (false, false) => 13,
        };
    }
    safe
}

/// Counts how many cards in `winner_mask` are strictly higher than every card in `other_mask`.
#[inline]
fn count_top_winners(winner_mask: SuitMask, other_mask: SuitMask) -> u8 {
    if winner_mask == 0 {
        return 0;
    }
    if other_mask == 0 {
        return winner_mask.count_ones() as u8;
    }
    let threshold = top_rank(other_mask);
    (winner_mask >> (threshold + 1)).count_ones() as u8
}

#[inline]
fn remove_top_k(mut m: SuitMask, k: u8) -> SuitMask {
    for _ in 0..k {
        let r = top_rank(m);
        m &= !(1u16 << r);
    }
    m
}

#[inline]
fn remove_low_k(mut m: SuitMask, k: u8) -> SuitMask {
    for _ in 0..k {
        m &= m - 1;
    }
    m
}

#[inline(always)]
fn nth_top_rank(mut m: SuitMask, mut k: u8) -> u8 {
    let mut r = 13u8;
    while k > 0 && m != 0 {
        r = top_rank(m);
        m &= !(1u16 << r);
        k -= 1;
    }
    r
}

/// For each suit `s`, computes the maximum remaining length either defender can hold across all
/// shapes in `state.valid_shapes` (short-circuiting suits where N/S cannot establish length tricks).
fn compute_max_opp_len(state: &State, ctx: &RootContext, opp: &[SuitMask; 4]) -> [u8; 4] {
    let mut out = [0u8; 4];
    for s in 0..4 {
        let opp_s = opp[s];
        if opp_s == 0 {
            continue;
        }
        if (opp_s & (opp_s - 1)) == 0 {
            out[s] = 1;
            continue;
        }
        let n_s = state.ns_cards[0][s];
        let s_s = state.ns_cards[1][s];
        let ns_s = n_s | s_s;
        // `max_opp_len[s]` only matters when a hand has >= 2 cards including the master above `opp_s`.
        if ((n_s & (n_s.wrapping_sub(1))) == 0 && (s_s & (s_s.wrapping_sub(1))) == 0)
            || ns_s <= opp_s
        {
            out[s] = 13;
            continue;
        }
        let (min_e, max_e) = east_orig_range(state, ctx, s);
        let max_rem_e = max_e.saturating_sub(state.played_e[s]);
        let max_rem_w = (ctx.opp_counts[s].saturating_sub(min_e)).saturating_sub(state.played_w[s]);
        out[s] = max_rem_e.max(max_rem_w);
    }
    out
}

/// Sound lower bound on tricks `leader_hand` can cash directly while staying on lead,
/// together with a 100% sound `min_rank: [u8; 4]` witness.
fn cash_leader_only(
    leader_hand: &[SuitMask; 4],
    partner_hand: &[SuitMask; 4],
    opp: &[SuitMask; 4],
    safe_rounds: &[u8; 4],
    max_opp_len: &[u8; 4],
    trump: Option<Suit>,
) -> (u8, [u8; 4]) {
    let mut c = [0u8; 4];
    let mut mr = [13u8; 4];
    for s in 0..4 {
        let others = partner_hand[s] | opp[s];
        let top_k = count_top_winners(leader_hand[s], others).min(safe_rounds[s]);
        if top_k > 0 && others != 0 {
            mr[s] = nth_top_rank(leader_hand[s], top_k);
        }
        // Length winners: if `safe_rounds[s] == 13` (NT or opponents have no trumps) and
        // `top_k >= max_opp_len[s]` and partner has `<= top_k` cards in `s`, then after cashing
        // `top_k` top winners BOTH opponents and partner are void in `s`, so every remaining
        // card in `leader_hand[s]` is also a guaranteed winner!
        if safe_rounds[s] == 13
            && top_k >= max_opp_len[s]
            && (partner_hand[s].count_ones() as u8) <= top_k
        {
            c[s] = leader_hand[s].count_ones() as u8;
        } else {
            c[s] = top_k;
        }
    }
    let tricks = match trump {
        None => c[0] + c[1] + c[2] + c[3],
        Some(t) => {
            let ti = t.index();
            let mut side_sum = 0u8;
            let mut p_non_trump = 0u8;
            for s in 0..4 {
                if s != ti {
                    side_sum += c[s];
                    p_non_trump += partner_hand[s].count_ones() as u8;
                }
            }
            let c_t = c[ti];
            if side_sum <= p_non_trump {
                side_sum + c_t
            } else {
                p_non_trump + c_t.max(1)
            }
        }
    };
    (tricks, mr)
}

/// Computes top-card casher quick tricks for the defender on lead, together with
/// a 100% sound `min_rank: [u8; 4]` witness.
fn ew_casher_quick_tricks(
    state: &State,
    ctx: &RootContext,
    ns_safe: &[u8; 4],
    rem: u8,
    cutoff: u8,
) -> (u8, [u8; 4]) {
    let leader_is_e = state.lead == Player::East;
    let (pinned_leader, pinned_partner) = if leader_is_e {
        (&state.pinned_e, &state.pinned_w)
    } else {
        (&state.pinned_w, &state.pinned_e)
    };

    // For each suit `s`, collect the contiguous top opposing cards above all N/S cards
    // that are not pinned to partner (capped by `ns_safe[s]`).
    let mut top_seq = [[0u16; 13]; 4];
    let mut top_len = [0usize; 4];
    let mut active_suits = 0u8;

    for s in 0..4 {
        let cap = ns_safe[s] as usize;
        if cap == 0 {
            continue;
        }
        let opp_s = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
        let ns_s = state.ns_cards[0][s] | state.ns_cards[1][s];
        if opp_s <= ns_s {
            continue;
        }
        let mut mask = if ns_s == 0 {
            opp_s
        } else {
            opp_s & !((1u16 << (top_rank(ns_s) + 1)) - 1)
        };
        let mut count = 0usize;
        while mask != 0 && count < cap {
            let r = top_rank(mask);
            let bit = 1u16 << r;
            mask ^= bit;
            if (pinned_partner[s] & bit) != 0 {
                break;
            }
            top_seq[s][count] = bit;
            count += 1;
        }
        if count > 0 {
            top_len[s] = count;
            active_suits += 1;
        }
    }
    if active_suits == 0 {
        return (0, [13; 4]);
    }

    let mut best = 0u8;
    let mut best_hold = [0u16; 4];
    let mut best_k = [0u8; 4];

    // 1. Single-suit consecutive top cashers.
    for s in 0..4 {
        if top_len[s] == 0 {
            continue;
        }
        let mut must_hold = [0u16; 4];
        let mut k_suit = [0u8; 4];
        for i in 0..top_len[s] {
            must_hold[s] |= top_seq[s][i];
            k_suit[s] += 1;
            if can_defender_cash(state, ctx, leader_is_e, &must_hold, &k_suit, rem) {
                if k_suit[s] > best {
                    best = k_suit[s];
                    best_hold = must_hold;
                    best_k = k_suit;
                    if best >= cutoff {
                        break;
                    }
                }
            } else {
                break;
            }
        }
        if best >= cutoff {
            break;
        }
    }

    // 2. Greedy multi-suit top cashers (only when >= 2 suits have top winners and below cutoff).
    if active_suits >= 2 && best < cutoff {
        let mut must_hold = [0u16; 4];
        let mut k_suit = [0u8; 4];
        let mut total = 0u8;
        'outer: for s in 0..4 {
            for i in 0..top_len[s] {
                let mut next_hold = must_hold;
                let mut next_k = k_suit;
                next_hold[s] |= top_seq[s][i];
                next_k[s] += 1;
                if can_defender_cash(state, ctx, leader_is_e, &next_hold, &next_k, rem) {
                    must_hold = next_hold;
                    k_suit = next_k;
                    total += 1;
                    if total >= cutoff {
                        break 'outer;
                    }
                } else {
                    break;
                }
            }
        }
        if total > best {
            best = total;
            best_hold = must_hold;
            best_k = k_suit;
        }
    }

    let mut mr = [13u8; 4];
    if best > 0 {
        for s in 0..4 {
            if best_k[s] > 0 {
                let ns_s = state.ns_cards[0][s] | state.ns_cards[1][s];
                let only_pinned_leader =
                    ns_s == 0 && pinned_partner[s] == 0 && state.floating[s] == 0;
                let only_floating =
                    ns_s == 0 && pinned_partner[s] == 0 && pinned_leader[s] == 0;
                if !only_pinned_leader && !only_floating {
                    mr[s] = low_rank(best_hold[s]);
                }
            }
        }
    }

    (best, mr)
}

/// Returns `true` iff there exists at least one valid East/West layout (shape in
/// `state.valid_shapes` + exact East HCP range) where the leading defender holds all
/// cards in `must_hold` and can cash them without partner being forced to ruff early.
fn can_defender_cash(
    state: &State,
    ctx: &RootContext,
    leader_is_e: bool,
    must_hold: &[SuitMask; 4],
    k_suit: &[u8; 4],
    rem: u8,
) -> bool {
    let mut forced_float = [0u16; 4];

    for s in 0..4 {
        forced_float[s] = must_hold[s] & state.floating[s];
    }

    let mut fixed_e = [0u8; 4];
    let mut fixed_w = [0u8; 4];
    for s in 0..4 {
        let ff_cnt = forced_float[s].count_ones() as u8;
        fixed_e[s] = state.played_e[s]
            + state.pinned_e[s].count_ones() as u8
            + if leader_is_e { ff_cnt } else { 0 };
        fixed_w[s] = state.played_w[s]
            + state.pinned_w[s].count_ones() as u8
            + if leader_is_e { 0 } else { ff_cnt };
    }

    let trump_idx = ctx.trump.map(|t| t.index());
    let side_sum: u8 = match trump_idx {
        Some(ti) => (0..4).filter(|&s| s != ti).map(|s| k_suit[s]).sum(),
        None => 0,
    };

    'shapes: for idx in state.valid_shapes.iter_ones() {
        let shape = ctx.shapes[idx];

        // Verify shape has room for all pinned + forced floating cards.
        for s in 0..4 {
            let e_len = shape[s];
            let w_len = ctx.opp_counts[s] - e_len;
            if e_len < fixed_e[s] || w_len < fixed_w[s] {
                continue 'shapes;
            }
        }

        // In a trump contract, ensure partner is not forced to ruff before leader finishes
        // cashing side suits (unless k_suit[t] == 0 and partner ruffs on the very last trick).
        if let Some(ti) = trump_idx {
            let r_partner_t = if leader_is_e {
                (ctx.opp_counts[ti] - shape[ti]) - state.played_w[ti]
            } else {
                shape[ti] - state.played_e[ti]
            };
            let p_non_trump = rem - r_partner_t;
            if side_sum > p_non_trump && !(k_suit[ti] == 0 && side_sum == p_non_trump + 1) {
                continue 'shapes;
            }
        }

        return true;
    }

    false
}

/// Computes single-ruff and alternating cross-ruff quick tricks for E/W in a trump contract.
fn ew_ruff_cross_ruff_quick_tricks(
    state: &State,
    ctx: &RootContext,
    ns_safe: &[u8; 4],
) -> u8 {
    let Some(trump) = ctx.trump else {
        return 0;
    };
    let ti = trump.index();
    let leader_is_e = state.lead == Player::East;

    let mut best = 0u8;

    for idx in state.valid_shapes.iter_ones() {
        let shape = ctx.shapes[idx];
        let mut r_leader = [0u8; 4];
        let mut r_partner = [0u8; 4];
        for s in 0..4 {
            let r_e = shape[s] - state.played_e[s];
            let r_w = (ctx.opp_counts[s] - shape[s]) - state.played_w[s];
            if leader_is_e {
                r_leader[s] = r_e;
                r_partner[s] = r_w;
            } else {
                r_leader[s] = r_w;
                r_partner[s] = r_e;
            }
        }

        let p_t = r_partner[ti];
        if p_t == 0 {
            continue;
        }
        let l_t = r_leader[ti];

        for s1 in 0..4 {
            if s1 == ti || r_partner[s1] != 0 || ns_safe[s1] == 0 {
                continue;
            }
            let a = r_leader[s1].min(p_t).min(ns_safe[s1]);
            if a == 0 {
                continue;
            }
            // Single ruff guarantees at least 1 trick.
            if best < 1 {
                best = 1;
            }
            if l_t == 0 {
                continue;
            }

            // Check alternating cross-ruff with a second side suit `s2`.
            for s2 in 0..4 {
                if s2 == ti || s2 == s1 || r_leader[s2] != 0 || ns_safe[s2] == 0 {
                    continue;
                }
                let b = r_partner[s2].min(l_t).min(ns_safe[s2]);
                if b == 0 {
                    continue;
                }
                let cross = if a > b { 2 * b + 1 } else { 2 * a };
                if cross > best {
                    best = cross;
                }
            }
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{parse_hand, Card, DealProblem};

    fn make_problem(
        north: &str,
        south: &str,
        opp: &str,
        trump: Option<Suit>,
        lead: Player,
    ) -> DealProblem {
        DealProblem {
            north: parse_hand(north).unwrap(),
            south: parse_hand(south).unwrap(),
            opp_cards: parse_hand(opp).unwrap(),
            trump,
            lead,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        }
    }

    #[test]
    fn test_ns_nt_cashers_multi_suit() {
        // 5-card NT endgame: South on lead with AK spades, AK hearts, A diamonds.
        let prob = make_problem(
            "32.32.2.-",
            "AK.AK.A.-",
            "QJ98.QJ98.KQ.-",
            None,
            Player::South,
        );
        let (ctx, state) = RootContext::build(&prob).unwrap();
        assert_eq!(quick_tricks_ns(&state, &ctx), 5);
        // Wrong side returns 0.
        assert_eq!(quick_tricks_ew(&state, &ctx), 0);
    }

    #[test]
    fn test_ns_nt_entry_to_partner() {
        // South on lead with AK spades and a low heart entry to North's AKQ hearts.
        // North has 2 spades to follow suit on AK spades, then wins heart entry and cashes 3 hearts.
        let prob = make_problem(
            "32.AKQ.-.-",
            "AK.2.32.-",
            "QJ98.J987.AK.-",
            None,
            Player::South,
        );
        let (ctx, state) = RootContext::build(&prob).unwrap();
        assert_eq!(quick_tricks_ns(&state, &ctx), 5);
    }

    #[test]
    fn test_ns_trump_cashers_and_blocked_ruff() {
        // Trump = Spades. South on lead with AKQ hearts and 2 low spades.
        // Opponents have 4 hearts and 2 spades: East could be void in hearts and hold a spade!
        let prob = make_problem(
            "43.432.-.-",
            "65.AKQ.-.-",
            "AK.J987.AKQJ.-",
            Some(Suit::Spades),
            Player::South,
        );
        let (ctx, state) = RootContext::build(&prob).unwrap();
        // Either defender could be void in hearts and ruff round 1 -> 0 quick tricks!
        assert_eq!(quick_tricks_ns(&state, &ctx), 0);

        // Now restrict East's shape so both defenders have at least 1 heart (e.g., East has 1..=3 hearts).
        let mut prob2 = prob.clone();
        prob2.allowed_east_shapes = Some(vec![
            [1, 1, 3, 0],
            [1, 2, 2, 0],
            [1, 3, 1, 0],
        ]);
        let (ctx2, state2) = RootContext::build(&prob2).unwrap();
        // Both defenders guaranteed >= 1 heart, so 1 round of hearts is safe!
        assert_eq!(quick_tricks_ns(&state2, &ctx2), 1);

        // If both defenders have exactly 2 hearts, 2 rounds are safe!
        let mut prob3 = prob.clone();
        prob3.allowed_east_shapes = Some(vec![[1, 2, 2, 0]]);
        let (ctx3, state3) = RootContext::build(&prob3).unwrap();
        assert_eq!(quick_tricks_ns(&state3, &ctx3), 2);
    }

    #[test]
    fn test_ns_trump_partner_forced_to_ruff_cap() {
        // Trump = Hearts. North on lead with AKQ spades and 1 low heart.
        // South has ONLY trumps (5432 of hearts, 0 non-trumps).
        // Opponents have 4 spades (2 each) and AKQ of hearts.
        // North can cash 1 spade (South is forced to ruff and wins trick 1),
        // but then South is on lead with losing trumps -> must NOT claim 2!
        let mut prob = make_problem(
            "AKQ.6.-.-",
            "-.5432.-.-",
            "5432.AKQ.A.-",
            Some(Suit::Hearts),
            Player::North,
        );
        prob.allowed_east_shapes = Some(vec![[2, 2, 0, 0]]);
        let (ctx, state) = RootContext::build(&prob).unwrap();
        assert_eq!(quick_tricks_ns(&state, &ctx), 1);
    }

    #[test]
    fn test_ew_single_ruff_and_overruff_prevention() {
        // Trump = Spades. East on lead.
        // North: 32.43.-.2, South: 54.65.-.3 (both N and S have 2 hearts and 2 spades).
        // Opponents: AK.AK.AK.- (6 cards -> 3 each? Wait: N/S have 5 cards each, so opp has 10).
        // Let's make a clean 4-card endgame:
        // North: S32 H43, South: S54 H65.
        // Opp: SAK HAKQ D432 (8 cards: 2S, 3H, 3D).
        // Shape East = [0, 3, 1, 0] -> West = [2, 0, 2, 0]: East leads H, West is void in H and ruffs with S!
        let mut prob = make_problem(
            "32.43.-.-",
            "54.65.-.-",
            "AK.AKQ.432.-",
            Some(Suit::Spades),
            Player::East,
        );
        prob.allowed_east_shapes = Some(vec![[0, 3, 1, 0]]);
        let (ctx, state) = RootContext::build(&prob).unwrap();
        // East has AKQ hearts (ns_safe[H] = 2) -> casher_qt = 2, ruff_qt = 1 -> max = 2.
        assert_eq!(quick_tricks_ew(&state, &ctx), 2);

        // Now give N/S the high hearts (AK and QJ) so E/W has NO cashers, only the single ruff!
        let mut prob_ruff_only = make_problem(
            "32.AK.-.-",
            "54.QJ.-.-",
            "76.432.432.-",
            Some(Suit::Spades),
            Player::East,
        );
        prob_ruff_only.allowed_east_shapes = Some(vec![[0, 3, 1, 0]]);
        let (ctx_r, state_r) = RootContext::build(&prob_ruff_only).unwrap();
        // East leads a low heart, N/S must follow, West ruffs -> 1 quick trick!
        assert_eq!(quick_tricks_ew(&state_r, &ctx_r), 1);

        // Overruff prevention: North is VOID in hearts and holds a trump (S32)!
        let mut prob_overruff = make_problem(
            "32.-.AK.-",
            "54.QJ.-.-",
            "76.432.432.-",
            Some(Suit::Spades),
            Player::East,
        );
        prob_overruff.allowed_east_shapes = Some(vec![[0, 3, 1, 0]]);
        let (ctx_o, state_o) = RootContext::build(&prob_overruff).unwrap();
        // North can overruff West in hearts -> must return 0!
        assert_eq!(quick_tricks_ew(&state_o, &ctx_o), 0);

        // Safe ruff when the void N/S hand has NO trumps:
        // North has 0 spades and 0 hearts (only diamonds/clubs); South has 2 hearts and 2 spades.
        let mut prob_void_no_trump = make_problem(
            "-.-.AK.AK",
            "54.QJ.-.-",
            "76.432.432.-",
            Some(Suit::Spades),
            Player::East,
        );
        prob_void_no_trump.allowed_east_shapes = Some(vec![[0, 3, 1, 0]]);
        let (ctx_v, state_v) = RootContext::build(&prob_void_no_trump).unwrap();
        // North has no trumps so cannot overruff; South must follow in hearts -> 1 quick trick!
        assert_eq!(quick_tricks_ew(&state_v, &ctx_v), 1);
    }

    #[test]
    fn test_ew_four_trick_cross_ruff() {
        // Trump = Spades. 4-card endgame. East on lead.
        // North: H AK, D AK (no trumps? Let's give N/S trumps too, 6-card endgame!).
        // North: S AK, H AK, D AK (6 cards).
        // South: S QJ, H QJ, D QJ (6 cards).
        // Opp: S 5432 (4), H 5432 (4), D 5432 (4) -> 12 cards (6 each).
        // Shape East = [2, 4, 0, 0] -> West = [2, 0, 4, 0].
        // East has 4 Hearts, 0 Diamonds, 2 Spades.
        // West has 0 Hearts, 4 Diamonds, 2 Spades.
        // Both N and S have 2 Hearts and 2 Diamonds (ns_safe[H] = 2, ns_safe[D] = 2).
        // Cross-ruff: East leads H -> West ruffs (1); West leads D -> East ruffs (2);
        //             East leads H -> West ruffs (3); West leads D -> East ruffs (4)!
        // Notice E/W has ZERO high-card cashers (only spots 5432)!
        let mut prob = make_problem(
            "AK.AK.AK.-",
            "QJ.QJ.QJ.-",
            "5432.5432.5432.-",
            Some(Suit::Spades),
            Player::East,
        );
        prob.allowed_east_shapes = Some(vec![[2, 4, 0, 0]]);
        let (ctx, state) = RootContext::build(&prob).unwrap();
        assert_eq!(quick_tricks_ew(&state, &ctx), 4);
    }

    #[test]
    fn test_mid_trick_returns_zero() {
        let prob = make_problem(
            "32.32.-.-",
            "AK.AK.-.-",
            "QJ98.QJ98.-.-",
            None,
            Player::South,
        );
        let (ctx, state) = RootContext::build(&prob).unwrap();
        assert_eq!(quick_tricks_ns(&state, &ctx), 4);

        let mid = state
            .apply_move(&ctx, Card::new(Suit::Spades, 12))
            .unwrap();
        assert_eq!(mid.trick_len, 1);
        assert_eq!(quick_tricks_ns(&mid, &ctx), 0);
        assert_eq!(quick_tricks_ew(&mid, &ctx), 0);
    }

    #[test]
    fn test_ns_nt_length_winners_and_blockage_soundness() {
        // 1. Blocked suit: South on lead with ♠AK, North has ♠Q5432 (no side entries).
        //    Opponents have ♠JT9876 (max_opp_len = 3 on 3-3 split).
        //    South can only take 2 spades (♠A, ♠K); must NOT overcount ♠Q5432!
        let mut blocked = make_problem(
            "Q5432.-.-.-",
            "AK.32.2.-",
            "JT9876.AK.AK.-",
            None,
            Player::South,
        );
        blocked.allowed_east_shapes = Some(vec![[3, 1, 1, 0]]);
        let (ctx_b, st_b) = RootContext::build(&blocked).unwrap();
        assert_eq!(quick_tricks_ns(&st_b, &ctx_b), 2);

        // 2. Partner length blockage: South on lead with ♠AK432, North has ♠876 (3 cards > top_k=2).
        //    Even though max_opp_len = 2 (opponents 2-2 in spades), North's ♠8 overtakes South's ♠4
        //    on trick 3, stranding South's ♠32! Must NOT count 5 tricks!
        let mut p_block = make_problem(
            "876.32.-.-",
            "AK432.-.-.-",
            "QT95.AKQJ98.-.-",
            None,
            Player::South,
        );
        p_block.allowed_east_shapes = Some(vec![[2, 3, 0, 0]]);
        let (ctx_pb, st_pb) = RootContext::build(&p_block).unwrap();
        assert_eq!(quick_tricks_ns(&st_pb, &ctx_pb), 2);

        // 3. Unblocked length winners: South on lead with ♠AK432, North has ♠76 (2 cards <= top_k=2).
        //    Opponents 2-2 in spades (max_opp_len = 2 <= top_k=2). After ♠A, ♠K, everyone else
        //    is void in spades, so all 5 spades are guaranteed winners!
        let mut unblocked = make_problem(
            "76.432.-.-",
            "AK432.-.-.-",
            "QT95.AKQJ98.-.-",
            None,
            Player::South,
        );
        unblocked.allowed_east_shapes = Some(vec![[2, 3, 0, 0]]);
        let (ctx_ub, st_ub) = RootContext::build(&unblocked).unwrap();
        assert_eq!(quick_tricks_ns(&st_ub, &ctx_ub), 5);
    }

    #[test]
    fn test_ns_nt_void_partner_extra_cashers_soundness() {
        // 1. 5-card NT endgame: North on lead with ♣AK (2 winners, South VOID in clubs),
        //    ♥6 (entry to South's ♥A), and ♠32. South has ♥AKQ (3 tricks) and ♦32 (2 idle discards).
        //    North cashes ♣AK (South discards ♦32), crosses ♥6->♥A, South cashes ♥KQ = 5 tricks!
        let prob = make_problem(
            "32.6.-.AK",
            "-.AKQ.32.-",
            "AKQ.98.AKQ.QJ",
            None,
            Player::North,
        );
        let (ctx, st) = RootContext::build(&prob).unwrap();
        assert_eq!(quick_tricks_ns(&st, &ctx), 5);

        // 2. 4-card NT endgame: North has ♣AK ♥6 ♠2, South has ♥AKQ2 (1 idle card ♥2).
        //    North cashes ♣A (South discards ♥2), crosses ♥6->♥A, South cashes ♥KQ = 4 tricks!
        let prob2 = make_problem(
            "2.6.-.AK",
            "-.AKQ2.-.-",
            "AK.98.AK.QJ",
            None,
            Player::North,
        );
        let (ctx2, st2) = RootContext::build(&prob2).unwrap();
        assert_eq!(quick_tricks_ns(&st2, &ctx2), 4);
    }

    #[test]
    fn test_ns_nt_pinned_lho_tenace_finesse_soundness() {
        // 1. South on lead with ♦32 ♠2, North has ♦AQ ♠3 (rem = 3).
        //    ♦K is pinned in West (South's LHO): South leads ♦2 -> North wins BOTH ♦A and ♦Q!
        let mut prob = make_problem("3.-.AQ.-", "2.-.32.-", "AKQ.-.K98.-", None, Player::South);
        let dk = crate::types::Card::parse("DK").unwrap();
        prob.pinned_west[dk.suit_idx()] |= dk.bit();
        let (ctx, st) = RootContext::build(&prob).unwrap();
        assert_eq!(quick_tricks_ns(&st, &ctx), 2);

        // 2. Negative test: ♦K pinned in East (South's RHO) -> only 1 immediate trick (♦A)!
        let mut prob_rho = make_problem("3.-.AQ.-", "2.-.32.-", "AKQ.-.K98.-", None, Player::South);
        prob_rho.pinned_east[dk.suit_idx()] |= dk.bit();
        let (ctx_r, st_r) = RootContext::build(&prob_rho).unwrap();
        assert_eq!(quick_tricks_ns(&st_r, &ctx_r), 1);

        // 3. Negative test: ♦K floating (unknown owner) -> only 1 immediate trick (♦A)!
        let prob_fl = make_problem("3.-.AQ.-", "2.-.32.-", "AKQ.-.K98.-", None, Player::South);
        let (ctx_f, st_f) = RootContext::build(&prob_fl).unwrap();
        assert_eq!(quick_tricks_ns(&st_f, &ctx_f), 1);
    }

    #[test]
    fn test_two_branch_cond_quick_tricks_ew_and_ns_soundness() {
        // East on lead: Branch 1 pins ♠A to West (`alt_w`), Branch 2 pins ♠A to East (`cond_e`)
        // on the same shape set. EW can cash ♠A immediately in Branch 2, while NS cannot claim
        // a branch-specific finesse across the union.
        let prob = make_problem("32.A.-.-", "54.K.-.-", "AKQ.432.-.-", None, Player::East);
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let sa = Card::parse("SA").unwrap();
        let sk = Card::parse("SK").unwrap();
        let mut b1 = root;
        b1.pinned_w[0] |= sa.bit() | sk.bit();
        b1.floating[0] &= !(sa.bit() | sk.bit());
        b1.valid_shapes = b1.valid_shapes.and(ctx.mask_le[0][1]);
        let mut b2 = root;
        b2.pinned_e[0] |= sa.bit();
        b2.floating[0] &= !sa.bit();
        b2.valid_shapes = b2.valid_shapes.and(ctx.mask_ge[0][1]);
        let u = State::with_two_branch_union(&b1, &b2, &ctx).unwrap();
        assert!(u.has_cond());
        let (qt_u, _) = quick_tricks_ew_with_ranks(&u, &ctx);
        let (qt_b1, _) = quick_tricks_ew_with_ranks(&b1, &ctx);
        let (qt_b2, _) = quick_tricks_ew_with_ranks(&b2, &ctx);
        assert_eq!(qt_u, qt_b1.max(qt_b2));
        assert!(qt_u > qt_b1, "2-branch EW quick tricks must see Branch 2 casher");

        // NS finesse requires ♦K in West in ALL branches; if Branch 2 has ♦K in East, qt_ns == 1.
        let dk = Card::parse("DK").unwrap();
        let prob_ns = make_problem("3.-.AQ.-", "2.-.32.-", "AKQ.-.K98.-", None, Player::South);
        let (ctx_n, r_n) = RootContext::build(&prob_ns).unwrap();
        let (mut n1, mut n2) = (r_n, r_n);
        n1.pinned_w[dk.suit_idx()] |= dk.bit();
        n1.floating[dk.suit_idx()] &= !dk.bit();
        n1.valid_shapes = n1.valid_shapes.and(ctx_n.mask_le[dk.suit_idx()][2]);
        n2.pinned_e[dk.suit_idx()] |= dk.bit();
        n2.floating[dk.suit_idx()] &= !dk.bit();
        n2.valid_shapes = n2.valid_shapes.and(ctx_n.mask_ge[dk.suit_idx()][1]);
        let un = State::with_two_branch_union(&n1, &n2, &ctx_n).unwrap();
        assert_eq!(quick_tricks_ns(&un, &ctx_n), 1);
    }
}
