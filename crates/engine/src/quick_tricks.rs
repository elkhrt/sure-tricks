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
    quick_tricks_ns_with_cutoff(state, ctx, 13)
}

/// Fast zero-window wrapper around `quick_tricks_ns_with_cutoff(state, ctx, need_rem)`:
/// returns `Some(min_rank)` iff N/S can cash at least `need_rem` immediate quick tricks.
#[inline]
pub(crate) fn quick_tricks_ns_makes(
    state: &State,
    ctx: &RootContext,
    need_rem: u8,
) -> Option<[u8; 4]> {
    if state.trick_len != 0 || !state.lead.is_declarer_side() || state.valid_shapes.is_empty() {
        return None;
    }
    if need_rem == 0 {
        return Some([13; 4]);
    }
    let rem = ctx.cards_per_hand.saturating_sub(state.tricks_played);
    if rem == 0 || need_rem > rem {
        return None;
    }
    // Tight O(1) suit-master ceiling (identical across conditional branches since `opp[s]` is
    // invariant): N/S needs at least one leader card in a master suit and `sum max(|N|,|S|) >= need_rem`.
    let li = state.lead.ns_index();
    let lh = state.ns_cards[li];
    let ph = state.ns_cards[1 - li];
    let mut any_master = false;
    let mut ceil = 0u8;
    for s in 0..4 {
        let o = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
        let l_s = lh[s];
        let p_s = ph[s];
        if (l_s | p_s) > o {
            any_master |= l_s != 0;
            ceil += (l_s.count_ones() as u8).max(p_s.count_ones() as u8);
        }
    }
    if !any_master || ceil < need_rem {
        return None;
    }
    let (qt, mr) = quick_tricks_ns_with_cutoff(state, ctx, need_rem);
    (qt >= need_rem).then_some(mr)
}

/// Like `quick_tricks_ns_with_ranks`, stopping as soon as at least `cutoff` NS quick tricks are
/// proven (100% sound for zero-window proof when `cutoff = need_rem`).
pub(crate) fn quick_tricks_ns_with_cutoff(
    state: &State,
    ctx: &RootContext,
    cutoff: u8,
) -> (u8, [u8; 4]) {
    if state.trick_len != 0
        || !state.lead.is_declarer_side()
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
        // Universal NS quick tricks must use a single line safe across `valid_shapes ∪ cond_shapes`.
        let mut hull = *state;
        hull.valid_shapes = state.valid_shapes.or(state.cond_shapes);
        hull.cond_shapes = crate::types::ShapeSet::EMPTY;
        hull.alt_e = [0; 4];
        hull.alt_w = [0; 4];
        hull.cond_e = [0; 4];
        hull.cond_w = [0; 4];
        return quick_tricks_ns_with_cutoff(&hull, ctx, eff_cut);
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

    let (safe_rounds, max_opp_len) = compute_ns_safe_and_max_opp(state, ctx, &opp);

    // Option 1: Leader cashes top winners (and length winners when opp voided) without transferring lead.
    let (mut best, mut best_mr) = cash_leader_only(
        &leader_hand,
        &partner_hand,
        &opp,
        &safe_rounds,
        &max_opp_len,
        ctx.trump,
    );
    if best >= eff_cut {
        return (best.min(rem), best_mr);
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
        // in each suit `s != e` first (and unblock up to `k_e` top winners in `e` while keeping
        // at least one card in each hand and one safe round to cross): partner follows with
        // lowest cards (no discards, no ruffs) and any defender with trumps must follow suit.
        let mut l_after = leader_hand;
        let mut p_after = partner_hand;
        let mut safe_after = safe_rounds;
        let mut max_opp_after = max_opp_len;
        let mut pre_tricks = 0u8;
        let mut mr = [13u8; 4];

        for s in 0..4 {
            let k_s = if s == e {
                let l_cnt = leader_hand[e].count_ones() as u8;
                let p_cnt = partner_hand[e].count_ones() as u8;
                leader_top[e]
                    .min(l_cnt.saturating_sub(1))
                    .min(p_cnt.saturating_sub(1))
                    .min(safe_rounds[e].saturating_sub(1))
            } else {
                leader_top[s].min(partner_hand[s].count_ones() as u8)
            };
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
        // Pre-cross trump drawing: if `e` is a side suit and leader still holds enough top master
        // trumps (`>= max_opp_after[ti]`) to pull all remaining opponent trumps while partner
        // discards idle non-trumps (preserving `p_top` in `e`), draw them first so `e` and all of
        // partner's side winners become 100% ruff-proof!
        let mut pre_drew_t = 0u8;
        if let Some(ti) = ctx.trump.map(|t| t.index()) {
            let rem_t = max_opp_after[ti];
            if e != ti && rem_t > 0 && p_after[ti] == 0 {
                let k_ti = leader_top[ti].min(partner_hand[ti].count_ones() as u8);
                let top_rem_t = leader_top[ti].saturating_sub(k_ti);
                if top_rem_t >= rem_t {
                    let mut p_keep = [0u16; 4];
                    p_keep[e] = 1u16 << p_top;
                    if drop_idle_non_trump(
                        &mut p_after,
                        &l_after,
                        &opp,
                        &p_keep,
                        Some(ti),
                        rem_t,
                    ) {
                        pre_drew_t = rem_t;
                        mr[ti] = mr[ti].min(nth_top_rank(leader_hand[ti], k_ti + rem_t));
                        l_after[ti] = remove_top_k(l_after[ti], rem_t);
                        max_opp_after[ti] = 0;
                        safe_after = [13; 4];
                        pre_tricks += rem_t;
                    }
                }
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
            .map_or(true, |t| max_opp_after[t.index()] == 0 && p_after[t.index()] == 0);
        if no_ruffs && total < rem {
            let mut idle = rem.saturating_sub(total);
            for s in 0..4 {
                if s == e || idle == 0 || p_after[s] != 0 {
                    continue;
                }
                let k_s = leader_top[s].min(partner_hand[s].count_ones() as u8)
                    + if ctx.trump.map(|t| t.index()) == Some(s) {
                        pre_drew_t
                    } else {
                        0
                    };
                let top_rem = leader_top[s].saturating_sub(k_s);
                let extra_avail = if safe_after[s] == 13 && top_rem >= max_opp_after[s] {
                    l_after[s].count_ones() as u8
                } else {
                    top_rem
                };
                if extra_avail > 0 {
                    let take = extra_avail.min(idle);
                    let rank_k = k_s + top_rem.min(take);
                    if rank_k > 0 && (partner_hand[s] | opp[s]) != 0 {
                        mr[s] = mr[s].min(nth_top_rank(leader_hand[s], rank_k));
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
            if best >= eff_cut {
                return (best.min(rem), best_mr);
            }
        }

        // Option 3 (round-trip `leader -> partner (via e) -> leader (via e2)` when opponents
        // have no trumps): partner cashes top/established winners then crosses back in `e2`.
        let opp_no_trumps =
            rem >= 4 && ctx.trump.map_or(true, |t| max_opp_after[t.index()] == 0);
        let has_return = opp_no_trumps
            && best < eff_cut
            && ((p_after[0] != 0 && (max_opp_after[0] == 0 || l_after[0] > opp[0]))
                || (p_after[1] != 0 && (max_opp_after[1] == 0 || l_after[1] > opp[1]))
                || (p_after[2] != 0 && (max_opp_after[2] == 0 || l_after[2] > opp[2]))
                || (p_after[3] != 0 && (max_opp_after[3] == 0 || l_after[3] > opp[3])));
        if has_return {
            let base_mr = {
                let mut m = [13u8; 4];
                for s in 0..4 {
                    if s == e {
                        m[e] = p_top.min(if entry_tricks == 2 { mr[e] } else { p_top });
                    } else {
                        let k_s = leader_top[s].min(partner_hand[s].count_ones() as u8)
                            + if ctx.trump.map(|t| t.index()) == Some(s) {
                                pre_drew_t
                            } else {
                                0
                            };
                        if k_s > 0 && (partner_hand[s] | opp[s]) != 0 {
                            m[s] = nth_top_rank(leader_hand[s], k_s);
                        }
                    }
                }
                m
            };
            // Once `max_opp_after[s] == 0`, both defenders have already exhausted suit `s`.
            let rem_opp = [
                if max_opp_after[0] == 0 { 0 } else { opp[0] },
                if max_opp_after[1] == 0 { 0 } else { opp[1] },
                if max_opp_after[2] == 0 { 0 } else { opp[2] },
                if max_opp_after[3] == 0 { 0 } else { opp[3] },
            ];
            let mut p_top_w = [0u8; 4];
            for s in 0..4 {
                p_top_w[s] = count_top_winners(p_after[s], l_after[s] | rem_opp[s]);
            }
            for e2 in 0..4 {
                if p_after[e2] == 0 || l_after[e2] == 0 {
                    continue;
                }
                let p2_low = low_rank(p_after[e2]);
                let l2_top = top_rank(l_after[e2]);
                if l2_top <= p2_low || (rem_opp[e2] != 0 && l2_top <= top_rank(rem_opp[e2])) {
                    continue;
                }
                let mut p2 = p_after;
                let mut l2 = l_after;
                let mut mo2 = max_opp_after;
                let mut mr2 = base_mr;
                let mut mid = 0u8;
                for s in 0..4 {
                    let pk = if s == e2 {
                        let pc = p2[e2].count_ones() as u8;
                        let lc = l2[e2].count_ones() as u8;
                        p_top_w[e2]
                            .min(pc.saturating_sub(1))
                            .min(lc.saturating_sub(1))
                    } else {
                        p_top_w[s].min(l2[s].count_ones() as u8)
                    };
                    if pk > 0 {
                        if (l_after[s] | rem_opp[s]) != 0 {
                            mr2[s] = mr2[s].min(nth_top_rank(p_after[s], pk));
                        }
                        p2[s] = remove_top_k(p2[s], pk);
                        l2[s] = remove_low_k(l2[s], pk);
                        mo2[s] = mo2[s].saturating_sub(pk);
                        mid += pk;
                    }
                }
                // Cross back to leader in `e2`.
                mr2[e2] = mr2[e2].min(l2_top);
                p2[e2] &= !(1u16 << p2_low);
                l2[e2] &= !(1u16 << l2_top);
                mo2[e2] = mo2[e2].saturating_sub(1);
                let (post2, post2_mr) =
                    cash_leader_only(&l2, &p2, &rem_opp, &[13; 4], &mo2, ctx.trump);
                let mut tot2 = pre_tricks + entry_tricks + mid + 1 + post2;
                let l_no_trump_ruff = ctx.trump.map_or(true, |t| l2[t.index()] == 0);
                if l_no_trump_ruff && tot2 < rem {
                    let mut idle = rem.saturating_sub(tot2);
                    for s in 0..4 {
                        if s == e2 || idle == 0 || l2[s] != 0 {
                            continue;
                        }
                        let pk = p_top_w[s].min(l_after[s].count_ones() as u8);
                        let top_rem = p_top_w[s].saturating_sub(pk);
                        let extra = if top_rem >= mo2[s] {
                            p2[s].count_ones() as u8
                        } else {
                            top_rem
                        };
                        if extra > 0 {
                            let take = extra.min(idle);
                            let rk = pk + top_rem.min(take);
                            if rk > 0 && (l_after[s] | rem_opp[s]) != 0 {
                                mr2[s] = mr2[s].min(nth_top_rank(p_after[s], rk));
                            }
                            tot2 += take;
                            idle -= take;
                        }
                    }
                }
                if tot2 > best {
                    for s in 0..4 {
                        mr2[s] = mr2[s].min(post2_mr[s]);
                    }
                    best = tot2;
                    best_mr = mr2;
                    if best >= eff_cut {
                        return (best.min(rem), best_mr);
                    }
                }
            }
        }
    }

    (best.min(rem), best_mr)
}

/// Exact defender-on-lead stop-trick + cashout proof (`state.trick_len == 0`, `state.lead`
/// defender, no remaining opponent trumps).
///
/// Returns `Some(min_rank)` only when East/West are mathematically bounded to at most
/// `slack = rem - need_rem` tricks before being forced to lose a trick to North/South, AND in
/// every suit/hand where N/S can win that stop trick (even after the worst-case number of forced
/// discards during E/W's run), N/S immediately cashes at least `need_rem - 1` additional tricks
/// without relinquishing the lead. Depends solely on public cards and shape ranges (zero fusion),
/// and `min_rank` is a 100% sound PartitionTT witness.
pub fn ns_stop_cashout_with_ranks(
    state: &State,
    ctx: &RootContext,
    need_rem: u8,
) -> Option<[u8; 4]> {
    if state.trick_len != 0 || !state.lead.is_defender() || state.valid_shapes.is_empty() {
        return None;
    }
    let rem = ctx.cards_per_hand.saturating_sub(state.tricks_played);
    if rem < 2 || need_rem == 0 || need_rem > rem {
        return None;
    }
    if state.has_cond() {
        let (b1, b2) = state.split_cond_branches(ctx);
        let m1 = ns_stop_cashout_with_ranks(&b1, ctx, need_rem)?;
        let m2 = ns_stop_cashout_with_ranks(&b2, ctx, need_rem)?;
        return Some([
            m1[0].min(m2[0]),
            m1[1].min(m2[1]),
            m1[2].min(m2[2]),
            m1[3].min(m2[3]),
        ]);
    }

    let trump_idx = ctx.trump.map(|t| t.index());
    let slack = rem - need_rem;
    let ns = state.ns_cards;
    let opp = [
        state.pinned_e[0] | state.pinned_w[0] | state.floating[0],
        state.pinned_e[1] | state.pinned_w[1] | state.floating[1],
        state.pinned_e[2] | state.pinned_w[2] | state.floating[2],
        state.pinned_e[3] | state.pinned_w[3] | state.floating[3],
    ];

    // If opponents still hold trumps, check the exact top-trump-draw path (`drawer` holds at
    // least `max_opp_len[ti]` consecutive top master trumps above `partner | opp`, pulls every
    // opponent trump immediately on winning the stop trick, and cashes out).
    if let Some(ti) = trump_idx {
        if opp[ti] != 0 {
            return ns_stop_draw_trumps_cashout(state, ctx, ti, &ns, &opp, need_rem, slack);
        }
    }

    // Classify each suit:
    //   0 = opp void (reserve, cannot be led by EW)
    //   1 = round-1 master stop by `stop_hand[s]` using `stop_rank[s]` (reserve, ew_run = 0)
    //   2 = round-1 trump ruff by `stop_hand[s]` using `stop_rank[s]` in trump (reserve, ew_run = 0)
    //   3 = pure suit-length bound `ew_run[s] = max_opp_len[s]` (non-reserve, rank-free)
    //   4 = 1-round solid stopper in NT (`KQ` or `Kx+Qx` below lone top opp, ew_run = 1)
    let mut kind = [0u8; 4];
    let mut stop_hand = [0usize; 4];
    let mut stop_rank = [13u8; 4];
    let mut ew_run = [0u8; 4];
    let mut unstopped_lb = 0u8;

    for s in 0..4 {
        let o = opp[s];
        if o == 0 {
            continue;
        }
        let ns_s = ns[0][s] | ns[1][s];
        if ns_s > o {
            kind[s] = 1;
            let p = if ns[0][s] > ns[1][s] { 0 } else { 1 };
            stop_hand[s] = p;
            stop_rank[s] = top_rank(ns[p][s]);
        } else if let Some(ti) = trump_idx {
            // `s != ti` since `opp[ti] == 0`.
            if ns[0][s] == 0 && ns[0][ti] != 0 {
                kind[s] = 2;
                stop_hand[s] = 0;
                stop_rank[s] = low_rank(ns[0][ti]);
            } else if ns[1][s] == 0 && ns[1][ti] != 0 {
                kind[s] = 2;
                stop_hand[s] = 1;
                stop_rank[s] = low_rank(ns[1][ti]);
            } else {
                kind[s] = 3;
                unstopped_lb += 1;
            }
        } else {
            kind[s] = 3;
            unstopped_lb += 1;
        }
    }
    if unstopped_lb > slack {
        return None;
    }

    // Refine non-reserve suits with exact opponent length bounds and 1-round NT solid stoppers.
    let mut total_ew = 0u8;
    let mut stop_keep = [[0u16; 4]; 2];
    for s in 0..4 {
        match kind[s] {
            1 => stop_keep[stop_hand[s]][s] |= 1u16 << stop_rank[s],
            2 => {
                if let Some(ti) = trump_idx {
                    stop_keep[stop_hand[s]][ti] |= 1u16 << stop_rank[s];
                }
            }
            3 => {
                let o = opp[s];
                let mut run = if (o & (o - 1)) == 0 {
                    1
                } else {
                    let (min_e, max_e) = east_orig_range(state, ctx, s);
                    let me = max_e.saturating_sub(state.played_e[s]);
                    let mw = (ctx.opp_counts[s].saturating_sub(min_e))
                        .saturating_sub(state.played_w[s]);
                    me.max(mw)
                };
                // 1-round solid stopper in NT (`KQ` in one hand, or `Kx` opposite `Qx`, directly
                // above every opponent card except `top_rank(o)`): EW wins at most 1 trick in `s`.
                if run > 1 && trump_idx.is_none() {
                    let ns_s = ns[0][s] | ns[1][s];
                    if (ns_s & ns_s.wrapping_sub(1)) != 0 {
                        let o_hi = top_rank(o);
                        let o_rest = o & !(1u16 << o_hi);
                        let r1 = top_rank(ns_s);
                        let r2 = top_rank(ns_s & !(1u16 << r1));
                        if r1 < o_hi && (o_rest == 0 || r2 > top_rank(o_rest)) {
                            let m12 = (1u16 << r1) | (1u16 << r2);
                            let one_hand = (ns[0][s] & m12) == m12 || (ns[1][s] & m12) == m12;
                            let split_guarded = (ns[0][s] & (ns[0][s].wrapping_sub(1))) != 0
                                && (ns[1][s] & (ns[1][s].wrapping_sub(1))) != 0;
                            if one_hand || split_guarded {
                                kind[s] = 4;
                                stop_rank[s] = r2;
                                run = 1;
                            }
                        }
                    }
                }
                ew_run[s] = run;
                total_ew = total_ew.saturating_add(run);
                if total_ew > slack {
                    return None;
                }
            }
            _ => {}
        }
    }

    // Build reserve-suit upper bound `orig_res` and lower bound `res` (after deducting the
    // maximum forced non-trump discards `max_disc[p]` across all non-reserve tricks).
    // Invariant: `res[p][s] <= actual[p][s] <= orig_res[p][s]` at the moment NS wins the lead.
    let mut orig_res = [[0u16; 4]; 2];
    let mut max_disc = [0u8; 2];
    for s in 0..4 {
        if kind[s] <= 2 {
            orig_res[0][s] = ns[0][s];
            orig_res[1][s] = ns[1][s];
        } else {
            max_disc[0] += ew_run[s].saturating_sub(ns[0][s].count_ones() as u8);
            max_disc[1] += ew_run[s].saturating_sub(ns[1][s].count_ones() as u8);
        }
    }
    let mut res = orig_res;
    for p in 0..2 {
        if max_disc[p] > 0
            && !drop_idle_non_trump(
                &mut res[p],
                &orig_res[1 - p],
                &opp,
                &stop_keep[p],
                trump_idx,
                max_disc[p],
            )
        {
            return None;
        }
    }

    // Compute exact `max_opp_len` only for reserve suits where length establishment is possible.
    let mut max_opp_len = [0u8; 4];
    for s in 0..4 {
        if kind[s] <= 2 && opp[s] != 0 {
            if (opp[s] & (opp[s] - 1)) == 0 {
                max_opp_len[s] = 1;
            } else if ((res[0][s] & res[0][s].wrapping_sub(1)) != 0
                || (res[1][s] & res[1][s].wrapping_sub(1)) != 0)
                && (res[0][s] | res[1][s]) > opp[s]
            {
                let (min_e, max_e) = east_orig_range(state, ctx, s);
                let me = max_e.saturating_sub(state.played_e[s]);
                let mw =
                    (ctx.opp_counts[s].saturating_sub(min_e)).saturating_sub(state.played_w[s]);
                max_opp_len[s] = me.max(mw);
            } else {
                max_opp_len[s] = 13;
            }
        }
    }

    let need_after = need_rem - 1;
    let mut acc_mr = [13u8; 4];
    let mut any_stop = false;

    for w in 0..4 {
        match kind[w] {
            0 => {}
            1 => {
                any_stop = true;
                let p = stop_hand[w];
                let q = 1 - p;
                let hi_bit = 1u16 << stop_rank[w];
                acc_mr[w] = acc_mr[w].min(stop_rank[w]);
                if need_after > 0 {
                    let mut r = res;
                    let mut o_ns = orig_res;
                    let mut mo = max_opp_len;
                    r[p][w] &= !hi_bit;
                    o_ns[p][w] &= !hi_bit;
                    if o_ns[q][w] != 0 {
                        o_ns[q][w] &= o_ns[q][w] - 1;
                        if r[q][w] != 0 {
                            r[q][w] &= r[q][w] - 1;
                        }
                    } else if !drop_idle_non_trump(
                        &mut r[q],
                        &o_ns[p],
                        &opp,
                        &[0; 4],
                        trump_idx,
                        1,
                    ) {
                        return None;
                    }
                    mo[w] = mo[w].saturating_sub(1);
                    let (qt, cmr) =
                        cash_bounded_no_opp_trump(&r, &o_ns, p, &opp, &mo, ctx.trump, need_after);
                    if qt < need_after {
                        return None;
                    }
                    for s in 0..4 {
                        acc_mr[s] = acc_mr[s].min(cmr[s]);
                    }
                } else if orig_res[q][w] == 0 && trump_idx.is_some() {
                    // Partner void in `w` must have a non-trump card to avoid ruffing `p`'s ace;
                    // even if partner ruffs `p`'s ace, NS still wins the 1 needed trick!
                }
            }
            2 => {
                any_stop = true;
                let ti = trump_idx.unwrap();
                let p = stop_hand[w];
                let q = 1 - p;
                let t_bit = 1u16 << stop_rank[w];
                if need_after > 0 {
                    let mut r = res;
                    let mut o_ns = orig_res;
                    let mut mo = max_opp_len;
                    r[p][ti] &= !t_bit;
                    o_ns[p][ti] &= !t_bit;
                    if o_ns[q][w] != 0 {
                        o_ns[q][w] &= o_ns[q][w] - 1;
                        if r[q][w] != 0 {
                            r[q][w] &= r[q][w] - 1;
                        }
                    } else if !drop_idle_non_trump(
                        &mut r[q],
                        &o_ns[p],
                        &opp,
                        &[0; 4],
                        trump_idx,
                        1,
                    ) {
                        return None;
                    }
                    mo[w] = mo[w].saturating_sub(1);
                    let (qt, cmr) =
                        cash_bounded_no_opp_trump(&r, &o_ns, p, &opp, &mo, ctx.trump, need_after);
                    if qt < need_after {
                        return None;
                    }
                    for s in 0..4 {
                        acc_mr[s] = acc_mr[s].min(cmr[s]);
                    }
                }
            }
            3 | 4 => {
                if kind[w] == 4 {
                    acc_mr[w] = acc_mr[w].min(stop_rank[w]);
                }
                for p in 0..2 {
                    if ns[p][w] == 0 {
                        continue;
                    }
                    any_stop = true;
                    if need_after == 0 {
                        continue;
                    }
                    let q = 1 - p;
                    let mut r = res;
                    // For a 1-round stopper (`kind == 4`), EW may cash the top card on round 1 and
                    // then lead `w` on round 2; if partner `q` had `<= 1` card in `w`, `q` makes
                    // one additional discard on round 2 beyond `max_disc[q]`.
                    if kind[w] == 4
                        && (ns[q][w].count_ones() as u8) <= 1
                        && !drop_idle_non_trump(&mut r[q], &orig_res[p], &opp, &[0; 4], None, 1)
                    {
                        return None;
                    }
                    let (qt, cmr) =
                        cash_bounded_no_opp_trump(&r, &orig_res, p, &opp, &max_opp_len, ctx.trump, need_after);
                    if qt < need_after {
                        return None;
                    }
                    for s in 0..4 {
                        acc_mr[s] = acc_mr[s].min(cmr[s]);
                    }
                }
            }
            _ => {}
        }
    }

    if any_stop {
        Some(acc_mr)
    } else {
        None
    }
}

/// Exact defender-on-lead stop + top-trump-draw + cashout theorem when `opp[ti] != 0`.
///
/// Requires a single declarer hand `d` with `>= max_opp_len[ti]` consecutive top master trumps
/// strictly above `ns[1 - d][ti] | opp[ti]`, ruff-proof side stops (`min_opp_len[s] >= 1 + ew_disc`
/// for master stops, or an un-overruffable trump above `opp[ti]` leaving `d`'s `m_t` draw trumps
/// intact), and total unstopped EW suit runs `<= slack`. Upon winning any stop trick (crossing to
/// `d` via trump or a ruff-proof side master if partner `1 - d` stopped), `d` draws all remaining
/// opponent trumps from the top and cashes out via `cash_bounded_no_opp_trump`.
fn ns_stop_draw_trumps_cashout(
    state: &State,
    ctx: &RootContext,
    ti: usize,
    ns: &[[SuitMask; 4]; 2],
    opp: &[SuitMask; 4],
    need_rem: u8,
    slack: u8,
) -> Option<[u8; 4]> {
    let o_ti = opp[ti];
    if (ns[0][ti] | ns[1][ti]) <= o_ti {
        return None;
    }
    let d = if ns[0][ti] > ns[1][ti] { 0 } else { 1 };
    let u = 1 - d;
    let d_top_t = count_top_winners(ns[d][ti], ns[u][ti] | o_ti);
    if d_top_t == 0 {
        return None;
    }
    let m_t = if (o_ti & (o_ti - 1)) == 0 {
        1
    } else {
        let (min_e, max_e) = east_orig_range(state, ctx, ti);
        let me = max_e.saturating_sub(state.played_e[ti]);
        let mw = (ctx.opp_counts[ti].saturating_sub(min_e)).saturating_sub(state.played_w[ti]);
        me.max(mw)
    };
    if m_t == 0 || d_top_t < m_t {
        return None;
    }
    let opp_t_hi = top_rank(o_ti);
    let d_after_draw = remove_top_k(ns[d][ti], m_t);
    let d_spare_ruff: Option<u8> = (d_after_draw > o_ti).then(|| {
        let above = d_after_draw & !((1u16 << (opp_t_hi + 1)) - 1);
        low_rank(above)
    });
    let u_high_ruff: Option<u8> = (ns[u][ti] > o_ti).then(|| {
        let above = ns[u][ti] & !((1u16 << (opp_t_hi + 1)) - 1);
        low_rank(above)
    });

    // Exact `[min_opp_len, max_opp_len]` per active side suit.
    let mut min_opp = [0u8; 4];
    let mut max_opp = [0u8; 4];
    max_opp[ti] = m_t;
    for s in 0..4 {
        if s == ti || opp[s] == 0 {
            continue;
        }
        let (min_e, max_e) = east_orig_range(state, ctx, s);
        let min_er = min_e.saturating_sub(state.played_e[s]);
        let max_er = max_e.saturating_sub(state.played_e[s]);
        let min_wr = (ctx.opp_counts[s].saturating_sub(max_e)).saturating_sub(state.played_w[s]);
        let max_wr = (ctx.opp_counts[s].saturating_sub(min_e)).saturating_sub(state.played_w[s]);
        min_opp[s] = min_er.min(min_wr);
        max_opp[s] = max_er.max(max_wr).min(opp[s].count_ones() as u8);
    }

    // Classify suits (with monotone demotion if defender discards on unstopped `kind=3` suits
    // could void a defender in a `kind=1` side suit before the stop trick).
    let mut kind = [0u8; 4];
    let mut stop_hand = [0usize; 4];
    let mut stop_rank = [13u8; 4];
    kind[ti] = 1;
    stop_hand[ti] = d;
    stop_rank[ti] = top_rank(ns[d][ti]);

    let try_high_ruff = |s: usize| -> Option<(usize, u8)> {
        if ns[d][s] == 0 {
            if let Some(rr) = d_spare_ruff {
                return Some((d, rr));
            }
        }
        if ns[u][s] == 0 {
            if let Some(rr) = u_high_ruff {
                return Some((u, rr));
            }
        }
        None
    };

    let mut total_ew = 0u8;
    let mut ew_disc = 0u8;
    for s in 0..4 {
        if s == ti || opp[s] == 0 {
            continue;
        }
        if (ns[0][s] | ns[1][s]) > opp[s] && min_opp[s] >= 1 {
            kind[s] = 1;
            let p = if ns[0][s] > ns[1][s] { 0 } else { 1 };
            stop_hand[s] = p;
            stop_rank[s] = top_rank(ns[p][s]);
        } else if let Some((rp, rr)) = try_high_ruff(s) {
            kind[s] = 2;
            stop_hand[s] = rp;
            stop_rank[s] = rr;
        } else {
            kind[s] = 3;
            total_ew = total_ew.saturating_add(max_opp[s]);
            if total_ew > slack {
                return None;
            }
            ew_disc = ew_disc.saturating_add(max_opp[s].saturating_sub(min_opp[s]));
        }
    }
    if ew_disc > 0 {
        loop {
            let mut changed = false;
            for s in 0..4 {
                if s != ti && kind[s] == 1 && min_opp[s] <= ew_disc {
                    if let Some((rp, rr)) = try_high_ruff(s) {
                        kind[s] = 2;
                        stop_hand[s] = rp;
                        stop_rank[s] = rr;
                    } else {
                        kind[s] = 3;
                        total_ew = total_ew.saturating_add(max_opp[s]);
                        if total_ew > slack {
                            return None;
                        }
                        ew_disc = ew_disc.saturating_add(max_opp[s].saturating_sub(min_opp[s]));
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // Reserve-suit lattice `[res, orig_res]` after at most `max_disc[p]` non-trump discards.
    let mut stop_keep = [[0u16; 4]; 2];
    let mut orig_res = [[0u16; 4]; 2];
    let mut max_disc = [0u8; 2];
    for s in 0..4 {
        if kind[s] <= 2 {
            orig_res[0][s] = ns[0][s];
            orig_res[1][s] = ns[1][s];
            if kind[s] == 1 && s != ti {
                stop_keep[stop_hand[s]][s] |= 1u16 << stop_rank[s];
            }
        } else {
            max_disc[0] += max_opp[s].saturating_sub(ns[0][s].count_ones() as u8);
            max_disc[1] += max_opp[s].saturating_sub(ns[1][s].count_ones() as u8);
        }
    }
    let mut res = orig_res;
    for p in 0..2 {
        if max_disc[p] > 0
            && !drop_idle_non_trump(
                &mut res[p],
                &orig_res[1 - p],
                opp,
                &stop_keep[p],
                Some(ti),
                max_disc[p],
            )
        {
            return None;
        }
    }

    let mut opp_no_t = *opp;
    opp_no_t[ti] = 0;
    let mut base_mo = max_opp;
    base_mo[ti] = 0;
    for s in 0..4 {
        if kind[s] == 3 {
            base_mo[s] = 0;
        }
    }
    let need_after = need_rem - 1;
    let mut acc_mr = [13u8; 4];
    acc_mr[ti] = nth_top_rank(ns[d][ti], m_t);
    let mut any_stop = false;

    let finish = |mut r: [[SuitMask; 4]; 2],
                  mut o_ns: [[SuitMask; 4]; 2],
                  mut mo: [u8; 4],
                  p: usize,
                  mut rem_draw: u8,
                  w_suit: usize,
                  acc: &mut [u8; 4]|
     -> bool {
        if need_after == 0 {
            return true;
        }
        let mut won = 0u8;
        if p == u {
            if r[u][ti] != 0 && rem_draw > 0 {
                let ul = low_rank(r[u][ti]);
                let dt = top_rank(r[d][ti]);
                r[u][ti] &= !(1u16 << ul);
                o_ns[u][ti] &= !(1u16 << ul);
                r[d][ti] &= !(1u16 << dt);
                o_ns[d][ti] &= !(1u16 << dt);
                rem_draw -= 1;
                won += 1;
            } else {
                let mut crossed = false;
                for e in 0..4 {
                    if e == ti
                        || e == w_suit
                        || kind[e] > 2
                        || r[u][e] == 0
                        || r[d][e] == 0
                        || min_opp[e] <= ew_disc
                    {
                        continue;
                    }
                    let ul = low_rank(r[u][e]);
                    let dt = top_rank(r[d][e]);
                    let others = (o_ns[u][e] & !(1u16 << ul)) | opp[e];
                    if dt > ul && (others == 0 || dt > top_rank(others)) {
                        acc[e] = acc[e].min(dt);
                        r[u][e] &= !(1u16 << ul);
                        o_ns[u][e] &= !(1u16 << ul);
                        r[d][e] &= !(1u16 << dt);
                        o_ns[d][e] &= !(1u16 << dt);
                        mo[e] = mo[e].saturating_sub(1);
                        won += 1;
                        crossed = true;
                        break;
                    }
                }
                if !crossed {
                    return false;
                }
            }
            if won >= need_after {
                return true;
            }
        }
        if rem_draw > 0 {
            r[d][ti] = remove_top_k(r[d][ti], rem_draw);
            o_ns[d][ti] = remove_top_k(o_ns[d][ti], rem_draw);
            let u_t = (r[u][ti].count_ones() as u8).min(rem_draw);
            if u_t > 0 {
                r[u][ti] = remove_low_k(r[u][ti], u_t);
                o_ns[u][ti] = remove_low_k(o_ns[u][ti], u_t);
            }
            let disc = rem_draw - u_t;
            if disc > 0
                && !drop_idle_non_trump(
                    &mut r[u],
                    &o_ns[d],
                    &opp_no_t,
                    &[0; 4],
                    Some(ti),
                    disc,
                )
            {
                return false;
            }
            won += rem_draw;
            if won >= need_after {
                return true;
            }
        }
        let need_cash = need_after - won;
        let (qt, cmr) = cash_bounded_no_opp_trump(
            &r,
            &o_ns,
            d,
            &opp_no_t,
            &mo,
            Some(Suit::ALL[ti]),
            need_cash,
        );
        if qt < need_cash {
            return false;
        }
        for s in 0..4 {
            acc[s] = acc[s].min(cmr[s]);
        }
        true
    };

    for w in 0..4 {
        match kind[w] {
            0 => {}
            1 => {
                any_stop = true;
                let p = stop_hand[w];
                let q = 1 - p;
                let hi_bit = 1u16 << stop_rank[w];
                acc_mr[w] = acc_mr[w].min(stop_rank[w]);
                if need_after > 0 {
                    let mut r = res;
                    let mut o_ns = orig_res;
                    let mut mo = base_mo;
                    r[p][w] &= !hi_bit;
                    o_ns[p][w] &= !hi_bit;
                    if o_ns[q][w] != 0 {
                        o_ns[q][w] &= o_ns[q][w] - 1;
                        if r[q][w] != 0 {
                            r[q][w] &= r[q][w] - 1;
                        }
                    } else if !drop_idle_non_trump(
                        &mut r[q],
                        &o_ns[p],
                        &opp_no_t,
                        &[0; 4],
                        Some(ti),
                        1,
                    ) {
                        return None;
                    }
                    let rem_draw = if w == ti {
                        m_t - 1
                    } else {
                        mo[w] = mo[w].saturating_sub(1);
                        m_t
                    };
                    if !finish(r, o_ns, mo, p, rem_draw, w, &mut acc_mr) {
                        return None;
                    }
                }
            }
            2 => {
                any_stop = true;
                let p = stop_hand[w];
                let q = 1 - p;
                let t_bit = 1u16 << stop_rank[w];
                acc_mr[ti] = acc_mr[ti].min(stop_rank[w]);
                if need_after > 0 {
                    let mut r = res;
                    let mut o_ns = orig_res;
                    let mut mo = base_mo;
                    r[p][ti] &= !t_bit;
                    o_ns[p][ti] &= !t_bit;
                    if o_ns[q][w] != 0 {
                        o_ns[q][w] &= o_ns[q][w] - 1;
                        if r[q][w] != 0 {
                            r[q][w] &= r[q][w] - 1;
                        }
                    } else if !drop_idle_non_trump(
                        &mut r[q],
                        &o_ns[p],
                        &opp_no_t,
                        &[0; 4],
                        Some(ti),
                        1,
                    ) {
                        return None;
                    }
                    mo[w] = mo[w].saturating_sub(1);
                    if !finish(r, o_ns, mo, p, m_t, w, &mut acc_mr) {
                        return None;
                    }
                }
            }
            3 => {
                for p in 0..2 {
                    if ns[p][w] == 0 {
                        continue;
                    }
                    any_stop = true;
                    if need_after > 0 && !finish(res, orig_res, base_mo, p, m_t, w, &mut acc_mr) {
                        return None;
                    }
                }
            }
            _ => {}
        }
    }

    any_stop.then_some(acc_mr)
}

/// Drops `count` non-trump cards outside `keep` from `hand`, preferring non-winner / non-entry
/// spots first so guaranteed cashers and entries survive forced discards.
fn drop_idle_non_trump(
    hand: &mut [SuitMask; 4],
    partner_hi: &[SuitMask; 4],
    opp: &[SuitMask; 4],
    keep: &[SuitMask; 4],
    trump_idx: Option<usize>,
    mut count: u8,
) -> bool {
    while count > 0 {
        let mut best_s: Option<usize> = None;
        let mut best_pri: u8 = 0;
        let mut best_bit: u16 = 0;
        for s in 0..4 {
            if Some(s) == trump_idx {
                continue;
            }
            let avail = hand[s] & !keep[s];
            if avail == 0 {
                continue;
            }
            let lo_bit = avail & avail.wrapping_neg();
            let tot = hand[s].count_ones() as u8;
            let top_k = count_top_winners(hand[s], partner_hi[s] | opp[s]);
            let p_master =
                partner_hi[s] != 0 && (opp[s] == 0 || partner_hi[s] > opp[s]) && partner_hi[s] > lo_bit;
            let entry_need = u8::from(p_master);
            let is_top_winner = top_k >= tot;
            let pri = if !is_top_winner && tot > top_k + entry_need {
                // Pure idle spot: neither a top winner nor the sole entry to partner's master.
                4
            } else if !is_top_winner && top_k > 0 {
                3
            } else if !is_top_winner {
                2
            } else {
                1
            };
            if pri > best_pri {
                best_pri = pri;
                best_s = Some(s);
                best_bit = lo_bit;
            }
        }
        let Some(s) = best_s else {
            return false;
        };
        hand[s] ^= best_bit;
        count -= 1;
    }
    true
}

/// Sound casher count when `r[p] <= actual[p] <= hi[p]` and opponents hold no trumps: all positive
/// plays draw from `r`, while all partner-blocking and partner-void checks use `hi`.
fn cash_bounded_no_opp_trump(
    r: &[[SuitMask; 4]; 2],
    hi: &[[SuitMask; 4]; 2],
    leader: usize,
    opp: &[SuitMask; 4],
    max_opp_len: &[u8; 4],
    trump: Option<Suit>,
    cutoff: u8,
) -> (u8, [u8; 4]) {
    let partner = 1 - leader;
    let lh = r[leader];
    let ph = r[partner];
    let l_hi = hi[leader];
    let p_hi = hi[partner];

    let cash_one = |my: &[SuitMask; 4],
                    pt_lo: &[SuitMask; 4],
                    pt_hi: &[SuitMask; 4],
                    mo: &[u8; 4]|
     -> (u8, [u8; 4]) {
        let mut c = [0u8; 4];
        let mut mr = [13u8; 4];
        for s in 0..4 {
            let eff_o = if mo[s] == 0 { 0 } else { opp[s] };
            let others = pt_hi[s] | eff_o;
            let top_k = count_top_winners(my[s], others);
            if top_k > 0 && others != 0 {
                mr[s] = nth_top_rank(my[s], top_k);
            }
            if top_k >= mo[s] && (pt_hi[s].count_ones() as u8) <= top_k {
                c[s] = my[s].count_ones() as u8;
            } else {
                c[s] = top_k;
            }
        }
        let tricks = match trump {
            None => c[0] + c[1] + c[2] + c[3],
            Some(t) => {
                let ti = t.index();
                if pt_hi[ti] == 0 {
                    c[0] + c[1] + c[2] + c[3]
                } else {
                    let mut tot = c[ti];
                    for s in 0..4 {
                        if s != ti {
                            tot += c[s].min(pt_lo[s].count_ones() as u8);
                        }
                    }
                    tot
                }
            }
        };
        (tricks, mr)
    };

    let (mut best, mut best_mr) = cash_one(&lh, &ph, &p_hi, max_opp_len);
    if best >= cutoff {
        return (best, best_mr);
    }
    let mut l_top = [0u8; 4];
    for s in 0..4 {
        let eff_o = if max_opp_len[s] == 0 { 0 } else { opp[s] };
        l_top[s] = count_top_winners(lh[s], p_hi[s] | eff_o);
    }
    let rem_lb_p = (ph[0].count_ones()
        + ph[1].count_ones()
        + ph[2].count_ones()
        + ph[3].count_ones()) as u8;

    for e in 0..4 {
        if lh[e] == 0 || ph[e] == 0 {
            continue;
        }
        let l_low = low_rank(lh[e]);
        let p_top = top_rank(ph[e]);
        let eff_oe = if max_opp_len[e] == 0 { 0 } else { opp[e] };
        if p_top <= l_low || (eff_oe != 0 && p_top <= top_rank(eff_oe)) {
            continue;
        }
        let mut la = lh;
        let mut pa = ph;
        let mut la_hi = l_hi;
        let mut pa_hi = p_hi;
        let mut mo = *max_opp_len;
        let mut mr = [13u8; 4];
        let mut pre = 0u8;
        for s in 0..4 {
            let ks = if s == e {
                l_top[e]
                    .min((lh[e].count_ones() as u8).saturating_sub(1))
                    .min((ph[e].count_ones() as u8).saturating_sub(1))
            } else {
                l_top[s].min(ph[s].count_ones() as u8)
            };
            if ks > 0 {
                if (p_hi[s] | opp[s]) != 0 {
                    mr[s] = nth_top_rank(lh[s], ks);
                }
                la[s] = remove_top_k(la[s], ks);
                la_hi[s] = remove_top_k(la_hi[s], ks);
                pa[s] = remove_low_k(pa[s], ks);
                pa_hi[s] = remove_low_k(pa_hi[s], ks);
                mo[s] = mo[s].saturating_sub(ks);
                pre += ks;
            }
        }
        mr[e] = p_top;
        la[e] &= !(1u16 << l_low);
        la_hi[e] &= !(1u16 << l_low);
        pa[e] &= !(1u16 << p_top);
        pa_hi[e] &= !(1u16 << p_top);
        mo[e] = mo[e].saturating_sub(1);

        let (post, post_mr) = cash_one(&pa, &la, &la_hi, &mo);
        let mut tot = pre + 1 + post;
        let p_no_trump = trump.map_or(true, |t| pa_hi[t.index()] == 0);
        if p_no_trump && tot < rem_lb_p {
            let mut idle = rem_lb_p.saturating_sub(tot);
            for s in 0..4 {
                if s == e || idle == 0 || pa_hi[s] != 0 {
                    continue;
                }
                let ks = l_top[s].min(ph[s].count_ones() as u8);
                let top_rem = l_top[s].saturating_sub(ks);
                let extra = if top_rem >= mo[s] {
                    la[s].count_ones() as u8
                } else {
                    top_rem
                };
                if extra > 0 {
                    let take = extra.min(idle);
                    let rk = ks + top_rem.min(take);
                    if rk > 0 && (p_hi[s] | opp[s]) != 0 {
                        mr[s] = mr[s].min(nth_top_rank(lh[s], rk));
                    }
                    tot += take;
                    idle -= take;
                }
            }
        }
        if tot > best {
            for s in 0..4 {
                mr[s] = mr[s].min(post_mr[s]);
            }
            best = tot;
            best_mr = mr;
            if best >= cutoff {
                return (best, best_mr);
            }
        }

        // Round-trip `leader -> partner (via e) -> leader (via e2)` after stop trick.
        let rem_lb_l = (lh[0].count_ones()
            + lh[1].count_ones()
            + lh[2].count_ones()
            + lh[3].count_ones()) as u8;
        if rem_lb_l < 4 || rem_lb_l < cutoff {
            continue;
        }
        let base_mr = {
            let mut bm = [13u8; 4];
            for s in 0..4 {
                if s == e {
                    bm[e] = p_top;
                } else {
                    let ks = l_top[s].min(ph[s].count_ones() as u8);
                    let eo = if max_opp_len[s] == 0 { 0 } else { opp[s] };
                    if ks > 0 && (p_hi[s] | eo) != 0 {
                        bm[s] = nth_top_rank(lh[s], ks);
                    }
                }
            }
            bm
        };
        let mut p_top_w = [0u8; 4];
        for s in 0..4 {
            let eo = if mo[s] == 0 { 0 } else { opp[s] };
            p_top_w[s] = count_top_winners(pa[s], la_hi[s] | eo);
        }
        for e2 in 0..4 {
            if pa[e2] == 0 || la[e2] == 0 {
                continue;
            }
            let p2_low = low_rank(pa[e2]);
            let l2_top = top_rank(la[e2]);
            let eo2 = if mo[e2] == 0 { 0 } else { opp[e2] };
            if l2_top <= p2_low || (eo2 != 0 && l2_top <= top_rank(eo2)) {
                continue;
            }
            let mut p2 = pa;
            let mut l2 = la;
            let mut p2_hi = pa_hi;
            let mut l2_hi = la_hi;
            let mut mo2 = mo;
            let mut mr2 = base_mr;
            let mut mid = 0u8;
            for s in 0..4 {
                let pk = if s == e2 {
                    p_top_w[e2]
                        .min((p2[e2].count_ones() as u8).saturating_sub(1))
                        .min((l2[e2].count_ones() as u8).saturating_sub(1))
                } else {
                    p_top_w[s].min(l2[s].count_ones() as u8)
                };
                if pk > 0 {
                    let eo = if mo[s] == 0 { 0 } else { opp[s] };
                    if (la_hi[s] | eo) != 0 {
                        mr2[s] = mr2[s].min(nth_top_rank(pa[s], pk));
                    }
                    p2[s] = remove_top_k(p2[s], pk);
                    p2_hi[s] = remove_top_k(p2_hi[s], pk);
                    l2[s] = remove_low_k(l2[s], pk);
                    l2_hi[s] = remove_low_k(l2_hi[s], pk);
                    mo2[s] = mo2[s].saturating_sub(pk);
                    mid += pk;
                }
            }
            mr2[e2] = mr2[e2].min(l2_top);
            p2[e2] &= !(1u16 << p2_low);
            p2_hi[e2] &= !(1u16 << p2_low);
            l2[e2] &= !(1u16 << l2_top);
            l2_hi[e2] &= !(1u16 << l2_top);
            mo2[e2] = mo2[e2].saturating_sub(1);
            let (post2, post2_mr) = cash_one(&l2, &p2, &p2_hi, &mo2);
            let mut tot2 = pre + 1 + mid + 1 + post2;
            let l_no_trump = trump.map_or(true, |t| l2_hi[t.index()] == 0);
            if l_no_trump && tot2 < rem_lb_l {
                let mut idle = rem_lb_l.saturating_sub(tot2);
                for s in 0..4 {
                    if s == e2 || idle == 0 || l2_hi[s] != 0 {
                        continue;
                    }
                    let pk = p_top_w[s].min(la[s].count_ones() as u8);
                    let top_rem = p_top_w[s].saturating_sub(pk);
                    let extra = if top_rem >= mo2[s] {
                        p2[s].count_ones() as u8
                    } else {
                        top_rem
                    };
                    if extra > 0 {
                        let take = extra.min(idle);
                        let rk = pk + top_rem.min(take);
                        let eo = if mo[s] == 0 { 0 } else { opp[s] };
                        if rk > 0 && (la_hi[s] | eo) != 0 {
                            mr2[s] = mr2[s].min(nth_top_rank(pa[s], rk));
                        }
                        tot2 += take;
                        idle -= take;
                    }
                }
            }
            if tot2 > best {
                for s in 0..4 {
                    mr2[s] = mr2[s].min(post2_mr[s]);
                }
                best = tot2;
                best_mr = mr2;
                if best >= cutoff {
                    return (best, best_mr);
                }
            }
        }
    }
    (best, best_mr)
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

/// Fast zero-window wrapper around `quick_tricks_ew_with_cutoff(state, ctx, need_ew)`:
/// returns `Some(min_rank)` iff E/W can take at least `need_ew` immediate quick tricks.
#[inline]
pub(crate) fn quick_tricks_ew_makes(
    state: &State,
    ctx: &RootContext,
    need_ew: u8,
) -> Option<[u8; 4]> {
    if state.trick_len != 0 || !state.lead.is_defender() || state.valid_shapes.is_empty() {
        return None;
    }
    if need_ew == 0 {
        return Some([13; 4]);
    }
    let rem = ctx.cards_per_hand.saturating_sub(state.tricks_played);
    if rem == 0 || need_ew > rem {
        return None;
    }
    // Tight O(1) ceiling (invariant across conditional branches): in non-trump suits E/W only wins
    // cashers when `opp_s > ns_s` (and no declarer hand with trumps is void in `s`), while all
    // trump cashers and side-suit ruffs consume cards from `opp[ti]`.
    let mut ceil = 0u8;
    match ctx.trump {
        None => {
            for s in 0..4 {
                let o = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
                if o > (state.ns_cards[0][s] | state.ns_cards[1][s]) {
                    ceil += o.count_ones() as u8;
                }
            }
        }
        Some(t) => {
            let ti = t.index();
            let o_t = state.pinned_e[ti] | state.pinned_w[ti] | state.floating[ti];
            ceil += o_t.count_ones() as u8;
            let can_draw_ns_t = o_t > (state.ns_cards[0][ti] | state.ns_cards[1][ti]);
            let n_t = !can_draw_ns_t && state.ns_cards[0][ti] != 0;
            let s_t = !can_draw_ns_t && state.ns_cards[1][ti] != 0;
            for s in 0..4 {
                if s == ti {
                    continue;
                }
                let n_s = state.ns_cards[0][s];
                let s_s = state.ns_cards[1][s];
                if (n_t && n_s == 0) || (s_t && s_s == 0) {
                    continue;
                }
                let o = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
                if o > (n_s | s_s) {
                    ceil += o.count_ones() as u8;
                }
            }
        }
    }
    if ceil < need_ew {
        return None;
    }
    let (qt, mr) = quick_tricks_ew_inner(state, ctx, need_ew, true);
    (qt >= need_ew).then_some(mr)
}

/// Like `quick_tricks_ew_with_ranks`, stopping as soon as at least `cutoff` EW quick tricks are
/// proven (100% sound for zero-window refutation when `cutoff = rem - need_rem + 1`).
#[inline]
pub(crate) fn quick_tricks_ew_with_cutoff(
    state: &State,
    ctx: &RootContext,
    cutoff: u8,
) -> (u8, [u8; 4]) {
    quick_tricks_ew_inner(state, ctx, cutoff, false)
}

fn quick_tricks_ew_inner(
    state: &State,
    ctx: &RootContext,
    cutoff: u8,
    makes_only: bool,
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
        let (q1, m1) = quick_tricks_ew_inner(&b1, ctx, eff_cut, makes_only);
        if q1 >= eff_cut {
            return (q1, m1);
        }
        let (q2, m2) = quick_tricks_ew_inner(&b2, ctx, eff_cut, makes_only);
        return if q2 > q1 { (q2, m2) } else { (q1, m1) };
    }

    let ns_safe = compute_ew_safe_rounds(state, ctx);
    let (casher_qt, casher_mr) = ew_casher_quick_tricks(state, ctx, &ns_safe, rem, eff_cut);
    let Some(trump) = ctx.trump else {
        return (casher_qt.min(rem), casher_mr);
    };
    if casher_qt >= eff_cut {
        return (casher_qt.min(rem), casher_mr);
    }
    let ti = trump.index();
    let opp_t_cnt =
        (state.pinned_e[ti] | state.pinned_w[ti] | state.floating[ti]).count_ones() as u8;
    // Every single-ruff or cross-ruff trick consumes an opponent trump, so `ruff_qt <= opp_t_cnt`.
    if opp_t_cnt == 0 || (makes_only && opp_t_cnt < eff_cut) || opp_t_cnt < casher_qt {
        return (casher_qt.min(rem), casher_mr);
    }
    let ruff_qt = ew_ruff_cross_ruff_quick_tricks(state, ctx, &ns_safe, eff_cut);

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
    if let Some(si) = state.valid_shapes.single_index() {
        let k = ctx.shapes[si][s];
        return (k, k);
    }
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

/// Fused single-pass computation of `(safe_rounds, max_opp_len)` for `quick_tricks_ns_with_cutoff`,
/// querying `east_orig_range` at most once per suit.
fn compute_ns_safe_and_max_opp(
    state: &State,
    ctx: &RootContext,
    opp: &[SuitMask; 4],
) -> ([u8; 4], [u8; 4]) {
    let single_shape = state.valid_shapes.single_index().map(|si| ctx.shapes[si]);
    let (ti_opt, e_has_trump, w_has_trump) = match ctx.trump {
        None => (None, false, false),
        Some(trump) => {
            let ti = trump.index();
            if opp[ti] == 0 {
                (Some(ti), false, false)
            } else if let Some(sh) = single_shape {
                let et = sh[ti] > state.played_e[ti];
                let wt = ctx.opp_counts[ti] - sh[ti] > state.played_w[ti];
                (Some(ti), et, wt)
            } else {
                let pe_t = state.played_e[ti] as usize;
                let et = pe_t < 13 && !state.valid_shapes.is_disjoint(&ctx.mask_ge[ti][pe_t + 1]);
                let wt = ctx.opp_counts[ti]
                    .checked_sub(state.played_w[ti] + 1)
                    .is_some_and(|max_e| {
                        !state.valid_shapes.is_disjoint(&ctx.mask_le[ti][max_e as usize])
                    });
                (Some(ti), et, wt)
            }
        }
    };
    let check_ruff = e_has_trump || w_has_trump;

    let mut safe = [13u8; 4];
    let mut max_opp = [0u8; 4];
    for s in 0..4 {
        let opp_s = opp[s];
        let n_s = state.ns_cards[0][s];
        let s_s = state.ns_cards[1][s];
        let ns_s = n_s | s_s;
        let ns_master = ns_s > opp_s;

        let need_safe = check_ruff && Some(s) != ti_opt && if !ns_master {
            safe[s] = 0;
            false
        } else {
            true
        };
        let need_max = if opp_s == 0 {
            false
        } else if (opp_s & (opp_s - 1)) == 0 {
            max_opp[s] = 1;
            false
        } else if !ns_master
            || ((n_s & n_s.wrapping_sub(1)) == 0 && (s_s & s_s.wrapping_sub(1)) == 0)
        {
            max_opp[s] = 13;
            false
        } else {
            true
        };

        if !need_safe && !need_max {
            continue;
        }
        let (min_e, max_e) = match single_shape {
            Some(sh) => (sh[s], sh[s]),
            None => east_orig_range(state, ctx, s),
        };
        if need_safe {
            let min_rem_e = min_e - state.played_e[s];
            let min_rem_w = (ctx.opp_counts[s] - max_e) - state.played_w[s];
            safe[s] = match (e_has_trump, w_has_trump) {
                (true, true) => min_rem_e.min(min_rem_w),
                (true, false) => min_rem_e,
                (false, true) => min_rem_w,
                (false, false) => 13,
            };
        }
        if need_max {
            let max_rem_e = max_e.saturating_sub(state.played_e[s]);
            let max_rem_w =
                (ctx.opp_counts[s].saturating_sub(min_e)).saturating_sub(state.played_w[s]);
            max_opp[s] = max_rem_e.max(max_rem_w);
        }
    }
    (safe, max_opp)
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
        // When `safe_rounds[s] == 13 && max_opp_len[s] == 0`, both defenders have already
        // exhausted suit `s`, so `leader_hand[s]` only needs to outrank `partner_hand[s]`.
        let eff_opp = if safe_rounds[s] == 13 && max_opp_len[s] == 0 {
            0
        } else {
            opp[s]
        };
        let others = partner_hand[s] | eff_opp;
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
    let ns_no_trumps = ctx.trump.map_or(true, |t| {
        let ti = t.index();
        (state.ns_cards[0][ti] | state.ns_cards[1][ti]) == 0
    });
    if active_suits == 0 {
        if let Some(res) = ew_length_trump_and_cross(
            state,
            ctx,
            ns_safe,
            ns_no_trumps,
            leader_is_e,
            pinned_leader,
            pinned_partner,
            rem,
            0,
            cutoff,
        ) {
            return res;
        }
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

    // 3. Length establishment, partner 1/2-cross, shared-suit unblock, and trump-draw cashout.
    if best < cutoff {
        if let Some(res) = ew_length_trump_and_cross(
            state,
            ctx,
            ns_safe,
            ns_no_trumps,
            leader_is_e,
            pinned_leader,
            pinned_partner,
            rem,
            best,
            cutoff,
        ) {
            return res;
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

/// Exact existential EW cashout bound on a single valid shape witness, covering:
///   - When N/S hold no trumps: leader length establishment, 1-cross, shared-suit unblocking
///     (`A x` -> `K Q J x x`) into partner's cashers, and 2-cross round-trip cashing.
///   - When N/S hold trumps: unruffed (`<= ns_safe[s]`) leader/partner 1-cross cashing plus
///     leader or partner trump-drawing (`>= max_ns[ti]`) followed by unrestricted side cashers,
///     ensuring neither defender is ever forced to ruff their partner's side winners.
/// Returns an exact PartitionTT `min_rank` witness (established spot cards stay unconstrained).
#[allow(clippy::too_many_arguments)]
fn ew_length_trump_and_cross(
    state: &State,
    ctx: &RootContext,
    ns_safe: &[u8; 4],
    ns_no_trumps: bool,
    leader_is_e: bool,
    pinned_l: &[SuitMask; 4],
    pinned_p: &[SuitMask; 4],
    rem: u8,
    prev_best: u8,
    cutoff: u8,
) -> Option<(u8, [u8; 4])> {
    // Fast O(1) per-suit ceiling before zeroing the 504-byte prefix tables or scanning top runs.
    let mut max_ns = [0u8; 4];
    let mut above_arr = [0u16; 4];
    let mut ceil_full = 0u8;
    let mut ceil_safe = 0u8;
    for s in 0..4 {
        let opp_s = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
        let ns_s = state.ns_cards[0][s] | state.ns_cards[1][s];
        let mn = (state.ns_cards[0][s].count_ones() as u8)
            .max(state.ns_cards[1][s].count_ones() as u8);
        max_ns[s] = mn;
        if opp_s <= ns_s {
            continue;
        }
        let above = if ns_s == 0 {
            opp_s
        } else {
            opp_s & !((1u16 << (top_rank(ns_s) + 1)) - 1)
        };
        above_arr[s] = above;
        let ak = above.count_ones() as u8;
        let suit_cap = if ak >= mn.max(1) {
            opp_s.count_ones() as u8
        } else {
            ak
        };
        ceil_full = ceil_full.saturating_add(suit_cap);
        ceil_safe = ceil_safe.saturating_add(suit_cap.min(ns_safe[s]));
    }
    let fast_ceil = if ns_no_trumps {
        ceil_full
    } else {
        let ti = ctx.trump.unwrap().index();
        if (above_arr[ti].count_ones() as u8) >= max_ns[ti] {
            ceil_full
        } else {
            ceil_safe
        }
    };
    if fast_ceil.min(rem) <= prev_best || fast_ceil < cutoff {
        return None;
    }

    let mut pref = [[[0u16; 14]; 4]; 2];
    let mut pref_lr = [[[13u8; 14]; 4]; 2];
    let mut tlen = [[0u8; 4]; 2];
    let mut all_pref = [[0u16; 14]; 4];
    let mut all_lr = [[13u8; 14]; 4];
    let mut alen = [0u8; 4];

    for s in 0..4 {
        let mut am = above_arr[s];
        if am == 0 {
            continue;
        }
        let mut ak = 0usize;
        let mut aacc = 0u16;
        let mut blocked = [false; 2];
        while am != 0 {
            let r = top_rank(am);
            let bit = 1u16 << r;
            am ^= bit;
            ak += 1;
            aacc |= bit;
            all_pref[s][ak] = aacc;
            all_lr[s][ak] = r;
            for side in 0..2 {
                if !blocked[side] {
                    let opp_pin = if side == 0 { pinned_p[s] } else { pinned_l[s] };
                    if (opp_pin & bit) != 0 {
                        blocked[side] = true;
                    } else {
                        pref[side][s][ak] = aacc;
                        pref_lr[side][s][ak] = r;
                        tlen[side][s] = ak as u8;
                    }
                }
            }
        }
        alen[s] = ak as u8;
    }
    if !ns_no_trumps {
        let ti = ctx.trump.unwrap().index();
        if tlen[0][ti].max(tlen[1][ti]) < max_ns[ti]
            && (ceil_safe.min(rem) <= prev_best || ceil_safe < cutoff)
        {
            return None;
        }
    }

    let fix_e = [
        state.played_e[0] + state.pinned_e[0].count_ones() as u8,
        state.played_e[1] + state.pinned_e[1].count_ones() as u8,
        state.played_e[2] + state.pinned_e[2].count_ones() as u8,
        state.played_e[3] + state.pinned_e[3].count_ones() as u8,
    ];
    let fix_w = [
        state.played_w[0] + state.pinned_w[0].count_ones() as u8,
        state.played_w[1] + state.pinned_w[1].count_ones() as u8,
        state.played_w[2] + state.pinned_w[2].count_ones() as u8,
        state.played_w[3] + state.pinned_w[3].count_ones() as u8,
    ];
    let fl = state.floating;

    // Max consecutive tricks `side` can win in `s` (capped by `cap`), returning `(tricks, mr_s)`.
    let suit_run = |side: usize, s: usize, my_rem: u8, ot_rem: u8, cap: u8| -> (u8, u8) {
        let tl = tlen[side][s];
        let lim = my_rem.min(cap);
        if tl == 0 || lim == 0 {
            return (0, 13);
        }
        let (my_pin, ot_pin) = if side == 0 {
            (pinned_l[s], pinned_p[s])
        } else {
            (pinned_p[s], pinned_l[s])
        };
        let mn = max_ns[s];
        if mn == 0 && ot_pin == 0 && (my_pin == 0 || fl[s] == 0) {
            return (lim, 13);
        }
        let mut c_top = 0u8;
        for k in (1..=tl.min(lim)).rev() {
            if ((my_pin | (pref[side][s][k as usize] & fl[s])).count_ones() as u8) <= my_rem {
                c_top = k;
                break;
            }
        }
        if c_top == 0 {
            return (0, 13);
        }
        let mut best_c = c_top;
        let mut best_mr = pref_lr[side][s][c_top as usize];

        let mn_eff = mn.max(1);
        if tl >= mn_eff && lim > best_c {
            let req = pref[side][s][mn_eff as usize];
            if ((my_pin | (req & fl[s])).count_ones() as u8) <= my_rem {
                let len_c = if ot_rem <= mn_eff {
                    lim
                } else if ot_pin == 0 {
                    let my_low_pin = (my_pin & !req).count_ones() as u8;
                    my_rem.saturating_sub(my_low_pin).min(lim)
                } else {
                    0
                };
                if len_c > best_c {
                    best_c = len_c;
                    best_mr = pref_lr[side][s][mn_eff as usize];
                }
            }
        }
        (best_c, best_mr)
    };

    // Shared-suit unblock (`leader` cashes `k1` top masters in `u`, then leads a low `u` to
    // `partner`'s next masters + established length), transferring lead to `partner`.
    let unblock_to_partner = |u: usize, lr: u8, pr: u8| -> (u8, u8) {
        let max_k1 = tlen[0][u]
            .min(lr.saturating_sub(1))
            .min(pr.saturating_sub(1));
        if max_k1 == 0 || alen[u] < 2 {
            return (0, 13);
        }
        let (mut best_u, mut best_umr) = (0u8, 13u8);
        for k1 in 1..=max_k1 {
            let top_k1 = all_pref[u][k1 as usize];
            if ((pinned_l[u] | (top_k1 & fl[u])).count_ones() as u8) > lr {
                break;
            }
            // Count consecutive masters `k1 + 1 ..= k1 + k2_max` not pinned to leader.
            let mut k2_max = 0u8;
            while k1 + k2_max < alen[u] {
                let nxt = all_pref[u][(k1 + k2_max + 1) as usize] ^ all_pref[u][(k1 + k2_max) as usize];
                if (pinned_l[u] & nxt) != 0 {
                    break;
                }
                k2_max += 1;
            }
            if k2_max == 0 {
                continue;
            }
            let max_k2 = k2_max.min(pr - k1);
            let mut c_top = 0u8;
            for k2 in (1..=max_k2).rev() {
                let mid = all_pref[u][(k1 + k2) as usize] ^ top_k1;
                if ((pinned_p[u] | (mid & fl[u])).count_ones() as u8) <= pr {
                    c_top = k1 + k2;
                    break;
                }
            }
            if c_top > best_u {
                best_u = c_top;
                best_umr = all_lr[u][c_top as usize];
            }
            // Length establishment after `m_need = max(max_ns[u], k1 + 1)` rounds.
            let m_need = max_ns[u].max(k1 + 1);
            if k1 + k2_max >= m_need && pr >= m_need && pr > best_u {
                let mid = all_pref[u][m_need as usize] ^ top_k1;
                if ((pinned_p[u] | (mid & fl[u])).count_ones() as u8) <= pr {
                    let len_u = if lr <= m_need {
                        pr
                    } else if (pinned_l[u] & !top_k1) == 0 {
                        let p_low_pin = (pinned_p[u] & !mid).count_ones() as u8;
                        pr.saturating_sub(p_low_pin.saturating_sub(k1))
                    } else {
                        0
                    };
                    if len_u > best_u {
                        best_u = len_u;
                        best_umr = all_lr[u][m_need as usize];
                    }
                }
            }
        }
        (best_u, best_umr)
    };

    // Memoize `suit_run` per `(side, s, my_rem, full_flag)` (since `ot_rem = opp_cnt[s] - my_rem`
    // is uniquely determined by `my_rem`) so multi-shape states evaluate each length at most once.
    let mut sr_cache = [[[(255u8, 13u8); 14]; 4]; 4];
    let mut suit_run_cached =
        |side: usize, s: usize, my_rem: u8, ot_rem: u8, cap: u8| -> (u8, u8) {
            let slot = &mut sr_cache[side * 2 + usize::from(cap == 13)][s][my_rem as usize];
            if slot.0 == 255 {
                *slot = suit_run(side, s, my_rem, ot_rem, cap);
            }
            *slot
        };

    let mut best = prev_best;
    let mut best_mr = [13u8; 4];

    for idx in state.valid_shapes.iter_ones() {
        let sh = ctx.shapes[idx];
        let mut ok_sh = true;
        let mut l_rem = [0u8; 4];
        let mut p_rem = [0u8; 4];
        for s in 0..4 {
            let w_orig = ctx.opp_counts[s] - sh[s];
            if sh[s] < fix_e[s] || w_orig < fix_w[s] {
                ok_sh = false;
                break;
            }
            let er = sh[s] - state.played_e[s];
            let wr = w_orig - state.played_w[s];
            if leader_is_e {
                l_rem[s] = er;
                p_rem[s] = wr;
            } else {
                l_rem[s] = wr;
                p_rem[s] = er;
            }
        }
        if !ok_sh {
            continue;
        }

        if ns_no_trumps {
            let (mut lc, mut lmr) = ([0u8; 4], [13u8; 4]);
            let (mut pc, mut pmr) = ([0u8; 4], [13u8; 4]);
            let (mut l_sum, mut p_sum) = (0u8, 0u8);
            for s in 0..4 {
                let (c0, m0) = suit_run_cached(0, s, l_rem[s], p_rem[s], 13);
                lc[s] = c0;
                lmr[s] = m0;
                l_sum = l_sum.saturating_add(c0);
                let (c1, m1) = suit_run_cached(1, s, p_rem[s], l_rem[s], 13);
                pc[s] = c1;
                pmr[s] = m1;
                p_sum = p_sum.saturating_add(c1);
            }

            // (a1) Leader alone cashes top + length-established suits.
            let l_tot = l_sum.min(rem);
            if l_tot > best {
                best = l_tot;
                best_mr = lmr;
                if best >= cutoff {
                    return Some((best, best_mr));
                }
            }

            // (a2) 1-cross: leader disjoint suits -> `e` -> partner cashes all `pc` suits.
            if p_sum > 0 && (0..4).any(|e| pc[e] > 0 && l_rem[e] > 0) {
                let mut mr = pmr;
                let mut tot = p_sum.min(rem);
                for s in 0..4 {
                    if tot >= rem {
                        break;
                    }
                    if pc[s] == 0 && lc[s] > 0 {
                        tot += lc[s].min(rem - tot);
                        mr[s] = mr[s].min(lmr[s]);
                    }
                }
                if tot > best {
                    best = tot;
                    best_mr = mr;
                    if best >= cutoff {
                        return Some((best, best_mr));
                    }
                }

                // (a3) 2-cross round-trip: leader pre-cash -> `e1` -> partner mid-cash -> `e2` -> leader.
                for e1 in 0..4 {
                    if pc[e1] == 0 || l_rem[e1] == 0 || pc[e1] >= rem {
                        continue;
                    }
                    for e2 in 0..4 {
                        if e2 == e1 || lc[e2] == 0 || p_rem[e2] == 0 {
                            continue;
                        }
                        let mut mr2 = [13u8; 4];
                        mr2[e1] = pmr[e1];
                        let mut after_p = pc[e1];
                        for s in 0..4 {
                            if s != e1 && s != e2 && pc[s] > lc[s] && after_p < rem {
                                after_p += pc[s].min(rem - after_p);
                                mr2[s] = pmr[s];
                            }
                        }
                        if after_p >= rem {
                            continue;
                        }
                        let mut tot2 = after_p + lc[e2].min(rem - after_p);
                        mr2[e2] = lmr[e2];
                        for s in 0..4 {
                            if s != e1 && s != e2 && lc[s] >= pc[s] && lc[s] > 0 && tot2 < rem {
                                tot2 += lc[s].min(rem - tot2);
                                mr2[s] = lmr[s];
                            }
                        }
                        if tot2 > best {
                            best = tot2;
                            best_mr = mr2;
                            if best >= cutoff {
                                return Some((best, best_mr));
                            }
                        }
                    }
                }
            }

            // (a4) Shared-suit unblock: leader cashes top `k1` in `u`, crosses in `u` to partner's
            //      remaining winners in `u`, then partner cashes `pc[s]` (`s != u`), with optional
            //      pre-cash of disjoint `lc[s]` (`pc[s] == 0, s != u`) by leader.
            for u in 0..4 {
                if p_rem[u] <= pc[u] || l_rem[u] < 2 {
                    continue;
                }
                let (uc, umr) = unblock_to_partner(u, l_rem[u], p_rem[u]);
                if uc <= pc[u] {
                    continue;
                }
                let mut mr = [13u8; 4];
                mr[u] = umr;
                let mut tot = uc.min(rem);
                for s in 0..4 {
                    if s != u && pc[s] > 0 && tot < rem {
                        tot += pc[s].min(rem - tot);
                        mr[s] = pmr[s];
                    }
                }
                for s in 0..4 {
                    if s != u && pc[s] == 0 && lc[s] > 0 && tot < rem {
                        tot += lc[s].min(rem - tot);
                        mr[s] = lmr[s];
                    }
                }
                if tot > best {
                    best = tot;
                    best_mr = mr;
                    if best >= cutoff {
                        return Some((best, best_mr));
                    }
                }
            }
            continue;
        }

        // Trump contract with at least one N/S trump remaining (`ti`, `max_ns_t >= 1`).
        let ti = ctx.trump.unwrap().index();
        let max_ns_t = max_ns[ti];
        let (mut lc_s, mut lmr_s) = ([0u8; 4], [13u8; 4]);
        let (mut pc_s, mut pmr_s) = ([0u8; 4], [13u8; 4]);
        for s in 0..4 {
            let (c0, m0) = suit_run_cached(0, s, l_rem[s], p_rem[s], ns_safe[s]);
            lc_s[s] = c0;
            lmr_s[s] = m0;
            let (c1, m1) = suit_run_cached(1, s, p_rem[s], l_rem[s], ns_safe[s]);
            pc_s[s] = c1;
            pmr_s[s] = m1;
        }

        // (b1) Leader alone (trump winners first, then unruffed side winners while partner still
        //      holds non-trump cards so partner is never forced to ruff).
        {
            let lt = lc_s[ti];
            let draws_all = lt >= max_ns_t;
            let side_cap = rem.saturating_sub(p_rem[ti].max(lt));
            let mut mr = [13u8; 4];
            if lt > 0 {
                mr[ti] = lmr_s[ti];
            }
            let mut side_tot = 0u8;
            for s in 0..4 {
                if s == ti || side_tot >= side_cap {
                    continue;
                }
                let (cs, ms) = if draws_all {
                    suit_run_cached(0, s, l_rem[s], p_rem[s], 13)
                } else {
                    (lc_s[s], lmr_s[s])
                };
                if cs > 0 {
                    side_tot += cs.min(side_cap - side_tot);
                    mr[s] = ms;
                }
            }
            let tot = lt + side_tot;
            if tot > best {
                best = tot;
                best_mr = mr;
                if best >= cutoff {
                    return Some((best, best_mr));
                }
            }

            // (b1') Leader draws all N/S trumps (`lt >= max_ns_t`), cashes optional disjoint side
            //       suits, then crosses in `e != ti` to partner's unrestricted side cashers.
            if draws_all {
                let mut pc_f = [0u8; 4];
                let mut pmr_f = [13u8; 4];
                let mut has_e = false;
                for s in 0..4 {
                    if s != ti {
                        let (c1, m1) = suit_run_cached(1, s, p_rem[s], l_rem[s], 13);
                        pc_f[s] = c1;
                        pmr_f[s] = m1;
                        if c1 > 0 && l_rem[s] > 0 {
                            has_e = true;
                        }
                    }
                }
                let both_side_cap = rem.saturating_sub(l_rem[ti].max(p_rem[ti]));
                if has_e && both_side_cap > 0 {
                    let mut mr2 = [13u8; 4];
                    mr2[ti] = lmr_s[ti];
                    let mut used = 0u8;
                    // Cash an entry suit `e` first so `used >= 1` guarantees crossing succeeded.
                    let e0 = (0..4).find(|&e| e != ti && pc_f[e] > 0 && l_rem[e] > 0).unwrap();
                    used += pc_f[e0].min(both_side_cap);
                    mr2[e0] = pmr_f[e0];
                    for s in 0..4 {
                        if s != ti && s != e0 && pc_f[s] > 0 && used < both_side_cap {
                            used += pc_f[s].min(both_side_cap - used);
                            mr2[s] = pmr_f[s];
                        }
                    }
                    for s in 0..4 {
                        if s != ti && pc_f[s] == 0 && used < both_side_cap {
                            let (c0, m0) = suit_run_cached(0, s, l_rem[s], p_rem[s], 13);
                            if c0 > 0 {
                                used += c0.min(both_side_cap - used);
                                mr2[s] = m0;
                            }
                        }
                    }
                    let tot2 = lt + used;
                    if tot2 > best {
                        best = tot2;
                        best_mr = mr2;
                        if best >= cutoff {
                            return Some((best, best_mr));
                        }
                    }
                }
            }
        }

        // (b2) Leader crosses in trump (`l_rem[ti] > 0`) to partner who draws all N/S trumps
        //      (`pc_s[ti] >= max_ns_t`) and runs unrestricted side cashers.
        if pc_s[ti] >= max_ns_t && l_rem[ti] > 0 {
            let pt = pc_s[ti];
            let side_cap = rem.saturating_sub(l_rem[ti].max(pt));
            let mut mr = [13u8; 4];
            mr[ti] = pmr_s[ti];
            let mut side_tot = 0u8;
            for s in 0..4 {
                if s != ti && side_tot < side_cap {
                    let (c1, m1) = suit_run_cached(1, s, p_rem[s], l_rem[s], 13);
                    if c1 > 0 {
                        side_tot += c1.min(side_cap - side_tot);
                        mr[s] = m1;
                    }
                }
            }
            let tot = pt + side_tot;
            if tot > best {
                best = tot;
                best_mr = mr;
                if best >= cutoff {
                    return Some((best, best_mr));
                }
            }
        }

        // (b3) Unruffed 1-cross with N/S trumps still out: disjoint suits (`<= ns_safe[s]`), total
        //      side tricks `<= rem - max(l_rem[ti], p_rem[ti])` so neither defender can ever be
        //      forced to ruff or discard a kept winner.
        if let Some(e0) = (0..4).find(|&e| pc_s[e] > 0 && l_rem[e] > 0) {
            let pt = pc_s[ti];
            let pre_t = if pt == 0 { lc_s[ti] } else { 0 };
            let side_cap = rem.saturating_sub(l_rem[ti].max(p_rem[ti]));
            if e0 == ti || side_cap > 0 {
                let mut mr = [13u8; 4];
                if pt > 0 {
                    mr[ti] = pmr_s[ti];
                } else if pre_t > 0 {
                    mr[ti] = lmr_s[ti];
                }
                let mut used = 0u8;
                if e0 != ti {
                    used += pc_s[e0].min(side_cap);
                    mr[e0] = pmr_s[e0];
                }
                for s in 0..4 {
                    if s != ti && s != e0 && pc_s[s] > 0 && used < side_cap {
                        used += pc_s[s].min(side_cap - used);
                        mr[s] = pmr_s[s];
                    }
                }
                for s in 0..4 {
                    if s != ti && pc_s[s] == 0 && lc_s[s] > 0 && used < side_cap {
                        used += lc_s[s].min(side_cap - used);
                        mr[s] = lmr_s[s];
                    }
                }
                let tot = pre_t + pt + used;
                if tot > best {
                    best = tot;
                    best_mr = mr;
                    if best >= cutoff {
                        return Some((best, best_mr));
                    }
                }
            }
        }
    }

    (best > prev_best).then_some((best, best_mr))
}

/// Exact existential defense stop-and-cashout refutation when N/S is on lead (`trick_len == 0`,
/// `need_ew = rem - need_rem + 1 >= 2`), in both NT and trump contracts.
///
/// Returns `Some(min_rank)` when there exists a valid layout `(E, W)` and bank defender `H` holding
/// `B >= need_ew` un-squeezable top/length-established winners (with at least one partner entry
/// card in a bank suit) such that N/S can score at most `D < need_rem` tricks (including any trump
/// tricks or side-suit ruffs) before losing the lead, with exact anti-squeeze and unruffed-bank
/// invariants (`D + B + n_stop_H <= rem`, `D + 1 + n_stop_P <= rem`, and in trump contracts every
/// side bank suit satisfies `b[s] <= ns_safe[s] - (D + 1)` and partner keeps non-trumps throughout).
pub(crate) fn ew_stop_cashout_with_ranks(
    state: &State,
    ctx: &RootContext,
    need_rem: u8,
) -> Option<[u8; 4]> {
    if state.trick_len != 0
        || !state.lead.is_declarer_side()
        || state.valid_shapes.is_empty()
    {
        return None;
    }
    let rem = ctx.cards_per_hand.saturating_sub(state.tricks_played);
    if rem < 3 || need_rem == 0 || need_rem >= rem {
        return None;
    }
    let need_ew = rem - need_rem + 1;
    let ti_opt = ctx.trump.map(Suit::index);
    let ns_trumps_total: u8 = ti_opt.map_or(0, |ti| {
        (state.ns_cards[0][ti].count_ones() + state.ns_cards[1][ti].count_ones()) as u8
    });
    let ns_safe = if ns_trumps_total > 0 {
        compute_ew_safe_rounds(state, ctx)
    } else {
        [13; 4]
    };

    // Fast O(1) bank ceiling (invariant across conditional branches): skip `split_cond_branches`
    // and the 336-byte prefix tables whenever unruffed opponent master suits cannot reach `need_ew`.
    let mut bank_upper = 0u8;
    for s in 0..4 {
        let lim = if Some(s) == ti_opt { 13 } else { ns_safe[s] };
        if lim > 0 {
            let opp_s = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
            if opp_s > (state.ns_cards[0][s] | state.ns_cards[1][s]) {
                bank_upper = bank_upper.saturating_add((opp_s.count_ones() as u8).min(lim));
            }
        }
    }
    if bank_upper < need_ew {
        return None;
    }
    if state.has_cond() {
        let (b1, b2) = state.split_cond_branches(ctx);
        return ew_stop_cashout_with_ranks(&b1, ctx, need_rem)
            .or_else(|| ew_stop_cashout_with_ranks(&b2, ctx, need_rem));
    }

    // Precompute per-suit top opponent master runs for East (0) and West (1) and stopper info.
    // `pos_stop_side[s]`: `0` = East guards `Kx` behind North's lone `A`, `1` = West guards `Kx`
    // behind South's lone `A`, `2` = none (`ca == 1` positional single-honor stop: unfinessable
    // because the defender sitting directly after the lone `A` plays `K` on any non-`A` lead and
    // ducks `x` under `A`).
    let mut pref = [[[0u16; 14]; 4]; 2];
    let mut pref_lr = [[[13u8; 14]; 4]; 2];
    let mut tlen = [[0u8; 4]; 2];
    let mut max_ns = [0u8; 4];
    let mut stop_rank = [13u8; 4];
    let mut stop_mask = [0u16; 4];
    let mut ns_above_stop = [0u8; 4];
    let mut pos_stop_bit = [0u16; 4];
    let mut pos_stop_rank = [13u8; 4];
    let mut pos_stop_side = [2u8; 4];
    let mut bank_ceil = [0u8; 2];
    let mut min_d_side = 0u8;
    let mut forced_nonbank_side = false;

    for s in 0..4 {
        let is_trump = Some(s) == ti_opt;
        let opp_s = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
        let ns_s = state.ns_cards[0][s] | state.ns_cards[1][s];
        let mn = (state.ns_cards[0][s].count_ones() as u8)
            .max(state.ns_cards[1][s].count_ones() as u8);
        max_ns[s] = mn;
        if opp_s == 0 {
            if !is_trump {
                min_d_side = min_d_side.saturating_add(mn);
                if mn > 0 {
                    forced_nonbank_side = true;
                }
            }
            continue;
        }
        let r_hi = top_rank(opp_s);
        if opp_s <= ns_s {
            if !is_trump && mn > 0 {
                forced_nonbank_side = true;
            }
            // When `ns_trumps_total == 0`, N/S cannot ruff out a side stopper, so to cap N/S at
            // `ca` tricks without a finesse either:
            //   (1) one defender holds `ca + 1` splitters above all N/S cards below `r_hi`
            //       (e.g. `KQ` under `A`, `QJT` under `AK`), or
            //   (2) `ca == 1` and the defender directly after N/S's lone `A` (East behind North,
            //       West behind South) holds guarded `Kx` (`rem >= 2`).
            if ns_trumps_total == 0 {
                let ca = (ns_s >> (r_hi + 1)).count_ones() as u8;
                if ca < mn {
                    let mut can_stop = false;
                    if ca == 1 {
                        pos_stop_bit[s] = 1u16 << r_hi;
                        pos_stop_rank[s] = r_hi;
                        pos_stop_side[s] = if (state.ns_cards[0][s] >> (r_hi + 1)) != 0 {
                            0 // East sits directly after North's lone top card
                        } else {
                            1 // West sits directly after South's lone top card
                        };
                        can_stop = true;
                    }
                    let ns_below = ns_s & ((1u16 << r_hi) - 1);
                    let split_pool = if ns_below == 0 {
                        opp_s
                    } else {
                        opp_s & !((1u16 << (top_rank(ns_below) + 1)) - 1)
                    };
                    if (split_pool.count_ones() as u8) > ca {
                        let mut pm = split_pool;
                        let mut sm = 0u16;
                        let mut lr = r_hi;
                        for _ in 0..=ca {
                            lr = top_rank(pm);
                            let b = 1u16 << lr;
                            pm ^= b;
                            sm |= b;
                        }
                        stop_rank[s] = lr;
                        stop_mask[s] = sm;
                        can_stop = true;
                    }
                    if can_stop {
                        ns_above_stop[s] = ca;
                        min_d_side = min_d_side.saturating_add(ca);
                        continue;
                    }
                }
            }
            if !is_trump {
                min_d_side = min_d_side.saturating_add(mn);
            }
            continue;
        }
        // `opp_s > ns_s`: when `ns_trumps_total == 0`, lone `r_hi` stops suit `s` (`ca = 0`).
        if ns_trumps_total == 0 {
            stop_rank[s] = r_hi;
            stop_mask[s] = 1u16 << r_hi;
        }
        let above = if ns_s == 0 {
            opp_s
        } else {
            opp_s & !((1u16 << (top_rank(ns_s) + 1)) - 1)
        };
        let opp_cnt = opp_s.count_ones() as u8;
        for side in 0..2 {
            let opp_pin = if side == 0 { state.pinned_w[s] } else { state.pinned_e[s] };
            let mut m = above;
            let mut k = 0usize;
            let mut acc = 0u16;
            while m != 0 {
                let r = top_rank(m);
                let bit = 1u16 << r;
                m ^= bit;
                if (opp_pin & bit) != 0 {
                    break;
                }
                k += 1;
                acc |= bit;
                pref[side][s][k] = acc;
                pref_lr[side][s][k] = r;
            }
            tlen[side][s] = k as u8;
            let lim = if is_trump { 13 } else { ns_safe[s] };
            let cap = if k as u8 >= mn.max(1) { opp_cnt } else { k as u8 };
            bank_ceil[side] = bank_ceil[side].saturating_add(cap.min(lim));
        }
        if !is_trump && mn > 0 && (ns_safe[s] == 0 || (tlen[0][s] == 0 && tlen[1][s] == 0)) {
            forced_nonbank_side = true;
            if ns_trumps_total > 0 {
                min_d_side = min_d_side.saturating_add(mn);
            }
        }
    }
    if ns_trumps_total > 0 {
        let ti = ti_opt.unwrap();
        if forced_nonbank_side || (tlen[0][ti] == 0 && tlen[1][ti] == 0) {
            min_d_side = min_d_side.saturating_add(ns_trumps_total);
        }
    }
    if min_d_side >= need_rem || (bank_ceil[0] < need_ew && bank_ceil[1] < need_ew) {
        return None;
    }

    let fix_e = [
        state.played_e[0] + state.pinned_e[0].count_ones() as u8,
        state.played_e[1] + state.pinned_e[1].count_ones() as u8,
        state.played_e[2] + state.pinned_e[2].count_ones() as u8,
        state.played_e[3] + state.pinned_e[3].count_ones() as u8,
    ];
    let fix_w = [
        state.played_w[0] + state.pinned_w[0].count_ones() as u8,
        state.played_w[1] + state.pinned_w[1].count_ones() as u8,
        state.played_w[2] + state.pinned_w[2].count_ones() as u8,
        state.played_w[3] + state.pinned_w[3].count_ones() as u8,
    ];
    let fl = state.floating;

    for idx in state.valid_shapes.iter_ones() {
        let sh = ctx.shapes[idx];
        let mut ok_sh = true;
        let mut er = [0u8; 4];
        let mut wr = [0u8; 4];
        for s in 0..4 {
            let wo = ctx.opp_counts[s] - sh[s];
            if sh[s] < fix_e[s] || wo < fix_w[s] {
                ok_sh = false;
                break;
            }
            er[s] = sh[s] - state.played_e[s];
            wr[s] = wo - state.played_w[s];
        }
        if !ok_sh {
            continue;
        }

        for side in 0..2 {
            if bank_ceil[side] < need_ew {
                continue;
            }
            let (h_rem, p_rem, pin_h, pin_p) = if side == 0 {
                (&er, &wr, &state.pinned_e, &state.pinned_w)
            } else {
                (&wr, &er, &state.pinned_w, &state.pinned_e)
            };
            // Compute available bank tricks in each suit for `H` (ordering suits with `p_rem > 0`
            // and `max_ns > 0` first so we secure `s_cross` and block NS suits simultaneously).
            let mut avail = [(0u8, 13u8, 0u8); 4]; // (max_b, full_mr, top_b)
            let mut avail_sum = 0u8;
            for s in 0..4 {
                let tl = tlen[side][s];
                let hr = h_rem[s];
                let lim = hr.min(ns_safe[s]);
                if tl == 0 || lim == 0 {
                    continue;
                }
                let mut c_top = 0u8;
                for k in (1..=tl.min(lim)).rev() {
                    if ((pin_h[s] | (pref[side][s][k as usize] & fl[s])).count_ones() as u8) <= hr {
                        c_top = k;
                        break;
                    }
                }
                if c_top == 0 {
                    continue;
                }
                let (mut bc, mut bmr) = (c_top, pref_lr[side][s][c_top as usize]);
                let mn_eff = max_ns[s].max(1);
                if tl >= mn_eff && lim > bc {
                    let req = pref[side][s][mn_eff as usize];
                    if ((pin_h[s] | (req & fl[s])).count_ones() as u8) <= hr {
                        let lc = if p_rem[s] <= mn_eff {
                            lim
                        } else if pin_p[s] == 0 {
                            hr.saturating_sub((pin_h[s] & !req).count_ones() as u8).min(lim)
                        } else {
                            0
                        };
                        if lc > bc {
                            bc = lc;
                            bmr = pref_lr[side][s][mn_eff as usize];
                        }
                    }
                }
                avail[s] = (bc, bmr, c_top);
                avail_sum = avail_sum.saturating_add(bc);
            }
            if avail_sum < need_ew {
                continue;
            }
            let mut used_s = [false; 4];
            let mut b = [0u8; 4];
            let mut mr = [13u8; 4];
            let mut b_sum = 0u8;
            let mut has_cross = false;
            for _ in 0..4 {
                if b_sum >= need_ew {
                    break;
                }
                let mut pick = 4usize;
                let mut pick_key = (0u8, 0u8, 0u8, 0u8);
                for s in 0..4 {
                    if used_s[s] || avail[s].0 == 0 {
                        continue;
                    }
                    let key = (
                        u8::from(!has_cross && p_rem[s] > 0),
                        u8::from(Some(s) == ti_opt),
                        max_ns[s],
                        avail[s].0,
                    );
                    if pick == 4 || key > pick_key {
                        pick = s;
                        pick_key = key;
                    }
                }
                if pick == 4 {
                    break;
                }
                used_s[pick] = true;
                let s = pick;
                let (bc, bmr, c_top) = avail[s];
                let take = bc.min(need_ew - b_sum);
                b[s] = take;
                b_sum += take;
                if p_rem[s] > 0 {
                    has_cross = true;
                }
                mr[s] = if max_ns[s] == 0 && pin_p[s] == 0 && (pin_h[s] == 0 || fl[s] == 0) {
                    13
                } else if take <= c_top {
                    pref_lr[side][s][take as usize]
                } else {
                    bmr
                };
            }
            if b_sum < need_ew || !has_cross {
                continue;
            }

            let mut d_sum = 0u8;
            let mut n_stop_h = 0u8;
            let mut n_stop_p = 0u8;
            for s in 0..4 {
                if Some(s) == ti_opt || b[s] > 0 || max_ns[s] == 0 {
                    continue;
                }
                let sm = stop_mask[s];
                let pb = pos_stop_bit[s];
                let p_side = 1 - side as u8;
                let ca = ns_above_stop[s];
                if ns_trumps_total == 0 && (sm != 0 || pb != 0) && ca < max_ns[s] {
                    // Check partner stop first (preferring 1-card positional `Kx` for higher `mr`),
                    // then bank defender `H` stop.
                    let p_pos = pb != 0
                        && pos_stop_side[s] == p_side
                        && (pin_h[s] & pb) == 0
                        && p_rem[s] >= 2;
                    let p_spl = sm != 0
                        && (pin_h[s] & sm) == 0
                        && p_rem[s] > ca
                        && ((pin_p[s] | (sm & fl[s])).count_ones() as u8) <= p_rem[s];
                    if p_pos || p_spl {
                        d_sum = d_sum.saturating_add(ca);
                        n_stop_p += 1;
                        let r_w = if p_pos { pos_stop_rank[s] } else { stop_rank[s] };
                        mr[s] = mr[s].min(r_w);
                        continue;
                    }
                    let h_pos = pb != 0
                        && pos_stop_side[s] == side as u8
                        && (pin_p[s] & pb) == 0
                        && h_rem[s] >= 2;
                    let h_spl = sm != 0
                        && (pin_p[s] & sm) == 0
                        && h_rem[s] > ca
                        && ((pin_h[s] | (sm & fl[s])).count_ones() as u8) <= h_rem[s];
                    if h_pos || h_spl {
                        d_sum = d_sum.saturating_add(ca);
                        n_stop_h += 1;
                        let r_w = if h_pos { pos_stop_rank[s] } else { stop_rank[s] };
                        mr[s] = mr[s].min(r_w);
                        continue;
                    }
                }
                d_sum = d_sum.saturating_add(max_ns[s]);
            }
            if let Some(ti) = ti_opt {
                if ns_trumps_total > 0 {
                    let has_nonbank_side =
                        (0..4).any(|s| s != ti && b[s] == 0 && max_ns[s] > 0);
                    if b[ti] == 0 || has_nonbank_side {
                        d_sum = d_sum.saturating_add(ns_trumps_total);
                    }
                }
                if d_sum >= need_rem {
                    continue;
                }
                let b_side = b_sum - b[ti];
                if b_side > 0 {
                    let p_t_after = p_rem[ti].saturating_sub(b[ti]);
                    if p_t_after > 0
                        && d_sum
                            .saturating_add(1)
                            .saturating_add(b_side)
                            .saturating_add(p_t_after)
                            > rem
                    {
                        continue;
                    }
                    if ns_trumps_total > 0 {
                        let disc_after_stop = d_sum.saturating_add(1);
                        let mut ruff_safe = true;
                        for s in 0..4 {
                            if s != ti
                                && b[s] > 0
                                && b[s] > ns_safe[s].saturating_sub(disc_after_stop)
                            {
                                ruff_safe = false;
                                break;
                            }
                        }
                        if !ruff_safe {
                            continue;
                        }
                    }
                }
            }
            if d_sum < need_rem
                && d_sum.saturating_add(b_sum).saturating_add(n_stop_h) <= rem
                && d_sum.saturating_add(1).saturating_add(n_stop_p) <= rem
            {
                return Some(mr);
            }
        }
    }
    None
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

    // Single-shape O(1) fast path: 4 byte range checks instead of nine 320-bit mask intersections.
    if let Some(si) = state.valid_shapes.single_index() {
        let sh = ctx.shapes[si];
        for s in 0..4 {
            let fe = fixed_e[s];
            if sh[s] < fe || ctx.opp_counts[s] - sh[s] < fixed_w[s] {
                return false;
            }
        }
        let Some(ti) = ctx.trump.map(|t| t.index()) else {
            return true;
        };
        let side_sum: u8 = (0..4).filter(|&s| s != ti).map(|s| k_suit[s]).sum();
        if side_sum == 0 {
            return true;
        }
        let bonus = u8::from(k_suit[ti] == 0);
        let Some(max_p_t) = rem.saturating_add(bonus).checked_sub(side_sum) else {
            return false;
        };
        let p_t = if leader_is_e {
            ctx.opp_counts[ti] - sh[ti] - state.played_w[ti]
        } else {
            sh[ti] - state.played_e[ti]
        };
        return p_t <= max_p_t;
    }

    // Fast O(1) ShapeSet intersection across all four suit capacity bounds.
    let mut compat = state.valid_shapes;
    for s in 0..4 {
        let fe = fixed_e[s];
        let Some(max_e) = ctx.opp_counts[s].checked_sub(fixed_w[s]) else {
            return false;
        };
        if fe > max_e || fe > 13 {
            return false;
        }
        compat = compat
            .and(ctx.mask_ge[s][fe as usize])
            .and(ctx.mask_le[s][max_e as usize]);
        if compat.is_empty() {
            return false;
        }
    }
    let Some(ti) = ctx.trump.map(|t| t.index()) else {
        return true;
    };
    let side_sum: u8 = (0..4).filter(|&s| s != ti).map(|s| k_suit[s]).sum();
    if side_sum == 0 {
        return true;
    }
    let bonus = u8::from(k_suit[ti] == 0);
    let Some(max_p_t) = rem.saturating_add(bonus).checked_sub(side_sum) else {
        return false;
    };
    if leader_is_e {
        let min_e_t = ctx.opp_counts[ti]
            .saturating_sub(state.played_w[ti])
            .saturating_sub(max_p_t);
        min_e_t <= 13 && !compat.is_disjoint(&ctx.mask_ge[ti][min_e_t as usize])
    } else {
        let max_e_t = state.played_e[ti].saturating_add(max_p_t).min(13);
        !compat.is_disjoint(&ctx.mask_le[ti][max_e_t as usize])
    }
}

/// Computes single-ruff and alternating cross-ruff quick tricks for E/W in a trump contract.
fn ew_ruff_cross_ruff_quick_tricks(
    state: &State,
    ctx: &RootContext,
    ns_safe: &[u8; 4],
    cutoff: u8,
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
                if best >= cutoff {
                    return best;
                }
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
                    if best >= cutoff {
                        return best;
                    }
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

    #[test]
    fn stop_cashout_unblock_and_round_trip_soundness() {
        // 1. Same-suit unblock + 2-cross round-trip: S unblocks ♣A, crosses ♣2->♣K, cashes ♣Q,
        //    then crosses ♥2->♥A and cashes ♥K (5/6 tricks: 3♣ + 2♥).
        let p_rt = make_problem(
            "3.2.2.KQ9",
            "2.AK.3.A2",
            "AKQ.QJT.AKQ.765",
            None,
            Player::South,
        );
        let (ctx_rt, mut r_rt) = RootContext::build(&p_rt).unwrap();
        // Restrict clubs to 2-1 (`eC in {1, 2}`) so ♣A+♣K drops all opponent clubs.
        r_rt.valid_shapes = r_rt
            .valid_shapes
            .and(ctx_rt.mask_ge[3][1])
            .and(ctx_rt.mask_le[3][2]);
        assert_eq!(quick_tricks_ns(&r_rt, &ctx_rt), 5);

        // 2. Defender-on-lead NT stop-cashout: EW can run at most 2 diamonds (`eD=2, wD=2`),
        //    while ♠A, ♥AK, and ♣A stop every other suit for 4/6 tricks (not 5/6).
        let p_sc = make_problem(
            "A.AK.32.2",
            "2.43.54.A",
            "KQJ9.QJ.AKQJ.KQ",
            None,
            Player::East,
        );
        let (ctx_sc, r_sc) = RootContext::build(&p_sc).unwrap();
        let mut d22 = r_sc;
        d22.valid_shapes = d22.valid_shapes.and(ctx_sc.mask_eq[2][2]);
        assert!(ns_stop_cashout_with_ranks(&d22, &ctx_sc, 4).is_some());
        assert!(ns_stop_cashout_with_ranks(&d22, &ctx_sc, 5).is_none());
        // On 3-1 diamonds (`eD=3`), EW cashes 3 diamonds, so need=4 must NOT be claimed.
        let mut d31 = r_sc;
        d31.valid_shapes = d31.valid_shapes.and(ctx_sc.mask_eq[2][3]);
        assert!(ns_stop_cashout_with_ranks(&d31, &ctx_sc, 4).is_none());
        // 2-branch conditional union `[d22, d31]` must require BOTH branches (rejects need=4,
        // accepts need=3).
        let u_sc = State::with_two_branch_union(&d22, &d31, &ctx_sc).unwrap();
        assert!(ns_stop_cashout_with_ranks(&u_sc, &ctx_sc, 4).is_none());
        assert!(ns_stop_cashout_with_ranks(&u_sc, &ctx_sc, 3).is_some());

        // 3. 1-round NT solid stopper (`KQ` below lone `A` caps `ew_run[♠] = 1` even when a
        //    defender holds all 4 spades, certifying `3/5` cashers via ♥AKQ) + trump-drawn ruff.
        let p_kq = make_problem(
            "KQ.AKQ..",
            "43.432..",
            "AJT9.JT9876..",
            None,
            Player::West,
        );
        let (ctx_kq, r_kq) = RootContext::build(&p_kq).unwrap();
        assert!(ns_stop_cashout_with_ranks(&r_kq, &ctx_kq, 3).is_some());
        assert!(ns_stop_cashout_with_ranks(&r_kq, &ctx_kq, 4).is_none());

        let p_tr = make_problem(
            "32..AK.",
            ".32.32.",
            ".AKQJ.QJ98.",
            Some(Suit::Spades),
            Player::East,
        );
        let (ctx_tr, r_tr) = RootContext::build(&p_tr).unwrap();
        assert!(ns_stop_cashout_with_ranks(&r_tr, &ctx_tr, 4).is_some());

        // 4. Exhausted opponent suit (`max_opp_len == 0` after 1-1 split plays round 1) + 2-cross
        //    stop-cashout round-trip (`N -> S -> N`): N holds `♠AK53`, S `♠42`, opp `♠QJ` (1-1);
        //    after `♠A` clears `♠QJ` (1-1) via `played_e/w`, remaining `♠53` are proven cashers,
        //    and round-trip stop-cashout counts `N(stop ♥A) -> S(♣K, ♣Q) -> N(♠A, ♠K)`.
        let p_ex = make_problem(
            "AK53.3..",
            "42.AK2..",
            "QJ.987654.QJ.",
            None,
            Player::North,
        );
        let (ctx_ex, r_ex) = RootContext::build(&p_ex).unwrap();
        let mut s11 = r_ex;
        s11.valid_shapes = s11.valid_shapes.and(ctx_ex.mask_eq[0][1]);
        assert_eq!(quick_tricks_ns(&s11, &ctx_ex), 5);

        let p_rt2 = make_problem(
            "AK3.A.3.",
            "2.2.AK2.",
            "QJ9.KQJ.QJ98.",
            None,
            Player::East,
        );
        let (ctx_rt2, r_rt2) = RootContext::build(&p_rt2).unwrap();
        assert!(ns_stop_cashout_with_ranks(&r_rt2, &ctx_rt2, 5).is_some());
    }

    #[test]
    fn trump_draw_stop_cashout_and_ew_length_cross_soundness() {
        // 1. Trump-drawing stop-cashout (`opp[♠] != 0`): N holds `♠AK5` (`top_t = 2 >= m_t = 1`
        //    on 1-1 spades) + `♥A` + `♦A`, S holds `♠2` + `♥32` + `♦32`, opp 1-1 in ♠, 2-2 in ♥/♦.
        //    On 1-1 spades: NS stops any lead, pulls all trumps, and takes all 5 tricks.
        //    On 2-0 spades (`eS=2`, `m_t=2`): still `top_t = 2 >= 2`, takes all 5 tricks.
        //    If opp is 4-0 in ♥ (`eH=4, wH=0`, `min_opp[♥]=0`), W ruffs ♥A, so need=5 is rejected!
        let p_td = make_problem(
            "AK5.A.A.",
            "2.32.32.",
            "QJ.KQJ9.KQJ9.",
            Some(Suit::Spades),
            Player::East,
        );
        let (ctx_td, r_td) = RootContext::build(&p_td).unwrap();
        let mut even = r_td;
        even.valid_shapes = even
            .valid_shapes
            .and(ctx_td.mask_eq[1][2])
            .and(ctx_td.mask_eq[2][2]);
        assert!(ns_stop_cashout_with_ranks(&even, &ctx_td, 5).is_some());
        let mut ruffable = r_td;
        ruffable.valid_shapes = ruffable.valid_shapes.and(ctx_td.mask_eq[1][4]);
        assert!(ns_stop_cashout_with_ranks(&ruffable, &ctx_td, 5).is_none());

        // Partner-stops-and-crosses: S stops `♦A`, must NOT cross in `♥` when `opp[♥] == 0`
        // (defenders ruff), and DOES cross in trump `♠2 -> N:♠A` when S holds a trump.
        let p_px = make_problem(
            "A.Q..J",
            ".8..A8",
            "JT...KQT9",
            Some(Suit::Spades),
            Player::West,
        );
        let (ctx_px, r_px) = RootContext::build(&p_px).unwrap();
        let mut px11 = r_px;
        px11.valid_shapes = px11.valid_shapes.and(ctx_px.mask_eq[0][1]);
        assert!(ns_stop_cashout_with_ranks(&px11, &ctx_px, 3).is_none());

        // 2. EW length establishment + leader->partner 1-cross in NT:
        //    W on lead with `♠2` (eS=4, wS=1) crosses to E's `♠AK87` (exhausting N/S `♠Q3`/`♠64`
        //    in 2 rounds and cashing 2 established spot spades = 4 tricks), plus W's `♥A` = 5/5!
        let mut p_ew = make_problem(
            "Q3.32.2.",
            "64.54.3.",
            "AK872.AK9.AK.",
            None,
            Player::West,
        );
        p_ew.pinned_east[0] = parse_hand("AK...").unwrap()[0];
        p_ew.pinned_west[1] = parse_hand(".A..").unwrap()[1];
        let (ctx_ew, r_ew) = RootContext::build(&p_ew).unwrap();
        let mut s41 = r_ew;
        s41.valid_shapes = s41
            .valid_shapes
            .and(ctx_ew.mask_eq[0][4])
            .and(ctx_ew.mask_eq[1][1]);
        let (eqt, emr) = quick_tricks_ew_with_ranks(&s41, &ctx_ew);
        assert_eq!(eqt, 5);
        // Spot spades below `♠K` (rank 11) must stay unconstrained (`emr[0] == 11`).
        assert_eq!(emr[0], 11);
    }

    #[test]
    fn test_ew_unblock_2cross_trump_and_stop_cashout() {
        // 1. Shared-suit unblock in NT: W on lead with `♠A2`, E with `♠KQJ5` -> 4 spade tricks.
        let mut p_ub = make_problem("874.A2..", "963.K3..", "AKQJ52.8765..", None, Player::West);
        p_ub.pinned_west = parse_hand("A2.865..").unwrap();
        p_ub.pinned_east = parse_hand("KQJ5.7..").unwrap();
        p_ub.allowed_east_shapes = Some(vec![[4, 1, 0, 0]]);
        let (ctx_ub, s_ub) = RootContext::build(&p_ub).unwrap();
        let (qt_ub, mr_ub) = quick_tricks_ew_with_ranks(&s_ub, &ctx_ub);
        assert_eq!(qt_ub, 4);
        assert_eq!(mr_ub[0], 9); // ♠J

        // 2. 2-cross round-trip in NT: W (`♠2 ♥AK2 ♦-`) -> `♠` to E (`♠A ♥- ♦2 ♣AK`) -> `♥` back to W = 5/5.
        let mut p_2c = make_problem("54.54.3.", "63.63.4.", "A2.AK2.876.AK", None, Player::West);
        p_2c.pinned_west = parse_hand("2.AK2.6.").unwrap();
        p_2c.pinned_east = parse_hand("A..87.AK").unwrap();
        p_2c.allowed_east_shapes = Some(vec![[1, 0, 2, 2]]);
        let (ctx_2c, s_2c) = RootContext::build(&p_2c).unwrap();
        assert_eq!(quick_tricks_ew(&s_2c, &ctx_2c), 5);

        // 3. Trump draw-and-cross: W leads `♠2` to E's `♠AK` (drawing N/S's lone `♠Q`), then E runs
        //    `♥AK4` past N's void in `♥` = 5/5!
        let mut p_td = make_problem("Q..6543.", "3.65.87.", "AK2.AK42.AK2.", Some(Suit::Spades), Player::West);
        p_td.pinned_west = parse_hand("2.2.AK2.").unwrap();
        p_td.pinned_east = parse_hand("AK.AK4..").unwrap();
        p_td.allowed_east_shapes = Some(vec![[2, 3, 0, 0]]);
        let (ctx_td, s_td) = RootContext::build(&p_td).unwrap();
        assert_eq!(quick_tricks_ew(&s_td, &ctx_td), 5);

        // 4. `ew_stop_cashout_with_ranks`: positional `♥Kx` in East behind North's `♥AQ` stops ♥ at
        //    1 trick (while East banks `♦AKQ` entered from West's `♦2`), refuting `need_rem = 3`;
        //    swapping `♥Kx` to West (finessable!) must return `None`.
        let mut p_pos = make_problem(".AQJ.654.", ".542.873.", ".K3.AKQJT2.5432", None, Player::South);
        p_pos.pinned_east = parse_hand(".K3.AKQJ.").unwrap();
        p_pos.pinned_west = parse_hand("..T2.5432").unwrap();
        p_pos.allowed_east_shapes = Some(vec![[0, 2, 4, 0]]);
        let (ctx_pos, s_pos) = RootContext::build(&p_pos).unwrap();
        assert!(ew_stop_cashout_with_ranks(&s_pos, &ctx_pos, 3).is_some());
        assert!(ew_stop_cashout_with_ranks(&s_pos, &ctx_pos, 2).is_none());

        let mut p_fin = make_problem(".AQJ.654.", ".542.873.", ".K3.AKQJT2.5432", None, Player::South);
        p_fin.pinned_east = parse_hand("..AKQJ.32").unwrap();
        p_fin.pinned_west = parse_hand(".K3.T2.54").unwrap();
        p_fin.allowed_east_shapes = Some(vec![[0, 0, 4, 2]]);
        let (ctx_fin, s_fin) = RootContext::build(&p_fin).unwrap();
        assert!(ew_stop_cashout_with_ranks(&s_fin, &ctx_fin, 3).is_none());

        // 5. Trump stopper-ruff-out regression: South on lead in 10-card `♠` contract holds
        //    `♥AQJT9 ♣A` and dummy holds `♠2` (void in `♥`), so South cashes `♥A`, ruffs out West's
        //    `♥K2` with `♠2`, returns to `♣A`, and runs `♥QJT` for 6 tricks despite East's `♠AKQJ ♦A`
        //    bank — `ew_stop_cashout_with_ranks(..., 6)` MUST return `None`.
        let mut p_ro = make_problem(
            "2..QJT98.5432",
            ".AQJT9.6543.A",
            "AKQJ98.K76542.AK.KQT987",
            Some(Suit::Spades),
            Player::South,
        );
        p_ro.pinned_east = parse_hand("AKQJ.7654.A.7").unwrap();
        p_ro.pinned_west = parse_hand("98.K2.K.KQT98").unwrap();
        p_ro.allowed_east_shapes = Some(vec![[4, 4, 1, 1]]);
        let (ctx_ro, s_ro) = RootContext::build(&p_ro).unwrap();
        assert!(ew_stop_cashout_with_ranks(&s_ro, &ctx_ro, 6).is_none());
        // Exact trump bank refutation (`b[♠]=3, b[♦]=1`, `d_sum = 1(♥)+1(♣)+1(♠) = 3 < 4`,
        // `b_side = 1 <= ns_safe[♦](5) - 4 = 1`, `p_t_after = 1`):
        let mut p_tb = make_problem(
            "2.A.65432.",
            ".K.JT987.2",
            "AKQ5.876.AK.AQJ98",
            Some(Suit::Spades),
            Player::South,
        );
        p_tb.pinned_east = parse_hand("AKQ.7.A.AJ").unwrap();
        p_tb.pinned_west = parse_hand("5.86.K.Q98").unwrap();
        p_tb.allowed_east_shapes = Some(vec![[3, 1, 1, 2]]);
        let (ctx_tb, s_tb) = RootContext::build(&p_tb).unwrap();
        assert!(ew_stop_cashout_with_ranks(&s_tb, &ctx_tb, 4).is_some());
    }

    #[test]
    fn fast_path_equivalence_single_index_rel_key_and_qt_makes() {
        use crate::types::ShapeSet;

        // 1. `ShapeSet::single_index` exactness across 0, 1, and 2 set bits in all 5 words.
        assert_eq!(ShapeSet::EMPTY.single_index(), None);
        for i in 0..320 {
            let mut one = ShapeSet::EMPTY;
            one.set(i);
            assert_eq!(one.single_index(), Some(i));
            for j in [0usize, 63, 64, 129, 255, 319] {
                if j != i {
                    let mut two = one;
                    two.set(j);
                    assert_eq!(two.single_index(), None);
                }
            }
        }

        // 2. `public_strategy_key` disjoint-range O(1) closed forms match the bit-scan reference.
        let ref_rel = |ns_s: u16, opp_s: u16| -> u64 {
            if opp_s == 0 {
                return 0;
            }
            let mut m = ns_s | opp_s;
            let mut bits = 0u64;
            let mut pos = 0u32;
            while m != 0 {
                let low = m & m.wrapping_neg();
                m ^= low;
                bits |= u64::from((opp_s & low) != 0) << pos;
                pos += 1;
            }
            bits | (1u64 << pos)
        };
        let fast_rel = |ns_s: u16, opp_s: u16| -> u64 {
            if opp_s == 0 {
                0
            } else if ns_s == 0 {
                (2u64 << opp_s.count_ones()) - 1
            } else if opp_s < (ns_s & ns_s.wrapping_neg()) {
                let ko = opp_s.count_ones();
                let kn = ns_s.count_ones();
                ((1u64 << ko) - 1) | (1u64 << (ko + kn))
            } else if ns_s < (opp_s & opp_s.wrapping_neg()) {
                let ko = opp_s.count_ones();
                let kn = ns_s.count_ones();
                ((2u64 << ko) - 1) << kn
            } else {
                ref_rel(ns_s, opp_s)
            }
        };
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for _ in 0..20_000 {
            let a = (next_u64() as u16) & 0x1FFF;
            let b = ((next_u64() as u16) & 0x1FFF) & !a;
            let split = (next_u64() % 13) as u32;
            let lo_m = (1u16 << split) - 1;
            assert_eq!(fast_rel(a, b), ref_rel(a, b));
            assert_eq!(fast_rel(a & !lo_m, b & lo_m), ref_rel(a & !lo_m, b & lo_m));
            assert_eq!(fast_rel(a & lo_m, b & !lo_m), ref_rel(a & lo_m, b & !lo_m));
        }

        // 3. `quick_tricks_{ns,ew}_makes` exact equivalence against `quick_tricks_{ns,ew}_with_cutoff`
        //    (including suit trump-draw + side-casher states and 2-branch conditional states).
        let trumps = [None, Some(Suit::Spades), Some(Suit::Hearts)];
        let leaders = [Player::North, Player::South, Player::East, Player::West];
        for case in 0..600usize {
            let k = (3 + (case % 5)) as usize;
            let mut deck = [0u8; 52];
            for (i, d) in deck.iter_mut().enumerate() {
                *d = i as u8;
            }
            for i in (1..52).rev() {
                let j = (next_u64() as usize) % (i + 1);
                deck.swap(i, j);
            }
            let mut hands = [[0u16; 4]; 4];
            for h in 0..4 {
                for c in 0..k {
                    let cd = deck[h * k + c];
                    hands[h][(cd / 13) as usize] |= 1u16 << (cd % 13);
                }
            }
            let mut opp = [0u16; 4];
            let mut pe = [0u16; 4];
            let mut pw = [0u16; 4];
            for s in 0..4 {
                opp[s] = hands[2][s] | hands[3][s];
                if (next_u64() & 3) == 0 && hands[2][s] != 0 {
                    pe[s] = 1u16 << top_rank(hands[2][s]);
                }
                if (next_u64() & 3) == 0 && hands[3][s] != 0 {
                    pw[s] = 1u16 << top_rank(hands[3][s]);
                }
            }
            let prob = crate::DealProblem {
                north: hands[0],
                south: hands[1],
                opp_cards: opp,
                trump: trumps[case % trumps.len()],
                lead: leaders[case % leaders.len()],
                pinned_east: pe,
                pinned_west: pw,
                allowed_east_shapes: if case % 3 == 0 {
                    Some(vec![[
                        hands[2][0].count_ones() as u8,
                        hands[2][1].count_ones() as u8,
                        hands[2][2].count_ones() as u8,
                        hands[2][3].count_ones() as u8,
                    ]])
                } else {
                    None
                },
            };
            let (ctx, st) = RootContext::build(&prob).unwrap();
            for need in 0..=(k as u8 + 1) {
                if st.lead.is_declarer_side() {
                    let got = quick_tricks_ns_makes(&st, &ctx, need);
                    let exp = if need == 0 {
                        true
                    } else if need > k as u8 {
                        false
                    } else {
                        quick_tricks_ns_with_cutoff(&st, &ctx, need).0 >= need
                    };
                    assert_eq!(got.is_some(), exp, "ns case={case} need={need}");
                } else {
                    let got = quick_tricks_ew_makes(&st, &ctx, need);
                    let exp = if need == 0 {
                        true
                    } else if need > k as u8 {
                        false
                    } else {
                        quick_tricks_ew_with_cutoff(&st, &ctx, need).0 >= need
                    };
                    assert_eq!(got.is_some(), exp, "ew case={case} need={need}");
                }
            }
        }
    }
}
