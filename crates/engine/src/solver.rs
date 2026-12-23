#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::dd::{DdSolver, DdState};
use crate::hash::{FastHashMap, FastHashSet};
use crate::union_solver::{UnionCache, UnionMemoKey};
use crate::quick_tricks;
use crate::state::{MoveBuf, RootContext, State};
use crate::tt::{
    compute_bucket_hash, encode_rel_owners_with_cond, hash_cond_state, min_rank_to_rel_k,
    rel_k_to_min_rank, TTEntry, TranspositionTable,
};
use crate::types::{top_rank, Card, Player, Suit, SuitMask};

/// Configuration options for the Sure Tricks zero-window alpha-beta solver.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SolveConfig {
    /// Size of the transposition table in megabytes (default: 16).
    pub tt_mb: usize,
    /// Optional hard cap on visited search nodes (default: None).
    pub max_nodes: Option<u64>,
    /// Enable sound QuickTricks lower/upper bound pruning at trick starts (default: true).
    pub use_quick_tricks: bool,
    /// Enable double-dummy witness upper bound tightening before stepping down (default: true).
    pub use_dd_upper_bound: bool,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            tt_mb: 16,
            max_nodes: None,
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        }
    }
}

#[inline]
fn pack_hand64(h: &[SuitMask; 4]) -> u64 {
    (h[0] as u64) | ((h[1] as u64) << 16) | ((h[2] as u64) << 32) | ((h[3] as u64) << 48)
}

/// 14-bit public signature of `(tricks_ns, tricks_ew, lead, trick_len, ns_cards)` embedded in bits
/// `50..63` of `public_strategy_key` (full 56-bit uniform entropy preserved; enables O(1) zero-
/// false-negative Bloom checks over deterministic `σ_QT` cashout trajectories).
#[inline]
fn ns_state_sig14(tns: u8, tew: u8, lead_tl: u8, ns: &[[SuitMask; 4]; 2]) -> u16 {
    let mut x = ((tns as u64) | ((tew as u64) << 4) | ((lead_tl as u64) << 8))
        .wrapping_add(0x9E37_79B9_7F4A_7C15)
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ pack_hand64(&ns[0])).wrapping_mul(0x94D0_49BB_1331_11EB);
    x = (x ^ pack_hand64(&ns[1])).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    ((x >> 50) & 0x3FFF) as u16
}

#[inline]
fn pack_lead_tl(lead: Player, trick_len: u8) -> u8 {
    ((lead.index() as u8) << 2) | (trick_len & 3)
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
        // Void in `ls`: discard lowest card from first non-trump suit (else trump, only reached
        // when `ls != tr` and partner holds only trumps — forbidden below so partner never ruffs!).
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

    // 1. In trump contracts, draw top master trumps first; if all opponent trumps fall, every
    //    side suit becomes unruffable (`safe = [13; 4]`).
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
            // Also cash remaining leader trumps once opps are void and leader beats partner.
            while *len < 13 && ns[li][tr] != 0 && (ns[pi][tr] == 0 || ns[li][tr] > ns[pi][tr]) {
                let lc = pop_top_card(&mut ns[li], tr);
                let pc = pop_partner_follow_or_discard(ns, tr);
                out[*len] = (lc, pc);
                *len += 1;
            }
        }
    }

    // 2. Cash unruffable side-suit (or NT) top winners and established length winners in suit order.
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
    // Helper: pop partner's follow in `ls`, or when void (and `opp_no_trump`), discard lowest card
    // from a non-entry, non-trump suit that is NOT a strict master in partner's hand.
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
        // Prefer discarding a non-master card from a non-entry, non-trump suit.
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
        // Fallback: any card from a non-entry, non-trump suit with no solo winners.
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

        // Draw leader's top trumps first (keeping >= 1 in each hand if `e == tr`).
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
        // Pre-cash safe non-entry, non-trump winners (including established length winners when
        // `opp_no_trump`, discarding only dead non-entry, non-trump losers from partner).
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
                    // Check `ns[li][s] > ns[pi][s]` BEFORE popping `pc`!
                    let Some(pc) = pop_pre_partner(&mut ns, s, e, true) else {
                        break;
                    };
                    let lc = pop_top_card(&mut ns[li], s);
                    plan[len] = (lc, pc);
                    len += 1;
                }
            }
        }
        // Unblock leader's top winners in `e` while keeping 1 card each & 1 safe round to cross.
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
/// by `state.played_e`/`state.played_w`, independent of `state.valid_shapes` and `need_rem`).
/// Returns `(q, plan)` guaranteeing `q` consecutive NS tricks from `state` on every concrete
/// layout in `hull`, with defender-independent `(leader_card, partner_card)` pairs `plan[0..q]`.
pub(crate) fn canonical_hull_qt_plan(
    state: &State,
    hull: crate::types::ShapeSet,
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
    let mut shapes = hull;
    let mut opp = [0u16; 4];
    for s in 0..4 {
        let pe = state.played_e[s] as usize;
        let max_e = ctx.opp_counts[s].saturating_sub(state.played_w[s]) as usize;
        if pe > 13 || pe > max_e {
            return (0, empty);
        }
        shapes = shapes.and(ctx.mask_ge[s][pe]).and(ctx.mask_le[s][max_e]);
        opp[s] = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
    }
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

    // Exact per-suit `min_opp` and `max_opp` remaining lengths across `shapes` via `mask_eq`.
    let mut min_opp = [13u8; 4];
    let mut max_opp = [0u8; 4];
    for s in 0..4 {
        let opp_rem = opp[s].count_ones() as u8;
        if opp_rem == 0 {
            min_opp[s] = 0;
            continue;
        }
        let pe = state.played_e[s];
        let pw = state.played_w[s];
        let hi_e = ctx.opp_counts[s].saturating_sub(pw);
        // Lowest and highest valid East original lengths give the extreme E/W remaining lengths.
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

    build_qt_plan_rec(
        &state.ns_cards,
        li,
        &opp,
        safe,
        max_opp,
        ctx.trump,
        rem,
        2,
        empty,
        0,
    )
}

type NsTuple = (u8, u8, u8, u64, u64);

/// Transactional zero-false-negative 16,384-bit `(tns, tew, ns_cards)` Bloom filter & exact
/// cashout-trajectory lock for `strict_follow_no_pos_shortcuts`.
///
/// Exploits the 14-bit `ns_state_sig14` in bits `50..63` of `public_strategy_key` and the
/// defender-independent `ns_cards` trajectory of `canonical_hull_qt_plan`:
/// - `sig_bloom` has bit `s` set for every active hint with `ns_state_sig14 == s` (zero false
///   negatives). If `plan[0..q_free]` touches zero set bits (both before `leader_card` and before
///   `partner_card`) and zero prior `qt_root_ns` states, mathematically zero pre-existing hints can
///   fire anywhere along those `q_free` consecutive NS tricks across ALL defender responses!
/// - `qt_locked_ns` locks those exact `2 * q_free` `(tns, tew, ns[0], ns[1])` tuples so no later
///   unhinted OR-node can ever insert a conflicting hint on any state along the committed cashout.
/// A single committed `canonical_hull_qt_plan` cashout trigger recorded during a read-only
/// parallel strict-profile probe, validated & merged deterministically into the master guard.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct QtCommitRecord {
    pk: u64,
    q_free: u8,
    need_rem: u8,
    root: NsTuple,
    /// Pairs `(before_lead_tup, before_partner_tup)` for `j = 0..q_free`.
    steps: Vec<(NsTuple, NsTuple)>,
}

pub(crate) struct StrictProfileGuard {
    pub(crate) hull: crate::types::ShapeSet,
    read_only: bool,
    sig_bloom: [u64; 256],
    bloom_undo: Vec<u16>,
    qt_locked_ns: FastHashSet<NsTuple>,
    qt_locked_undo: Vec<NsTuple>,
    qt_root_ns: FastHashSet<NsTuple>,
    qt_root_undo: Vec<NsTuple>,
    pub(crate) qt_exact: FastHashMap<u64, u8>,
    qt_exact_undo: Vec<u64>,
    #[cfg(not(target_arch = "wasm32"))]
    ro_log: Vec<QtCommitRecord>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
pub(crate) struct StrictGuardSnapshot {
    hull: crate::types::ShapeSet,
    sig_bloom: [u64; 256],
    qt_root_ns: FastHashSet<NsTuple>,
    qt_exact: FastHashMap<u64, u8>,
}

impl StrictProfileGuard {
    #[cfg(not(target_arch = "wasm32"))]
    fn new(hull: crate::types::ShapeSet) -> Self {
        Self {
            hull,
            read_only: false,
            sig_bloom: [0u64; 256],
            bloom_undo: Vec::new(),
            qt_locked_ns: FastHashSet::default(),
            qt_locked_undo: Vec::new(),
            qt_root_ns: FastHashSet::default(),
            qt_root_undo: Vec::new(),
            qt_exact: FastHashMap::default(),
            qt_exact_undo: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            ro_log: Vec::new(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn snapshot(&self) -> StrictGuardSnapshot {
        StrictGuardSnapshot {
            hull: self.hull,
            sig_bloom: self.sig_bloom,
            qt_root_ns: self.qt_root_ns.clone(),
            qt_exact: self.qt_exact.clone(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn from_read_only_snapshot(snap: &StrictGuardSnapshot) -> Self {
        Self {
            hull: snap.hull,
            read_only: true,
            sig_bloom: snap.sig_bloom,
            bloom_undo: Vec::new(),
            qt_locked_ns: FastHashSet::default(),
            qt_locked_undo: Vec::new(),
            qt_root_ns: snap.qt_root_ns.clone(),
            qt_root_undo: Vec::new(),
            qt_exact: snap.qt_exact.clone(),
            qt_exact_undo: Vec::new(),
            ro_log: Vec::new(),
        }
    }

    /// Deterministically validates & merges read-only cashout records into the master guard.
    #[cfg(not(target_arch = "wasm32"))]
    fn try_merge_ro_records(&mut self, recs: &[QtCommitRecord]) -> bool {
        for r in recs {
            if let Some(&pq) = self.qt_exact.get(&r.pk) {
                if pq < r.need_rem {
                    return false;
                }
                continue;
            }
            if r.steps[1..]
                .iter()
                .any(|&(t0, _)| self.qt_root_ns.contains(&t0))
            {
                return false;
            }
        }
        for r in recs {
            if self.qt_exact.contains_key(&r.pk) {
                continue;
            }
            self.qt_root_ns.insert(r.root);
            for &(t0, t1) in &r.steps {
                self.qt_locked_ns.insert(t0);
                self.qt_locked_ns.insert(t1);
            }
            self.qt_exact.insert(r.pk, r.q_free);
        }
        true
    }

    #[inline]
    fn marks(&self) -> (usize, usize, usize, usize) {
        (
            self.bloom_undo.len(),
            self.qt_locked_undo.len(),
            self.qt_root_undo.len(),
            self.qt_exact_undo.len(),
        )
    }

    #[inline]
    fn finish(&mut self, m: (usize, usize, usize, usize), commit: bool, top_level: bool) {
        if commit {
            if top_level {
                self.bloom_undo.truncate(m.0);
                self.qt_locked_undo.truncate(m.1);
                self.qt_root_undo.truncate(m.2);
                self.qt_exact_undo.truncate(m.3);
            }
        } else {
            while self.bloom_undo.len() > m.0 {
                if let Some(sig) = self.bloom_undo.pop() {
                    self.sig_bloom[(sig >> 6) as usize] &= !(1u64 << (sig & 63));
                }
            }
            while self.qt_locked_undo.len() > m.1 {
                if let Some(t) = self.qt_locked_undo.pop() {
                    self.qt_locked_ns.remove(&t);
                }
            }
            while self.qt_root_undo.len() > m.2 {
                if let Some(t) = self.qt_root_undo.pop() {
                    self.qt_root_ns.remove(&t);
                }
            }
            while self.qt_exact_undo.len() > m.3 {
                if let Some(k) = self.qt_exact_undo.pop() {
                    self.qt_exact.remove(&k);
                }
            }
        }
    }

    #[inline]
    fn record_hint(&mut self, key: u64, log_undo: bool) {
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

    #[inline]
    fn bloom_has(&self, sig: u16) -> bool {
        (self.sig_bloom[(sig >> 6) as usize] & (1u64 << (sig & 63))) != 0
    }

    #[inline]
    fn is_qt_locked(&self, tns: u8, tew: u8, lead_tl: u8, ns: &[[SuitMask; 4]; 2]) -> bool {
        !self.qt_locked_ns.is_empty()
            && self.qt_locked_ns.contains(&(
                tns,
                tew,
                lead_tl,
                pack_hand64(&ns[0]),
                pack_hand64(&ns[1]),
            ))
    }

    /// Tries to certify `>= need_rem` consecutive hint-free NS cashout tricks from `state`.
    /// Returns the committed trick count `q_free >= need_rem` on success, or `0`.
    fn try_commit_qt_cashout(&mut self, state: &State, ctx: &RootContext, need_rem: u8) -> u8 {
        // Fast O(1) master-suit ceiling: skip on losing branches in ~2ns.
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
        let (q_max, plan) = canonical_hull_qt_plan(state, self.hull, ctx);
        if q_max < need_rem as usize {
            return 0;
        }
        // Compute longest hint-free, prior-root-free prefix `plan[0..q_free]`.
        let mut ns = state.ns_cards;
        let mut li = state.lead.ns_index();
        let mut q_free = 0usize;
        for (j, &(lc, pc)) in plan[..q_max].iter().enumerate() {
            let tj = tns + j as u8;
            let lead_p = ns_index_player(li);
            let ltl0 = pack_lead_tl(lead_p, 0);
            let ltl2 = pack_lead_tl(lead_p, 2);
            if j > 0 {
                if self.bloom_has(ns_state_sig14(tj, tew, ltl0, &ns)) {
                    break;
                }
                if !self.qt_root_ns.is_empty()
                    && self.qt_root_ns.contains(&(
                        tj,
                        tew,
                        ltl0,
                        pack_hand64(&ns[0]),
                        pack_hand64(&ns[1]),
                    ))
                {
                    break;
                }
            }
            let mut ns_mid = ns;
            ns_mid[li][lc.suit_idx()] &= !lc.bit();
            if self.bloom_has(ns_state_sig14(tj, tew, ltl2, &ns_mid)) {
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
        // Lock the exact `2 * q_free` `(tj, tew, lead_tl, ns)` tuples and record `pk -> q_free`.
        let mut ns = state.ns_cards;
        let mut li = state.lead.ns_index();
        let root_ltl = pack_lead_tl(state.lead, 0);
        let root_tup = (tns, tew, root_ltl, pack_hand64(&ns[0]), pack_hand64(&ns[1]));
        if self.qt_root_ns.insert(root_tup) {
            self.qt_root_undo.push(root_tup);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let mut ro_steps = if self.read_only {
            Vec::with_capacity(q_free)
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
            if !self.read_only && self.qt_locked_ns.insert(t0) {
                self.qt_locked_undo.push(t0);
            }
            ns[li][lc.suit_idx()] &= !lc.bit();
            let t1 = (
                tj,
                tew,
                pack_lead_tl(lead_p, 2),
                pack_hand64(&ns[0]),
                pack_hand64(&ns[1]),
            );
            if !self.read_only && self.qt_locked_ns.insert(t1) {
                self.qt_locked_undo.push(t1);
            }
            #[cfg(not(target_arch = "wasm32"))]
            if self.read_only {
                ro_steps.push((t0, t1));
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
            self.ro_log.push(QtCommitRecord {
                pk,
                q_free: q_u8,
                need_rem,
                root: root_tup,
                steps: ro_steps,
            });
        }
        q_u8
    }
}

/// Clamps `min_rank` for positive `PartitionTT` entries under `strict_follow_no_pos_shortcuts`
/// so rank generalization applies only across defender cards strictly below all remaining N/S
/// cards in each suit (preserving identical `public_strategy_key` trajectories everywhere).
#[inline]
fn strict_pos_rel_k(state: &State, min_rank: &[u8; 4], live: &[SuitMask; 4]) -> [u8; 4] {
    let mut clamped = *min_rank;
    for s in 0..4 {
        let ns_s = state.ns_cards[0][s] | state.ns_cards[1][s];
        if ns_s != 0 {
            clamped[s] = clamped[s].min(ns_s.trailing_zeros() as u8);
        }
    }
    min_rank_to_rel_k(&clamped, live)
}

/// Final result of solving a position for exact Sure Tricks.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SolveResult {
    /// Total NS tricks guaranteed from the root (including `state.tricks_ns`).
    pub sure_tricks: u8,
    /// For declarer side: a move guaranteeing `sure_tricks`.
    /// For defense: a move holding declarer to `<= sure_tricks`.
    pub best_move: Option<Card>,
    /// Number of search nodes visited during `solve`.
    pub nodes: u64,
    /// Transposition table hits accumulated during `solve`.
    pub tt_hits: u64,
    /// Transposition table probes accumulated during `solve`.
    pub tt_probes: u64,
    /// Number of valid East shapes at the root state.
    pub valid_shapes_count: u32,
    /// True if the search terminated early due to `max_nodes`.
    pub aborted: bool,
}

const HINT_TT_SIZE: usize = 262_144;
const HINT_BUCKET_MASK: usize = HINT_TT_SIZE - 4;
const HINT_TAG_MASK: u64 = !0xFF;
const COARSE_HINT_SIZE: usize = 16_384;
const COARSE_AMBIG: u8 = u8::MAX;

/// A recorded public-strategy mutation: `(key, Some(card))` upsert or `(key, None)` deletion.
pub(crate) type HintWrite = (u64, Option<Card>);

enum HintUndo {
    Slot(u32, u64),
    Overflow(u64, Option<Card>),
}

/// Lossless, order-invariant, transactional declarer strategy table keyed by `public_strategy_key`.
///
/// Primary storage is a 4-way set-associative array (`slots`, `key_tag | (card.0 + 1)`, `0` = empty)
/// backed by `overflow` when a 4-way bucket is full, plus a 16KB L1-resident `coarse` suggestion
/// table indexed by the 14-bit `(tns, tew, lead, trick_len, ns_cards)` tag (used strictly for move
/// ordering when a defender shifts `opp_rel_pack` or `played_e`/`played_w`; never restricts
/// `follow_hints_only` or alters soundness).
struct HintTable {
    slots: Vec<u64>,
    dirty_bits: Vec<u64>,
    dirty_slots: Vec<u32>,
    overflow: FastHashMap<u64, Card>,
    coarse: Vec<u8>,
    coarse_dirty: Vec<u16>,
    live_count: usize,
    write_log: Vec<HintWrite>,
    undo_log: Vec<HintUndo>,
    tx_depth: u32,
}

impl HintTable {
    fn new() -> Self {
        Self {
            slots: vec![0u64; HINT_TT_SIZE],
            dirty_bits: vec![0u64; HINT_TT_SIZE / 64],
            dirty_slots: Vec::with_capacity(2048),
            overflow: FastHashMap::default(),
            coarse: vec![0u8; COARSE_HINT_SIZE],
            coarse_dirty: Vec::with_capacity(1024),
            live_count: 0,
            write_log: Vec::with_capacity(1024),
            undo_log: Vec::new(),
            tx_depth: 0,
        }
    }

    /// Populates the 16KB L1 move-ordering-only `coarse` table strictly from certified loaded
    /// hints (`!log_write`), commutatively marking colliding signatures `COARSE_AMBIG` so
    /// iteration order over `FastHashMap` overlays can never affect move ordering or determinism,
    /// and unverified single-shape exploratory probes never pollute move ordering.
    #[inline]
    fn record_coarse_certified(&mut self, key: u64, card: Card) {
        let sig = ((key >> 50) & 0x3FFF) as usize;
        let val = card.0 + 1;
        let prev = self.coarse[sig];
        if prev == 0 {
            self.coarse_dirty.push(sig as u16);
            self.coarse[sig] = val;
        } else if prev != val && prev != COARSE_AMBIG {
            self.coarse[sig] = COARSE_AMBIG;
        }
    }

    #[inline]
    fn probe_coarse(&self, key: u64) -> Option<Card> {
        let v = self.coarse[((key >> 50) & 0x3FFF) as usize];
        if v == 0 || v == COARSE_AMBIG {
            None
        } else {
            Some(Card(v - 1))
        }
    }

    #[inline]
    fn mark_dirty(&mut self, slot: usize) {
        let w = slot >> 6;
        let bit = 1u64 << (slot & 63);
        if (self.dirty_bits[w] & bit) == 0 {
            self.dirty_bits[w] |= bit;
            self.dirty_slots.push(slot as u32);
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    #[inline]
    fn probe(&self, key: u64) -> Option<Card> {
        let base = ((key >> 8) as usize) & HINT_BUCKET_MASK;
        for &e in &self.slots[base..base + 4] {
            if (e & HINT_TAG_MASK) == key {
                return Some(Card(((e & 0xFF) - 1) as u8));
            }
        }
        if !self.overflow.is_empty() {
            return self.overflow.get(&key).copied();
        }
        None
    }

    #[inline]
    fn put(&mut self, key: u64, card: Card, log_write: bool) {
        if !log_write {
            self.record_coarse_certified(key, card);
        }
        let base = ((key >> 8) as usize) & HINT_BUCKET_MASK;
        let entry = key | ((card.0 as u64) + 1);
        let mut empty_slot: Option<usize> = None;
        for d in 0..4 {
            let slot = base + d;
            let e = self.slots[slot];
            if (e & HINT_TAG_MASK) == key {
                if e != entry {
                    if self.tx_depth > 0 {
                        self.undo_log.push(HintUndo::Slot(slot as u32, e));
                    }
                    self.slots[slot] = entry;
                    if log_write {
                        self.write_log.push((key, Some(card)));
                    }
                }
                return;
            }
            if e == 0 && empty_slot.is_none() {
                empty_slot = Some(slot);
            }
        }
        if !self.overflow.is_empty() {
            if let Some(&prev) = self.overflow.get(&key) {
                if prev != card {
                    if self.tx_depth > 0 {
                        self.undo_log.push(HintUndo::Overflow(key, Some(prev)));
                    }
                    self.overflow.insert(key, card);
                    if log_write {
                        self.write_log.push((key, Some(card)));
                    }
                }
                return;
            }
        }
        if let Some(slot) = empty_slot {
            if self.tx_depth > 0 {
                self.undo_log.push(HintUndo::Slot(slot as u32, 0));
            }
            self.mark_dirty(slot);
            self.slots[slot] = entry;
        } else {
            if self.tx_depth > 0 {
                self.undo_log.push(HintUndo::Overflow(key, None));
            }
            self.overflow.insert(key, card);
        }
        self.live_count += 1;
        if log_write {
            self.write_log.push((key, Some(card)));
        }
    }

    #[inline]
    fn insert_if_empty(&mut self, key: u64, card: Card) -> bool {
        let base = ((key >> 8) as usize) & HINT_BUCKET_MASK;
        let mut empty_slot: Option<usize> = None;
        for d in 0..4 {
            let slot = base + d;
            let e = self.slots[slot];
            if (e & HINT_TAG_MASK) == key {
                return false;
            }
            if e == 0 && empty_slot.is_none() {
                empty_slot = Some(slot);
            }
        }
        if !self.overflow.is_empty() && self.overflow.contains_key(&key) {
            return false;
        }
        if let Some(slot) = empty_slot {
            if self.tx_depth > 0 {
                self.undo_log.push(HintUndo::Slot(slot as u32, 0));
            }
            self.mark_dirty(slot);
            self.slots[slot] = key | ((card.0 as u64) + 1);
        } else {
            if self.tx_depth > 0 {
                self.undo_log.push(HintUndo::Overflow(key, None));
            }
            self.overflow.insert(key, card);
        }
        self.live_count += 1;
        self.write_log.push((key, Some(card)));
        true
    }

    #[inline]
    fn remove(&mut self, key: u64) {
        let base = ((key >> 8) as usize) & HINT_BUCKET_MASK;
        for d in 0..4 {
            let slot = base + d;
            let e = self.slots[slot];
            if (e & HINT_TAG_MASK) == key {
                if self.tx_depth > 0 {
                    self.undo_log.push(HintUndo::Slot(slot as u32, e));
                }
                self.slots[slot] = 0;
                self.live_count -= 1;
                self.write_log.push((key, None));
                return;
            }
        }
        if !self.overflow.is_empty() {
            if let Some(prev) = self.overflow.remove(&key) {
                if self.tx_depth > 0 {
                    self.undo_log.push(HintUndo::Overflow(key, Some(prev)));
                }
                self.live_count -= 1;
                self.write_log.push((key, None));
            }
        }
    }

    #[inline]
    fn begin_tx(&mut self) -> (usize, usize) {
        let cp = (self.write_log.len(), self.undo_log.len());
        self.tx_depth = self.tx_depth.saturating_add(1);
        cp
    }

    #[inline]
    fn tx_mutated(&self, cp: (usize, usize)) -> bool {
        self.undo_log.len() > cp.1
    }

    /// Returns `true` iff any write since `cp.1` replaced a live entry with a different card.
    fn overwrote_existing_since(&self, cp: (usize, usize)) -> bool {
        for u in &self.undo_log[cp.1..] {
            match *u {
                HintUndo::Slot(idx, prev) if prev != 0 => {
                    let cur = self.slots[idx as usize];
                    if (prev & HINT_TAG_MASK) == (cur & HINT_TAG_MASK) && cur != prev {
                        return true;
                    }
                }
                HintUndo::Overflow(k, Some(prev_c)) => {
                    if self.overflow.get(&k).is_some_and(|&c| c != prev_c) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// Transactionally removes every active hint entry not freshly written as `Some(_)` since `cp.0`.
    /// Restored atomically on outer-tx rollback and propagated as removals by `drain_writes_into`.
    fn retain_only_writes_since(&mut self, cp: (usize, usize)) {
        let mut keep = FastHashSet::default();
        for &(key, card) in &self.write_log[cp.0..] {
            if card.is_some() {
                keep.insert(key);
            }
        }
        let mut stale = Vec::new();
        for &idx in &self.dirty_slots {
            let e = self.slots[idx as usize];
            if e != 0 {
                let k = e & HINT_TAG_MASK;
                if !keep.contains(&k) {
                    stale.push(k);
                }
            }
        }
        for &k in self.overflow.keys() {
            if !keep.contains(&k) {
                stale.push(k);
            }
        }
        stale.sort_unstable();
        for k in stale {
            self.remove(k);
        }
    }

    #[inline]
    fn finish_tx(&mut self, cp: (usize, usize), commit: bool) {
        debug_assert!(self.tx_depth > 0);
        self.tx_depth = self.tx_depth.saturating_sub(1);
        if !commit {
            while self.undo_log.len() > cp.1 {
                match self.undo_log.pop() {
                    Some(HintUndo::Slot(idx, prev)) => {
                        let slot = idx as usize;
                        let cur = self.slots[slot];
                        if cur == 0 && prev != 0 {
                            self.mark_dirty(slot);
                            self.live_count += 1;
                        } else if cur != 0 && prev == 0 {
                            self.live_count -= 1;
                        }
                        self.slots[slot] = prev;
                    }
                    Some(HintUndo::Overflow(key, Some(prev))) => {
                        if self.overflow.insert(key, prev).is_none() {
                            self.live_count += 1;
                        }
                    }
                    Some(HintUndo::Overflow(key, None)) => {
                        if self.overflow.remove(&key).is_some() {
                            self.live_count -= 1;
                        }
                    }
                    None => break,
                }
            }
            self.write_log.truncate(cp.0);
        } else if self.tx_depth == 0 {
            self.undo_log.clear();
        }
    }

    #[inline]
    fn clear(&mut self) {
        debug_assert_eq!(self.tx_depth, 0);
        if self.dirty_slots.len() > HINT_TT_SIZE / 2 {
            self.slots.fill(0);
            self.dirty_bits.fill(0);
            self.dirty_slots.clear();
        } else {
            for idx in self.dirty_slots.drain(..) {
                let slot = idx as usize;
                self.slots[slot] = 0;
                self.dirty_bits[slot >> 6] = 0;
            }
        }
        if self.coarse_dirty.len() > COARSE_HINT_SIZE / 2 {
            self.coarse.fill(0);
            self.coarse_dirty.clear();
        } else {
            for sig in self.coarse_dirty.drain(..) {
                self.coarse[sig as usize] = 0;
            }
        }
        self.overflow.clear();
        self.live_count = 0;
        self.write_log.clear();
        self.undo_log.clear();
        self.tx_depth = 0;
    }

    #[inline]
    fn clear_write_log(&mut self) {
        debug_assert_eq!(self.tx_depth, 0);
        self.write_log.clear();
    }

    fn drain_writes_into(&mut self, dst: &mut FastHashMap<u64, Card>) {
        for (key, card) in self.write_log.drain(..) {
            match card {
                Some(c) => {
                    dst.insert(key, c);
                }
                None => {
                    dst.remove(&key);
                }
            }
        }
    }

    fn apply_overlay(&mut self, overlay: &FastHashMap<u64, Card>) {
        self.clear();
        for (&key, &card) in overlay {
            self.put(key, card, false);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn active_entries(&self) -> Vec<(u64, Card)> {
        let mut out = Vec::with_capacity(self.live_count);
        for &idx in &self.dirty_slots {
            let e = self.slots[idx as usize];
            if e != 0 {
                out.push((e & HINT_TAG_MASK, Card(((e & 0xFF) - 1) as u8)));
            }
        }
        if !self.overflow.is_empty() {
            let base = out.len();
            for (&k, &c) in &self.overflow {
                out.push((k, c));
            }
            out[base..].sort_unstable_by_key(|&(k, _)| k);
        }
        debug_assert_eq!(out.len(), self.live_count);
        out
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_entries(&mut self, entries: &[(u64, Card)]) {
        self.clear();
        for &(key, card) in entries {
            self.put(key, card, false);
        }
    }
}

/// Computes the 56-bit-tagged public-information strategy key (low 8 bits = `0`, never `0`).
///
/// Depends strictly on publicly observable information (`lead`, `trick_len`, `tricks_ns`, `trump`,
/// `ns_cards`, the exact per-suit relative-rank order of remaining opponent cards vs `ns_cards`,
/// `played_e`, `played_w`, and `trick_cards`), with all defender cards canonicalized to their exact
/// public `(wins_so_far, ns_above)` equivalence token. Touching opponent cards (both honors and
/// spots) collapse losslessly with zero falsecard blowup while spot-card establishment is tracked
/// with full precision and zero strategy fusion.
#[inline]
pub(crate) fn public_strategy_key(state: &State, trump: Option<Suit>) -> u64 {
    let mut h: u64 = (state.lead.index() as u64)
        ^ ((state.trick_len as u64) << 3)
        ^ ((state.tricks_ns as u64) << 6)
        ^ ((trump.map_or(4, |t| t.index()) as u64) << 11);
    for p in 0..2 {
        let pack = (state.ns_cards[p][0] as u64)
            | ((state.ns_cards[p][1] as u64) << 16)
            | ((state.ns_cards[p][2] as u64) << 32)
            | ((state.ns_cards[p][3] as u64) << 48);
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ pack;
    }
    // Bijective per-suit relative-rank encoding of remaining `opp[s]` against `ns[s]`:
    // bit `k` (in ascending live-rank order) is `1` iff the `k`-th remaining card belongs to E/W,
    // terminated by sentinel bit `1 << n_live` (`<= 1 << 13`, fits in 14 bits per suit).
    let mut opp_rel_pack: u64 = 0;
    for s in 0..4 {
        let ns_s = state.ns_cards[0][s] | state.ns_cards[1][s];
        let opp_s = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
        let rel_s: u64 = if opp_s == 0 {
            0
        } else if ns_s == 0 {
            // All remaining cards in `s` belong to E/W: count alone determines the order type.
            let k = opp_s.count_ones();
            (2u64 << k) - 1
        } else if opp_s < (ns_s & ns_s.wrapping_neg()) {
            // All E/W cards strictly below all N/S cards: O(1) closed form (no bit loop).
            let ko = opp_s.count_ones();
            let kn = ns_s.count_ones();
            ((1u64 << ko) - 1) | (1u64 << (ko + kn))
        } else if ns_s < (opp_s & opp_s.wrapping_neg()) {
            // All N/S cards strictly below all E/W cards: O(1) closed form (no bit loop).
            let ko = opp_s.count_ones();
            let kn = ns_s.count_ones();
            ((2u64 << ko) - 1) << kn
        } else {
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
        opp_rel_pack |= rel_s << (s * 16);
    }
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ opp_rel_pack;
    let played = (state.played_e[0] as u64)
        | ((state.played_e[1] as u64) << 4)
        | ((state.played_e[2] as u64) << 8)
        | ((state.played_e[3] as u64) << 12)
        | ((state.played_w[0] as u64) << 16)
        | ((state.played_w[1] as u64) << 20)
        | ((state.played_w[2] as u64) << 24)
        | ((state.played_w[3] as u64) << 28);
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ played;
    let tl = state.trick_len as usize;
    if tl > 0 {
        let ns_rem = [
            state.ns_cards[0][0] | state.ns_cards[1][0],
            state.ns_cards[0][1] | state.ns_cards[1][1],
            state.ns_cards[0][2] | state.ns_cards[1][2],
            state.ns_cards[0][3] | state.ns_cards[1][3],
        ];
        let led_suit = state.trick_cards[0].suit();
        let mut win_card = state.trick_cards[0];
        let mut cur_p = state.lead;
        for i in 0..tl {
            let tc = state.trick_cards[i];
            let wins_so_far = if i == 0 {
                true
            } else if Some(tc.suit()) == trump {
                Some(win_card.suit()) != trump || tc.rank() > win_card.rank()
            } else if Some(win_card.suit()) == trump {
                false
            } else {
                tc.suit() == led_suit && tc.rank() > win_card.rank()
            };
            if wins_so_far {
                win_card = tc;
            }
            let token: u64 = if !cur_p.is_declarer_side() {
                let s = tc.suit_idx();
                if !wins_so_far {
                    64 + s as u64
                } else {
                    let ns_above =
                        ((ns_rem[s] as u32) >> (tc.rank() as u32 + 1)).count_ones() as u64;
                    80 + (s as u64) * 16 + ns_above
                }
            } else {
                // Include `wins_so_far` so a 2nd-hand declarer card `c` winning (e.g. `♥7-♥8-♥4`)
                // never collides with `c` beaten (`♥J-♥8-♥4`), as `c` is already absent from `ns_rem`.
                (tc.0 as u64 + 1) | ((wins_so_far as u64) << 8)
            };
            h = h.wrapping_mul(0x94D0_49BB_1331_11EB) ^ token;
            cur_p = cur_p.next();
        }
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    // Embed 14-bit uniform signature of `(tricks_ns, tricks_ew, ns_cards)` in bits `50..63`
    // (preserves full 56-bit uniform entropy while enabling O(1) cashout-trajectory Bloom checks).
    let sig14 = ns_state_sig14(
        state.tricks_ns,
        state.tricks_played.saturating_sub(state.tricks_ns),
        pack_lead_tl(state.lead, state.trick_len),
        &state.ns_cards,
    ) as u64;
    let tag = (h & 0x0003_FFFF_FFFF_FF00) | (sig14 << 50);
    if tag == 0 {
        0x100
    } else {
        tag
    }
}

/// Exact zero-window alpha-beta solver for Sure Tricks.
pub struct Solver {
    config: SolveConfig,
    tt: TranspositionTable,
    dd_solver: DdSolver,
    /// Lossless, transactional public-information declarer strategy table.
    hints: HintTable,
    /// Staging buffer for strategy hints discovered during the current `can_make` call;
    /// committed to `hints` ONLY when the root `can_make` succeeds.
    pending_hints: Vec<(u64, Card)>,
    killers: [[[Option<Card>; 2]; 4]; 52],
    nodes: u64,
    aborted: bool,
    /// `remaining_tricks()` at the root of the current `can_make` call, used to scope shallow
    /// dual-branch DD witness pruning on 2-branch native unions without fixed trick caps.
    root_rem: u8,
    root_target: u8,
    /// When true, restricts declarer to the single proven move in `hint_tt` whenever a legal
    /// hint exists (branching factor = 1), storing negative bounds in `self.tt` only on subtrees
    /// where zero legal declarer alternatives were pruned by `hint_tt`.
    follow_hints_only: bool,
    /// Set by `can_make` / `can_make_following_hints`: `true` iff a `false` return pruned at least
    /// one legal declarer alternative via `hint_tt` (when `false`, a non-aborted `false` is an
    /// exact unconditional minimax refutation).
    last_hint_restricted: bool,
    /// When true alongside `follow_hints_only`, commits newly solved empty `hint_tt` slots when a
    /// verified joint union leaf succeeds (keeping per-line `hint_overlay` total without ever
    /// overwriting existing hints or leaking unverified single-shape Phase A probes).
    commit_empty_follow_hints: bool,
    /// Strict fixed-strategy profiling mode (`follow_hints_only`): disables pre-hint positive
    /// shortcuts (`floating == [0;4]` DD handoff, `quick_tricks_ns_makes`, `ns_stop_cashout`),
    /// keys `PartitionTT` by exact `public_strategy_key`, commits unhinted declarer choices
    /// transactionally inside `hints` (preventing intra-call transposition fusion), and logs every
    /// positive `PartitionTT` write in `strict_tt_undo` (with below-NS-only rank generalization)
    /// so rolled-back branches leave zero stale positive TT entries while keeping full DAG speed.
    strict_follow_no_pos_shortcuts: bool,
    strict_tt_undo: Vec<(usize, TTEntry)>,
    strict_guard: Option<Box<StrictProfileGuard>>,
    /// Persistent cross-call exact transposition cache for overlapping multi-state unions
    /// (`can_make_union_inner`), eliminating redundant sub-tree re-solves across warm/Phase-B calls.
    union_cache: UnionCache,
}

impl Solver {
    pub fn new(config: SolveConfig) -> Self {
        let tt = TranspositionTable::new_mb(config.tt_mb);
        let dd_mb = (config.tt_mb / 2).max(1);
        let dd_solver = DdSolver::new(dd_mb);
        Self {
            config,
            tt,
            dd_solver,
            hints: HintTable::new(),
            pending_hints: Vec::with_capacity(1024),
            killers: [[[None; 2]; 4]; 52],
            nodes: 0,
            aborted: false,
            root_rem: 0,
            root_target: 0,
            follow_hints_only: false,
            last_hint_restricted: false,
            commit_empty_follow_hints: false,
            strict_follow_no_pos_shortcuts: false,
            strict_tt_undo: Vec::new(),
            strict_guard: None,
            union_cache: UnionCache::default(),
        }
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.dd_solver.clear();
        self.union_cache.clear();
        self.hints.clear();
        self.pending_hints.clear();
        self.killers = [[[None; 2]; 4]; 52];
        self.nodes = 0;
        self.aborted = false;
    }

    /// Probes `hints` by precomputed 56-bit-tagged `public_strategy_key(state, ctx.trump)`.
    #[inline]
    pub(crate) fn probe_strategy_hint_key(&self, key: u64) -> Option<Card> {
        self.hints.probe(key)
    }

    /// Transactionally deletes an unlocked `key` from `hints` (logging a deletion tombstone for
    /// overlay drain and recording an undo entry so rollback restores it if repair fails).
    #[inline]
    pub(crate) fn clear_strategy_hint_key(&mut self, key: u64) {
        self.hints.remove(key);
    }

    /// Synthesizes a winning declarer move at an unlocked unhinted node `state` (and populates any
    /// newly discovered unlocked empty descendant keys in `hint_tt`) while strictly obeying all
    /// existing `hint_tt` entries. Never modifies or evicts any populated or `locked` key!
    pub(crate) fn fill_unlocked_hints(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
        locked: &FastHashSet<u64>,
        skip_cards: u64,
        prefer_card: Option<Card>,
        node_budget: u64,
    ) -> (Option<Card>, u64) {
        let root_key = public_strategy_key(state, ctx.trump);
        if self.probe_strategy_hint_key(root_key).is_some() || locked.contains(&root_key) {
            return (None, 0);
        }
        let mut moves = MoveBuf::new();
        state.legal_moves_equiv_buf(ctx, &mut moves);
        if moves.is_empty() {
            return (None, 0);
        }
        let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
        self.order_moves(state, ctx, ply, prefer_card, &mut moves);
        let prev_fh = self.follow_hints_only;
        let prev_commit = self.commit_empty_follow_hints;
        self.follow_hints_only = true;
        self.commit_empty_follow_hints = true;
        self.root_rem = state.remaining_tricks();
        self.reset_search_limits(Some(node_budget));
        let mut chosen: Option<Card> = None;
        for &c in &*moves {
            if (skip_cards & (1u64 << c.0)) != 0 {
                continue;
            }
            if self.aborted {
                break;
            }
            let Some(child) = state.apply_move(ctx, c) else {
                continue;
            };
            self.pending_hints.clear();
            let (ok, _, _, _) = self.can_make_inner(&child, ctx, target_total_ns);
            if !self.aborted && ok {
                for i in (0..self.pending_hints.len()).rev() {
                    let (k, card) = self.pending_hints[i];
                    if !locked.contains(&k) {
                        self.write_hint_slot_if_empty(k, card);
                    }
                }
                self.pending_hints.clear();
                if !locked.contains(&root_key) && self.write_hint_slot_if_empty(root_key, c) {
                    chosen = Some(c);
                } else {
                    chosen = self.probe_strategy_hint_key(root_key);
                }
                break;
            }
        }
        self.pending_hints.clear();
        self.follow_hints_only = prev_fh;
        self.commit_empty_follow_hints = prev_commit;
        (chosen, self.nodes)
    }

    /// Probes the shape-independent declarer strategy hint for `state`'s public board position.
    #[inline]
    pub fn probe_strategy_hint(&self, state: &State, trump: Option<Suit>) -> Option<Card> {
        self.probe_strategy_hint_key(public_strategy_key(state, trump))
    }

    #[inline]
    fn write_hint_slot(&mut self, key: u64, card: Card) {
        self.hints.put(key, card, true);
    }

    /// Inserts `(key, card)` iff `key` is currently absent (never overwrites or evicts any key).
    #[inline]
    fn write_hint_slot_if_empty(&mut self, key: u64, card: Card) -> bool {
        self.hints.insert_if_empty(key, card)
    }

    /// Begins a nestable transactional checkpoint on `hints`.
    #[inline]
    pub fn begin_hint_tx(&mut self) -> (usize, usize) {
        self.hints.begin_tx()
    }

    /// Returns `true` iff any hint entry was inserted, updated, or removed since `cp`.
    #[inline]
    pub(crate) fn hint_tx_mutated(&self, cp: (usize, usize)) -> bool {
        self.hints.tx_mutated(cp)
    }

    /// Commits (`commit == true`) or rolls back (`commit == false`) a transaction opened by
    /// `begin_hint_tx`, restoring every modified slot and overflow entry on rollback.
    #[inline]
    pub fn finish_hint_tx(&mut self, cp: (usize, usize), commit: bool) {
        self.hints.finish_tx(cp, commit);
    }

    /// Records a winning declarer move hint for a precomputed `public_strategy_key`.
    #[inline]
    pub(crate) fn record_strategy_hint_key(&mut self, key: u64, card: Card) {
        self.write_hint_slot(key, card);
    }

    /// Records a winning declarer move hint for `state`'s public board position.
    #[inline]
    pub fn record_strategy_hint(&mut self, state: &State, trump: Option<Suit>, card: Card) {
        let key = public_strategy_key(state, trump);
        self.write_hint_slot(key, card);
    }

    /// Returns `true` iff no active public strategy hint is currently stored.
    #[inline]
    pub(crate) fn hint_tt_is_empty(&self) -> bool {
        self.hints.is_empty()
    }

    #[inline]
    fn rollback_strict_tt_to(&mut self, mark: usize) {
        while self.strict_tt_undo.len() > mark {
            if let Some((idx, prev)) = self.strict_tt_undo.pop() {
                self.tt.restore_slot(idx, prev);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn store_pos_tt(
        &mut self,
        strict_follow: bool,
        state: &State,
        key: u64,
        rel_owners: &[u64; 4],
        live: &[SuitMask; 4],
        min_rank: &[u8; 4],
        need_rem: u8,
        rem: u8,
        best: Option<Card>,
    ) {
        if strict_follow {
            let rel_k = strict_pos_rel_k(state, min_rank, live);
            if let Some(u) =
                self.tt
                    .store_with_undo(key, rel_owners, rel_k, need_rem, rem, best, rem)
            {
                self.strict_tt_undo.push(u);
            }
        } else {
            let rel_k = min_rank_to_rel_k(min_rank, live);
            self.tt
                .store(key, rel_owners, rel_k, need_rem, rem, best, rem);
        }
    }

    #[inline]
    pub(crate) fn overwrote_hint_since(&self, cp: (usize, usize)) -> bool {
        self.hints.overwrote_existing_since(cp)
    }

    #[inline]
    pub(crate) fn retain_only_hint_writes_since(&mut self, cp: (usize, usize)) {
        self.hints.retain_only_writes_since(cp);
    }

    pub fn clear_hint_write_log(&mut self) {
        self.hints.clear_write_log();
    }

    pub(crate) fn drain_hint_writes_into(&mut self, dst: &mut FastHashMap<u64, Card>) {
        self.hints.drain_writes_into(dst);
    }

    /// Sets whether successful `can_make_following_hints` calls commit newly discovered empty keys.
    #[inline]
    /// Controls whether `can_make_following_hints` commits newly discovered hints for empty slots
    /// reached after defender play leaves the existing hint tree. Returns the previous setting.
    pub fn set_commit_empty_follow_hints(&mut self, enable: bool) -> bool {
        let prev = self.commit_empty_follow_hints;
        self.commit_empty_follow_hints = enable;
        prev
    }

    /// Replays upsert entries strictly into unlocked empty keys (never modifying or evicting any
    /// key in `locked` or already present).
    pub(crate) fn replay_unlocked_empty_hints(
        &mut self,
        writes: &[HintWrite],
        locked: &FastHashSet<u64>,
    ) {
        for &(key, card) in writes {
            if let Some(c) = card {
                if !locked.contains(&key) {
                    self.write_hint_slot_if_empty(key, c);
                }
            }
        }
    }

    /// Replays saved `HintWrite` mutations (both upserts and deletions), logging for overlay drain.
    pub(crate) fn replay_hint_overwrites(&mut self, writes: &[HintWrite]) {
        for &(key, card) in writes {
            match card {
                Some(c) => self.write_hint_slot(key, c),
                None => self.clear_strategy_hint_key(key),
            }
        }
    }

    /// Clears `hints` and its write log in O(|dirtied|).
    #[inline]
    pub(crate) fn clear_hint_tt(&mut self) {
        self.hints.clear();
    }

    /// Pure move-ordering suggestion from a sibling public history with identical
    /// `(tricks_ns, tricks_ew, lead, trick_len, ns_cards)` (never used for `follow_hints_only`).
    #[inline]
    pub(crate) fn probe_coarse_hint_key(&self, key: u64) -> Option<Card> {
        self.hints.probe_coarse(key)
    }

    /// Replaces this solver's strategy hints with `overlay` (clearing prior hints in O(|dirtied|)).
    pub fn apply_hint_overlay(&mut self, overlay: &FastHashMap<u64, Card>) {
        self.hints.apply_overlay(overlay);
    }

    /// Replaces this solver's strategy hints with `(public_strategy_key, card)` entries.
    pub fn apply_hint_slice(&mut self, hints: &[(u64, Card)]) {
        self.hints.clear();
        for &(key, card) in hints {
            self.hints.put(key, card, false);
        }
    }

    #[inline]
    pub(crate) fn ensure_union_ctx(&mut self, ctx: &RootContext) {
        self.union_cache.ensure_ctx(ctx);
    }

    #[inline]
    pub(crate) fn probe_union_cache(
        &self,
        key: &UnionMemoKey<'_>,
    ) -> Option<(bool, Option<(u8, u8)>)> {
        self.union_cache.probe(key)
    }

    #[inline]
    pub(crate) fn store_union_cache(
        &mut self,
        key: UnionMemoKey<'static>,
        val: bool,
        best_rel: Option<(u8, u8)>,
    ) {
        self.union_cache.store(key, val, best_rel);
    }

    /// Zero-node necessary-condition check for multi-state unions: returns `true` iff `self.tt`
    /// already proves `state` alone cannot make `target_total_ns` tricks.
    #[inline]
    pub(crate) fn probe_tt_proven_loss_with_ro(
        &self,
        state: &State,
        pre_ro: Option<&[u64; 4]>,
        target_total_ns: u8,
    ) -> bool {
        if state.tricks_ns >= target_total_ns {
            return false;
        }
        let rem = state.remaining_tricks();
        if state.tricks_ns + rem < target_total_ns {
            return true;
        }
        if state.trick_len != 0 || rem < 3 {
            return false;
        }
        let need_rem = target_total_ns - state.tricks_ns;
        let ns_len = [
            [
                state.ns_cards[0][0].count_ones() as u8,
                state.ns_cards[0][1].count_ones() as u8,
                state.ns_cards[0][2].count_ones() as u8,
                state.ns_cards[0][3].count_ones() as u8,
            ],
            [
                state.ns_cards[1][0].count_ones() as u8,
                state.ns_cards[1][1].count_ones() as u8,
                state.ns_cards[1][2].count_ones() as u8,
                state.ns_cards[1][3].count_ones() as u8,
            ],
        ];
        let pe_len = [
            state.pinned_e[0].count_ones() as u8,
            state.pinned_e[1].count_ones() as u8,
            state.pinned_e[2].count_ones() as u8,
            state.pinned_e[3].count_ones() as u8,
        ];
        let pw_len = [
            state.pinned_w[0].count_ones() as u8,
            state.pinned_w[1].count_ones() as u8,
            state.pinned_w[2].count_ones() as u8,
            state.pinned_w[3].count_ones() as u8,
        ];
        let fl_len = [
            state.floating[0].count_ones() as u8,
            state.floating[1].count_ones() as u8,
            state.floating[2].count_ones() as u8,
            state.floating[3].count_ones() as u8,
        ];
        let mut key = compute_bucket_hash(
            state.lead,
            &ns_len,
            &pe_len,
            &pw_len,
            &fl_len,
            &state.played_e,
            &state.valid_shapes,
        );
        if state.has_cond() {
            key ^= hash_cond_state(
                &state.cond_shapes,
                &state.alt_e,
                &state.alt_w,
                &state.cond_e,
                &state.cond_w,
            );
            if key == 0 {
                key = 1;
            }
        }
        let owned_ro;
        let rel_owners = if let Some(ro) = pre_ro {
            ro
        } else {
            owned_ro = encode_rel_owners_with_cond(
                &state.ns_cards,
                &state.pinned_e,
                &state.pinned_w,
                &state.floating,
                state.has_cond(),
                &state.alt_e,
                &state.alt_w,
                &state.cond_e,
                &state.cond_w,
            )
            .0;
            &owned_ro
        };
        self.tt.probe_proven_loss(key, rel_owners, need_rem)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn active_hint_entries(&self) -> Vec<(u64, Card)> {
        self.hints.active_entries()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn reset_worker_with_hints(&mut self, active: &[(u64, Card)], reload_hints: bool) {
        self.tt.clear();
        self.dd_solver.clear();
        if reload_hints {
            self.hints.load_entries(active);
        }
        self.pending_hints.clear();
        self.killers = [[[None; 2]; 4]; 52];
        self.nodes = 0;
        self.aborted = false;
    }

    pub(crate) fn drain_hint_writes(&mut self) -> Vec<HintWrite> {
        std::mem::take(&mut self.hints.write_log)
    }

    pub fn set_max_nodes(&mut self, max_nodes: Option<u64>) {
        self.config.max_nodes = max_nodes;
    }

    /// Reset node counter, abort flag, and node limit while preserving the transposition table.
    pub fn reset_search_limits(&mut self, max_nodes: Option<u64>) {
        self.nodes = 0;
        self.aborted = false;
        self.config.max_nodes = max_nodes;
    }

    /// Clear move-ordering heuristics (`hint_tt`, `pending_hints`, `killers`) between distinct
    /// root moves so one move's search order does not pollute an unrelated move's search.
    pub fn clear_move_ordering(&mut self) {
        self.hints.clear();
        self.pending_hints.clear();
        self.killers = [[[None; 2]; 4]; 52];
    }

    /// Fast sound DD-witness upper-bound check on a symbolic state: extracts one concrete layout
    /// consistent with `state` and checks if declarer cannot even make `target_total_ns` tricks
    /// double-dummy within `node_budget` DD nodes. Returns `(definitely_dead, nodes_used)`.
    /// Extracts a concrete `(east, west)` witness from the second branch of a native two-branch
    /// conditional union (`state.has_cond()`) with the requested floating-card polarity.
    fn extract_cond_witness(
        state: &State,
        ctx: &RootContext,
        high_to_east: bool,
    ) -> Option<([u16; 4], [u16; 4])> {
        if !state.has_cond() {
            return None;
        }
        let (_, b2) = state.split_cond_branches(ctx);
        let sidx = b2.valid_shapes.iter_ones().next()?;
        b2.extract_witness_for_shape_polarity(ctx, sidx, high_to_east)
    }

    /// Fast concrete double-dummy witness refutation: returns `(true, nodes_used)` if a sampled
    /// concrete layout inside `state` provably cannot make `target_total_ns` tricks even DD.
    pub fn dd_witness_fails(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
        node_budget: u64,
    ) -> (bool, u64) {
        let (dead, used, _) =
            self.dd_witness_fails_inner(state, ctx, target_total_ns, node_budget, false);
        (dead, used)
    }

    /// Sound concrete-witness refutation check across primary and conditional branches (plus
    /// opposite-polarity high-to-East witnesses when `dual_polarity` is set). Returns
    /// `(true, used, dd_mr)` ONLY when `DdSolver` proves without aborting that a valid concrete
    /// layout in `state` cannot reach `target_total_ns` even double-dummy. `dd_mr` is an exact
    /// partition-relevance witness on both single-branch and two-branch conditional states because
    /// every bucket match preserves `(valid_shapes, cond_shapes, played_e)` and exact per-suit
    /// cardinalities of all 11 owner codes `0..=10`, so `DdSolver`'s rank-permutation invariance
    /// below `dd_mr[s]` lifts directly to both branches' low-to-East and high-to-East witnesses.
    fn dd_witness_fails_inner(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
        node_budget: u64,
        dual_polarity: bool,
    ) -> (bool, u64, [u8; 4]) {
        if node_budget < 256 {
            return (false, 0, [0; 4]);
        }
        let mut used_total = 0u64;
        let mut first_pair: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        let first_sidx = state.valid_shapes.iter_ones().next();
        if let Some(shape_idx) = first_sidx {
            if let Some((e_hand, w_hand)) = state.extract_witness_for_shape(ctx, shape_idx) {
                first_pair = Some((e_hand, w_hand));
                let dd_state = DdState::from_concrete(state, ctx, e_hand, w_hand);
                self.dd_solver.reset_search_limits(Some(node_budget));
                let (ok, _, dd_mr) = self.dd_solver.can_make_full(&dd_state, target_total_ns);
                used_total = used_total.saturating_add(self.dd_solver.nodes());
                if !self.dd_solver.aborted() && !ok {
                    return (true, used_total, dd_mr);
                }
            }
        }
        if dual_polarity {
            if let Some(shape_idx) = first_sidx {
                if let Some((eh, wh)) =
                    state.extract_witness_for_shape_polarity(ctx, shape_idx, true)
                {
                    if first_pair != Some((eh, wh)) {
                        let dd_state = DdState::from_concrete(state, ctx, eh, wh);
                        self.dd_solver.reset_search_limits(Some(node_budget));
                        let (ok, _, dd_mr) =
                            self.dd_solver.can_make_full(&dd_state, target_total_ns);
                        used_total = used_total.saturating_add(self.dd_solver.nodes());
                        if !self.dd_solver.aborted() && !ok {
                            return (true, used_total, dd_mr);
                        }
                    }
                }
            }
        }
        // If `state` is a native two-branch conditional union, also test Branch 2 (both polarities
        // when `dual_polarity` is enabled) so moves failing on either branch are refuted in <0.2ms.
        let rem_b = if dual_polarity {
            node_budget
        } else {
            node_budget.saturating_sub(used_total)
        };
        if rem_b >= 256 && state.has_cond() {
            let mut cond_first: Option<([SuitMask; 4], [SuitMask; 4])> = None;
            if let Some((e_hand, w_hand)) = Self::extract_cond_witness(state, ctx, false) {
                cond_first = Some((e_hand, w_hand));
                let dd_state = DdState::from_concrete(state, ctx, e_hand, w_hand);
                self.dd_solver.reset_search_limits(Some(rem_b));
                let (ok, _, dd_mr) = self.dd_solver.can_make_full(&dd_state, target_total_ns);
                used_total = used_total.saturating_add(self.dd_solver.nodes());
                if !self.dd_solver.aborted() && !ok {
                    return (true, used_total, dd_mr);
                }
            }
            if dual_polarity {
                if let Some((eh, wh)) = Self::extract_cond_witness(state, ctx, true) {
                    if cond_first != Some((eh, wh)) {
                        let dd_state = DdState::from_concrete(state, ctx, eh, wh);
                        self.dd_solver.reset_search_limits(Some(rem_b));
                        let (ok, _, dd_mr) =
                            self.dd_solver.can_make_full(&dd_state, target_total_ns);
                        used_total = used_total.saturating_add(self.dd_solver.nodes());
                        if !self.dd_solver.aborted() && !ok {
                            return (true, used_total, dd_mr);
                        }
                    }
                }
            }
        }
        (false, used_total, [0; 4])
    }

    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    pub fn aborted(&self) -> bool {
        self.aborted
    }

    /// Zero-window alpha-beta search returning `(can_ns_make_target, best_move_for_current_player)`.
    pub fn can_make(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
    ) -> (bool, Option<Card>) {
        // Fast concrete DD witness pre-check + fair root-move slicing on deep symbolic roots:
        // 1. If ANY sampled concrete witness fails DD, `can_make` is 100%-soundly `false` in ~1ms!
        // 2. If `max_nodes` is set on a declarer lead with `rem >= 6`, prune any root move that
        //    fails DD on a concrete witness (~1ms each) and allocate escalating fair node slices
        //    across surviving moves so Move #1 (e.g. `♠9`) can NEVER starve a fast winning move
        //    in a later suit (e.g. `♣7`)!
        let rem = state.remaining_tricks_ctx(ctx);
        self.root_rem = rem;
        self.root_target = target_total_ns;
        self.last_hint_restricted = false;
        // Fast root concrete DD witness pre-check for `follow_hints_only`: runs on 2-branch native
        // conditional unions and when `commit_empty_follow_hints` is active (e.g. external
        // multi-target fixed-strategy evaluation), avoiding redundant DD work in Phase A sweeps
        // that already ran `phase_a_dd_loss`.
        if self.follow_hints_only
            && self.config.use_quick_tricks
            && (state.has_cond() || self.commit_empty_follow_hints)
            && rem >= 5
            && state.tricks_ns < target_total_ns
            && state.tricks_ns + rem >= target_total_ns
        {
            let dd_cap = self
                .config
                .max_nodes
                .map(|m| (m.saturating_sub(self.nodes) / 4).min(8_000))
                .unwrap_or(8_000);
            if dd_cap >= 512 {
                let (dead, used) = self.dd_witness_fails(state, ctx, target_total_ns, dd_cap);
                self.nodes = self.nodes.saturating_add(used);
                if dead {
                    return (false, None);
                }
            }
        }
        if !self.follow_hints_only
            && self.config.use_quick_tricks
            && rem >= 6
            && state.floating != [0; 4]
            && state.tricks_ns < target_total_ns
            && state.tricks_ns + rem >= target_total_ns
        {
            let w_cap = self
                .config
                .max_nodes
                .map(|m| (m / 8).clamp(2_000, 25_000))
                .unwrap_or(25_000);
            let mut witnesses: Vec<DdState> = Vec::new();
            let mut root_w_mv: Option<Card> = None;
            let sh_ids = select_diverse_shapes(state, ctx, 2);
            let mut first_w_hands: Option<([SuitMask; 4], [SuitMask; 4])> = None;
            for (wi, &sid) in sh_ids.iter().enumerate() {
                if let Some((ew, ww)) = state.extract_witness_for_shape(ctx, sid) {
                    if wi == 0 {
                        first_w_hands = Some((ew, ww));
                    }
                    let dd = DdState::from_concrete(state, ctx, ew, ww);
                    self.dd_solver.reset_search_limits(Some(w_cap));
                    let (w_ok, w_mv, _) = self.dd_solver.can_make_full(&dd, target_total_ns);
                    if !self.dd_solver.aborted() {
                        if !w_ok {
                            return (false, None);
                        }
                        if wi == 0 {
                            root_w_mv = w_mv;
                        }
                        witnesses.push(dd);
                    }
                }
            }
            // Fast opposite-polarity root soundness filter (`high_to_east`): refutes mixed roots
            // whose offside floating honors sit in East in ~0.1ms instead of full symbolic search.
            if !state.has_cond() {
                if let Some(&sid0) = sh_ids.first() {
                    if let Some((eh, wh)) =
                        state.extract_witness_for_shape_polarity(ctx, sid0, true)
                    {
                        if first_w_hands != Some((eh, wh)) {
                            let dd = DdState::from_concrete(state, ctx, eh, wh);
                            self.dd_solver
                                .reset_search_limits(Some((w_cap / 2).max(2_000)));
                            let (w_ok, _, _) =
                                self.dd_solver.can_make_full(&dd, target_total_ns);
                            if !self.dd_solver.aborted() {
                                if !w_ok {
                                    return (false, None);
                                }
                                let high_slack_r = target_total_ns
                                    .saturating_sub(state.tricks_ns)
                                    .saturating_add(2)
                                    <= rem;
                                if self.dd_solver.nodes() <= 4_000
                                    && ((ctx.trump.is_none() && high_slack_r)
                                        || self.config.max_nodes.map_or(true, |m| m >= 350_000))
                                {
                                    witnesses.push(dd);
                                }
                            }
                        }
                    }
                }
            }
            // Also include a concrete witness from `cond_shapes` when solving a native
            // conditional union, so root moves that fail the conditional branch are pruned!
            if let Some((ew, ww)) = Self::extract_cond_witness(state, ctx, false) {
                let dd = DdState::from_concrete(state, ctx, ew, ww);
                self.dd_solver.reset_search_limits(Some(w_cap));
                let (w_ok, _, _) = self.dd_solver.can_make_full(&dd, target_total_ns);
                if !self.dd_solver.aborted() {
                    if !w_ok {
                        return (false, None);
                    }
                    witnesses.push(dd);
                }
            }
            // Stage speculative DD-witness PV hints inside a transaction that is ALWAYS rolled
            // back before committing the actual proven SD `pending_hints` (or returning false /
            // aborting), so rejected double-dummy finesses and failed probes never pollute
            // `hint_tt` while still guiding move ordering during this `can_make` search!
            let mut dd_pv_tx: Option<(usize, usize)> = None;
            if let (Some(dd0), Some(w_mv)) = (witnesses.first().copied(), root_w_mv) {
                if state.current_player().is_declarer_side() {
                    dd_pv_tx = Some(self.begin_hint_tx());
                    self.seed_dd_pv_walk(*state, dd0, Some(w_mv), 12, 500, ctx, target_total_ns);
                }
            }

            // Fair escalating root-move slicing when `max_nodes` is bounded on declarer's turn.
            if state.current_player().is_declarer_side() {
                if let Some(total_limit) = self.config.max_nodes {
                    if total_limit >= 60_000 {
                        let mut moves = Vec::new();
                        state.legal_moves_equiv(ctx, &mut moves);
                        if moves.len() > 1 {
                            // Order root moves before slicing so master/entry leads and cheap
                            // follow-suit plays run before random losers, then promote any hint.
                            let rply = ((state.tricks_played as usize) * 4
                                + (state.trick_len as usize))
                                .min(51);
                            self.order_moves(state, ctx, rply, None, &mut moves);
                            let rkey = public_strategy_key(state, ctx.trump);
                            if let Some(h) = self
                                .probe_strategy_hint_key(rkey)
                                .or_else(|| self.probe_coarse_hint_key(rkey))
                            {
                                if let Some(pos) = moves.iter().position(|&c| c == h) {
                                    let hc = moves.remove(pos);
                                    moves.insert(0, hc);
                                }
                            }
                            // 100%-sound concrete witness pruning of losing root moves.
                            if !witnesses.is_empty() {
                                let mv_cap = 8_000u64;
                                moves.retain(|&c| {
                                    for dd in &witnesses {
                                        if let Some(child_dd) = dd.apply_move(c) {
                                            self.dd_solver.reset_search_limits(Some(mv_cap));
                                            let (m_ok, _, _) = self
                                                .dd_solver
                                                .can_make_full(&child_dd, target_total_ns);
                                            if !self.dd_solver.aborted() && !m_ok {
                                                return false;
                                            }
                                        }
                                    }
                                    true
                                });
                            }
                            if moves.is_empty() {
                                if let Some(tx) = dd_pv_tx {
                                    self.finish_hint_tx(tx, false);
                                }
                                self.aborted = false;
                                return (false, None);
                            }
                            let mut active = moves;
                            let mut slice = (total_limit / (active.len() as u64 * 2).max(2))
                                .clamp(15_000, 120_000);
                            while !active.is_empty() && self.nodes < total_limit {
                                let mut next_active = Vec::new();
                                for &c in &active {
                                    let rem_b = total_limit.saturating_sub(self.nodes);
                                    if rem_b == 0 {
                                        next_active.push(c);
                                        continue;
                                    }
                                    let Some(child) = state.apply_move(ctx, c) else {
                                        continue;
                                    };
                                    let child_cap = slice.min(rem_b);
                                    self.pending_hints.clear();
                                    self.config.max_nodes = Some(self.nodes.saturating_add(child_cap));
                                    self.aborted = false;
                                    let (ok, _, _, _) =
                                        self.can_make_inner(&child, ctx, target_total_ns);
                                    self.config.max_nodes = Some(total_limit);
                                    if !self.aborted && ok {
                                        if let Some(tx) = dd_pv_tx {
                                            self.finish_hint_tx(tx, false);
                                        }
                                        for i in 0..self.pending_hints.len() {
                                            let (k, card) = self.pending_hints[i];
                                            self.write_hint_slot(k, card);
                                        }
                                        self.pending_hints.clear();
                                        self.record_strategy_hint(state, ctx.trump, c);
                                        return (true, Some(c));
                                    }
                                    self.pending_hints.clear();
                                    if self.aborted {
                                        next_active.push(c);
                                    }
                                }
                                active = next_active;
                                if active.is_empty() {
                                    if let Some(tx) = dd_pv_tx {
                                        self.finish_hint_tx(tx, false);
                                    }
                                    self.aborted = false;
                                    return (false, None);
                                }
                                slice = slice.saturating_mul(2);
                            }
                            if let Some(tx) = dd_pv_tx {
                                self.finish_hint_tx(tx, false);
                            }
                            self.aborted = true;
                            return (false, None);
                        }
                    }
                }
            }
            self.pending_hints.clear();
            let (ok, mv, _, restr) = self.can_make_inner(state, ctx, target_total_ns);
            self.last_hint_restricted = restr;
            if let Some(tx) = dd_pv_tx {
                self.finish_hint_tx(tx, false);
            }
            if !self.aborted && ok {
                if !self.follow_hints_only {
                    for i in 0..self.pending_hints.len() {
                        let (k, card) = self.pending_hints[i];
                        self.write_hint_slot(k, card);
                    }
                } else if self.commit_empty_follow_hints {
                    for i in 0..self.pending_hints.len() {
                        let (k, card) = self.pending_hints[i];
                        self.write_hint_slot_if_empty(k, card);
                    }
                }
            }
            self.pending_hints.clear();
            let legal_mv = mv.filter(|&c| state.apply_move(ctx, c).is_some());
            return (ok, legal_mv);
        }
        self.pending_hints.clear();
        let strict_tt_mark = self.strict_tt_undo.len();
        let strict_g_mark = self.strict_guard.as_ref().map(|g| g.marks());
        let (ok, mv, _, restr) = self.can_make_inner(state, ctx, target_total_ns);
        self.last_hint_restricted = restr;
        if self.follow_hints_only && self.strict_follow_no_pos_shortcuts {
            let won = !self.aborted && ok;
            if won {
                self.strict_tt_undo.truncate(strict_tt_mark);
            } else {
                self.rollback_strict_tt_to(strict_tt_mark);
            }
            if let (Some(g), Some(gm)) = (self.strict_guard.as_mut(), strict_g_mark) {
                g.finish(gm, won, true);
            }
        }
        if !self.aborted && ok {
            if !self.follow_hints_only {
                for i in 0..self.pending_hints.len() {
                    let (k, card) = self.pending_hints[i];
                    self.write_hint_slot(k, card);
                }
            } else if self.commit_empty_follow_hints {
                for i in 0..self.pending_hints.len() {
                    let (k, card) = self.pending_hints[i];
                    self.write_hint_slot_if_empty(k, card);
                }
            }
        }
        self.pending_hints.clear();
        let legal_mv = mv.filter(|&c| state.apply_move(ctx, c).is_some());
        (ok, legal_mv)
    }

    /// Walks up to `max_plies` of concrete witness `cur_dd`'s double-dummy PV from `cur_st`,
    /// recording canonicalized declarer hints into the active speculative `hint_tt` transaction
    /// (always rolled back before `can_make` returns or commits proven SD hints).
    fn seed_dd_pv_walk(
        &mut self,
        mut cur_st: State,
        mut cur_dd: DdState,
        mut first_mv: Option<Card>,
        max_plies: usize,
        first_decl_cap: u64,
        ctx: &RootContext,
        target_total_ns: u8,
    ) {
        let mut decl_seen = false;
        for ply in 0..max_plies {
            let is_decl = cur_st.current_player().is_declarer_side();
            let mv = if ply == 0 && first_mv.is_some() {
                first_mv.take()
            } else if is_decl {
                let cap = if !decl_seen { first_decl_cap } else { 500 };
                self.dd_solver.reset_search_limits(Some(cap));
                let (p_ok, p_mv, _) = self.dd_solver.can_make_full(&cur_dd, target_total_ns);
                if self.dd_solver.aborted() || !p_ok {
                    break;
                }
                p_mv
            } else {
                let mut def_buf = MoveBuf::new();
                cur_st.legal_moves_equiv_buf(ctx, &mut def_buf);
                (&*def_buf)
                    .iter()
                    .copied()
                    .find(|&c| cur_dd.apply_move(c).is_some())
            };
            let Some(c) = mv else {
                break;
            };
            let (Some(mut nst), Some(mut ndd)) =
                (cur_st.apply_move(ctx, c), cur_dd.apply_move(c))
            else {
                break;
            };
            if is_decl {
                decl_seen = true;
                if let Some(existing) = self.probe_strategy_hint(&cur_st, ctx.trump) {
                    // Follow an already-seeded primary hint when crossing onto a secondary
                    // (e.g. conditional) witness walk so downstream public keys stay aligned.
                    if existing != c {
                        if let (Some(est), Some(edd)) =
                            (cur_st.apply_move(ctx, existing), cur_dd.apply_move(existing))
                        {
                            nst = est;
                            ndd = edd;
                        }
                    }
                } else {
                    // Canonicalize non-beating follow-suit cards and 4th-hand winners in the
                    // speculative DD PV to the cheapest equivalent play so DD witness ordering
                    // never biases `can_make` toward gratuitous honor dumps under higher cards.
                    let mut hint_c = c;
                    let mut cheap_duck = false;
                    if cur_st.trick_len > 0 {
                        let led = cur_st.trick_cards[0].suit();
                        if c.suit() == led {
                            let (win_p, best_c) = current_trick_best(&cur_st, ctx.trump);
                            let partner_wins = win_p == cur_st.current_player().partner();
                            let hand_s =
                                cur_st.ns_cards[cur_st.current_player().ns_index()][led.index()];
                            let beats = card_beats(c, best_c, led, ctx.trump);
                            if !beats || (cur_st.trick_len == 3 && partner_wins) {
                                hint_c = Card::new(led, hand_s.trailing_zeros() as u8);
                                cheap_duck = true;
                            } else if cur_st.trick_len == 3 && beats && !partner_wins {
                                let higher =
                                    if Some(led) == ctx.trump || Some(best_c.suit()) != ctx.trump {
                                        hand_s & !((1u16 << (best_c.rank() + 1)) - 1)
                                    } else {
                                        0
                                    };
                                if higher != 0 {
                                    hint_c = Card::new(led, higher.trailing_zeros() as u8);
                                }
                            }
                        }
                    }
                    self.record_strategy_hint(&cur_st, ctx.trump, hint_c);
                    if cheap_duck && hint_c != c {
                        if let (Some(hst), Some(hdd)) =
                            (cur_st.apply_move(ctx, hint_c), cur_dd.apply_move(hint_c))
                        {
                            nst = hst;
                            ndd = hdd;
                        }
                    }
                }
            }
            cur_st = nst;
            cur_dd = ndd;
        }
    }

    /// Fast 100%-sound fixed-strategy verifier: restricts declarer to the proven winning move
    /// in `hint_tt` whenever a legal hint exists (branching factor = 1), falling back to full
    /// declarer search only after defender play leaves the hinted envelope.
    /// Never writes negative/failed bounds to `self.tt`.
    pub fn can_make_following_hints(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
    ) -> bool {
        let prev = self.follow_hints_only;
        self.follow_hints_only = true;
        let (ok, _) = self.can_make(state, ctx, target_total_ns);
        self.follow_hints_only = prev;
        !self.aborted && ok
    }

    /// Returns `true` iff the preceding `can_make_following_hints` call pruned any legal declarer
    /// alternative via `hint_tt`. When `false` and `!self.aborted()`, a `false` return is an exact
    /// unconditional minimax refutation (no second unguided `can_make` pass needed).
    #[inline]
    pub(crate) fn last_hint_restricted(&self) -> bool {
        self.last_hint_restricted
    }

    /// Enables strict zero-fusion multi-rung profiling over public shape hull `hull` with initial
    /// locked strategy `hints`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn enable_strict_profile(
        &mut self,
        hull: crate::types::ShapeSet,
        hints: &[(u64, Card)],
    ) {
        self.strict_follow_no_pos_shortcuts = true;
        self.commit_empty_follow_hints = true;
        self.apply_hint_slice(hints);
        let mut guard = StrictProfileGuard::new(hull);
        for &(k, _) in hints {
            guard.record_hint(k, false);
        }
        self.strict_guard = Some(Box::new(guard));
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn snapshot_strict_profile(&self) -> Option<(Vec<(u64, Card)>, StrictGuardSnapshot)> {
        let g = self.strict_guard.as_deref()?;
        Some((self.hints.active_entries(), g.snapshot()))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn load_read_only_strict_profile(
        &mut self,
        hints: &[(u64, Card)],
        snap: &StrictGuardSnapshot,
    ) {
        self.strict_follow_no_pos_shortcuts = true;
        self.commit_empty_follow_hints = false;
        self.hints.load_entries(hints);
        self.strict_guard = Some(Box::new(StrictProfileGuard::from_read_only_snapshot(snap)));
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn reset_read_only_strict_guard(&mut self, snap: &StrictGuardSnapshot) {
        if let Some(g) = self.strict_guard.as_mut() {
            g.ro_log.clear();
            if g.qt_exact.len() != snap.qt_exact.len() {
                g.qt_exact.clone_from(&snap.qt_exact);
                g.qt_root_ns.clone_from(&snap.qt_root_ns);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn take_read_only_qt_log(&mut self) -> Vec<QtCommitRecord> {
        self.strict_guard
            .as_mut()
            .map_or_else(Vec::new, |g| std::mem::take(&mut g.ro_log))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn merge_read_only_qt_log(&mut self, recs: &[QtCommitRecord]) -> bool {
        self.strict_guard
            .as_mut()
            .is_some_and(|g| g.try_merge_ro_records(recs))
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn strict_profile_qt_exact(
        &self,
    ) -> Option<(&FastHashMap<u64, u8>, crate::types::ShapeSet)> {
        self.strict_guard.as_deref().map(|g| (&g.qt_exact, g.hull))
    }

    #[inline]
    pub(crate) fn use_quick_tricks(&self) -> bool {
        self.config.use_quick_tricks
    }

    /// Recursive zero-window alpha-beta search with DDS-style winning-ranks propagation.
    ///
    /// Returns `(can_ns_make_target, best_move, min_rank, hint_restricted)` where `min_rank[s]` is
    /// the lowest absolute rank (`0..=12`) in suit `s` that mattered in the proof (or `13` if no
    /// card in suit `s` mattered), and `hint_restricted` is `true` iff a `false` outcome pruned at
    /// least one legal declarer alternative under `follow_hints_only`. Any `false` subtree with
    /// `!hint_restricted` writes exact unconditional negative bounds into `self.tt` even while
    /// `follow_hints_only` is active.
    fn can_make_inner(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
    ) -> (bool, Option<Card>, [u8; 4], bool) {
        // Instant bounds check (before node counting).
        if state.tricks_ns >= target_total_ns {
            return (true, None, [13; 4], false);
        }
        let rem = state.remaining_tricks_ctx(ctx);
        if state.tricks_ns + rem < target_total_ns {
            return (false, None, [13; 4], false);
        }

        if self.aborted {
            return (false, None, [0; 4], true);
        }
        self.nodes += 1;
        if let Some(limit) = self.config.max_nodes {
            if self.nodes > limit {
                self.aborted = true;
                return (false, None, [0; 4], true);
            }
        }

        // Direct O(1) last-trick evaluator (`rem == 1`, `need_rem == 1`): every hand has 1 card,
        // avoiding 4 plies of 168-byte `State` copies, move generation, and forced-pin scans.
        if state.trick_len == 0 && rem == 1 && !state.has_cond() {
            let (ok, mv, mr) = eval_last_trick_symbolic(state, ctx);
            return (ok, mv, mr, false);
        }

        let strict_follow = self.follow_hints_only && self.strict_follow_no_pos_shortcuts;

        // Fast concrete-leaf handoff: when `state.floating == [0; 4]`, there is a unique
        // concrete layout `(state.pinned_e, state.pinned_w)`, so Sure Tricks == Double-Dummy.
        // Delegate directly to `DdSolver` (zero-alloc, Haglund Partition TT, 50x faster).
        // Under `strict_follow`, only exact DD refutations (`!ok`) may cut off.
        if self.config.use_quick_tricks && state.floating == [0; 4] && !state.has_cond() {
            let dd = DdState::from_concrete(state, ctx, state.pinned_e, state.pinned_w);
            let rem_budget = self
                .config
                .max_nodes
                .map(|limit| limit.saturating_sub(self.nodes).max(1));
            self.dd_solver.reset_search_limits(rem_budget);
            let (ok, mv, mr) = self.dd_solver.can_make_full(&dd, target_total_ns);
            self.nodes = self.nodes.saturating_add(self.dd_solver.nodes());
            if self.dd_solver.aborted() {
                self.aborted = true;
                return (false, None, [0; 4], true);
            }
            if !strict_follow || !ok {
                return (ok, mv, mr, false);
            }
        }

        let need_rem = target_total_ns - state.tricks_ns;
        let mut tt_info: Option<(u64, u64, [u64; 4], [u16; 4])> = None;
        let mut tt_best: Option<Card> = None;

        if state.trick_len == 0 {
            // Instant O(1) exact loss cutoffs before TT/move-gen:
            // 1. Trump contracts: a defender is guaranteed >= `need_ew` trump tricks by sheer
            //    trump-length excess over `|N[t]| + |S[t]|` (rank-free `mr = [13; 4]`) or by top
            //    master trumps strictly above all remaining NS trumps.
            // 2. Declarer lead with `need_rem == rem`: opponents hold the master in every leadable
            //    suit (with no partner ruff), so trick 1 is unavoidably lost.
            if self.config.use_quick_tricks && rem >= 2 {
                let need_ew = rem - need_rem + 1;
                if let Some(mr) = opp_trump_tricks_refute(state, ctx, need_ew) {
                    return (false, None, mr, false);
                }
                if need_rem == rem && state.lead.is_declarer_side() {
                    if let Some(mr) = declarer_must_lose_first_trick(state, ctx) {
                        return (false, None, mr, false);
                    }
                }
            }

            if rem >= 3 {
                let ns_len = [
                    [
                        state.ns_cards[0][0].count_ones() as u8,
                        state.ns_cards[0][1].count_ones() as u8,
                        state.ns_cards[0][2].count_ones() as u8,
                        state.ns_cards[0][3].count_ones() as u8,
                    ],
                    [
                        state.ns_cards[1][0].count_ones() as u8,
                        state.ns_cards[1][1].count_ones() as u8,
                        state.ns_cards[1][2].count_ones() as u8,
                        state.ns_cards[1][3].count_ones() as u8,
                    ],
                ];
                let pe_len = [
                    state.pinned_e[0].count_ones() as u8,
                    state.pinned_e[1].count_ones() as u8,
                    state.pinned_e[2].count_ones() as u8,
                    state.pinned_e[3].count_ones() as u8,
                ];
                let pw_len = [
                    state.pinned_w[0].count_ones() as u8,
                    state.pinned_w[1].count_ones() as u8,
                    state.pinned_w[2].count_ones() as u8,
                    state.pinned_w[3].count_ones() as u8,
                ];
                let fl_len = [
                    state.floating[0].count_ones() as u8,
                    state.floating[1].count_ones() as u8,
                    state.floating[2].count_ones() as u8,
                    state.floating[3].count_ones() as u8,
                ];

                let mut key = compute_bucket_hash(
                    state.lead,
                    &ns_len,
                    &pe_len,
                    &pw_len,
                    &fl_len,
                    &state.played_e,
                    &state.valid_shapes,
                );
                if state.has_cond() {
                    key ^= hash_cond_state(
                        &state.cond_shapes,
                        &state.alt_e,
                        &state.alt_w,
                        &state.cond_e,
                        &state.cond_w,
                    );
                    if key == 0 {
                        key = 1;
                    }
                }
                let neg_key = key;
                if strict_follow {
                    key = key.rotate_left(17) ^ public_strategy_key(state, ctx.trump);
                    if key == 0 {
                        key = 1;
                    }
                }
                let (rel_owners, live) = encode_rel_owners_with_cond(
                    &state.ns_cards,
                    &state.pinned_e,
                    &state.pinned_w,
                    &state.floating,
                    state.has_cond(),
                    &state.alt_e,
                    &state.alt_w,
                    &state.cond_e,
                    &state.cond_w,
                );

                // Under `strict_follow`, unconditional (`!restr`) negative entries live under the
                // rank-isomorphic `neg_key` (full cross-history `PartitionTT` reuse!), while
                // strategy-bound positive entries live under public-key-tagged `key`.
                if strict_follow && self.tt.probe_proven_loss(neg_key, &rel_owners, need_rem) {
                    return (false, None, [0; 4], false);
                }
                let probe = self.tt.probe(key, &rel_owners, need_rem);
                if let Some((can, best, hit_rel_k)) = probe.cutoff {
                    if can
                        && !strict_follow
                        && state.lead.is_declarer_side()
                        && (!self.follow_hints_only || self.commit_empty_follow_hints)
                    {
                        if let Some(c) = best {
                            // Partition-TT hits may come from rank-isomorphic positions; only
                            // record `c` as a public strategy hint if `c` is actually in leader's hand.
                            if (state.ns_cards[state.lead.ns_index()][c.suit_idx()] & c.bit()) != 0
                            {
                                self.pending_hints
                                    .push((public_strategy_key(state, ctx.trump), c));
                            }
                        }
                    }
                    let hit_min_rank = rel_k_to_min_rank(&hit_rel_k, &live);
                    return (can, best, hit_min_rank, false);
                }
                tt_best = probe.best_move;
                tt_info = Some((key, neg_key, rel_owners, live));
            }

            if self.config.use_quick_tricks && rem >= 2 {
                if state.lead.is_declarer_side() {
                    if !strict_follow {
                        if let Some(mr) =
                            quick_tricks::quick_tricks_ns_makes(state, ctx, need_rem)
                        {
                            return (true, None, mr, false);
                        }
                    } else if self.strict_guard.is_some()
                        && self.probe_strategy_hint(state, ctx.trump).is_none()
                    {
                        let q_win = self
                            .strict_guard
                            .as_mut()
                            .map_or(0, |g| g.try_commit_qt_cashout(state, ctx, need_rem));
                        if q_win >= need_rem {
                            if let Some((key, _, rel_owners, live)) = tt_info {
                                self.store_pos_tt(
                                    true,
                                    state,
                                    key,
                                    &rel_owners,
                                    &live,
                                    &[0; 4],
                                    q_win.min(rem),
                                    rem,
                                    None,
                                );
                            }
                            return (true, None, [0; 4], false);
                        }
                    }
                    if rem >= 3 && need_rem < rem {
                        if let Some(mr) =
                            quick_tricks::ew_stop_cashout_with_ranks(state, ctx, need_rem)
                        {
                            if let Some((_, neg_key, rel_owners, live)) = tt_info {
                                let rel_k = min_rank_to_rel_k(&mr, &live);
                                self.tt
                                    .store(neg_key, &rel_owners, rel_k, 0, need_rem - 1, None, rem);
                            }
                            return (false, None, mr, false);
                        }
                    }
                } else {
                    let need_ew = rem - need_rem + 1;
                    if let Some(mr) =
                        quick_tricks::quick_tricks_ew_makes(state, ctx, need_ew)
                    {
                        return (false, None, mr, false);
                    }
                    if rem >= 3 && !strict_follow {
                        if let Some(mr) =
                            quick_tricks::ns_stop_cashout_with_ranks(state, ctx, need_rem)
                        {
                            if let Some((key, _, rel_owners, live)) = tt_info {
                                let rel_k = min_rank_to_rel_k(&mr, &live);
                                self.tt
                                    .store(key, &rel_owners, rel_k, need_rem, rem, None, rem);
                            }
                            return (true, None, mr, false);
                        }
                    }
                }
            }
        }

        let player = state.current_player();
        let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
        // Fast path for forced single-card follow (~40% of mid-trick nodes): zero strategy-key
        // hashing, hint lookup, `MoveBuf`/`run_bounds` stack init, move generation, or ordering.
        if state.trick_len > 0 {
            let ls = state.trick_cards[0].suit_idx();
            if player.is_declarer_side() {
                let m = state.ns_cards[player.ns_index()][ls];
                if m != 0 && (m & (m - 1)) == 0 {
                    let c = Card::new(Suit::from_usize(ls), m.trailing_zeros() as u8);
                    let next = state.apply_declarer_card_unchecked(ctx, c);
                    let (ok, _, mut child_mr, child_restr) =
                        self.can_make_inner(&next, ctx, target_total_ns);
                    if self.aborted {
                        return (false, None, [0; 4], true);
                    }
                    if state.trick_len == 3 {
                        update_trick_min_rank(state.lead, &next, &mut child_mr);
                    }
                    if ok {
                        self.record_killer(ply, player.index(), c);
                        return (true, Some(c), child_mr, false);
                    }
                    return (false, None, child_mr, child_restr);
                }
            } else if !state.has_cond() && state.floating[ls] == 0 {
                let is_east = player == Player::East;
                let m = if is_east {
                    state.pinned_e[ls]
                } else {
                    state.pinned_w[ls]
                };
                if m != 0 && (m & (m - 1)) == 0 {
                    let c = Card::new(Suit::from_usize(ls), m.trailing_zeros() as u8);
                    let next = state.apply_defender_pinned_follow_unchecked(ctx, c, is_east);
                    let (ok, _, mut child_mr, child_restr) =
                        self.can_make_inner(&next, ctx, target_total_ns);
                    if self.aborted {
                        return (false, None, [0; 4], true);
                    }
                    if state.trick_len == 3 {
                        update_trick_min_rank(state.lead, &next, &mut child_mr);
                    }
                    if !ok {
                        self.record_killer(ply, player.index(), c);
                        return (false, Some(c), child_mr, child_restr);
                    }
                    return (true, None, child_mr, false);
                }
            }
        }
        let mut decl_key: Option<u64> = None;
        let decl_hint = if player.is_declarer_side() && !self.hints.is_empty() {
            let k = public_strategy_key(state, ctx.trump);
            decl_key = Some(k);
            self.probe_strategy_hint_key(k)
        } else {
            None
        };

        // Direct fast path under `follow_hints_only` when declarer has a legal hinted card: skip
        // `MoveBuf`, 104-byte `run_bounds` zeroing, `order_moves`, and the OR-node ID loop.
        if self.follow_hints_only {
            if let Some(h) = decl_hint {
                let hand = state.ns_cards[player.ns_index()];
                let hs = h.suit_idx();
                let led = state.led_suit();
                if (hand[hs] & h.bit()) != 0
                    && led.is_none_or(|ls| ls.index() == hs || hand[ls.index()] == 0)
                {
                    let legal_cnt = match led {
                        Some(ls) if hand[ls.index()] != 0 => hand[ls.index()].count_ones(),
                        _ => {
                            hand[0].count_ones()
                                + hand[1].count_ones()
                                + hand[2].count_ones()
                                + hand[3].count_ones()
                        }
                    };
                    let next = state.apply_declarer_card_unchecked(ctx, h);
                    if state.has_cond()
                        && self.config.use_quick_tricks
                        && rem >= 5
                        && rem.saturating_add(2) >= self.root_rem
                        && next.has_cond()
                        && next.tricks_ns < target_total_ns
                    {
                        let dd_cap = self
                            .config
                            .max_nodes
                            .map(|m| (m.saturating_sub(self.nodes) / 4).min(8_000))
                            .unwrap_or(8_000);
                        if dd_cap >= 512 {
                            let (dead, used) =
                                self.dd_witness_fails(&next, ctx, target_total_ns, dd_cap);
                            self.nodes = self.nodes.saturating_add(used);
                            if self.config.max_nodes.is_some_and(|lim| self.nodes > lim) {
                                self.aborted = true;
                                return (false, None, [0; 4], true);
                            }
                            if dead {
                                let restr = legal_cnt > 1;
                                if !restr {
                                    if let Some((_, neg_key, rel_owners, live)) = tt_info {
                                        let rel_k = min_rank_to_rel_k(&[0; 4], &live);
                                        self.tt.store(
                                            neg_key,
                                            &rel_owners,
                                            rel_k,
                                            0,
                                            need_rem - 1,
                                            None,
                                            rem,
                                        );
                                    }
                                }
                                return (false, None, [0; 4], restr);
                            }
                        }
                    }
                    let hint_mark = self.pending_hints.len();
                    let (ok, _, mut child_mr, child_restr) =
                        self.can_make_inner(&next, ctx, target_total_ns);
                    if self.aborted {
                        self.pending_hints.truncate(hint_mark);
                        return (false, None, [0; 4], true);
                    }
                    if state.trick_len == 3 {
                        update_trick_min_rank(state.lead, &next, &mut child_mr);
                    }
                    if ok {
                        self.record_killer(ply, player.index(), h);
                        if let Some((key, _, rel_owners, live)) = tt_info {
                            self.store_pos_tt(
                                strict_follow,
                                state,
                                key,
                                &rel_owners,
                                &live,
                                &child_mr,
                                need_rem,
                                rem,
                                Some(h),
                            );
                        }
                        return (true, Some(h), child_mr, false);
                    }
                    self.pending_hints.truncate(hint_mark);
                    let restr = (legal_cnt > 1) | child_restr;
                    if !restr {
                        if let Some((_, neg_key, rel_owners, live)) = tt_info {
                            let rel_k = min_rank_to_rel_k(&child_mr, &live);
                            self.tt
                                .store(neg_key, &rel_owners, rel_k, 0, need_rem - 1, None, rem);
                        }
                    }
                    return (false, None, child_mr, restr);
                }
            }
        }

        let mut moves = MoveBuf::new();
        let mut run_bounds = [(0u8, 0u8); 52];
        state.legal_moves_equiv_with_runs(ctx, &mut moves, &mut run_bounds);
        if moves.is_empty() {
            return (player.is_defender(), None, [0; 4], false);
        }
        let allow_sib_prune =
            self.config.use_quick_tricks && !self.follow_hints_only && moves.len() >= 2;
        let mut eager_best_clamp: Option<(usize, u8)> = None;
        let mid_sib_info = if allow_sib_prune && state.trick_len > 0 {
            let led_suit = state.trick_cards[0].suit();
            let (winner, best_card) = current_trick_best(state, ctx.trump);
            let partner_winning = winner == player.partner();
            let tl = state.trick_len;
            let best_s = best_card.suit_idx();
            let best_s_multi = tl == 3
                && ((state.trick_cards[0].suit_idx() == best_s) as u8
                    + (state.trick_cards[1].suit_idx() == best_s) as u8
                    + (state.trick_cards[2].suit_idx() == best_s) as u8)
                    >= 2;
            // Eager 100% rank-free (`min_rank = [13; 4]`) zero-slack pruning when partner is void
            // in suit `s` (`p_hand[s] == 0`) and `s != best_card.suit()` (or 4th-hand winning):
            // drops strictly dominated higher cards before killer ordering without ever tightening
            // any idle-suit PartitionTT `min_rank` bound. When dropping an immediate 4th-hand
            // off-suit loss (`!beats && !partner_winning && ms != best_s`), preserve the exact
            // `update_trick_min_rank` clamp if `trick_cards[0..3]` already has >= 2 cards in `best_s`.
            if player.is_declarer_side() && need_rem.saturating_add(1) >= rem {
                let p_hand = state.ns_cards[1 - player.ns_index()];
                let zs_now = need_rem == rem;
                if zs_now || (tl == 3 && !partner_winning) {
                    let mut seen = [[false; 4]; 2];
                    let mut keep = [true; 32];
                    let n = moves.len();
                    let mut kept = 0usize;
                    let mut clamp_best = false;
                    for i in (0..n).rev() {
                        let mc = moves[i];
                        let ms = mc.suit_idx();
                        let beats = card_beats(mc, best_card, led_suit, ctx.trump);
                        let cat_opt = if zs_now {
                            if tl == 3 {
                                if !beats && !partner_winning && ms != best_s {
                                    clamp_best |= best_s_multi;
                                    keep[i] = false;
                                    continue;
                                }
                                ((beats || partner_winning) && (ms != best_s || beats))
                                    .then_some(beats as usize)
                            } else {
                                (!beats && ms != best_s).then_some(0)
                            }
                        } else {
                            (!beats && ms != best_s).then_some(0)
                        };
                        if let Some(cat) = cat_opt {
                            if p_hand[ms] == 0 {
                                if seen[cat][ms] {
                                    keep[i] = false;
                                    continue;
                                }
                                seen[cat][ms] = true;
                            }
                        }
                        kept += 1;
                    }
                    if kept == 0 {
                        let mut mr = [13u8; 4];
                        if clamp_best {
                            mr[best_s] = best_card.rank();
                        }
                        return (false, None, mr, false);
                    }
                    if clamp_best {
                        eager_best_clamp = Some((best_s, best_card.rank()));
                    }
                    if kept < n {
                        let mut w = 0usize;
                        for i in 0..n {
                            if keep[i] {
                                moves[w] = moves[i];
                                w += 1;
                            }
                        }
                        moves.truncate(w);
                    }
                }
            }
            (moves.len() >= 2).then_some((led_suit, best_card, partner_winning, best_s_multi))
        } else {
            None
        };

        if tt_best.is_none() {
            tt_best = decl_hint.or_else(|| decl_key.and_then(|k| self.probe_coarse_hint_key(k)));
        }
        if moves.len() > 1 {
            self.order_moves(state, ctx, ply, tt_best, &mut moves);
        }

        if player.is_declarer_side() {
            if strict_follow {
                if let Some(g) = self.strict_guard.as_ref() {
                    // In read-only wave, only unique forced single-card moves (identical across
                    // all legal strategies, zero new strategy decisions) may proceed; any genuine
                    // unhinted choice stops immediately at branching factor 0!
                    if g.read_only {
                        let hand = state.ns_cards[player.ns_index()];
                        let n_legal = match state.led_suit() {
                            Some(ls) if hand[ls.index()] != 0 => hand[ls.index()].count_ones(),
                            _ => {
                                hand[0].count_ones()
                                    + hand[1].count_ones()
                                    + hand[2].count_ones()
                                    + hand[3].count_ones()
                            }
                        };
                        if n_legal > 1 {
                            return (false, None, [0; 4], true);
                        }
                    }
                    let tns = state.tricks_ns;
                    let tew = state.tricks_played.saturating_sub(tns);
                    let ltl = pack_lead_tl(state.lead, state.trick_len);
                    if g.is_qt_locked(tns, tew, ltl, &state.ns_cards) {
                        return (false, None, [0; 4], true);
                    }
                }
            }
            // OR node: first winning move cuts off.
            let mut acc_min_rank = [13u8; 4];
            if let Some((bs, br)) = eager_best_clamp {
                acc_min_rank[bs] = br;
            }
            let mut any_restricted = false;
            let p_hand = state.ns_cards[1 - player.ns_index()];
            let zero_slack_now = need_rem == rem;
            let one_slack_now = need_rem.saturating_add(1) == rem;
            let mut ref_mr = [[0u8; 4]; 2];
            let mut zs_lo = [[13u8; 4]; 2];
            let shallow_cond_dd = state.has_cond()
                && self.config.use_quick_tricks
                && rem >= 5
                && rem.saturating_add(2) >= self.root_rem
                && moves.len() >= 2;
            // Escalating fair node slices across sibling moves at shallow declarer OR-nodes
            // (both trick-start and shallow mid-trick win/duck or ruff/sluff choices) so one slow
            // branch never starves a fast winning sibling move. Preserves exact `min_rank`,
            // `any_restricted`, and hint rollback.
            let high_slack = need_rem.saturating_add(2) <= rem;
            let id_depth: u8 = if high_slack && rem >= 8 { 3 } else { 2 };
            let saved_limit = self.config.max_nodes;
            let use_id = self.config.use_quick_tricks
                && (state.trick_len == 0 || self.nodes == 1)
                && rem >= 5
                && rem.saturating_add(id_depth) >= self.root_rem
                && moves.len() >= 2
                && moves.len() <= 16
                && saved_limit.map_or(true, |lim| lim.saturating_sub(self.nodes) >= 16_384);
            let mut survived = [true; 16];
            let mut slice: u64 = if !use_id {
                u64::MAX
            } else if rem.saturating_add(1) >= self.root_rem {
                2_048
            } else {
                1_024
            };
            let mut first_pass = true;
            loop {
                let outer_rem =
                    saved_limit.map_or(u64::MAX, |lim| lim.saturating_sub(self.nodes));
                if use_id && outer_rem == 0 {
                    self.config.max_nodes = saved_limit;
                    self.aborted = true;
                    return (false, None, [0; 4], true);
                }
                let final_pass = !use_id || slice >= outer_rem;
                let mut any_aborted_pass = false;
                for (mi, &c) in (&*moves).iter().enumerate() {
                    if use_id && !survived[mi] {
                        continue;
                    }
                    if use_id {
                        if let Some(lim) = saved_limit {
                            if self.nodes >= lim {
                                any_aborted_pass = true;
                                break;
                            }
                        }
                    }
                    let mut sib_cat: Option<(usize, bool)> = None;
                    if let Some((led_suit, best_card, partner_winning, best_s_multi)) =
                        mid_sib_info
                    {
                        let cs = c.suit_idx();
                        let cr = c.rank();
                        let beats = card_beats(c, best_card, led_suit, ctx.trump);
                        if zero_slack_now && state.trick_len == 3 && !beats && !partner_winning {
                            // Immediate 0-node loss (`tricks_ns + rem' < target`) with exact
                            // `update_trick_min_rank` bound.
                            let best_s = best_card.suit_idx();
                            if cs == best_s || best_s_multi {
                                acc_min_rank[best_s] = acc_min_rank[best_s].min(best_card.rank());
                            }
                            if use_id {
                                survived[mi] = false;
                            }
                            continue;
                        }
                        let cat = beats as usize;
                        let (_, run_top) = run_bounds[c.0 as usize];
                        if run_top < ref_mr[cat][cs] {
                            if use_id {
                                survived[mi] = false;
                            }
                            continue;
                        }
                        let zs_ok = (!beats || state.trick_len == 3)
                            && (zero_slack_now
                                || (one_slack_now
                                    && state.trick_len == 3
                                    && !beats
                                    && !partner_winning));
                        if zs_ok {
                            let prev = zs_lo[cat][cs];
                            if prev < cr {
                                let between =
                                    ((1u16 << cr) - 1) & !(((1u16 << prev) << 1) - 1);
                                if (p_hand[cs] & between) == 0 {
                                    if p_hand[cs] != 0 {
                                        let clamp_r =
                                            if (p_hand[cs] & ((1u16 << prev) - 1)) != 0 {
                                                run_bounds
                                                    [Card::new(Suit::from_usize(cs), prev).0
                                                        as usize]
                                                    .0
                                            } else {
                                                cr
                                            };
                                        acc_min_rank[cs] = acc_min_rank[cs].min(clamp_r);
                                    }
                                    if cat == 0
                                        && state.trick_len < 3
                                        && cs == best_card.suit_idx()
                                    {
                                        acc_min_rank[cs] =
                                            acc_min_rank[cs].min(best_card.rank());
                                    }
                                    if use_id {
                                        survived[mi] = false;
                                    }
                                    continue;
                                }
                            }
                        }
                        sib_cat = Some((cat, zs_ok));
                    } else if allow_sib_prune && state.trick_len == 0 {
                        // Universal trick-start declarer witness-rank sibling pruning: once
                        // leading `c_1` in suit `s` fails with unrestricted witness
                        // `mr_1[s] > run_top(c_1)`, every sibling lead `c_2` in `s` with
                        // `run_top(c_2) < mr_1[s]` induces a rank-equivalent loss below `mr_1[s]`.
                        let cs = c.suit_idx();
                        let (_, run_top) = run_bounds[c.0 as usize];
                        if run_top < ref_mr[0][cs] {
                            if use_id {
                                survived[mi] = false;
                            }
                            continue;
                        }
                        sib_cat = Some((0, false));
                    }
                    let next = state.apply_declarer_card_unchecked(ctx, c);
                    // Exact concrete-witness pruning at shallow declarer OR-nodes:
                    // - First pass on 2-branch conditional unions (`has_cond()`): prunes moves
                    //   that fail double-dummy on either branch before symbolic search.
                    // - Escalated iterative-deepening passes (`slice == 8_192`/`16_384` or
                    //   `32_768`/`65_536`) on any unresolved floating state (`rem >= 6`): tests opposite-polarity concrete
                    //   witnesses (low-to-East and high-to-East, plus conditional branch) before
                    //   committing 8K..500K+ symbolic nodes to a losing tempo play or one-sided
                    //   unpinned finesse.
                    let cond_dd_now = first_pass && shallow_cond_dd && next.has_cond();
                    let dual_dd_now = !first_pass
                        && use_id
                        && (state.trick_len == 0 || self.nodes == 1)
                        && !self.follow_hints_only
                        && rem >= 6
                        && ((mi > 0 && (slice == 8_192 || slice == 16_384))
                            || ((mi == 0 || high_slack) && (slice == 32_768 || slice == 65_536)))
                        && (next.floating != [0; 4] || next.has_cond());
                    if (cond_dd_now || dual_dd_now) && next.tricks_ns < target_total_ns {
                        let max_dd = if dual_dd_now && high_slack && slice >= 32_768 {
                            32_000
                        } else if dual_dd_now {
                            12_000
                        } else {
                            8_000
                        };
                        let dd_cap = saved_limit
                            .map(|m| (m.saturating_sub(self.nodes) / 4).min(max_dd))
                            .unwrap_or(max_dd);
                        if dd_cap >= 512 {
                            let (dead, used, mut dd_mr) = self.dd_witness_fails_inner(
                                &next,
                                ctx,
                                target_total_ns,
                                dd_cap,
                                dual_dd_now,
                            );
                            let charge = if dual_dd_now {
                                (used / 8).max(1)
                            } else {
                                used
                            };
                            self.nodes = self.nodes.saturating_add(charge);
                            if let Some(limit) = saved_limit {
                                if self.nodes > limit {
                                    self.config.max_nodes = saved_limit;
                                    self.aborted = true;
                                    return (false, None, [0; 4], true);
                                }
                            }
                            if dead {
                                if state.trick_len == 0 {
                                    let (run_last, run_top) = run_bounds[c.0 as usize];
                                    let cs = c.suit_idx();
                                    if run_top > run_last && dd_mr[cs] <= run_top {
                                        dd_mr[cs] = dd_mr[cs].min(run_last);
                                    } else if allow_sib_prune && run_top < dd_mr[cs] {
                                        ref_mr[0][cs] = ref_mr[0][cs].max(dd_mr[cs]);
                                    }
                                    for s in 0..4 {
                                        acc_min_rank[s] = acc_min_rank[s].min(dd_mr[s]);
                                    }
                                } else {
                                    acc_min_rank = [0; 4];
                                }
                                if use_id {
                                    survived[mi] = false;
                                }
                                continue;
                            }
                        }
                    }
                    let sf_tx = if strict_follow
                        && self.strict_guard.as_ref().is_none_or(|g| !g.read_only)
                    {
                        let k = *decl_key
                            .get_or_insert_with(|| public_strategy_key(state, ctx.trump));
                        let tx = self.hints.begin_tx();
                        let gm = self.strict_guard.as_ref().map(|g| g.marks());
                        if self.hints.probe(k).is_none() {
                            self.hints.put(k, c, true);
                            if let Some(g) = self.strict_guard.as_mut() {
                                g.record_hint(k, true);
                            }
                        }
                        Some((tx, self.strict_tt_undo.len(), gm))
                    } else {
                        None
                    };
                    let hint_mark = self.pending_hints.len();
                    if !final_pass {
                        let rem_now =
                            saved_limit.map_or(u64::MAX, |lim| lim.saturating_sub(self.nodes));
                        self.config.max_nodes =
                            Some(self.nodes.saturating_add(slice.min(rem_now)));
                        self.aborted = false;
                    }
                    let (ok, _, mut child_min_rank, child_restr) =
                        self.can_make_inner(&next, ctx, target_total_ns);
                    let child_ab = self.aborted;
                    if !final_pass {
                        self.config.max_nodes = saved_limit;
                        self.aborted = false;
                    }
                    if child_ab {
                        if let Some((tx, tt_m, gm)) = sf_tx {
                            self.hints.finish_tx(tx, false);
                            self.rollback_strict_tt_to(tt_m);
                            if let (Some(g), Some(m)) = (self.strict_guard.as_mut(), gm) {
                                g.finish(m, false, false);
                            }
                        }
                        self.pending_hints.truncate(hint_mark);
                        if !final_pass {
                            any_aborted_pass = true;
                            continue;
                        }
                        self.config.max_nodes = saved_limit;
                        return (false, None, [0; 4], true);
                    }
                    if state.trick_len == 3 {
                        update_trick_min_rank(state.lead, &next, &mut child_min_rank);
                    }
                    if ok {
                        if let Some((tx, _, gm)) = sf_tx {
                            self.hints.finish_tx(tx, true);
                            if let (Some(g), Some(m)) = (self.strict_guard.as_mut(), gm) {
                                g.finish(m, true, false);
                            }
                        }
                        self.record_killer(ply, player.index(), c);
                        if !strict_follow
                            && (!self.follow_hints_only || self.commit_empty_follow_hints)
                        {
                            let k = *decl_key
                                .get_or_insert_with(|| public_strategy_key(state, ctx.trump));
                            self.pending_hints.push((k, c));
                        }
                        if let Some((key, _, rel_owners, live)) = tt_info {
                            self.store_pos_tt(
                                strict_follow,
                                state,
                                key,
                                &rel_owners,
                                &live,
                                &child_min_rank,
                                need_rem,
                                rem,
                                Some(c),
                            );
                        }
                        return (true, Some(c), child_min_rank, false);
                    }
                    if let Some((tx, tt_m, gm)) = sf_tx {
                        self.hints.finish_tx(tx, false);
                        self.rollback_strict_tt_to(tt_m);
                        if let (Some(g), Some(m)) = (self.strict_guard.as_mut(), gm) {
                            g.finish(m, false, false);
                        }
                    }
                    if use_id {
                        survived[mi] = false;
                    }
                    any_restricted |= child_restr;
                    // Roll back hints recorded inside failed declarer branches so `hint_tt` is
                    // never polluted with dead moves and never overflows `HINT_TT_SIZE`.
                    self.pending_hints.truncate(hint_mark);
                    let (run_last, run_top) = run_bounds[c.0 as usize];
                    let cs = c.suit_idx();
                    if run_top > run_last && child_min_rank[cs] <= run_top {
                        child_min_rank[cs] = child_min_rank[cs].min(run_last);
                    }
                    if !child_restr {
                        if let Some((cat, zs_ok)) = sib_cat {
                            if run_top < child_min_rank[cs] {
                                ref_mr[cat][cs] = ref_mr[cat][cs].max(child_min_rank[cs]);
                            }
                            if zs_ok && c.rank() < zs_lo[cat][cs] {
                                zs_lo[cat][cs] = c.rank();
                            }
                        }
                    }
                    for s in 0..4 {
                        acc_min_rank[s] = acc_min_rank[s].min(child_min_rank[s]);
                    }
                }
                if !any_aborted_pass {
                    break;
                }
                if final_pass {
                    self.config.max_nodes = saved_limit;
                    self.aborted = true;
                    return (false, None, [0; 4], true);
                }
                first_pass = false;
                slice = slice.saturating_mul(4);
            }
            if !any_restricted {
                if let Some((_, neg_key, rel_owners, live)) = tt_info {
                    let rel_k = min_rank_to_rel_k(&acc_min_rank, &live);
                    self.tt
                        .store(neg_key, &rel_owners, rel_k, 0, need_rem - 1, None, rem);
                }
            }
            (false, None, acc_min_rank, any_restricted)
        } else {
            // AND node: first refuting move cuts off.
            // Exact all-slack witness-rank sibling pruning: once an unconditional pinned or
            // floating non-beating move (or 4th-hand sole ruff) `c_1` in suit `s` succeeds with
            // unrestricted witness `mr_1[s] > run_top(c_1)`, every same-owner sibling `c_2` in
            // `(cat, s)` with `run_top(c_2) < mr_1[s]` induces the identical trick winner and a
            // rank-equivalent continuation strictly below `mr_1[s]` (also skipping conditional
            // `alt`/`cond` bits when `has_cond()` so 2-branch unions benefit cleanly too).
            let mut acc_min_rank = [13u8; 4];
            let has_c = state.has_cond();
            let cond_bits = if has_c {
                [
                    state.alt_e[0] | state.alt_w[0] | state.cond_e[0] | state.cond_w[0],
                    state.alt_e[1] | state.alt_w[1] | state.cond_e[1] | state.cond_w[1],
                    state.alt_e[2] | state.alt_w[2] | state.cond_e[2] | state.cond_w[2],
                    state.alt_e[3] | state.alt_w[3] | state.cond_e[3] | state.cond_w[3],
                ]
            } else {
                [0; 4]
            };
            let pub_guard: u8 = if state.trick_len == 0 { 3 } else { 2 };
            let deep_def_sib = rem.saturating_add(pub_guard) <= self.root_rem;
            let ns_union = if deep_def_sib {
                [0; 4]
            } else {
                [
                    state.ns_cards[0][0] | state.ns_cards[1][0],
                    state.ns_cards[0][1] | state.ns_cards[1][1],
                    state.ns_cards[0][2] | state.ns_cards[1][2],
                    state.ns_cards[0][3] | state.ns_cards[1][3],
                ]
            };
            let mut win_mr = [[[0u8; 4]; 2]; 2];
            let mut win_rep = [[[13u8; 4]; 2]; 2];
            for &c in &*moves {
                let mut def_cat: Option<(usize, usize)> = None;
                if allow_sib_prune {
                    let cs = c.suit_idx();
                    let cbit = c.bit();
                    if (cond_bits[cs] & cbit) == 0 {
                        let cat = if let Some((led_suit, best_card, _, _)) = mid_sib_info {
                            card_beats(c, best_card, led_suit, ctx.trump) as usize
                        } else {
                            0
                        };
                        let is_fl = ((state.floating[cs] & cbit) != 0) as usize;
                        let (_, run_top) = run_bounds[c.0 as usize];
                        if run_top < win_mr[is_fl][cat][cs] {
                            let same_pub = deep_def_sib || {
                                let wr = win_rep[is_fl][cat][cs];
                                let (lo, hi) = if wr < c.rank() {
                                    (wr, c.rank())
                                } else {
                                    (c.rank(), wr)
                                };
                                let between =
                                    ((1u16 << hi) - 1) & !(((1u16 << lo) << 1) - 1);
                                (ns_union[cs] & between) == 0
                            };
                            if same_pub {
                                continue;
                            }
                        }
                        def_cat = Some((is_fl, cat));
                    }
                }
                let Some(next) = state.apply_move(ctx, c) else {
                    continue;
                };
                let (ok, _, mut child_min_rank, child_restr) =
                    self.can_make_inner(&next, ctx, target_total_ns);
                if self.aborted {
                    return (false, None, [0; 4], true);
                }
                if state.trick_len == 3 {
                    update_trick_min_rank(state.lead, &next, &mut child_min_rank);
                }
                if !ok {
                    self.record_killer(ply, player.index(), c);
                    if !child_restr {
                        if let Some((_, neg_key, rel_owners, live)) = tt_info {
                            let rel_k = min_rank_to_rel_k(&child_min_rank, &live);
                            self.tt
                                .store(neg_key, &rel_owners, rel_k, 0, need_rem - 1, Some(c), rem);
                        }
                    }
                    return (false, Some(c), child_min_rank, child_restr);
                }
                let (run_last, run_top) = run_bounds[c.0 as usize];
                let cs = c.suit_idx();
                if run_top > run_last && child_min_rank[cs] <= run_top {
                    child_min_rank[cs] = child_min_rank[cs].min(run_last);
                }
                if !child_restr {
                    if let Some((is_fl, cat)) = def_cat {
                        if run_top < child_min_rank[cs]
                            && child_min_rank[cs] > win_mr[is_fl][cat][cs]
                        {
                            win_mr[is_fl][cat][cs] = child_min_rank[cs];
                            win_rep[is_fl][cat][cs] = c.rank();
                        }
                    }
                }
                for s in 0..4 {
                    acc_min_rank[s] = acc_min_rank[s].min(child_min_rank[s]);
                }
            }
            if let Some((key, _, rel_owners, live)) = tt_info {
                self.store_pos_tt(
                    strict_follow,
                    state,
                    key,
                    &rel_owners,
                    &live,
                    &acc_min_rank,
                    need_rem,
                    rem,
                    None,
                );
            }
            (true, None, acc_min_rank, false)
        }
    }

    /// Solve `state` for exact Sure Tricks, invoking `on_progress(target, nodes)` before each
    /// zero-window probe.
    pub fn solve_with_progress<F: FnMut(u8, u64)>(
        &mut self,
        state: &State,
        ctx: &RootContext,
        mut on_progress: F,
    ) -> SolveResult {
        self.nodes = 0;
        self.aborted = false;

        let rem = state.remaining_tricks_ctx(ctx);
        let max_possible = state.tricks_ns + rem;
        let valid_shapes_count = state.valid_shapes.count_ones();

        if rem == 0 {
            return SolveResult {
                sure_tricks: state.tricks_ns,
                best_move: None,
                nodes: self.nodes,
                tt_hits: self.tt.hits,
                tt_probes: self.tt.probes,
                valid_shapes_count,
                aborted: false,
            };
        }

        let mut hi = max_possible;

        // Tighten upper bound with a fast double-dummy solve on concrete witness layouts
        // (works both at trick start and mid-trick via DdState::from_concrete).
        if self.config.use_dd_upper_bound && rem >= 5 {
            let allow_dd = self.config.max_nodes.map_or(true, |lim| lim >= 4_000);
            if allow_dd {
                if let Some(dd_tricks) = self.dd_upper_bound(state, ctx) {
                    hi = hi.min(dd_tricks);
                }
            }
        }

        let player = state.current_player();
        let mut last_refuting_move: Option<Card> = None;

        for t in (state.tricks_ns + 1..=hi).rev() {
            on_progress(t, self.nodes);
            let (ok, mv) = self.can_make(state, ctx, t);
            if self.aborted {
                return SolveResult {
                    sure_tricks: state.tricks_ns,
                    best_move: None,
                    nodes: self.nodes,
                    tt_hits: self.tt.hits,
                    tt_probes: self.tt.probes,
                    valid_shapes_count,
                    aborted: true,
                };
            }
            if ok {
                let best_move = if player.is_declarer_side() {
                    mv.or_else(|| self.find_root_winning_move(state, ctx, t))
                } else if t < max_possible {
                    last_refuting_move
                        .or_else(|| self.find_root_refuting_move(state, ctx, t + 1))
                        .or_else(|| first_legal_move(state, ctx))
                } else {
                    first_legal_move(state, ctx)
                };
                return SolveResult {
                    sure_tricks: t,
                    best_move,
                    nodes: self.nodes,
                    tt_hits: self.tt.hits,
                    tt_probes: self.tt.probes,
                    valid_shapes_count,
                    aborted: self.aborted,
                };
            } else {
                last_refuting_move = mv;
            }
        }

        // Even `state.tricks_ns + 1` failed -> sure_tricks == state.tricks_ns.
        let best_move = if player.is_defender() {
            last_refuting_move
                .or_else(|| self.find_root_refuting_move(state, ctx, state.tricks_ns + 1))
                .or_else(|| first_legal_move(state, ctx))
        } else {
            first_legal_move(state, ctx)
        };

        SolveResult {
            sure_tricks: state.tricks_ns,
            best_move,
            nodes: self.nodes,
            tt_hits: self.tt.hits,
            tt_probes: self.tt.probes,
            valid_shapes_count,
            aborted: self.aborted,
        }
    }

    /// Solve `state` for exact Sure Tricks without a progress callback.
    pub fn solve(&mut self, state: &State, ctx: &RootContext) -> SolveResult {
        self.solve_with_progress(state, ctx, |_, _| {})
    }

    /// Scores every legal move in `state.legal_moves_all(ctx, ...)` with its exact resulting
    /// Sure Tricks value, reusing the warm transposition table across moves.
    ///
    /// Returns `(scores, aborted)` where `scores` contains `(card, sure_tricks)` for every
    /// legal move scored before any `max_nodes` cutoff.
    pub fn score_legal_moves<F: FnMut(Card, u8)>(
        &mut self,
        state: &State,
        ctx: &RootContext,
        on_move_scored: F,
    ) -> (Vec<(Card, u8)>, bool) {
        self.score_legal_moves_bounded(state, ctx, None, on_move_scored)
    }

    /// Like `score_legal_moves`, but accepts an optional known `upper_bound` (e.g. `root_sure_tricks`
    /// on a declarer turn) so child moves skip impossible targets above `upper_bound`.
    pub fn score_legal_moves_bounded<F: FnMut(Card, u8)>(
        &mut self,
        state: &State,
        ctx: &RootContext,
        upper_bound: Option<u8>,
        mut on_move_scored: F,
    ) -> (Vec<(Card, u8)>, bool) {
        self.nodes = 0;
        self.aborted = false;

        if state.remaining_tricks() == 0 {
            return (Vec::new(), false);
        }

        let mut equiv_moves = Vec::with_capacity(16);
        state.legal_moves_equiv(ctx, &mut equiv_moves);
        let mut all_moves = Vec::with_capacity(16);
        state.legal_moves_all(ctx, &mut all_moves);

        let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
        self.order_moves(state, ctx, ply, None, &mut equiv_moves);

        let mut scored = [None; 52];
        let mut results = Vec::with_capacity(all_moves.len());

        let total_cap = self.config.max_nodes;
        let mut cumulative_nodes: u64 = 0;
        let mut any_aborted = false;
        let num_equiv = equiv_moves.len().max(1) as u64;

        for (idx, &c) in equiv_moves.iter().enumerate() {
            let Some(next) = state.apply_move(ctx, c) else {
                continue;
            };
            let per_move_opt = total_cap.map(|cap| {
                let remaining_moves = (num_equiv - idx as u64).max(1);
                let remaining_budget = cap.saturating_sub(cumulative_nodes);
                (remaining_budget / remaining_moves).max(600_000)
            });
            self.clear_move_ordering();
            self.reset_search_limits(per_move_opt);
            let score_opt = self.solve_exact_with_upper(&next, ctx, upper_bound);
            cumulative_nodes = cumulative_nodes.saturating_add(self.nodes);
            let Some(score) = score_opt else {
                any_aborted = true;
                continue;
            };
            scored[c.0 as usize] = Some(score);
            results.push((c, score));
            on_move_scored(c, score);
        }
        self.config.max_nodes = total_cap;
        self.nodes = cumulative_nodes;
        self.aborted = any_aborted;

        for &c in &all_moves {
            if scored[c.0 as usize].is_some() {
                continue;
            }
            if let Some(rep) = find_exact_equiv_rep(state, ctx, c) {
                if let Some(score) = scored[rep.0 as usize] {
                    scored[c.0 as usize] = Some(score);
                    results.push((c, score));
                    on_move_scored(c, score);
                    continue;
                }
            }
            if !self.aborted {
                if let Some(next) = state.apply_move(ctx, c) {
                    if let Some(score) = self.solve_exact_preserving_nodes(&next, ctx) {
                        scored[c.0 as usize] = Some(score);
                        results.push((c, score));
                        on_move_scored(c, score);
                    }
                }
            }
        }

        (results, self.aborted)
    }

    /// Exact top-down Sure Tricks solve for a child state, returning `None` if aborted
    /// (never returning a misleading truncated lower bound as if it were exact).
    fn solve_exact_with_upper(
        &mut self,
        state: &State,
        ctx: &RootContext,
        upper_cap: Option<u8>,
    ) -> Option<u8> {
        if self.aborted {
            return None;
        }
        let rem = state.remaining_tricks_ctx(ctx);
        if rem == 0 {
            return Some(state.tricks_ns);
        }
        let mut hi = state.tricks_ns + rem;
        if let Some(cap) = upper_cap {
            hi = hi.min(cap);
        }

        if self.config.use_dd_upper_bound && state.trick_len == 0 && rem >= 5 {
            let allow_dd = self
                .config
                .max_nodes
                .map_or(true, |lim| lim.saturating_sub(self.nodes) >= 4_000);
            if allow_dd {
                if let Some(dd_tricks) = self.dd_upper_bound(state, ctx) {
                    hi = hi.min(state.tricks_ns + dd_tricks);
                }
            }
        }

        for t in (state.tricks_ns + 1..=hi).rev() {
            let (ok, _) = self.can_make(state, ctx, t);
            if self.aborted {
                return None;
            }
            if ok {
                return Some(t);
            }
        }

        Some(state.tricks_ns)
    }

    /// Exact Sure Tricks solve for a child state without resetting `self.nodes` or `self.tt`,
    /// returning `None` if `self.config.max_nodes` is exceeded.
    fn solve_exact_preserving_nodes(&mut self, state: &State, ctx: &RootContext) -> Option<u8> {
        if self.aborted {
            return None;
        }
        let rem = state.remaining_tricks_ctx(ctx);
        if rem == 0 {
            return Some(state.tricks_ns);
        }
        let mut hi = state.tricks_ns + rem;

        if self.config.use_dd_upper_bound && state.trick_len == 0 && rem >= 5 {
            let allow_dd = self
                .config
                .max_nodes
                .map_or(true, |lim| lim.saturating_sub(self.nodes) >= 4_000);
            if allow_dd {
                if let Some(dd_tricks) = self.dd_upper_bound(state, ctx) {
                    hi = hi.min(state.tricks_ns + dd_tricks);
                }
            }
        }

        for t in (state.tricks_ns + 1..=hi).rev() {
            let (ok, _) = self.can_make(state, ctx, t);
            if self.aborted {
                return None;
            }
            if ok {
                return Some(t);
            }
        }

        Some(state.tricks_ns)
    }

    /// Extracts up to 8 diverse concrete `(east, west)` witness layouts across active shapes
    /// and solves each double-dummy using the fast `DdSolver` with a small node cap, taking
    /// the minimum as a guaranteed valid upper bound on remaining NS tricks.
    fn dd_upper_bound(&mut self, state: &State, ctx: &RootContext) -> Option<u8> {
        let max_witnesses = match self.config.max_nodes {
            Some(lim) if lim < 50_000 => 2,
            Some(lim) if lim < 200_000 => 4,
            _ => 8,
        };
        let per_witness_cap = match self.config.max_nodes {
            Some(lim) => (lim / 16).min(50_000).max(1_000),
            None => 50_000,
        };

        let shape_indices = select_diverse_shapes(state, ctx, max_witnesses);
        if shape_indices.is_empty() {
            return None;
        }

        let mut best_upper: Option<u8> = None;

        for shape_idx in shape_indices {
            let Some((e_hand, w_hand)) = state.extract_witness_for_shape(ctx, shape_idx) else {
                continue;
            };
            let dd_state = DdState::from_concrete(state, ctx, e_hand, w_hand);

            self.dd_solver.clear();
            self.dd_solver.set_max_nodes(Some(per_witness_cap));
            let (dd_tricks, _) = self.dd_solver.solve(&dd_state);
            if !self.dd_solver.aborted() {
                best_upper = Some(match best_upper {
                    Some(prev) => prev.min(dd_tricks),
                    None => dd_tricks,
                });
                if best_upper == Some(state.tricks_ns) {
                    break;
                }
            }
        }

        best_upper
    }

    /// 1-ply root scan to recover a concrete winning move for declarer when QuickTricks or TT
    /// cut off at the root without returning a move.
    fn find_root_winning_move(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
    ) -> Option<Card> {
        let mut moves = MoveBuf::new();
        state.legal_moves_equiv_buf(ctx, &mut moves);
        let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
        self.order_moves(state, ctx, ply, None, &mut moves);
        for &c in &*moves {
            let Some(next) = state.apply_move(ctx, c) else {
                continue;
            };
            let (ok, _) = self.can_make(&next, ctx, target_total_ns);
            if self.aborted {
                return None;
            }
            if ok {
                return Some(c);
            }
        }
        moves.first().copied()
    }

    /// 1-ply root scan to recover a concrete refuting move for a defender when QuickTricks,
    /// TT, or DD upper bound skipped `target_total_ns`.
    fn find_root_refuting_move(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
    ) -> Option<Card> {
        let mut moves = MoveBuf::new();
        state.legal_moves_equiv_buf(ctx, &mut moves);
        let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
        self.order_moves(state, ctx, ply, None, &mut moves);
        for &c in &*moves {
            let Some(next) = state.apply_move(ctx, c) else {
                continue;
            };
            let (ok, _) = self.can_make(&next, ctx, target_total_ns);
            if self.aborted {
                return None;
            }
            if !ok {
                return Some(c);
            }
        }
        moves.first().copied()
    }

    #[inline]
    fn record_killer(&mut self, ply: usize, player_idx: usize, card: Card) {
        if self.killers[ply][player_idx][0] != Some(card) {
            self.killers[ply][player_idx][1] = self.killers[ply][player_idx][0];
            self.killers[ply][player_idx][0] = Some(card);
        }
    }

    pub(crate) fn order_moves(
        &self,
        state: &State,
        ctx: &RootContext,
        ply: usize,
        tt_best: Option<Card>,
        moves: &mut [Card],
    ) {
        let n = moves.len();
        if n <= 1 {
            return;
        }

        let player = state.current_player();
        let p_idx = player.index();
        let k0 = self.killers[ply][p_idx][0];
        let k1 = self.killers[ply][p_idx][1];

        let trick_info = if state.trick_len > 0 {
            let (winner, best_card) = current_trick_best(state, ctx.trump);
            let partner_winning = winner == player.partner();
            Some((state.trick_cards[0].suit(), best_card, partner_winning))
        } else {
            None
        };

        let is_decl = player.is_declarer_side();
        let trump_idx = ctx.trump.map(|t| t.index());
        let opp = [
            state.pinned_e[0] | state.pinned_w[0] | state.floating[0],
            state.pinned_e[1] | state.pinned_w[1] | state.floating[1],
            state.pinned_e[2] | state.pinned_w[2] | state.floating[2],
            state.pinned_e[3] | state.pinned_w[3] | state.floating[3],
        ];
        // Relative rank of `c` among remaining live cards in its suit (`0..13`), making all
        // move-ordering tie-breakers strictly invariant under order-preserving rank relabeling.
        let live = [
            state.ns_cards[0][0] | state.ns_cards[1][0] | opp[0],
            state.ns_cards[0][1] | state.ns_cards[1][1] | opp[1],
            state.ns_cards[0][2] | state.ns_cards[1][2] | opp[2],
            state.ns_cards[0][3] | state.ns_cards[1][3] | opp[3],
        ];
        #[inline(always)]
        fn rel_rank(live_s: u16, r: u8) -> i32 {
            12 - (live_s & !(((1u16 << r) << 1) - 1)).count_ones() as i32
        }
        #[inline(always)]
        fn def_may_hold(state: &State, p: Player, s: usize) -> u16 {
            if p == Player::East {
                state.pinned_e[s] | state.floating[s] | state.alt_e[s] | state.cond_e[s]
            } else {
                state.pinned_w[s] | state.floating[s] | state.alt_w[s] | state.cond_w[s]
            }
        }
        // When declarer ruffs in 2nd/3rd hand, only prefer ruffing high if a yet-to-play defender
        // can also show out in `led_suit` (potential overruff); otherwise preserve high trumps.
        let decl_overruff_risk = if let Some((led_suit, _, _)) = trick_info {
            is_decl && state.trick_len < 3 && {
                let ls = led_suit.index();
                let next_p = player.next();
                if next_p.is_defender() {
                    let np_pin = if next_p == Player::East {
                        state.pinned_e[ls]
                    } else {
                        state.pinned_w[ls]
                    };
                    np_pin == 0 && state.defender_can_show_out(ctx, next_p, ls)
                } else {
                    // `trick_len == 1` never has `next_p` declarer; kept total for safety.
                    false
                }
            }
        } else {
            false
        };
        let def_long_suit = trick_info.is_none()
            && !is_decl
            && (trump_idx.is_some()
                || self
                    .root_target
                    .saturating_sub(state.tricks_ns)
                    .saturating_add(2)
                    <= state.remaining_tricks_ctx(ctx));
        let mut scores = [0i32; 32];
        for (i, &c) in moves.iter().enumerate() {
            let s = c.suit_idx();
            let rr = rel_rank(live[s], c.rank());
            let score = if Some(c) == tt_best {
                100_000
            } else if let Some((led_suit, best_card, partner_winning)) = trick_info {
                let beats = card_beats(c, best_card, led_suit, ctx.trump);
                // On declarer follow-suit/discard, never let a stale ply killer promote an
                // unnecessary high-card dump (non-beating card or 4th-hand over-win) above a
                // cheaper card in the same category; killers still guide 2nd/3rd-hand winners and
                // ruffs, and all defender moves.
                let over_wins_3rd_finesse = is_decl
                    && state.trick_len == 2
                    && !decl_overruff_risk
                    && beats
                    && c.suit() == led_suit
                    && best_card.suit() == led_suit
                    && opp[s] != 0
                    && {
                        let rho_s = def_may_hold(state, player.next(), s);
                        (!partner_winning || best_card.bit() < rho_s) && {
                            let floor = rho_s.max(best_card.bit());
                            let above_floor =
                                !((1u16 << (16 - floor.leading_zeros() as u8)).wrapping_sub(1));
                            let below_opp_hi = (1u16 << (15 - opp[s].leading_zeros() as u8)) - 1;
                            (state.ns_cards[player.ns_index()][s]
                                & (c.bit() - 1)
                                & above_floor
                                & below_opp_hi)
                                != 0
                        }
                    };
                let allow_killer = !is_decl
                    || (beats
                        && !over_wins_3rd_finesse
                        && !(state.trick_len == 3 && (partner_winning || c.suit() == led_suit)));
                if allow_killer && Some(c) == k0 {
                    50_000
                } else if allow_killer && Some(c) == k1 {
                    40_000
                } else if c.suit() == led_suit {
                    if state.trick_len == 3 {
                        if partner_winning {
                            1_000 - rr
                        } else if beats {
                            2_000 - rr
                        } else {
                            500 - rr
                        }
                    } else if state.trick_len == 2 && partner_winning {
                        // 3rd hand with partner already winning: never crash a higher card onto
                        // partner's winner unless on offense partner led a bare card (potential
                        // unblock) or 4th hand can still beat `best_card` in `led_suit` and `c`
                        // outranks 4th hand.
                        let avoid_overtake = !is_decl || {
                            let rho_s = def_may_hold(state, player.next(), s);
                            state.ns_cards[1 - player.ns_index()][s] != 0
                                && !(beats && best_card.bit() < rho_s && c.bit() > rho_s)
                        };
                        if avoid_overtake {
                            if beats { 450 - rr } else { 1_000 - rr }
                        } else if beats {
                            2_000 - rr
                        } else {
                            500 - rr
                        }
                    } else if beats {
                        if state.trick_len == 2 && !partner_winning {
                            // Proven winning 3rd-hand finesse: `c` already outranks every card 4th
                            // hand can hold in `led_suit` (with no 4th-hand ruff risk) while 2nd
                            // hand still holds a higher card (`c < opp[s]`), so winning cheaply
                            // preserves higher cards over 2nd hand's tenace.
                            if is_decl
                                && !decl_overruff_risk
                                && c.bit() < opp[s]
                                && c.bit() > def_may_hold(state, player.next(), s)
                            {
                                2_200 - rr
                            } else {
                                2_000 + rr
                            }
                        } else if state.trick_len == 1 && is_decl {
                            // 2nd-hand-low on offense: rise in 2nd hand when `c` outranks every
                            // card 3rd hand can hold in `led_suit` or directly covers a touching
                            // led card (promoting lower NS cards 2-for-1); otherwise play low so
                            // 3rd hand must commit ahead of 4th hand.
                            let rho_s = def_may_hold(state, player.next(), s);
                            let between =
                                (c.bit() - 1) & !(((1u16 << best_card.rank()) << 1) - 1);
                            if c.bit() > rho_s || (live[s] & between) == 0 {
                                2_000 - rr
                            } else {
                                450 - rr
                            }
                        } else {
                            2_000 - rr
                        }
                    } else {
                        500 - rr
                    }
                } else if beats {
                    // Void ruff (`c.suit() == trump != led_suit`): never trump partner's already-
                    // winning trick in 4th hand, or in 3rd hand when 4th hand cannot beat
                    // `best_card` in `led_suit` and cannot ruff/overruff.
                    let wastes_partner_win = partner_winning
                        && (state.trick_len == 3
                            || (state.trick_len == 2 && {
                                let p4 = player.next();
                                let ls = led_suit.index();
                                if is_decl {
                                    let rho_ls = def_may_hold(state, p4, ls);
                                    let rho_beats_ls =
                                        best_card.suit() == led_suit && rho_ls > best_card.bit();
                                    let p4_pin = if p4 == Player::East {
                                        state.pinned_e[ls]
                                    } else {
                                        state.pinned_w[ls]
                                    };
                                    let rho_ruffs =
                                        p4_pin == 0 && state.defender_can_show_out(ctx, p4, ls);
                                    !rho_beats_ls && !rho_ruffs
                                } else {
                                    let ns4 = p4.ns_index();
                                    let d4_ls = state.ns_cards[ns4][ls];
                                    if d4_ls != 0 {
                                        !(best_card.suit() == led_suit && d4_ls > best_card.bit())
                                    } else {
                                        let d4_t = state.ns_cards[ns4][s];
                                        d4_t == 0
                                            || (best_card.suit() == c.suit()
                                                && d4_t < best_card.bit())
                                    }
                                }
                            }));
                    if wastes_partner_win {
                        -100 - rr
                    } else if state.trick_len == 3 || (is_decl && !decl_overruff_risk) {
                        3_000 - rr
                    } else {
                        3_000 + rr
                    }
                } else {
                    let trump_penalty = if Some(c.suit()) == ctx.trump {
                        -500
                    } else {
                        0
                    };
                    400 + trump_penalty - rr
                }
            } else if Some(c) == k0 {
                50_000
            } else if Some(c) == k1 {
                40_000
            } else if is_decl {
                // Declarer leading (`trick_len == 0`): prioritize immediate master cashers, low
                // leads to partner's master card or ruff, and suit-establishment / tenace leads
                // ahead of unguided mid-spot losers (using live-card adjacency, invariant under
                // already-played cards and rank relabeling).
                let li = player.ns_index();
                let pt = state.ns_cards[1 - li][s];
                let opp_s = opp[s];
                let live_s = live[s];
                let is_trump = trump_idx == Some(s);
                let pt_ruffs = !is_trump
                    && pt == 0
                    && trump_idx.is_some_and(|ti| state.ns_cards[1 - li][ti] != 0);
                let hd = state.ns_cards[li][s];
                if (opp_s == 0 || c.bit() > opp_s) && !pt_ruffs {
                    // Defer cashing a non-trump master directly out of a same-hand tenace (e.g.
                    // `A` from `AQ` while `K` is still held by opponents) behind clean cashers,
                    // trump extraction, and entries to partner's masters/ruffs (which preserve the
                    // tenace and allow leading toward it), while staying above losing/finesse leads.
                    let breaks_own_tenace =
                        !is_trump && opp_s != 0 && ((hd | pt) ^ c.bit()) < opp_s && {
                            let opp_rest = opp_s ^ (1u16 << (15 - opp_s.leading_zeros() as u8));
                            (hd ^ c.bit()) > opp_rest
                        };
                    let base = if breaks_own_tenace { 1_150 } else { 1_580 };
                    base + rr * 10
                } else if pt != 0 && (opp_s == 0 || pt > opp_s) && pt > c.bit() {
                    // Low card crossing to partner's immediate master winner.
                    1_400 - rr * 10
                } else if pt_ruffs {
                    // Low card to partner's ruff.
                    1_300 - rr * 10
                } else if pt > c.bit() {
                    // Low card toward partner's higher card: solid knock-out promotion when `pt_hi`
                    // is strictly adjacent to `opp_hi` and NS also owns the next lower live card
                    // (e.g. `xx -> KQ` or `Qx -> Kx` under `A`), or direct/double finesse when at
                    // most one remaining live card lies strictly between `pt_hi` and `opp_hi`.
                    let pt_hi = 15 - pt.leading_zeros() as u8;
                    let pt_hi_bit = 1u16 << pt_hi;
                    let opp_hi = 15 - opp_s.leading_zeros() as u8;
                    let between = ((1u16 << opp_hi) - 1) & !((pt_hi_bit << 1) - 1);
                    let gap = (live_s & between).count_ones();
                    let below_live = live_s & (pt_hi_bit - 1);
                    if gap == 0
                        && !is_trump
                        && below_live != 0
                        && ((hd | pt) & (1u16 << (15 - below_live.leading_zeros() as u8))) != 0
                    {
                        let base = if trump_idx.is_none() { 1_350 } else { 1_050 };
                        base - rr * 10
                    } else if gap <= 1 {
                        800 + rel_rank(live_s, pt_hi) * 10 - rr
                    } else {
                        rr * 10
                    }
                } else {
                    // High card from hand: immediate knock-out promotion when strictly adjacent
                    // to `opp_hi` among remaining live cards in suit `s`. A solid 2+-card NS
                    // sequence (`ns` also holds the next lower live card, e.g. `KQ` under `A`)
                    // immediately promotes a guaranteed winner as soon as `opp_hi` is driven out.
                    let opp_hi = 15 - opp_s.leading_zeros() as u8;
                    let between = ((1u16 << opp_hi) - 1) & !((c.bit() << 1) - 1);
                    if (live_s & between) == 0 {
                        let below_live = live_s & (c.bit() - 1);
                        let solid_seq = !is_trump
                            && below_live != 0
                            && ((hd | pt) & (1u16 << (15 - below_live.leading_zeros() as u8))) != 0;
                        let base = if solid_seq {
                            if trump_idx.is_none() { 1_260 } else { 1_050 }
                        } else {
                            900
                        };
                        base + rr * 10
                    } else {
                        rr * 10
                    }
                }
            } else {
                // Defender leading (`trick_len == 0`): prioritize cashing EW masters, leading
                // suits where EW outranks NS, and (in suit contracts or multi-loser NT where
                // defense establishes length tricks) attacking non-trump suits where EW outnumber
                // NS rather than leading passively into trumps or short suits.
                let ns_s = state.ns_cards[0][s] | state.ns_cards[1][s];
                let opp_s = opp[s];
                if c.bit() > ns_s {
                    1_500 + rr * 10
                } else if opp_s > ns_s {
                    1_200 - rr * 10
                } else if def_long_suit
                    && trump_idx != Some(s)
                    && opp_s.count_ones() > ns_s.count_ones()
                {
                    300 + (opp_s.count_ones() as i32) * 30 + rr * 5
                } else {
                    rr * 10
                }
            };
            scores[i] = score;
        }

        // Insertion sort descending by score (n is small, typically <= 13).
        for i in 1..n {
            let key_card = moves[i];
            let key_score = scores[i];
            let mut j = i;
            while j > 0 && scores[j - 1] < key_score {
                moves[j] = moves[j - 1];
                scores[j] = scores[j - 1];
                j -= 1;
            }
            moves[j] = key_card;
            scores[j] = key_score;
        }
    }
}

#[inline]
fn first_legal_move(state: &State, ctx: &RootContext) -> Option<Card> {
    let mut moves = Vec::with_capacity(16);
    state.legal_moves_equiv(ctx, &mut moves);
    moves.first().copied()
}

#[inline]
pub(crate) fn card_beats(c: Card, best: Card, led_suit: Suit, trump: Option<Suit>) -> bool {
    if Some(c.suit()) == trump {
        if Some(best.suit()) == trump {
            c.rank() > best.rank()
        } else {
            true
        }
    } else if Some(best.suit()) == trump {
        false
    } else {
        c.suit() == led_suit && c.rank() > best.rank()
    }
}

#[inline]
fn current_trick_best(state: &State, trump: Option<Suit>) -> (Player, Card) {
    debug_assert!(state.trick_len > 0);
    let led_suit = state.trick_cards[0].suit();
    let mut best_offset = 0usize;
    let mut best_card = state.trick_cards[0];
    for i in 1..state.trick_len as usize {
        let c = state.trick_cards[i];
        if card_beats(c, best_card, led_suit, trump) {
            best_offset = i;
            best_card = c;
        }
    }
    (Player::from_usize(state.lead.index() + best_offset), best_card)
}

/// Returns the single card in a 1-card hand `hand`.
#[inline(always)]
fn sole_hand_card(hand: &[SuitMask; 4]) -> Card {
    for s in 0..4 {
        let m = hand[s];
        if m != 0 {
            return Card::new(Suit::from_usize(s), m.trailing_zeros() as u8);
        }
    }
    unreachable!("expected 1-card hand")
}

/// Evaluates a 4-card trick `[c0, c1, c2, c3]` led by `lead`, returning `(ns_won, mr_suit, mr_rank)`.
#[inline(always)]
fn eval_four_card_trick(
    lead: Player,
    cards: [Card; 4],
    trump: Option<Suit>,
) -> (bool, usize, u8) {
    let led_suit = cards[0].suit();
    let mut win_off = 0usize;
    let mut win_card = cards[0];
    for i in 1..4 {
        let c = cards[i];
        let beats = if Some(c.suit()) == trump {
            Some(win_card.suit()) != trump || c.rank() > win_card.rank()
        } else {
            Some(win_card.suit()) != trump && c.suit() == led_suit && c.rank() > win_card.rank()
        };
        if beats {
            win_off = i;
            win_card = c;
        }
    }
    let winner = Player::from_usize(lead.index() + win_off);
    let ws = win_card.suit_idx();
    let same_suit = (cards[0].suit_idx() == ws) as u8
        + (cards[1].suit_idx() == ws) as u8
        + (cards[2].suit_idx() == ws) as u8
        + (cards[3].suit_idx() == ws) as u8;
    let mr_r = if same_suit >= 2 { win_card.rank() } else { 13 };
    (winner.is_declarer_side(), ws, mr_r)
}

/// Exact O(1) evaluator for `trick_len == 0, rem == 1, need_rem == 1, !has_cond()`.
#[inline]
pub(crate) fn eval_last_trick_symbolic(
    state: &State,
    ctx: &RootContext,
) -> (bool, Option<Card>, [u8; 4]) {
    let c_n = sole_hand_card(&state.ns_cards[0]);
    let c_s = sole_hand_card(&state.ns_cards[1]);
    let lead = state.lead;
    let l = lead.index();
    let run_one = |c_e: Card, c_w: Card| -> (bool, Card, usize, u8) {
        let by_player = [c_n, c_e, c_s, c_w];
        let cards = [
            by_player[l],
            by_player[(l + 1) & 3],
            by_player[(l + 2) & 3],
            by_player[(l + 3) & 3],
        ];
        let (ok, ws, mr_r) = eval_four_card_trick(lead, cards, ctx.trump);
        (ok, cards[0], ws, mr_r)
    };

    if state.floating == [0; 4] {
        let (ok, c0, ws, mr_r) =
            run_one(sole_hand_card(&state.pinned_e), sole_hand_card(&state.pinned_w));
        let mut mr = [13u8; 4];
        mr[ws] = mr_r;
        return (ok, Some(c0), mr);
    }

    let mut pe_card: Option<Card> = None;
    let mut pw_card: Option<Card> = None;
    let mut fl_cards = [Card(0); 2];
    let mut fl_n = 0usize;
    for s in 0..4 {
        if state.pinned_e[s] != 0 {
            pe_card = Some(Card::new(Suit::from_usize(s), state.pinned_e[s].trailing_zeros() as u8));
        }
        if state.pinned_w[s] != 0 {
            pw_card = Some(Card::new(Suit::from_usize(s), state.pinned_w[s].trailing_zeros() as u8));
        }
        let mut fm = state.floating[s];
        while fm != 0 && fl_n < 2 {
            let r = fm.trailing_zeros() as u8;
            fm &= fm - 1;
            fl_cards[fl_n] = Card::new(Suit::from_usize(s), r);
            fl_n += 1;
        }
    }
    if let (Some(ce), None) = (pe_card, pw_card) {
        let (ok, c0, ws, mr_r) = run_one(ce, fl_cards[0]);
        let mut mr = [13u8; 4];
        mr[ws] = mr_r;
        return (ok, Some(c0), mr);
    }
    if let (None, Some(cw)) = (pe_card, pw_card) {
        let (ok, c0, ws, mr_r) = run_one(fl_cards[0], cw);
        let mut mr = [13u8; 4];
        mr[ws] = mr_r;
        return (ok, Some(c0), mr);
    }
    let (c1, c2) = (fl_cards[0], fl_cards[1]);
    let (s1, s2) = (c1.suit_idx(), c2.suit_idx());
    let (a_ok, b_ok) = if s1 == s2 {
        (true, true)
    } else {
        let e1 = state.played_e[s1] as usize + 1;
        let e2 = state.played_e[s2] as usize + 1;
        (
            e1 <= 13 && !state.valid_shapes.and(ctx.mask_eq[s1][e1]).is_empty(),
            e2 <= 13 && !state.valid_shapes.and(ctx.mask_eq[s2][e2]).is_empty(),
        )
    };
    let mut acc_mr = [13u8; 4];
    let mut lead_mv: Option<Card> = None;
    for (valid, ce, cw) in [(a_ok, c1, c2), (b_ok, c2, c1)] {
        if !valid {
            continue;
        }
        let (ok, c0, ws, mr_r) = run_one(ce, cw);
        if !ok {
            let mut mr = [13u8; 4];
            mr[ws] = mr_r;
            return (false, Some(c0), mr);
        }
        lead_mv = Some(c0);
        acc_mr[ws] = acc_mr[ws].min(mr_r);
    }
    (true, lead_mv, acc_mr)
}

/// Returns `Some(min_rank)` iff `state.lead` (declarer side) must lose the very next trick in
/// EVERY valid concrete layout (including two-branch conditional states): for every suit leader
/// holds, opponents hold the strictly highest live card and partner cannot ruff.
#[inline]
pub(crate) fn declarer_must_lose_first_trick(state: &State, ctx: &RootContext) -> Option<[u8; 4]> {
    let li = state.lead.ns_index();
    let l_hand = &state.ns_cards[li];
    let p_hand = &state.ns_cards[1 - li];
    let ti = ctx.trump.map(|t| t.index());
    let p_has_trump = ti.is_some_and(|t| p_hand[t] != 0);
    let mut mr = [13u8; 4];
    let mut any_card = false;
    for s in 0..4 {
        let lm = l_hand[s];
        if lm == 0 {
            continue;
        }
        any_card = true;
        if p_has_trump && ti != Some(s) && p_hand[s] == 0 {
            return None;
        }
        let opp_s = state.pinned_e[s] | state.pinned_w[s] | state.floating[s];
        if opp_s == 0 {
            return None;
        }
        let top_opp = top_rank(opp_s);
        if top_opp <= top_rank(lm | p_hand[s]) {
            return None;
        }
        mr[s] = top_opp;
    }
    if any_card { Some(mr) } else { None }
}

/// Exact O(1) unavoidable-trump-tricks cutoff at `trick_len == 0` (either side on lead).
///
/// For any valid layout `(E, W)` and defender `D ∈ {E, W}` in trump suit `ti`:
///   `ew_tricks >= max(|D[ti]| - (|N[ti]| + |S[ti]|), |D[ti] ∩ Top|)`
/// where `Top` is the set of opponent trumps strictly above every remaining NS trump (verified by
/// the non-decreasing per-trick potential `|D[ti] ∩ Top| + max(0, |D[ti] \ Top| - |NS[ti]|) + ew`).
/// Returns a minimal `PartitionTT`-sound `min_rank` (`[13; 4]` for pure length excess, or the
/// lowest card of the minimal `Top` prefix needed to place `need_ew` master trumps in one hand).
#[inline]
pub(crate) fn opp_trump_tricks_refute(
    state: &State,
    ctx: &RootContext,
    need_ew: u8,
) -> Option<[u8; 4]> {
    let ti = ctx.trump?.index();
    let opp_t = state.pinned_e[ti] | state.pinned_w[ti] | state.floating[ti];
    let opp_rem = opp_t.count_ones() as u8;
    if opp_rem < need_ew {
        return None;
    }
    let ns_t = state.ns_cards[0][ti] | state.ns_cards[1][ti];
    let ns_cnt = ns_t.count_ones() as u8;
    // 1. Rank-free trump-length excess: `e_rem >= ns_cnt + need_ew` or `w_rem >= ns_cnt + need_ew`.
    let len_req = ns_cnt.saturating_add(need_ew);
    if opp_rem >= len_req {
        let all_sh = if state.has_cond() {
            state.valid_shapes.or(state.cond_shapes)
        } else {
            state.valid_shapes
        };
        let pe_played = state.played_e[ti];
        let e_min = pe_played.saturating_add(len_req) as usize;
        if e_min <= 13 && !all_sh.and(ctx.mask_ge[ti][e_min]).is_empty() {
            return Some([13; 4]);
        }
        let e_max = pe_played.saturating_add(opp_rem - len_req).min(13) as usize;
        if !all_sh.and(ctx.mask_le[ti][e_max]).is_empty() {
            return Some([13; 4]);
        }
    }
    // 2. Unstoppable top opponent master trumps above all NS trumps.
    if opp_t <= ns_t {
        return None;
    }
    if need_ew == 1 {
        let mut mr = [13u8; 4];
        mr[ti] = top_rank(opp_t);
        return Some(mr);
    }
    let top_mask = if ns_t == 0 {
        opp_t
    } else {
        opp_t & !(((1u16 << top_rank(ns_t)) << 1) - 1)
    };
    if (top_mask.count_ones() as u8) < need_ew {
        return None;
    }
    let use_fl = !state.has_cond() && !state.valid_shapes.is_empty();
    let pe_t = state.pinned_e[ti];
    let pw_t = state.pinned_w[ti];
    let pe_cnt = pe_t.count_ones() as u8;
    let pw_cnt = pw_t.count_ones() as u8;
    let pe_played = state.played_e[ti];
    let (mut te, mut tw, mut tf) = (0u8, 0u8, 0u8);
    let mut m = top_mask;
    while m != 0 {
        let r = 15 - m.leading_zeros() as u8;
        let bit = 1u16 << r;
        m ^= bit;
        if (pe_t & bit) != 0 {
            te += 1;
        } else if (pw_t & bit) != 0 {
            tw += 1;
        } else if use_fl {
            tf += 1;
        }
        let ok = te >= need_ew
            || tw >= need_ew
            || (use_fl && {
                let e_ok = te + tf >= need_ew && {
                    let req = pe_played
                        .saturating_add(pe_cnt)
                        .saturating_add(need_ew - te) as usize;
                    req <= 13 && !state.valid_shapes.and(ctx.mask_ge[ti][req]).is_empty()
                };
                e_ok || (tw + tf >= need_ew && {
                    let w_req = pw_cnt.saturating_add(need_ew - tw);
                    opp_rem >= w_req && {
                        let emax = pe_played.saturating_add(opp_rem - w_req).min(13) as usize;
                        !state.valid_shapes.and(ctx.mask_le[ti][emax]).is_empty()
                    }
                })
            });
        if ok {
            let mut mr = [13u8; 4];
            mr[ti] = r;
            return Some(mr);
        }
    }
    None
}

/// Exact mid-trick declarer card-dominance pruning when the continuation after playing `c` has
/// zero remaining slack (`need_rem' == rem'`, so any winning NS strategy must win every remaining
/// trick). In a zero-slack continuation, within the same suit `s` and identical current-trick
/// outcome (both beating `best_card` at `trick_len == 3`, or both non-beating), a lower card
/// `c_lo` strictly dominates a higher card `c_hi` whenever partner holds no card strictly between
/// `c_lo` and `c_hi` (coupling `c_hi` where `c_hi`'s winning strategy plays `c_lo` preserves every
/// trick winner and partner overtake/underplay). Updates `dom_min_rank` for exact `PartitionTT`
/// soundness whenever a dominated move is pruned.
#[inline]
pub(crate) fn prune_zero_slack_declarer_moves_no_runs(
    state: &State,
    ctx: &RootContext,
    zero_slack_now: bool,
    moves: &mut MoveBuf,
) {
    let dummy_runs = [(0u8, 0u8); 52];
    let mut dummy_mr = [13u8; 4];
    prune_zero_slack_declarer_moves(
        state,
        ctx,
        zero_slack_now,
        &dummy_runs,
        moves,
        &mut dummy_mr,
    );
}

#[inline]
fn prune_zero_slack_declarer_moves(
    state: &State,
    ctx: &RootContext,
    zero_slack_now: bool,
    run_bounds: &[(u8, u8); 52],
    moves: &mut MoveBuf,
    dom_min_rank: &mut [u8; 4],
) {
    let tl = state.trick_len;
    if !zero_slack_now && tl != 3 {
        return;
    }
    let player = state.current_player();
    let p_hand = state.ns_cards[1 - player.ns_index()];
    let led_suit = state.trick_cards[0].suit();
    let (winner, best_card) = current_trick_best(state, ctx.trump);
    let partner_winning = winner == player.partner();
    let best_s = best_card.suit_idx();
    let best_r = best_card.rank();

    // Highest kept representative rank per `(category, suit)`:
    // category 0 = non-beating (zero-slack continuation), category 1 = 4th-hand beating (zero-slack).
    // `legal_moves_equiv` emits declarer cards from highest to lowest within each suit, so process
    // ascending by scanning in reverse or tracking the lowest kept card in two tiny passes.
    let mut kept_lo = [[13u8; 4]; 2];
    let mut keep = [true; 32];
    let n = moves.len();
    // Pass 1 (reverse = ascending rank within each suit): prune dominated higher cards.
    for i in (0..n).rev() {
        let c = moves[i];
        let s = c.suit_idx();
        let r = c.rank();
        let beats = card_beats(c, best_card, led_suit, ctx.trump);
        let cat = if zero_slack_now {
            if tl == 3 {
                if !beats && !partner_winning {
                    // Losing trick at zero slack immediately fails `target_total_ns`.
                    keep[i] = false;
                    if s == best_s {
                        dom_min_rank[best_s] = dom_min_rank[best_s].min(best_r);
                    }
                    continue;
                }
                beats as usize
            } else if !beats {
                0
            } else {
                continue;
            }
        } else {
            // `tl == 3` and `need_rem + 1 == rem`: only losing plays enter zero-slack continuation.
            if !beats && !partner_winning {
                0
            } else {
                continue;
            }
        };
        let prev = kept_lo[cat][s];
        if prev < r {
            let between = ((1u16 << r) - 1) & !(((1u16 << prev) << 1) - 1);
            if (p_hand[s] & between) == 0 {
                keep[i] = false;
                if p_hand[s] != 0 {
                    let clamp_r = if (p_hand[s] & ((1u16 << prev) - 1)) != 0 {
                        run_bounds[Card::new(Suit::from_usize(s), prev).0 as usize].0
                    } else {
                        r
                    };
                    dom_min_rank[s] = dom_min_rank[s].min(clamp_r);
                }
                if cat == 0 && tl < 3 && s == best_s {
                    dom_min_rank[best_s] = dom_min_rank[best_s].min(best_r);
                }
                continue;
            }
        }
        kept_lo[cat][s] = r;
    }
    let mut w = 0usize;
    for i in 0..n {
        if keep[i] {
            moves[w] = moves[i];
            w += 1;
        }
    }
    moves.truncate(w);
}

fn update_trick_min_rank(trick_lead: Player, next: &State, min_rank: &mut [u8; 4]) {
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

/// Pick up to `max_count` diverse active shape indices from `state.valid_shapes`:
/// first, last, max/min trump length (if trump), max/min suit imbalance, plus evenly spaced.
fn select_diverse_shapes(state: &State, ctx: &RootContext, max_count: usize) -> Vec<usize> {
    let active: Vec<usize> = state.valid_shapes.iter_ones().collect();
    if active.len() <= max_count {
        return active;
    }

    let mut chosen = Vec::with_capacity(max_count);
    #[inline]
    fn push_unique(chosen: &mut Vec<usize>, idx: usize, max_count: usize) {
        if chosen.len() < max_count && !chosen.contains(&idx) {
            chosen.push(idx);
        }
    }

    // 1. First and last active shapes.
    push_unique(&mut chosen, active[0], max_count);
    push_unique(&mut chosen, active[active.len() - 1], max_count);

    // 2. Max and min trump length (if trump contract).
    if let Some(trump_suit) = ctx.trump {
        let ts = trump_suit.index();
        let mut max_t_idx = active[0];
        let mut min_t_idx = active[0];
        let mut max_t = ctx.shapes[max_t_idx][ts];
        let mut min_t = max_t;
        for &idx in &active[1..] {
            let t = ctx.shapes[idx][ts];
            if t > max_t {
                max_t = t;
                max_t_idx = idx;
            }
            if t < min_t {
                min_t = t;
                min_t_idx = idx;
            }
        }
        push_unique(&mut chosen, max_t_idx, max_count);
        push_unique(&mut chosen, min_t_idx, max_count);
    }

    // 3. Most imbalanced (max sum of squares) and most balanced (min sum of squares).
    let imbalance = |idx: usize| -> u16 {
        let s = ctx.shapes[idx];
        (s[0] as u16) * (s[0] as u16)
            + (s[1] as u16) * (s[1] as u16)
            + (s[2] as u16) * (s[2] as u16)
            + (s[3] as u16) * (s[3] as u16)
    };
    let mut max_imb_idx = active[0];
    let mut min_imb_idx = active[0];
    let mut max_imb = imbalance(max_imb_idx);
    let mut min_imb = max_imb;
    for &idx in &active[1..] {
        let imb = imbalance(idx);
        if imb > max_imb {
            max_imb = imb;
            max_imb_idx = idx;
        }
        if imb < min_imb {
            min_imb = imb;
            min_imb_idx = idx;
        }
    }
    push_unique(&mut chosen, max_imb_idx, max_count);
    push_unique(&mut chosen, min_imb_idx, max_count);

    // 4. Fill remaining slots with evenly spaced indices across `active`.
    let remaining = max_count.saturating_sub(chosen.len());
    if remaining > 0 {
        for i in 1..=remaining {
            let pos = (i * (active.len() - 1)) / (remaining + 1);
            push_unique(&mut chosen, active[pos], max_count);
        }
    }
    // Fallback if evenly spaced collided with already-chosen indices.
    if chosen.len() < max_count {
        for &idx in &active {
            push_unique(&mut chosen, idx, max_count);
            if chosen.len() >= max_count {
                break;
            }
        }
    }

    chosen
}

/// If `card` belongs to a single-owner touching equivalence run whose top card is guaranteed
/// to have the exact same Sure Tricks value as `card`, returns that top representative card.
fn find_exact_equiv_rep(state: &State, ctx: &RootContext, card: Card) -> Option<Card> {
    let player = state.current_player();
    let s = card.suit_idx();
    let bit = card.bit();
    let bucket = match player {
        Player::North | Player::South => state.ns_cards[player.ns_index()][s],
        Player::East | Player::West => {
            let pinned = if player == Player::East {
                state.pinned_e[s]
            } else {
                state.pinned_w[s]
            };
            if (pinned & bit) != 0 {
                pinned
            } else if (state.floating[s] & bit) != 0 {
                let partner_to_play = state.trick_len < 2;
                let partner_can_compare = if let Some(led_s) = state.led_suit() {
                    if led_s.index() == s {
                        partner_to_play
                    } else {
                        partner_to_play && ctx.trump == Some(Suit::from_usize(s))
                    }
                } else {
                    true
                };
                if partner_can_compare {
                    return None;
                }
                state.floating[s]
            } else {
                return None;
            }
        }
    };

    let live = state.live_cards_in_suit(s);
    let mut top = card.rank();

    let mut above = live & (!0u16 << (card.rank() + 1));
    while above != 0 {
        let r = above.trailing_zeros() as u8;
        let b = 1u16 << r;
        above &= !b;
        if (bucket & b) == 0 {
            break;
        }
        top = r;
    }

    if top != card.rank() {
        Some(Card::new(card.suit(), top))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{parse_hand, DealProblem};

    fn verify_move_scores(problem: &DealProblem, played: &[&str]) {
        let (ctx, mut state) = RootContext::build(problem).expect("valid problem");
        for &card_str in played {
            let card = Card::parse(card_str).expect("valid card");
            state = state.apply_move(&ctx, card).expect("legal played card");
        }

        let mut solver = Solver::new(SolveConfig::default());
        let root_res = solver.solve(&state, &ctx);
        assert!(!root_res.aborted);

        let mut callback_count = 0usize;
        let (scores, aborted) = solver.score_legal_moves(&state, &ctx, |_, _| {
            callback_count += 1;
        });
        assert!(!aborted);
        assert_eq!(callback_count, scores.len());

        let mut all_moves = Vec::new();
        state.legal_moves_all(&ctx, &mut all_moves);
        assert_eq!(
            scores.len(),
            all_moves.len(),
            "every legal move must be scored"
        );

        for &c in &all_moves {
            let entry = scores.iter().find(|&&(sc, _)| sc == c);
            assert!(entry.is_some(), "missing score for {:?}", c);
        }

        if state.current_player().is_declarer_side() {
            assert_eq!(
                scores.iter().map(|&(_, s)| s).max(),
                Some(root_res.sure_tricks),
                "max move score on declarer turn must equal root sure_tricks"
            );
        } else {
            assert_eq!(
                scores.iter().map(|&(_, s)| s).min(),
                Some(root_res.sure_tricks),
                "min move score on defender turn must equal root sure_tricks"
            );
        }

        // Cross-check every single move score against a fresh cold solve.
        for &(c, score) in &scores {
            let next = state.apply_move(&ctx, c).expect("legal move");
            let mut fresh = Solver::new(SolveConfig::default());
            let fresh_res = fresh.solve(&next, &ctx);
            assert_eq!(
                score, fresh_res.sure_tricks,
                "score mismatch for {:?}",
                c
            );
        }
    }

    #[test]
    fn score_legal_moves_declarer_and_defender_turns() {
        // 1. Declarer turn in NT with touching cards (AKQ and 5432).
        let p1 = DealProblem {
            north: parse_hand("AKQ.54.32.").unwrap(),
            south: parse_hand("32.AK.AKQ.").unwrap(),
            opp_cards: parse_hand("JT987.QJT9.JT987.").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        verify_move_scores(&p1, &[]);
        // Defender (East) turn following suit with a floating run of 5 cards (JT987).
        verify_move_scores(&p1, &["SA"]);
        // South (3rd hand) turn.
        verify_move_scores(&p1, &["SA", "S7"]);
        // West (4th hand) turn with floating run.
        verify_move_scores(&p1, &["SA", "S7", "S2"]);

        // 2. Trump contract with defender on lead.
        let p2 = DealProblem {
            north: parse_hand("AK2.Q3.54.").unwrap(),
            south: parse_hand("Q43.A2.AK.").unwrap(),
            opp_cards: parse_hand("JT98.KJT98.QJT98.").unwrap(),
            trump: Some(Suit::Spades),
            lead: Player::East,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        verify_move_scores(&p2, &[]);
        // South following to East's lead.
        verify_move_scores(&p2, &["HK"]);
        // West in 3rd hand.
        verify_move_scores(&p2, &["HK", "H2"]);
    }

    #[test]
    fn two_branch_union_and_following_hints_negative_tt_soundness() {
        // Two-way disjunctive choice + nested hint rollback + unconditional negative TT caching:
        // verify `can_make_following_hints` under wrong hints never poisons subsequent `can_make`,
        // and `State::with_two_branch_union` agrees with exact unpruned `Solver::can_make`.
        let prob = DealProblem {
            north: parse_hand("AQ.AQ.54.").unwrap(),
            south: parse_hand("32.32.AK.").unwrap(),
            opp_cards: parse_hand("K987.K987.9876.").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let k = 1u16 << 11;
        let (mut kw_s, mut kw_h) = (root, root);
        kw_s.pinned_w[0] |= k;
        kw_s.floating[0] &= !k;
        kw_s.valid_shapes = kw_s.valid_shapes.and(ctx.mask_le[0][3]);
        kw_h.pinned_w[1] |= k;
        kw_h.floating[1] &= !k;
        kw_h.valid_shapes = kw_h.valid_shapes.and(ctx.mask_le[1][3]);

        // Disjunctive union ♠K(W) ∪ ♥K(W) makes 5 tricks (one finesse suffices), not 6 (needs both).
        let u = State::with_two_branch_union(&kw_s, &kw_h, &ctx).unwrap();
        let mut solver = Solver::new(SolveConfig {
            use_quick_tricks: false,
            ..SolveConfig::default()
        });
        assert!(!solver.can_make(&u, &ctx, 6).0);
        // Record ♠-finesse strategy from `kw_s` at target 5, then test nested rollback on `kw_h`
        // (fails under ♠-finesse hints when ♠K is in East, yet `kw_h` still makes 5 unrestricted!).
        let outer = solver.begin_hint_tx();
        assert!(solver.can_make(&kw_s, &ctx, 5).0);
        let root_hint = solver.probe_strategy_hint(&root, ctx.trump);
        assert!(root_hint.is_some());
        let inner = solver.begin_hint_tx();
        assert!(!solver.can_make_following_hints(&kw_h, &ctx, 5));
        assert!(solver.last_hint_restricted());
        solver.finish_hint_tx(inner, false);
        assert_eq!(solver.probe_strategy_hint(&root, ctx.trump), root_hint);
        assert!(solver.can_make(&kw_h, &ctx, 5).0, "restricted hint failure must not poison TT");
        // Both finesses succeed in sequence on ♠K(W) ∪ ♥K(W) for target 5!
        assert!(solver.can_make(&u, &ctx, 5).0);
        solver.finish_hint_tx(outer, false);
        assert_eq!(solver.probe_strategy_hint(&root, ctx.trump), None);
    }

    #[test]
    fn public_strategy_key_relative_rank_and_all_falsecards_zero_fusion() {
        // 1. Touching defender honors (QJT below AK, above 9) collapse to one key both mid-trick
        //    and after the trick; spot cards split by an NS card (8 vs 6 around 7) stay distinct.
        let prob = DealProblem {
            north: parse_hand("AK7.A2..").unwrap(),
            south: parse_hand("932.K3..").unwrap(),
            opp_cards: parse_hand("QJT865.QJ98..").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let after_sa = root.apply_move(&ctx, Card::parse("SA").unwrap()).unwrap();
        let mid_sq = after_sa.apply_move(&ctx, Card::parse("SQ").unwrap()).unwrap();
        let mid_sj = after_sa.apply_move(&ctx, Card::parse("SJ").unwrap()).unwrap();
        let mid_st = after_sa.apply_move(&ctx, Card::parse("ST").unwrap()).unwrap();
        assert_eq!(public_strategy_key(&mid_sq, None), public_strategy_key(&mid_sj, None));
        assert_eq!(public_strategy_key(&mid_sq, None), public_strategy_key(&mid_st, None));

        let finish = |st: State| {
            st.apply_move(&ctx, Card::parse("S2").unwrap())
                .unwrap()
                .apply_move(&ctx, Card::parse("S5").unwrap())
                .unwrap()
        };
        let post_sq = finish(mid_sq);
        let post_st = finish(mid_st);
        let post_s8 = finish(after_sa.apply_move(&ctx, Card::parse("S8").unwrap()).unwrap());
        let post_s6 = finish(after_sa.apply_move(&ctx, Card::parse("S6").unwrap()).unwrap());
        assert_eq!(public_strategy_key(&post_sq, None), public_strategy_key(&post_st, None));
        assert_ne!(public_strategy_key(&post_sq, None), public_strategy_key(&post_s8, None));
        assert_ne!(public_strategy_key(&post_s8, None), public_strategy_key(&post_s6, None));

        // 1b. When a defender leads above vs below 2nd-hand declarer's card (which leaves `ns_rem`
        //     once played), 4th-hand declarer's key must distinguish partner winning vs beaten
        //     while still collapsing touching leads on the same side of partner's card.
        let prob_mid = DealProblem {
            north: parse_hand("8.AK..").unwrap(),
            south: parse_hand("A2.2..").unwrap(),
            opp_cards: parse_hand("JT764.3..").unwrap(),
            trump: None,
            lead: Player::West,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx_m, root_m) = RootContext::build(&prob_mid).unwrap();
        let fourth = |w_lead: &str| {
            root_m
                .apply_move(&ctx_m, Card::parse(w_lead).unwrap())
                .unwrap()
                .apply_move(&ctx_m, Card::parse("S8").unwrap())
                .unwrap()
                .apply_move(&ctx_m, Card::parse("S4").unwrap())
                .unwrap()
        };
        let (k_j, k_t, k_7, k_6) = (
            public_strategy_key(&fourth("SJ"), None),
            public_strategy_key(&fourth("ST"), None),
            public_strategy_key(&fourth("S7"), None),
            public_strategy_key(&fourth("S6"), None),
        );
        assert_eq!(k_j, k_t);
        assert_eq!(k_7, k_6);
        assert_ne!(k_j, k_7);
        let mut slv_m = Solver::new(SolveConfig::default());
        assert!(slv_m.can_make(&root_m, &ctx_m, 3).0);
        assert!(slv_m.can_make_following_hints(&root_m, &ctx_m, 3));

        // 2. Recorded hint strategy on a pinned+floating touching-honor state must defeat EVERY
        //    uncollapsed legal defender falsecard (`legal_moves_all`), verifying zero fusion.
        let prob2 = DealProblem {
            north: parse_hand("AJT.A2..").unwrap(),
            south: parse_hand("432.K3..").unwrap(),
            opp_cards: parse_hand("KQ9876.QJT9..").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx2, root2) = RootContext::build(&prob2).unwrap();
        let (sk, sq, s9) = (1u16 << 11, 1u16 << 10, 1u16 << 7);
        let (mut b1, mut b2) = (root2, root2);
        // b1: West holds touching KQ; b2: West holds K9 (East may hold Q). Target 4 makes on both.
        b1.pinned_w[0] |= sk | sq;
        b1.floating[0] &= !(sk | sq);
        b1.valid_shapes = b1.valid_shapes.and(ctx2.mask_le[0][4]);
        b2.pinned_w[0] |= sk | s9;
        b2.floating[0] &= !(sk | s9);
        b2.valid_shapes = b2.valid_shapes.and(ctx2.mask_le[0][4]);
        let u = State::with_two_branch_union(&b1, &b2, &ctx2).unwrap();

        let mut solver = Solver::new(SolveConfig {
            use_quick_tricks: false,
            ..SolveConfig::default()
        });
        assert!(solver.can_make(&u, &ctx2, 4).0);
        // Fill any TT-transposed subtrees without quick-trick short-circuiting, then verify both
        // strict-hint evaluation and an explicit uncollapsed all-legal-defender-card walk
        // (`legal_moves_all`, every touching honor & spot falsecard, zero strategy fusion).
        let mut locked = crate::exact_sd::LockedHintSet::new();
        assert!(
            crate::exact_sd::extend_strict_hints_with_hull(
                &[b1, b2],
                root2.valid_shapes,
                &mut locked,
                &ctx2,
                4,
                &mut solver,
                100_000,
                100_000,
                0,
            )
            .0
        );
        assert!(
            crate::exact_sd::can_make_union_strict_hints_with_hull(
                &[b1, b2],
                root2.valid_shapes,
                &ctx2,
                4,
                &solver,
                100_000,
            )
            .0
        );

        fn verify_all_falsecards(
            solver: &Solver,
            st: &State,
            hull: crate::types::ShapeSet,
            ctx: &RootContext,
            target: u8,
        ) -> bool {
            if st.tricks_ns >= target {
                return true;
            }
            if st.tricks_ns + st.remaining_tricks_ctx(ctx) < target {
                return false;
            }
            if st.trick_len == 0
                && crate::union_solver::public_hull_quick_tricks_makes(
                    st,
                    hull,
                    ctx,
                    target - st.tricks_ns,
                )
            {
                return true;
            }
            let mut moves = Vec::new();
            st.legal_moves_all(ctx, &mut moves);
            if st.current_player().is_declarer_side() {
                let h = if let Some(h) = solver.probe_strategy_hint(st, ctx.trump) {
                    h
                } else {
                    // Forced single equivalent run (e.g. singleton or lone touching pair) is 100% public.
                    let mut eq = crate::state::MoveBuf::new();
                    st.legal_moves_equiv_buf(ctx, &mut eq);
                    if eq.len() == 1 {
                        eq[0]
                    } else {
                        return false;
                    }
                };
                moves.contains(&h)
                    && verify_all_falsecards(
                        solver,
                        &st.apply_move(ctx, h).unwrap(),
                        hull,
                        ctx,
                        target,
                    )
            } else {
                moves.into_iter().all(|c| {
                    verify_all_falsecards(
                        solver,
                        &st.apply_move(ctx, c).unwrap(),
                        hull,
                        ctx,
                        target,
                    )
                })
            }
        }
        assert!(verify_all_falsecards(&solver, &b1, root2.valid_shapes, &ctx2, 4));
        assert!(verify_all_falsecards(&solver, &b2, root2.valid_shapes, &ctx2, 4));
    }

    #[test]
    fn dual_polarity_witness_pruning_soundness_6card() {
        // Exercises `rem >= 6` dual-polarity root & shallow OR-node DD-witness pruning across
        // declarer-lead and mid-trick defender-turn roots vs `use_quick_tricks: false`.
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng << 7;
            rng ^= rng >> 9;
            rng
        };
        let mut fast = Solver::new(SolveConfig {
            tt_mb: 2,
            use_quick_tricks: true,
            ..SolveConfig::default()
        });
        let mut exact = Solver::new(SolveConfig {
            tt_mb: 2,
            use_quick_tricks: false,
            ..SolveConfig::default()
        });
        for idx in 0..24u64 {
            let mut deck: [u8; 24] = core::array::from_fn(|i| {
                let s = (i / 6) as u8;
                let r = (7 + (i % 6)) as u8;
                s * 13 + r
            });
            for i in (1..24).rev() {
                let j = (next_u64() as usize) % (i + 1);
                deck.swap(i, j);
            }
            let mut hands = [[0u16; 4]; 3];
            for (k, &cid) in deck.iter().enumerate() {
                let h = if k < 6 { 0 } else if k < 12 { 1 } else { 2 };
                hands[h][(cid / 13) as usize] |= 1u16 << (cid % 13);
            }
            let mut pe = [0u16; 4];
            let mut pw = [0u16; 4];
            for s in 0..4 {
                if hands[2][s] != 0 && (next_u64() & 3) == 0 {
                    let b = 1u16 << (15 - hands[2][s].leading_zeros() as u8);
                    if (next_u64() & 1) == 0 {
                        pe[s] |= b;
                    } else {
                        pw[s] |= b;
                    }
                }
            }
            let trump = match idx % 3 {
                0 => None,
                1 => Some(Suit::Spades),
                _ => Some(Suit::Hearts),
            };
            let lead = if idx % 2 == 0 { Player::North } else { Player::West };
            let (ctx, mut st) = RootContext::build(&DealProblem {
                north: hands[0],
                south: hands[1],
                opp_cards: hands[2],
                trump,
                lead,
                pinned_east: pe,
                pinned_west: pw,
                allowed_east_shapes: None,
            })
            .unwrap();
            let sidx = st.valid_shapes.iter_ones().next().unwrap();
            if idx % 4 >= 2 {
                let mut one = crate::types::ShapeSet::EMPTY;
                one.set(sidx);
                st.valid_shapes = one;
                st.propagate_forced_pins(&ctx);
            }
            for hi in [false, true] {
                let (eh, wh) = st.extract_witness_for_shape_polarity(&ctx, sidx, hi).unwrap();
                let sh = ctx.shapes[sidx];
                for s in 0..4 {
                    assert_eq!(eh[s] & wh[s], 0);
                    assert_eq!(eh[s] | wh[s], st.pinned_e[s] | st.pinned_w[s] | st.floating[s]);
                    assert_eq!(eh[s] & st.pinned_e[s], st.pinned_e[s]);
                    assert_eq!(wh[s] & st.pinned_w[s], st.pinned_w[s]);
                    assert_eq!(eh[s].count_ones() as u8, sh[s]);
                }
            }
            // On West-lead cases, advance 2 plies to test defender-turn (`trick_len == 2`) entry.
            if lead == Player::West {
                for _ in 0..2 {
                    let mut mvs = Vec::new();
                    st.legal_moves_equiv(&ctx, &mut mvs);
                    st = st.apply_move(&ctx, mvs[0]).unwrap();
                }
            }
            let tgt = (2 + (idx % 4)) as u8;
            fast.clear();
            exact.clear();
            let (f_ok, _) = fast.can_make(&st, &ctx, tgt);
            let (e_ok, _) = exact.can_make(&st, &ctx, tgt);
            assert_eq!(f_ok, e_ok, "mismatch on 6-card case {idx} (tgt={tgt})");

            // Warm-TT spot-card swap perturbation: swap the lowest card of one owner bucket with
            // a nearby low card of another bucket in the same suit WITHOUT clearing `fast`'s
            // `PartitionTT`, directly exercising `dd_mr` winning-ranks entries from dual-DD
            // refutation across both single-shape and multi-shape buckets (and high-slack targets).
            for s in 0..4 {
                let fl = st.floating[s];
                let n0 = st.ns_cards[0][s];
                let n1 = st.ns_cards[1][s];
                let pe_s = st.pinned_e[s];
                if fl != 0 && (n0 | n1 | pe_s) != 0 {
                    let b_fl = fl & fl.wrapping_neg();
                    let mut st2 = st;
                    if n0 != 0 {
                        let b_n = n0 & n0.wrapping_neg();
                        st2.floating[s] = (fl ^ b_fl) | b_n;
                        st2.ns_cards[0][s] = (n0 ^ b_n) | b_fl;
                    } else if pe_s != 0 {
                        let b_e = pe_s & pe_s.wrapping_neg();
                        st2.floating[s] = (fl ^ b_fl) | b_e;
                        st2.pinned_e[s] = (pe_s ^ b_e) | b_fl;
                    } else {
                        let b_s = n1 & n1.wrapping_neg();
                        st2.floating[s] = (fl ^ b_fl) | b_s;
                        st2.ns_cards[1][s] = (n1 ^ b_s) | b_fl;
                    }
                    let (f2, _) = fast.can_make(&st2, &ctx, tgt);
                    exact.clear();
                    let (e2, _) = exact.can_make(&st2, &ctx, tgt);
                    assert_eq!(
                        f2, e2,
                        "warm-TT dd_mr swap mismatch on case {idx} suit {s} (tgt={tgt})"
                    );
                }
            }
        }
    }

    #[test]
    fn hint_table_lossless_collision_tombstone_and_dirty_dedup() {
        let mut solver = Solver::new(SolveConfig {
            tt_mb: 1,
            ..Default::default()
        });
        assert!(solver.hint_tt_is_empty());

        // Six distinct 56-bit tags sharing the exact same 4-way bucket (`(key >> 8) & (N - 4)`).
        let bucket_bits = 0x1234usize << 8;
        let keys: [u64; 6] =
            std::array::from_fn(|i| ((i as u64 + 1) << 36) | (bucket_bits as u64));
        let cards: [Card; 6] = std::array::from_fn(|i| Card(i as u8));

        // Rolled-back transactions keep `hint_tt_is_empty()` exact and deduplicate `dirty_slots`.
        for _ in 0..8 {
            let tx = solver.begin_hint_tx();
            for i in 0..6 {
                solver.record_strategy_hint_key(keys[i], cards[i]);
            }
            assert!(!solver.hint_tt_is_empty());
            solver.finish_hint_tx(tx, false);
            assert!(solver.hint_tt_is_empty());
        }
        assert!(solver.hints.dirty_slots.len() <= 4);

        // Zero eviction across >4 same-bucket keys + order-invariant `apply_hint_overlay`.
        let mut overlay = FastHashMap::default();
        for i in 0..6 {
            solver.record_strategy_hint_key(keys[i], cards[i]);
        }
        solver.drain_hint_writes_into(&mut overlay);
        assert_eq!(overlay.len(), 6);
        for i in 0..6 {
            assert_eq!(solver.probe_strategy_hint_key(keys[i]), Some(cards[i]));
        }
        let mut rev_solver = Solver::new(SolveConfig {
            tt_mb: 1,
            ..Default::default()
        });
        for i in (0..6).rev() {
            rev_solver.record_strategy_hint_key(keys[i], cards[i]);
        }
        let mut rev_overlay = FastHashMap::default();
        rev_solver.drain_hint_writes_into(&mut rev_overlay);
        solver.apply_hint_overlay(&rev_overlay);
        for i in 0..6 {
            assert_eq!(solver.probe_strategy_hint_key(keys[i]), Some(cards[i]));
        }

        // `replay_unlocked_empty_hints` inserts into a full bucket without overwriting or evicting
        // existing or locked keys.
        let k7 = (9u64 << 36) | (bucket_bits as u64);
        let mut locked = FastHashSet::default();
        locked.insert(keys[0]);
        solver.replay_unlocked_empty_hints(
            &[
                (keys[0], Some(Card(40))),
                (keys[5], Some(Card(41))),
                (k7, Some(Card(42))),
            ],
            &locked,
        );
        assert_eq!(solver.probe_strategy_hint_key(keys[0]), Some(cards[0]));
        assert_eq!(solver.probe_strategy_hint_key(keys[5]), Some(cards[5]));
        assert_eq!(solver.probe_strategy_hint_key(k7), Some(Card(42)));
        solver.drain_hint_writes_into(&mut overlay);
        assert_eq!(overlay.get(&k7), Some(&Card(42)));

        // Transactional `clear_strategy_hint_key`: rollback restores both slot and overflow keys;
        // commit propagates deletion tombstones into `overlay`.
        let bad_tx = solver.begin_hint_tx();
        solver.clear_strategy_hint_key(keys[1]);
        solver.clear_strategy_hint_key(keys[5]);
        assert_eq!(solver.probe_strategy_hint_key(keys[1]), None);
        assert_eq!(solver.probe_strategy_hint_key(keys[5]), None);
        solver.finish_hint_tx(bad_tx, false);
        assert_eq!(solver.probe_strategy_hint_key(keys[1]), Some(cards[1]));
        assert_eq!(solver.probe_strategy_hint_key(keys[5]), Some(cards[5]));

        let ok_tx = solver.begin_hint_tx();
        solver.clear_strategy_hint_key(keys[1]);
        solver.clear_strategy_hint_key(keys[5]);
        solver.finish_hint_tx(ok_tx, true);
        solver.drain_hint_writes_into(&mut overlay);
        assert!(!overlay.contains_key(&keys[1]));
        assert!(!overlay.contains_key(&keys[5]));
        assert_eq!(overlay.len(), 5);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let active = solver.active_hint_entries();
            assert_eq!(active.len(), 5);
            rev_solver.reset_worker_with_hints(&active, true);
            for (&k, &c) in &overlay {
                assert_eq!(rev_solver.probe_strategy_hint_key(k), Some(c));
            }
            assert_eq!(rev_solver.probe_strategy_hint_key(keys[1]), None);
            assert_eq!(rev_solver.probe_strategy_hint_key(keys[5]), None);
        }

        solver.clear_hint_tt();
        assert!(solver.hint_tt_is_empty());
        assert_eq!(solver.probe_strategy_hint_key(keys[0]), None);
        assert_eq!(solver.probe_strategy_hint_key(k7), None);
    }

    #[test]
    fn trump_refute_zero_slack_dominance_and_rank_invariance() {
        // 1. Exact agreement between full pruning (`opp_trump_tricks_refute` +
        //    `prune_zero_slack_declarer_moves` + PartitionTT reuse across targets) and completely
        //    unpruned minimax across 120 pseudo-random 5-card trump/NT deals (including mid-trick
        //    entries, pinned cards, and 2-branch conditional unions).
        let mut seed: u64 = 0xC390_5017_E2A1_BEEF;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut fast = Solver::new(SolveConfig {
            tt_mb: 2,
            max_nodes: None,
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        });
        let mut raw = Solver::new(SolveConfig {
            tt_mb: 1,
            max_nodes: None,
            use_quick_tricks: false,
            use_dd_upper_bound: false,
        });
        let n_deals = if cfg!(debug_assertions) { 120 } else { 1_200 };
        for idx in 0..n_deals {
            let mut deck = [0u8; 20];
            for (i, slot) in deck.iter_mut().enumerate() {
                // Sparse ranks across 4 suits to exercise partner-gap dominance & master trumps.
                let s = (i % 4) as u8;
                let r = ((i / 4) * 2 + ((next_u64() as usize) & 1)).min(12) as u8;
                *slot = s * 13 + r;
            }
            // Deduplicate onto 20 distinct cards.
            let mut used = 0u64;
            for slot in &mut deck {
                while (used & (1u64 << *slot)) != 0 {
                    *slot = (next_u64() % 52) as u8;
                }
                used |= 1u64 << *slot;
            }
            for i in (1..20).rev() {
                let j = (next_u64() as usize) % (i + 1);
                deck.swap(i, j);
            }
            let mut hands = [[0u16; 4]; 4];
            for (i, &cid) in deck.iter().enumerate() {
                hands[i / 5][(cid / 13) as usize] |= 1u16 << (cid % 13);
            }
            let opp = [
                hands[1][0] | hands[3][0],
                hands[1][1] | hands[3][1],
                hands[1][2] | hands[3][2],
                hands[1][3] | hands[3][3],
            ];
            let mut pe = [0u16; 4];
            let mut pw = [0u16; 4];
            if idx % 3 == 1 {
                for s in 0..4 {
                    if hands[1][s] != 0 && (next_u64() & 1) == 0 {
                        pe[s] |= 1u16 << (15 - hands[1][s].leading_zeros() as u8);
                    }
                    if hands[3][s] != 0 && (next_u64() & 3) == 0 {
                        pw[s] |= 1u16 << (hands[3][s].trailing_zeros() as u8);
                    }
                }
            }
            let trump = if idx % 4 == 3 {
                None
            } else {
                Some(Suit::from_usize(idx % 3))
            };
            let lead = Player::from_usize(idx % 4);
            let prob = DealProblem {
                north: hands[0],
                south: hands[2],
                opp_cards: opp,
                trump,
                lead,
                pinned_east: pe,
                pinned_west: pw,
                allowed_east_shapes: None,
            };
            let (ctx, mut st) = RootContext::build(&prob).unwrap();
            // Exercise 2-branch conditional unions (`has_cond()`) on every 5th deal as well.
            if idx % 5 == 2 {
                let fl_cards: Vec<(usize, u16)> = (0..4)
                    .flat_map(|s| {
                        let m = st.floating[s];
                        (0..13u8)
                            .filter(move |&r| (m & (1u16 << r)) != 0)
                            .map(move |r| (s, 1u16 << r))
                    })
                    .collect();
                if fl_cards.len() >= 2 {
                    let (s1, b1) = fl_cards[0];
                    let (s2, b2) = fl_cards[fl_cards.len() - 1];
                    let mut a = st;
                    a.pinned_e[s1] |= b1;
                    a.floating[s1] ^= b1;
                    a.propagate_forced_pins(&ctx);
                    let mut b = st;
                    b.pinned_w[s2] |= b2;
                    b.floating[s2] ^= b2;
                    b.propagate_forced_pins(&ctx);
                    if !a.valid_shapes.is_empty() && !b.valid_shapes.is_empty() {
                        if let Some(cu) = State::with_two_branch_union(&a, &b, &ctx) {
                            st = cu;
                        }
                    }
                }
            }
            for _ in 0..(idx % 4) {
                let mut mvs = Vec::new();
                st.legal_moves_equiv(&ctx, &mut mvs);
                if !mvs.is_empty() {
                    st = st
                        .apply_move(&ctx, mvs[(next_u64() as usize) % mvs.len()])
                        .unwrap();
                }
            }
            fast.clear();
            for t in 1..=5u8 {
                raw.clear();
                let (ok_f, _) = fast.can_make(&st, &ctx, t);
                let (ok_r, _) = raw.can_make(&st, &ctx, t);
                assert_eq!(ok_f, ok_r, "mismatch on deal {idx} target {t}");
            }
        }

        // 2. Exact order-preserving card-rank relabeling invariance of `Solver::can_make`
        //    (including identical node counts across high-card vs low-card isomorphic deals).
        let shift = |h: [u16; 4]| [h[0] >> 5, h[1] >> 5, h[2] >> 5, h[3] >> 5];
        let p_hi = DealProblem {
            north: parse_hand("AK.QJ.A9.").unwrap(),
            south: parse_hand("T9.A9.Q8.").unwrap(),
            opp_cards: parse_hand("QJ87.KT87.KJT7.").unwrap(),
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let p_lo = DealProblem {
            north: shift(p_hi.north),
            south: shift(p_hi.south),
            opp_cards: shift(p_hi.opp_cards),
            trump: p_hi.trump,
            lead: p_hi.lead,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx_hi, st_hi) = RootContext::build(&p_hi).unwrap();
        let (ctx_lo, st_lo) = RootContext::build(&p_lo).unwrap();
        for t in 1..=6u8 {
            fast.clear();
            let (ok_hi, _) = fast.can_make(&st_hi, &ctx_hi, t);
            let nodes_hi = fast.nodes();
            fast.clear();
            let (ok_lo, _) = fast.can_make(&st_lo, &ctx_lo, t);
            let nodes_lo = fast.nodes();
            assert_eq!(ok_hi, ok_lo, "rank-shift outcome mismatch at t={t}");
            assert_eq!(nodes_hi, nodes_lo, "rank-shift node mismatch at t={t}");
        }

        // 3. Exact 4th-hand zero-slack off-suit discard `min_rank` clamp when `trick_cards[0..3]`
        //    already contains >= 2 cards in `best_card`'s suit (both `kept == 0` and mixed
        //    ruff/discard `kept > 0`, plus 2-branch conditional union).
        let (ctx581, root581) = RootContext::build(&DealProblem {
            north: [2176, 0, 2112, 0],
            south: [0, 5632, 256, 0],
            opp_cards: [1088, 2304, 5760, 0],
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0, 0, 4096, 0],
            allowed_east_shapes: Some(vec![[1, 0, 3, 0], [1, 1, 2, 0]]),
        })
        .unwrap();
        let mut after581 = root581
            .apply_move(&ctx581, Card::new(Suit::Diamonds, 8))
            .unwrap();
        let mut s581_b = after581;
        let mut sh_a = crate::types::ShapeSet::default();
        sh_a.set(1);
        after581.valid_shapes = sh_a;
        let mut sh_b = crate::types::ShapeSet::default();
        sh_b.set(0);
        s581_b.valid_shapes = sh_b;
        for t in 1..=4u8 {
            fast.clear();
            raw.clear();
            assert_eq!(
                fast.can_make(&after581, &ctx581, t).0,
                raw.can_make(&after581, &ctx581, t).0,
                "4th-hand zero-slack min_rank clamp mismatch at t={t}",
            );
        }
        s581_b.pinned_e = [64, 0, 1664, 0];
        s581_b.pinned_w = [1024, 2304, 4096, 0];
        s581_b.floating = [0; 4];
        let cu581 = State::with_two_branch_union(&after581, &s581_b, &ctx581).unwrap();
        fast.clear();
        raw.clear();
        assert_eq!(fast.can_make(&cu581, &ctx581, 3).0, raw.can_make(&cu581, &ctx581, 3).0);
        assert!(fast.can_make(&cu581, &ctx581, 3).0);
    }
}
