//! Exact symbolic layout-set algebra over `State` and `SingleDummyCombination`:
//! explicit pin extraction/construction, disjoint subtraction, pin compression, generalization,
//! exact intersection/per-shape layout counts (including 2-branch conditional states), and
//! De Morgan Horn failure-clause extraction.

use std::collections::BTreeMap;

use crate::count::count_layouts;
use crate::dominance::{coalesce_flat_clauses, pin_card_to_east, pin_card_to_west, FlatClause};
use crate::exact_sd::SingleDummyCombination;
use crate::solver::Solver;
use crate::state::{RootContext, State};
use crate::types::{Card, ShapeSet, Suit, SuitMask};
use crate::union_solver::can_make_union_following_hints;

/// Expands `state` into 1 or 2 plain (`!has_cond()`) non-empty branch states.
#[inline]
pub(crate) fn for_each_plain_branch(state: &State, ctx: &RootContext, mut f: impl FnMut(State)) {
    if state.has_cond() {
        let (b0, b1) = state.split_cond_branches(ctx);
        if !b0.valid_shapes.is_empty() {
            f(b0);
        }
        if !b1.valid_shapes.is_empty() {
            f(b1);
        }
    } else if !state.valid_shapes.is_empty() {
        f(*state);
    }
}

/// Intersects two plain (`!has_cond()`) compatible states, returning `None` if disjoint.
#[inline]
fn intersect_plain_states(a: &State, b: &State, ctx: &RootContext) -> Option<State> {
    debug_assert!(!a.has_cond() && !b.has_cond());
    let mut valid_shapes = a.valid_shapes.and(b.valid_shapes);
    if valid_shapes.is_empty() {
        return None;
    }
    let mut inter = *a;
    for s in 0..4 {
        let pe = a.pinned_e[s] | b.pinned_e[s];
        let pw = a.pinned_w[s] | b.pinned_w[s];
        if (pe & pw) != 0 {
            return None;
        }
        let all_opp = a.floating[s] | a.pinned_e[s] | a.pinned_w[s];
        let fl = all_opp & !(pe | pw);
        let min_e = (a.played_e[s] as usize) + (pe.count_ones() as usize);
        let max_e = min_e + (fl.count_ones() as usize);
        if min_e > 13 {
            return None;
        }
        valid_shapes = valid_shapes
            .and(ctx.mask_ge[s][min_e])
            .and(ctx.mask_le[s][max_e.min(13)]);
        if valid_shapes.is_empty() {
            return None;
        }
        inter.pinned_e[s] = pe;
        inter.pinned_w[s] = pw;
        inter.floating[s] = fl;
    }
    inter.valid_shapes = valid_shapes;
    Some(inter)
}

/// Computes the exact number of layouts in `S(a) ∩ S(b)`, including when `a` and/or `b` are
/// 2-branch conditional states (via exact inclusion-exclusion over branch intersections).
pub fn intersect_states_count(a: &State, b: &State, ctx: &RootContext) -> u128 {
    let mut a_br = [None, None];
    let mut na = 0usize;
    for_each_plain_branch(a, ctx, |st| {
        a_br[na] = Some(st);
        na += 1;
    });
    let mut b_br = [None, None];
    let mut nb = 0usize;
    for_each_plain_branch(b, ctx, |st| {
        b_br[nb] = Some(st);
        nb += 1;
    });
    // Collect up to 4 plain intersections `A_i ∩ B_j` and evaluate `|⋃_k I_k|` by exact inclusion-exclusion.
    let mut pieces = [State::clone(a); 4];
    let mut np = 0usize;
    for i in 0..na {
        for j in 0..nb {
            if let Some(st) = intersect_plain_states(&a_br[i].unwrap(), &b_br[j].unwrap(), ctx) {
                pieces[np] = st;
                np += 1;
            }
        }
    }
    plain_union_count(&pieces[..np], ctx)
}

/// Exact inclusion-exclusion count `|⋃_{s ∈ slice} S(s)|` for up to 4 plain states.
fn plain_union_count(states: &[State], ctx: &RootContext) -> u128 {
    debug_assert!(states.len() <= 4);
    let n = states.len();
    if n == 0 {
        return 0;
    }
    if n == 1 {
        return count_layouts(&states[0], ctx);
    }
    let mut add = 0u128;
    let mut sub = 0u128;
    for mask in 1usize..(1usize << n) {
        let mut cur: Option<State> = None;
        for (i, st) in states.iter().enumerate() {
            if (mask & (1usize << i)) != 0 {
                cur = match cur {
                    None => Some(*st),
                    Some(prev) => intersect_plain_states(&prev, st, ctx),
                };
                if cur.is_none() {
                    break;
                }
            }
        }
        if let Some(inter) = cur {
            let c = count_layouts(&inter, ctx);
            if mask.count_ones() % 2 == 1 {
                add = add.saturating_add(c);
            } else {
                sub = sub.saturating_add(c);
            }
        }
    }
    add.saturating_sub(sub)
}

/// Computes exact per-shape layout counts covered by `state` (handling both plain and 2-branch
/// conditional states, including overlapping conditional branches via exact inclusion-exclusion).
pub fn add_state_shape_counts(state: &State, ctx: &RootContext, out: &mut [u128]) {
    if state.has_cond() {
        let (b0, b1) = state.split_cond_branches(ctx);
        add_state_shape_counts(&b0, ctx, out);
        add_state_shape_counts(&b1, ctx, out);
        if let Some(inter) = intersect_plain_states(&b0, &b1, ctx) {
            for s_idx in inter.valid_shapes.iter_ones() {
                let mut one = inter;
                one.valid_shapes = ShapeSet::EMPTY;
                one.valid_shapes.set(s_idx);
                if let Some(slot) = out.get_mut(s_idx) {
                    *slot = slot.saturating_sub(count_layouts(&one, ctx));
                }
            }
        }
        return;
    }
    for s_idx in state.valid_shapes.iter_ones() {
        let mut one = *state;
        one.valid_shapes = ShapeSet::EMPTY;
        one.valid_shapes.set(s_idx);
        let w = count_layouts(&one, ctx);
        if w > 0 {
            if let Some(slot) = out.get_mut(s_idx) {
                *slot = slot.saturating_add(w);
            }
        }
    }
}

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
        // When `st.floating[s] == 0` and both sides have extra pins, one side is 100% shape-forced
        // as the complement of the other (e.g. singleton `♣Q(E)` on `e_clubs == 1` auto-forces
        // `♣J5432(W)`, and doubleton `♣QJ(W)` on `w_clubs == 2` auto-forces `♣5432(E)`). Keep only
        // the smaller side (breaking ties by higher rank mask), so singleton/doubleton honor shapes
        // coalesce directly into their 1-pin / 2-pin honor families instead of fragmenting into
        // fake 6-13 pin states that break spot-card equivalence collapsing!
        if st.floating[s] == 0 && extra_e[s] != 0 && extra_w[s] != 0 {
            let ke = extra_e[s].count_ones();
            let kw = extra_w[s].count_ones();
            if ke < kw || (ke == kw && extra_e[s] >= extra_w[s]) {
                extra_w[s] = 0;
            } else {
                extra_e[s] = 0;
            }
        }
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

fn pins_disjoint(
    pe1: &[SuitMask; 4],
    pw1: &[SuitMask; 4],
    pe2: &[SuitMask; 4],
    pw2: &[SuitMask; 4],
) -> bool {
    for s in 0..4 {
        if (pe1[s] & pw2[s]) != 0 || (pw1[s] & pe2[s]) != 0 {
            return true;
        }
    }
    false
}

pub(crate) fn subtract_state_from_region(
    root: &State,
    ctx: &RootContext,
    region: &State,
    sub: &State,
) -> Vec<State> {
    if region.has_cond() {
        let (r0, r1) = region.split_cond_branches(ctx);
        let mut out = Vec::new();
        if !r0.valid_shapes.is_empty() {
            out.extend(subtract_state_from_region(root, ctx, &r0, sub));
        }
        if !r1.valid_shapes.is_empty() {
            // Subtract `r0` from `r1` first so the returned pieces remain pairwise disjoint.
            for r1_only in subtract_state_from_region(root, ctx, &r1, &r0) {
                out.extend(subtract_state_from_region(root, ctx, &r1_only, sub));
            }
        }
        return out;
    }
    if sub.has_cond() {
        let (s0, s1) = sub.split_cond_branches(ctx);
        let mut cur = if s0.valid_shapes.is_empty() {
            vec![*region]
        } else {
            subtract_state_from_region(root, ctx, region, &s0)
        };
        if !s1.valid_shapes.is_empty() {
            let mut next = Vec::with_capacity(cur.len());
            for r in cur {
                next.extend(subtract_state_from_region(root, ctx, &r, &s1));
            }
            cur = next;
        }
        return cur;
    }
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
#[cfg(test)]
pub(crate) fn subtract_states_from_regions(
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
    let mut by_pin: BTreeMap<([SuitMask; 4], [SuitMask; 4]), State> = BTreeMap::new();
    for raw in states {
        for_each_plain_branch(raw, ctx, |st| {
            let key = explicit_pins_relative_to_root(&st, root, ctx);
            by_pin
                .entry(key)
                .and_modify(|acc| *acc = merge_same_explicit_pin_states(acc, &st, ctx))
                .or_insert(st);
        });
    }
    let mut out: Vec<State> = by_pin.into_values().collect();
    // Coalesce complementary 1-card flipped siblings `(pe | c, pw)` + `(pe, pw | c)` on identical
    // `valid_shapes` into `(pe, pw)` (exact partition identity, keeps `combo.states` compact!).
    if out.len() >= 2 {
        let mut keys: Vec<([SuitMask; 4], [SuitMask; 4])> = out
            .iter()
            .map(|st| explicit_pins_relative_to_root(st, root, ctx))
            .collect();
        loop {
            let mut merged_any = false;
            // (a) Pin-subsumption: if `keys[i] ⊆ keys[j]`, strip `out[i].valid_shapes` from `out[j]`.
            'sub: for i in 0..out.len() {
                for j in 0..out.len() {
                    if i == j || out[i].valid_shapes.and(out[j].valid_shapes).is_empty() {
                        continue;
                    }
                    let is_sub = (0..4).all(|s| {
                        (keys[i].0[s] & !keys[j].0[s]) == 0 && (keys[i].1[s] & !keys[j].1[s]) == 0
                    });
                    if !is_sub {
                        continue;
                    }
                    let rem_j = out[j].valid_shapes.and_not(out[i].valid_shapes);
                    if rem_j.is_empty() {
                        out.swap_remove(j);
                        keys.swap_remove(j);
                        merged_any = true;
                        break 'sub;
                    } else if let Some(sj) =
                        build_state_with_explicit_pins(root, ctx, rem_j, &keys[j].0, &keys[j].1)
                    {
                        out[j] = sj;
                        merged_any = true;
                        break 'sub;
                    }
                }
            }
            if merged_any {
                if out.len() < 2 {
                    break;
                }
                continue;
            }
            // (b) Disjointness-preserving complementary resolution `(P ∧ x∈E) ⊔ (P ∧ x∈W) = P`
            //     on common shapes (keeps `combo.states` pairwise-disjoint and compact; overlapping
            //     Boolean absorption `(P ∧ x∈E) ∪ (P ∧ Q ∧ x∈W) = (P ∧ x∈E) ∪ (P ∧ Q)` is applied
            //     inside `compress_union_states` at union-verification time).
            'outer: for i in 0..out.len() {
                for j in (i + 1)..out.len() {
                    let common = out[i].valid_shapes.and(out[j].valid_shapes);
                    if common.is_empty() {
                        continue;
                    }
                    let mut flip: Option<(usize, u16)> = None;
                    let mut ok = true;
                    for s in 0..4 {
                        let de = keys[i].0[s] ^ keys[j].0[s];
                        let dw = keys[i].1[s] ^ keys[j].1[s];
                        if de == 0 && dw == 0 {
                            continue;
                        }
                        if de == dw && de.count_ones() == 1 && flip.is_none() {
                            flip = Some((s, de));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let Some((cs, bit)) = flip else {
                        continue;
                    };
                    let mut npe = keys[j].0;
                    let mut npw = keys[j].1;
                    npe[cs] &= !bit;
                    npw[cs] &= !bit;
                    let rem_i = out[i].valid_shapes.and_not(common);
                    let rem_j = out[j].valid_shapes.and_not(common);
                    let existing_k = keys
                        .iter()
                        .enumerate()
                        .position(|(k, kk)| k != i && k != j && *kk == (npe, npw));
                    if !(rem_i.is_empty() || rem_j.is_empty() || existing_k.is_some()) {
                        continue;
                    }
                    let Some(unp) = build_state_with_explicit_pins(root, ctx, common, &npe, &npw)
                    else {
                        continue;
                    };
                    let ni = if rem_i.is_empty() {
                        None
                    } else {
                        build_state_with_explicit_pins(root, ctx, rem_i, &keys[i].0, &keys[i].1)
                    };
                    let nj = if rem_j.is_empty() {
                        None
                    } else {
                        build_state_with_explicit_pins(root, ctx, rem_j, &keys[j].0, &keys[j].1)
                    };
                    if (!rem_i.is_empty() && ni.is_none()) || (!rem_j.is_empty() && nj.is_none()) {
                        continue;
                    }
                    if let Some(k) = existing_k {
                        out[k] = merge_same_explicit_pin_states(&out[k], &unp, ctx);
                        if let Some(sj) = nj {
                            out[j] = sj;
                        } else {
                            out.swap_remove(j);
                            keys.swap_remove(j);
                        }
                        if let Some(si) = ni {
                            out[i] = si;
                        } else {
                            out.swap_remove(i);
                            keys.swap_remove(i);
                        }
                    } else if let Some(sj) = nj {
                        out[j] = sj;
                        out[i] = unp;
                        keys[i] = (npe, npw);
                    } else if let Some(si) = ni {
                        out[i] = si;
                        out[j] = unp;
                        keys[j] = (npe, npw);
                    } else {
                        out.swap_remove(j);
                        keys.swap_remove(j);
                        out[i] = unp;
                        keys[i] = (npe, npw);
                    }
                    merged_any = true;
                    break 'outer;
                }
            }
            if !merged_any || out.len() < 2 {
                break;
            }
        }
    }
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
    if cand.has_cond() {
        let (c0, c1) = cand.split_cond_branches(ctx);
        return (c0.valid_shapes.is_empty() || is_state_disjoint_from_slice(root, ctx, &c0, existing))
            && (c1.valid_shapes.is_empty() || is_state_disjoint_from_slice(root, ctx, &c1, existing));
    }
    let (c_pe, c_pw) = explicit_pins_relative_to_root(cand, root, ctx);
    for st in existing {
        let mut disjoint = true;
        for_each_plain_branch(st, ctx, |br| {
            if disjoint && !cand.valid_shapes.and(br.valid_shapes).is_empty() {
                let (s_pe, s_pw) = explicit_pins_relative_to_root(&br, root, ctx);
                if !pins_disjoint(&c_pe, &c_pw, &s_pe, &s_pw) {
                    disjoint = false;
                }
            }
        });
        if !disjoint {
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
    first_lead: Option<Card>,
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
    // Try dropping deepest-in-suit cards first (strictly rank-relabeling invariant across suits)
    // so spot/intermediate cards peel before top suit stoppers.
    pinned.sort_unstable_by_key(|&(s, r, _)| (std::cmp::Reverse(root.higher_live_count(s, r)), s));

    let l_base: Vec<State> = combo
        .states
        .iter()
        .filter_map(|s| first_lead.map_or(Some(*s), |c| s.apply_move(ctx, c)))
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
        let Some(gen_after) = first_lead.map_or(Some(gen_st), |c| gen_st.apply_move(ctx, c)) else {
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
/// Exact set difference `seed \ combo.states`: returns a pairwise-disjoint list of regions whose
/// union equals all layouts in `seed` not covered by `combo`.
pub fn subtract_combo_from_state(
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
    insert_merged_states_into_combo(root, ctx, total_layouts, combo, std::slice::from_ref(&new_st));
}

pub(crate) fn insert_merged_states_into_combo(
    root: &State,
    ctx: &RootContext,
    total_layouts: u128,
    combo: &mut SingleDummyCombination,
    new_states: &[State],
) {
    if new_states.is_empty() {
        return;
    }
    let mut states = Vec::with_capacity(combo.states.len() + new_states.len());
    states.extend_from_slice(&combo.states);
    states.extend_from_slice(new_states);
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

/// Computes exact coalesced `FlatClause`s describing the layouts in `root` NOT guaranteed
/// to be won by `combo` (i.e. the failure/complement set, empty when `combo` is 100% sure).
pub fn compute_fail_clauses(
    root: &State,
    ctx: &RootContext,
    combo: &SingleDummyCombination,
) -> Vec<crate::dominance::FlatClause> {

    let mut raw_fails: Vec<FlatClause> = Vec::new();
    for s_idx in root.valid_shapes.iter_ones() {
        // Compute shape-forced pins on `s_idx` so a state whose only extra pins are forced by
        // `s_idx` itself (e.g. a void forcing all cards in that suit to partner) is recognized as
        // covering 100% of `s_idx`, not misreported as a conditional pin.
        let mut sh_base = *root;
        sh_base.valid_shapes = ShapeSet::EMPTY;
        sh_base.valid_shapes.set(s_idx);
        sh_base.propagate_forced_pins(ctx);

        // Collect all `(pe_diff, pw_diff)` pin clauses covering `s_idx` across every state branch
        // (checking BOTH branches on overlapping 2-branch conditional states).
        let mut shape_clauses: Vec<([u16; 4], [u16; 4])> = Vec::new();
        let mut uncond_covered = false;
        for b in &combo.states {
            let branches: [(bool, [u16; 4], [u16; 4]); 2] = [
                (b.valid_shapes.contains(s_idx), b.alt_e, b.alt_w),
                (b.cond_shapes.contains(s_idx), b.cond_e, b.cond_w),
            ];
            for (active, xe, xw) in branches {
                if !active {
                    continue;
                }
                let mut pe_d = [0u16; 4];
                let mut pw_d = [0u16; 4];
                for i in 0..4 {
                    pe_d[i] = (b.pinned_e[i] | xe[i]) & !sh_base.pinned_e[i];
                    pw_d[i] = (b.pinned_w[i] | xw[i]) & !sh_base.pinned_w[i];
                }
                if pe_d == [0; 4] && pw_d == [0; 4] {
                    uncond_covered = true;
                    break;
                }
                shape_clauses.push((pe_d, pw_d));
            }
            if uncond_covered {
                break;
            }
        }
        if uncond_covered {
            continue;
        }

        let sh = ctx.shapes[s_idx];
        let mut suit_masks = [0u16; 4];
        for i in 0..4 {
            suit_masks[i] = 1u16 << sh[i];
        }

        // Exact De Morgan Horn unit propagation over all clauses covering `s_idx`:
        // A failing layout must falsify every covering conjunction `⋀(x∈E) ∧ ⋀(y∈W)`.
        // - Any clause already satisfied by `(must_fail_e, must_fail_w)` makes the fail set empty.
        // - Any clause with a single remaining undecided literal forces its negation (e.g. `x∈W`
        //   covered => `x∈E`, which then reduces `x∈E ∧ y∈W` to unit `y∈W` => `y∈E`, and eliminates
        //   `s_idx` completely if `x∈E ∧ y∈E` is also covered!).
        let mut must_fail_e = [0u16; 4];
        let mut must_fail_w = [0u16; 4];
        let mut fail_empty = false;
        loop {
            let mut changed = false;
            for &(pe_d, pw_d) in &shape_clauses {
                // If any literal in `(pe_d, pw_d)` is already contradicted by `must_fail_*`,
                // this covering clause is already falsified by every remaining failing layout.
                if (0..4).any(|i| (pe_d[i] & must_fail_w[i]) != 0 || (pw_d[i] & must_fail_e[i]) != 0)
                {
                    continue;
                }
                let mut rem_e = [0u16; 4];
                let mut rem_w = [0u16; 4];
                let mut rem_cnt = 0u32;
                for i in 0..4 {
                    rem_e[i] = pe_d[i] & !must_fail_e[i];
                    rem_w[i] = pw_d[i] & !must_fail_w[i];
                    rem_cnt += rem_e[i].count_ones() + rem_w[i].count_ones();
                }
                if rem_cnt == 0 {
                    fail_empty = true;
                    break;
                }
                if rem_cnt == 1 {
                    for i in 0..4 {
                        let nw = must_fail_w[i] | rem_e[i];
                        let ne = must_fail_e[i] | rem_w[i];
                        if nw != must_fail_w[i] || ne != must_fail_e[i] {
                            must_fail_w[i] = nw;
                            must_fail_e[i] = ne;
                            changed = true;
                        }
                    }
                }
            }
            if fail_empty {
                break;
            }
            // Pin exhaustion: if East or West pins fill the suit on `s_idx`, remaining floating
            // cards are forced to partner (enabling further unit propagation).
            for i in 0..4 {
                let fe = sh_base.pinned_e[i] | must_fail_e[i];
                let fw = sh_base.pinned_w[i] | must_fail_w[i];
                let e_cap = sh[i];
                let w_cap = ctx.opp_counts[i].saturating_sub(sh[i]);
                let e_used = root.played_e[i].saturating_add(fe.count_ones() as u8);
                let w_used = root.played_w[i].saturating_add(fw.count_ones() as u8);
                if (fe & fw) != 0 || e_used > e_cap || w_used > w_cap {
                    fail_empty = true;
                    break;
                }
                let rem_fl = sh_base.floating[i] & !(must_fail_e[i] | must_fail_w[i]);
                if rem_fl != 0 && e_used == e_cap {
                    must_fail_w[i] |= rem_fl;
                    changed = true;
                } else if rem_fl != 0 && w_used == w_cap {
                    must_fail_e[i] |= rem_fl;
                    changed = true;
                }
            }
            if fail_empty || !changed {
                break;
            }
        }
        if fail_empty {
            continue;
        }

        raw_fails.push(FlatClause {
            suit_masks,
            card_east: must_fail_e,
            card_west: must_fail_w,
        });
    }

    coalesce_flat_clauses(raw_fails)
}
